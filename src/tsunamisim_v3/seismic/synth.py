"""The generator's seismic synthesis for a catalogue row (docs/v3/seismic_likelihood.md, "The synthesis").

A row is a slip vector on the zone's fault patches (V2's unit sources, ``faults.Basis``), a hypocentre and its
rupture timing (``kinematic.Kinematics``: rupture speed below and above 15 km, rise time). Its seismogram on a
channel (station s, component c of a store's lattice t = t0 + k dt) is

    x_r[k] = sum_n b_r[n] sum_{j in r} slip_rj U_jsc[k - n - k_rj]

- U_jsc: patch j's response to 1 m of slip at station s, component c (``Responses``): the store's elastic10 traces
  at the patch centre's depth and distance (``store.GFStore.g10``, P-windowed), weighted for the patch's double
  couple (strike, dip, rake of the unit source; moment mu * length * width * 1 m, mu the prior's rigidity) and
  rotated to Z (up), N, E (``store.g10_to_zne``). Zero before the window and before the origin.
- k_rj = round(t_rj / ONSET_DT_S) * ONSET_DT_S / dt: the rupture front's arrival at the patch centre
  (``kinematic.unit_onsets_s``) rounded to the onset lattice (whole seconds), so it is a whole number of samples on
  every channel lattice whose step divides 1 s (1 s for the W-phase store, 0.2 s for the P-window store). The
  shift is then exact on the lattice: nothing is interpolated.
- b_r: the rise time as a discrete kernel, ``kinematic.lag_weights(0, rise_s, dt)``: the unit boxcar slip rate on
  [0, rise] convolved with the linear interpolant of the trace, sampled (V2's kinematic definition); [1] when the
  rise time is 0. The same for every patch of the row, so it is applied once to the row's sum.

Everything is linear in slip, so a row's synthesis is the sum of its patches' syntheses (``row_synthetic`` against
``patch_synthetic``: the superposition test), and the oracle can form any row's synthetic from the same table. The
generator and the oracle call the same functions; ``rows_channel`` (the oracle's batched form) gives every row's
samples with the same sums as ``row_synthetic`` for one row (equal to float64 rounding). The responses are stored in float32 (that is
their definition: the generator's signal is built from exactly these values) and every sum is taken in float64.
Since the synthesis is linear and shift-invariant, any linear time-invariant filter of a row's synthetic is the same
synthesis applied to the filtered responses (``rows_from``): the oracle whitens the responses once per channel
rather than every row's synthetic.

numpy and scipy only."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from tsunamisim_v2 import kinematic

from . import store as S

SYNTH_VERSION = "seis-synth-5"         # 2: geocentric latitudes (L6 B); 3: no depth node across a layer interface;
                                  # 4: optional low-pass of the responses (C4); 5: rise kernel summed lag 0 first (a
                                  # row's samples bit for bit the same in any batch, for the clip thresholds)
ONSET_DT_S = 1.0                  # rupture onsets are rounded to whole seconds
COMPS = ("Z", "N", "E")


# ============================================================================ stations and patches


@dataclass(frozen=True)
class Station:
    sid: str                      # "NET.STA"
    lat: float
    lon: float


def patch_m6(basis, mu_pa: float, units=None) -> np.ndarray:
    """[n, 6] moment tensors (NED) of 1 m of slip on each unit source (all, or ``units``): the unit's strike, dip
    and rake, moment mu * length * width."""
    src = basis.sources
    idx = range(len(src)) if units is None else units
    return np.array([S.fault_m6(src[k].strike, src[k].dip, src[k].rake,
                                float(mu_pa) * src[k].length_km * src[k].width_km * 1e6) for k in idx])


@dataclass
class Responses:
    """Unit-slip responses of a list of patches at a list of stations on one store's lattice.

    ``data[s]`` [n_patch, n_comp, hi - lo[s]] float32 holds station s's responses on lattice samples
    lo[s] .. hi - 1 (every response is exactly 0 before lo[s] and is cut at hi); ``first[j, s]`` is patch j's first
    non-zero sample at station s. ``patches`` are basis unit indices; ``index`` maps a unit index to its row here."""
    store: str
    dt: float
    t0: float
    comps: tuple
    stations: list
    patches: np.ndarray
    lo: np.ndarray
    hi: int
    first: np.ndarray
    data: list
    meta: dict = field(default_factory=dict)

    @property
    def index(self) -> dict[int, int]:
        return {int(u): i for i, u in enumerate(self.patches)}

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self.data))


def lowpass(x: np.ndarray, dt: float, f_hz: float) -> np.ndarray:
    """The W band's low-pass as C4 was first built: a causal 4-pole Butterworth at f_hz along the last axis, from a
    zero state (a trace that is zero before its first sample stays zero there), in float64. It delays the W band by
    about 42 s at 10 mHz; V3 uses the zero-phase form on the node traces instead (decision C6 C,
    ``store.GFStore.lowpass_hz``, ``config.W_LOWPASS_HZ``). Kept for the comparison runs."""
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(4, f_hz, fs=1.0 / dt, output="sos"), np.asarray(x, np.float64), axis=-1)


def build_responses(gf: S.GFStore, basis, stations: list[Station], mu_pa: float, units=None, hi: int | None = None,
                    method: str = "nearest", comps=COMPS, geom=None, lowpass_hz: float = 0.0) -> Responses:
    """Every patch's unit-slip response at every station (``Responses``), cut at lattice sample ``hi`` (None: the
    store's length). ``geom`` (tests): a function (unit, station) -> (dist_deg, az, baz) in place of
    ``store.geometry``. A station with a patch outside the store's distance range is refused. ``lowpass_hz`` > 0:
    every response low-passed (``lowpass``; the synthesis is linear and time-invariant, so every row's synthetic is
    then the low-passed one, in the generator and the oracle alike)."""
    units = np.arange(basis.n) if units is None else np.asarray(units, np.int64)
    hi = gf.n_t if hi is None else int(min(hi, gf.n_t))
    m6 = patch_m6(basis, mu_pa, units)
    src = basis.sources
    plat = np.array([src[k].lat for k in units])
    plon = np.array([src[k].lon for k in units])
    pdep = np.array([src[k].depth_km for k in units])
    ci = [COMPS.index(c) for c in comps]
    lo, first, data = [], np.zeros((units.size, len(stations)), np.int64), []
    for s, st in enumerate(stations):
        if geom is None:
            dist, az, baz = S.geometry(plat, plon, st.lat, st.lon)
        else:
            dist, az, baz = (np.array(v) for v in zip(*[geom(int(k), st) for k in units], strict=True))
        if not np.all(gf.in_range(pdep, dist)):
            bad = int(np.flatnonzero(~gf.in_range(pdep, dist))[0])
            raise ValueError(f"{st.sid}: unit {int(units[bad])} at {dist[bad]:.2f} deg, depth {pdep[bad]:.1f} km "
                             f"is outside store {gf.name}")
        parts = []
        for j in range(units.size):
            a, g = gf.g10(float(pdep[j]), float(dist[j]), method)
            M = S.g10_to_zne(m6[j], float(az[j]), float(baz[j]))[ci]
            parts.append((a, M @ g))
        lo_s = min(min(a for a, _ in parts), hi)
        arr = np.zeros((units.size, len(ci), max(0, hi - lo_s)), np.float32)
        for j, (a, x) in enumerate(parts):
            n = max(0, min(x.shape[-1], hi - a))
            if n:
                arr[j, :, a - lo_s:a - lo_s + n] = x[:, :n]
            first[j, s] = a
        if lowpass_hz > 0.0 and arr.shape[-1]:
            arr = lowpass(arr, gf.dt, lowpass_hz).astype(np.float32)
        lo.append(lo_s)
        data.append(arr)
    return Responses(store=gf.name, dt=gf.dt, t0=gf.t0, comps=tuple(comps), stations=list(stations), patches=units,
                     lo=np.asarray(lo, np.int64), hi=hi, first=first, data=data,
                     meta={"synth": SYNTH_VERSION, "method": method, "mu_pa": float(mu_pa), "store": gf.describe(),
                           "lowpass_hz": float(lowpass_hz)})


# ============================================================================ rupture timing


def onset_lags(onsets_s: np.ndarray, dt: float) -> np.ndarray:
    """Onsets (s) on the onset lattice (whole seconds), as whole samples of a lattice of step dt (which must
    divide ONSET_DT_S)."""
    q = ONSET_DT_S / dt
    if abs(q - round(q)) > 1e-9:
        raise ValueError(f"the lattice step {dt} s does not divide the onset lattice {ONSET_DT_S} s")
    return (np.floor(np.asarray(onsets_s, np.float64) / ONSET_DT_S + 0.5).astype(np.int64) * round(q))


def rise_kernel(rise_s: float, dt: float) -> np.ndarray:
    """b [n]: the rise time's kernel on a lattice of step dt (``kinematic.lag_weights(0, rise_s, dt)``: lags 0..n-1,
    summing to 1)."""
    js, ws = kinematic.lag_weights(0.0, float(rise_s), float(dt))
    if js.size == 0 or js[0] < 0:
        raise ValueError("rise kernel with a negative lag")
    out = np.zeros(int(js[-1]) + 1)
    out[js] = ws
    return out


@dataclass
class RowTiming:
    """Rupture timing of catalogue rows in CSR form parallel to the catalogue's slip: ``onset_s`` per (row, unit)
    entry (on the onset lattice) and ``rise_s`` per row."""
    onset_s: np.ndarray
    rise_s: np.ndarray
    meta: dict = field(default_factory=dict)


def row_timing(basis, scen: dict, kins: list) -> RowTiming:
    """The timing of the scenarios ``scen`` (``catalogue.draw_scenarios`` form: CSR units/slip with hypo_unit,
    hypo_lat, hypo_lon, hypo_depth_km) under ``kins`` (a ``kinematic.Kinematics`` per row; None: instantaneous)."""
    on = np.zeros(scen["units"].size)
    rise = np.zeros(len(kins))
    for i, kin in enumerate(kins):
        a, b = int(scen["indptr"][i]), int(scen["indptr"][i + 1])
        if kin is None:
            continue
        sc = {"units": scen["units"][a:b], "hypo_unit": int(scen["hypo_unit"][i]),
              "hypo_lat": float(scen["hypo_lat"][i]), "hypo_lon": float(scen["hypo_lon"][i]),
              "hypo_depth_km": float(scen["hypo_depth_km"][i])}
        on[a:b] = np.floor(kinematic.unit_onsets_s(basis, sc, kin) / ONSET_DT_S + 0.5) * ONSET_DT_S
        rise[i] = kin.rise_s
    return RowTiming(onset_s=on, rise_s=rise, meta={"onset_dt_s": ONSET_DT_S, "synth": SYNTH_VERSION})


# ============================================================================ synthesis


def patch_synthetic(R: Responses, s: int, unit: int, onset_s: float, k_range: tuple[int, int]) -> np.ndarray:
    """[n_comp, K] one patch's unit-slip response at station s shifted by its onset, on lattice samples
    k_range (no rise kernel, no slip)."""
    ka, kb = k_range
    j = R.index[int(unit)]
    lag = int(onset_lags(np.array([onset_s]), R.dt)[0])
    out = np.zeros((len(R.comps), kb - ka))
    lo = int(R.lo[s])
    arr = R.data[s][j]
    for k in range(ka, kb):
        q = k - lag - lo
        if 0 <= q < arr.shape[-1]:
            out[:, k - ka] = arr[:, q]
    return out


class Shifter:
    """Responses U [n_patch, L] (lattice samples lo .. lo + L - 1, zero outside) padded once for windows of K samples
    starting at ka - lag for lags in [lag_min, lag_max] (whole windows anywhere when not given), so that any
    (patch, delay) window is a view. ``transform``: applied to U's float64 copy first (the oracle's whitening)."""

    def __init__(self, U: np.ndarray, lo: int, K: int, kmax: int, ka: int | None = None, lag_min: int = 0,
                 lag_max: int | None = None, transform=None):
        L = max(0, min(U.shape[-1], kmax - lo))
        left = K if ka is None or lag_max is None else min(K, max(0, lo + int(lag_max) - ka))
        right = K if ka is None else min(K, max(0, ka - int(lag_min) - lo + K - L))
        self.lo, self.K, self.L, self.left = int(lo), int(K), L, left
        self.Up = np.zeros((U.shape[0], left + L + right))
        if L:
            a = np.asarray(U[:, :L], np.float64)
            self.Up[:, left:left + L] = a if transform is None else transform(a)
        self.win = np.lib.stride_tricks.sliding_window_view(self.Up, K, axis=1) if self.Up.shape[1] >= K else None

    def gather(self, jj: np.ndarray, lags: np.ndarray, ka: int) -> tuple[np.ndarray, np.ndarray]:
        """G [n, K]: U[jj[i]] delayed by lags[i] on samples ka .. ka + K - 1; and the indices kept (any overlap)."""
        off = ka - np.asarray(lags, np.int64) - self.lo         # U sample at output column 0
        kp = np.flatnonzero((off < self.L) & (off + self.K > 0))
        if kp.size == 0:
            return np.zeros((0, self.K)), kp
        q = off[kp] + self.left
        if q.min() < 0 or q.max() + self.K > self.Up.shape[1]:
            raise ValueError("Shifter: a window outside the padding it was built for")
        return np.ascontiguousarray(self.win[np.asarray(jj, np.int64)[kp], q]), kp


def rows_shifted(sh: Shifter, pair_row: np.ndarray, pair_pos: np.ndarray, pair_lag: np.ndarray,
                 pair_slip: np.ndarray, n_rows: int, ka: int, kernels: np.ndarray) -> np.ndarray:
    """X [n_rows, sh.K - nb + 1] float64 on samples ka .. ka + sh.K - nb (``rows_from`` on a ``Shifter`` built for
    windows of sh.K samples). Rows that share a (patch, lag) share its window: G holds each distinct one once."""
    nb = kernels.shape[1]
    ka2 = ka - (nb - 1)
    pair_pos = np.asarray(pair_pos, np.int64)
    pair_lag = np.asarray(pair_lag, np.int64)
    key = pair_pos * (int(pair_lag.max(initial=0)) + 1) + pair_lag
    uk, inv = np.unique(key, return_inverse=True)
    G, kp = sh.gather(uk // (int(pair_lag.max(initial=0)) + 1), uk % (int(pair_lag.max(initial=0)) + 1), ka2)
    col = np.full(uk.size, -1, np.int64)
    col[kp] = np.arange(kp.size)
    pc = col[inv]
    ok = pc >= 0
    A = sp.csr_matrix((np.asarray(pair_slip, np.float64)[ok], (np.asarray(pair_row)[ok], pc[ok])),
                      shape=(n_rows, kp.size))
    Y = np.asarray(A @ G, np.float64)                       # [n_rows, sh.K]
    K = sh.K - (nb - 1)
    if nb == 1:
        return Y * kernels[:, :1]
    # lag 0 first, then lags 1, 2, ...: a row's zero padding (a shorter kernel than the batch's longest) only adds
    # exact zeros at the end, so each row's samples are bit for bit those of its own synthesis (``row_synthetic``),
    # whatever rows share the batch: the clip thresholds rely on it (lik.clip_thresholds)
    out = kernels[:, 0:1] * Y[:, nb - 1:nb - 1 + K]
    for n in range(1, nb):
        out += kernels[:, n:n + 1] * Y[:, nb - 1 - n:nb - 1 - n + K]
    return out


def rows_from(U: np.ndarray, lo: int, pair_row: np.ndarray, pair_unit_pos: np.ndarray, pair_lag: np.ndarray,
              pair_slip: np.ndarray, n_rows: int, k_range: tuple[int, int], kernels: np.ndarray) -> np.ndarray:
    """X [n_rows, K] float64: sum over pairs of slip * U[unit] delayed by the pair's lag, convolved with the row's
    rise kernel, on lattice samples k_range = (ka, kb). U [n_patch, L]: responses (or any linear filter of them) on
    lattice samples lo .. lo + L - 1, zero before. Pairs (one per row and patch, rows in increasing order): row, the
    patch's position in U, its onset lag (samples, >= 0), its slip. ``kernels`` [n_rows, nb]: each row's rise kernel
    (zero-padded); it needs nb - 1 samples before ka, which are synthesised and dropped. All in float64."""
    ka, kb = k_range
    nb = kernels.shape[1]
    used, pos = np.unique(np.asarray(pair_unit_pos, np.int64), return_inverse=True)
    pl = np.asarray(pair_lag, np.int64)
    sh = Shifter(np.asarray(U)[used], lo, kb - ka + nb - 1, kb, ka - (nb - 1), int(pl.min(initial=0)),
                 int(pl.max(initial=0)))
    return rows_shifted(sh, pair_row, pos, pair_lag, pair_slip, n_rows, ka, kernels)


def rows_channel(R: Responses, s: int, c: int, pair_row: np.ndarray, pair_unit_pos: np.ndarray,
                 pair_lag: np.ndarray, pair_slip: np.ndarray, n_rows: int, k_range: tuple[int, int],
                 kernels: np.ndarray) -> np.ndarray:
    """X [n_rows, K] float64: the synthetic of every row on one channel (station s, component c), samples
    k_range = (ka, kb) of the lattice (``rows_from`` on the channel's responses)."""
    return rows_from(R.data[s][:, c, :], int(R.lo[s]), pair_row, pair_unit_pos, pair_lag, pair_slip, n_rows,
                     k_range, kernels)


def pairs_of(rows_units: list[np.ndarray], rows_slip: list[np.ndarray], rows_onset: list[np.ndarray],
             R: Responses) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The (row, patch position, lag, slip) pairs of rows given as lists of unit / slip / onset (s) arrays."""
    idx = R.index
    pr, pu, pl, ps = [], [], [], []
    for i, (u, s_, o) in enumerate(zip(rows_units, rows_slip, rows_onset, strict=True)):
        pr.append(np.full(len(u), i, np.int64))
        pu.append(np.array([idx[int(k)] for k in u], np.int64))
        pl.append(onset_lags(np.asarray(o, np.float64), R.dt))
        ps.append(np.asarray(s_, np.float64))
    cat = (lambda v, dt: np.concatenate(v) if v else np.zeros(0, dt))
    return cat(pr, np.int64), cat(pu, np.int64), cat(pl, np.int64), cat(ps, np.float64)


def kernels_of(rise_s: np.ndarray, dt: float) -> np.ndarray:
    ks = [rise_kernel(float(r), dt) for r in rise_s]
    nb = max(k.size for k in ks) if ks else 1
    out = np.zeros((len(ks), nb))
    for i, k in enumerate(ks):
        out[i, :k.size] = k
    return out


def row_synthetic(R: Responses, units, slip, onset_s, rise_s: float, k_range: tuple[int, int] | None = None
                  ) -> np.ndarray:
    """[n_station, n_comp, K] float64: one row's synthetic at every station of R on lattice samples k_range
    (default: 0 .. R.hi), as the generator writes it (``rows_channel`` for one row)."""
    ka, kb = (0, R.hi) if k_range is None else k_range
    pr, pu, pl, ps = pairs_of([np.asarray(units)], [np.asarray(slip)], [np.asarray(onset_s)], R)
    ker = kernels_of(np.array([rise_s]), R.dt)
    out = np.zeros((len(R.stations), len(R.comps), kb - ka))
    for s in range(len(R.stations)):
        for c in range(len(R.comps)):
            out[s, c] = rows_channel(R, s, c, pr, pu, pl, ps, 1, (ka, kb), ker)[0]
    return out


def shift_samples(x: np.ndarray, tau: int) -> np.ndarray:
    """x delayed by tau samples (tau < 0: advanced), zero-filled, along the last axis."""
    out = np.zeros_like(x)
    n = x.shape[-1]
    if tau >= 0:
        out[..., tau:] = x[..., :n - tau] if tau < n else 0.0
    else:
        out[..., :n + tau] = x[..., -tau:] if -tau < n else 0.0
    return out


def kinematics_for(params: dict, seed: int, index, m0_nm) -> list:
    """``kinematic.draw`` for each row (index, m0): the catalogue's rupture timing, from its own stream
    PCG64([seed, index, 2]); None per row when the params do not enable it."""
    return [kinematic.draw(params, int(seed), int(i), float(m)) for i, m in zip(index, m0_nm, strict=True)]


def lattice_step_ok(dt: float) -> bool:
    q = ONSET_DT_S / dt
    return abs(q - round(q)) < 1e-9 and math.isfinite(q)
