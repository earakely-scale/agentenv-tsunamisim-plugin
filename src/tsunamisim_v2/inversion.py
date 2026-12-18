"""Tsunami-data slip inversion on a USGS finite-fault geometry, SIFT-style (docs/v2/hindcast.md, M1 gate).

The M1 gate tests the propagation physics, not the USGS seismic inversion (docs/v2/PLAN.md, decision 2-3a). For each
event the slip is re-inverted from a few DART records on the event's own USGS fault geometry, and the result is
validated on the DARTs and tide gauges that were not used.

Patching rule (:func:`make_patches`), deterministic, no free choice per event:
  - the fault axis is the area-weighted axial mean of the subfault strikes (strikes 140 and 320 are the same axis),
    through the area-weighted mean subfault position;
  - depth bands: ``N_BANDS`` = 3 bands of equal fault area by centre depth (a subfault's depth quantile is the area
    shallower than it plus half the area at its depth, so a row of equal depth is never split);
  - along-strike columns: ``N_COLS`` = 10 columns of equal length over the fault's extent projected on the axis;
  - a patch is a non-empty (band, column) cell: at most 30 patches, fewer only when a cell holds no subfault centre;
  - a patch's rake is the slip x area weighted circular mean of its USGS subfault rakes (area weights if it has no
    USGS slip); every subfault of the patch slips by the patch's slip in that rake.

Green's function of a patch: the solver's station series for 1 m of slip on every subfault of the patch (Okada
uplift, same source box, grid and solver as the hindcast). The model of slip vector s is sum_p s_p G_p (linear).

Solve (:func:`solve_slip`): non-negative least squares with fixed Tikhonov smoothing,

    min_{s >= 0}  sum_k w_k^2 || G~_k s - d~_k ||^2  +  lambda^2 || L s ||^2,
    lambda^2 = BETA * mean_p sum_k w_k^2 || G~_k,p ||^2,

  - d_k: DART k's observed residual (V1 tide fit, 1-min bins, seismic coda masked; ``metrics``) in its inversion
    window [t_on - 10 min, t_on + 60 min], t_on = the raw-USGS model's onset at that DART; G_k: the patch series
    there. Each is de-meaned over the window's observed minutes (a free offset per DART, d~ and G~);
  - w_k = 1 / (max |d~_k| sqrt(n_k)): every inversion DART counts the same whatever its amplitude;
  - L: the patch-graph Laplacian (neighbours: same band and adjacent column, or same column and adjacent band) with a
    zero-slip ghost beyond the two along-strike ends and below the deepest band (the up-dip edge is free), each row
    divided by its diagonal (the row is s_p minus the mean of its neighbours and ghosts);
  - BETA = 0.1, fixed before any held-out comparison and the same for every event;
  - NNLS: Lawson & Hanson (1974), :func:`nnls`, numpy only.

Round 3 variant ("first wave, shifted", ``scripts/v2_m1.py invert --fw``): the window is [t_on - 5, t_on + 35] min
(:func:`first_wave_window`), and each DART's observed window is taken at t + L_k, where L_k (|L_k| <= 5 min, integer)
maximises the correlation of the observed first wave with the raw-USGS model's at that DART (:func:`best_shift`).
The shifts are fixed before the NNLS. The aim is to stop a few minutes of timing error from shrinking the fitted
amplitude (least squares scales a misaligned wave down).

References: Percival et al. (2011), Extraction of tsunami source coefficients via inversion of DART buoy data, Nat.
Hazards 58, 567-590 (SIFT); Lawson & Hanson (1974), Solving Least Squares Problems, ch. 23.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from . import ffm
from .okada import local_en

N_BANDS = 3
N_COLS = 10
BETA = 0.1
INV_WIN_BEFORE_MIN = 10
INV_WIN_AFTER_MIN = 60
# Round 3 (fixed before any held-out comparison): fit the first wave only, each inversion DART shifted by the
# integer lag (|lag| <= 5 min) that best aligns its observed window with the raw-USGS model there.
FW_BEFORE_MIN = 5
FW_AFTER_MIN = 35
MAX_SHIFT_MIN = 5
# Round 3, step 2 basis "r3b" (fixed before its results): the shallowest third of the fault split into two bands of
# equal area (band edges at area quantiles 1/6, 1/3, 2/3: 4 bands x 10 columns), and two slip components per patch
# at the patch rake -45 and +45 degrees, both non-negative.
R3B_BAND_EDGES = (1.0 / 6.0, 1.0 / 3.0, 2.0 / 3.0)
R3B_RAKE_OFFSETS = (-45.0, 45.0)


@dataclass(frozen=True)
class Patch:
    index: int
    band: int                   # 0 = shallowest
    col: int                    # along-strike column, 0 .. N_COLS - 1
    members: tuple[int, ...]    # indices into the event's subfault list
    rake: float                 # degrees, Aki & Richards
    usgs_slip_m: float          # area-weighted mean USGS slip of the members
    lat: float                  # area-weighted centroid
    lon: float
    depth_km: float
    area_km2: float

    def to_json(self) -> dict:
        d = asdict(self)
        d["members"] = list(self.members)
        return d


def _area(sf: ffm.Subfault) -> float:
    return sf.length_km * sf.width_km


def fault_axis(subfaults: list[ffm.Subfault]) -> tuple[float, float, float]:
    """(lat0, lon0, strike) of the fault axis: area-weighted mean position and axial mean strike (degrees)."""
    a = np.array([_area(s) for s in subfaults])
    lat = np.array([s.lat for s in subfaults])
    lon0_ref = subfaults[0].lon
    dlon = (np.array([s.lon for s in subfaults]) - lon0_ref + 180.0) % 360.0 - 180.0
    lat0 = float(np.sum(a * lat) / a.sum())
    lon0 = float(lon0_ref + np.sum(a * dlon) / a.sum())
    st2 = np.radians(2.0 * np.array([s.strike for s in subfaults]))
    strike = 0.5 * math.degrees(math.atan2(float(np.sum(a * np.sin(st2))), float(np.sum(a * np.cos(st2)))))
    return lat0, lon0, strike % 180.0


def circular_mean_deg(angles, weights) -> float:
    r = np.radians(np.asarray(angles, dtype=float))
    w = np.asarray(weights, dtype=float)
    return math.degrees(math.atan2(float(np.sum(w * np.sin(r))), float(np.sum(w * np.cos(r)))))


def depth_bands(subfaults: list[ffm.Subfault], n_bands: int = N_BANDS,
                edges: tuple[float, ...] | None = None) -> np.ndarray:
    """Band of each subfault by its area quantile q (module docstring): equal bands, or, with ``edges`` (increasing
    quantiles in (0, 1)), band = the number of edges <= q."""
    z = np.array([s.depth_km for s in subfaults])
    a = np.array([_area(s) for s in subfaults])
    tot = a.sum()
    eps = 1e-6
    out = np.empty(len(subfaults), dtype=np.int64)
    for k in range(len(subfaults)):
        less = a[z < z[k] - eps].sum()
        eq = a[np.abs(z - z[k]) <= eps].sum()
        q = (less + 0.5 * eq) / tot
        if edges is None:
            out[k] = min(n_bands - 1, math.floor(n_bands * q))
        else:
            out[k] = sum(1 for e in edges if e <= q)
    return out


def strike_columns(subfaults: list[ffm.Subfault], n_cols: int = N_COLS) -> np.ndarray:
    lat0, lon0, strike = fault_axis(subfaults)
    e, n = local_en(np.array([s.lat for s in subfaults]), np.array([s.lon for s in subfaults]), lat0, lon0)
    th = math.radians(strike)
    u = e * math.sin(th) + n * math.cos(th)
    half = 0.5 * 1e3 * np.array([s.length_km for s in subfaults])
    lo, hi = float(np.min(u - half)), float(np.max(u + half))
    return np.minimum(n_cols - 1, np.floor(n_cols * (u - lo) / (hi - lo)).astype(np.int64))


def make_patches(subfaults: list[ffm.Subfault], n_bands: int = N_BANDS, n_cols: int = N_COLS,
                 band_edges: tuple[float, ...] | None = None) -> list[Patch]:
    """The patching rule of the module docstring. Patches are ordered by (band, column). ``band_edges`` replaces the
    equal-area bands by bands between the given area quantiles (``R3B_BAND_EDGES``)."""
    if band_edges is not None:
        n_bands = len(band_edges) + 1
    band = depth_bands(subfaults, n_bands, band_edges)
    col = strike_columns(subfaults, n_cols)
    patches = []
    for b in range(n_bands):
        for c in range(n_cols):
            idx = np.flatnonzero((band == b) & (col == c))
            if idx.size == 0:
                continue
            sfs = [subfaults[i] for i in idx]
            a = np.array([_area(s) for s in sfs])
            slip = np.array([s.slip_m for s in sfs])
            w = slip * a if np.sum(slip * a) > 0 else a
            rake = circular_mean_deg([s.rake for s in sfs], w)
            lat0, lon0, _ = fault_axis(sfs)
            patches.append(Patch(index=len(patches), band=b, col=c, members=tuple(int(i) for i in idx),
                                 rake=round(rake, 6), usgs_slip_m=float(np.sum(slip * a) / a.sum()),
                                 lat=lat0, lon=((lon0 + 180.0) % 360.0) - 180.0,
                                 depth_km=float(np.sum(a * np.array([s.depth_km for s in sfs])) / a.sum()),
                                 area_km2=float(a.sum())))
    return patches


def patch_subfaults(subfaults: list[ffm.Subfault], patch: Patch, slip_m: float = 1.0,
                    rake_offset: float = 0.0) -> list[ffm.Subfault]:
    """The patch's subfaults with uniform slip ``slip_m`` in the patch rake plus ``rake_offset`` degrees."""
    return [replace(subfaults[i], slip_m=slip_m, rake=patch.rake + rake_offset) for i in patch.members]


def component_slip(s: np.ndarray, offsets: tuple[float, ...]) -> np.ndarray:
    """Slip magnitude per patch from component slips ``s`` (ordered patch-major: index p * n + j for offset j)."""
    s = np.asarray(s, dtype=float).reshape(-1, len(offsets))
    th = np.radians(np.asarray(offsets))
    return np.hypot(s @ np.cos(th), s @ np.sin(th))


def laplacian(patches: list[Patch], n_cols: int = N_COLS) -> np.ndarray:
    """Row-normalised patch-graph Laplacian with zero-slip ghosts at the along-strike ends and below the deepest
    band (see the module docstring)."""
    pos = {(p.band, p.col): p.index for p in patches}
    bottom = max(p.band for p in patches)
    n = len(patches)
    L = np.zeros((n, n))
    for p in patches:
        nb = [pos[k] for k in ((p.band, p.col - 1), (p.band, p.col + 1), (p.band - 1, p.col), (p.band + 1, p.col))
              if k in pos]
        ghosts = int(p.col == 0) + int(p.col == n_cols - 1) + int(p.band == bottom)
        deg = len(nb) + ghosts
        if deg == 0:
            continue
        L[p.index, p.index] = 1.0
        for q in nb:
            L[p.index, q] = -1.0 / deg
    return L


def nnls(A: np.ndarray, b: np.ndarray, max_iter: int | None = None) -> np.ndarray:
    """min ||A x - b|| subject to x >= 0 (Lawson & Hanson 1974, ch. 23). Deterministic: ties go to the lowest index."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m, n = A.shape
    x = np.zeros(n)
    passive = np.zeros(n, dtype=bool)
    tol = 10.0 * np.finfo(float).eps * max(m, n) * max(1.0, float(np.max(np.abs(A))) if A.size else 1.0)
    max_iter = max_iter or 30 * n
    it = 0
    w = A.T @ (b - A @ x)
    while (~passive).any() and float(np.max(np.where(passive, -np.inf, w))) > tol:
        j = int(np.argmax(np.where(passive, -np.inf, w)))
        passive[j] = True
        while True:
            it += 1
            if it > max_iter:
                raise RuntimeError("nnls: iteration limit")
            idx = np.flatnonzero(passive)
            z = np.zeros(n)
            z[idx] = np.linalg.lstsq(A[:, idx], b, rcond=None)[0]
            if np.all(z[idx] > 0):
                x = z
                break
            neg = idx[z[idx] <= 0]
            alpha = float(np.min(x[neg] / (x[neg] - z[neg])))
            x = x + alpha * (z - x)
            passive &= x > tol
            x[~passive] = 0.0
        w = A.T @ (b - A @ x)
    return x


def window(onset_min: int, n_minutes: int) -> tuple[int, int]:
    """Inversion window [onset - 10, onset + 60] minutes, clipped to the series, as (first, last) inclusive."""
    return max(0, onset_min - INV_WIN_BEFORE_MIN), min(n_minutes - 1, onset_min + INV_WIN_AFTER_MIN)


def first_wave_window(onset_min: int, n_minutes: int) -> tuple[int, int]:
    """First-wave window [onset - 5, onset + 35] minutes (round 3), clipped, as (first, last) inclusive."""
    return max(0, onset_min - FW_BEFORE_MIN), min(n_minutes - 1, onset_min + FW_AFTER_MIN)


def _ncorr(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return None
    aa, bb = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = math.sqrt(float(np.sum(aa * aa)) * float(np.sum(bb * bb)))
    return float(np.sum(aa * bb)) / den if den > 0 else None


def best_shift(obs: np.ndarray, template: np.ndarray, w0: int, w1: int,
               max_shift: int = MAX_SHIFT_MIN) -> tuple[int, float | None, float | None]:
    """Integer shift L in [-max_shift, max_shift] minutes maximising corr(obs[t + L], template[t]) over t in [w0, w1]
    (L > 0: the observed wave is late). Returns (L, corr at L, corr at 0). Candidates are tried in the order
    0, -1, 1, -2, 2, ... and only a strictly larger correlation replaces the best, so ties go to the smaller |L|.
    A shift needs at least 10 minutes where both series are finite and must stay inside ``obs``."""
    tw = template[w0:w1 + 1]
    c0 = _ncorr(obs[w0:w1 + 1], tw)
    best_l, best_c = 0, c0
    for a in range(1, max_shift + 1):
        for lag in (-a, a):
            if w0 + lag < 0 or w1 + lag >= obs.size:
                continue
            c = _ncorr(obs[w0 + lag:w1 + lag + 1], tw)
            if c is not None and (best_c is None or c > best_c):
                best_l, best_c = lag, c
    return best_l, best_c, c0


@dataclass
class DartData:
    station: str
    w0: int                  # window, minutes since origin, inclusive
    w1: int
    obs: np.ndarray          # (w1 - w0 + 1,) observed, NaN where missing or masked
    greens: np.ndarray       # (n_patch, w1 - w0 + 1) patch series for 1 m of slip


def weighted_system(data: list[DartData]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Stack the de-meaned, weighted windows into (A, b) with A @ s ~ b; per-DART weights and counts in ``info``."""
    rows_a, rows_b, info = [], [], []
    for d in data:
        ok = np.isfinite(d.obs)
        n = int(ok.sum())
        if n < 10:
            raise ValueError(f"{d.station}: fewer than 10 observed minutes in the inversion window")
        o = d.obs[ok] - float(np.mean(d.obs[ok]))
        g = d.greens[:, ok] - np.mean(d.greens[:, ok], axis=1, keepdims=True)
        peak = float(np.max(np.abs(o)))
        if peak <= 0:
            raise ValueError(f"{d.station}: flat observed window")
        w = 1.0 / (peak * math.sqrt(n))
        rows_a.append(w * g.T)
        rows_b.append(w * o)
        info.append({"station": d.station, "window_min": [d.w0, d.w1], "n_obs_min": n, "obs_peak_m": peak,
                     "weight": w})
    return np.vstack(rows_a), np.concatenate(rows_b), info


def solve_slip(data: list[DartData], L: np.ndarray, beta: float = BETA) -> tuple[np.ndarray, dict]:
    """Patch slips (m, >= 0) and a summary of the fit (module docstring)."""
    A, b, info = weighted_system(data)
    lam2 = beta * float(np.mean(np.sum(A * A, axis=0)))
    lam = math.sqrt(lam2)
    s = nnls(np.vstack([A, lam * L]), np.concatenate([b, np.zeros(L.shape[0])]))
    r = A @ s - b
    for k, d in enumerate(data):
        ok = np.isfinite(d.obs)
        o = d.obs[ok] - float(np.mean(d.obs[ok]))
        g = d.greens[:, ok] - np.mean(d.greens[:, ok], axis=1, keepdims=True)
        m = s @ g
        info[k]["model_peak_m"] = float(np.max(np.abs(m)))
        info[k]["fit_peak_ratio"] = info[k]["model_peak_m"] / info[k]["obs_peak_m"]
        den = math.sqrt(float(np.sum(o * o)) * float(np.sum(m * m)))
        info[k]["fit_corr"] = float(np.sum(o * m)) / den if den > 0 else None
        info[k]["fit_nrms"] = float(math.sqrt(np.mean((m - o) ** 2)) / info[k]["obs_peak_m"])
    summary = {"beta": beta, "lambda": lam, "misfit_weighted": float(r @ r), "data_weighted": float(b @ b),
               "variance_reduction": 1.0 - float(r @ r) / float(b @ b) if float(b @ b) > 0 else None,
               "roughness": float(np.sum((L @ s) ** 2)), "darts": info}
    return s, summary


def moment_nm(patches: list[Patch], slip: np.ndarray, mu_pa: float = 4.0e10) -> float:
    return float(sum(mu_pa * slip[p.index] * p.area_km2 * 1e6 for p in patches))


def mw(m0_nm: float) -> float | None:
    return (2.0 / 3.0) * (math.log10(m0_nm) - 9.1) if m0_nm > 0 else None
