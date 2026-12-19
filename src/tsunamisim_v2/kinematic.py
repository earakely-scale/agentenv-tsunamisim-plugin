"""Kinematic rupture timing for Tier-1 scenarios: time-shifted superposition of unit-source Green's functions
(PLAN decision 16, candidate feature; off by default).

The Green's functions are instantaneous: unit j's uplift appears at the origin, and a scenario's wave is
x(t) = sum_j s_j G_j(t). A real rupture spreads from the hypocentre, so unit j starts slipping at t_j and slips over a
rise time T_r. The solver is linear and time-invariant, so the kinematic wave is

    x(t) = sum_j s_j (G_j * h_j)(t),    h_j = boxcar slip rate on [t_j, t_j + T_r], unit area,

which needs no new runs. On the stores' 1-min grid this is exact for the linear interpolant of each G_j: the delay
and the boxcar become weights on a few whole-minute lags (:func:`lag_weights`), and the wave is a sum of ordinary
superpositions, one per lag (:func:`station_series`).

**Onsets** (:func:`unit_onsets_s`). t_j = the rupture front's travel time from the hypocentre to unit j's centre along
the fault: the straight path in on-fault coordinates (along strike, down dip), at v_r where the fault is deeper than
``z_shallow_km`` and at the slower v_shallow above it (the depth along the path taken linear between its ends).

**Parameters** (:func:`draw`, from a prior params file's ``kinematic`` block; drawn from their own stream
PCG64([seed, index, 2]) so the source draw and the site terms are unchanged). The ranges are cited in
``data/v2/prior/kuril_kamchatka_kinematic.json`` and ``docs/v2/kinematic.md``:

- v_r ~ U[1.5, 2.5] km/s per event below 15 km;
- v_shallow ~ U[1.0, 1.5] km/s (not above v_r) at 5-15 km, the slow near-trench domain;
- T_r = 2.03e-9 M0^(1/3) s (M0 in dyne cm; Somerville et al. 1999) times a log-normal factor, the same at every unit.

**Off by default.** The zone's params file has no ``kinematic`` block, so :func:`draw` returns None and every caller
gets the instantaneous wave, byte for byte. Only a variant params file switches it on.

The one entry point for station signals, used by the catalogue's outcomes and by the episode generator::

    x = kinematic.station_series(store, basis, scenario, kind, rows, kin)

``scenario`` is a ``prior.Scenario`` or any mapping with ``units``, ``slip_m``, ``hypo_unit``, ``hypo_lat``,
``hypo_lon`` and ``hypo_depth_km``; ``kin`` is a :class:`Kinematics` or None (instantaneous). It returns
(len(rows), n_t) in float64, deterministic (elementwise numpy, a fixed order).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np

from . import faults

KIN_STREAM = 2                       # PCG64([seed, index, KIN_STREAM]); catalogue.SITE_STREAM is 1
KM_PER_DEG = math.pi * 6371.0 / 180.0


@dataclass(frozen=True)
class Kinematics:
    """One scenario's rupture timing. ``v_r_km_s = inf`` and ``rise_s = 0``: the instantaneous source."""
    v_r_km_s: float                  # rupture speed where the fault is deeper than z_shallow_km
    v_shallow_km_s: float            # rupture speed above it
    rise_s: float                    # slip duration at each unit (boxcar slip rate); 0 = a step
    z_shallow_km: float = 15.0

    def to_json(self) -> dict:
        return asdict(self)


INSTANTANEOUS = Kinematics(math.inf, math.inf, 0.0)


def enabled(params: dict) -> bool:
    return bool(params.get("kinematic", {}).get("enabled", False))


def rise_time_s(m0_nm: float, coef: float) -> float:
    """Self-similar rise time T_r = coef * M0^(1/3), M0 in dyne cm (Somerville et al. 1999: coef = 2.03e-9)."""
    return float(coef) * (float(m0_nm) * 1e7) ** (1.0 / 3.0)


def draw(params: dict, seed: int, index: int, m0_nm: float) -> Kinematics | None:
    """The kinematic parameters of scenario (seed, index), or None when the params file does not enable them."""
    if not enabled(params):
        return None
    k = params["kinematic"]
    rng = np.random.Generator(np.random.PCG64([int(seed), int(index), KIN_STREAM]))
    v_lo, v_hi = k["v_r_km_s"]
    s_lo, s_hi = k["v_shallow_km_s"]
    v_r = float(v_lo + (v_hi - v_lo) * rng.random())
    v_sh = min(v_r, float(s_lo + (s_hi - s_lo) * rng.random()))
    rise = rise_time_s(m0_nm, k["rise_time"]["coef"]) * math.exp(float(k["rise_time"]["sigma_ln"])
                                                                 * float(rng.standard_normal()))
    return Kinematics(round(v_r, 6), round(v_sh, 6), round(rise, 4), float(k["z_shallow_km"]))


# ------------------------------------------------------------------ onsets

def _field(sc, name: str):
    return sc[name] if isinstance(sc, Mapping) else getattr(sc, name)


def hypocentre_on_fault(basis: faults.Basis, hypo_unit: int, lat: float, lon: float, depth_km: float
                        ) -> tuple[float, float]:
    """(along, down-dip) km of a point of unit ``hypo_unit``: the unit centre's coordinates plus the point's offset
    projected on the unit's strike and down-dip directions."""
    u = basis.sources[int(hypo_unit)]
    de = (lon - u.lon) * KM_PER_DEG * math.cos(math.radians(u.lat))
    dn = (lat - u.lat) * KM_PER_DEG
    dz = depth_km - u.depth_km
    st, dp = math.radians(u.strike), math.radians(u.dip)
    along = de * math.sin(st) + dn * math.cos(st)
    # down dip: horizontally towards strike + 90 deg by cos(dip), downwards by sin(dip)
    down = math.cos(dp) * (de * math.cos(st) - dn * math.sin(st)) + math.sin(dp) * dz
    return u.along_km + along, u.downdip_km + down


def _shallow_fraction(z0: float, z1: float, zs: float) -> float:
    """Share of a straight path with depth linear from z0 to z1 that lies above zs."""
    if z0 >= zs and z1 >= zs:
        return 0.0
    if z0 < zs and z1 < zs:
        return 1.0
    f = (zs - z0) / (z1 - z0)            # where the path crosses zs
    return f if z0 < zs else 1.0 - f


def unit_onsets_s(basis: faults.Basis, scenario, kin: Kinematics) -> np.ndarray:
    """Rupture onset (s after the origin) of each of the scenario's units: on-fault straight-path travel time from the
    hypocentre at v_r below ``z_shallow_km`` and v_shallow above it. All zeros for an infinite v_r."""
    units = [int(k) for k in _field(scenario, "units")]
    if math.isinf(kin.v_r_km_s) and math.isinf(kin.v_shallow_km_s):
        return np.zeros(len(units))
    zh = float(_field(scenario, "hypo_depth_km"))
    ah, dh = hypocentre_on_fault(basis, int(_field(scenario, "hypo_unit")), float(_field(scenario, "hypo_lat")),
                                 float(_field(scenario, "hypo_lon")), zh)
    out = np.zeros(len(units))
    for n, k in enumerate(units):
        u = basis.sources[k]
        d = math.hypot(u.along_km - ah, u.downdip_km - dh)
        f = _shallow_fraction(zh, u.depth_km, kin.z_shallow_km)
        out[n] = d * (f / kin.v_shallow_km_s + (1.0 - f) / kin.v_r_km_s)
    return out


# ------------------------------------------------------------------ time-shifted superposition

def _hat_cdf(x: np.ndarray) -> np.ndarray:
    """Integral from -inf to x of the hat function max(0, 1 - |y|)."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= -1.0, 0.0, np.where(x <= 0.0, 0.5 * (x + 1.0) ** 2,
                                             np.where(x <= 1.0, 1.0 - 0.5 * (1.0 - x) ** 2, 1.0)))


def lag_weights(onset_s: float, rise_s: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Whole-sample lags j and weights w_j (summing to 1) such that sum_j w_j G[i - j] is the linear interpolant of G
    convolved with a unit boxcar on [onset, onset + rise] (a pure delay when rise = 0)."""
    a = float(onset_s) / dt
    if rise_s <= 0.0:
        j0 = math.floor(a)
        f = a - j0
        if f == 0.0:
            return np.array([j0]), np.array([1.0])
        return np.array([j0, j0 + 1]), np.array([1.0 - f, f])
    b = a + float(rise_s) / dt
    j = np.arange(math.floor(a) - 1, math.ceil(b) + 2)
    w = (_hat_cdf(b - j) - _hat_cdf(a - j)) / (b - a)
    keep = w > 0.0
    return j[keep], w[keep]


def shifted_superposition(G_units: np.ndarray, slip: np.ndarray, onsets_s: np.ndarray, rise_s: float, dt: float
                          ) -> np.ndarray:
    """sum_k slip_k (G_k * h_k) for unit series G_units (n_units, n_rec, n_t), on the series' own time grid (samples
    before a unit's onset are 0). The array form of :func:`station_series`."""
    by_lag: dict[int, list[tuple[int, float]]] = {}
    for k, (s, t0) in enumerate(zip(slip, onsets_s, strict=True)):
        js, ws = lag_weights(float(t0), rise_s, dt)
        for j, w in zip(js, ws, strict=True):
            by_lag.setdefault(int(j), []).append((k, float(s) * float(w)))
    n_t = G_units.shape[-1]
    out = np.zeros(G_units.shape[1:], dtype=np.float64)
    for j in sorted(by_lag):
        if j >= n_t:
            continue
        acc = np.zeros(G_units.shape[1:], dtype=np.float64)
        for k, c in by_lag[j]:
            acc += c * G_units[k].astype(np.float64)
        out[..., j:] += acc[..., :n_t - j]
    return out


def station_series(store, basis: faults.Basis, scenario, kind: str, rows=None, kin: Kinematics | None = None, *,
                   dynamic: bool = False, unit_rows: Mapping[int, int] | None = None) -> np.ndarray:
    """The scenario's noise-free wave at the store's receivers of ``kind`` (``rows``: a subset), (n_rows, n_t) float64.

    ``kin`` None (the default prior) or :data:`INSTANTANEOUS`: exactly ``store.series_sparse(units, slip_m, ...)``.
    Otherwise the time-shifted superposition with onsets from :func:`unit_onsets_s` and the rise time ``kin.rise_s``:
    one ``series_sparse`` per whole-minute lag, shifted and summed in increasing lag order.

    ``dynamic``: each unit's coseismic offset (its sample at the origin) is removed before the shift, as a
    bottom-pressure sensor riding the seafloor sees it; add the instantaneous offset back for a record that starts
    with it. ``unit_rows``: basis unit index -> store row, for a sub-store (None: the rows are the basis indices). The
    scenario's ``units`` are always basis indices (the onsets need the fault geometry)."""
    units = [int(k) for k in _field(scenario, "units")]
    slip = [float(s) for s in _field(scenario, "slip_m")]
    srows = units if unit_rows is None else [int(unit_rows[k]) for k in units]

    def sup(uu, cc):
        x = store.series_sparse(uu, cc, kind, rows)
        return x - x[..., :1] if dynamic else x

    if kin is None or kin == INSTANTANEOUS:
        return sup(srows, slip)
    dt = float(store.t_s[1] - store.t_s[0])
    onsets = unit_onsets_s(basis, scenario, kin)
    by_lag: dict[int, tuple[list[int], list[float]]] = {}
    for k, s, t0 in zip(srows, slip, onsets, strict=True):
        js, ws = lag_weights(float(t0), kin.rise_s, dt)
        for j, w in zip(js, ws, strict=True):
            uu, cc = by_lag.setdefault(int(j), ([], []))
            uu.append(k)
            cc.append(s * float(w))
    if not by_lag:
        return sup(srows, slip)
    n_t = store.t_s.size
    out = None
    for j in sorted(by_lag):
        acc = sup(*by_lag[j])
        if out is None:
            out = np.zeros_like(acc)
        if j < n_t:
            out[..., j:] += acc[..., :n_t - j]
    return out
