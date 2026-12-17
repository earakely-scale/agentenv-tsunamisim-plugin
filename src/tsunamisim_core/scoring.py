"""The verifier (contract section 7): cost per zone, minute and threshold, vectorised over zones x minutes x thresholds.

c_z(t) = P_z sum_k w_k [ (1 - a_k) m_zk(t) 1(Y_zk >= th_k) 1(l_z(t) < k) + (a_k / 60) 1(not ok_zk(t)) 1(l_z(t) >= k) ]

m_zk(t) = F(L) - F(L - 1) with lead L = (T_z - t) / 60 min for t < T_z (the time-to-safety density integrated over the
minute, so a warning with lead time L protects F(L) of the zone exactly on a minute grid); 1/60 for
T_z <= t <= T_end(z,k); 0 after. ok_zk(t) = 1(Y_zk >= th_k and t <= T_end(z,k)).

Only observed zones are scored; a censored zone scores only the thresholds its reading established (Y_zk >= th_k);
a threshold whose reading lies inside the gauge's noise band (truth.json `threshold_scored`, |Y_zk - th_k| <
3 x qc_hf_sigma) is not scored at all: neither a miss nor a false alarm."""

from __future__ import annotations

import numpy as np

from .data import iso_to_epoch

THETA = np.array([0.3, 1.0, 3.0])
W = np.array([1.0, 1.0, 1.0])
ALPHA = np.array([0.05, 0.005, 0.001])
TEND_KEYS = ("0.3", "1", "3")
# Time-to-safety: cumulative departure share by lead minutes (Miyagi 2025), piecewise linear, 60-min support.
F_KNOTS_MIN = np.array([0.0, 15.0, 30.0, 60.0])
F_KNOTS_VAL = np.array([0.0, 0.393, 0.754, 1.0])
# v1a-2: censored zones are not scored after their gauge is lost (+1 h).
# v1b-1: noise band (decision Q7b): a threshold is not scored for a zone whose reading lies within 3 x the gauge's
#        high-frequency noise of it (truth.json `threshold_scored`, truth version v1b-1).
SCORING_VERSION = "v1b-1"


def F(lead_min: np.ndarray) -> np.ndarray:
    """Cumulative share of the zone safe after `lead_min` minutes of warning (0 at 0, 1 from 60 on)."""
    return np.interp(lead_min, F_KNOTS_MIN, F_KNOTS_VAL, left=0.0, right=1.0)


def minute_grid(t_start: float, horizon: float) -> np.ndarray:
    """Scored minutes: t_start, t_start + 60, ... while t < horizon (each stands for [t, t + 60))."""
    n = max(int(np.floor((horizon - t_start) / 60.0 + 1e-9)), 0)
    return t_start + 60.0 * np.arange(n, dtype=float)


def _tend_key(d: dict, k: str):
    if k in d:
        return d[k]
    for alt in (k + ".0", str(float(k))):
        if alt in d:
            return d[alt]
    return None


def truth_arrays(zone_ids: list[str], truth: dict | None, populations: dict | None = None, horizon: float = np.inf):
    """Per-zone arrays from truth.json: scored mask [Z,K], Y [Z,K], T_z [Z], T_end [Z,K] (epoch; NaN when null), P [Z]."""
    nz = len(zone_ids)
    Y = np.zeros((nz, 3))
    tz = np.full(nz, np.inf)
    tend = np.full((nz, 3), np.nan)
    observed = np.zeros(nz, dtype=bool)
    censored = np.zeros(nz, dtype=bool)
    noise_ok = np.ones((nz, 3), dtype=bool)   # False: the reading is inside the gauge's noise band (not scored)
    tlost = np.full(nz, np.inf)   # censored zones: nothing is scored after the gauge was lost + 1 h
    pop = np.array([(populations or {}).get(z, 1.0) for z in zone_ids], dtype=float)
    notes = []
    zt = (truth or {}).get("zones", {})
    for i, zid in enumerate(zone_ids):
        z = zt.get(zid)
        if not z or not z.get("observed"):
            continue
        observed[i] = True
        censored[i] = bool(z.get("censored", False))
        if censored[i]:
            tl = iso_to_epoch(z.get("t_lost"))
            if tl is not None:
                tlost[i] = tl + 3600.0
        h2 = z.get("H2")
        zz = z.get("Z")
        Y[i] = [h2 if h2 is not None else 0.0, zz if zz is not None else 0.0, zz if zz is not None else 0.0]
        t = iso_to_epoch(z.get("T_z"))
        tz[i] = t if t is not None else np.inf
        te = z.get("T_end") or {}
        for k, key in enumerate(TEND_KEYS):
            v = iso_to_epoch(_tend_key(te, key))
            tend[i, k] = np.nan if v is None else v
        flags = z.get("threshold_scored") or {}
        for k, key in enumerate(TEND_KEYS):
            v = _tend_key(flags, key)
            noise_ok[i, k] = True if v is None else bool(v)
        for k in range(3):
            if Y[i, k] >= THETA[k] and np.isnan(tend[i, k]):
                tend[i, k] = horizon
                notes.append(f"{zid}: Y >= {THETA[k]} but T_end null; using the horizon")
        if not np.isfinite(tz[i]) and (Y[i] >= THETA).any():
            notes.append(f"{zid}: threshold reached but T_z missing")
    reached = Y >= THETA[None, :]
    scored = observed[:, None] & np.where(censored[:, None], reached, True) & noise_ok
    return {"Y": Y, "reached": reached, "tz": tz, "tend": tend, "observed": observed, "censored": censored,
            "scored": scored, "noise_ok": noise_ok, "P": pop, "notes": notes, "tlost": tlost}


def _terms(ta: dict, t_grid: np.ndarray):
    """m [Z,K,T] and ok [Z,K,T]."""
    t = t_grid[None, None, :]
    tz = ta["tz"][:, None, None]
    tend = ta["tend"][:, :, None]
    with np.errstate(invalid="ignore"):
        lead = (tz - t) / 60.0
        pre = t < tz
        m_pre = np.where(pre, F(lead) - F(lead - 1.0), 0.0)
        in_win = (~pre) & (t <= np.where(np.isnan(tend), -np.inf, tend))
    live = t <= ta["tlost"][:, None, None]
    m = (m_pre + np.where(in_win, 1.0 / 60.0, 0.0)) * live
    ok = (ta["reached"][:, :, None] & (t <= np.where(np.isnan(tend), -np.inf, tend))) | ~live
    return m, ok


def score_levels(zone_ids: list[str], truth: dict | None, t_grid: np.ndarray, levels: np.ndarray,
                 populations: dict | None = None, horizon: float | None = None) -> dict:
    """Score a level matrix [Z, T] (ints 0..3) on minutes `t_grid`. Returns totals and breakdowns (cost units)."""
    levels = np.asarray(levels)
    if levels.shape != (len(zone_ids), t_grid.size):
        raise ValueError(f"levels shape {levels.shape} != {(len(zone_ids), t_grid.size)}")
    hz = horizon if horizon is not None else (t_grid[-1] + 60.0 if t_grid.size else 0.0)
    ta = truth_arrays(zone_ids, truth, populations, hz)
    m, ok = _terms(ta, t_grid)
    kk = np.arange(1, 4)[None, :, None]
    lv = levels[:, None, :]
    below = lv < kk
    P = ta["P"][:, None, None]
    scored = ta["scored"][:, :, None]
    miss = P * W[None, :, None] * (1.0 - ALPHA[None, :, None]) * m * ta["reached"][:, :, None] * below * scored
    fa_mask = (~ok) & (~below) & scored
    fa = P * W[None, :, None] * (ALPHA[None, :, None] / 60.0) * fa_mask
    miss_z, fa_z = miss.sum(axis=(1, 2)), fa.sum(axis=(1, 2))
    miss_k, fa_k = miss.sum(axis=(0, 2)), fa.sum(axis=(0, 2))
    fa_zone_min = fa_mask.any(axis=1).sum(axis=1)
    per_zone = {}
    for i, zid in enumerate(zone_ids):
        if not ta["observed"][i]:
            continue
        per_zone[zid] = {"cost": round(float(miss_z[i] + fa_z[i]), 6), "miss": round(float(miss_z[i]), 6),
                         "fa": round(float(fa_z[i]), 6), "fa_zone_hours": round(float(fa_zone_min[i]) / 60.0, 4),
                         "max_level": int(levels[i].max()) if levels.shape[1] else 0}
    per_threshold = {f"{THETA[k]:g}": {"miss": round(float(miss_k[k]), 6), "fa": round(float(fa_k[k]), 6)}
                     for k in range(3)}
    C = float(miss.sum() + fa.sum())
    return {"scoring_version": SCORING_VERSION, "C": round(C, 6), "miss": round(float(miss.sum()), 6),
            "fa": round(float(fa.sum()), 6), "fa_zone_hours": round(float(fa_zone_min.sum()) / 60.0, 4),
            "n_minutes": int(t_grid.size), "n_scored_zones": int(ta["observed"].sum()),
            "per_zone": per_zone, "per_threshold": per_threshold, "notes": ta["notes"]}


def zone_minute_cost(zone_ids, truth, t_grid, populations=None, horizon=None) -> np.ndarray:
    """Cost [Z, 4, T] of holding each level 0..3 at each zone-minute (used by the clairvoyant)."""
    hz = horizon if horizon is not None else (t_grid[-1] + 60.0 if t_grid.size else 0.0)
    ta = truth_arrays(zone_ids, truth, populations, hz)
    m, ok = _terms(ta, t_grid)
    out = np.zeros((len(zone_ids), 4, t_grid.size))
    for lv in range(4):
        below = (lv < np.arange(1, 4))[None, :, None]
        miss = W[None, :, None] * (1.0 - ALPHA[None, :, None]) * m * ta["reached"][:, :, None] * below
        fa = W[None, :, None] * (ALPHA[None, :, None] / 60.0) * ((~ok) & (~below))
        out[:, lv, :] = ta["P"][:, None] * ((miss + fa) * ta["scored"][:, :, None]).sum(axis=1)
    return out


def clairvoyant_levels(zone_ids, truth, t_grid, populations=None, horizon=None) -> np.ndarray:
    """The per-minute cheapest level (ties go to the lower level). C = 0 whenever truth is monotone in k."""
    cost = zone_minute_cost(zone_ids, truth, t_grid, populations, horizon)
    return np.argmin(cost + 1e-12 * np.arange(4)[None, :, None], axis=1).astype(np.int8)


def stratum(truth: dict | None) -> str:
    """threat: some observed zone reached 1 m; advisory: max 0.3-1 m; null: all < 0.3 m."""
    zmax, hmax = 0.0, 0.0
    for z in (truth or {}).get("zones", {}).values():
        if not z.get("observed"):
            continue
        zmax = max(zmax, z.get("Z") or 0.0)
        hmax = max(hmax, z.get("H2") or 0.0)
    if zmax >= 1.0:
        return "threat"
    if hmax >= 0.3:
        return "advisory"
    return "null"


def skill(rows: list[dict]) -> dict:
    """Pooled skill over events. Each row needs C, C_idle and stratum. S = 1 - sum C / sum C_idle; null events
    (C_idle = 0) contribute only their false-alarm cost, reported separately."""
    out = {}
    groups = {"overall": rows}
    for s in ("threat", "advisory", "null"):
        groups[s] = [r for r in rows if r.get("stratum") == s]
    for name, rs in groups.items():
        c = sum(r["C"] for r in rs)
        ci = sum(r["C_idle"] for r in rs)
        out[name] = {"n": len(rs), "C": round(c, 4), "C_idle": round(ci, 4),
                     "S": (round(1.0 - c / ci, 4) if ci > 0 else None),
                     "fa": round(sum(r.get("fa", 0.0) for r in rs), 4),
                     "fa_zone_hours": round(sum(r.get("fa_zone_hours", 0.0) for r in rs), 3)}
    return out


def score_products(zones: list[dict], truth: dict | None, products: list[dict], t_start: float,
                   horizon: float) -> dict:
    """Score a product list on the episode's minute grid, with the idle cost (for skill) and the event's stratum."""
    from .products import level_matrix

    zone_ids = [z["zone_id"] for z in zones]
    pops = {z["zone_id"]: float(z.get("population", 1.0)) for z in zones}
    grid = minute_grid(t_start, horizon)
    res = score_levels(zone_ids, truth, grid, level_matrix(products, zone_ids, grid), pops, horizon)
    idle = score_levels(zone_ids, truth, grid, np.zeros((len(zone_ids), grid.size), dtype=np.int8), pops, horizon)
    res["C_idle"] = idle["C"]
    res["S_event"] = round(1.0 - res["C"] / idle["C"], 6) if idle["C"] > 0 else None
    res["stratum"] = stratum(truth)
    res["has_truth"] = truth is not None
    return res
