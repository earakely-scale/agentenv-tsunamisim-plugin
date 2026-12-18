"""The verifier (contract section 7): cost per zone, minute and threshold, vectorised over zones x minutes x thresholds,
in deaths-equivalent (de; decision D2, docs/weights-d2.md).

c_z(t) = sum_k [ M_zk m_zk(t) 1(Y_zk >= th_k) 1(l_z(t) < k) + (A_zk / 60) 1(not ok_zk(t)) 1(l_z(t) >= k) ]

M_zk is the de of a full miss of threshold k at zone z (one event) and A_zk the de of one needless zone-hour at level
>= k, as an increment over level k - 1; both are read from data/v1/zones.json (`M_de`, `A_de_per_hour`, written by
scripts/derive_weights.py --write-zones). The miss density m is normalised so that a zone never warned pays exactly
M_zk (with at least an hour of lead after the page):

m_zk(t) = BETA [F(L) - F(L - 1)] for t < T_z, with lead L = (T_z - t) / 60 min (the time-to-safety density integrated
over the minute, so a level in place L minutes before arrival protects BETA F(L));
m_zk(t) = (1 - BETA) / N_post(z,k) for each scored minute T_z <= t <= T_end(z,k), N_post(z,k) being the number of such
minutes on the episode's grid; 0 after. ok_zk(t) = 1(Y_zk >= th_k and t <= T_end(z,k)).

Only observed zones are scored; a censored zone scores only the thresholds its reading established (Y_zk >= th_k),
and nothing after its gauge was lost + 1 h; a threshold whose reading lies inside the gauge's noise band (truth.json
`threshold_scored`, |Y_zk - th_k| < 3 x qc_hf_sigma) is not scored at all: neither a miss nor a false alarm."""

from __future__ import annotations

import math

import numpy as np

from .data import iso_to_epoch

THETA = np.array([0.3, 1.0, 3.0])
TEND_KEYS = ("0.3", "1", "3")
# The share of a full miss that only a level in place before arrival can avoid (decision D2, docs/weights-d2.md
# section 2; the rest is spread over the post-arrival window). scripts/derive_weights.py checks that its input matches.
BETA = 0.5
# Time-to-safety: cumulative departure share by lead minutes (Miyagi 2025), piecewise linear, 60-min support.
F_KNOTS_MIN = np.array([0.0, 15.0, 30.0, 60.0])
F_KNOTS_VAL = np.array([0.0, 0.393, 0.754, 1.0])
# Per-zone cost fields in zones.json: M_de [3] (de per full miss of threshold k), A_de_per_hour [3] (de per needless
# zone-hour at level >= k, over level k - 1).
COST_FIELDS = ("M_de", "A_de_per_hour")
# Costs are de; reported to 1e-9 de (an advisory miss at a small zone is about 4e-4 de).
NDIGITS = 9
# v1a-2: censored zones are not scored after their gauge is lost (+1 h).
# v1b-1: noise band (decision Q7b): a threshold is not scored for a zone whose reading lies within 3 x the gauge's
#        high-frequency noise of it (truth.json `threshold_scored`, truth version v1b-1).
# v1c-1: decision D2 adopted (2026-12-17): costs in deaths-equivalent from per-zone, per-threshold coefficients in
#        zones.json (M_de, A_de_per_hour) in place of P_z w_k and alpha_k, and the normalised miss density (BETA).
SCORING_VERSION = "v1c-1"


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


def truth_arrays(zone_ids: list[str], truth: dict | None, horizon: float = np.inf):
    """Per-zone arrays from truth.json: scored mask [Z,K], Y [Z,K], T_z [Z], T_end [Z,K] (epoch; NaN when null)."""
    nz = len(zone_ids)
    Y = np.zeros((nz, 3))
    tz = np.full(nz, np.inf)
    tend = np.full((nz, 3), np.nan)
    observed = np.zeros(nz, dtype=bool)
    censored = np.zeros(nz, dtype=bool)
    noise_ok = np.ones((nz, 3), dtype=bool)   # False: the reading is inside the gauge's noise band (not scored)
    tlost = np.full(nz, np.inf)   # censored zones: nothing is scored after the gauge was lost + 1 h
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
            "scored": scored, "noise_ok": noise_ok, "notes": notes, "tlost": tlost}


def _cost_vector(z: dict, key: str) -> list[float]:
    v = z.get(key)
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError(f"zone {z.get('zone_id')}: {key} must be a list of 3 numbers (zones.json, decision D2)")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
            raise ValueError(f"zone {z.get('zone_id')}: {key} must hold finite numbers >= 0, got {v!r}")
        out.append(float(x))
    return out


def cost_arrays(zone_ids: list[str], costs) -> tuple[np.ndarray, np.ndarray]:
    """The cost coefficients [Z,3] of `zone_ids`: M (de per full miss of threshold k) and A (de per needless zone-hour
    at level >= k, over level k - 1). `costs` is the zone list of zones.json, or a mapping zone_id -> zone dict, each
    with `M_de` and `A_de_per_hour`. There is no default: every zone scored must carry its coefficients."""
    if costs is None:
        raise ValueError("the scorer needs each zone's M_de and A_de_per_hour (data/v1/zones.json, decision D2)")
    by_id = costs if isinstance(costs, dict) else {z["zone_id"]: z for z in costs}
    M = np.zeros((len(zone_ids), 3))
    A = np.zeros((len(zone_ids), 3))
    for i, zid in enumerate(zone_ids):
        z = by_id.get(zid)
        if z is None:
            raise ValueError(f"no cost coefficients for zone {zid!r}")
        M[i] = _cost_vector({"zone_id": zid, **z}, "M_de")
        A[i] = _cost_vector({"zone_id": zid, **z}, "A_de_per_hour")
    return M, A


def _densities(ta: dict, t_grid: np.ndarray):
    """The parts of the miss density: m_pre [Z,1,T], F(L) - F(L - 1) before T_z (0 elsewhere); post [Z,K,T], the
    scored minutes T_z <= t <= T_end(z,k); and ok [Z,K,T]. Minutes after a censored zone's gauge was lost + 1 h are in
    neither part and count as ok (nothing is scored there)."""
    t = t_grid[None, None, :]
    tz = ta["tz"][:, None, None]
    tend = ta["tend"][:, :, None]
    live = t <= ta["tlost"][:, None, None]
    with np.errstate(invalid="ignore"):
        lead = (tz - t) / 60.0
        pre = t < tz
        m_pre = np.where(pre, F(lead) - F(lead - 1.0), 0.0) * live
        in_win = (~pre) & (t <= np.where(np.isnan(tend), -np.inf, tend))
    post = in_win & live
    ok = (ta["reached"][:, :, None] & (t <= np.where(np.isnan(tend), -np.inf, tend))) | ~live
    return m_pre, post, ok


def _terms(ta: dict, t_grid: np.ndarray, beta: float = BETA):
    """m [Z,K,T], the normalised miss density (BETA of a full miss before arrival through F, 1 - BETA spread evenly over
    the N_post scored minutes of [T_z, T_end(z,k)]), and ok [Z,K,T]."""
    m_pre, post, ok = _densities(ta, t_grid)
    n_post = post.sum(axis=2, keepdims=True)
    m = beta * m_pre + (1.0 - beta) * np.where(post, 1.0 / np.maximum(n_post, 1), 0.0)
    return m, ok


def _r(x: float) -> float:
    return round(float(x), NDIGITS)


def score_levels(zone_ids: list[str], truth: dict | None, t_grid: np.ndarray, levels: np.ndarray, costs,
                 horizon: float | None = None, beta: float = BETA) -> dict:
    """Score a level matrix [Z, T] (ints 0..3) on minutes `t_grid` with the zones' cost coefficients `costs` (see
    cost_arrays). Returns totals and breakdowns in de. `beta` other than BETA is for sensitivity analyses only."""
    levels = np.asarray(levels)
    if levels.shape != (len(zone_ids), t_grid.size):
        raise ValueError(f"levels shape {levels.shape} != {(len(zone_ids), t_grid.size)}")
    hz = horizon if horizon is not None else (t_grid[-1] + 60.0 if t_grid.size else 0.0)
    M, A = cost_arrays(zone_ids, costs)
    ta = truth_arrays(zone_ids, truth, hz)
    m, ok = _terms(ta, t_grid, beta)
    kk = np.arange(1, 4)[None, :, None]
    lv = levels[:, None, :]
    below = lv < kk
    scored = ta["scored"][:, :, None]
    miss = M[:, :, None] * m * ta["reached"][:, :, None] * below * scored
    fa_mask = (~ok) & (~below) & scored
    fa = (A[:, :, None] / 60.0) * fa_mask
    miss_z, fa_z = miss.sum(axis=(1, 2)), fa.sum(axis=(1, 2))
    miss_k, fa_k = miss.sum(axis=(0, 2)), fa.sum(axis=(0, 2))
    fa_zone_min = fa_mask.any(axis=1).sum(axis=1)
    per_zone = {}
    for i, zid in enumerate(zone_ids):
        if not ta["observed"][i]:
            continue
        per_zone[zid] = {"cost": _r(miss_z[i] + fa_z[i]), "miss": _r(miss_z[i]), "fa": _r(fa_z[i]),
                         "fa_zone_hours": round(float(fa_zone_min[i]) / 60.0, 4),
                         "max_level": int(levels[i].max()) if levels.shape[1] else 0}
    per_threshold = {f"{THETA[k]:g}": {"miss": _r(miss_k[k]), "fa": _r(fa_k[k])} for k in range(3)}
    C = float(miss.sum() + fa.sum())
    return {"scoring_version": SCORING_VERSION, "units": "de", "C": _r(C), "miss": _r(miss.sum()),
            "fa": _r(fa.sum()), "fa_zone_hours": round(float(fa_zone_min.sum()) / 60.0, 4),
            "n_minutes": int(t_grid.size), "n_scored_zones": int(ta["observed"].sum()),
            "per_zone": per_zone, "per_threshold": per_threshold, "notes": ta["notes"]}


def zone_minute_cost(zone_ids, truth, t_grid, costs, horizon=None, beta: float = BETA) -> np.ndarray:
    """Cost [Z, 4, T] (de) of holding each level 0..3 at each zone-minute (used by the clairvoyant)."""
    hz = horizon if horizon is not None else (t_grid[-1] + 60.0 if t_grid.size else 0.0)
    M, A = cost_arrays(zone_ids, costs)
    ta = truth_arrays(zone_ids, truth, hz)
    m, ok = _terms(ta, t_grid, beta)
    out = np.zeros((len(zone_ids), 4, t_grid.size))
    for lv in range(4):
        below = (lv < np.arange(1, 4))[None, :, None]
        miss = M[:, :, None] * m * ta["reached"][:, :, None] * below
        fa = (A[:, :, None] / 60.0) * ((~ok) & (~below))
        out[:, lv, :] = ((miss + fa) * ta["scored"][:, :, None]).sum(axis=1)
    return out


def clairvoyant_levels(zone_ids, truth, t_grid, costs, horizon=None) -> np.ndarray:
    """The per-minute cheapest level (ties go to the lower level). C = 0 whenever truth is monotone in k."""
    cost = zone_minute_cost(zone_ids, truth, t_grid, costs, horizon)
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
        out[name] = {"n": len(rs), "C": round(c, 6), "C_idle": round(ci, 6),
                     "S": (round(1.0 - c / ci, 4) if ci > 0 else None),
                     "fa": round(sum(r.get("fa", 0.0) for r in rs), 6),
                     "fa_zone_hours": round(sum(r.get("fa_zone_hours", 0.0) for r in rs), 3)}
    return out


def score_products(zones: list[dict], truth: dict | None, products: list[dict], t_start: float,
                   horizon: float) -> dict:
    """Score a product list on the episode's minute grid, with the idle cost (for skill) and the event's stratum.
    `zones` are zones.json rows: their `M_de` and `A_de_per_hour` are the costs."""
    from .products import level_matrix

    zone_ids = [z["zone_id"] for z in zones]
    grid = minute_grid(t_start, horizon)
    res = score_levels(zone_ids, truth, grid, level_matrix(products, zone_ids, grid), zones, horizon)
    idle = score_levels(zone_ids, truth, grid, np.zeros((len(zone_ids), grid.size), dtype=np.int8), zones, horizon)
    res["C_idle"] = idle["C"]
    res["S_event"] = round(1.0 - res["C"] / idle["C"], 6) if idle["C"] > 0 else None
    res["stratum"] = stratum(truth)
    res["has_truth"] = truth is not None
    return res
