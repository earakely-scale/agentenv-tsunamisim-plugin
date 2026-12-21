"""Tier-1 regret: how much worse a policy's warning levels are than the Bayes action of the exact posterior, in the
posterior's own expected cost (docs/v2/oracle.md; docs/v2/PLAN.md, "Scoring").

For one episode the oracle gives EC[z, l, t], the posterior expected V1 cost (v1c-1, de) of holding level l at zone
z in scored minute t given everything visible by t. A policy's level matrix L [Z, T] (from its episode log: V1's
products, each counting from its issue time) has regret

    R = sum over z, t of EC[z, L(z, t), t] - min_l EC[z, l, t]   >= 0,

zero for the Bayes policy. A season pools: rho(pi) = sum R(pi) / sum R(R0), R0 the idle policy (always level 0).
The realised cost (V1's scorer against the episode's truth) is reported beside it; its season mean should agree with
the mean posterior expected cost of the same levels (a check of the oracle, not a score).

numpy only. Totals are accumulated in float64 in zone-then-minute order (deterministic).
"""

from __future__ import annotations

import math

import numpy as np

from tsunamisim_core import scoring
from tsunamisim_core.products import level_matrix

from . import oracle as O

REGRET_VERSION = "v2-regret-1"


def levels_from_log(log: dict, zone_ids: list[str], t_grid: np.ndarray) -> np.ndarray:
    """int8 [Z, T]: the levels a V1 episode log held at each scored minute (``products.level_matrix``)."""
    from tsunamisim_core.logs import products_from_log

    return level_matrix(products_from_log(log), zone_ids, t_grid)


def log_regret(log: dict, ec: np.ndarray, zone_ids: list[str], t_grid: np.ndarray) -> dict:
    """Regret of a V1 episode log from any driver (a reference policy, or a model run by scripts/run_episode.py)
    against the episode's EC [Z, 4, T]: ``regret_of_levels`` plus the level matrix. The log must be on the oracle's
    clock: the scored minutes of its t_start and horizon (``scoring.minute_grid``) are the oracle's t_grid."""
    from tsunamisim_core.data import iso_to_epoch

    grid = scoring.minute_grid(iso_to_epoch(log["t_start_utc"]), iso_to_epoch(log["horizon_utc"]))
    t_grid = np.asarray(t_grid, np.float64)
    if grid.shape != t_grid.shape or not np.array_equal(grid, t_grid):
        raise ValueError(f"{log['event']['event_id']}: the log's scored minutes ({log['t_start_utc']} to "
                         f"{log['horizon_utc']}) differ from the oracle's")
    lv = levels_from_log(log, zone_ids, t_grid)
    return {**regret_of_levels(ec, lv), "levels": lv}


def regret_of_levels(ec: np.ndarray, levels: np.ndarray) -> dict:
    """Regret of a level matrix [Z, T] against expected costs EC [Z, 4, T]: total, per zone, and the policy's and the
    Bayes action's expected costs."""
    ec = np.asarray(ec, np.float64)
    lv = np.asarray(levels, np.int64)
    if lv.shape != (ec.shape[0], ec.shape[2]):
        raise ValueError(f"levels shape {lv.shape} != {(ec.shape[0], ec.shape[2])}")
    if lv.size and (lv.min() < 0 or lv.max() > 3):
        raise ValueError("levels must be 0..3")
    held = np.take_along_axis(ec, lv[:, None, :], axis=1)[:, 0, :]
    best = ec.min(axis=1)
    per_zone = (held - best).sum(axis=1)
    return {"R": float(per_zone.sum()), "per_zone": per_zone, "EC_policy": float(held.sum()),
            "EC_bayes": float(best.sum()), "n_minutes_off_bayes": int((held > best + 1e-15).sum())}


def episode_regret(res: O.OracleResult, levels_by_policy: dict[str, np.ndarray], w: O.Weights) -> dict:
    """Regret of each policy's level matrix in one episode, plus the Bayes action's levels (``bayes``)."""
    ec = res.ec(w)
    out = {"bayes_levels": O.bayes_levels(ec), "EC_bayes": float(ec.min(axis=1).sum()), "policies": {}}
    for name, lv in levels_by_policy.items():
        r = regret_of_levels(ec, lv)
        out["policies"][name] = {"R": r["R"], "EC": r["EC_policy"], "n_minutes_off_bayes": r["n_minutes_off_bayes"]}
    return out


def realised_cost(levels: np.ndarray, truth: dict | None, zones: list[dict], t_grid: np.ndarray,
                  horizon: float) -> float:
    """V1's realised cost (``scoring.score_levels``, de) of a level matrix against the episode's truth."""
    zone_ids = [z["zone_id"] for z in zones]
    return float(scoring.score_levels(zone_ids, truth, t_grid, levels, zones, horizon)["C"])


def rho(rows: list[dict], policies: list[str], baseline: str = "R0") -> dict:
    """Pooled regret ratios over a season: rows are {policy: R}; rho(pi) = sum R(pi) / sum R(baseline), with the
    delta-method standard error of a ratio of sums (episodes independent)."""
    base = np.array([r[baseline] for r in rows], np.float64)
    sb = float(base.sum())
    out = {"n": len(rows), "baseline": baseline, "R_baseline": sb, "rho": {}, "rho_se": {}, "R": {}}
    for p in policies:
        x = np.array([r[p] for r in rows], np.float64)
        sx = float(x.sum())
        out["R"][p] = sx
        if sb <= 0:
            out["rho"][p] = None
            out["rho_se"][p] = None
            continue
        q = sx / sb
        n = len(rows)
        d = x - q * base
        se = math.sqrt(n / (n - 1) * float(np.sum(d * d))) / sb if n > 1 else None
        out["rho"][p] = q
        out["rho_se"][p] = se
    return out


def calibration_of_cost(rows: list[dict]) -> dict:
    """Agreement of realised with posterior expected cost over a season: rows hold {"C": realised, "EC": expected}
    for the same levels. Under a correct oracle E[C - EC] = 0; returns the mean difference, its standard error and
    the z-score."""
    c = np.array([r["C"] for r in rows], np.float64)
    e = np.array([r["EC"] for r in rows], np.float64)
    d = c - e
    n = d.size
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
    return {"n": int(n), "mean_C": float(c.mean()) if n else math.nan, "mean_EC": float(e.mean()) if n else math.nan,
            "mean_diff": float(d.mean()) if n else math.nan, "se": se,
            "z": float(d.mean() / se) if n > 1 and se > 0 else math.nan,
            "ratio": float(c.sum() / e.sum()) if n and e.sum() > 0 else math.nan}


# ---------------------------------------------------------------- the oracle's standard-error certificate

SE_TOL = 0.015               # decision 8: SE <= 0.015 on every scored probability
CERT_KEYS = ("a1", "a2", "a3", "b", "p")


def se_certificate(tables: dict, tol: float = SE_TOL) -> dict:
    """The Monte Carlo standard error of an importance-sampled oracle (continuous truth, decision 8), per
    (zone, threshold, minute) cell, against ``tol``.

    The tables' delta-method SE of p is exactly 0 when the weights collapse onto one catalogue row, which is the
    worst case, not the best. So a cell's SE is the larger of that and a smoothed Kish bound sqrt(q~(1 - q~) / ESS),
    with q the cell's probability closest to 1/2 among a1, a2, a3, b and p, and q~ = (q ESS + 1/2) / (ESS + 1)
    (one pseudo-observation split evenly), which stays positive at ESS = 1. A cell passes if that SE <= tol."""
    ess = np.asarray(tables["ess"], np.float64)[None, None, :]
    q = np.stack([np.asarray(tables[k], np.float64) for k in CERT_KEYS])
    q = np.take_along_axis(q, np.argmin(np.abs(q - 0.5), axis=0)[None], axis=0)[0]
    qt = (q * ess + 0.5) / (ess + 1.0)
    se = np.maximum(np.asarray(tables["p_se"], np.float64), np.sqrt(qt * (1.0 - qt) / ess))
    ok = se <= tol
    minute_ok = ok.all(axis=(0, 1))
    bad = np.flatnonzero(~minute_ok)
    return {"tol": tol, "all_ok": bool(ok.all()), "share_cells_ok": float(ok.mean()),
            "share_minutes_ok": float(minute_ok.mean()), "first_failing_minute_index": int(bad[0]) if bad.size else None,
            "max_se": float(se.max()), "se_by_minute_max": se.max(axis=(0, 1))}
