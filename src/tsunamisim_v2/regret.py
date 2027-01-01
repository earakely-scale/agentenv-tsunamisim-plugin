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

# ---------------------------------------------------------------- V3's main score (decided 2026-12-29)
# One number per task, computed when the task ends, from the regret above over the task's scored minutes (V3's
# minute-2 cut applies to the agent and to idle alike):
#     score = clip(1 - R_agent / max(R_idle, IDLE_FLOOR), 0, 1)
# 1 for the oracle's Bayes action (R = 0); 0 for idle wherever R_idle >= IDLE_FLOOR, and 1 - R_idle where idle costs
# less than that in expected regret. An agent better than the oracle cannot exist in this measure (R >= 0), so 1 is
# the ceiling. The raw value before the clip is kept beside it: the clip hides how much worse than idle an agent is.
SCORE_VERSION = "v3-score-1"
IDLE_FLOOR = 1.0             # deaths-equivalent: the denominator never falls below one death's expected cost
IDLE_CUTOFF = 0.7            # a task stays in the main set unless doing nothing scores more than 0.3: R_idle < 0.7


def task_score(r: float, r_idle: float) -> dict:
    """The main score of one task: ``score`` in [0, 1] and ``score_raw`` = 1 - R / max(R_idle, IDLE_FLOOR) before
    the clip (<= 1; negative when the agent's regret exceeds the denominator). ``r`` and ``r_idle`` are regrets over
    the same scored minutes, in deaths-equivalent."""
    r, r_idle = float(r), float(r_idle)
    if not (math.isfinite(r) and math.isfinite(r_idle)) or r < -1e-9 or r_idle < -1e-9:
        raise ValueError(f"regrets must be finite and non-negative (R {r}, R_idle {r_idle})")
    raw = 1.0 - max(r, 0.0) / max(r_idle, IDLE_FLOOR)
    return {"score": min(1.0, max(0.0, raw)), "score_raw": raw}


# The one label minute a task's score may leave out: minute 2, where a V3 label with the seismic desk starts a minute
# before the first page of any session (V1's Session, the v3s1 runner and every reference start at minute 3).
CUT_MINUTE_S = 120.0


def minutes_cut(grid: np.ndarray, t_grid: np.ndarray, origin: float) -> int | None:
    """How many of a label's first minutes (``t_grid``, the label's origin ``origin``) a task's scored minutes
    (``grid``) leave out: 0 when they are the label's; 1 when they are the label's from its second minute on and that
    first minute is minute 2 (``CUT_MINUTE_S``); None for anything else."""
    grid = np.asarray(grid, np.float64)
    tg = np.asarray(t_grid, np.float64)
    if grid.shape == tg.shape and np.array_equal(grid, tg):
        return 0
    if (tg.size > 1 and abs(float(tg[0]) - float(origin) - CUT_MINUTE_S) < 1e-6 and grid.shape == tg[1:].shape
            and np.array_equal(grid, tg[1:])):
        return 1
    return None


def log_cut(log: dict, t_grid: np.ndarray, origin: float) -> int:
    """``minutes_cut`` for a log's scored minutes (``scoring.minute_grid`` of its t_start and horizon) against a label
    (``t_grid``, ``origin``): 0, or 1 for a v3s1 log on a label from minute 2. Any other difference raises, with
    ``log_regret``'s message. Shared by score-logs (``v2_season_report.log_minutes``) and the Space's regret."""
    from tsunamisim_core.data import iso_to_epoch

    grid = scoring.minute_grid(iso_to_epoch(log["t_start_utc"]), iso_to_epoch(log["horizon_utc"]))
    k = minutes_cut(grid, t_grid, origin)
    if k is None:
        raise ValueError(f"{log['event']['event_id']}: the log's scored minutes ({log['t_start_utc']} to "
                         f"{log['horizon_utc']}) differ from the oracle's")
    return k


def scored_regret(ec: np.ndarray, t_grid: np.ndarray, origin: float, grid: np.ndarray, levels: np.ndarray) -> dict:
    """A task's regret and idle's over its scored minutes ``grid`` (the label's EC [Z, 4, T] on ``t_grid``, cut by
    ``minutes_cut``), and the main score: {R, R_idle, minutes_cut, score, score_raw}. ``levels`` [Z, len(grid)]."""
    k = minutes_cut(grid, t_grid, origin)
    if k is None:
        raise ValueError("the task's scored minutes differ from its label's")
    e = np.asarray(ec, np.float64)[:, :, k:]
    r = regret_of_levels(e, levels)["R"]
    r_idle = regret_of_levels(e, np.zeros((e.shape[0], e.shape[2]), np.int8))["R"] if e.shape[2] else 0.0
    return {"R": r, "R_idle": r_idle, "minutes_cut": k, **task_score(r, r_idle)}


def in_main_set(r_idle: float) -> bool:
    """Whether a task stays in the main set: idle's score is at most 0.3, that is R_idle >= IDLE_CUTOFF (compared on
    R_idle itself, so the cutoff is exact: R_idle = 0.7 stays, anything below goes)."""
    return float(r_idle) >= IDLE_CUTOFF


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
