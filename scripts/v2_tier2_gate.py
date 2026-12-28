#!/usr/bin/env python3
"""V2 Tier 2's gate (docs/v2/tier2.md, "The gate"): the policies it ranks, their Tier-1 rows, and the power analysis
that sets how many episodes the gate needs (written before any gate run).

The gate (maintainer, 2026-12-23 and 2026-12-24) needs both:
  1. the policies rank the same on Tier 2 as on Tier 1: Kendall tau >= 0.7 over at least 8 policies, same episodes;
  2. the approximate oracle passes V2's release-gate calibration checks on Tier 2 (SBC and late p - hit),
and reports beside them the regret tolerance T2-4 A: the approximate oracle's Bayes action's realised cost on Tier 2
within one episode-cluster se of the exact oracle's on Tier 1, same episodes.

Stages:
  play-t1  GATE_POLICIES through V1's Session on a Tier-1 season (the exact oracle) -> <out>/rows/<episode>.json:
           regret R, expected cost EC and realised cost C per policy (as scripts/v2_season_report.py play).
  power    from Tier-1 rows: the Kendall tau between rankings of episode samples against the number of episodes;
           with the release seasons' SBC and late p - hit standard errors (docs/v2/oracle.md, "The release seasons"):
           the episodes the calibration checks need; the regret tolerance's se -> a JSON report.

Usage (box; a season directory with manifest.json, root/ and oracle/):
  python -I scripts/v2_tier2_gate.py play-t1 --season runs/v2/seasons/m2r2 --out runs/v2/tier2/gate/t1/m2r2 --workers 24
  python -I scripts/v2_tier2_gate.py power --rows runs/v2/tier2/gate/t1/m2r2 --out runs/v2/tier2/gate/power.json
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v2_season_report as SR

from tsunamisim_core import data as D
from tsunamisim_core import references as REF
from tsunamisim_core.logs import episode_log
from tsunamisim_core.session import Session
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG
from tsunamisim_v2 import tier2

GATE_VERSION = "v2-tier2-gate-0"
TAU_MIN = 0.7
MW_SHIFT = 0.3          # R2lo / R2hi read the magnitude tiers at Mw + 0.3 / Mw - 0.3
BAYES_LAG_MIN = 15      # bayes15: the oracle's Bayes action, every change 15 min late


class MagnitudeLow(REF.MagnitudeRule):
    """R2 with every tier threshold 0.3 lower (warns more readily)."""
    name = "R2lo"
    mw_shift = MW_SHIFT


class MagnitudeHigh(REF.MagnitudeRule):
    """R2 with every tier threshold 0.3 higher (warns less readily)."""
    name = "R2hi"
    mw_shift = -MW_SHIFT


class ForecastNoDart(REF.ForecastRule):
    """R3 forecasting from the seismic source alone (forecast(use_dart=false))."""
    name = "R3nd"
    use_dart = False


class BayesLate(SR.BayesPolicy):
    """The oracle's per-minute Bayes action with every level change BAYES_LAG_MIN minutes late (a slow reader of the
    same evidence). On Tier 2 it is the approximate oracle's."""
    name = "bayes15"

    def act(self, s: Session, wake: dict) -> None:
        if wake["turn"] != 1:
            return
        res = O.read_result(self.path)
        grid = REF.minute_grid(s.t_start, s.horizon)
        if not np.array_equal(grid, res.t_grid):
            raise ValueError(f"{s.event_id}: the oracle's minute grid differs from the session's")
        w = O.Weights.from_zones(s.zones, res.zone_ids)
        L = O.bayes_levels(res.ec(w))
        pos = {z: i for i, z in enumerate(res.zone_ids)}
        L = L[[pos[z] for z in s.zone_ids]]
        late = np.zeros_like(L)
        late[:, BAYES_LAG_MIN:] = L[:, :-BAYES_LAG_MIN]
        prev = np.zeros(len(s.zone_ids), dtype=np.int8)
        for j in range(grid.size):
            ch = np.nonzero(late[:, j] != prev)[0]
            if ch.size:
                s.schedule_product(grid[j], {s.zone_ids[i]: int(late[i, j]) for i in ch}, "bayes15", by="bayes")
            prev = late[:, j]


# Fixed before any gate run (2026-12-25): V2's four references, the oracle's Bayes action, and four variants that
# spread the field (a more and a less eager magnitude rule, the forecast rule without DARTs, a late Bayes action).
GATE_POLICIES = ("R0", "R1", "R2", "R2lo", "R2hi", "R3", "R3nd", "bayes", "bayes15")
_EXTRA = {"R2lo": MagnitudeLow, "R2hi": MagnitudeHigh, "R3nd": ForecastNoDart}


def make_policy(name: str, oracle_path: Path) -> REF.Policy:
    if name == "bayes":
        return SR.BayesPolicy(oracle_path)
    if name == "bayes15":
        return BayesLate(oracle_path)
    if name in _EXTRA:
        return _EXTRA[name]()
    return REF.make_policy(name)


# ------------------------------------------------------------------ play-t1

def play_episode(season_dir: Path, mrow: dict, policies=GATE_POLICIES) -> dict:
    """One Tier-1 episode: every gate policy through V1's Session; R, EC and C per policy (v2_season_report's row)."""
    root = season_dir / "root"
    eid = mrow["episode_id"]
    opath = SR.oracle_path(season_dir, mrow)
    res = O.read_result(opath)
    zones = D.load_zones(root)
    zone_ids = [z["zone_id"] for z in zones]
    if zone_ids != res.zone_ids:
        raise ValueError(f"{eid}: zones.json order differs from the oracle's zones")
    ec = res.ec(O.Weights.from_zones(zones, zone_ids))
    row = {"episode_id": eid, "index": mrow["index"], "gate_version": GATE_VERSION, "policies": {}}
    for name in policies:
        s = Session(eid, root, {})
        REF.run_policy(s, make_policy(name, opath))
        lg = episode_log(s, name, "v2-tier2-gate", score=True)
        r = RG.regret_of_levels(ec, RG.levels_from_log(lg, zone_ids, res.t_grid))
        sc = lg["score"]
        row["policies"][name] = {"R": r["R"], "EC": r["EC_policy"], "C": sc["C"], "C_idle": sc["C_idle"],
                                 "stratum": sc["stratum"], "n_products": len(lg["products"])}
    row["EC_bayes"] = float(ec.min(axis=1).sum())
    return row


_W: dict = {}


def _init(season_dir: str, out: str) -> None:
    _W.update(season_dir=Path(season_dir), out=Path(out))


def _job(mrow: dict) -> str:
    p = _W["out"] / "rows" / f"{mrow['episode_id']}.json"
    if not p.exists():
        row = play_episode(_W["season_dir"], mrow)
        p.write_text(json.dumps(row, indent=1, sort_keys=True))
    return mrow["episode_id"]


def cmd_play_t1(a) -> None:
    sd, out = Path(a.season), Path(a.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    man = SR.load_manifest(sd)
    rows = sorted(man["episodes"], key=lambda r: r["index"])[a.start:a.stop]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(str(sd), str(out))) as wp:
        for k, eid in enumerate(wp.imap_unordered(_job, rows), 1):
            if k % 50 == 0 or k == len(rows):
                el = time.time() - t0
                print(f"[gate] {k}/{len(rows)} {el:.0f} s, ~{el / k * (len(rows) - k):.0f} s left", flush=True)


# ------------------------------------------------------------------ power

def load_rows(dirs: list[str]) -> list[dict]:
    out = []
    for d in dirs:
        rs = [json.loads(p.read_text()) for p in sorted((Path(d) / "rows").glob("*.json"))]
        for r in rs:
            r["season_dir"] = Path(d).name
        out += sorted(rs, key=lambda r: r["index"])
    return out


def rho_rank(R: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """rho(pi) = sum R(pi) / sum R(R0) over the episodes ``idx`` (R [episodes, policies], R0 first column)."""
    s = R[idx].sum(axis=0)
    return s / s[0] if s[0] > 0 else s


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall tau-b of two score vectors (ties count neither way)."""
    n = a.size
    c = d = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            x, y = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
            if x == 0 and y == 0:
                continue
            if x == 0:
                ta += 1
            elif y == 0:
                tb += 1
            elif x == y:
                c += 1
            else:
                d += 1
    den = math.sqrt((c + d + ta) * (c + d + tb))
    return (c - d) / den if den > 0 else float("nan")


def tau_power(R: np.ndarray, ns: list[int], boot: int, seed: int, strata: np.ndarray | None = None) -> dict:
    """For each n: the distribution of Kendall tau between policy rankings (by rho) of
    - "split": two disjoint random samples of n episodes each (a Tier 2 whose per-episode differences from Tier 1
      were as large as drawing new episodes: the conservative case),
    - "full": a random sample of n episodes against all of them (no per-episode differences: the optimistic case).
    ``strata`` (one label per episode, e.g. its zone): samples take n / (number of strata) from each."""
    rng = np.random.default_rng(seed)
    N = R.shape[0]
    full = rho_rank(R, np.arange(N))
    labs = np.unique(strata) if strata is not None else None
    out = {}
    for n in ns:
        if 2 * n > N:
            continue
        ts, tf = [], []
        for _ in range(boot):
            if labs is None:
                perm = rng.permutation(N)
                a, b = perm[:n], perm[n:2 * n]
            else:
                k = n // labs.size
                a_l, b_l = [], []
                for lab in labs:
                    pool = rng.permutation(np.flatnonzero(strata == lab))
                    a_l.append(pool[:k])
                    b_l.append(pool[k:2 * k])
                a, b = np.concatenate(a_l), np.concatenate(b_l)
            ra, rb = rho_rank(R, a), rho_rank(R, b)
            ts.append(kendall_tau(ra, rb))
            tf.append(kendall_tau(ra, full))
        ts, tf = np.array(ts), np.array(tf)
        out[str(n)] = {"split_p_pass": float(np.mean(ts >= TAU_MIN)), "split_q05": float(np.quantile(ts, 0.05)),
                       "split_median": float(np.median(ts)), "full_p_pass": float(np.mean(tf >= TAU_MIN)),
                       "full_q05": float(np.quantile(tf, 0.05)), "full_median": float(np.median(tf))}
    return out


# The release seasons' calibration statistics (docs/v2/oracle.md, "The release seasons: the SBC gate and late p - hit",
# measured 2026-12-22, oracle 0.8): the episode-cluster bootstrap se of each decile's gap and of the gap pooled over p
# 0.3-0.9, from the first 500 episodes; late p - hit at 0.3 m, 1,439 min: mean per episode and its se over 2,000.
SBC_N0 = 500
SBC_DECILE_SE = {
    "m2r2": [0.001, 0.007, 0.010, 0.013, 0.018, 0.015, 0.020, 0.017, 0.012, 0.004],
    "m3jt1": [0.000, 0.007, 0.010, 0.013, 0.016, 0.016, 0.017, 0.013, 0.010, 0.002],
    "m3ca1": [0.000, 0.009, 0.016, 0.024, 0.028, 0.031, 0.027, 0.029, 0.024, 0.008],
    "m3al1": [0.000, 0.008, 0.014, 0.018, 0.021, 0.022, 0.020, 0.021, 0.014, 0.005],
    "m3pc1": [0.000, 0.007, 0.009, 0.012, 0.015, 0.018, 0.018, 0.016, 0.011, 0.003]}
SBC_POOLED_SE = {"m2r2": 0.008, "m3jt1": 0.008, "m3ca1": 0.013, "m3al1": 0.010, "m3pc1": 0.008}
LATE_N0 = 2000
LATE_SE = {"m2r2": 0.019, "m3jt1": 0.020, "m3ca1": 0.011, "m3al1": 0.014, "m3pc1": 0.020}
SBC_TOL = 0.03
Z2 = 2.0                # the follow-up's cluster-aware rule judges at 2 se
Z_POWER = 0.8416        # one-sided normal quantile for 80 % power


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def sbc_power(ns: list[int]) -> dict:
    """The calibration checks' behaviour against the number of episodes n per zone (se ~ 1 / sqrt(episodes)):
    - strict (V2's release rule): every decile's gap within +-0.03; P(pass) of a calibrated oracle;
    - cluster-aware (the follow-up's example rule: the pooled 0.3-0.9 gap within 2 se, each decile within 0.03 + 2 se):
      P(pass) of a calibrated oracle, and the power to fail a pooled miscalibration of 0.02 (Kuril-Kamchatka's real
      miss was -0.022) and of 0.03 (the tolerance);
    per zone, and pooled over the five zones (inverse-variance; one season per zone, n each);
    - late p - hit at 0.3 m, 1,439 min: the se of the mean per episode, and the power to see a gap of 0.10 and 0.15
      per episode at 2 se (the release seasons' gap was +0.33; S's +0.16)."""
    out = {}
    for n in ns:
        f = math.sqrt(SBC_N0 / n)
        zr = {}
        for z, se_d in SBC_DECILE_SE.items():
            se = [max(s, 1e-4) * f for s in se_d]
            strict = float(np.prod([2 * _phi(SBC_TOL / s) - 1 for s in se]))
            sp = SBC_POOLED_SE[z] * f
            dec_ok = float(np.prod([2 * _phi((SBC_TOL + Z2 * s) / s) - 1 for s in se]))
            ca = (2 * _phi(Z2) - 1) * dec_ok
            pw = {f"{d:.2f}": float(1 - _phi(Z2 - d / sp) + _phi(-Z2 - d / sp)) for d in (0.02, 0.03)}
            lse = LATE_SE[z] * math.sqrt(LATE_N0 / n)
            lp = {f"{d:.2f}": float(1 - _phi(Z2 - d / lse)) for d in (0.10, 0.15)}
            zr[z] = {"strict_p_pass_calibrated": strict, "pooled_se": sp, "cluster_p_pass_calibrated": ca,
                     "cluster_power_pooled_gap": pw, "late_se": lse, "late_power": lp}
        sp_all = 1.0 / math.sqrt(sum(1.0 / (v * f) ** 2 for v in SBC_POOLED_SE.values()))
        lse_all = 1.0 / math.sqrt(sum(1.0 / (v * math.sqrt(LATE_N0 / n)) ** 2 for v in LATE_SE.values()))
        out[str(n)] = {"per_zone": zr, "pooled_five": {
            "n_total": 5 * n, "pooled_se": sp_all, **_pooled_deciles(n),
            "cluster_power_pooled_gap": {f"{d:.2f}": float(1 - _phi(Z2 - d / sp_all) + _phi(-Z2 - d / sp_all))
                                         for d in (0.02, 0.03)},
            "late_se": lse_all, "late_power": {f"{d:.2f}": float(1 - _phi(Z2 - d / lse_all)) for d in (0.10, 0.15)}}}
    return out


def _pooled_deciles(n: int) -> dict:
    """The five zones' pairs judged together, n episodes each: each decile's se from the zones' by inverse variance;
    P(pass) of a calibrated oracle under the strict and the cluster-aware rule."""
    f = math.sqrt(SBC_N0 / n)
    se = [1.0 / math.sqrt(sum(1.0 / (max(v[k], 1e-4) * f) ** 2 for v in SBC_DECILE_SE.values()))
          for k in range(10)]
    strict = float(np.prod([2 * _phi(SBC_TOL / s) - 1 for s in se]))
    dec_ok = float(np.prod([2 * _phi((SBC_TOL + Z2 * s) / s) - 1 for s in se]))
    return {"decile_se": se, "strict_p_pass_calibrated": strict,
            "cluster_p_pass_calibrated": (2 * _phi(Z2) - 1) * dec_ok}


Z3 = 3.0                # V2's rule fixed 2026-12-26 (docs/v3/PLAN.md): each decile within max(0.03, 3 x its cluster se)


def v2rule_power(ns: list[int], misses=(0.02, 0.03, 0.05)) -> dict:
    """V2's calibration rule as fixed on 2026-12-26 (each judged decile's gap within max(0.03, 3 x its episode-cluster
    se)), which the Tier-2 gate adopts: for the five zones judged together, n episodes each, the probability that a
    calibrated oracle passes, the power to fail a miss of d in every decile of p 0.3-0.9 (normal approximation, deciles
    independent), and the smallest such miss failed with 80 % power."""
    def dec(n: int):
        f = math.sqrt(SBC_N0 / n)
        return [1.0 / math.sqrt(sum(1.0 / (max(v[k], 1e-4) * f) ** 2 for v in SBC_DECILE_SE.values()))
                for k in range(10)]

    def p_pass(se, d):
        out = 1.0
        for k, sk in enumerate(se):
            t = max(SBC_TOL, Z3 * sk)
            dk = d if 3 <= k <= 8 else 0.0
            out *= _phi((t - dk) / sk) - _phi((-t - dk) / sk)
        return out

    res = {}
    for n in ns:
        se = dec(n)
        d80 = next(d / 1000 for d in range(1, 300) if 1 - p_pass(se, d / 1000) >= 0.80)
        res[str(n)] = {"decile_se": se, "tolerance": [max(SBC_TOL, Z3 * x) for x in se],
                       "p_pass_calibrated": p_pass(se, 0.0),
                       "power_uniform_miss": {f"{d:.2f}": 1 - p_pass(se, d) for d in misses},
                       "miss_failed_with_80pct_power": d80}
    return res


def _g2_rates(e: np.ndarray, miss: np.ndarray, se: np.ndarray, w: np.ndarray, se_pool: np.ndarray) -> dict:
    """Pass rates of the three readings of G2 for draws e (draws x zones x deciles) shifted by miss."""
    g = e + miss
    gp = (g * w).sum(axis=1)
    zone3 = (np.abs(g) <= np.maximum(SBC_TOL, 3 * se)).all(axis=2).all(axis=1)
    zone4 = (np.abs(g) <= np.maximum(SBC_TOL, 4 * se)).all(axis=2).all(axis=1)
    pool3 = (np.abs(gp) <= np.maximum(SBC_TOL, 3 * se_pool)).all(axis=1)
    return {"per_zone": float(zone3.mean()), "pooled": float(pool3.mean()),
            "proposal": float((pool3 & zone4).mean())}


def v2rule_modes_power(ns: list[int], draws: int = 200_000, seed: int = 20261226) -> dict:
    """V2's G2 applied to Tier 2 three ways, each zone's Tier-2 episodes standing for that zone's season (Monte Carlo
    over normal decile gaps; se from the release seasons scaled as 1/sqrt(episodes); deciles independent):
    - per_zone: V2's first written rule (superseded): in every zone every judged decile within max(0.03, 3 se);
    - pooled: amendment 2's reading: the five zones' pairs as one table (inverse-variance), every decile within
      max(0.03, 3 se);
    - proposal: V2's rule in force (v2-sbc-3, adopted 2026-12-26; docs/v2/oracle.md, G2), which Tier 2 uses: the
      pooled table within max(0.03, 3 se) and every zone within max(0.03, 4 se). (V2 pools pairs; this model
      weights the pooled gap by inverse variance, an approximation.)
    For each: P(pass) of a calibrated oracle; power to fail a miss of d in every decile of p 0.3-0.9 in all zones, or
    in one zone only (averaged over which zone)."""
    rng = np.random.default_rng(seed)
    zones = list(SBC_DECILE_SE)
    K = np.zeros(10, bool)
    K[3:9] = True
    out = {}
    for n in ns:
        f = math.sqrt(SBC_N0 / n)
        se = np.array([[max(v, 1e-4) * f for v in SBC_DECILE_SE[z]] for z in zones])      # zones x deciles
        w = (1 / se ** 2) / (1 / se ** 2).sum(axis=0)
        se_pool = 1 / np.sqrt((1 / se ** 2).sum(axis=0))
        e = rng.standard_normal((draws, len(zones), 10)) * se

        zero = np.zeros_like(se)
        res = {"p_pass_calibrated": _g2_rates(e, zero, se, w, se_pool)}
        for d in (0.03, 0.05, 0.10):
            allz = _g2_rates(e, np.where(K, d, 0.0) * np.ones_like(se), se, w, se_pool)
            one = [_g2_rates(e, np.where((np.arange(len(zones))[:, None] == j) & K, d, 0.0), se, w, se_pool)
                   for j in range(len(zones))]
            res[f"power_all_zones_{d:.2f}"] = {m: 1 - v for m, v in allz.items()}
            res[f"power_one_zone_{d:.2f}"] = {m: float(np.mean([1 - o[m] for o in one])) for m in allz}
        out[str(n)] = res
    return out


def n_needed() -> dict:
    """The smallest n per zone (five zones pooled) meeting each target."""
    def first(ok) -> int:
        return next(n for n in range(5, 5001) if ok(n))

    def sp(n: int) -> float:
        return 1.0 / math.sqrt(sum(1.0 / (v * math.sqrt(SBC_N0 / n)) ** 2 for v in SBC_POOLED_SE.values()))

    def lse(n: int) -> float:
        return 1.0 / math.sqrt(sum(1.0 / (v * math.sqrt(LATE_N0 / n)) ** 2 for v in LATE_SE.values()))

    return {"strict_p_pass_calibrated_0.80": first(lambda n: _pooled_deciles(n)["strict_p_pass_calibrated"] >= 0.80),
            "strict_p_pass_calibrated_0.90": first(lambda n: _pooled_deciles(n)["strict_p_pass_calibrated"] >= 0.90),
            "cluster_power_0.80_gap_0.03": first(lambda n: 1 - _phi(Z2 - 0.03 / sp(n)) >= 0.80),
            "cluster_power_0.80_gap_0.02": first(lambda n: 1 - _phi(Z2 - 0.02 / sp(n)) >= 0.80),
            "late_power_0.80_gap_0.10": first(lambda n: 1 - _phi(Z2 - 0.10 / lse(n)) >= 0.80),
            "late_power_0.80_gap_0.15": first(lambda n: 1 - _phi(Z2 - 0.15 / lse(n)) >= 0.80)}


def cmd_power(a) -> None:
    rows = load_rows(a.rows)
    pols = [p for p in GATE_POLICIES if all(p in r["policies"] for r in rows)]
    if pols[0] != "R0" or len(pols) < 8:
        raise SystemExit(f"rows have policies {pols}; the gate needs R0 first and at least 8")
    R = np.array([[r["policies"][p]["R"] for p in pols] for r in rows], np.float64)
    strata = np.array([r["season_dir"] for r in rows])
    ns = [int(x) for x in a.ns.split(",")]
    full = rho_rank(R, np.arange(R.shape[0]))
    out = {"gate_version": GATE_VERSION, "label": "power analysis (Tier-1 rows; no Tier-2 data)",
           "n_rows": len(rows), "seasons": sorted(set(strata.tolist())), "policies": pols,
           "rho_full": {p: float(v) for p, v in zip(pols, full)},
           "R_mean": {p: float(R[:, k].mean()) for k, p in enumerate(pols)},
           "tau": tau_power(R, ns, a.boot, a.seed, strata if len(set(strata.tolist())) > 1 else None)}
    # the regret tolerance (T2-4 A): one episode-cluster se of the exact oracle's Bayes action's mean realised cost
    cb = np.array([r["policies"]["bayes"]["C"] for r in rows], np.float64)
    sd = float(cb.std(ddof=1))
    out["regret_tolerance"] = {"statistic": "mean realised cost C per episode of the Bayes action",
                               "mean_C_bayes": float(cb.mean()), "sd_per_episode": sd,
                               "se_by_n": {str(n): sd / math.sqrt(n) for n in ns}}
    out["calibration"] = sbc_power(ns)
    out["calibration_v2_rule_2026_12_26"] = v2rule_power(ns)
    out["calibration_v2_g2_three_readings"] = v2rule_modes_power([n for n in ns if n <= 200], draws=50_000)
    out["n_needed_per_zone"] = n_needed()
    tier2.dump(Path(a.out), out)
    print(json.dumps({k: out[k] for k in ("n_rows", "policies", "rho_full")}, indent=1))
    print("n per zone needed (five zones pooled):", json.dumps(out["n_needed_per_zone"]))
    for n, v in out["tau"].items():
        print(f"n={n}: split P(tau>=0.7) {v['split_p_pass']:.3f} (q05 {v['split_q05']:.2f}); "
              f"full P {v['full_p_pass']:.3f} (q05 {v['full_q05']:.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play-t1")
    p.add_argument("--season", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p = sub.add_parser("power")
    p.add_argument("--rows", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ns", default="25,50,75,100,150,200,300,400,500,750,1000")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"play-t1": cmd_play_t1, "power": cmd_power}[a.cmd](a)


if __name__ == "__main__":
    main()
