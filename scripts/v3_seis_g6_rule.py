"""G6's rule as fixed in phase 5 (docs/v3/seismic_likelihood.md, "G6's rule"): its false-failure rate over all its
tables together, and its power, from the posteriors of a staged run of the bench (``v3_seis_lik_bench.py
--save-min ... --out-dir DIR``).

The rule: per table, ten equal-width deciles of p; a decile is judged when it holds at least 200 pairs (design A),
or at least 200 pairs from at least 20 episodes (design B); designs C and D are A and B with minutes 2 and 3 pooled
into one table; designs E and F are A and C with a decile judged only when its pairs come from at least 30 or 50
effective episodes ((sum of the episodes' pairs)^2 / sum of their squares); it passes when |observed frequency - mean p| <=
max(0.03, 3 x se_c), se_c the decile gap's episode-cluster bootstrap se exactly as ``v2_season_report.sbc_cluster``
computes it (2,000 draws, seed 0). Tables: minute 2, minute 3, and the minutes from 4 pooled (4, 5, 10, 15, 20, 30,
45, 60, 90, 120, 180, 240, 360, 720). The gate passes when every judged decile of every table does.

The null (a correct oracle): for each episode and minute a pseudo-truth drawn from that minute's posterior, whose
outcome (its source-only Y times exp(eps), eps ~ N(0, 0.38^2) per zone, shared by the episode's minutes) is scored
against the posterior's p; given the data, the truth is distributed as the posterior, so each minute's p is
calibrated for these outcomes. (Pseudo-truths are drawn per minute, so the dependence between minutes is not the
real one; the joint rate is the union over tables as simulated.) Alternatives, scored against the same outcomes:
every row's Y stated 10 % too high at every minute ("amp10"); the posterior too confident about the source at
minutes 2 and 3, w^2 renormalised ("conf2") or all weight on its best row ("map").

usage: v3_seis_g6_rule.py --outc benchout.npz --runs DIR [--reps 200] [--rep-seed 30000] [--out JSON]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

THETA = np.array([0.3, 1.0, 3.0])
SD = 0.38
NB = 10
BOOT = 2000
TOL = 0.03
K_SE = 3.0
MIN_N = 200
MIN_EP = 20
TABLES = {"min2": (2,), "min3": (3,), "min4+": (4, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 720)}
VARIANTS = ("correct", "amp10", "conf2", "map")
DESIGNS = {"A": (("min2", "min3", "min4+"), 1, 0.0), "B": (("min2", "min3", "min4+"), MIN_EP, 0.0),
           "C": (("min2-3", "min4+"), 1, 0.0), "D": (("min2-3", "min4+"), MIN_EP, 0.0),
           "E30": (("min2", "min3", "min4+"), 1, 30.0), "E50": (("min2", "min3", "min4+"), 1, 50.0),
           "F30": (("min2-3", "min4+"), 1, 30.0), "F50": (("min2-3", "min4+"), 1, 50.0)}
REP_SEED = 30_000                     # replicate seeds (not season seeds)


def reach_p(y: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(y > 0, ndtr(np.log(np.maximum(y, 1e-300) / THETA) / SD), 0.0)


def outcome_y(oc: dict, rows: np.ndarray) -> np.ndarray:
    return np.stack([oc["H2"][rows], oc["Z"][rows], oc["Z"][rows]], axis=-1)


def posterior(z, m: int):
    saved = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("rows_"))
    s = max(k for k in saved if k <= m)
    rows, L = z[f"rows_{s}"], z[f"L_{s}"]
    w = np.exp(L - L.max())
    return s, rows, w / w.sum()


def episode_arrays(z, oc: dict):
    """Per table minute: (cdf over the rows that carry weight, those rows, {variant: p [Z*3]})."""
    out, cache = {}, {}
    for tab, mins in TABLES.items():
        for m in mins:
            s, rows, w = posterior(z, m)
            if s not in cache:
                y = outcome_y(oc, rows)
                ps = {"correct": np.einsum("r,rzk->zk", w, reach_p(y)),
                      "amp10": np.einsum("r,rzk->zk", w, reach_p(1.1 * y))}
                if tab in ("min2", "min3"):
                    w2 = w * w
                    w2 /= w2.sum()
                    ps["conf2"] = np.einsum("r,rzk->zk", w2, reach_p(y))
                    ps["map"] = reach_p(y[int(np.argmax(w))])
                else:
                    ps["conf2"] = ps["map"] = ps["correct"]
                keep = w > 1e-15
                cdf = np.cumsum(w[keep])
                cache[s] = (cdf / cdf[-1], rows[keep], {k: v.reshape(-1) for k, v in ps.items()})
            out[m] = cache[s]
    return out


def rule(n, sp, sy, C, min_ep: int, min_neff: float = 0.0) -> tuple[bool, list]:
    """n, sp, sy [E, NB] per episode; C [BOOT, E] the bootstrap's episode counts. (fail, per-decile detail:
    pairs, episodes, effective episodes (sum n)^2 / sum n^2, gap, se, judged, failed)."""
    N, P, Y = n.sum(0), sp.sum(0), sy.sum(0)
    nep = (n > 0).sum(0)
    nn, ss, yy = C @ n, C @ sp, C @ sy
    with np.errstate(invalid="ignore", divide="ignore"):
        gb = np.where(nn > 0, (yy - ss) / nn, np.nan)
        se = np.nanstd(gb, axis=0)
        gap = np.where(N > 0, (Y - P) / N, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        neff = np.where(N > 0, N * N / (n * n).sum(0), 0.0)        # the decile's effective number of episodes
    judged = (N >= MIN_N) & (nep >= min_ep) & (neff >= min_neff)
    bad = judged & (np.abs(gap) > np.maximum(TOL, K_SE * np.nan_to_num(se)))
    return bool(bad.any()), [(int(N[k]), int(nep[k]), round(float(neff[k]), 1), round(float(gap[k]), 4),
                              round(float(se[k]), 4), bool(judged[k]), bool(bad[k])) for k in range(NB)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outc", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--rep-seed", type=int, default=REP_SEED, help="another value gives independent replicates")
    a = ap.parse_args()
    oc = dict(np.load(a.outc))
    nz = oc["Z"].shape[1]
    files = sorted(Path(a.runs).glob("*.npz"), key=lambda f: int(f.stem.split("_")[-1]))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    E, R = len(files), a.reps
    idx = np.random.default_rng(0).integers(0, E, size=(BOOT, E))
    C = np.stack([np.bincount(i, minlength=E) for i in idx]).astype(np.float64)
    acc = {(t, v): [np.zeros((R, E, NB)) for _ in range(3)] for t in TABLES for v in VARIANTS}
    spread = {m: 0 for t in ("min2", "min3", "min4+") for m in TABLES[t]}
    for e, f in enumerate(files):
        z = np.load(f)
        ie = int(f.stem.split("_")[-1])
        arr = episode_arrays(z, oc)
        eps = np.random.default_rng([a.rep_seed, ie]).normal(0.0, SD, size=(R, nz))
        for tab, mins in TABLES.items():
            for m in mins:
                cdf, rows, ps = arr[m]
                spread[m] += int(rows.size > 1)
                u = np.random.default_rng([a.rep_seed, ie, m]).random(R)
                rs = rows[np.minimum(np.searchsorted(cdf, u, side="right"), rows.size - 1)]
                hit = (outcome_y(oc, rs) * np.exp(eps)[:, :, None] >= THETA).reshape(R, -1).astype(np.float64)
                mask = np.repeat(oc["observed"][rs].astype(np.float64), 3, axis=1)     # [R, Z*3] (z-major)
                for v in VARIANTS:
                    p = ps[v]
                    oh = np.zeros((p.size, NB))
                    oh[np.arange(p.size), np.minimum((p * NB).astype(np.int64), NB - 1)] = 1.0
                    n, sp, sy = acc[(tab, v)]
                    n[:, e] += mask @ oh
                    sp[:, e] += (mask * p) @ oh
                    sy[:, e] += (mask * hit) @ oh
    for v in VARIANTS:                 # minutes 2 and 3 pooled: the sums are additive over an episode's minutes
        acc[("min2-3", v)] = [a2 + a3 for a2, a3 in zip(acc[("min2", v)], acc[("min3", v)])]
    res = {"episodes": E, "reps": R, "rep_seed": a.rep_seed, "spread_episode_minutes": spread, "rates": {}}
    detail = {}
    for design, (tabs, min_ep, min_neff) in DESIGNS.items():
        for v in VARIANTS:
            fails = np.zeros((R, len(tabs)), bool)
            for j, tab in enumerate(tabs):
                n, sp, sy = acc[(tab, v)]
                rows = []
                for r in range(R):
                    fails[r, j], d = rule(n[r], sp[r], sy[r], C, min_ep, min_neff)
                    rows.append(d)
                if v == "correct" and design in ("A", "C"):
                    arr = np.array([[x[:5] + (x[6],) for x in d] for d in rows], np.float64)   # [R, NB, 6]
                    detail[tab] = {"decile_fail_rate": np.round(arr[:, :, 5].mean(0), 3).tolist(),
                                   "median_pairs": np.median(arr[:, :, 0], 0).tolist(),
                                   "median_episodes": np.median(arr[:, :, 1], 0).tolist(),
                                   "median_eff_episodes": np.round(np.median(arr[:, :, 2], 0), 1).tolist(),
                                   "median_se": np.round(np.nanmedian(arr[:, :, 4], 0), 4).tolist()}
            res["rates"][f"{design}:{v}"] = {**{tab: round(float(fails[:, j].mean()), 4)
                                                for j, tab in enumerate(tabs)},
                                             "any": round(float(fails.any(axis=1).mean()), 4)}
            print(design, v, res["rates"][f"{design}:{v}"], flush=True)
    res["null_detail"] = detail
    for tab, d in detail.items():
        print(tab, json.dumps(d), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
