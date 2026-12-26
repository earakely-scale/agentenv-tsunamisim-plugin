"""G6 (seismic-only SBC) and G7 (pruning at 50 against 150 nats) on the decisiveness bench's staged runs
(docs/v3/seismic_likelihood.md, "Phase 4": the criteria were fixed there before the runs).

Input: the bench's per-episode npz files (``v3_seis_lik_bench.py --random 500 --truth-seed 6 --save-min ...
--out-dir DIR``: the truth and, at each saved stage end, the rows alive and their log likelihood), the bench
catalogue (``benchcat.npz``: each row's Mw) and its source-only coastal outcomes at V1's zones (``benchout.npz``
and ``benchout_zones.json``: H2, Z and observed per row and zone, site factors on, no site term).

G6: per episode, zone and threshold (0.3 m on H2, 1 m and 3 m on Z), p = sum_r w_r Phi(ln(Y_r / theta) / 0.38) over
the rows alive (V2's site term, exp(eps), eps ~ N(0, 0.38^2) per zone); the truth's outcome Y_truth exp(eps_z) with
eps_z drawn per episode and zone (seeded) against theta, over the zones the truth row observes. V2's reliability
rule (every decile with >= 200 pairs within +-0.03) at V2's check minutes pooled, the episode-cluster bootstrap
beside it; at 2, 3, 4 minutes the same, the PIT of the truth's Mw and the truth's pruning, reported only.

G7 (with ``--runs150``): the same tables from the run pruned at 150 nats; max |p50 - p150| and the zones whose most
probable level (0-3, exact under the site term: per row the level is the number of thresholds that exp(eps) Y
passes) changes, at every check minute.

usage: v3_seis_sbc.py --cat benchcat.npz --outc benchout.npz --runs DIR [--runs150 DIR] --out JSON"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_season_report import sbc_cluster

from tsunamisim_v2.oracle import SBC_CHECK_MIN, reliability

THETA = np.array([0.3, 1.0, 3.0])
SITE_SD = 0.38
DIAG_MIN = (2, 3, 4)
EPS_SEED = 606


def outcome_y(oc: dict, rows: np.ndarray) -> np.ndarray:
    """[n, Z, 3]: H2, Z, Z of the rows."""
    return np.stack([oc["H2"][rows], oc["Z"][rows], oc["Z"][rows]], axis=-1)


def reach_p(y: np.ndarray) -> np.ndarray:
    """P(Y exp(eps) >= theta) per row, zone and threshold."""
    with np.errstate(divide="ignore"):
        return np.where(y > 0, ndtr(np.log(np.maximum(y, 1e-300) / THETA) / SITE_SD), 0.0)


def level_probs(y: np.ndarray) -> np.ndarray:
    """[n, Z, 4]: P(level = v) per row and zone, the level the number of thresholds exp(eps) Y passes (one eps)."""
    with np.errstate(divide="ignore"):
        c = np.where(y > 0, np.log(THETA / np.maximum(y, 1e-300)), np.inf)      # eps above c passes the threshold
    c = np.sort(c, axis=-1)
    ge = np.concatenate([np.ones(c.shape[:-1] + (1,)), ndtr(-c / SITE_SD)], axis=-1)   # P(level >= v), v = 0..3
    return ge - np.concatenate([ge[..., 1:], np.zeros(c.shape[:-1] + (1,))], axis=-1)


def tables(z, oc: dict, minutes, saved: list[int]):
    """Per minute: (rows alive, weights) of the last saved stage end at or before it."""
    out = {}
    for m in minutes:
        s = max(k for k in saved if k <= m)
        rows, L = z[f"rows_{s}"], z[f"L_{s}"]
        w = np.exp(L - L.max())
        out[m] = (rows, w / w.sum())
    return out


def run_tables(d: Path, oc: dict, minutes):
    res = {}
    for f in sorted(p for p in d.glob("*.npz") if not p.name.endswith(".tmp.npz")):
        z = np.load(f)
        saved = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("rows_"))
        ie = int(f.stem.split("_")[-1])
        res[ie] = (int(z["truth"]), tables(z, oc, minutes, saved))
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cat", "--outc", "--runs", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--runs150", default="")
    a = ap.parse_args()
    oc = dict(np.load(a.outc))
    mw = np.load(a.cat)["mw"]
    minutes = sorted(set(DIAG_MIN) | set(SBC_CHECK_MIN))
    R = run_tables(Path(a.runs), oc, minutes)
    ps, ys, diag_p, diag_y = [], [], {m: [] for m in DIAG_MIN}, {m: [] for m in DIAG_MIN}
    pit = {m: [] for m in DIAG_MIN}
    pruned = {m: 0 for m in minutes}
    for ie, (truth, tab) in sorted(R.items()):
        rng = np.random.default_rng([EPS_SEED, ie])
        eps = rng.normal(0.0, SITE_SD, size=oc["Z"].shape[1])
        yt = outcome_y(oc, np.array([truth]))[0] * np.exp(eps)[:, None]
        hit = (yt >= THETA).astype(np.float64)
        mask = np.broadcast_to(oc["observed"][truth][:, None], hit.shape)
        pe, ye = [], []
        for m in minutes:
            rows, w = tab[m]
            pruned[m] += int(truth not in set(rows.tolist()))
            p = np.einsum("r,rzk->zk", w, reach_p(outcome_y(oc, rows)))
            if m in SBC_CHECK_MIN:
                pe.append(p[mask])
                ye.append(hit[mask])
            if m in DIAG_MIN:
                diag_p[m].append(p[mask])
                diag_y[m].append(hit[mask])
                below = w[mw[rows] < mw[truth]].sum()
                at = w[mw[rows] == mw[truth]].sum()
                pit[m].append(float(below + rng.uniform() * at))
        ps.append(np.concatenate(pe))
        ys.append(np.concatenate(ye))
    out = {"n_episodes": len(R), "check_minutes": list(SBC_CHECK_MIN), "site_sd": SITE_SD,
           "G6": {"reliability": reliability(np.concatenate(ps), np.concatenate(ys)), "cluster": sbc_cluster(ps, ys)},
           "truth_pruned_episodes": pruned, "diagnostics": {}}
    for m in DIAG_MIN:
        h = np.histogram(pit[m], bins=10, range=(0, 1))[0] / max(1, len(pit[m]))
        out["diagnostics"][str(m)] = {"reliability": reliability(np.concatenate(diag_p[m]), np.concatenate(diag_y[m])),
                                      "mw_pit_deciles": h.round(4).tolist()}
    if a.runs150:
        R2 = run_tables(Path(a.runs150), oc, minutes)
        dmax, nlev, n = 0.0, 0, 0
        worst = None
        kept = {"50": 0, "150": 0}
        for ie in sorted(set(R) & set(R2)):
            truth = R[ie][0]
            for m in minutes:
                r1, w1 = R[ie][1][m]
                r2, w2 = R2[ie][1][m]
                y1, y2 = outcome_y(oc, r1), outcome_y(oc, r2)
                p1 = np.einsum("r,rzk->zk", w1, reach_p(y1))
                p2 = np.einsum("r,rzk->zk", w2, reach_p(y2))
                d = float(np.abs(p1 - p2).max())
                if d > dmax:
                    dmax, worst = d, (ie, m)
                l1 = np.einsum("r,rzv->zv", w1, level_probs(y1)).argmax(axis=1)
                l2 = np.einsum("r,rzv->zv", w2, level_probs(y2)).argmax(axis=1)
                nlev += int((l1 != l2).sum())
                n += l1.size
            kept["50"] += int(truth in set(R[ie][1][minutes[-1]][0].tolist()))
            kept["150"] += int(truth in set(R2[ie][1][minutes[-1]][0].tolist()))
        out["G7"] = {"episodes": len(set(R) & set(R2)), "max_abs_dp": dmax, "worst": worst,
                     "level_changes": nlev, "zone_minutes": n, "truth_kept_at_end": kept,
                     "pass": bool(dmax <= 0.01 and nlev == 0 and kept["50"] == kept["150"] == len(set(R) & set(R2)))}
    Path(a.out).write_text(json.dumps(out, indent=1))
    g = out["G6"]["reliability"]
    print("G6 pass", g["pass"], "pairs", g["n_pairs"])
    for b in g["bins"]:
        print(b)
    print("truth pruned", pruned)
    if "G7" in out:
        print("G7", {k: v for k, v in out["G7"].items()})


if __name__ == "__main__":
    main()
