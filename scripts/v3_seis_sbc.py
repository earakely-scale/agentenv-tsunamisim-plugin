"""Simulation-based calibration of the seismic term alone (docs/v3/seismic_likelihood.md, "Gate plan", G6).

Prepared, not a gate: the release SBC runs V2's protocol with the seismic term inside the integrated oracle, after
V2's oracle fix lands (maintainer's order). This script is the seismic-only version on the real store and a real
station set, for when that time comes and for diagnosing the term on its own.

Per episode: a truth drawn uniformly from the catalogue's rows (the generator's prior), its records written by the
generator (``v3_seis_lik_bench.episode``), the posterior over all rows from the seismic term at each check time
(no pruning), and the posterior's mid-rank of the truth's Mw: PIT = P(Mw < Mw_truth) + U * P(Mw = Mw_truth). Under
an exact oracle the PITs are uniform at every check time; the output has their deciles and the largest decile
deviation with its binomial standard error.

usage: python scripts/v3_seis_sbc.py --store DIR --ptimes JSON --stations FILE --cache DIR --out JSON
       [--zone ...] [--rows 2000] [--episodes 500] [--checks 1.5,2,2.5,3,4,6,10] [--merr 0.2,1.5,4]"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_seis_lik_bench as BN

from tsunamisim_v2 import faults, prior
from tsunamisim_v3.seismic import lik as LK
from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y


def main():
    ap = argparse.ArgumentParser()
    for k in ("--store", "--ptimes", "--stations", "--cache", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--zone", default="kuril_kamchatka_r14")
    ap.add_argument("--kin", default="data/v2/prior/kuril_kamchatka_kinematic.json")
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--checks", default="1.5,2,2.5,3,4,6,10")
    ap.add_argument("--merr", default="0.2,1.5,4")
    ap.add_argument("--noise", type=float, default=1e-6)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    t_all = time.perf_counter()
    pt = json.loads(Path(a.ptimes).read_text())
    gf = S.GFStore.from_dir(a.store, window=S.PWindow(tp_s=np.asarray(pt["tp_s"])))
    p = prior.load_params(a.zone)
    basis = faults.load_basis(p["basis"])
    cat, timing, mw = BN.draw_catalogue(prior.Prior(p, basis), basis, json.loads(Path(a.kin).read_text()), a.rows,
                                        a.seed)
    stations = BN.zone_stations(basis, BN.load_stations(a.stations))
    Rs = {"lh": BN.build_cached(f"{a.zone}_lh", gf, basis, stations, BN.HORIZON_S, Y.COMPS, a.cache, a.workers)}
    sa, st_, tm_ = (float(x) for x in a.merr.split(","))
    merr = LK.ModelError(sa, st_, int(tm_))
    checks = np.array([float(x) for x in a.checks.split(",")])
    times = 60.0 * checks
    rng = np.random.default_rng(a.seed + 99)
    pits = []
    for _ in range(a.episodes):
        truth = int(rng.integers(a.rows))
        channels, _ = BN.episode(cat, timing, mw, truth, Rs, stations, merr, a.noise, rng)
        L = LK.SeismicTerm(cat, timing, Rs, channels, merr).loglik(np.arange(a.rows), times)
        W = np.exp(L - np.logaddexp.reduce(L, axis=0))
        below = W[mw < mw[truth]].sum(axis=0)
        at = W[mw == mw[truth]].sum(axis=0)
        pits.append(below + rng.uniform() * at)
    P = np.asarray(pits)
    out = {"zone": a.zone, "rows": a.rows, "episodes": a.episodes, "checks_min": checks.tolist(),
           "merr": merr.to_json(), "noise_sd": a.noise, "deciles": {}, "s": None}
    for j, c in enumerate(checks):
        h = np.histogram(P[:, j], bins=10, range=(0.0, 1.0))[0] / P.shape[0]
        out["deciles"][f"{c:g}"] = {"freq": h.round(4).tolist(), "max_dev": float(np.abs(h - 0.1).max()),
                                    "se": float(np.sqrt(0.1 * 0.9 / P.shape[0]))}
    out["s"] = round(time.perf_counter() - t_all, 1)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["deciles"], indent=1))


if __name__ == "__main__":
    main()
