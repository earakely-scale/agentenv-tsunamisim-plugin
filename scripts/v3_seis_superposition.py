"""G1 on the real store (docs/v3/seismic_likelihood.md, "Gate plan"): catalogue rows' synthesis by the oracle's
batched path (``synth.rows_channel``: padded responses, shared (patch, onset) windows, a sparse product, the rise
kernel) against a direct sum that shares none of that code: every patch's stored response times its slip, placed at
its onset by slicing, summed, then convolved with the row's rise kernel by ``np.convolve``.

Uses the bench's catalogue and cached responses (``v3_seis_lik_bench.py`` must have built them for the zone).

usage: python scripts/v3_seis_superposition.py --store DIR --ptimes JSON --stations FILE --cache DIR --out JSON
       [--zone kuril_kamchatka_r14] [--kin FILE] [--rows 20000] [--seed 1] [--n-rows 20] [--n-stations 50]"""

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
from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y


def direct(R: Y.Responses, s: int, units, slip, onset_s, rise_s) -> np.ndarray:
    """[n_comp, hi] one row at station s, by slicing and np.convolve."""
    hi = R.hi
    x = np.zeros((len(R.comps), hi))
    lo = int(R.lo[s])
    lags = np.floor(np.asarray(onset_s) / Y.ONSET_DT_S + 0.5).astype(np.int64) * round(Y.ONSET_DT_S / R.dt)
    for u, a, lag in zip(units, slip, lags, strict=True):
        arr = np.asarray(R.data[s][R.index[int(u)]], np.float64)
        k0 = lo + int(lag)
        n = min(arr.shape[-1], hi - k0)
        if n > 0:
            x[:, k0:k0 + n] += float(a) * arr[:, :n]
    b = Y.rise_kernel(float(rise_s), R.dt)
    return np.stack([np.convolve(xc, b)[:hi] for xc in x])


def main():
    ap = argparse.ArgumentParser()
    for k in ("--store", "--ptimes", "--stations", "--cache", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--zone", default="kuril_kamchatka_r14")
    ap.add_argument("--kin", default="data/v2/prior/kuril_kamchatka_kinematic.json")
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-rows", type=int, default=20)
    ap.add_argument("--n-stations", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pt = json.loads(Path(a.ptimes).read_text())
    gf = S.GFStore.from_dir(a.store, window=S.PWindow(tp_s=np.asarray(pt["tp_s"])))
    p = prior.load_params(a.zone)
    basis = faults.load_basis(p["basis"])
    pr = prior.Prior(p, basis)
    kin_p = json.loads(Path(a.kin).read_text())
    stations = BN.zone_stations(basis, BN.load_stations(a.stations))
    cat, timing, mw = BN.draw_catalogue(pr, basis, kin_p, a.rows, a.seed)
    R = BN.build_cached(f"{a.zone}_lh", gf, basis, stations, BN.HORIZON_S, Y.COMPS, a.cache, a.workers)
    rng = np.random.default_rng(a.seed + 7)
    npat = np.diff(cat.indptr)
    big = np.argsort(-npat, kind="stable")[: a.n_rows // 2]
    rows = np.unique(np.r_[big, rng.choice(a.rows, a.n_rows - big.size, replace=False)])
    sts = np.sort(rng.choice(len(stations), min(a.n_stations, len(stations)), replace=False))
    sl = [slice(cat.indptr[r], cat.indptr[r + 1]) for r in rows]
    pr_, pu, pl, ps = Y.pairs_of([cat.units[x] for x in sl], [cat.slip[x] for x in sl],
                                 [timing.onset_s[x] for x in sl], R)
    ker = Y.kernels_of(timing.rise_s[rows], R.dt)
    worst, t_b, t_d = 0.0, 0.0, 0.0
    for s in sts:
        for c in range(len(R.comps)):
            t0 = time.perf_counter()
            X = Y.rows_channel(R, int(s), c, pr_, pu, pl, ps, rows.size, (0, R.hi), ker)
            t_b += time.perf_counter() - t0
            for i, (r, x) in enumerate(zip(rows, sl, strict=True)):
                t0 = time.perf_counter()
                d = direct(R, int(s), cat.units[x], cat.slip[x], timing.onset_s[x], timing.rise_s[r])[c]
                t_d += time.perf_counter() - t0
                scale = np.abs(d).max()
                if scale > 0:
                    worst = max(worst, float(np.abs(X[i] - d).max() / scale))
                elif np.abs(X[i]).max() > 0:
                    worst = np.inf
    out = {"zone": a.zone, "rows": rows.tolist(), "patches": npat[rows].tolist(),
           "mw": np.round(mw[rows], 3).tolist(), "stations": len(sts), "comps": list(R.comps),
           "max_rel_diff": worst, "batched_s": round(t_b, 2), "direct_s": round(t_d, 2)}
    print(json.dumps(out))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
