"""The seismic term's false-signal test on real noise (docs/v3/seismic_likelihood.md, "Gate plan", G5).

Input: real noise windows, one .npz per station and window: ``sid`` (NET.STA), ``comps`` (e.g. ["Z", "N", "E"]),
``dt`` (1.0), ``t_start`` (UTC epoch s of the first sample), ``y`` [n_comp, n] ground displacement in m (NaN where
the channel has no sample), optionally ``release_lag_s`` (the network's latency; default 10 s). Each window needs
FIT_S + 600 s before its fake origin and the horizon after it. Windows of the same UTC day form one cluster (the
bootstrap resamples days).

For every window: a fake origin; the noise model fitted on the visible hour before it (``noise.fit_at_origin``); the
seismic log Bayes factor of each catalogue row against no signal, L_r (``lik.SeismicTerm`` gives exactly this: its
row-free constant is the no-signal density), for

- real: the real samples after the origin;
- sim: the same window with the samples after the origin replaced by a draw from the fitted model continuing from the
  real record (``noise.simulate``), the generator's noise under option A;

and BF = mean_r exp(L_r) (the prior predictive against no signal), at each horizon. Under a correct noise model
E[BF] = 1 and the tail rates f(c) = P(log10 BF > c) of real and sim agree. With ``--signal K``, also K truth rows per
window: their synthetic (the generator's, with model error) added to both, and log BF of the other rows against the
truth (E = 1 again). Writes the tail rates with day-cluster bootstrap standard errors, and per-channel whitened
innovation statistics of the real samples (variance ratio, excess kurtosis, lag-1..5 autocorrelation).

usage: python scripts/v3_seis_false_signal.py --windows DIR --stations FILE --store DIR --ptimes JSON --cache DIR --out JSON
       [--zone ...] [--rows 20000] [--horizons 10,30,60,120] [--signal 0] [--merr 0.2,1.5,4]"""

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
from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y

CUTS = (1.0, 2.0)


def windows(d):
    for p in sorted(Path(d).glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        yield p.name, str(z["sid"]), [str(c) for c in z["comps"]], float(z["dt"]), float(z["t_start"]), \
            np.asarray(z["y"], np.float64), float(z["release_lag_s"]) if "release_lag_s" in z else 10.0


def channels_for(sid, s, comps, dt, y, k0, npost, lag, R, post=None):
    out = []
    npre = k0
    for c, comp in enumerate(comps):
        if comp not in R.comps:
            continue
        pre = y[c, :k0]
        rel = np.r_[np.arange(-npre, 0) * dt + lag, np.arange(npost) * dt + lag]
        model = N.fit_at_origin(pre, rel[:npre], npre, dt)
        yp = y[c, k0:k0 + npost] if post is None else post[c]
        out.append(LK.Channel(sid=sid, comp=comp, store="lh", s=s, c=R.comps.index(comp), t0=-npre * dt, dt=dt,
                              y=np.r_[pre, yp], release=rel, model=model))
    return out


def innovation_stats(chs):
    res = []
    for ch in chs:
        inn = N.innovations(ch.y, ch.model, ch.k0)
        z = inn["u"] / inn["sigma"]
        if z.size < 100:
            continue
        zc = z - z.mean()
        ac = [float(np.dot(zc[k:], zc[:-k]) / np.dot(zc, zc)) for k in range(1, 6)]
        res.append({"sid": ch.sid, "comp": ch.comp, "p": ch.model["p"], "var_ratio": float(z.var()),
                    "excess_kurtosis": float(np.mean(zc ** 4) / np.mean(zc ** 2) ** 2 - 3.0), "acf_1_5": ac})
    return res


def tail(vals, days, rng, nboot=2000):
    vals, days = np.asarray(vals), np.asarray(days)
    ud = np.unique(days)
    out = {}
    for cut in CUTS:
        hit = (vals > cut).astype(float)
        f = float(hit.mean()) if hit.size else float("nan")
        bs = []
        for _ in range(nboot):
            pick = rng.choice(ud, ud.size)
            m = np.concatenate([np.flatnonzero(days == d) for d in pick])
            bs.append(hit[m].mean())
        out[f"f_{cut:g}"] = {"rate": f, "se": float(np.std(bs))}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--windows", "--store", "--ptimes", "--cache", "--out", "--stations"):
        ap.add_argument(k, required=True)
    ap.add_argument("--zone", default="kuril_kamchatka_r14")
    ap.add_argument("--kin", default="data/v2/prior/kuril_kamchatka_kinematic.json")
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--horizons", default="10,30,60,120")
    ap.add_argument("--signal", type=int, default=0)
    ap.add_argument("--merr", default="0.2,1.5,4")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    t_all = time.perf_counter()
    pt = json.loads(Path(a.ptimes).read_text())
    gf = S.GFStore.from_dir(a.store, window=S.PWindow(tp_s=np.asarray(pt["tp_s"])))
    p = prior.load_params(a.zone)
    basis = faults.load_basis(p["basis"])
    cat, timing, _ = BN.draw_catalogue(prior.Prior(p, basis), basis, json.loads(Path(a.kin).read_text()), a.rows,
                                        a.seed)
    wins = list(windows(a.windows))
    want = {w[1] for w in wins}
    stations = BN.zone_stations(basis, [st for st in BN.load_stations(a.stations) if st.sid in want])
    sidx = {st.sid: i for i, st in enumerate(stations)}
    R = BN.build_cached(f"{a.zone}_lh", gf, basis, stations, BN.HORIZON_S, Y.COMPS, a.cache, a.workers)
    sa, st_, tm_ = (float(x) for x in a.merr.split(","))
    merr = LK.ModelError(sa, st_, int(tm_))
    hz = [int(x) for x in a.horizons.split(",")]
    times = 60.0 * np.asarray(hz, np.float64)
    rng = np.random.default_rng(a.seed + 7)
    rows = np.arange(a.rows)
    rec = {"real": [], "sim": [], "real_sig": [], "sim_sig": []}
    days, days_sig, istats = [], [], []
    for name, sid, comps, dt, t_start, y, lag in wins:
        if sid not in sidx:
            continue
        s = sidx[sid]
        npre = round((N.FIT_S + 600) / dt)
        npost = round(times[-1] / dt) + 1
        if y.shape[1] < npre + npost:
            continue
        day = int((t_start + npre * dt) // 86400)
        real = channels_for(sid, s, comps, dt, y, npre, npost, lag, R)
        sim_post = np.stack([N.simulate(ch.model, ch.y[:npre], np.isfinite(y[ci, npre:npre + npost]), rng)
                             for ci, ch in enumerate(real)])
        sim = channels_for(sid, s, comps, dt, y, npre, npost, lag, R, post=sim_post)
        istats += innovation_stats(real)
        for key, chs in (("real", real), ("sim", sim)):
            L = LK.SeismicTerm(cat, timing, {"lh": R}, chs, merr).loglik(rows, times)
            rec[key].append((np.logaddexp.reduce(L, axis=0) - np.log(L.shape[0])) / np.log(10.0))
        days.append(day)
        for _ in range(a.signal):
            truth = int(rng.integers(a.rows))
            A, tau = merr.draw(rng)
            x = Y.row_synthetic(R, cat.units[cat.indptr[truth]:cat.indptr[truth + 1]],
                                cat.slip[cat.indptr[truth]:cat.indptr[truth + 1]],
                                timing.onset_s[cat.indptr[truth]:cat.indptr[truth + 1]], float(timing.rise_s[truth]))
            for key, chs in (("real_sig", real), ("sim_sig", sim)):
                chs2 = []
                for ch in chs:
                    k = np.arange(npost) - round(tau / dt)
                    sg = np.where(k >= 0, x[s, ch.c][np.clip(k, 0, x.shape[-1] - 1)], 0.0)
                    y2 = ch.y.copy()
                    y2[npre:] += A * sg
                    chs2.append(LK.Channel(**{**ch.__dict__, "y": y2}))
                L = LK.SeismicTerm(cat, timing, {"lh": R}, chs2, merr).loglik(rows, times)
                other = np.delete(L, truth, axis=0) - L[truth]
                rec[key].append((np.logaddexp.reduce(other, axis=0) - np.log(other.shape[0])) / np.log(10.0))
            days_sig.append(day)
    out = {"zone": a.zone, "rows": a.rows, "windows": len(days), "days": len(set(days)), "horizons_min": hz,
           "merr": merr.to_json(), "innovations": istats, "tails": {}}
    brng = np.random.default_rng(1)
    for key, v in rec.items():
        if not v:
            continue
        V = np.asarray(v)
        dd = days if key in ("real", "sim") else days_sig
        out["tails"][key] = {str(h): tail(V[:, j], dd, brng) for j, h in enumerate(hz)}
    out["s"] = round(time.perf_counter() - t_all, 1)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["tails"], indent=1))


if __name__ == "__main__":
    main()
