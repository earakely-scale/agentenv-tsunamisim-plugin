"""Cost of the oracle's seismic likelihood on a real zone, the W-phase store v1 and a real station set
(docs/v3/seismic_likelihood.md, "Cost").

One zone: its unit sources, N prior draws with their rupture timing (the kinematic block of a prior file), the
stations with every unit source at 5-90 degrees. The zone's unit-slip responses at every station are built once
(``synth.build_responses``, in parallel, cached as .npy files). Then per episode: a truth row (the first draw near a
target Mw, or drawn at random), its records written by the generator (``lik.record``: AR noise fitted on a simulated
pre-origin hour, or on a real one from ``--noise-pool``; latency per network; model error per station and band),
and the oracle's staged loop on the seismic term alone: the rows alive at a stage are scored to its end
(``SeismicTerm.loglik``) and rows more than PRUNE nats below the best leave. Prints and writes the time per stage
and per episode and the posterior's spread at each stage end (the decisiveness runs: "Decisiveness with the
calibrated laws"). ``--pre-s``/``--taper-s`` set the responses' pre-P window and ``--lowpass`` low-passes them.

usage: python scripts/v3_seis_lik_bench.py --store DIR --ptimes JSON --stations FILE --cache DIR --out JSON
       [--zone kuril_kamchatka_r14] [--kin data/v2/prior/kuril_kamchatka_kinematic.json] [--rows 20000] [--seed 1]
       [--mw 8.3,8.8 | --random K --truth-seed S] [--noise 1e-6] [--stages 2,3,4,5,6,8,10,12,15,20,30,60,120] [--workers 32] [--pwindow]
       [--merr sigma_a,sigma_tau,tau_max] [--shape sigma_g,lag_s,...] [--pre-s 60] [--taper-s 20] [--lowpass HZ]
       [--noise-pool NPZ]"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from tsunamisim_v2 import faults, kinematic, prior
from tsunamisim_v3.seismic import lik as LK
from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y

MU = 4e10
HORIZON_S = 7200
PW_AFTER_S = 240.0                 # the emulated P-window channel: [first P - 60 s, last P + PW_AFTER_S] per station


def load_stations(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("|")
        out.setdefault(f"{f[0]}.{f[1]}", (float(f[2]), float(f[3])))
    return [Y.Station(k, v[0], v[1]) for k, v in sorted(out.items())]


def zone_stations(basis, stations, lo=5.05, hi=89.95):
    plat = np.array([u.lat for u in basis.sources])
    plon = np.array([u.lon for u in basis.sources])
    keep = []
    for st in stations:
        d = S.geometry(plat, plon, st.lat, st.lon)[0]
        if d.min() >= lo and d.max() <= hi:
            keep.append(st)
    return keep


class Cat:
    def __init__(self, indptr, units, slip):
        self.indptr, self.units, self.slip = indptr, units, slip


def draw_catalogue(pr, basis, kin_p, n, seed):
    units, slip, onset, rise, mw, ip = [], [], [], [], [], [0]
    for i in range(n):
        s = pr.scenario(seed, i)
        kin = kinematic.draw(kin_p, seed, i, s.m0_nm)
        on = kinematic.unit_onsets_s(basis, s, kin) if kin is not None else np.zeros(len(s.units))
        units.append(np.asarray(s.units, np.int64))
        slip.append(np.asarray(s.slip_m, np.float64))
        onset.append(np.floor(on / Y.ONSET_DT_S + 0.5) * Y.ONSET_DT_S)
        rise.append(kin.rise_s if kin is not None else 0.0)
        mw.append(s.mw)
        ip.append(ip[-1] + len(s.units))
    cat = Cat(np.asarray(ip, np.int64), np.concatenate(units), np.concatenate(slip))
    return cat, Y.RowTiming(onset_s=np.concatenate(onset), rise_s=np.asarray(rise)), np.asarray(mw)


# ---------------------------------------------------------------- responses (parallel, cached)

_G: dict = {}


def _build_one(args):
    key, s, path = args
    gf, basis, stations, hi, comps, lowpass = _G[key]
    if not os.path.exists(path):
        R1 = Y.build_responses(gf, basis, [stations[s]], MU, hi=hi, comps=comps)
        d = R1.data[0]
        if lowpass:                         # a causal low-pass of the released band (zero stays zero before lo)
            d = sosfilt(butter(4, lowpass, fs=1.0 / gf.dt, output="sos"), d, axis=-1).astype(np.float32)
        np.save(path + ".tmp.npy", d)
        os.replace(path + ".tmp.npy", path)
        return int(R1.lo[0]), R1.first[:, 0]
    a = np.load(path, mmap_mode="r")
    return hi - a.shape[-1], None


def build_cached(key, gf, basis, stations, hi, comps, cache, workers, lowpass=0.0):
    _G[key] = (gf, basis, stations, hi, comps, lowpass)
    paths = [str(Path(cache) / f"{key}_{st.sid}.npy") for st in stations]
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_build_one, [(key, s, p) for s, p in enumerate(paths)], chunksize=1)
    data = [np.load(p, mmap_mode="r") for p in paths]
    lo = np.array([hi - d.shape[-1] for d in data], np.int64)
    R = Y.Responses(store=key, dt=gf.dt, t0=gf.t0, comps=tuple(comps), stations=list(stations),
                    patches=np.arange(basis.n), lo=lo, hi=hi, first=np.zeros((basis.n, len(stations)), np.int64),
                    data=data, meta={"built_s": round(time.perf_counter() - t0, 1)})
    del res
    return R


class Upsampled:
    """A cost stand-in for the 5 sps P-window store: the W-phase store's traces repeated 5 times (dt 0.2 s)."""

    def __init__(self, gf: S.GFStore, q: int, n_t: int):
        self.gf, self.q = gf, q
        self.n_t = n_t

    def tables(self, iz):
        a = self.gf.tables(iz)

        class _T:
            def __getitem__(_, ix):
                return np.repeat(np.asarray(a[ix])[:, :-(-self.n_t // self.q)], self.q, axis=-1)[:, :self.n_t]
        return _T()


# ---------------------------------------------------------------- one episode

def episode(cat, timing, mw, truth, Rs, stations, merr, noise_sd, rng, pw_windows=None, pool=None):
    units = cat.units[cat.indptr[truth]:cat.indptr[truth + 1]]
    slip = cat.slip[cat.indptr[truth]:cat.indptr[truth + 1]]
    on = timing.onset_s[cat.indptr[truth]:cat.indptr[truth + 1]]
    rise = float(timing.rise_s[truth])
    t0 = time.perf_counter()
    xs = {k: Y.row_synthetic(R, units, slip, on, rise) for k, R in Rs.items()}
    t_syn = time.perf_counter() - t0
    channels = []
    lat_net: dict[str, float] = {}
    tmax = merr.tau_max_s if merr.sigma_tau_s > 0 else 0
    for s, st in enumerate(stations):
        net = st.sid.split(".")[0]
        lat = lat_net.setdefault(net, float(rng.uniform(5.0, 30.0)))
        if pool is not None:                # real noise before the origin: the station's own if the pool has it
            same = pool["by_sid"].get(st.sid)
            seg = int(rng.choice(same)) if same else int(rng.integers(len(pool["sid"])))
        for key, R in Rs.items():
            A, tau = merr.draw(rng)                         # per station and band (decision L4 B)
            shape = merr.draw_shape(rng)                    # the L9 C prototype (no draw when off)
            dt = R.dt
            npre = round((N.FIT_S + 600) / dt)
            npost = R.hi - round(tmax / dt) - 1
            for c, comp in enumerate(R.comps):
                if pool is not None and key == "lh":
                    pre = np.asarray(pool["noise"][seg, c, -npre:], np.float64)
                else:
                    e = rng.standard_normal(npre + 2000)
                    pre = lfilter([1.0], [1.0, -1.6, 0.9], e)[2000:]           # a resonant 'microseism' plus white
                    pre = noise_sd * (pre / pre.std() + 0.3 * rng.standard_normal(npre))
                rel_pre = np.arange(-npre, 0) * dt + lat
                model = N.fit_at_origin(pre, rel_pre, npre, dt)
                present = np.ones(npost, bool)
                if key == "pw":
                    a, b = pw_windows[s]
                    k = np.arange(npost) * dt
                    present = (k >= a) & (k < b)
                y = LK.record(xs[key][s, c], A, round(tau / dt), model, pre, present, rng,
                              [(g, round(lag / dt)) for g, lag in shape])
                rel = np.r_[rel_pre, np.arange(npost) * dt + lat]
                channels.append(LK.Channel(sid=st.sid, comp=comp, store=key, s=s, c=c, t0=-npre * dt, dt=dt, y=y,
                                           release=rel, model=model))
    return channels, t_syn


def staged(term, n, stages_min, prune, mw=None, truth=None):
    """The oracle's staged loop. At each stage's end also the posterior over the rows still alive (equal prior
    weights; a pruned row is more than ``prune`` nats down): its effective number of rows 1 / sum p^2, the mean
    and sd of Mw and the truth's probability."""
    alive = np.arange(n)
    log = []
    c0 = 0
    times = 60.0 * np.arange(0, max(stages_min) + 1)
    for m in stages_min:
        cb = m + 1
        t0 = time.perf_counter()
        L = term.loglik(alive, times[:cb], c0)
        dt_s = time.perf_counter() - t0
        last = L[:, -1]
        keep = last >= last.max() - prune
        post = {}
        if mw is not None:
            w = np.exp(last - last.max())
            p = w / w.sum()
            mu = float(p @ mw[alive])
            post = {"ess": round(float(1.0 / (p @ p)), 2), "mw_mean": round(mu, 4),
                    "mw_sd": round(float(np.sqrt(max(0.0, p @ (mw[alive] - mu) ** 2))), 4),
                    "p_truth": float(p[alive == truth].sum()) if truth is not None else None}
        log.append({"t_end_min": m, "rows": int(alive.size), "kept": int(keep.sum()), "s": round(dt_s, 3), **post,
                    **{k: term.stats[k] for k in ("stations_with_signal", "filter", "synth", "bc", "logz")}})
        alive = alive[keep]
        c0 = cb
    return log, alive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--ptimes", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zone", default="kuril_kamchatka_r14")
    ap.add_argument("--kin", default="data/v2/prior/kuril_kamchatka_kinematic.json")
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mw", default="8.3,8.8")
    ap.add_argument("--random", type=int, default=0, help="instead of --mw: this many truths drawn uniformly")
    ap.add_argument("--truth-seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=1e-6)
    ap.add_argument("--stages", default="2,3,4,5,6,8,10,12,15,20,30,60,120")
    ap.add_argument("--prune", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--merr", default="0.2,1.5,4")
    ap.add_argument("--shape", default="", help="the L9 C prototype: sigma_g,lag_s,lag_s,...")
    ap.add_argument("--pwindow", action="store_true")
    ap.add_argument("--pre-s", type=float, default=60.0, help="the responses' window starts this long before first P")
    ap.add_argument("--taper-s", type=float, default=20.0, help="the window's raised-cosine taper (<= --pre-s)")
    ap.add_argument("--lowpass", type=float, default=0.0,
                    help="Hz: low-pass the W-band responses (causal 4-pole Butterworth) in the generator and the oracle")
    ap.add_argument("--noise-pool", default="",
                    help="npz of real pre-origin noise (noise [n, 3, n_t] at 1 sps, sid NET.STA): the W band's hour "
                         "before the origin is real (the station's own if present) and the AR model fitted on it "
                         "continues after the origin (decision L1 A)")
    ap.add_argument("--threads-note", default="")
    a = ap.parse_args()
    t_all = time.perf_counter()
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    pt = json.loads(Path(a.ptimes).read_text())
    gf = S.GFStore.from_dir(a.store, window=S.PWindow(tp_s=np.asarray(pt["tp_s"]), pre_s=a.pre_s, taper_s=a.taper_s))
    p = prior.load_params(a.zone)
    basis = faults.load_basis(p["basis"])
    pr = prior.Prior(p, basis)
    kin_p = json.loads(Path(a.kin).read_text())
    stations = zone_stations(basis, load_stations(a.stations))
    t0 = time.perf_counter()
    cat, timing, mw = draw_catalogue(pr, basis, kin_p, a.rows, a.seed)
    t_cat = time.perf_counter() - t0
    npairs = int(cat.indptr[-1])
    print(f"{a.zone}: {basis.n} units, {len(stations)} stations, {a.rows} rows ({npairs} pairs) in {t_cat:.1f} s",
          flush=True)
    lp_key = f"_lp{round(a.lowpass * 1e4)}" if a.lowpass else ""
    Rs = {"lh": build_cached(f"{a.zone}_lh{lp_key}", gf, basis, stations, HORIZON_S, Y.COMPS, a.cache, a.workers,
                             a.lowpass)}
    print(f"responses lh: {Rs['lh'].meta['built_s']} s, {sum(d.nbytes for d in Rs['lh'].data) / 1e9:.1f} GB",
          flush=True)
    pw_windows = None
    if a.pwindow:
        plat = np.array([u.lat for u in basis.sources])
        plon = np.array([u.lon for u in basis.sources])
        pdep = np.array([u.depth_km for u in basis.sources])
        tp = np.asarray(pt["tp_s"])
        pw_windows = []
        for st in stations:
            d = S.geometry(plat, plon, st.lat, st.lon)[0]
            iz = np.clip(np.rint(pdep - 4).astype(int), 0, tp.shape[0] - 1)
            ix = np.clip(np.rint((d - 5.0) / 0.1).astype(int), 0, tp.shape[1] - 1)
            t = tp[iz, ix]
            pw_windows.append((float(t.min() - 60.0), float(t.max() + PW_AFTER_S)))
        hi_s = min(HORIZON_S, max(b for _, b in pw_windows) + 10)
        n_t = round(hi_s / 0.2)
        up = Upsampled(gf, 5, n_t)
        gfp = S.GFStore(name="pw_emul", depths_km=gf.depths_km, dist0_deg=gf.dist0_deg, ddist_deg=gf.ddist_deg,
                        n_dist=gf.n_dist, dt=0.2, n_t=n_t, tables=up.tables,
                        window=S.PWindow(tp_s=np.asarray(pt["tp_s"]), pre_s=a.pre_s, taper_s=a.taper_s))
        Rs["pw"] = build_cached(f"{a.zone}_pw", gfp, basis, stations, n_t, ("Z",), a.cache, a.workers)
        print(f"responses pw (emulated): {Rs['pw'].meta['built_s']} s, "
              f"{sum(d.nbytes for d in Rs['pw'].data) / 1e9:.1f} GB", flush=True)
    sa, st_, tm_ = (float(x) for x in a.merr.split(","))
    sh = [float(x) for x in a.shape.split(",")] if a.shape else []
    merr = LK.ModelError(sa, st_, int(tm_), shape_sigma=sh[0] if sh else 0.0,
                         shape_lags_s=tuple(int(x) for x in sh[1:]))
    stages = [int(x) for x in a.stages.split(",")]
    out = {"zone": a.zone, "units": basis.n, "stations": len(stations), "rows": a.rows, "pairs": npairs,
           "pre_s": a.pre_s, "taper_s": a.taper_s, "lowpass_hz": a.lowpass,
           "catalogue_s": round(t_cat, 1), "responses": {k: R.meta for k, R in Rs.items()},
           "merr": merr.to_json(), "noise_sd": a.noise, "stages_min": stages, "prune": a.prune,
           "threads": os.environ.get("OMP_NUM_THREADS"), "episodes": []}
    pool = None
    if a.noise_pool:
        z = np.load(a.noise_pool)
        pool = {"noise": z["noise"], "sid": z["sid"], "by_sid": {}}
        for k, sid in enumerate(z["sid"]):
            pool["by_sid"].setdefault(str(sid), []).append(k)
        own = sum(st.sid in pool["by_sid"] for st in stations)
        print(f"noise pool: {len(pool['sid'])} segments; {own} of {len(stations)} stations have their own", flush=True)
        out["noise_pool"] = {"segments": len(pool["sid"]), "own_station": own}
    rng = np.random.default_rng(a.seed + 1000 + a.truth_seed)
    if a.random:
        truths = [int(t) for t in np.random.default_rng(a.truth_seed).integers(a.rows, size=a.random)]
    else:
        truths = [int(np.argmin(np.abs(mw - float(x)))) for x in a.mw.split(",")]
    for truth in truths:
        t0 = time.perf_counter()
        channels, t_syn = episode(cat, timing, mw, truth, Rs, stations, merr, a.noise, rng, pw_windows, pool)
        t_gen = time.perf_counter() - t0
        t0 = time.perf_counter()
        term = LK.SeismicTerm(cat, timing, Rs, channels, merr)
        t_prep = time.perf_counter() - t0
        log, alive = staged(term, a.rows, stages, a.prune, mw, truth)
        ep = {"truth": truth, "mw": round(float(mw[truth]), 3),
              "patches": int(cat.indptr[truth + 1] - cat.indptr[truth]), "generator_s": round(t_gen, 1),
              "generator_synth_s": round(t_syn, 2), "prep_s": round(t_prep, 1), "channels": len(channels),
              "stages": log, "oracle_s": round(sum(x["s"] for x in log), 1), "truth_kept": bool(truth in alive),
              "final_rows": int(alive.size)}
        out["episodes"].append(ep)
        print(json.dumps(ep), flush=True)
    out["total_s"] = round(time.perf_counter() - t_all, 1)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
