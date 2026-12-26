"""How early the W band's signal becomes detectable under each low-pass form (decision C6; docs/v3/
seismic_likelihood.md, "Phase 4"). The zero-phase low-pass (C6 C) spreads each node trace's energy to before its
first P; the window keeps it from the store's first P minus 10 s (C2 C). A signal before the event's first
arrival at a station is physically impossible; this measures how much of it an agent and the oracle can see.

Per truth row (drawn as the decisiveness bench draws them) and station, the row's Z synthetic in the W band three
ways (no low-pass; the causal 4-pole Butterworth at 10 mHz of the responses, as C4 was first built; the zero-phase
one of the node traces before the window, C6 C; and, for comparison, no low-pass and the zero-phase one with the
window 2 s before the store's first P and a 2 s taper), with A = 1 and no shift (a station's timing error moves its
synthetic and its first arrival together). t_on is the row's first arrival at the station: the earliest, over
its patches, of the patch's onset plus the store's first P at the patch's node. The noise model is the station's
own (or a random) real hour before an origin from the noise pool, fitted by Burg as the generator and the oracle
fit it.

- The oracle: the whitened synthetic's energy (1/2) sum v^2 / sigma^2, in nats (the expected log likelihood
  ratio of the signal against none, which is what an exact oracle gains), over [t_on - 10, t_on - 5),
  [t_on - 5, t_on), [t_on, t_on + 10) and [t_on, t_on + 60); and, over the network, the first time the summed
  energy of everything up to it reaches 1, 5 and 20 nats, from the row's first arrival anywhere (no latency).
- An agent: the synthetic's largest |x| in [t_on - 10, t_on) over the rms of the real noise in the W band (1-10 mHz,
  zero phase, the hour before the origin), and the same for [t_on, t_on + 10); and the first time |x| reaches 3
  times that rms (``t_amp3``, from t_on; the oracle's first nat at the station: ``t_nat1``).

With ``--pstore DIR --pnoise-pool NPZ`` the same for the P band (``--bands p``: the P band only): the P store v1 as
the desk windows it (10 s before its model's first P, ``config.p_store``) and with the 2 s lead, no low-pass (the P
band has none), 5 samples/s; t_on from the P store's first P; the agent's view against the real vertical noise's
rms in 0.01-1 Hz (the P band's calibrated band). The P store's own pre-P energy (``docs/v3/pstore.md``: ringing
from QSSP's cut at 1.25 Hz, 1.2-1.8 s before P; onsets up to 7 s ahead of the ray at 5-15 deg from 18-80 km) is
what this measures there.

``--final`` (phase 5): only the configuration's own form of each band (``w_config``: the zero-phase low-pass with
``config.window``; ``p_config``: ``config.p_store``), which under C9 B is the 2 s lead and 2 s taper; with
``--station-set`` the fixed station set (``stations_v1``) cut to the zone as the bench cuts it.

usage: python scripts/v3_seis_precursor.py --store DIR --ptimes JSON (--stations FILE | --station-set JSON)
       --noise-pool NPZ --out JSON [--zone kuril_kamchatka_r14] [--kin ...] [--rows 20000] [--seed 1]
       [--random 62 --truth-seed 0] [--procs 32] [--pstore DIR --pnoise-pool NPZ [--bands w,p | p]] [--final]"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_seis_lik_bench as BN

from tsunamisim_v2 import faults, prior
from tsunamisim_v3.seismic import config
from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y

W_VARIANTS = ("none", "causal", "zero_phase", "none_lead2", "zero_phase_lead2")
P_VARIANTS = ("p_lead10", "p_lead2")
NATS = (1.0, 5.0, 20.0)
P_HI_S = 2400.0                     # the P band's synthetics to here (s), or to the P store's last sample
_G: dict = {}


def one_row(args):
    ie, truth = args
    g = _G
    cat, timing, basis, stations = g["cat"], g["timing"], g["basis"], g["stations"]
    units = cat.units[cat.indptr[truth]:cat.indptr[truth + 1]]
    slip = cat.slip[cat.indptr[truth]:cat.indptr[truth + 1]]
    on = timing.onset_s[cat.indptr[truth]:cat.indptr[truth + 1]]
    rise = float(timing.rise_s[truth])
    band = g["band"]
    if band == "w":
        gf, gz = g["gf"], g["gz"]
        runs = (("none", gf, 0.0), ("causal", gf, config.W_LOWPASS_HZ), ("zero_phase", gz, 0.0),
                ("none_lead2", g["gf2"], 0.0), ("zero_phase_lead2", g["gz2"], 0.0))
        if g["final"]:
            runs = (("w_config", gz, 0.0),)
        dt, n_t, pool, sos = 1.0, BN.HORIZON_S, g["pool"], g["sos_w"]
    else:
        gf = g["gp"]
        runs = (("p_lead10", gf, 0.0), ("p_lead2", g["gp2"], 0.0))
        if g["final"]:
            runs = (("p_config", gf, 0.0),)
        dt, pool, sos = gf.dt, g["ppool"], g["sos_p"]
        n_t = min(round(P_HI_S / dt), gf.n_t)
    variants = tuple(r[0] for r in runs)
    xs = {v: [] for v in variants}
    for c0 in range(0, len(stations), 8):                  # 8 stations at a time (memory)
        sub = stations[c0:c0 + 8]
        for name, store, lp in runs:
            R = Y.build_responses(store, basis, sub, BN.MU, units=np.unique(units), hi=n_t, comps=("Z",),
                                  lowpass_hz=lp)
            xs[name].extend(Y.row_synthetic(R, units, slip, on, rise)[:, 0])
    src = basis.sources
    out = []
    t = np.arange(n_t, dtype=np.float64) * dt
    cum = {v: np.zeros(n_t) for v in variants}
    t_first = np.inf
    rng = np.random.default_rng([g["seed"], ie] + ([1] if band == "p" else []))
    pad = round(600 / dt)
    for s, st in enumerate(stations):
        tps = []
        for k, u in enumerate(units):
            d = float(S.geometry(src[u].lat, src[u].lon, st.lat, st.lon)[0])
            iz, ix, _ = gf.nodes(src[u].depth_km, d)[0]
            tps.append(float(gf.window.tp_s[iz, ix]) + float(on[k]))
        t_on = min(tps)
        t_first = min(t_first, t_on)
        same = pool["by_sid"].get(st.sid)
        seg = int(rng.choice(same)) if same else int(rng.integers(len(pool["sid"])))
        pre = np.asarray(pool["noise"][seg, 0] if band == "w" else pool["noise"][seg], np.float64)
        npre = pre.size
        model = N.fit_ar(pre[-round(N.FIT_S / dt):], method=config.NOISE_FIT)
        a_poly = np.r_[1.0, -np.asarray(model["phi"])]
        nrms = float(np.sqrt(np.mean(sosfiltfilt(sos, pre - pre.mean())[pad:npre - pad] ** 2)))
        rec = {"sid": st.sid, "t_on": round(t_on, 1)}
        for v in variants:
            x = np.asarray(xs[v][s], np.float64)
            e = 0.5 * (lfilter(a_poly, [1.0], x) / model["sigma"]) ** 2
            cum[v] += np.cumsum(e)

            def nats(a0, a1, e=e, t_on=t_on):
                m = (t >= t_on + a0) & (t < t_on + a1)
                return round(float(e[m].sum()), 4)
            pre_m = (t >= t_on - 10) & (t < t_on)
            post_m = (t >= t_on) & (t < t_on + 10)
            k3 = np.flatnonzero((np.abs(x) >= 3.0 * nrms) & (t >= t_on - 30.0))     # the agent's first sight
            nk = np.flatnonzero(np.cumsum(e) >= 1.0)                                 # the oracle's first nat here
            rec[v] = {"nats_m10_m5": nats(-10, -5), "nats_m5_0": nats(-5, 0), "nats_0_10": nats(0, 10),
                      "nats_0_60": nats(0, 60),
                      "amp_snr_pre": round(float(np.abs(x[pre_m]).max(initial=0.0)) / nrms, 4),
                      "amp_snr_post10": round(float(np.abs(x[post_m]).max(initial=0.0)) / nrms, 4),
                      "t_amp3": round(float(t[k3[0]] - t_on), 2) if k3.size else None,
                      "t_nat1": round(float(t[nk[0]] - t_on), 2) if nk.size else None}
        out.append(rec)
    net = {}
    for v in variants:
        net[v] = {}
        for q in NATS:
            k = np.flatnonzero(cum[v] >= q)
            net[v][f"{q:g}"] = round(float(t[k[0]] - t_first), 1) if k.size else None
    return {"episode": ie, "band": band, "truth": int(truth), "t_first": round(t_first, 1), "network": net,
            "stations": out}


def one_row_all(args):
    out = []
    for band in _G["bands"]:
        _G["band"] = band
        out.append(one_row(args))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--store", "--ptimes", "--noise-pool", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--stations", default="", help="a station list (load_stations)")
    ap.add_argument("--station-set", default="", help="the fixed station set (stations_v1.json)")
    ap.add_argument("--final", action="store_true", help="only the configuration's own form of each band")
    ap.add_argument("--zone", default="kuril_kamchatka_r14")
    ap.add_argument("--kin", default="data/v2/prior/kuril_kamchatka_kinematic.json")
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--random", type=int, default=62)
    ap.add_argument("--truth-seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--pstore", default="", help="the P store v1: also the P band")
    ap.add_argument("--pnoise-pool", default="", help="npz of real pre-origin vertical noise at 5 sps")
    ap.add_argument("--bands", default="w,p", help="with --pstore: w,p or p")
    a = ap.parse_args()
    t0 = time.perf_counter()
    pt = json.loads(Path(a.ptimes).read_text())
    gf = S.GFStore.from_dir(a.store, window=config.window(np.asarray(pt["tp_s"])))
    p = prior.load_params(a.zone)
    basis = faults.load_basis(p["basis"])
    cat, timing, _ = BN.draw_catalogue(prior.Prior(p, basis), basis, json.loads(Path(a.kin).read_text()), a.rows,
                                       a.seed)
    w2 = S.PWindow(tp_s=np.asarray(pt["tp_s"]), pre_s=2.0, taper_s=2.0)     # a shorter lead, for comparison
    z = np.load(a.noise_pool)
    pool = {"noise": z["noise"], "sid": z["sid"], "by_sid": {}}
    for k, sid in enumerate(z["sid"]):
        pool["by_sid"].setdefault(str(sid), []).append(k)
    if bool(a.stations) == bool(a.station_set):
        raise SystemExit("give --stations or --station-set")
    sts = BN.load_station_set(a.station_set) if a.station_set else BN.load_stations(a.stations)
    _G.update(cat=cat, timing=timing, basis=basis, stations=BN.zone_stations(basis, sts), final=a.final,
              gf=gf, gz=dataclasses.replace(gf, lowpass_hz=config.W_LOWPASS_HZ), pool=pool, seed=a.seed + 77,
              gf2=dataclasses.replace(gf, window=w2), gz2=dataclasses.replace(gf, window=w2,
                                                                               lowpass_hz=config.W_LOWPASS_HZ),
              sos_w=butter(4, [1e-3, 1e-2], btype="bandpass", fs=1.0, output="sos"))
    bands = [b for b in a.bands.split(",") if b == "w" or (b == "p" and a.pstore)]
    if a.pstore:
        gp = config.p_store(a.pstore)
        zp = np.load(a.pnoise_pool)
        ppool = {"noise": zp["noise"], "sid": zp["sid"], "by_sid": {}}
        for k, sid in enumerate(zp["sid"]):
            ppool["by_sid"].setdefault(str(sid), []).append(k)
        _G.update(gp=gp, gp2=dataclasses.replace(gp, window=S.PWindow(tp_s=gp.window.tp_s, pre_s=2.0, taper_s=2.0)),
                  ppool=ppool, sos_p=butter(4, [1e-2, 1.0], btype="bandpass", fs=1.0 / gp.dt, output="sos"))
    _G["bands"] = bands
    truths = [int(t) for t in np.random.default_rng(a.truth_seed).integers(a.rows, size=a.random)]
    with mp.get_context("fork").Pool(a.procs) as pool_:
        res = [r for rs in pool_.map(one_row_all, list(enumerate(truths)), chunksize=1) for r in rs]
    summ = {}
    if a.final:
        variants = [v for b in bands for v in (("w_config",) if b == "w" else ("p_config",))]
    else:
        variants = [v for b in bands for v in (W_VARIANTS if b == "w" else P_VARIANTS)]
    for v in variants:
        st = [r[v] for e in res for r in e["stations"] if v in r]
        q = {}
        for key in ("nats_m10_m5", "nats_m5_0", "nats_0_10", "nats_0_60", "amp_snr_pre", "amp_snr_post10"):
            arr = np.array([x[key] for x in st])
            q[key] = {"median": round(float(np.median(arr)), 4), "q90": round(float(np.quantile(arr, 0.9)), 4),
                      "max": round(float(arr.max()), 4)}
        q["share_amp_snr_pre_ge3"] = round(float(np.mean([x["amp_snr_pre"] >= 3 for x in st])), 4)
        for key in ("t_amp3", "t_nat1"):        # seconds from the station's first arrival (negative: before it)
            arr = np.array([x[key] for x in st if x.get(key) is not None])
            q[key] = {"n": int(arr.size), "q10": round(float(np.quantile(arr, 0.1)), 2),
                      "median": round(float(np.median(arr)), 2), "q90": round(float(np.quantile(arr, 0.9)), 2),
                      "share_before_0": round(float(np.mean(arr < 0)), 4),
                      "share_before_m1": round(float(np.mean(arr < -1)), 4)} if arr.size else None
        q["share_nats_pre_ge3"] = round(float(np.mean([x["nats_m10_m5"] + x["nats_m5_0"] >= 3 for x in st])), 4)
        q["network_s"] = {f"{n:g}": [e["network"][v][f"{n:g}"] for e in res if v in e["network"]] for n in NATS}
        summ[v] = q
    out = {"zone": a.zone, "rows": a.rows, "truths": truths, "stations": len(_G["stations"]),
           "config": config.describe(), "summary": summ, "episodes": res, "s": round(time.perf_counter() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({v: {k: x for k, x in q.items() if k != "network_s"} for v, q in summ.items()}, indent=1))
    for v in variants:
        for n in NATS:
            arr = np.array([x for x in summ[v]["network_s"][f"{n:g}"] if x is not None])
            print(f"{v:10s} network reaches {n:4g} nats at (s after the first arrival) median "
                  f"{np.median(arr):.1f} min {arr.min():.1f} max {arr.max():.1f} (n {arr.size})")


if __name__ == "__main__":
    main()
