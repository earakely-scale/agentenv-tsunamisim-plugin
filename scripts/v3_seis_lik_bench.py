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
calibrated laws"). ``--pre-s``/``--taper-s`` set the responses' pre-P window and ``--lowpass`` low-passes them
(the synthetic only: the noise stays broadband, decision C4 as built). ``--law w_band`` is the calibrated station
law (``lik.W_BAND_ERROR``: C1 B, C2 C); ``--event c5`` adds the shared event error (``lik.EVENT_ERROR_C5``, C5 B),
which the generator draws once per episode and the oracle enumerates. ``--save-min`` writes the rows alive and
their log likelihood at those stage ends (npz per episode in ``--out-dir``). ``--check`` scores every row at the
minutes of ``--save-min`` with no pruning and writes, per episode, the log likelihood summed over the event grid
(M), its maximum over the grid (P, the profile) and the grid's argmax, and the whole grid for the truth and the
rows nearest it (the C5 B check). Phase 4 (V3's configuration, ``seismic.config``): the event error is on by default
(C7 B; ``--event none`` turns it off), ``--lowpass-zp 0.01`` is the W band's zero-phase low-pass (C6 C), ``--pstore``
puts the real P-window store v1 in the P band (each station's channel from 60 s before the first P of any patch to
``PW_AFTER_S`` after the last), ``--plaw`` sets its law and ``--pnoise-pool`` its real pre-origin noise (5 sps).
Phase 5 (the final configuration): ``--station-set`` the fixed 144 stations, ``--wcomps Z`` (real noise is vertical),
``--realdays`` the real days cut to the set and ``--latency`` the stream latency model: per episode a real day
(uniform over the days held) and an origin (uniform integer seconds in [600, 86400) after the day's start), each
station's real hour before the origin in counts, its real gaps after it, its stream latency, and the synthetic
through the channel's own instrument response (``instrument``; the filtered unit responses cached per station and
response).

usage: python scripts/v3_seis_lik_bench.py --store DIR --ptimes JSON (--stations FILE | --station-set JSON) --cache DIR
       --out JSON [--wcomps Z --realdays DIR --latency JSON]
       [--zone kuril_kamchatka_r14] [--kin data/v2/prior/kuril_kamchatka_kinematic.json] [--rows 20000] [--seed 1]
       [--mw 8.3,8.8 | --random K --truth-seed S] [--noise 1e-6] [--stages 2,3,4,5,6,8,10,12,15,20,30,60,120] [--workers 32] [--pwindow]
       [--merr sigma_a,sigma_tau,tau_max | --law w_band] [--event c5] [--shape sigma_g,lag_s,...] [--pre-s 10]
       [--taper-s 5] [--lowpass HZ] [--noise-pool NPZ] [--noise-fit burg|yw] [--save-min 3,4,5,10,20 --out-dir DIR]
       [--check] [--lowpass-zp 0.01] [--pstore DIR --plaw p_band --pnoise-pool NPZ] [--event c5|none]"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from tsunamisim_v2 import faults, kinematic, prior
from tsunamisim_v3.seismic import config
from tsunamisim_v3.seismic import instrument as I
from tsunamisim_v3.seismic import lik as LK
from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import realnoise as RN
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


def load_station_set(path):
    """The fixed station set (data/v3/seismic/stations_v1.json), sorted by id."""
    st = json.loads(Path(path).read_text())["stations"]
    return [Y.Station(x["id"], float(x["lat"]), float(x["lon"])) for x in sorted(st, key=lambda x: x["id"])]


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
        R1 = Y.build_responses(gf, basis, [stations[s]], MU, hi=hi, comps=comps, lowpass_hz=lowpass)
        d = R1.data[0]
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


# ---------------------------------------------------------------- real days (phase 5)

GAP = np.iinfo(np.int32).min
BAND_OF = {"lh": "w", "pw": "p"}


class RealDays:
    """The real days cut to the station set (scripts/v3_seis_realdays.py): per day and band a memory-mapped int32
    array [station, sample] from t0 = D - 1 h, the day's channel per station and band with its response key."""

    def __init__(self, root):
        self.root = Path(root)
        ix = json.loads((self.root / "index.json").read_text())
        self.ids, self.days, self.t0, self.fs = ix["stations"], ix["days"], ix["t0"], ix["fs"]
        self.chan = ix["channels"]
        self.row = {sid: k for k, sid in enumerate(self.ids)}
        self.resp = json.loads((self.root / "responses.json").read_text())
        self._mm: dict = {}

    def array(self, day: str, band: str) -> np.ndarray:
        if (day, band) not in self._mm:
            self._mm[(day, band)] = np.load(self.root / f"{day}_{band}.npy", mmap_mode="r")
        return self._mm[(day, band)]

    def rid(self, day: str, sid: str, band: str) -> str | None:
        c = self.chan[day].get(sid, {}).get(band)
        return c[2] if c else None


def _instr_one(args):
    src, dst, resp, fs = args
    if not os.path.exists(dst):
        sos = I.digital_sos(I.Response.from_json(resp), fs)
        out = I.apply(sos, np.load(src, mmap_mode="r"), axis=-1).astype(np.float32)
        np.save(dst + ".tmp.npy", out)
        os.replace(dst + ".tmp.npy", dst)
    return dst


def build_instrument(key, R, stations, rd, cache, workers):
    """Every (station, response) the zone's stations use over the real days: the unit responses (cached raw by
    ``build_cached`` under R.store) filtered by the response (``instrument``), cached as {R.store}_{sid}_{rid}.npy.
    Returns
    {(s, rid): memory-mapped array}."""
    band = BAND_OF[key]
    need = sorted({(s, r) for d in rd.days for s, st in enumerate(stations) if (r := rd.rid(d, st.sid, band))})
    jobs = []
    for s, r in need:
        if abs(rd.resp[r]["fs"] * R.dt - 1.0) > 1e-9:
            raise SystemExit(f"{r}: response rate {rd.resp[r]['fs']} is not the band's 1/{R.dt}")
        jobs.append((str(Path(cache) / f"{R.store}_{stations[s].sid}.npy"),
                     str(Path(cache) / f"{R.store}_{stations[s].sid}_{r}.npy"), rd.resp[r], 1.0 / R.dt))
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        paths = pool.map(_instr_one, jobs, chunksize=1)
    print(f"instrument {key}: {len(jobs)} (station, response) pairs in {time.perf_counter() - t0:.1f} s", flush=True)
    return {sr: np.load(pth, mmap_mode="r") for sr, pth in zip(need, paths, strict=True)}


def day_responses(Rs, F, rd, day, stations):
    """The episode's responses: per band, the stations with a channel that day, each with its response's filtered
    unit responses. Returns ({key: Responses}, {key: [index into stations]})."""
    out, sidx = {}, {}
    for key, R in Rs.items():
        sel = [(s, rd.rid(day, st.sid, BAND_OF[key])) for s, st in enumerate(stations)]
        sel = [(s, r) for s, r in sel if r is not None]
        ii = [s for s, _ in sel]
        out[key] = dataclasses.replace(R, stations=[stations[s] for s in ii], lo=np.asarray(R.lo)[ii],
                                       first=np.asarray(R.first)[:, ii], data=[F[key][sr] for sr in sel],
                                       meta={**R.meta, "day": day})
        sidx[key] = ii
    return out, sidx


def stream_release(lat: RN.StreamLatency, t: np.ndarray) -> np.ndarray:
    """When each sample (time t, s from the origin) is released: the end of its packet plus the delay
    (``realnoise.StreamLatency``; the packet phase is taken from the origin)."""
    return lat.delay_s + lat.phase_s + (np.floor((t - lat.phase_s) / lat.span_s) + 1.0) * lat.span_s


def episode_real(cat, timing, truth, Rs_ep, sidx, merr, rng, rd, day, u, latency, pw_windows, event, noise_fit,
                 erng):
    """One episode on a real day (phase 5): the origin u s after the day's start D; per station with a channel
    that day and band, the real record of the hour before the origin in counts (gaps as NaN), the AR model fitted
    on what is released by the origin, the real record's own gaps after it (and the P window), the station's
    stream latency drawn from its network's captured streams, the instrument-filtered synthetic. A channel whose
    released pre-origin samples are too few for a noise model is left out (the agent has none either)."""
    ea, et = event.draw(erng) if event is not None and event.on else (0.0, 0)
    emax = max(event.max_shift_s() if event is not None and event.on else 0, LK.EVENT_ERROR_C5.max_shift_s())
    units = cat.units[cat.indptr[truth]:cat.indptr[truth + 1]]
    slip = cat.slip[cat.indptr[truth]:cat.indptr[truth + 1]]
    on = timing.onset_s[cat.indptr[truth]:cat.indptr[truth + 1]]
    rise = float(timing.rise_s[truth])
    t0 = time.perf_counter()
    xs = {k: Y.row_synthetic(R, units, slip, on, rise) for k, R in Rs_ep.items()}
    t_syn = time.perf_counter() - t0
    law = {k: (merr[k] if isinstance(merr, dict) else merr) for k in Rs_ep}
    channels, dropped = [], 0
    for key, R in Rs_ep.items():
        band, me, dt = BAND_OF[key], law[key], R.dt
        arr = rd.array(day, band)
        k_o = round((3600 + u) / dt)
        tmax = me.tau_max_s if me.sigma_tau_s > 0 else 0
        npre = round((N.FIT_S + 600) / dt)
        npost = R.hi - round((tmax + emax) / dt) - 1
        t = np.arange(-npre, npost) * dt
        for j, st in enumerate(R.stations):
            raw = np.asarray(arr[rd.row[st.sid], k_o - npre:k_o + npost])
            y_all = np.where(raw == GAP, np.nan, raw.astype(np.float64))
            lat = RN.draw_stream_latency(latency[st.sid.split(".")[0]][band]["pairs"], rng.random(), rng.random())
            rel = stream_release(lat, t)
            A, tau = me.draw(rng)
            shape = me.draw_shape(rng)
            pre = y_all[:npre]
            try:
                model = N.fit_at_origin(pre, rel[:npre], npre, dt, method=noise_fit)
            except ValueError:
                dropped += 1
                continue
            present = np.isfinite(y_all[npre:])
            if key == "pw":
                a, b = pw_windows[sidx[key][j]]
                k = np.arange(npost) * dt
                present &= (k >= a) & (k < b)
            y = LK.record(xs[key][j, 0], A * np.exp(ea), round((tau + et) / dt), model, pre, present, rng,
                          [(g, round(lag / dt)) for g, lag in shape])
            channels.append(LK.Channel(sid=st.sid, comp=R.comps[0], store=key, s=j, c=0, t0=-npre * dt, dt=dt, y=y,
                                       release=rel, model=model))
    return channels, t_syn, (ea, et), dropped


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

def episode(cat, timing, mw, truth, Rs, stations, merr, noise_sd, rng, pw_windows=None, pool=None, event=None,
            noise_fit="burg", erng=None, ppool=None):
    ea, et = event.draw(erng if erng is not None else rng) if event is not None and event.on else (0.0, 0)
    # the records stop before the largest shift C5 B's grid can draw, with or without the event error, so runs with
    # and without it share the noise draws
    emax = max(event.max_shift_s() if event is not None and event.on else 0, LK.EVENT_ERROR_C5.max_shift_s())
    units = cat.units[cat.indptr[truth]:cat.indptr[truth + 1]]
    slip = cat.slip[cat.indptr[truth]:cat.indptr[truth + 1]]
    on = timing.onset_s[cat.indptr[truth]:cat.indptr[truth + 1]]
    rise = float(timing.rise_s[truth])
    t0 = time.perf_counter()
    xs = {k: Y.row_synthetic(R, units, slip, on, rise) for k, R in Rs.items()}
    t_syn = time.perf_counter() - t0
    channels = []
    lat_net: dict[str, float] = {}
    law = {k: (merr[k] if isinstance(merr, dict) else merr) for k in Rs}
    for s, st in enumerate(stations):
        net = st.sid.split(".")[0]
        lat = lat_net.setdefault(net, float(rng.uniform(5.0, 30.0)))
        if pool is not None:                # real noise before the origin: the station's own if the pool has it
            same = pool["by_sid"].get(st.sid)
            seg = int(rng.choice(same)) if same else int(rng.integers(len(pool["sid"])))
        if ppool is not None:
            same = ppool["by_sid"].get(st.sid)
            pseg = int(rng.choice(same)) if same else int(rng.integers(len(ppool["sid"])))
        for key, R in Rs.items():
            me = law[key]
            A, tau = me.draw(rng)                           # per station and band (decision L4 B)
            shape = me.draw_shape(rng)                      # the L9 C prototype (no draw when off)
            tmax = me.tau_max_s if me.sigma_tau_s > 0 else 0
            dt = R.dt
            npre = round((N.FIT_S + 600) / dt)
            npost = R.hi - round((tmax + emax) / dt) - 1
            for c, comp in enumerate(R.comps):
                if pool is not None and key == "lh":
                    pre = np.asarray(pool["noise"][seg, c, -npre:], np.float64)
                elif ppool is not None and key == "pw":
                    pre = np.asarray(ppool["noise"][pseg, -npre:], np.float64)
                else:
                    e = rng.standard_normal(npre + 2000)
                    pre = lfilter([1.0], [1.0, -1.6, 0.9], e)[2000:]           # a resonant 'microseism' plus white
                    pre = noise_sd * (pre / pre.std() + 0.3 * rng.standard_normal(npre))
                rel_pre = np.arange(-npre, 0) * dt + lat
                model = N.fit_at_origin(pre, rel_pre, npre, dt, method=noise_fit)
                present = np.ones(npost, bool)
                if key == "pw":
                    a, b = pw_windows[s]
                    k = np.arange(npost) * dt
                    present = (k >= a) & (k < b)
                y = LK.record(xs[key][s, c], A * np.exp(ea), round((tau + et) / dt), model, pre, present, rng,
                              [(g, round(lag / dt)) for g, lag in shape])
                rel = np.r_[rel_pre, np.arange(npost) * dt + lat]
                channels.append(LK.Channel(sid=st.sid, comp=comp, store=key, s=s, c=c, t0=-npre * dt, dt=dt, y=y,
                                           release=rel, model=model))
    return channels, t_syn, (ea, et)


def staged(term, n, stages_min, prune, mw=None, truth=None, save_min=(), saved=None):
    """The oracle's staged loop. At each stage's end also the posterior over the rows still alive (equal prior
    weights; a pruned row is more than ``prune`` nats down): its effective number of rows 1 / sum p^2, the mean
    and sd of Mw and the truth's probability. At the stage ends in ``save_min`` the rows alive and their log
    likelihood go into ``saved``."""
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
        if m in save_min and saved is not None:
            saved[f"rows_{m}"] = alive.copy()
            saved[f"L_{m}"] = last.copy()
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
    ap.add_argument("--stations", default="")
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
    ap.add_argument("--pre-s", type=float, default=10.0, help="the responses' window starts this long before first P")
    ap.add_argument("--taper-s", type=float, default=5.0, help="the window's raised-cosine taper (<= --pre-s)")
    ap.add_argument("--law", default="", help="w_band: the calibrated station law lik.W_BAND_ERROR (over --merr)")
    ap.add_argument("--plaw", default="", help="the P band's law: p_band (config.P_BAND_ERROR) or "
                                               "sigma_a,sigma_tau,tau_max,tau_step (default: the W band's)")
    ap.add_argument("--event", default="c5", help="c5 (lik.EVENT_ERROR_C5, on in V3: C7 B), none, or "
                                                  "sigma_loga,step,max_loga,sigma_tau,max_tau")
    ap.add_argument("--pstore", default="", help="the P-window store v1 (docs/v3/pstore.md) for the P band, in place "
                                                 "of --pwindow's emulation")
    ap.add_argument("--plowpass-zp", type=float, default=0.0,
                    help="Hz: an experiment, not V3's configuration: the P store's node traces low-passed with zero "
                         "phase before the window (store.GFStore.lowpass_hz), as C6 C does for the W band")
    ap.add_argument("--pnoise-pool", default="", help="npz of real pre-origin vertical noise at 5 sps (noise [n, n_t], "
                                                      "sid NET.STA) for the P band")
    ap.add_argument("--noise-fit", default="burg", choices=("burg", "yw"))
    ap.add_argument("--save-min", default="", help="stage ends (min) at which to save the rows alive and L")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--check", action="store_true", help="every row at --save-min's minutes, no pruning (C5 B check)")
    ap.add_argument("--only", type=int, default=-1, help="run only this episode (index into the truths)")
    ap.add_argument("--part", default="", help="i/n: run only the episodes with index % n == i (parallel parts)")
    ap.add_argument("--skip-done", action="store_true",
                    help="resume: skip an episode whose npz is already in --out-dir (each is written atomically)")
    ap.add_argument("--near", type=int, default=50, help="--check: the whole grid also for this many best rows")
    ap.add_argument("--lowpass", type=float, default=0.0,
                    help="Hz: low-pass the W-band responses (causal 4-pole Butterworth) in the generator and the oracle")
    ap.add_argument("--lowpass-zp", type=float, default=0.0,
                    help="Hz: instead of --lowpass, the node traces low-passed with zero phase before the window "
                         "(C6 C, store.GFStore.lowpass_hz)")
    ap.add_argument("--noise-pool", default="",
                    help="npz of real pre-origin noise (noise [n, 3, n_t] at 1 sps, sid NET.STA): the W band's hour "
                         "before the origin is real (the station's own if present) and the AR model fitted on it "
                         "continues after the origin (decision L1 A)")
    ap.add_argument("--station-set", default="", help="instead of --stations: the fixed station set (data/v3/seismic/"
                                                       "stations_v1.json)")
    ap.add_argument("--wcomps", default="ZNE", help="the W band's components (Z: real noise is vertical only)")
    ap.add_argument("--realdays", default="", help="phase 5: the real days cut to the station set "
                                                   "(scripts/v3_seis_realdays.py): real noise, gaps and instruments")
    ap.add_argument("--latency", default="", help="with --realdays: the stream latency model (data/v3/seismic/"
                                                  "latency.json)")
    ap.add_argument("--build-only", action="store_true", help="build the responses (and instruments) and stop")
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
    stations = zone_stations(basis, load_station_set(a.station_set) if a.station_set else load_stations(a.stations))
    t0 = time.perf_counter()
    cat, timing, mw = draw_catalogue(pr, basis, kin_p, a.rows, a.seed)
    t_cat = time.perf_counter() - t0
    npairs = int(cat.indptr[-1])
    print(f"{a.zone}: {basis.n} units, {len(stations)} stations, {a.rows} rows ({npairs} pairs) in {t_cat:.1f} s",
          flush=True)
    lp_key = f"_lp{round(a.lowpass * 1e4)}" if a.lowpass else ""
    gf_lh = gf
    if a.lowpass_zp:
        if a.lowpass:
            raise SystemExit("--lowpass-zp replaces --lowpass")
        lp_key = f"_zp{round(a.lowpass_zp * 1e4)}"
        gf_lh = dataclasses.replace(gf, lowpass_hz=a.lowpass_zp)
    wcomps = tuple(a.wcomps)
    wkey = f"{a.zone}_lh{lp_key}" + ("" if wcomps == Y.COMPS else "_" + "".join(wcomps))
    Rs = {"lh": build_cached(wkey, gf_lh, basis, stations, HORIZON_S, wcomps, a.cache, a.workers, a.lowpass)}
    print(f"responses lh: {Rs['lh'].meta['built_s']} s, {sum(d.nbytes for d in Rs['lh'].data) / 1e9:.1f} GB",
          flush=True)
    pw_windows = None
    if a.pstore:
        gp = config.p_store(a.pstore)
        pkey = f"{a.zone}_pz1"
        if a.plowpass_zp:
            gp = dataclasses.replace(gp, lowpass_hz=a.plowpass_zp)
            pkey += f"_zp{round(a.plowpass_zp * 1e4)}"
        tp = gp.window.tp_s
        pdep = np.array([u.depth_km for u in basis.sources])
        plat = np.array([u.lat for u in basis.sources])
        plon = np.array([u.lon for u in basis.sources])
        pw_windows = []
        for st in stations:
            d = S.geometry(plat, plon, st.lat, st.lon)[0]
            t = np.array([tp[iz, ix] for z, dd in zip(pdep, d) for iz, ix, _ in [gp.nodes(z, dd)[0]]])
            pw_windows.append((float(t.min() - 60.0), float(t.max() + PW_AFTER_S)))
        n_t = round(min(HORIZON_S, max(b for _, b in pw_windows) + 10) / gp.dt)
        Rs["pw"] = build_cached(pkey, gp, basis, stations, n_t, ("Z",), a.cache, a.workers)
        print(f"responses pw (P store v1): {Rs['pw'].meta['built_s']} s, "
              f"{sum(d.nbytes for d in Rs['pw'].data) / 1e9:.1f} GB", flush=True)
    elif a.pwindow:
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
    if a.law == "w_band":
        if sh:
            raise SystemExit("--law w_band with --shape: not built together")
        merr = LK.W_BAND_ERROR
    if a.plaw:
        if a.plaw == "p_band":
            if config.P_BAND_ERROR is None:
                raise SystemExit("config.P_BAND_ERROR is not set (the P band is not calibrated)")
            pl = config.P_BAND_ERROR
        else:
            q = [float(x) for x in a.plaw.split(",")]
            pl = LK.ModelError(q[0], q[1], q[2], tau_step_s=q[3])
        merr = {"lh": merr, "pw": pl}
    event = None
    if a.event == "c5":
        event = LK.EVENT_ERROR_C5
    elif a.event and a.event != "none":
        e = [float(x) for x in a.event.split(",")]
        event = LK.EventError.regular(e[0], e[1], e[2], e[3], int(e[4]))
    save_min = [int(x) for x in a.save_min.split(",")] if a.save_min else []
    if (save_min or a.check) and not a.out_dir:
        raise SystemExit("--save-min/--check need --out-dir")
    if a.out_dir:
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    stages = [int(x) for x in a.stages.split(",")]
    if save_min and not a.check and not set(save_min) <= set(stages):
        raise SystemExit("--save-min must be stage ends")
    out = {"zone": a.zone, "units": basis.n, "stations": len(stations), "rows": a.rows, "pairs": npairs,
           "pre_s": a.pre_s, "taper_s": a.taper_s, "lowpass_hz": a.lowpass, "lowpass_zp_hz": a.lowpass_zp,
           "noise_fit": a.noise_fit,
           "event": event.to_json() if event is not None else None, "check": a.check,
           "catalogue_s": round(t_cat, 1), "responses": {k: R.meta for k, R in Rs.items()},
           "merr": {k: v.to_json() for k, v in merr.items()} if isinstance(merr, dict) else merr.to_json(),
           "pstore": a.pstore or None, "noise_sd": a.noise, "stages_min": stages, "prune": a.prune,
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
    ppool = None
    if a.pnoise_pool:
        z = np.load(a.pnoise_pool)
        ppool = {"noise": z["noise"], "sid": z["sid"], "by_sid": {}}
        for k, sid in enumerate(z["sid"]):
            ppool["by_sid"].setdefault(str(sid), []).append(k)
        own = sum(st.sid in ppool["by_sid"] for st in stations)
        print(f"P noise pool: {len(ppool['sid'])} segments; {own} of {len(stations)} stations have their own",
              flush=True)
        out["pnoise_pool"] = {"segments": len(ppool["sid"]), "own_station": own}
    rd = latency = F = None
    if a.realdays:
        if not a.latency or not a.station_set or wcomps != ("Z",):
            raise SystemExit("--realdays needs --latency, --station-set and --wcomps Z")
        rd = RealDays(a.realdays)
        latency = json.loads(Path(a.latency).read_text())["networks"]
        F = {key: build_instrument(key, R, stations, rd, a.cache, a.workers) for key, R in Rs.items()}
        out["realdays"] = {"days": len(rd.days), "instrument_pairs": {k: len(v) for k, v in F.items()},
                           "version": I.INSTRUMENT_VERSION}
    if a.build_only:
        Path(a.out).write_text(json.dumps(out, indent=1))
        return
    if a.random:
        truths = [int(t) for t in np.random.default_rng(a.truth_seed).integers(a.rows, size=a.random)]
    else:
        truths = [int(np.argmin(np.abs(mw - float(x)))) for x in a.mw.split(",")]
    for ie, truth in enumerate(truths):
        if a.only >= 0 and ie != a.only:
            continue
        if a.part and ie % int(a.part.split("/")[1]) != int(a.part.split("/")[0]):
            continue
        if a.skip_done and a.out_dir and (Path(a.out_dir) / f"t{a.truth_seed}_{ie}.npz").exists():
            continue
        # each episode's draws are its own (so --only gives the same episode), and the event error has its own
        # stream: runs with and without it share the station errors and the noise
        rng = np.random.default_rng([a.seed + 1000 + a.truth_seed, ie])
        erng = np.random.default_rng([a.seed + 1000 + a.truth_seed, ie, 1])
        t0 = time.perf_counter()
        extra = {}
        if rd is not None:
            day = rd.days[int(rng.integers(len(rd.days)))]
            u = int(rng.integers(600, 86400))
            Rs_ep, sidx = day_responses(Rs, F, rd, day, stations)
            channels, t_syn, (ea, et), dropped = episode_real(cat, timing, truth, Rs_ep, sidx, merr, rng, rd, day, u,
                                                              latency, pw_windows, event, a.noise_fit, erng)
            extra = {"day": day, "origin_s": u, "dropped": dropped,
                     "stations": {k: len(R.stations) for k, R in Rs_ep.items()}}
        else:
            Rs_ep = Rs
            channels, t_syn, (ea, et) = episode(cat, timing, mw, truth, Rs, stations, merr, a.noise, rng,
                                                pw_windows, pool, event, a.noise_fit, erng, ppool)
        t_gen = time.perf_counter() - t0
        t0 = time.perf_counter()
        term = LK.SeismicTerm(cat, timing, Rs_ep, channels, merr, event=event)
        t_prep = time.perf_counter() - t0
        ep = {"truth": truth, "mw": round(float(mw[truth]), 3), "event_draw": [ea, et],
              "patches": int(cat.indptr[truth + 1] - cat.indptr[truth]), "generator_s": round(t_gen, 1),
              "generator_synth_s": round(t_syn, 2), "prep_s": round(t_prep, 1), "channels": len(channels), **extra}
        tag = f"t{a.truth_seed}_{ie}"
        if a.check:
            times = 60.0 * np.asarray(save_min, np.float64)
            t0 = time.perf_counter()
            if event is not None and event.on:
                L, Lg = term.loglik(np.arange(a.rows), times, 0, grid=True)
            else:
                L = term.loglik(np.arange(a.rows), times, 0)
                Lg = L[:, :, None, None]
            ep["check_s"] = round(time.perf_counter() - t0, 1)
            ep["check_stats"] = term.stats
            P = Lg.reshape(*Lg.shape[:2], -1)
            arg = np.argmax(P, axis=2).astype(np.int16)
            P = P.max(axis=2)
            near = np.unique(np.concatenate([np.argsort(-L[:, j])[:a.near] for j in range(L.shape[1])]
                                            + [np.argsort(-P[:, j])[:a.near] for j in range(P.shape[1])]
                                            + [np.array([truth])]))
            L0 = Lg[:, :, int(np.argmin(np.abs(event.grids()[0]))), int(np.argmin(np.abs(event.grids()[2])))] \
                if event is not None and event.on else L
            np.savez_compressed(Path(a.out_dir) / f"{tag}.npz", minutes=np.asarray(save_min), M=L, P=P, arg=arg,
                                L0=L0, near=near, Lg_near=Lg[near], truth=truth, mw=mw, event_draw=np.array([ea, et]))
            for j, m in enumerate(save_min):
                lt = L[truth, j]
                others = np.delete(np.arange(a.rows), truth)
                ep[f"min{m}"] = {"M_gap": round(float(lt - L[others, j].max()), 3),
                                 "P_gap": round(float(P[truth, j] - P[others, j].max()), 3),
                                 "M_within_50": int((L[:, j] >= L[:, j].max() - 50).sum()),
                                 "truth_is_max_M": bool(L[truth, j] >= L[:, j].max())}
        else:
            saved = {}
            log, alive = staged(term, a.rows, stages, a.prune, mw, truth, save_min, saved)
            ep.update({"stages": log, "oracle_s": round(sum(x["s"] for x in log), 1),
                       "truth_kept": bool(truth in alive), "final_rows": int(alive.size)})
            if save_min:
                tmp = Path(a.out_dir) / f"{tag}.{os.getpid()}.tmp.npz"      # two runners may meet on one episode
                np.savez_compressed(tmp, truth=truth, event_draw=np.array([ea, et]), **saved)
                os.replace(tmp, Path(a.out_dir) / f"{tag}.npz")
        out["episodes"].append(ep)
        print(json.dumps(ep), flush=True)
    out["total_s"] = round(time.perf_counter() - t_all, 1)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
