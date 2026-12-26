#!/usr/bin/env python3
"""The seismic desk's tools on the world's own records (decision T13 A; docs/v3/seismic_tools.md, 3.2): picks, Mwp
and the W-phase tool's Mww on catalogue rows as the generator writes them (``seismic.config``: the W store with its
10 mHz zero-phase low-pass and window, the P-window store with the same window, the calibrated station laws and the
shared event error), at the fixed station set (``stations_v1.json``) within 5-90 degrees of every unit source of
the zone, recorded in real noise of the real days held, in counts through each channel's own response, as a desk
receives them.

Per truth (a row of the zone's catalogue, drawn as the likelihood bench draws it, stratified by Mw):

- the episode's real day and origin: a day of ``--days`` and a uniform origin in it, with the hour before it and
  the record's horizon inside the day's span; a station is recorded only if the day has it (its own outages);
- the row's synthetic ground displacement at every station on both stores' lattices (``synth.row_synthetic``), each
  station's channel response applied (the station book's poles and zeros, velocity in, counts out);
- ``world``: per station and band A and tau from the band's law, the event's (a, tau) once for both bands, noise as
  the generator writes it (``lik.record``: the real counts before the origin, the AR model fitted on them by Burg
  continued after it, the real record's gaps after the origin kept); the P band only inside the bench's window
  [first P of any patch of the zone - 60 s, last P + 240 s] (``v3_seis_lik_bench.py``);
- ``clean``: the same synthetic in counts with A = 1, no shift, no event error and no noise;
- the picker (default threshold) on the P band (counts / sensitivity), searching iasp91's first P from the true
  hypocentre +- 30 s; Mwp per station with the pick, and with the record's own onset, as the onset; the W-phase tool
  on the W band's verticals at each release time (jobs written here; ``--wphase-python`` runs them).

The record's onset at a station is the row's first arrival there (the earliest patch onset plus the P store's first
P at that patch's node) shifted by the station's and the event's tau. Outputs: one JSON line per truth and variant
(``rows.jsonl``) and the W-phase jobs and results under OUT/wp/.

usage: v3_seis_tools_world.py --wstore DIR --pstore DIR --book JSON --noise-dir DIR --days D1,D2,... --out DIR
       [--zone kuril_kamchatka_r14] [--kin JSON] [--rows 20000] [--seed 1] [--per-bin 8]
       [--bins 7.5,7.8,8.1,8.4,8.7,9.0,9.4] [--truth-seed 0] [--workers 30] [--releases 1200,7200]
       [--wphase-gf H5 --wphase-python PY --wphase-par 8 --wphase-workers 4]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v3_seis_lik_bench as B

from tsunamisim_v2 import faults, prior
from tsunamisim_v3.seismic import config
from tsunamisim_v3.seismic import lik as LK
from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y
from tsunamisim_v3.seismic.tools import mwp as MWP
from tsunamisim_v3.seismic.tools import picker as PK
from tsunamisim_v3.seismic.tools import wphase as WP

MU = B.MU
HORIZON_S = B.HORIZON_S
PW_AFTER_S = B.PW_AFTER_S
INT_GAP = np.iinfo(np.int32).min
SEARCH_S = 30.0
EARLY_S = 2.0
NPRE_S = N.FIT_S + 600.0                     # the record before the origin (the bench's)
TOOLS_WORLD_VERSION = "v3seis-tw-1"

_G: dict = {}


# ============================================================================ responses


def response_function(ep: dict, f: np.ndarray) -> np.ndarray:
    """Counts per (m/s) at frequencies f (Hz) from a station-book epoch: sensitivity x G(s) / |G(s_ref)|,
    G = prod(s - z) / prod(s - p), s = i 2 pi f (LAPLACE RADIANS) or i f (LAPLACE HERTZ)."""
    tr = str(ep.get("transfer", "LAPLACE (RADIANS/SECOND)")).upper()
    if "HERTZ" in tr:
        def s_of(x):
            return 1j * np.asarray(x, np.float64)
    elif "RADIANS" in tr:
        def s_of(x):
            return 2j * np.pi * np.asarray(x, np.float64)
    else:
        raise ValueError(f"transfer {tr} not handled")
    z = np.array([complex(a, b) for a, b in ep["zeros"]])
    p = np.array([complex(a, b) for a, b in ep["poles"]])

    def g(x):
        s = s_of(x)[..., None]
        num = np.prod(s - z, axis=-1) if z.size else np.ones(s.shape[:-1], complex)
        den = np.prod(s - p, axis=-1) if p.size else np.ones(s.shape[:-1], complex)
        return num / den

    ref = abs(complex(g(np.array([float(ep["sensitivity_freq"])]))[0]))
    return float(ep["sensitivity"]) * g(f) / ref


def to_counts(x: np.ndarray, dt: float, ep: dict, pad_s: float = 4000.0) -> np.ndarray:
    """Ground displacement x (m, zero before its first sample) through the channel's response: counts."""
    n = x.size
    nfft = 1 << int(np.ceil(np.log2(n + int(pad_s / dt))))
    f = np.fft.rfftfreq(nfft, dt)
    X = np.fft.rfft(np.asarray(x, np.float64), nfft) * (2j * np.pi * f)     # velocity
    return np.fft.irfft(X * response_function(ep, f), nfft)[:n]


def book_index(book: dict) -> dict:
    idx: dict = {}
    for e in book["epochs"]:
        idx.setdefault((e["net"], e["sta"], e["loc"], e["cha"]), []).append(e)
    return idx


def epoch_at(idx: dict, sid: str, loc: str, cha: str, t: float) -> dict | None:
    net, sta = sid.split(".")
    for e in idx.get((net, sta, loc, cha), []):
        if e["start"] <= t and (e["end"] is None or t < e["end"]):
            return e
    return None


# ============================================================================ one truth


def zone_p_window(gp: S.GFStore, basis, st) -> tuple[float, float]:
    """The bench's P-band channel at a station: [the earliest first P over the zone's unit sources - 60 s, the
    latest + PW_AFTER_S] (s after the origin). It depends on the zone and the station only, never on the row."""
    tp = gp.window.tp_s
    pdep = np.array([u.depth_km for u in basis.sources])
    d = S.geometry(np.array([u.lat for u in basis.sources]), np.array([u.lon for u in basis.sources]),
                   st.lat, st.lon)[0]
    t = np.array([tp[iz, ix] for z, dd in zip(pdep, d, strict=True) for iz, ix, _ in [gp.nodes(z, dd)[0]]])
    return float(t.min() - 60.0), float(t.max() + PW_AFTER_S)


def row_first_arrival(gp: S.GFStore, basis, units, onset, st) -> float:
    """The row's first arrival at a station: min over its patches of onset + the P store's first P (nearest node,
    as the synthesis takes it)."""
    tp = gp.window.tp_s
    src = basis.sources
    d = S.geometry(np.array([src[k].lat for k in units]), np.array([src[k].lon for k in units]), st.lat, st.lon)[0]
    t = [float(o) + float(tp[iz, ix]) for k, o, dd in zip(units, onset, d, strict=True)
         for iz, ix, _ in [gp.nodes(src[k].depth_km, float(dd))[0]]]
    return min(t)


def run_truth(job: dict) -> dict:
    """Synthesise one truth, write its records in both variants, run the picker and Mwp; write the W-phase jobs."""
    from tsunamisim_v3.seismic.tools import arrivals as AR

    g = _G
    basis, gw, gp, cat, timing, mw = g["basis"], g["gw"], g["gp"], g["cat"], g["timing"], g["mw"]
    it = job["i"]
    truth = job["row"]
    inp = np.load(job["input"], allow_pickle=False)
    meta = json.loads(Path(job["input_meta"]).read_text())
    stations = [Y.Station(s["sid"], s["lat"], s["lon"]) for s in meta["stations"]]
    a, b = int(cat.indptr[truth]), int(cat.indptr[truth + 1])
    units, slip, on = cat.units[a:b], cat.slip[a:b], timing.onset_s[a:b]
    rise = float(timing.rise_s[truth])
    t0 = time.perf_counter()
    Rw = Y.build_responses(gw, basis, stations, MU, units=units, hi=HORIZON_S, comps=("Z",))
    n_tp = round(min(HORIZON_S, max(s["pw"][1] for s in meta["stations"]) + 10) / gp.dt)   # as the bench
    Rp = Y.build_responses(gp, basis, stations, MU, units=units, hi=n_tp, comps=("Z",))
    xw = Y.row_synthetic(Rw, units, slip, on, rise)[:, 0]
    xp = Y.row_synthetic(Rp, units, slip, on, rise)[:, 0]
    t_syn = time.perf_counter() - t0
    hyp = meta["hypo"]
    rng = np.random.default_rng([job["seed"], it])
    erng = np.random.default_rng([job["seed"], it, 1])
    ea, et = config.EVENT_ERROR.draw(erng)
    wlaw, plaw = config.W_BAND_ERROR, config.P_BAND_ERROR
    emax = config.EVENT_ERROR.max_shift_s()
    out = {"i": it, "row": truth, "zone": job["zone"], "mw": float(mw[truth]), "hypo": hyp, "units": int(b - a),
           "rise_s": rise, "day": meta["day"], "origin": meta["origin"], "event": [ea, et], "synth_s": round(t_syn, 1),
           "version": TOOLS_WORLD_VERSION, "picker": PK.PICKER_VERSION, "threshold": PK.THRESHOLD,
           "config": config.describe(), "windows": {"lh": gw.window.to_json(), "pw": gp.window.to_json()},
           "variants": {}}
    origin = float(meta["origin"])
    npre_w, npre_p = round(NPRE_S / gw.dt), round(NPRE_S / gp.dt)
    npost_w = Rw.hi - round((wlaw.tau_max_s + emax) / gw.dt) - 1
    npost_p = Rp.hi - round((plaw.tau_max_s + emax) / gp.dt) - 1
    draws = []
    for st in stations:                       # the station errors, drawn once (both variants see the same world)
        draws.append((wlaw.draw(rng), plaw.draw(rng)))
    for variant in ("clean", "world"):
        vrng = np.random.default_rng([job["seed"], it, 2 if variant == "world" else 3])
        recs_w, srows = [], []
        for s, st in enumerate(stations):
            sm = meta["stations"][s]
            row = {"sid": st.sid}
            dist, az, _baz = AR.distance_azimuth(hyp["lat"], hyp["lon"], st.lat, st.lon)
            row["dist"], row["az"] = round(dist, 3), round(az, 2)
            t_first = row_first_arrival(gp, basis, units, on, st)
            (Aw, tw), (Ap, tpau) = draws[s]
            if variant == "clean":
                Aw = Ap = 1.0
                tw = tpau = 0
                eas, ets = 0.0, 0
            else:
                eas, ets = ea, et
            row["t_first"] = round(t_first, 2)
            row["onset"] = round(t_first + float(tpau) + float(ets), 2)
            row["A_p"], row["A_w"] = round(float(Ap), 4), round(float(Aw), 4)
            # ---- P band
            if sm.get("p") is not None:
                ep = sm["p"]["epoch"]
                xc = to_counts(xp[s], gp.dt, ep)
                pre = inp[f"p_{s}_pre"].astype(np.float64)
                k = np.arange(npost_p) * gp.dt
                present = np.isfinite(inp[f"p_{s}_post"][:npost_p]) & (k >= sm["pw"][0]) & (k < sm["pw"][1])
                y = None
                if variant == "clean":
                    y = np.concatenate([np.zeros(npre_p), np.where(present, xc[:npost_p], np.nan)])
                else:
                    try:
                        model = N.fit_at_origin(pre, np.arange(-npre_p, 0) * gp.dt, npre_p, gp.dt,
                                                method=config.NOISE_FIT)
                        y = LK.record(xc, Ap * np.exp(eas), round((float(tpau) + ets) / gp.dt), model, pre, present,
                                      vrng)
                    except ValueError as e:
                        row["p_error"] = str(e)
                if y is not None:
                    v = y / float(ep["sensitivity"])
                    t0_rec = -npre_p * gp.dt
                    tt = AR.travel_times(dist, hyp["depth_km"], ("P", "p", "S", "s"))
                    tpi = min(tt[q] for q in ("P", "p") if q in tt)
                    tsi = min((tt[q] for q in ("S", "s") if q in tt), default=None)
                    row["iasp91_p"] = round(tpi, 2)
                    pk = PK.pick_p(v, t0_rec, gp.dt, (tpi - SEARCH_S, tpi + SEARCH_S))
                    if pk is not None:
                        row["pick"] = round(pk.time, 2)
                        row["pick_trigger"] = round(pk.trigger_time, 2)
                        row["pick_snr"] = round(pk.snr, 2) if np.isfinite(pk.snr) else None
                    for tag, tpo in (("pick", row.get("pick")), ("onset", row["onset"])):
                        if tpo is None:
                            continue
                        m = MWP.station_mwp(v, t0_rec, gp.dt, float(tpo), tsi, dist)
                        row[f"mwp_{tag}"] = round(m.mwp, 4) if m.ok else None
                        if not m.ok:
                            row[f"mwp_{tag}_why"] = m.reason
            # ---- W band (records for the W-phase tool)
            if sm.get("w") is not None:
                ew = sm["w"]["epoch"]
                xc = to_counts(xw[s], gw.dt, ew)
                pre = inp[f"w_{s}_pre"].astype(np.float64)
                present = np.isfinite(inp[f"w_{s}_post"][:npost_w])
                y = None
                if variant == "clean":
                    y = np.concatenate([np.zeros(npre_w), np.where(present, xc[:npost_w], np.nan)])
                else:
                    try:
                        model = N.fit_at_origin(pre, np.arange(-npre_w, 0) * gw.dt, npre_w, gw.dt,
                                                method=config.NOISE_FIT)
                        y = LK.record(xc, Aw * np.exp(eas), round((float(tw) + ets) / gw.dt), model, pre, present,
                                      vrng)
                    except ValueError as e:
                        row["w_error"] = str(e)
                if y is not None:
                    resp = WP.Response(poles=[complex(*q) for q in ew["poles"]], zeros=[complex(*q) for q in ew["zeros"]],
                                       normalization=float(ew["a0"]), normalization_freq=float(ew["sensitivity_freq"]),
                                       sensitivity=float(ew["sensitivity"]),
                                       sensitivity_freq=float(ew["sensitivity_freq"]),
                                       transfer=str(ew.get("transfer", "LAPLACE (RADIANS/SECOND)")))
                    net, sta = st.sid.split(".")
                    recs_w.append(WP.Record(net=net, sta=sta, loc=sm["w"]["loc"], cha=sm["w"]["cha"], lat=ew["lat"],
                                            lon=ew["lon"], elevation=float(ew.get("elev") or 0.0),
                                            t0=origin - npre_w * gw.dt, dt=gw.dt, data=y, response=resp))
            srows.append(row)
        jobs = []
        if g.get("gf"):
            for rel_s in g["releases"]:
                jd = Path(g["out"]) / "wp" / f"t{it:03d}_{variant}_{int(rel_s)}"
                p = WP.make_job(recs_w, {"id": f"t{it:03d}", "latitude": hyp["lat"], "longitude": hyp["lon"],
                                         "depth": hyp["depth_km"], "time": origin}, origin + rel_s, jd, g["gf"],
                                n_workers=g["wp_workers"])
                jobs.append(str(p))
        out["variants"][variant] = {"stations": srows, "wphase_jobs": jobs, "w_records": len(recs_w)}
    return out


# ============================================================================ preparation (main process)


def stratified_truths(mw: np.ndarray, bins: list[float], per_bin: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    out = []
    for lo, hi in itertools.pairwise(bins):
        idx = np.flatnonzero((mw >= lo) & (mw < hi))
        if idx.size:
            out += [int(x) for x in rng.choice(idx, size=min(per_bin, idx.size), replace=False)]
    return out


def prepare(a, basis, cat, timing, mw, gp, truths, stations) -> list[dict]:
    """Per truth: the day, the origin, and each station's real counts before and after it (both bands), with the
    channel's book epoch; written to OUT/inputs/."""
    days = a.days.split(",")
    book = book_index(json.loads(Path(a.book).read_text()))
    pw = {st.sid: zone_p_window(gp, basis, st) for st in stations}
    rng = np.random.default_rng([a.seed, 77])
    plan = [(i, t, days[i % len(days)]) for i, t in enumerate(truths)]
    inp_dir = Path(a.out) / "inputs"
    inp_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    nd = Path(a.noise_dir)
    for day in days:
        mine = [(i, t) for i, t, d in plan if d == day]
        if not mine:
            continue
        dj = json.loads((nd / f"{day}.json").read_text())
        Z = {}
        for band in ("w", "p"):
            z = np.load(nd / f"{day}_{band}.npz")
            Z[band] = {"ids": [str(x) for x in z["ids"]], "t0": float(z["t0"]), "fs": float(z["fs"]),
                       "data": z["data"]}
        span0 = Z["w"]["t0"]
        span1 = span0 + Z["w"]["data"].shape[1] / Z["w"]["fs"]
        for i, t in mine:
            origin = float(np.floor(rng.uniform(span0 + NPRE_S + 60.0, span1 - HORIZON_S - 60.0)))
            hypo = _G["hypos"][t]
            arrs, smeta = {}, []
            for s, st in enumerate(stations):
                sm = {"sid": st.sid, "lat": st.lat, "lon": st.lon, "pw": pw[st.sid]}
                for band in ("w", "p"):
                    zb = Z[band]
                    ch = (dj["stations"].get(st.sid) or {}).get(band)
                    if st.sid not in zb["ids"] or not ch:
                        sm[band] = None
                        continue
                    ep = epoch_at(book, st.sid, ch["loc"], ch["cha"], origin)
                    if ep is None or "RADIANS" not in str(ep.get("transfer", "")).upper() and \
                            "HERTZ" not in str(ep.get("transfer", "")).upper():
                        sm[band] = None
                        continue
                    r = zb["ids"].index(st.sid)
                    fs = zb["fs"]
                    k0 = round((origin - zb["t0"]) * fs)
                    npre, npost = round(NPRE_S * fs), round(HORIZON_S * fs)
                    seg = zb["data"][r, k0 - npre:k0 + npost].astype(np.float64)
                    seg[zb["data"][r, k0 - npre:k0 + npost] == INT_GAP] = np.nan
                    arrs[f"{band}_{s}_pre"] = seg[:npre].astype(np.float32 if band == "p" else np.float64)
                    arrs[f"{band}_{s}_post"] = np.isfinite(seg[npre:]).astype(np.float32)
                    arrs[f"{band}_{s}_post"][arrs[f"{band}_{s}_post"] == 0] = np.nan
                    sm[band] = {"loc": ch["loc"], "cha": ch["cha"], "epoch": ep}
                smeta.append(sm)
            f = inp_dir / f"t{i:03d}.npz"
            np.savez(f, **arrs)
            m = inp_dir / f"t{i:03d}.json"
            m.write_text(json.dumps({"day": day, "origin": origin, "hypo": hypo, "stations": smeta}))
            jobs.append({"i": i, "row": t, "input": str(f), "input_meta": str(m), "seed": a.seed, "zone": a.zone})
        del Z
    return sorted(jobs, key=lambda j: j["i"])


def run_wphase(jobs: list[str], python: str, par: int, results: Path):
    def one(p):
        r = WP.run_job(p, python, timeout_s=1800.0)
        return p, r
    with results.open("a") as fh, cf.ThreadPoolExecutor(par) as ex:
        for p, r in ex.map(one, jobs):
            fh.write(json.dumps({"job": Path(p).parent.name, **r}) + "\n")
            fh.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wstore", required=True)
    ap.add_argument("--ptimes", default=str(ROOT / "data/v3/seismic/wstore_v1_1_ptimes.json"))
    ap.add_argument("--pstore", required=True)
    ap.add_argument("--stations", default=str(ROOT / "data/v3/seismic/stations_v1.json"))
    ap.add_argument("--book", required=True)
    ap.add_argument("--noise-dir", required=True)
    ap.add_argument("--days", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zone", default="kuril_kamchatka_r14")
    ap.add_argument("--kin", default=str(ROOT / "data/v2/prior/kuril_kamchatka_kinematic.json"))
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bins", default="7.5,7.8,8.1,8.4,8.7,9.0,9.4")
    ap.add_argument("--per-bin", type=int, default=8)
    ap.add_argument("--truth-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--releases", default="1200,7200")
    ap.add_argument("--wphase-gf", default="")
    ap.add_argument("--wphase-python", default="")
    ap.add_argument("--wphase-par", type=int, default=8)
    ap.add_argument("--wphase-workers", type=int, default=4)
    ap.add_argument("--only-prepare", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = prior.load_params(a.zone)
    basis = faults.load_basis(p["basis"])
    pr = prior.Prior(p, basis)
    kin_p = json.loads(Path(a.kin).read_text())
    cat, timing, mw = B.draw_catalogue(pr, basis, kin_p, a.rows, a.seed)
    truths = stratified_truths(mw, [float(x) for x in a.bins.split(",")], a.per_bin, a.truth_seed)
    hypos = {}
    for t in truths:
        sc = pr.scenario(a.seed, t)
        hypos[t] = {"lat": float(sc.hypo_lat), "lon": float(sc.hypo_lon), "depth_km": float(sc.hypo_depth_km)}
    st_all = json.loads(Path(a.stations).read_text())["stations"]
    stations = B.zone_stations(basis, [Y.Station(s["id"], s["lat"], s["lon"]) for s in st_all])
    pt = json.loads(Path(a.ptimes).read_text())
    gw = config.w_store(a.wstore, np.asarray(pt["tp_s"]))
    gp = config.p_store(a.pstore)
    _G.update({"basis": basis, "gw": gw, "gp": gp, "cat": cat, "timing": timing, "mw": mw, "hypos": hypos,
               "out": str(out), "gf": a.wphase_gf, "releases": [float(x) for x in a.releases.split(",")],
               "wp_workers": a.wphase_workers})
    print(f"{a.zone}: {basis.n} units, {len(stations)} of {len(st_all)} set stations in range, {len(truths)} truths "
          f"(Mw {mw[truths].min():.2f}-{mw[truths].max():.2f}); windows lh {gw.window.to_json()} pw {gp.window.to_json()}",
          flush=True)
    jobs = prepare(a, basis, cat, timing, mw, gp, truths, stations)
    (out / "plan.json").write_text(json.dumps({"zone": a.zone, "truths": truths, "days": a.days.split(","),
                                               "stations": [s.sid for s in stations], "config": config.describe(),
                                               "version": TOOLS_WORLD_VERSION}, indent=1))
    if a.only_prepare:
        return
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(x)["i"] for x in rows_path.read_text().splitlines() if x.strip()}
    todo = [j for j in jobs if j["i"] not in done]
    t0 = time.perf_counter()
    wp_jobs = []
    with mp.get_context("fork").Pool(a.workers) as pool, rows_path.open("a") as fh:
        for r in pool.imap_unordered(run_truth, todo, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            for v in r["variants"].values():
                wp_jobs += v["wphase_jobs"]
            print(f"t{r['i']:03d} Mw {r['mw']:.2f} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    if a.wphase_gf and a.wphase_python:
        if not wp_jobs:
            for x in rows_path.read_text().splitlines():
                for v in json.loads(x)["variants"].values():
                    wp_jobs += v["wphase_jobs"]
        res = out / "wphase.jsonl"
        have = set()
        if res.exists():
            have = {json.loads(x)["job"] for x in res.read_text().splitlines() if x.strip()}
        run_wphase([j for j in sorted(set(wp_jobs)) if Path(j).parent.name not in have], a.wphase_python,
                   a.wphase_par, res)
        print(f"W-phase jobs done ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
