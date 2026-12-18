#!/usr/bin/env python3
"""V2 M1 hindcast gate: tsunami-data slip inversions on the USGS fault geometries, validated on held-out DARTs and
on tide gauges with leave-one-event-out site factors (docs/v2/PLAN.md, "Decisions 2026-12-18"; docs/v2/hindcast.md).

Steps (each deterministic; outputs under runs/v2/, git-ignored):

  metrics  recompute metrics.json of the raw runs (no solver run)
  raw      the pinned USGS finite-fault model of every event, 24 h on the 4' grid (speed factor 0.985), + metrics
           -> runs/v2/hindcast/<tag>/<event>/{series.npz, run.json, metrics.json}
  select   events with >= 2 usable DARTs in the raw run; per event the inversion DARTs: the earliest usable DARTs
           (by the raw model's onset) whose inversion window is >= 80 % observed; 3 of them when the event has >= 6
           usable DARTs, 2 when it has 3-5, 1 when it has 2, so at least one DART is always held out
           -> runs/v2/m1/selection.json
  greens   one solver run per inversion patch (1 m of slip), long enough for the inversion windows, sampled at every
           DART of the event -> runs/v2/m1/greens/<event>.npz
  invert   NNLS with Tikhonov smoothing (tsunamisim_v2.inversion) -> runs/v2/m1/inv/<event>.json, <event>_source.npz
  forward  the inverted source, 24 h, all DARTs and gauges, + metrics -> runs/v2/hindcast/<tag>_inv/<event>/
  gate     held-out DART peaks and far-field arrivals, gauge Aida after LOEO site factors, for the inverted and the
           raw sources -> runs/v2/m1/gate.json, gate.md (also printed)
  forward-hi  --gauge-grid PATH: the inverted slips on a finer grid, events with gate gauges (decision 2-3c)
  gate --gauge-grid PATH: the same gate with the gauge pairs taken from those runs
  all      every step in order

Parallelism: --workers processes, each with --threads solver threads (results do not depend on either).
Example (64 vCPU box): python -I scripts/v2_m1.py all --workers 16 --threads 4
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from tsunamisim_v2 import ffm, hindcast, inversion, metrics, sitefactor

OUT_H = ROOT / "runs" / "v2" / "hindcast"
M1 = ROOT / "runs" / "v2" / "m1"
EVENTS = (
    # the first slice's ten events
    "2010-02-27-maule", "2011-03-11-tohoku", "2012-10-28-haida-gwaii", "2013-02-06-santa-cruz", "2014-04-01-iquique",
    "2015-09-16-illapel", "2020-07-22-simeonof", "2021-03-04-kermadec", "2021-07-29-chignik", "2025-07-29-kamchatka",
    # the lead's M1 candidates (PLAN.md, decision 3d)
    "2006-11-15-kuril", "2007-08-15-pisco", "2009-09-29-samoa", "2016-04-16-ecuador", "2016-11-13-kaikoura",
    "2016-12-17-new-ireland", "2021-02-10-loyalty", "2022-09-19-michoacan", "2023-12-02-mindanao",
    "2025-07-16-sand-point", "2025-07-20-kamchatka-foreshock", "2025-09-18-kamchatka-m78", "2025-10-10-davao",
    "2025-12-08-aomori", "2026-04-20-sanriku", "2026-06-07-sarangani", "2026-11-30-rat-islands",
    # round 3: the remaining V1 events (data/v1/events.json), to clear the 15-event threshold if they qualify
    "2014-04-03-iquique-aftershock", "2026-03-24-tonga-deep",
)
MIN_USABLE_DARTS = 2
INV_MIN_COVERAGE = 0.8
FAR_FIELD_KM = 1500.0
GF_PAD_MIN = 10
# gate thresholds (PLAN.md, decisions 2-3b and 2-3c)
DART_RATIO_BAND = (0.8, 1.2)
DART_MIN_SHARE = 2.0 / 3.0
DART_MEDIAN_BAND = (0.8, 1.25)
ARRIVAL_TOL_PCT = 3.0
ARRIVAL_MIN_SHARE = 0.8
AIDA_K_BAND = (0.8, 1.25)
AIDA_KAPPA_MAX = 2.0     # Tier-1 bar (lead decision 2026-12-18, gauge scatter option A; was 1.6)
MIN_EVENTS = 15
# Inversion bases: "r2" the round-2 patches (one slip per patch in its USGS rake); "r3b" round 3 step 2 (split top
# band, two rake components per patch; inversion.R3B_*). Green's functions per basis function, patch-major.
BASES = {"r2": {"greens": "greens", "band_edges": None, "rake_offsets": (0.0,)},
         "r3b": {"greens": "greens_r3b", "band_edges": inversion.R3B_BAND_EDGES,
                 "rake_offsets": inversion.R3B_RAKE_OFFSETS}}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jdefault) + "\n")


def _jdefault(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


def dart_records(event_id: str) -> dict[str, dict]:
    edir = hindcast.V1_DATA / "events" / event_id / "dart"
    return {str(json.loads(p.read_text())["station"]): json.loads(p.read_text()) for p in sorted(edir.glob("*.json"))}


def origin_of(event_id: str) -> float:
    return metrics.iso_epoch(hindcast.event_record(event_id)["origin_utc"])


# ------------------------------------------------------------------ worker pool

_W: dict = {}


def _init_worker(cfg_dict: dict) -> None:
    _W["cfg"] = hindcast.HindcastConfig(**cfg_dict)
    _W["model"] = None
    _W["events"] = {}


def _model():
    if _W["model"] is None:
        _W["model"] = hindcast.make_model(_W["cfg"])
    return _W["model"]


def _event_ctx(event_id: str, basis: str = "r2") -> dict:
    if (event_id, basis) not in _W["events"]:
        model = _model()
        sfs = ffm.read_fsp(hindcast.fsp_path(event_id))
        patches = inversion.make_patches(sfs, band_edges=BASES[basis]["band_edges"])
        js, is_ = hindcast.source_box(sfs, model.grid, _W["cfg"].source_margin_deg)
        stations = []
        for s in hindcast.station_list(event_id):
            if s["kind"] != "dart":
                continue
            st = model.locate(s["id"], s["lat"], s["lon"])
            if st is not None:
                stations.append(st)
        _W["events"] = {(event_id, basis): {"sfs": sfs, "patches": patches, "box": (js, is_), "stations": stations}}
    return _W["events"][(event_id, basis)]


def _job_run(args):
    """A 24-h hindcast run: the USGS source (eta0 None) or a given source box."""
    event_id, out_dir, box, meta = args
    t0 = time.time()
    model = _model()
    eta0 = None
    if box is not None:
        (j0, j1, i0, i1), field = box
        eta0 = np.zeros((model.grid.ny, model.grid.nx))
        eta0[j0:j1, i0:i1] = field
    run = hindcast.run_event(event_id, _W["cfg"], out_dir, eta0=eta0, source_meta=meta, model=model)
    m = metrics.event_metrics(out_dir, hindcast.V1_DATA)
    (Path(out_dir) / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return event_id, time.time() - t0, run["n_steps"]


def _job_run_slip(args):
    """A 24-h run of an inverted slip on this worker's grid (any resolution): the uplift is recomputed from the USGS
    subfaults with each patch's slip and rake (the vector sum of its rake components: Okada is linear in the slip
    vector, so one subfault with the resultant slip gives the same uplift)."""
    from dataclasses import replace

    event_id, out_dir, slip, meta, basis = args
    t0 = time.time()
    model = _model()
    sfs = ffm.read_fsp(hindcast.fsp_path(event_id))
    bs = BASES[basis]
    offs = bs["rake_offsets"]
    patches = inversion.make_patches(sfs, band_edges=bs["band_edges"])
    comp = np.asarray(slip, dtype=float).reshape(len(patches), len(offs))
    subs = list(sfs)
    for p in patches:
        if offs == (0.0,):                    # one component in the patch rake: exactly the round-2 uplift
            mag, rake = float(comp[p.index, 0]), p.rake
        else:
            v = sum(comp[p.index, j] * np.exp(1j * math.radians(p.rake + o)) for j, o in enumerate(offs))
            mag, rake = float(abs(v)), math.degrees(float(np.angle(v)))
        for i in p.members:
            subs[i] = replace(sfs[i], slip_m=mag, rake=rake)
    eta0 = hindcast.initial_condition(subs, model.grid, _W["cfg"])
    run = hindcast.run_event(event_id, _W["cfg"], out_dir, eta0=eta0, source_meta=meta, model=model)
    m = metrics.event_metrics(out_dir, hindcast.V1_DATA)
    (Path(out_dir) / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return event_id, time.time() - t0, run["n_steps"]


def _job_green(args):
    event_id, p_index, n_minutes, basis = args
    t0 = time.time()
    ctx = _event_ctx(event_id, basis)
    model = _model()
    js, is_ = ctx["box"]
    offs = BASES[basis]["rake_offsets"]
    patch = ctx["patches"][p_index // len(offs)]
    field = hindcast.box_uplift(inversion.patch_subfaults(ctx["sfs"], patch, rake_offset=offs[p_index % len(offs)]),
                                model.grid, js, is_, _W["cfg"].horizontal)
    eta0 = np.zeros((model.grid.ny, model.grid.nx))
    eta0[js, is_] = field
    model.set_initial(eta0)
    _, series, _ = model.run(60.0 * n_minutes, ctx["stations"], track_max=False)
    return event_id, p_index, series, field, [s.id for s in ctx["stations"]], time.time() - t0


def _pool(cfg: hindcast.HindcastConfig, workers: int):
    from dataclasses import asdict

    return mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(asdict(cfg),))


# ------------------------------------------------------------------ steps

def cmd_raw(cfg, events, workers) -> None:
    jobs = [(e, OUT_H / cfg.tag() / e, None, None) for e in events]
    t0 = time.time()
    with _pool(cfg, workers) as pool:
        for eid, wall, n in pool.imap_unordered(_job_run, jobs):
            log(f"raw {eid}: {n} steps, {wall:.0f} s")
    log(f"raw: {len(jobs)} runs, {time.time() - t0:.0f} s wall")


def cmd_metrics(tag: str, events) -> None:
    """Recompute metrics.json of existing runs (after a metrics change; no solver run)."""
    n = 0
    for eid in events:
        rd = OUT_H / tag / eid
        if (rd / "run.json").exists():
            m = metrics.event_metrics(rd, hindcast.V1_DATA)
            (rd / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
            n += 1
    log(f"metrics: {n} runs under {tag}")


def cmd_select(cfg, events) -> dict:
    sel = {"tag": cfg.tag(), "rule": {"min_usable_darts": MIN_USABLE_DARTS, "inv_min_coverage": INV_MIN_COVERAGE,
                                      "n_inv": "3 if usable >= 6, 2 if 3-5, 1 if 2",
                                      "window_min": [-inversion.INV_WIN_BEFORE_MIN, inversion.INV_WIN_AFTER_MIN]},
           "events": {}, "excluded": {}}
    for eid in events:
        mp_ = OUT_H / cfg.tag() / eid / "metrics.json"
        if not mp_.exists():
            sel["excluded"][eid] = "no raw run"
            continue
        m = json.loads(mp_.read_text())
        usable = [d for d in m["darts"] if d.get("status") == "ok"]
        if len(usable) < MIN_USABLE_DARTS:
            sel["excluded"][eid] = f"{len(usable)} usable DART(s) in the raw run (need {MIN_USABLE_DARTS})"
            continue
        n_inv = 3 if len(usable) >= 6 else 2 if len(usable) >= 3 else 1
        recs = dart_records(eid)
        origin = origin_of(eid)
        cands = []
        for d in sorted(usable, key=lambda d: (d["model_onset_min"], d["station"])):
            obs, _ = metrics.dart_observed_series(recs[d["station"]], origin, 1441)
            w0, w1 = inversion.window(int(d["model_onset_min"]), 1441)
            cov = float(np.isfinite(obs[w0:w1 + 1]).mean())
            cands.append({"station": d["station"], "onset_min": int(d["model_onset_min"]), "window_min": [w0, w1],
                          "coverage": round(cov, 3), "distance_km": d.get("distance_km")})
        inv = [c for c in cands if c["coverage"] >= INV_MIN_COVERAGE][:n_inv]
        if not inv:
            sel["excluded"][eid] = "no usable DART with an observed inversion window"
            continue
        n_min = math.ceil((max(c["window_min"][1] for c in inv) + GF_PAD_MIN) / 30.0) * 30
        sel["events"][eid] = {"n_usable": len(usable), "inversion_darts": inv,
                              "held_out": sorted(d["station"] for d in usable
                                                 if d["station"] not in {c["station"] for c in inv}),
                              "candidates": cands, "gf_minutes": n_min}
    write_json(M1 / "selection.json", sel)
    log(f"select: {len(sel['events'])} events kept, {len(sel['excluded'])} excluded")
    for eid, r in sel["events"].items():
        log(f"  {eid}: usable {r['n_usable']}, invert on {[c['station'] for c in r['inversion_darts']]}, "
            f"GF {r['gf_minutes']} min")
    for eid, why in sel["excluded"].items():
        log(f"  excluded {eid}: {why}")
    return sel


def cmd_greens(cfg, workers, events=None, basis: str = "r2") -> None:
    sel = json.loads((M1 / "selection.json").read_text())
    bs = BASES[basis]
    gdir = M1 / bs["greens"]
    evs = [e for e in sel["events"] if events is None or e in events]
    jobs, npatch, boxes = [], {}, {}
    grid = hindcast.load_grid(cfg.grid_path, cfg.coarsen)
    for eid in evs:
        sfs = ffm.read_fsp(hindcast.fsp_path(eid))
        patches = inversion.make_patches(sfs, band_edges=bs["band_edges"])
        npatch[eid] = len(patches) * len(bs["rake_offsets"])
        js, is_ = hindcast.source_box(sfs, grid, cfg.source_margin_deg)
        boxes[eid] = (js.start, js.stop, is_.start, is_.stop)
        write_json(gdir / f"{eid}_patches.json",
                   {"event_id": eid, "n_subfaults": len(sfs), "n_bands": 1 + max(p.band for p in patches),
                    "n_cols": inversion.N_COLS, "basis": basis, "band_edges": bs["band_edges"],
                    "rake_offsets": list(bs["rake_offsets"]), "patches": [p.to_json() for p in patches]})
        jobs += [(eid, k, sel["events"][eid]["gf_minutes"], basis) for k in range(npatch[eid])]
    # longest runs first, events interleaved, so the pool stays busy
    jobs.sort(key=lambda j: (-j[2], j[1], j[0]))
    res: dict = {e: {} for e in evs}
    t0 = time.time()
    done = 0
    with _pool(cfg, workers) as pool:
        for eid, k, series, field, ids, wall in pool.imap_unordered(_job_green, jobs, chunksize=1):
            res[eid][k] = (series, field, ids)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                log(f"greens: {done}/{len(jobs)} ({time.time() - t0:.0f} s; last {eid} p{k} {wall:.1f} s)")
            if len(res[eid]) == npatch[eid]:
                ks = sorted(res[eid])
                ids = res[eid][ks[0]][2]
                n_min = sel["events"][eid]["gf_minutes"]
                hindcast._write_npz(gdir / f"{eid}.npz", {
                    "t_s": 60.0 * np.arange(n_min + 1), "G": np.stack([res[eid][k][0] for k in ks]),
                    "fields": np.stack([res[eid][k][1] for k in ks]), "box": np.array(boxes[eid]),
                    "stations": np.array(ids)})
                res[eid] = {"done": True}
    log(f"greens ({basis}): {len(jobs)} runs, {time.time() - t0:.0f} s wall")


def raw_series(eid: str, station: str, raw_tag: str) -> np.ndarray:
    """The raw-USGS run's 1-min series at one DART (the template for the round-3 shifts)."""
    rd = OUT_H / raw_tag / eid
    run = json.loads((rd / "run.json").read_text())
    idx = {st["id"]: k for k, st in enumerate(run["stations"])}
    return np.asarray(hindcast.read_npz(rd / "series.npz")["eta"][idx[f"dart:{station}"]], dtype=float)


def invert_event(eid: str, sel_e: dict, beta: float = inversion.BETA, fw: bool = False,
                 raw_tag: str = "", basis: str = "r2") -> tuple[dict, np.ndarray]:
    """Round 2 (default): window [onset - 10, onset + 60], no shift. Round 3 (``fw``): first-wave window
    [onset - 5, onset + 35], observed window shifted by the lag that best aligns it with the raw-USGS model."""
    bs = BASES[basis]
    offs = bs["rake_offsets"]
    g = hindcast.read_npz(M1 / bs["greens"] / f"{eid}.npz")
    pj = json.loads((M1 / bs["greens"] / f"{eid}_patches.json").read_text())
    patches = [inversion.Patch(**{**p, "members": tuple(p["members"])}) for p in pj["patches"]]
    ids = [str(s) for s in g["stations"]]
    recs = dart_records(eid)
    origin = origin_of(eid)
    data, shifts = [], []
    for c in sel_e["inversion_darts"]:
        k = ids.index(f"dart:{c['station']}")
        obs, _ = metrics.dart_observed_series(recs[c["station"]], origin, 1441)
        w0, w1 = c["window_min"]
        lag, c_lag, c_0 = 0, None, None
        if fw:
            w0, w1 = inversion.first_wave_window(c["onset_min"], 1441)
            lag, c_lag, c_0 = inversion.best_shift(obs, raw_series(eid, c["station"], raw_tag), w0, w1)
        data.append(inversion.DartData(station=c["station"], w0=w0, w1=w1, obs=obs[w0 + lag:w1 + lag + 1],
                                       greens=g["G"][:, k, w0:w1 + 1]))
        shifts.append({"shift_min": lag, "corr_raw_at_shift": c_lag, "corr_raw_at_0": c_0})
    L = np.kron(inversion.laplacian(patches), np.eye(len(offs)))     # each rake component smoothed on its own
    s, summary = inversion.solve_slip(data, L, beta)
    for k, sh in enumerate(shifts):
        summary["darts"][k].update(sh)
    # the USGS slip on the patches, in the basis (rake r = components at r -+ 45 of size slip / (2 cos 45))
    usgs = np.repeat([p.usgs_slip_m for p in patches], len(offs)) / sum(math.cos(math.radians(o)) for o in offs)
    for k, d in enumerate(data):     # the USGS slip averaged onto the patches, at the same DARTs, for reference
        ok = np.isfinite(d.obs)
        gg = d.greens[:, ok] - np.mean(d.greens[:, ok], axis=1, keepdims=True)
        summary["darts"][k]["usgs_patches_peak_ratio"] = float(np.max(np.abs(usgs @ gg))) / \
            summary["darts"][k]["obs_peak_m"]
    mag = inversion.component_slip(s, offs)
    m0 = inversion.moment_nm(patches, mag)
    rule = ("first wave [onset - 5, onset + 35] min, per-DART shift |L| <= 5 min by correlation with the raw-USGS "
            "model" if fw else "window [onset - 10, onset + 60] min, no shift")
    usgs_mag = inversion.component_slip(usgs, offs)
    out = {"event_id": eid, "beta": beta, "window_rule": rule, "basis": basis, "rake_offsets": list(offs),
           "n_patches": len(patches), "patch_slip_m": [float(x) for x in s],
           "patch_slip_magnitude_m": [float(x) for x in mag], "patch_usgs_slip_m": [float(x) for x in usgs],
           "max_slip_m": float(mag.max()), "n_patches_slipping": int(np.sum(mag > 1e-6)), "moment_nm_mu40": m0,
           "mw_mu40": inversion.mw(m0), "usgs_moment_nm_mu40": inversion.moment_nm(patches, usgs_mag),
           "usgs_mw_mu40": inversion.mw(inversion.moment_nm(patches, usgs_mag)), **summary}
    field = np.tensordot(s, g["fields"], axes=1)
    return out, field


def cmd_invert(events=None, beta: float = inversion.BETA, suffix: str = "", fw: bool = False,
               raw_tag: str = "", basis: str = "r2") -> None:
    sel = json.loads((M1 / "selection.json").read_text())
    for eid, se in sel["events"].items():
        if events is not None and eid not in events:
            continue
        out, field = invert_event(eid, se, beta, fw, raw_tag, basis)
        box = hindcast.read_npz(M1 / BASES[basis]["greens"] / f"{eid}.npz")["box"]
        write_json(M1 / f"inv{suffix}" / f"{eid}.json", out)
        hindcast._write_npz(M1 / f"inv{suffix}" / f"{eid}_source.npz", {"box": box, "field": field})
        fr = ", ".join(f"{d['station']} {d['fit_peak_ratio']:.2f}/r{d['fit_corr']:.2f}"
                       + (f" shift {d['shift_min']:+d}" if fw else "") for d in out["darts"])
        log(f"invert {eid}: Mw {out['mw_mu40']:.2f} (USGS on patches {out['usgs_mw_mu40']:.2f}), max slip "
            f"{out['max_slip_m']:.1f} m on {out['n_patches_slipping']}/{out['n_patches']} patches, VR "
            f"{out['variance_reduction']:.2f}; fit {fr}")


def cmd_forward(cfg, workers, events=None, suffix: str = "") -> None:
    sel = json.loads((M1 / "selection.json").read_text())
    jobs = []
    for eid in sel["events"]:
        if events is not None and eid not in events:
            continue
        src = hindcast.read_npz(M1 / f"inv{suffix}" / f"{eid}_source.npz")
        inv = json.loads((M1 / f"inv{suffix}" / f"{eid}.json").read_text())
        meta = {"kind": "tsunami-inversion", "inversion": {
            "beta": inv["beta"], "n_patches": inv["n_patches"], "mw_mu40": inv["mw_mu40"],
            "darts": [d["station"] for d in inv["darts"]], "patch_slip_m": inv["patch_slip_m"],
            "rule": "tsunamisim_v2.inversion (3 depth bands x 10 along-strike columns, NNLS, Tikhonov)"
                    if inv.get("basis", "r2") == "r2" else "tsunamisim_v2.inversion basis r3b (4 bands, top third "
                    "split; 10 columns; rake -+ 45 components; NNLS, Tikhonov)",
            "window_rule": inv.get("window_rule", "window [onset - 10, onset + 60] min, no shift")}}
        jobs.append((eid, OUT_H / f"{cfg.tag()}_inv{suffix}" / eid, (tuple(int(x) for x in src["box"]),
                                                                     src["field"]), meta))
    t0 = time.time()
    with _pool(cfg, workers) as pool:
        for eid, wall, n in pool.imap_unordered(_job_run, jobs):
            log(f"forward {eid}: {n} steps, {wall:.0f} s")
    log(f"forward: {len(jobs)} runs, {time.time() - t0:.0f} s wall")


def cmd_forward_hi(cfg_hi, cfg, workers, events=None, suffix: str = "") -> None:
    """The inverted sources on another grid (the 2' gauge check of decision 2-3c), for the events with at least one
    gate gauge (observed H2 >= 0.3 m, ok comparison) in the 4' inverted run."""
    sel = json.loads((M1 / "selection.json").read_text())
    jobs = []
    for eid in sel["events"]:
        if events is not None and eid not in events:
            continue
        m4 = json.loads((OUT_H / f"{cfg.tag()}_inv{suffix}" / eid / "metrics.json").read_text())
        if not any(g.get("status") == "ok" and (g.get("obs_H2") or 0) >= sitefactor.GATE_MIN_H2 for g in m4["gauges"]):
            continue
        inv = json.loads((M1 / f"inv{suffix}" / f"{eid}.json").read_text())
        meta = {"kind": "tsunami-inversion", "inversion": {
            "beta": inv["beta"], "n_patches": inv["n_patches"], "mw_mu40": inv["mw_mu40"],
            "darts": [d["station"] for d in inv["darts"]], "patch_slip_m": inv["patch_slip_m"],
            "rule": "tsunamisim_v2.inversion; uplift recomputed on this grid from the patch slips"}}
        jobs.append((eid, OUT_H / f"{cfg_hi.tag()}_inv{suffix}" / eid, inv["patch_slip_m"], meta,
                     inv.get("basis", "r2")))
    t0 = time.time()
    with _pool(cfg_hi, workers) as pool:
        for eid, wall, n in pool.imap_unordered(_job_run_slip, jobs):
            log(f"forward-hi {eid}: {n} steps, {wall:.0f} s")
    log(f"forward-hi: {len(jobs)} runs, {time.time() - t0:.0f} s wall")


# ------------------------------------------------------------------ gate

def _region_of() -> dict[str, str]:
    out = {}
    for z in json.loads((hindcast.V1_DATA / "zones.json").read_text()):
        for g in z["gauges"]:
            out[g] = z["country"]
    return out


def _dart_stats(rows: list[dict]) -> dict:
    ratios = [r["peak_ratio"] for r in rows]
    far = [r for r in rows if (r.get("distance_km") or 0) > FAR_FIELD_KM and r.get("arrival_err_pct") is not None]
    near = [r for r in rows if (r.get("distance_km") or 0) <= FAR_FIELD_KM and r.get("arrival_err_pct") is not None]
    lo, hi = DART_RATIO_BAND
    n_in = sum(1 for x in ratios if lo <= x <= hi)
    return {"n": len(ratios), "within_20pct": n_in, "share_within_20pct": n_in / len(ratios) if ratios else None,
            "median_ratio": float(np.median(ratios)) if ratios else None,
            "n_far_resolved": len(far),
            "far_within_3pct": sum(1 for r in far if abs(r["arrival_err_pct"]) <= ARRIVAL_TOL_PCT),
            "far_median_err_pct": float(np.median([r["arrival_err_pct"] for r in far])) if far else None,
            "far_max_abs_err_pct": float(max(abs(r["arrival_err_pct"]) for r in far)) if far else None,
            "n_near_resolved": len(near),
            "near_within_3pct": sum(1 for r in near if abs(r["arrival_err_pct"]) <= ARRIVAL_TOL_PCT),
            "near_median_err_pct": float(np.median([r["arrival_err_pct"] for r in near])) if near else None}


def superposition_check(eid: str, inv_tag: str, suffix: str = "") -> dict | None:
    """The forward run of the inverted source vs sum_p s_p G_p at every DART over the Green's-function run length:
    linearity says they agree to round-off (different summation order only)."""
    rd = OUT_H / inv_tag / eid
    ip = M1 / f"inv{suffix}" / f"{eid}.json"
    if not ip.exists():
        return None
    gp = M1 / BASES[json.loads(ip.read_text()).get("basis", "r2")]["greens"] / f"{eid}.npz"
    if not ((rd / "series.npz").exists() and gp.exists()):
        return None
    g = hindcast.read_npz(gp)
    s = np.array(json.loads(ip.read_text())["patch_slip_m"])
    run = json.loads((rd / "run.json").read_text())
    fwd = hindcast.read_npz(rd / "series.npz")["eta"]
    idx = {st["id"]: k for k, st in enumerate(run["stations"])}
    n = g["G"].shape[2]
    worst = 0.0
    for k, sid in enumerate(str(x) for x in g["stations"]):
        sup = s @ g["G"][:, k, :]
        f = fwd[idx[sid], :n]
        scale = max(float(np.max(np.abs(f))), 1e-12)
        worst = max(worst, float(np.max(np.abs(f - sup))) / scale)
    return {"n_dart": int(g["G"].shape[1]), "minutes": n - 1, "max_rel_diff": worst}


def _gauge_pairs(m: dict) -> list[dict]:
    return [{"event": m["event_id"], "zone": g["zone"], "gauge": g["gauge"], "obs": g["obs_H2"],
             "mod": g.get("model_H2"), "cell_depth_m": g.get("cell_depth_m"), "cell_offset_km": g.get("cell_offset_km")}
            for g in m["gauges"] if g.get("status") == "ok"]


def gate(cfg, inv_tag: str | None = None, suffix: str = "", gauge_tag: str | None = None) -> dict:
    sel = json.loads((M1 / "selection.json").read_text())
    raw_tag = cfg.tag()
    inv_tag = inv_tag or f"{raw_tag}_inv"
    region = _region_of()
    lines = {}
    for line, tag in (("inverted", inv_tag), ("raw_usgs", raw_tag)):
        ev_rows, all_d, all_pairs = {}, [], []
        for eid, se in sel["events"].items():
            mpath = OUT_H / tag / eid / "metrics.json"
            if not mpath.exists():
                continue
            m = json.loads(mpath.read_text())
            inv_set = {c["station"] for c in se["inversion_darts"]}
            ho = [{"event": eid, **{k: d.get(k) for k in ("station", "distance_km", "peak_ratio", "arrival_err_pct",
                                                           "xcorr", "obs_peak_m", "model_peak_m")}}
                  for d in m["darts"] if d.get("status") == "ok" and d["station"] not in inv_set]
            used = [{"station": d["station"], "peak_ratio": d.get("peak_ratio"), "status": d.get("status")}
                    for d in m["darts"] if d["station"] in inv_set]
            pairs = _gauge_pairs(m)
            if line == "inverted" and gauge_tag:     # gauges from the other-grid runs (events without one: none)
                gp = OUT_H / gauge_tag / eid / "metrics.json"
                pairs = _gauge_pairs(json.loads(gp.read_text())) if gp.exists() else []
            all_d += ho
            all_pairs += pairs
            ev_rows[eid] = {"held_out": ho, "inversion_darts": used, "dart": _dart_stats(ho)}
            if line == "inverted":
                ev_rows[eid]["superposition"] = superposition_check(eid, tag, suffix)
        withf = sitefactor.loeo_factors(all_pairs, region)
        for eid, row in ev_rows.items():
            pe = [p for p in withf if p["event"] == eid]
            row["gauge_loeo"] = sitefactor.gate_aida(pe, corrected=True)
            row["gauge_uncorrected"] = sitefactor.gate_aida(pe, corrected=False)
        gate_pairs = [p for p in withf if (p["obs"] or 0) >= sitefactor.GATE_MIN_H2]
        levels = {lv: sum(1 for p in gate_pairs if p["factor_level"] == lv) for lv in ("gauge", "region", "global")}
        lines[line] = {"tag": tag, "events": ev_rows, "dart": _dart_stats(all_d),
                       "gauge_loeo": sitefactor.gate_aida(withf, corrected=True),
                       "gauge_uncorrected": sitefactor.gate_aida(withf, corrected=False),
                       "gauge_factor_levels": levels, "site_term": sitefactor.site_term_spread(all_pairs),
                       "site_term_twoway": sitefactor.site_term_spread_twoway(all_pairs),
                       "gauge_pairs": withf}
    res = {"gauge_tag": gauge_tag,
           "selection": {k: {"inversion_darts": [c["station"] for c in v["inversion_darts"]], "n_usable": v["n_usable"]}
                         for k, v in sel["events"].items()},
           "excluded": sel["excluded"], "lines": lines}
    inv = lines["inverted"]
    d, ga = inv["dart"], inv["gauge_loeo"]
    n_ev = len(inv["events"])
    crit = {
        "events": {"value": n_ev, "pass": n_ev >= MIN_EVENTS},
        "dart_share_within_20pct": {"value": d["share_within_20pct"],
                                    "pass": d["share_within_20pct"] is not None
                                    and d["share_within_20pct"] >= DART_MIN_SHARE},
        "dart_median_ratio": {"value": d["median_ratio"], "pass": d["median_ratio"] is not None
                              and DART_MEDIAN_BAND[0] <= d["median_ratio"] <= DART_MEDIAN_BAND[1]},
        "far_field_arrivals_within_3pct": {
            "value": d["far_within_3pct"] / d["n_far_resolved"] if d["n_far_resolved"] else None,
            "pass": bool(d["n_far_resolved"]) and d["far_within_3pct"] / d["n_far_resolved"] >= ARRIVAL_MIN_SHARE},
        "gauge_aida_K": {"value": ga["K"], "pass": ga["K"] is not None and AIDA_K_BAND[0] <= ga["K"] <= AIDA_K_BAND[1]},
        "gauge_aida_kappa": {"value": ga["kappa"], "pass": ga["kappa"] is not None and ga["kappa"] <= AIDA_KAPPA_MAX},
    }
    res["criteria"] = crit
    res["verdict"] = "pass" if all(c["pass"] for c in crit.values()) else "fail"
    return res


def _f(x, fmt="{:.2f}"):
    return "–" if x is None else fmt.format(x)


def gate_markdown(res: dict) -> str:
    out = []
    for line in ("inverted", "raw_usgs"):
        L = res["lines"][line]
        out.append(f"\n### {line} ({L['tag']})\n")
        out.append("| Event | Inversion DARTs (peak ratio) | Held-out DARTs | Median ratio | Within 20% | Far-field "
                   "arrivals within 3% | Gauges | K (LOEO) | κ (LOEO) | K raw |")
        out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for eid, r in L["events"].items():
            d = r["dart"]
            g, gu = r["gauge_loeo"], r["gauge_uncorrected"]
            used = ", ".join(f"{u['station']} ({_f(u['peak_ratio'])})" for u in r["inversion_darts"])
            out.append(f"| {eid} | {used} | {d['n']} | {_f(d['median_ratio'])} | {d['within_20pct']} | "
                       f"{d['far_within_3pct']}/{d['n_far_resolved']} | {g['n']} | {_f(g['K'])} | {_f(g['kappa'])} | "
                       f"{_f(gu['K'])} |")
        d, g, gu = L["dart"], L["gauge_loeo"], L["gauge_uncorrected"]
        out.append(f"| **pooled** | | {d['n']} | {_f(d['median_ratio'])} | {d['within_20pct']} "
                   f"({_f(100 * d['share_within_20pct'] if d['share_within_20pct'] is not None else None, '{:.0f}')}%) "
                   f"| {d['far_within_3pct']}/{d['n_far_resolved']} (median {_f(d['far_median_err_pct'], '{:+.1f}')}%) "
                   f"| {g['n']} | {_f(g['K'])} | {_f(g['kappa'])} | {_f(gu['K'])} (κ {_f(gu['kappa'])}) |")
        sup = [r["superposition"]["max_rel_diff"] for r in L["events"].values() if r.get("superposition")]
        if sup:
            out.append(f"\nSuperposition check (forward run of the inverted source vs the sum of slip x Green's "
                       f"functions, every DART, over the Green's-function run length): max relative difference "
                       f"{max(sup):.1e} over {len(sup)} events.")
        out.append(f"\nNear field (≤ {FAR_FIELD_KM:g} km): {d['near_within_3pct']}/{d['n_near_resolved']} arrivals "
                   f"within 3%, median {_f(d['near_median_err_pct'], '{:+.1f}')}%. Site-factor levels for the gate "
                   f"gauges: {L['gauge_factor_levels']}.")
        st = L.get("site_term") or {}
        if st.get("sigma_log") is not None:
            out.append(f"\nPer-event site term (Tier-1 truth): pooled within-gauge sigma of log(O/M) "
                       f"{st['sigma_log']:.3f} (exp = {st['kappa_equiv']:.2f}) over {st['n_pairs']} pairs at "
                       f"{st['n_gauges']} gauges, {st['dof']} degrees of freedom; raw LOEO residual sigma "
                       f"{st['loeo_sigma']:.3f}.")
        tw = L.get("site_term_twoway") or {}
        if tw.get("sigma_eps") is not None:
            out.append(f"With an event effect as well (two-way): gauge-event sigma {tw['sigma_eps']:.3f} "
                       f"(exp = {math.exp(tw['sigma_eps']):.2f}), event-effect std {tw['event_sd']:.3f}, "
                       f"{tw['dof']} degrees of freedom.")
    out.append("\n### Gate (inverted sources)\n")
    for k, c in res["criteria"].items():
        out.append(f"- {k}: {_f(c['value'], '{:.3f}') if isinstance(c['value'], float) else c['value']} -> "
                   f"{'pass' if c['pass'] else 'FAIL'}")
    out.append(f"\n**Verdict: {res['verdict']}**")
    return "\n".join(out)


def _peak_ls(m: np.ndarray, o: np.ndarray) -> tuple[float | None, float | None]:
    """Over the minutes where o is finite, both de-meaned: (peak ratio max|m|/max|o|, least-squares-scaled peak
    ratio c max|m|/max|o| with c = <m,o>/<m,m>, i.e. the peak a one-parameter LS fit of m to o would give)."""
    ok = np.isfinite(o) & np.isfinite(m)
    if ok.sum() < 10:
        return None, None
    mm, oo = m[ok] - m[ok].mean(), o[ok] - o[ok].mean()
    po, pm = float(np.max(np.abs(oo))), float(np.max(np.abs(mm)))
    den = float(np.sum(mm * mm))
    if po <= 0 or den <= 0:
        return None, None
    return pm / po, float(np.sum(mm * oo)) / den * pm / po


def lag_rows(eid: str, tag: str, inv_set: set[str]) -> list[dict]:
    """Per usable DART of one run: the metric's lag (+-20 min over the arrival window), the first-wave lag
    (|L| <= 5 min, :func:`inversion.best_shift` against this run's own model), and peak ratios over the first wave
    with and without the lag, plus the LS-scaled peak ratios that show how much misalignment shrinks a fit."""
    rd = OUT_H / tag / eid
    m = json.loads((rd / "metrics.json").read_text())
    run = json.loads((rd / "run.json").read_text())
    eta = hindcast.read_npz(rd / "series.npz")["eta"]
    idx = {st["id"]: k for k, st in enumerate(run["stations"])}
    recs, origin = dart_records(eid), origin_of(eid)
    rows = []
    for d in m["darts"]:
        if d.get("status") != "ok":
            continue
        mod = np.asarray(eta[idx[f"dart:{d['station']}"]], dtype=float)
        obs, _ = metrics.dart_observed_series(recs[d["station"]], origin, mod.size)
        on = int(d["model_onset_min"])
        w0, w1 = inversion.first_wave_window(on, mod.size)
        lag, c_lag, c_0 = inversion.best_shift(obs, mod, w0, w1)
        r0, r1 = inversion.window(on, mod.size)
        pr0, ls0 = _peak_ls(mod[w0:w1 + 1], obs[w0:w1 + 1])
        prl, lsl = _peak_ls(mod[w0:w1 + 1], obs[w0 + lag:w1 + lag + 1])
        _, ls70 = _peak_ls(mod[r0:r1 + 1], obs[r0:r1 + 1])
        rows.append({"event": eid, "station": d["station"], "role": "inversion" if d["station"] in inv_set
                     else "held-out", "distance_km": d.get("distance_km"), "metric_peak_ratio": d.get("peak_ratio"),
                     "metric_lag_min": d.get("lag_min"), "metric_xcorr": d.get("xcorr"), "fw_lag_min": lag,
                     "fw_corr_at_lag": c_lag, "fw_corr_at_0": c_0, "fw_peak_ratio_at_0": pr0,
                     "fw_peak_ratio_at_lag": prl, "ls_peak_ratio_w70_at_0": ls70, "ls_peak_ratio_fw_at_0": ls0,
                     "ls_peak_ratio_fw_at_lag": lsl})
    return rows


def _lag_summary(rows: list[dict]) -> dict:
    def med(key, rr):
        v = [r[key] for r in rr if r.get(key) is not None]
        return float(np.median(v)) if v else None
    out = {}
    for role in ("inversion", "held-out", "all"):
        rr = rows if role == "all" else [r for r in rows if r["role"] == role]
        lags = [abs(r["metric_lag_min"]) for r in rr if r.get("metric_lag_min") is not None]
        out[role] = {"n": len(rr), "n_metric_lag": len(lags),
                     "median_abs_metric_lag_min": float(np.median(lags)) if lags else None,
                     "share_abs_metric_lag_ge_2": sum(1 for x in lags if x >= 2) / len(lags) if lags else None,
                     "median_abs_fw_lag_min": med("fw_lag_abs", [{**r, "fw_lag_abs": abs(r["fw_lag_min"])}
                                                                 for r in rr]),
                     **{f"median_{k}": med(k, rr) for k in (
                         "metric_peak_ratio", "fw_peak_ratio_at_0", "fw_peak_ratio_at_lag", "ls_peak_ratio_w70_at_0",
                         "ls_peak_ratio_fw_at_0", "ls_peak_ratio_fw_at_lag", "fw_corr_at_0", "fw_corr_at_lag")}}
    return out


def cmd_lags(raw_tag: str, suffix: str = "") -> dict:
    """Lag diagnosis (round 3, step 1) for the raw-USGS line and, if it exists, the inverted line of ``suffix``."""
    sel = json.loads((M1 / "selection.json").read_text())
    res = {}
    for line, tag in (("raw_usgs", raw_tag), ("inverted", f"{raw_tag}_inv{suffix}")):
        rows = []
        for eid, se in sel["events"].items():
            if (OUT_H / tag / eid / "metrics.json").exists():
                rows += lag_rows(eid, tag, {c["station"] for c in se["inversion_darts"]})
        if rows:
            res[line] = {"tag": tag, "summary": _lag_summary(rows), "rows": rows}
            for role, v in res[line]["summary"].items():
                log(f"lags {line} {role}: " + ", ".join(f"{k} {_f(x) if isinstance(x, float) else x}"
                                                         for k, x in v.items()))
    write_json(M1 / f"lags{suffix}.json", res)
    return res


def cmd_gate(cfg, inv_tag=None, name="gate", suffix: str = "", gauge_tag: str | None = None) -> dict:
    res = gate(cfg, inv_tag, suffix, gauge_tag)
    write_json(M1 / f"{name}.json", res)
    md = gate_markdown(res)
    (M1 / f"{name}.md").write_text(md + "\n")
    print(md)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("raw", "metrics", "select", "greens", "invert", "forward", "forward-hi", "gate",
                                    "lags", "all"))
    ap.add_argument("--fw", action="store_true", help="invert: round-3 first-wave window with per-DART shifts")
    ap.add_argument("--basis", default="r2", choices=sorted(BASES), help="greens/invert: patch basis")
    ap.add_argument("--gauge-grid", default="", help="forward-hi: the grid; gate: take gauges from its runs")
    ap.add_argument("--events", default=",".join(EVENTS))
    ap.add_argument("--grid", default=str(hindcast.DEFAULT_GRID))
    ap.add_argument("--coarsen", type=int, default=1, help="block-mean the grid (smoke tests only; the gate is 4')")
    ap.add_argument("--m1-dir", default="", help="runs/v2/<dir> instead of runs/v2/m1 (smoke tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--block-rows", type=int, default=0, help="solver cache blocking (speed only, same bytes)")
    ap.add_argument("--beta", type=float, default=inversion.BETA, help="smoothing (sensitivity runs only)")
    ap.add_argument("--suffix", default="", help="output suffix for sensitivity runs (e.g. _b0.4)")
    args = ap.parse_args()
    global M1
    if args.m1_dir:
        M1 = ROOT / "runs" / "v2" / args.m1_dir
    cfg = hindcast.HindcastConfig(grid_path=str(Path(args.grid).resolve()), threads=args.threads,
                                  coarsen=args.coarsen, block_rows=args.block_rows)
    events = [e for e in args.events.split(",") if e]
    evset = None if args.events == ",".join(EVENTS) else set(events)
    if args.cmd in ("raw", "all"):
        cmd_raw(cfg, events, args.workers)
    if args.cmd == "metrics":
        cmd_metrics(cfg.tag(), events)
    if args.cmd in ("select", "all"):
        cmd_select(cfg, events)
    if args.cmd in ("greens", "all"):
        cmd_greens(cfg, args.workers, evset, args.basis)
    if args.cmd in ("invert", "all"):
        cmd_invert(evset, args.beta, args.suffix, args.fw, cfg.tag(), args.basis)
    if args.cmd in ("forward", "all"):
        cmd_forward(cfg, args.workers, evset, args.suffix)
    cfg_hi = None
    if args.gauge_grid:
        cfg_hi = hindcast.HindcastConfig(grid_path=str(Path(args.gauge_grid).resolve()), threads=args.threads,
                                         block_rows=args.block_rows)
    if args.cmd == "forward-hi":
        cmd_forward_hi(cfg_hi, cfg, args.workers, evset, args.suffix)
    if args.cmd == "lags":
        cmd_lags(cfg.tag(), args.suffix)
    if args.cmd in ("gate", "all"):
        gtag = f"{cfg_hi.tag()}_inv{args.suffix}" if cfg_hi else None
        name = f"gate{args.suffix}" + (f"_gauges_{cfg_hi.tag()}" if cfg_hi else "")
        cmd_gate(cfg, f"{cfg.tag()}_inv{args.suffix}", name, args.suffix, gtag)


if __name__ == "__main__":
    main()
