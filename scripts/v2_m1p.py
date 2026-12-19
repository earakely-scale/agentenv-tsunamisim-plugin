#!/usr/bin/env python3
"""V2 M1 prospective runs (docs/v2/m1-prospective.md, sections 7-8; the lead's call of 2026-12-19).

Option A: Sand Point 2020 from Santellanes et al.'s H0, under the committed protocol (informational: one event
against the 4-event bar). Option B: a prospective check of the USGS-source error that M1b measured (cleaned metric,
raw USGS line), on the 24 fresh offshore events with a USGS finite fault; not an M1a gate.

  events    data/v2/m1/prospective/events.json from data/v2/m1/prospective_candidates.json (`usgs_line_offshore`)
  ffm       the USGS finite-fault pins of those events (scripts/v2_fetch_ffm.py's code) -> prospective/ffm_sources.json
  classify  megathrust by M1b's rule (USGS slip-weighted mean rake within 30 deg of 90) -> written into events.json
  bands     the acceptance bands: a cluster bootstrap over M1b's events -> prospective/calibration_bands.json
  data      DART records, gauge records, travel times and gauge truth with V1's code (imported, never edited) on a
            V1-layout root raw/v2/m1p/v1root/ (git-ignored); each truth.json is copied to data/v2/m1/truth/<event>/
  run       the USGS runs exactly as M1b's raw line (static Okada uplift, no horizontal term, no filter, 4' grid,
            speed factor 0.985, 24 h) and the Sand Point H0 run -> runs/v2/m1p/hindcast/
  score     option A and option B -> runs/v2/m1p/{prospective.json, prospective.md}, and the summary
            data/v2/m1/prospective/results.json

Nothing here writes to data/v1: V1's scripts get the V1-layout root as their data directory.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import v2_m1 as m1
import v2_m1a as m1a

from tsunamisim_v2 import hindcast, published, sitefactor

PDIR = ROOT / "data" / "v2" / "m1" / "prospective"
CAND = ROOT / "data" / "v2" / "m1" / "prospective_candidates.json"
EVENTS_JSON = PDIR / "events.json"
PINS = PDIR / "ffm_sources.json"
BANDS = PDIR / "calibration_bands.json"
RESULTS = PDIR / "results.json"
TRUTH = ROOT / "data" / "v2" / "m1" / "truth"
RT = ROOT / "raw" / "v2" / "m1p" / "v1root"
OUT = ROOT / "runs" / "v2" / "m1p"
M1A_RUNS = ROOT / "runs" / "v2" / "hindcast"          # round 4's M1a runs (gauge pairs for the LOEO factors)
V1 = ROOT / "data" / "v1"
SEED = 20261219
N_BOOT = 10000
SNR_MIN = 10.0
# Post-look (found after the one clean run, 2026-12-19): observed DART records whose first-wave peak is an artifact
# that the metric's despike does not remove. Reported apart; the verdict and the committed rows keep them.
POST_LOOK_FLAGS = {
    ("2020-10-19-sand-point", "46413"): "NDBC event-mode record with multi-metre spikes on consecutive samples "
                                        "(65 flagged); first-wave peak 1.2-2.6 m at 1248 km",
    ("2007-01-13-kuril", "52403"): "one 15-s sample +0.10 m at the trigger (minute 356); the rest of the window "
                                   "is smooth, so the first-wave peak is that sample",
}

# event-id slugs and names (the candidate table of docs/v2/m1-prospective.md)
NAMES = {
    "usp000eg5g": ("tonga", "Tonga"), "usp000f2ab": ("kuril", "Kuril Islands"),
    "usp000f34b": ("molucca-sea", "Molucca Sea"), "usp000f83m": ("solomon", "Solomon Islands"),
    "usp000gs2d": ("manokwari", "Manokwari, New Guinea"), "usp000gv5p": ("tonga", "Tonga"),
    "usp000h2g9": ("vanuatu", "Vanuatu"), "usp000j48h": ("kermadec", "Kermadec Islands"),
    "usp000jr83": ("philippines", "Philippines (Samar)"), "ak0138esnzr": ("craig", "Craig, Alaska"),
    "usc000phx5": ("solomon", "Solomon Islands"), "usb000pr89": ("bougainville", "Bougainville"),
    "us10001rvu": ("new-britain", "New Britain"), "us20007z80": ("solomon", "Solomon Islands"),
    "us10007mn3": ("chiloe", "Chiloe, Chile"), "us20009x42": ("komandorski", "Komandorski Islands"),
    "us2000ahv0": ("tehuantepec", "Tehuantepec, Mexico"), "us2000cmy3": ("gulf-of-alaska", "Gulf of Alaska"),
    "us1000i2gt": ("new-caledonia", "New Caledonia"), "us70003kyy": ("new-ireland", "New Ireland"),
    "us70008fi4": ("kuril", "Kuril Islands"), "us6000c9hg": ("sand-point", "Sand Point, Alaska"),
    "us6000kd0n": ("loyalty", "Loyalty Islands"), "us6000tkt2": ("flores-sea", "Flores Sea"),
}
V1_FIELDS = ("event_id", "name", "comcat_id", "origin_utc", "lat", "lon", "depth_km", "mw_final", "split", "place")


def _redirect() -> None:
    """Point the hindcast code at the prospective events (forked workers inherit this)."""
    hindcast.V1_DATA = RT
    hindcast.PINS = PINS
    m1.OUT_H = OUT / "hindcast"
    m1.M1 = OUT


_redirect()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=m1._jdefault) + "\n")


def load_events() -> list[dict]:
    return json.loads(EVENTS_JSON.read_text())


def sandpoint_source() -> dict:
    return next(s for s in published.load_sources() if s["role"] == "prospective")


# ------------------------------------------------------------------ events, pins, classes

def cmd_events() -> None:
    cand = json.loads(CAND.read_text())
    rows = {r["comcat_id"]: r for r in cand["events"]}
    old = {e["comcat_id"]: e for e in load_events()} if EVENTS_JSON.exists() else {}
    out = []
    for cid in cand["usgs_line_offshore"]:
        r = rows[cid]
        slug, name = NAMES[cid]
        e = {"event_id": f"{r['origin_utc'][:10]}-{slug}", "name": name, "comcat_id": cid,
             "origin_utc": r["origin_utc"], "lat": r["lat"], "lon": r["lon"], "depth_km": r["depth_km"],
             "mw_final": r["mag"], "split": "eval", "place": r["place"]}
        for k in ("usgs_mean_rake_deg", "megathrust"):
            if k in old.get(cid, {}):
                e[k] = old[cid][k]
        out.append(e)
    write_json(EVENTS_JSON, out)
    log(f"events: {len(out)} -> {EVENTS_JSON.relative_to(ROOT)}")


def cmd_ffm(update: bool) -> None:
    import v2_fetch_ffm as vf

    pins = {r["event_id"]: r for r in json.loads(PINS.read_text())} if PINS.exists() else {}
    rows = []
    for e in load_events():
        rows.append(vf.fetch_event(e["event_id"], e["comcat_id"], update, pins, offline=False))
        log(f"ffm {e['event_id']}: product {rows[-1]['product']['code']}")
    write_json(PINS, rows)


def cmd_classify() -> None:
    evs = load_events()
    meg = m1a.megathrust_events([e["event_id"] for e in evs])
    from tsunamisim_v2 import ffm

    for e in evs:
        e["usgs_mean_rake_deg"] = round(published.mean_rake(ffm.read_fsp(hindcast.fsp_path(e["event_id"]))), 1)
        e["megathrust"] = bool(meg[e["event_id"]])
    write_json(EVENTS_JSON, evs)
    log(f"classify: {sum(e['megathrust'] for e in evs)} megathrust of {len(evs)}")


# ------------------------------------------------------------------ acceptance bands (M1b, bootstrap over events)

def _stat(x: np.ndarray) -> dict:
    r = np.exp(x)
    return {"median_ratio": float(np.median(r)), "sigma_ln": float(x.std(ddof=1)) if x.size > 1 else None,
            "share_within_20pct": float(np.mean((r >= 0.8) & (r <= 1.2)))}


def boot(by_ev: dict[str, list[float]], n_draw: int, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    """Percentile intervals of the statistics when n_draw events are drawn with replacement from by_ev (all the
    DARTs of a drawn event come with it: the DARTs of one event share its source error)."""
    evs = sorted(by_ev)
    arrs = [np.asarray(by_ev[e]) for e in evs]
    med, sig, w20 = [], [], []
    for _ in range(n_boot):
        x = np.concatenate([arrs[k] for k in rng.integers(0, len(evs), n_draw)])
        s = _stat(x)
        med.append(s["median_ratio"])
        sig.append(s["sigma_ln"] if s["sigma_ln"] is not None else np.nan)
        w20.append(s["share_within_20pct"])

    def q(a):
        a = np.asarray(a, float)
        return [float(np.nanpercentile(a, 5)), float(np.nanpercentile(a, 95))]
    return {"median_ratio": q(med), "sigma_ln": q(sig), "share_within_20pct": q(w20)}


def _by_event(rows: list[dict], key: str = "fwc_ratio") -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in rows:
        if r.get(key) is not None and r[key] > 0:
            out.setdefault(r["event"], []).append(math.log(r[key]))
    return out


def snr_ok(r: dict) -> bool:
    return bool(r.get("fwc_ratio") and r.get("obs_noise_m") and r.get("fwc_obs_peak_m")
                and r["fwc_obs_peak_m"] >= SNR_MIN * r["obs_noise_m"])


def m1b_groups(rows: list[dict]) -> dict[str, list[dict]]:
    rows = [r for r in rows if r.get("fwc_ratio")]
    return {"megathrust": [r for r in rows if r["megathrust"]], "other": [r for r in rows if not r["megathrust"]],
            "all": rows}


def cmd_bands(m1b_path: Path) -> None:
    d = json.loads(m1b_path.read_text())
    rows = d["lines"]["raw_usgs"]["rows"]
    rng = np.random.default_rng(SEED)
    out = {"schema": "tsunamisim-v2-m1-prospective-bands/1",
           "what": "Predictions and acceptance bands for prospective option B (docs/v2/m1-prospective.md, addendum): "
                   "M1b's raw-USGS line on the cleaned first-wave metric (published.fw_peak_clean), its held-out "
                   "DARTs, 15 events. Bands: 5th-95th percentiles of the statistic over a bootstrap that draws M1b's "
                   f"events with replacement (all DARTs of a drawn event together), {N_BOOT} draws, seed {SEED}.",
           "source": {"file": "runs/v2/m1/m1b.json (scripts/v2_m1a.py m1b, code at 322c9c0)",
                      "sha256": published.sha256_file(m1b_path), "line": "raw_usgs",
                      "run_tag": d["lines"]["raw_usgs"].get("tag")},
           "groups": {}}
    for g, rs in m1b_groups(rows).items():
        for sub, sel in (("all_darts", rs), ("snr_ge_10", [r for r in rs if snr_ok(r)])):
            by = _by_event(sel)
            st = published.ratio_stats(sel, "fwc_ratio")
            out["groups"].setdefault(g, {})[sub] = {
                "prediction": {k: st.get(k) for k in ("n", "n_events", "median_ratio", "bias_exp_mean_ln", "sigma_ln",
                                                      "sigma_between_event", "sigma_within_event",
                                                      "share_within_20pct", "share_within_50pct")},
                "band_90": boot(by, len(by), rng) if by else None}
    write_json(BANDS, out)
    for g, v in out["groups"].items():
        p, b = v["all_darts"]["prediction"], v["all_darts"]["band_90"]
        log(f"bands {g}: median {p['median_ratio']:.3f} {np.round(b['median_ratio'], 3)}, "
            f"sigma_ln {p['sigma_ln']:.3f} {np.round(b['sigma_ln'], 3)}")


# ------------------------------------------------------------------ data (V1's code on a V1-layout root)

def _v1_events() -> list[dict]:
    return [{k: e[k] for k in V1_FIELDS} for e in load_events()]


def cmd_data(ids: list[str], steps: set[str]) -> None:
    RT.mkdir(parents=True, exist_ok=True)
    write_json(RT / "events.json", _v1_events())
    for name in ("zones.json", "gauges_extra.json", "forecast_params.json"):
        shutil.copy2(V1 / name, RT / name)
    if "dart" in steps:
        import fetch_dart as fd

        fd.DATA = RT
        sys.argv = ["fetch_dart.py", "--event", *ids]
        fd.main()
    if "gauges" in steps:
        import fetch_sealevel as fs

        fs.DATA = RT
        fs.cmd_stations(None)
        fs.cmd_fetch(Namespace(events=",".join(ids), gauges="", alternates=False))
        fs.cmd_build(Namespace(events=",".join(ids)))
    if "truth" in steps:
        import build_travel_times as btt

        sys.argv = ["build_travel_times.py", "--data", str(RT), "--events", ",".join(ids), "--no-manifest"]
        btt.main()
        import build_truth as bt
        import fetch_sealevel as fs

        fs.DATA = RT
        bt.DATA = RT
        sys.argv = ["build_truth.py", "--eta-json", "auto", "--events", ",".join(ids)]
        bt.main()
        for eid in ids:
            src = RT / "events" / eid / "truth.json"
            if src.exists():
                (TRUTH / eid).mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, TRUTH / eid / "truth.json")
    for eid in ids:          # metrics.event_metrics needs a truth.json; an event without gauges gets an empty one
        p = RT / "events" / eid / "truth.json"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            write_json(p, {"event_id": eid, "zones": {}, "note": "no gauge records"})
    log("data: done")


# ------------------------------------------------------------------ runs

def cmd_run(cfg: hindcast.HindcastConfig, workers: int, ids: list[str], sandpoint: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [e for e in ids if not (m1.OUT_H / cfg.tag() / e / "metrics.json").exists()]
    h0 = None
    if sandpoint:
        src = sandpoint_source()
        if not (m1a.source_dir(src, cfg) / "metrics.json").exists():
            pool_a = mp.get_context("fork").Pool(1, initializer=m1a._init, initargs=(asdict(cfg), asdict(m1a.Opts())))
            h0 = (pool_a, pool_a.map_async(m1a._job, [src]))
    if todo:
        m1.cmd_raw(cfg, todo, max(1, workers - (h0 is not None)))
    if h0 is not None:
        for sid, wall, n in h0[1].get():
            log(f"run {sid}: {n} steps, {wall:.0f} s")
        h0[0].close()
        h0[0].join()


# ------------------------------------------------------------------ scoring

def _m1a_pairs() -> list[dict]:
    """Round 4's M1a gauge pairs (the four events), for the leave-one-event-out factors (protocol section 4)."""
    out = []
    for s in published.load_sources():
        if s["role"] != "m1a":
            continue
        p = M1A_RUNS / "pacific_4m_sf0.985_pub" / s["id"] / "metrics.json"
        if p.exists():
            out += m1._gauge_pairs(json.loads(p.read_text()))
    return out


def _cmp(st: dict, band: dict | None) -> dict:
    if band is None:
        return {"median_inside": None, "sigma_ln_inside": None, "holds": None}

    def inside(k):
        v = st.get(k)
        return None if v is None else bool(band[k][0] <= v <= band[k][1])
    return {"median_inside": inside("median_ratio"), "sigma_ln_inside": inside("sigma_ln"),
            "holds": bool(inside("median_ratio")) and bool(inside("sigma_ln"))}


def _keep(st: dict) -> dict:
    return {k: st.get(k) for k in ("n", "n_events", "median_ratio", "bias_exp_mean_ln", "sigma_ln",
                                   "sigma_between_event", "sigma_within_event", "within_20pct", "share_within_20pct",
                                   "within_50pct", "share_within_50pct", "event_bias")}


def _pooled(m1b_rows: list[dict], rows_p: list[dict], applies: bool) -> dict:
    """The decision rule's revision: M1b's held-out rows pooled with the prospective primary line (events labelled
    used)."""
    m1g, pg = m1b_groups(m1b_rows), m1b_groups(rows_p)
    groups = {g: {sub: _keep(published.ratio_stats(pick(m1g[g]) + pick(pg[g]), "fwc_ratio"))
                  for sub, pick in (("all_darts", lambda rs: rs),
                                    ("snr_ge_10", lambda rs: [r for r in rs if snr_ok(r)]))}
              for g in m1g}
    return {"applies": applies,
            "rule": "M1b's raw-USGS held-out rows (15 events) pooled with the prospective primary line; the "
                    "prospective events are labelled used",
            "prospective_events_used": sorted({r["event"] for r in rows_p if r.get("fwc_ratio")}),
            "groups": groups}


def score_b(cfg: hindcast.HindcastConfig, evs: list[dict], bands: dict, m1b_rows: list[dict] | None) -> dict:
    tag = cfg.tag()
    ids = [e["event_id"] for e in evs if (m1.OUT_H / tag / e["event_id"] / "metrics.json").exists()]
    meg = {e["event_id"]: bool(e["megathrust"]) for e in evs}
    sel = m1.cmd_select(cfg, ids)
    per_event, rows_p, rows_s, pairs = {}, [], [], []
    for eid in ids:
        rd = m1.OUT_H / tag / eid
        allr = [{**r, "megathrust": meg[eid]} for r in m1a.fw_rows(rd, set())]
        inv = {c["station"] for c in sel["events"].get(eid, {}).get("inversion_darts", [])}
        prim = [r for r in allr if eid in sel["events"] and r["station"] not in inv]
        rows_p += prim
        rows_s += allr
        pairs += m1._gauge_pairs(json.loads((rd / "metrics.json").read_text()))
        per_event[eid] = {"megathrust": meg[eid], "n_usable": len(allr),
                          "selected": eid in sel["events"], "excluded_why": sel["excluded"].get(eid),
                          "inversion_darts_left_out": sorted(inv),
                          "n_primary_scored": sum(1 for r in prim if r.get("fwc_ratio")),
                          "n_all_scored": sum(1 for r in allr if r.get("fwc_ratio"))}
    res = {"tag": tag, "events": per_event, "lines": {}}
    rng = np.random.default_rng(SEED + 1)
    for line, rows in (("primary_m1b_like", rows_p), ("all_usable_darts", rows_s)):
        L = {}
        for g, rs in m1b_groups(rows).items():
            for sub, sel_rows in (("all_darts", rs), ("snr_ge_10", [r for r in rs if snr_ok(r)])):
                st = published.ratio_stats(sel_rows, "fwc_ratio")
                b = bands["groups"][g][sub]["band_90"]
                ent = {"stats": _keep(st), "band_90": b, "prediction": bands["groups"][g][sub]["prediction"],
                       **_cmp(st, b)}
                mb = [r for r in m1b_groups(m1b_rows or [])[g] if sub == "all_darts" or snr_ok(r)]
                if mb and st["n_events"]:      # informational: M1b's spread at this event count
                    ent["predictive_band_90_info"] = boot(_by_event(mb), st["n_events"], rng)
                    ent["inside_predictive_info"] = _cmp(st, ent["predictive_band_90_info"])
                L.setdefault(g, {})[sub] = ent
        res["lines"][line] = L
    region = m1._region_of()
    pool = pairs + _m1a_pairs()
    withf = sitefactor.loeo_factors(pool, region) if pool else []
    mine = [p for p in withf if p["event"] in set(ids)]
    res["gauges_info"] = {"n_pairs": len(mine), "loeo": sitefactor.gate_aida(mine, corrected=True) if mine else None,
                          "uncorrected": sitefactor.gate_aida(mine, corrected=False) if mine else None,
                          "factor_pool": "the prospective USGS runs' gauge pairs plus round 4's four M1a events"}
    dec = res["lines"]["primary_m1b_like"]["megathrust"]["all_darts"]
    res["verdict"] = {"rule": "primary line, megathrust events: the median ratio and sigma_ln both inside M1b's "
                              "bootstrap 90% bands -> the calibration holds; otherwise it is revised and the "
                              "prospective events are labelled used",
                      "holds": dec["holds"], "median": dec["stats"]["median_ratio"], "sigma_ln": dec["stats"]["sigma_ln"]}
    if m1b_rows is not None:
        res["revised_pooled"] = _pooled(m1b_rows, rows_p, applies=not dec["holds"])
    flagged = [r for r in rows_s if (r["event"], r["station"]) in POST_LOOK_FLAGS]
    keep = [r for r in rows_p if (r["event"], r["station"]) not in POST_LOOK_FLAGS]
    res["post_look"] = {
        "what": "found after the run; not part of the protocol or the verdict",
        "flagged_records": [{"event": r["event"], "station": r["station"], "fwc_ratio": r.get("fwc_ratio"),
                             "fwc_obs_peak_m": r.get("fwc_obs_peak_m"), "in_primary": r in rows_p,
                             "why": POST_LOOK_FLAGS[(r["event"], r["station"])]} for r in flagged],
        "primary_without_flagged": {g: {sub: _keep(published.ratio_stats(sel_rows, "fwc_ratio"))
                                        for sub, sel_rows in (("all_darts", rs),
                                                              ("snr_ge_10", [r for r in rs if snr_ok(r)]))}
                                    for g, rs in m1b_groups(keep).items()},
        "pooled_without_flagged": _pooled(m1b_rows, keep, applies=False)["groups"] if m1b_rows is not None else None,
    }
    res["rows_primary"] = rows_p
    res["rows_all"] = rows_s
    return res


def score_a(cfg: hindcast.HindcastConfig, b_pairs_tag: str) -> dict:
    src = sandpoint_source()
    rd = m1a.source_dir(src, cfg)
    if not (rd / "metrics.json").exists():
        return {"status": "no run"}
    rows = m1a.fw_rows(rd, set(src["in_sample_darts"]))
    pairs = m1._gauge_pairs(json.loads((rd / "metrics.json").read_text()))
    pool = list(pairs) + _m1a_pairs()
    for e in load_events():
        p = m1.OUT_H / b_pairs_tag / e["event_id"] / "metrics.json"
        if p.exists() and e["event_id"] != src["event_id"]:
            pool += m1._gauge_pairs(json.loads(p.read_text()))
    withf = sitefactor.loeo_factors(pool, m1._region_of()) if pool else []
    mine = [p for p in withf if p["event"] == src["event_id"]]
    clean = published.ratio_stats(rows, "fwc_ratio")
    arr = m1a._arrivals(rows)
    g = sitefactor.gate_aida(mine, corrected=True) if mine else {"n": 0, "K": None, "kappa": None}
    crit = {
        "events": {"value": 1, "bar": ">= 4", "pass": False},
        "dart_fw_share_within_20pct": {"value": clean.get("share_within_20pct"), "bar": ">= 2/3",
                                       "pass": clean.get("share_within_20pct") is not None
                                       and clean["share_within_20pct"] >= m1.DART_MIN_SHARE},
        "dart_fw_median_ratio": {"value": clean.get("median_ratio"), "bar": "0.8-1.25",
                                 "pass": clean.get("median_ratio") is not None
                                 and m1.DART_MEDIAN_BAND[0] <= clean["median_ratio"] <= m1.DART_MEDIAN_BAND[1]},
        "far_field_arrivals_within_3pct": {"value": arr["far_within_3pct"] / arr["n_far"] if arr["n_far"] else None,
                                           "bar": ">= 0.8", "pass": bool(arr["n_far"])
                                           and arr["far_within_3pct"] / arr["n_far"] >= m1.ARRIVAL_MIN_SHARE},
        "gauge_aida_K": {"value": g.get("K"), "bar": "0.8-1.25",
                         "pass": g.get("K") is not None and m1.AIDA_K_BAND[0] <= g["K"] <= m1.AIDA_K_BAND[1]},
        "gauge_aida_kappa": {"value": g.get("kappa"), "bar": "<= 2.0",
                             "pass": g.get("kappa") is not None and g["kappa"] <= m1.AIDA_KAPPA_MAX},
    }
    return {"source": src["id"], "run_dir": str(rd.relative_to(ROOT)), "status": "informational (n = 1 event)",
            "dart_all": _keep(clean), "dart_in_sample": _keep(published.ratio_stats(
                [r for r in rows if r["role"] == "in-sample"], "fwc_ratio")),
            "dart_held_out": _keep(published.ratio_stats([r for r in rows if r["role"] == "held-out"], "fwc_ratio")),
            "dart_snr_ge_10": _keep(published.ratio_stats([r for r in rows if snr_ok(r)], "fwc_ratio")),
            "gate_metric_info": _keep(published.ratio_stats(rows, "fw_ratio")),
            "arrivals": arr, "gauges": g, "gauge_pairs": mine, "criteria": crit,
            "post_look": {"what": "found after the run; not part of the protocol",
                          "flagged_records": [{"station": r["station"], "role": r["role"],
                                               "why": POST_LOOK_FLAGS[(src["event_id"], r["station"])]}
                                              for r in rows if (src["event_id"], r["station"]) in POST_LOOK_FLAGS],
                          "dart_all_without_flagged": _keep(published.ratio_stats(
                              [r for r in rows if (src["event_id"], r["station"]) not in POST_LOOK_FLAGS],
                              "fwc_ratio"))},
            "rows": rows}


def cmd_score(cfg: hindcast.HindcastConfig, m1b_path: Path | None) -> None:
    bands = json.loads(BANDS.read_text())
    m1b_rows = json.loads(m1b_path.read_text())["lines"]["raw_usgs"]["rows"] if m1b_path and m1b_path.exists() else None
    evs = load_events()
    b = score_b(cfg, evs, bands, m1b_rows)
    a = score_a(cfg, cfg.tag())
    res = {"option_a_sandpoint": a, "option_b_calibration": b}
    write_json(OUT / "prospective.json", res)
    summ = {"schema": "tsunamisim-v2-m1-prospective-results/1",
            "what": "Prospective M1 results (docs/v2/m1-prospective.md): option A, Sand Point 2020 from H0 "
                    "(informational); option B, the check of M1b's USGS-source error on 24 fresh events.",
            "solver_version": hindcast.SOLVER_VERSION, "run_tag": cfg.tag(),
            "option_a": {k: v for k, v in a.items() if k not in ("rows",)},
            "option_b": {k: v for k, v in b.items() if k not in ("rows_primary", "rows_all")}}
    write_json(RESULTS, summ)
    v = b["verdict"]
    log(f"option B: calibration {'holds' if v['holds'] else 'revised'} (median {v['median']}, sigma {v['sigma_ln']})")
    if a.get("criteria"):
        log("option A: " + ", ".join(f"{k} {c['value']}" for k, c in a["criteria"].items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["events", "ffm", "classify", "bands", "data", "run", "score"])
    ap.add_argument("--update", action="store_true", help="ffm: re-select the products")
    ap.add_argument("--m1b", default=str(ROOT / "runs" / "v2" / "m1" / "m1b.json"),
                    help="M1b's output with the cleaned metric (bands, score)")
    ap.add_argument("--events", default="", help="comma-separated event ids (default: all)")
    ap.add_argument("--steps", default="dart,gauges,truth", help="data: which steps")
    ap.add_argument("--no-sandpoint", action="store_true", help="run: skip the H0 run")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--block-rows", type=int, default=8)
    args = ap.parse_args()
    cfg = hindcast.HindcastConfig(threads=args.threads, block_rows=args.block_rows)
    ids = [e["event_id"] for e in load_events()] if EVENTS_JSON.exists() else []
    if args.events:
        ids = [i for i in ids if i in set(args.events.split(","))]
    if args.cmd == "events":
        cmd_events()
    elif args.cmd == "ffm":
        cmd_ffm(args.update)
    elif args.cmd == "classify":
        cmd_classify()
    elif args.cmd == "bands":
        cmd_bands(Path(args.m1b))
    elif args.cmd == "data":
        cmd_data(ids, set(args.steps.split(",")))
    elif args.cmd == "run":
        cmd_run(cfg, args.workers, ids, not args.no_sandpoint)
    elif args.cmd == "score":
        cmd_score(cfg, Path(args.m1b))


if __name__ == "__main__":
    main()
