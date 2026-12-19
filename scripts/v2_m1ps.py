#!/usr/bin/env python3
"""V2 M1 point-source calibration (coordinator's request 2026-12-19): a real-data target for the oracle's check (b).

Post hoc and calibration only, not a gate. Check (b) (scripts/v2_final_error.py check, on main) compares a POINT-SOURCE
forecast from a released W-phase solution against synthetic truth; M1b used USGS finite faults, so the two are not
comparable. This script builds the same kind of forecast for M1b's 11 megathrust events from their USGS W-phase
solutions and scores it on the real DART records with M1's cleaned first-wave metric (published.fw_peak_clean via
v2_m1a.fw_rows).

The forecast follows check (b)'s ``median_rupture``:
  - Mw and centroid: the final USGS W-phase moment tensor (Mww) in ComCat;
  - size: the median rupture of Allen & Hayes (2017, interface, Table 2), as pinned in data/v2/prior/kuril_kamchatka.json
    on main: log10 L = -2.90 + 0.63 Mw; log10 W = -1.91 + 0.48 Mw up to Mw 8.75, 2.29 above (km);
  - uniform slip carrying the W-phase moment, rigidity 4e10 Pa;
  - Okada vertical uplift, no horizontal term, no Kajiura filter, instantaneous (the M1 convention); 4' grid, speed
    factor 0.985, 24 h: the frozen solver (decision 16), the code path of M1b's raw USGS line.
Check (b) puts the rupture on the zone's Slab2 fault basis (pure thrust, rake 90; rows between 5 and 60 km depth),
centred on the unit source nearest the centroid. No basis exists for M1b's zones, so two stand-ins are run:
  - ``slab_like`` (primary, follows check (b)): the plane of the USGS finite fault's dominant segment (USGS builds it
    from Slab2 for interface events), rake 90, centred on the point of that plane nearest the W-phase centroid;
  - ``wphase_plane`` (sensitivity, the request as written): the W-phase's shallower nodal plane and its rake, centred
    on the W-phase centroid.
Both keep the rectangle between 5 and 60 km depth like the basis (the width is cut to fit, the centre moved down or up
dip), and lay it out as patches of at most 10 km, each placed by great-circle moves from the centre.

Stages:
  wphase --dir D   Extract the W-phase solutions from ComCat event files downloaded to D (one <comcat_id>.json per
                   event, the fdsnws geojson) -> data/v2/m1/pointsource/wphase.json.
  run              The 22 runs (11 events x 2 variants) -> runs/v2/m1ps/hindcast/<tag>_ps_<variant>/<event>/.
  score            The log-ratio statistics -> data/v2/m1/pointsource/results.json (and runs/v2/m1ps/score.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import v2_m1 as m1
import v2_m1a as m1a

from tsunamisim_v2 import ffm, hindcast, published

PDIR = ROOT / "data" / "v2" / "m1" / "pointsource"
WPHASE = PDIR / "wphase.json"
RESULTS = PDIR / "results.json"
OUT = ROOT / "runs" / "v2" / "m1ps"
M1B = ROOT / "runs" / "v2" / "m1" / "m1b.json"
FFM_RUNS = ROOT / "runs" / "v2" / "hindcast"            # M1b's raw USGS runs (v2_m1.py raw)

EVENTS = ["2006-11-15-kuril", "2010-02-27-maule", "2011-03-11-tohoku", "2012-10-28-haida-gwaii",
          "2013-02-06-santa-cruz", "2014-04-01-iquique", "2015-09-16-illapel", "2020-07-22-simeonof",
          "2021-07-29-chignik", "2025-07-29-kamchatka", "2025-09-18-kamchatka-m78"]   # M1b's megathrust events
VARIANTS = ("slab_like", "wphase_plane")
RIGIDITY_PA = 4.0e10
AH_LENGTH = (-2.90, 0.63)
AH_WIDTH_BELOW, AH_WIDTH_ABOVE, AH_HINGE_MW = (-1.91, 0.48), (2.29, 0.0), 8.75
SLAB_TOP_KM, SLAB_BOTTOM_KM = 5.0, 60.0
BASIS_RAKE = 90.0
PATCH_KM = 10.0
SNR_MIN = 10.0
R_EARTH_KM = 6371.0
COMCAT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={id}&format=geojson"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


# ------------------------------------------------------------------ geometry

def mw_to_m0(mw: float) -> float:
    return 10.0 ** (1.5 * mw + 9.1)


def ah_length_km(mw: float) -> float:
    return 10.0 ** (AH_LENGTH[0] + AH_LENGTH[1] * mw)


def ah_width_km(mw: float) -> float:
    a, b = AH_WIDTH_BELOW if mw <= AH_HINGE_MW else AH_WIDTH_ABOVE
    return 10.0 ** (a + b * mw)


def destination(lat: float, lon: float, bearing_deg: float, dist_km: float) -> tuple[float, float]:
    """The point dist_km from (lat, lon) along the great circle of initial bearing bearing_deg."""
    p1, l1, b, d = math.radians(lat), math.radians(lon), math.radians(bearing_deg), dist_km / R_EARTH_KM
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 180.0) % 360.0 - 180.0


def _local(lat0: float, lon0: float, lat: float, lon: float, z: float) -> np.ndarray:
    """(east, north, down) km of (lat, lon, z) about (lat0, lon0, 0), equirectangular (tens of km)."""
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    return np.array([math.radians(dlon) * R_EARTH_KM * math.cos(math.radians(lat0)),
                     math.radians(lat - lat0) * R_EARTH_KM, z])


def _axes(strike: float, dip: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s, d = math.radians(strike), math.radians(dip)
    along = np.array([math.sin(s), math.cos(s), 0.0])
    down = np.array([math.cos(d) * math.cos(s), -math.cos(d) * math.sin(s), math.sin(d)])
    return along, down, np.cross(along, down)


def nearest_on_plane(anchor: tuple[float, float, float], strike: float, dip: float,
                     point: tuple[float, float, float]) -> tuple[float, float, float]:
    """The point of the plane (through anchor = (lat, lon, depth km), strike, dip) nearest to point (lat, lon, depth)."""
    a = _local(anchor[0], anchor[1], anchor[0], anchor[1], anchor[2])
    c = _local(anchor[0], anchor[1], point[0], point[1], point[2])
    _, _, n = _axes(strike, dip)
    p = c - float(np.dot(c - a, n)) * n
    lat = anchor[0] + math.degrees(p[1] / R_EARTH_KM)
    lon = anchor[1] + math.degrees(p[0] / (R_EARTH_KM * math.cos(math.radians(anchor[0]))))
    return lat, (lon + 180.0) % 360.0 - 180.0, float(p[2])


def rectangle(mw: float, lat: float, lon: float, depth_km: float, strike: float, dip: float, rake: float,
              patch_km: float = PATCH_KM) -> tuple[list[ffm.Subfault], dict]:
    """Uniform slip on the Allen & Hayes median rectangle centred at (lat, lon, depth_km), kept between SLAB_TOP_KM
    and SLAB_BOTTOM_KM depth (width cut to fit, centre moved along dip), as patches of at most patch_km."""
    sd = math.sin(math.radians(dip))
    L, W0 = ah_length_km(mw), ah_width_km(mw)
    W = min(W0, (SLAB_BOTTOM_KM - SLAB_TOP_KM) / sd)
    half = 0.5 * W * sd
    z = min(max(depth_km, SLAB_TOP_KM + half), SLAB_BOTTOM_KM - half)
    shift_h = (z - depth_km) / math.tan(math.radians(dip))        # horizontal move down dip (negative: up dip)
    clat, clon = destination(lat, lon, strike + 90.0, shift_h) if shift_h else (lat, lon)
    m0 = mw_to_m0(mw)
    slip = m0 / (RIGIDITY_PA * L * W * 1e6)
    ns, nd = max(1, math.ceil(L / patch_km)), max(1, math.ceil(W / patch_km))
    dl, dw = L / ns, W / nd
    cd = math.cos(math.radians(dip))
    sfs = []
    for i in range(ns):
        u = -0.5 * L + (i + 0.5) * dl
        plat, plon = destination(clat, clon, strike, u)
        for j in range(nd):
            v = -0.5 * W + (j + 0.5) * dw
            qlat, qlon = destination(plat, plon, strike + 90.0, v * cd)
            sfs.append(ffm.Subfault(lat=qlat, lon=qlon, depth_km=z + v * sd, slip_m=slip, rake=rake, strike=strike,
                                    dip=dip, length_km=dl, width_km=dw, t_rup_s=0.0, rise_s=0.0, segment=0))
    meta = {"mw": mw, "m0_nm": m0, "rigidity_pa": RIGIDITY_PA, "length_km": L, "width_ah_km": W0, "width_km": W,
            "width_cut": W < W0, "slip_m": slip, "strike": strike, "dip": dip, "rake": rake,
            "centre_requested": [lat, lon, depth_km], "centre": [clat, clon, z], "centre_moved_km": shift_h,
            "top_km": z - half, "bottom_km": z + half, "n_patches": len(sfs), "patch_km": [dl, dw]}
    return sfs, meta


def ffm_plane(event_id: str) -> dict:
    """The USGS finite fault's dominant segment (most moment, uniform rigidity): strike, dip and its moment centroid."""
    sfs = ffm.read_fsp(hindcast.fsp_path(event_id))
    mom: dict[int, float] = {}
    for s in sfs:
        mom[s.segment] = mom.get(s.segment, 0.0) + s.slip_m * s.length_km * s.width_km
    k = max(mom, key=mom.get)
    seg = [s for s in sfs if s.segment == k]
    w = np.array([s.slip_m * s.length_km * s.width_km for s in seg])
    ang = np.radians([s.strike for s in seg])
    strike = math.degrees(math.atan2(float(np.sum(w * np.sin(ang))), float(np.sum(w * np.cos(ang))))) % 360.0
    dip = float(np.sum(w * np.array([s.dip for s in seg])) / w.sum())
    lat = float(np.sum(w * np.array([s.lat for s in seg])) / w.sum())
    lon0 = seg[0].lon
    lon = lon0 + float(np.sum(w * np.array([(s.lon - lon0 + 180.0) % 360.0 - 180.0 for s in seg])) / w.sum())
    depth = float(np.sum(w * np.array([s.depth_km for s in seg])) / w.sum())
    return {"segment": k, "n_segments": len(mom), "segment_moment_share": mom[k] / sum(mom.values()),
            "strike": strike, "dip": dip, "centroid": [lat, (lon + 180.0) % 360.0 - 180.0, depth]}


def forecast(event_id: str, wp: dict, variant: str) -> tuple[list[ffm.Subfault], dict]:
    c = wp["centroid"]
    if variant == "slab_like":
        pl = ffm_plane(event_id)
        lat, lon, z = nearest_on_plane(tuple(pl["centroid"]), pl["strike"], pl["dip"], tuple(c))
        sfs, meta = rectangle(wp["mww"], lat, lon, z, pl["strike"], pl["dip"], BASIS_RAKE)
        meta["ffm_plane"] = pl
    elif variant == "wphase_plane":
        p = wp["plane"]
        sfs, meta = rectangle(wp["mww"], c[0], c[1], c[2], p["strike"], p["dip"], p["rake"])
    else:
        raise ValueError(variant)
    meta.update({"kind": "point_source", "variant": variant, "wphase": {k: wp[k] for k in (
        "comcat_id", "product_code", "product_update_ms", "beachball_source", "mww", "centroid")}})
    return sfs, meta


# ------------------------------------------------------------------ W-phase solutions

def pick_wphase(detail: dict) -> dict:
    """The final USGS W-phase moment tensor of a ComCat event (source us, type Mww; most preferred, then latest)."""
    mts = detail["properties"]["products"].get("moment-tensor", [])

    def mtype(m):
        q = m["properties"]
        return str(q.get("derived-magnitude-type") or q.get("beachball-type") or "").lower()
    ww = [m for m in mts if m.get("source") == "us" and mtype(m) == "mww"]
    if not ww:
        raise ValueError("no us Mww moment tensor")
    m = max(ww, key=lambda m: (m.get("preferredWeight") or 0, m.get("updateTime") or 0))
    q = m["properties"]
    m0 = float(q["scalar-moment"]) if q.get("scalar-moment") else None
    if q.get("derived-magnitude"):
        mw, mw_from = round(float(q["derived-magnitude"]), 2), "derived-magnitude"
    else:
        mw, mw_from = round((2.0 / 3.0) * (math.log10(m0) - 9.1), 1), "scalar-moment, rounded to 0.1 like Mww"
    planes = [{"strike": float(q[f"nodal-plane-{i}-strike"]), "dip": float(q[f"nodal-plane-{i}-dip"]),
               "rake": float(q[f"nodal-plane-{i}-rake"])} for i in (1, 2)]
    return {"product_code": m.get("code"), "product_update_ms": m.get("updateTime"),
            "beachball_source": q.get("beachball-source"), "quakeml_publicid": q.get("quakeml-publicid"),
            "mww": mw, "mww_from": mw_from, "scalar_moment_nm": m0,
            "centroid": [float(q["derived-latitude"]), float(q["derived-longitude"]), float(q["derived-depth"])],
            "nodal_planes": planes, "plane": min(planes, key=lambda p: p["dip"])}


def cmd_wphase(dl_dir: Path) -> None:
    evs = {e["event_id"]: e for e in json.loads((hindcast.V1_DATA / "events.json").read_text())}
    out = {"schema": "tsunamisim-v2-m1-pointsource-wphase/1",
           "what": "Final USGS W-phase moment tensors (ComCat, source us, Mww) of M1b's megathrust events, extracted "
                   "for the point-source calibration (scripts/v2_m1ps.py). 'plane' is the shallower nodal plane.",
           "retrieved": "2026-12-19", "licence": "Public domain (U.S. Government work; USGS NEIC)",
           "citation": "USGS NEIC W-phase moment tensors (ComCat); Kanamori & Rivera (2008), GJI 175, 222-238; "
                       "Hayes, Rivera & Kanamori (2009), SRL 80(5), 817-822; reprocessed solutions (beachball "
                       "source 'duputel'): Duputel, Rivera, Kanamori & Hayes (2012), GJI 189, 1125-1147",
           "events": {}}
    for eid in EVENTS:
        cid = evs[eid]["comcat_id"]
        raw = (dl_dir / f"{cid}.json").read_bytes()
        wp = pick_wphase(json.loads(raw))
        out["events"][eid] = {"comcat_id": cid, "url": COMCAT_URL.format(id=cid),
                              "detail_sha256": hashlib.sha256(raw).hexdigest(), "detail_bytes": len(raw), **wp}
        log(f"{eid}: Mww {wp['mww']} ({wp['beachball_source']}), centroid {wp['centroid']}, plane {wp['plane']}")
    write_json(WPHASE, out)


# ------------------------------------------------------------------ runs

def run_dir(cfg: hindcast.HindcastConfig, variant: str, event_id: str) -> Path:
    return OUT / "hindcast" / f"{cfg.tag()}_ps_{variant}" / event_id


def cmd_run(cfg: hindcast.HindcastConfig, workers: int, variants: list[str]) -> None:
    wps = json.loads(WPHASE.read_text())["events"]
    grid = hindcast.load_grid(cfg.grid_path, cfg.coarsen)
    jobs = []
    for variant in variants:                       # the primary variant first
        for eid in EVENTS:
            rd = run_dir(cfg, variant, eid)
            if (rd / "metrics.json").exists():
                continue
            sfs, meta = forecast(eid, {"comcat_id": wps[eid]["comcat_id"], **wps[eid]}, variant)
            js, is_ = hindcast.source_box(sfs, grid, cfg.source_margin_deg)
            field = hindcast.box_uplift(sfs, grid, js, is_, False, False)
            meta.update({"eta0_max_m": float(field.max()), "eta0_min_m": float(field.min())})
            jobs.append((eid, rd, ((js.start, js.stop, is_.start, is_.stop), field), meta))
            log(f"{variant} {eid}: L {meta['length_km']:.0f} km, W {meta['width_km']:.0f} km, slip "
                f"{meta['slip_m']:.2f} m, uplift {meta['eta0_min_m']:.2f}..{meta['eta0_max_m']:.2f} m")
    if not jobs:
        return
    t0 = time.time()
    with m1._pool(cfg, workers) as pool:
        for eid, wall, n in pool.imap(m1._job_run, jobs):
            log(f"run {eid}: {n} steps, {wall:.0f} s")
    log(f"run: {len(jobs)} runs, {time.time() - t0:.0f} s wall")


# ------------------------------------------------------------------ scoring

def snr_ok(r: dict) -> bool:
    return bool(r.get("fwc_ratio") and r.get("obs_noise_m") and r.get("fwc_obs_peak_m")
                and r["fwc_obs_peak_m"] >= SNR_MIN * r["obs_noise_m"])


def stats(rows: list[dict]) -> dict:
    st = published.ratio_stats(rows, "fwc_ratio")
    keep = {k: st.get(k) for k in ("n", "n_events", "median_ratio", "bias_exp_mean_ln", "sigma_ln",
                                   "sigma_between_event", "sigma_within_event", "share_within_20pct",
                                   "share_within_50pct")}
    keep["median_obs_over_forecast"] = 1.0 / st["median_ratio"] if st.get("median_ratio") else None
    return keep


def cmd_score(cfg: hindcast.HindcastConfig) -> None:
    m1b = json.loads(M1B.read_text())
    b_rows = [r for r in m1b["lines"]["raw_usgs"]["rows"] if r["megathrust"]]
    heldout = {(r["event"], r["station"]) for r in b_rows}
    lines: dict[str, list[dict]] = {}
    for variant in VARIANTS:
        rows = []
        for eid in EVENTS:
            rd = run_dir(cfg, variant, eid)
            if (rd / "metrics.json").exists():
                rows += m1a.fw_rows(rd, set())
        lines[f"point_source_{variant}"] = rows
    lines["usgs_ffm"] = [r for eid in EVENTS for r in m1a.fw_rows(FFM_RUNS / cfg.tag() / eid, set())]
    # consistency: the FFM rows on M1b's held-out set reproduce m1b.json
    b_val = {(r["event"], r["station"]): r.get("fwc_ratio") for r in b_rows}
    f_val = {(r["event"], r["station"]): r.get("fwc_ratio") for r in lines["usgs_ffm"]}
    mism = sorted(f"{k[0]}:{k[1]}" for k, v in b_val.items()
                  if v is not None and (f_val.get(k) is None or abs(f_val[k] - v) > 1e-9))
    res = {"schema": "tsunamisim-v2-m1-pointsource/1", "tag": cfg.tag(),
           "what": "Point-source forecasts from the USGS W-phase solutions of M1b's 11 megathrust events (post hoc, "
                   "calibration only): M1's cleaned first-wave log-ratio, forecast / observed (median_ratio; "
                   "median_obs_over_forecast is its inverse, sigma is the same either way)",
           "forecast": __doc__.split("The forecast follows")[1].split("Stages:")[0].strip(),
           "check_ffm_reproduces_m1b": {"n": len(b_val), "mismatched": mism},
           "dart_sets": {"m1b_heldout": "M1b's DARTs (round 3's inversion DARTs left out), for comparison with M1b",
                         "all_usable": "every DART the hindcast metric marks usable (check (b) uses all DARTs)"},
           "lines": {}, "paired": {}, "per_event": {}}
    for name, rows in lines.items():
        for dset, sel in (("m1b_heldout", [r for r in rows if (r["event"], r["station"]) in heldout]),
                          ("all_usable", rows)):
            res["lines"].setdefault(name, {})[dset] = {"all_darts": stats(sel),
                                                       "snr_ge_10": stats([r for r in sel if snr_ok(r)])}
    # paired: the same (event, DART) pairs scored by every line
    for dset in ("m1b_heldout", "all_usable"):
        keys = None
        for rows in lines.values():
            k = {(r["event"], r["station"]) for r in rows if r.get("fwc_ratio")
                 and (dset == "all_usable" or (r["event"], r["station"]) in heldout)}
            keys = k if keys is None else keys & k
        res["paired"][dset] = {name: {"all_darts": stats([r for r in rows if (r["event"], r["station"]) in keys]),
                                      "snr_ge_10": stats([r for r in rows if (r["event"], r["station"]) in keys
                                                          and snr_ok(r)])}
                               for name, rows in lines.items()}
    for eid in EVENTS:
        ent = {}
        for name, rows in lines.items():
            rs = [r for r in rows if r["event"] == eid and r.get("fwc_ratio")]
            ent[name] = {"n": len(rs), "median_ratio": float(np.median([r["fwc_ratio"] for r in rs])) if rs else None}
        for variant in VARIANTS:
            rj = run_dir(cfg, variant, eid) / "run.json"
            if rj.exists():
                sm = json.loads(rj.read_text()).get("source", {})
                ent[f"source_{variant}"] = {k: sm.get(k) for k in ("mw", "length_km", "width_km", "width_cut",
                                                                   "slip_m", "strike", "dip", "rake", "centre",
                                                                   "centre_moved_km", "eta0_max_m", "eta0_min_m")}
        res["per_event"][eid] = ent
    write_json(OUT / "score.json", {**res, "rows": lines})
    write_json(RESULTS, res)
    for name, d in res["lines"].items():
        for dset, v in d.items():
            s = v["all_darts"]
            log(f"{name} {dset}: n {s['n']} ({s['n_events']} ev), median {s['median_ratio']}, sigma {s['sigma_ln']}, "
                f"between {s['sigma_between_event']}, within {s['sigma_within_event']}, "
                f"w20 {s['share_within_20pct']}")
    if mism:
        log(f"WARNING: {len(mism)} FFM rows differ from m1b.json: {mism[:5]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["wphase", "run", "score"])
    ap.add_argument("--dir", default="", help="wphase: the directory of downloaded ComCat event files")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--block-rows", type=int, default=8)
    args = ap.parse_args()
    cfg = hindcast.HindcastConfig(threads=args.threads, block_rows=args.block_rows)
    if args.cmd == "wphase":
        cmd_wphase(Path(args.dir))
    elif args.cmd == "run":
        cmd_run(cfg, args.workers, [v for v in args.variants.split(",") if v])
    elif args.cmd == "score":
        cmd_score(cfg)


if __name__ == "__main__":
    main()
