#!/usr/bin/env python3
"""Real-day pool for the Kuril-Kamchatka slice (docs/v2/realworld.md, section 1), built with V1's fetch code, and
the DARTs of the other zones (``--zone``; M3).

Stages (run in order; each is idempotent and caches raw downloads under raw/v2/realdays/, git-ignored):

  pool      choose the blocks of anchor days (tsunamisim_v2.realday.select_blocks) with the ComCat M >= 7 list
            pinned by scripts/v2_fit_magstream.py fetch -> data/v2/realdays/pool.json
  stations  the zone's DARTs (V1's 9,000 km rule from the nearest zone point, data in 2016-2025) and every V1 gauge
            (46 zone gauges and the 16 unscored extra gauges) -> data/v2/realdays/stations.json
  fetch     downloads: NDBC DART yearly files; per block, IOC SLSMF (one request per station) and NOAA CO-OPS
            (1-minute water level in 3-day chunks, 6-minute predictions); same URLs and file names as V1
  build     per block: outage masks, DART mode history, and the noise-model gate (AR(2) per station-day, Ljung-Box
            on held-out windows) -> raw/v2/realdays/blocks/<block>.npz, data/v2/realdays/manifest.json (every raw
            file's URL, bytes, sha256, licence, nc), data/v2/realdays/noise_gate.json

The V1 code paths reused: scripts/fetch_dart.py (index and station metadata parsers, positions, file selection,
http_get), tsunamisim_core.dart (parse, clean, merge, event-mode episodes, release model, tide fit) and
scripts/fetch_sealevel.py (URLs, file naming, http_get, raw parsing, sensor choice, gauge_series: the V1 gauge file
arrays raw and tide_agent for any origin). IOC SLSMF data are CC BY-NC 4.0 (nc: true), as in V1.

Other zones (``--zone japan_trench`` etc.): the blocks (pool.json) and the 62 gauges are the same for every zone;
only the DARTs depend on the zone. ``stations --zone Z`` takes Z's zone points from its basis (every unit source's
centre, so the 9,000 km is measured from the nearest unit source) and writes data/v2/realdays/stations_<Z>.json;
``fetch --zone Z --darts-only`` downloads the DART yearly files it needs (the gauge files are the pool's);
``build --zone Z --darts-only`` runs the DART part of the block build and the DART noise gate ->
raw/v2/realdays/blocks_<Z>/, data/v2/realdays/noise_gate_<Z>.json and manifest_<Z>.json (DART files only).

Usage: .venv/bin/python -I scripts/v2_fetch_realdays.py pool|stations|fetch|build [--blocks id,..] [--offline]
       [--zone Z] [--darts-only]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import functools
import gzip
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_dart as FD
import fetch_sealevel as FS

from tsunamisim_core import dart as D
from tsunamisim_v2 import realday as R

RAW = ROOT / "raw" / "v2" / "realdays"
OUT = ROOT / "data" / "v2" / "realdays"
MAG_SEARCH = ROOT / "raw" / "v2" / "magstream" / "search.geojson"
MAG_PINS = ROOT / "data" / "v2" / "magstream" / "events.json"
V1 = ROOT / "data" / "v1"

# V1's fetchers write under raw/dart and raw/sealevel; point them at this pool's cache instead.
FD.RAW = RAW / "dart"
FS.RAW = RAW / "sealevel"
FS.META = FS.RAW / "meta"

NDBC_LICENCE = "Public domain (U.S. Government work; NOAA NDBC)"
# Pacific DARTs only: WMO blocks 21 (NW Pacific), 32 (SE Pacific), 43 (E Pacific), 46 (NE Pacific), 51 (central
# Pacific), 52 (W Pacific), 54-56 (SW Pacific). The V2 solver domain is the Pacific (docs/v2/solver.md); the Indian
# Ocean (23) and Atlantic/Gulf (41, 42, 44) stations within 9,000 km great-circle get no signal from it.
PACIFIC_WMO_BLOCKS = ("21", "32", "43", "46", "51", "52", "54", "55", "56")


KURIL = "kuril_kamchatka"


def zone_name(args) -> str:
    return getattr(args, "zone", None) or KURIL


def stations_path(zone: str = KURIL) -> Path:
    """The zone's stations file: Kuril-Kamchatka's is stations.json, every other zone's stations_<zone>.json."""
    return OUT / ("stations.json" if zone == KURIL else f"stations_{zone}.json")


def out_name(stem: str, zone: str = KURIL) -> Path:
    return OUT / (f"{stem}.json" if zone == KURIL else f"{stem}_{zone}.json")


def blocks_dir(zone: str = KURIL) -> Path:
    return RAW / ("blocks" if zone == KURIL else f"blocks_{zone}")


def zone_points(zone: str) -> list[tuple[float, float]]:
    """Kuril-Kamchatka: the six points along its trench (realday.ZONE_POINTS). Any other zone: the centre of every
    unit source of its basis (the basis its prior parameter file names), so a DART's distance is to the nearest unit
    source."""
    if zone == KURIL:
        return [tuple(p) for p in R.ZONE_POINTS]
    from tsunamisim_v2 import faults, prior
    b = prior.load_params(zone).get("basis")
    basis = faults.load_basis(Path(b).stem if b else zone)
    return [(float(u.lat), float(u.lon)) for u in basis.sources]


def zone_distance_km(points: list[tuple[float, float]], lat: float, lon: float) -> float:
    return min(R.haversine_km(a, b, lat, lon) for a, b in points)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iso(t: float) -> str:
    return datetime.fromtimestamp(round(t), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_pool() -> list[dict]:
    return json.loads((OUT / "pool.json").read_text())["blocks"]


def block_start(b: dict) -> float:
    return D.epoch(b["start_utc"])


# ---------------------------------------------------------------------------------------------------------- pool

def cmd_pool(args) -> None:
    pins = json.loads(MAG_PINS.read_text())
    feats = json.loads(MAG_SEARCH.read_text())["features"]
    qt = [f["properties"]["time"] / 1000.0 for f in feats if (f["properties"]["mag"] or 0) >= R.EXCLUDE_MW]
    blocks = R.select_blocks(qt)
    write_json(OUT / "pool.json", {
        "zone": R.ZONE_ID, "seed": R.POOL_SEED, "n_blocks": len(blocks), "block_days": R.BLOCK_DAYS,
        "n_days": len(blocks) * R.BLOCK_DAYS, "years": [R.POOL_FIRST_YEAR, R.POOL_LAST_YEAR],
        "rule": R.select_blocks.__doc__.strip(),
        "exclusion": {"min_mw": R.EXCLUDE_MW, "span_days": list(R.SPAN_ALL), "n_quakes": len(qt),
                      "quake_times_utc": [D.iso(t) for t in sorted(qt)],
                      "source": pins["search_url"], "source_sha256": hashlib.sha256(MAG_SEARCH.read_bytes())
                      .hexdigest()},
        "spans_days": {"ioc": list(R.SPAN_IOC), "coops": list(R.SPAN_COOPS), "coops_pred": list(R.SPAN_COOPS_PRED),
                       "dart": list(R.SPAN_DART)},
        "blocks": blocks})
    print(f"[realdays] {len(blocks)} blocks, {len(blocks) * R.BLOCK_DAYS} days")


# ---------------------------------------------------------------------------------------------------------- stations

def _gauges() -> list[dict]:
    zones = json.loads((V1 / "zones.json").read_text())
    extras = json.loads((V1 / "gauges_extra.json").read_text())
    out = [{"gauge_id": z["gauges"][0], "zone_id": z["zone_id"], "scored": True, "lat": z["lat"], "lon": z["lon"]}
           for z in zones]
    out += [{"gauge_id": x["gauge_id"], "zone_id": None, "scored": False, "lat": x["lat"], "lon": x["lon"]}
            for x in extras]
    for g in out:
        src = g["gauge_id"].split(":")[0]
        g["source"] = src
        g["licence"] = FS.IOC_LICENCE if src == "ioc" else FS.COOPS_LICENCE
        g["nc"] = src == "ioc"
    return out


def cmd_stations(args) -> None:
    FS.META.mkdir(parents=True, exist_ok=True)
    for name, url in (("ioc_stationlist.json", FS.IOC_LIST), ("coops_stations.json", FS.COOPS_MD)):
        p = FS.META / name
        if not p.exists() and not args.offline:
            p.write_bytes(FS.http_get(url))
    hist_html = FD.cached(FD.HIST_INDEX, FD.RAW / "index" / "historical.html", False, args.offline)
    hist = FD.parse_hist_index(hist_html.decode("utf-8", "replace")) if hist_html else {}
    years = set(range(R.POOL_FIRST_YEAR, R.POOL_LAST_YEAR + 1))
    cands = sorted(st for st, ys in hist.items() if ys & years and st[:2] in PACIFIC_WMO_BLOCKS)

    def meta(st):
        m = {"station": st}
        h = FD.cached(FD.STATION_PAGE.format(st=st), FD.RAW / "meta" / f"ndbc_{st}.html", False, args.offline)
        if h:
            m.update(FD.parse_ndbc_station(h.decode("utf-8", "replace")))
        n = FD.cached(FD.NCEI_DEP.format(st=st), FD.RAW / "meta" / f"ncei_{st}.html", False, args.offline)
        m["deployments"] = FD.parse_ncei_deployments(n.decode("utf-8", "replace")) if n else []
        return m

    with cf.ThreadPoolExecutor(FD.WORKERS) as ex:
        metas = list(ex.map(meta, cands))
    zone = zone_name(args)
    points = zone_points(zone)
    darts = []
    for m in metas:
        pos = [(d["lat"], d["lon"]) for d in m.get("deployments", [])
               if D.epoch(d["end_utc"]) > R.day_epoch(R.POOL_FIRST_YEAR, 1, 1)
               and D.epoch(d["start_utc"]) < R.day_epoch(R.POOL_LAST_YEAR + 1, 1, 1)]
        if m.get("current"):
            pos.append((m["current"]["lat"], m["current"]["lon"]))
        if not pos:
            continue
        dmin = min(zone_distance_km(points, a, b) for a, b in pos)
        if dmin > R.DART_RADIUS_KM:
            continue
        owner = m.get("owner", "unknown")
        lic = NDBC_LICENCE if owner == "National Data Buoy Center" else \
            f"Distributed openly by NOAA NDBC; station owned by {owner}; no separate licence stated"
        darts.append({"station": m["station"], "name": m.get("name"), "owner": owner, "zone_distance_km":
                      round(dmin, 1), "years": sorted(y for y in hist[m["station"]] if y in years),
                      "current": m.get("current"), "deployments": m.get("deployments", []), "licence": lic,
                      "nc": False})
    doc = {"zone": R.ZONE_ID if zone == KURIL else zone, "dart_radius_km": R.DART_RADIUS_KM,
           "dart_rule": "a Pacific NDBC DART (WMO block in PACIFIC_WMO_BLOCKS) with a historical yearly file in "
                        "2016-2025 and a deployment (or NDBC current) position within 9,000 km of the nearest zone "
                        "point",
           "pacific_wmo_blocks": list(PACIFIC_WMO_BLOCKS),
           "darts": darts, "gauges": _gauges()}
    if zone == KURIL:
        doc["zone_points"] = [list(p) for p in R.ZONE_POINTS]
    else:
        doc["zone_points_rule"] = ("every unit source's centre of the zone's basis (data/v2/prior/" + zone +
                                   ".json names it): the distance is to the nearest unit source")
        doc["zone_points_n"] = len(points)
        doc["candidates"] = len(cands)
    write_json(stations_path(zone), doc)
    print(f"[realdays] {zone}: {len(darts)} DARTs, {len(_gauges())} gauges -> {stations_path(zone)}")


# ---------------------------------------------------------------------------------------------------------- fetch

def _ioc_file(block: dict, code: str) -> tuple[str, Path]:
    s = block_start(block)
    t0, t1 = s + R.SPAN_IOC[0] * R.DAY_S, s + R.SPAN_IOC[1] * R.DAY_S
    fa = datetime.fromtimestamp(t0, UTC).strftime("%Y-%m-%dT%H:%M")
    fb = datetime.fromtimestamp(t1, UTC).strftime("%Y-%m-%dT%H:%M")
    url = f"{FS.IOC_API}?query=data&code={code}&timestart={fa}&timestop={fb}&format=json"
    return url, FS.RAW / block["block_id"] / f"ioc_{code}_{int(t0)}.json.gz"


def _coops_files(block: dict, station: str) -> list[tuple[str, Path, str]]:
    s = block_start(block)
    out = []
    t0, t1 = s + R.SPAN_COOPS[0] * R.DAY_S, s + R.SPAN_COOPS[1] * R.DAY_S
    for a, b in FS._chunks(t0, t1, 3):
        out.append((FS._coops_url("one_minute_water_level", station, a, b),
                    FS.RAW / block["block_id"] / f"coops_{station}_1min_{int(a)}.json.gz", "1min"))
    p0, p1 = s + R.SPAN_COOPS_PRED[0] * R.DAY_S, s + R.SPAN_COOPS_PRED[1] * R.DAY_S
    out.append((FS._coops_url("predictions", station, p0, p1, "6"),
                FS.RAW / block["block_id"] / f"coops_{station}_pred6_{int(s)}.json.gz", "pred6"))
    return out


def _coops_6min(block: dict, station: str) -> tuple[str, Path]:
    s = block_start(block)
    t0, t1 = s + R.SPAN_COOPS[0] * R.DAY_S, s + R.SPAN_COOPS[1] * R.DAY_S
    return (FS._coops_url("water_level", station, t0, t1),
            FS.RAW / block["block_id"] / f"coops_{station}_6min_{int(t0)}.json.gz")


def fetch_gauge(block: dict, gauge_id: str) -> str:
    src, sid = gauge_id.split(":", 1)
    if src == "ioc":
        url, p = _ioc_file(block, sid)
        if not p.exists():
            FS.gz_write(p, FS.http_get(url))
        return f"{block['block_id']} {gauge_id}"
    missing = False
    for url, p, kind in _coops_files(block, sid):
        if not p.exists():
            FS.gz_write(p, FS.http_get(url))
        if kind == "1min" and "data" not in FS.gz_read_json(p):
            missing = True
    if missing:
        url, p = _coops_6min(block, sid)
        if not p.exists():
            FS.gz_write(p, FS.http_get(url))
    return f"{block['block_id']} {gauge_id}{' (+6min)' if missing else ''}"


def dart_files(st: str, years: list[int]) -> list[tuple[str, Path]]:
    return [(FD.HIST_FILE.format(st=st, y=y), FD.RAW / "historical" / f"{st}t{y}.txt.gz") for y in years]


def cmd_fetch(args) -> None:
    blocks = _selected_blocks(args)
    st = json.loads(stations_path(zone_name(args)).read_text())
    if not args.gauges_only:
        jobs = []
        for d in st["darts"]:
            need = sorted({datetime.fromtimestamp(block_start(b) + k * R.DAY_S, UTC).year
                           for b in blocks for k in (R.SPAN_DART[0], R.SPAN_DART[1])} & set(d["years"]))
            jobs += dart_files(d["station"], need)
        with cf.ThreadPoolExecutor(FD.WORKERS) as ex:
            list(ex.map(lambda j: FD.cached(j[0], j[1], False, args.offline), jobs))
        print(f"[realdays] DART files: {len(jobs)}", flush=True)
    if args.darts_only:
        return
    gauges = [g["gauge_id"] for g in st["gauges"]]
    pools = {"coops": cf.ThreadPoolExecutor(max_workers=2), "ioc": cf.ThreadPoolExecutor(max_workers=2)}
    futs = [pools[g.split(":")[0]].submit(fetch_gauge, b, g) for b in blocks for g in gauges]
    for i, f in enumerate(cf.as_completed(futs)):
        try:
            msg = f.result()
        except Exception as exc:  # noqa: BLE001 - gaps are reported, never filled
            msg = f"ERROR {exc}"
        if i % 50 == 0 or msg.startswith("ERROR"):
            print(f"[{i + 1}/{len(futs)}] {msg}", flush=True)
    for p in pools.values():
        p.shutdown()


def _selected_blocks(args) -> list[dict]:
    blocks = load_pool()
    if getattr(args, "blocks", None):
        want = set(args.blocks.split(","))
        blocks = [b for b in blocks if b["block_id"] in want]
    if getattr(args, "first", None):
        blocks = blocks[:args.first]
    return blocks


# ---------------------------------------------------------------------------------------------------------- access
# These functions are the pool's read interface (also for scripts/v2_generate_season.py).

@functools.lru_cache(maxsize=4096)
def _gz_json_cached(path: str):
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _install_caches() -> None:
    """V1's gauge builder re-reads every raw file for each origin; memoise the JSON parse (read-only use)."""
    FS.gz_read_json = lambda p: _gz_json_cached(str(p))


_TABS: tuple | None = None


def station_tables() -> tuple[dict, dict]:
    global _TABS
    if _TABS is None:
        _TABS = (FS.ioc_station_table(), FS.coops_station_table())
    return _TABS


def gauge_record(block: dict, gauge_id: str, origin: float) -> dict | None:
    """V1's gauge-file arrays (raw, tide_agent on the grid origin - 24 h .. origin + 36 h) for a real day, by V1's own
    builder (fetch_sealevel.gauge_series) on this block's downloads. None when the gauge has no data."""
    ioc_tab, coops_tab = station_tables()
    ev = {"event_id": block["block_id"], "origin_utc": iso(origin)}
    return FS.gauge_series(ev, gauge_id, ioc_tab, coops_tab)


@functools.lru_cache(maxsize=512)
def _dart_rows_year(st: str, year: int) -> tuple:
    p = FD.RAW / "historical" / f"{st}t{year}.txt.gz"
    if not p.exists():
        return ()
    rows, _bad = D.read_ndbc_file(p)
    clean, _stats = D.clean_rows(rows)
    return tuple(clean)


def dart_rows(st: str, t0: float, t1: float) -> list[tuple[float, int, float]]:
    """Cleaned NDBC rows (t, T, height) of one DART in [t0, t1] (V1's parser and cleaner, yearly files merged)."""
    y0 = datetime.fromtimestamp(t0, UTC).year
    y1 = datetime.fromtimestamp(t1, UTC).year
    rows: list = []
    for y in range(y0, y1 + 1):
        r = [x for x in _dart_rows_year(st, y) if t0 <= x[0] <= t1]
        rows = D.merge_sources(rows, r)[0] if rows else r
    return rows


# ---------------------------------------------------------------------------------------------------------- build

GATE = {
    "gauge": {"fit": "pre-origin 24 h (origin - 24 h .. origin), residual raw - tide_agent (V1's agent tide)",
              "held_out": "four 6-h windows origin + 6k h .. origin + 6(k+1) h, k = 0..3", "lags": 20,
              "min_coverage": 0.9},
    "dart15": {"fit": "pre-origin 3 days of standard 15-min samples, residual height - V1's DART tide fit "
                      "(tsunamisim_core.dart.tide_fit on the same 3 days)",
               "held_out": "origin .. origin + 24 h (96 samples)", "lags": 10, "min_coverage": 0.9},
    "origin": "anchor day 12:00 UTC", "alpha": 0.05, "pass_if": "rejection rate at alpha <= 0.10 per station type",
}


def _gate_gauge(block: dict, gid: str, origin: float) -> dict | None:
    rec = gauge_record(block, gid, origin)
    if rec is None:
        return None
    g = rec["_grid"]
    r = np.asarray(rec["raw"], float) - np.asarray(rec["tide_agent"], float)
    dt = float(rec["dt_s"])
    out = {"dt_s": dt, "coverage_day": float(np.isfinite(rec["raw"][(g >= origin - 12 * 3600)
                                                                    & (g < origin + 12 * 3600)]).mean())}
    if dt != 60.0:
        out["skip"] = f"dt_s {dt:g}"
        return out
    fit = r[(g >= origin - R.DAY_S) & (g < origin)]
    if np.isfinite(fit).mean() < GATE["gauge"]["min_coverage"]:
        out["skip"] = "fit window coverage"
        return out
    m = R.fit_ar(fit, 2)
    out["ar2"] = {"phi": m["phi"], "sigma": m["sigma"], "n": m["n"]}
    tests, cover = [], []
    for k in range(4):
        w = (g >= origin + 6 * k * 3600) & (g < origin + 6 * (k + 1) * 3600)
        x = r[w]
        if np.isfinite(x).mean() < GATE["gauge"]["min_coverage"]:
            tests.append(None)
            cover.append(None)
            continue
        e = R.innovations(np.concatenate([fit[-2:], x]), m)[2:]
        _q, p = R.ljung_box(e, GATE["gauge"]["lags"], 2)
        tests.append(None if not math.isfinite(p) else round(p, 6))
        cover.append(_pi90(e, m["sigma"]))
    out["lb_p"] = tests
    out["pi90"] = cover
    return out


def _pi90(e: np.ndarray, sigma: float) -> float | None:
    """Share of held-out one-step innovations inside the AR model's central 90% interval (+-1.645 sigma)."""
    f = e[np.isfinite(e)]
    return round(float(np.mean(np.abs(f) <= 1.6448536 * sigma)), 4) if f.size else None


def _gate_dart(rows: list, origin: float) -> dict | None:
    std = [(t, h) for t, tt, h in rows if tt == 1 and origin - 3 * R.DAY_S <= t < origin + R.DAY_S]
    if not std:
        return None
    t = np.array([x[0] for x in std])
    h = np.array([x[1] for x in std])
    grid = origin - 3 * R.DAY_S + 900.0 * np.arange(4 * 96)
    hv = np.full(grid.size, np.nan)
    idx = np.round((t - grid[0]) / 900.0).astype(int)
    ok = (idx >= 0) & (idx < grid.size) & (np.abs(t - (grid[0] + 900.0 * idx)) < 1.0)
    hv[idx[ok]] = h[ok]
    pre = grid < origin
    out = {"coverage_day": float(np.isfinite(hv[~pre]).mean())}
    if np.isfinite(hv[pre]).mean() < GATE["dart15"]["min_coverage"] or \
            np.isfinite(hv[~pre]).mean() < GATE["dart15"]["min_coverage"]:
        out["skip"] = "coverage"
        return out
    spk = D.spike_mask(np.where(np.isfinite(hv), hv, np.nanmedian(hv)))
    hv[spk] = np.nan
    fin = np.isfinite(hv) & pre
    predict, method = D.tide_fit(grid[fin], hv[fin], np.full(fin.sum(), 15.0))
    r = hv - predict(grid)
    m = R.fit_ar(r[pre], 2)
    e = R.innovations(r, m)[pre.sum():]
    _q, p = R.ljung_box(e, GATE["dart15"]["lags"], 2)
    out.update({"ar2": {"phi": m["phi"], "sigma": m["sigma"], "n": m["n"]}, "tide": method,
                "lb_p": [None if not math.isfinite(p) else round(p, 6)], "pi90": [_pi90(e, m["sigma"])]})
    return out


def build_block(block: dict, st: dict, darts_only: bool = False, out_dir: Path | None = None) -> dict:
    _install_caches()
    s = block_start(block)
    res = {"block_id": block["block_id"], "gauges": {}, "darts": {}}
    arrays = {}
    # gauges: per anchor day, V1's arrays at origin = day 12:00 UTC; mask = finite raw on that grid
    for g in ([] if darts_only else st["gauges"]):
        gid = g["gauge_id"]
        days = []
        for k, day in enumerate(block["days"]):
            origin = s + k * R.DAY_S + 12 * 3600.0
            out = _gate_gauge(block, gid, origin)
            days.append(out)
            if out is not None:
                rec = gauge_record(block, gid, origin)
                arrays[f"gauge/{gid}/{day}"] = np.packbits(np.isfinite(np.asarray(rec["raw"], float)))
        res["gauges"][gid] = days
    # DARTs: rows over the block's data span; mode history; per anchor day the 15-min noise gate
    t0, t1 = s + R.SPAN_DART[0] * R.DAY_S, s + R.SPAN_DART[1] * R.DAY_S
    for d in st["darts"]:
        rows = dart_rows(d["station"], t0 - 6 * 3600, t1 + 6 * 3600)
        if not rows:
            continue
        eps, blocks15, blocks1 = D.event_mode_episodes(rows)
        span = [r for r in rows if t0 <= r[0] <= t1]
        std_t = np.array([r[0] for r in span if r[1] == 1])
        grid = t0 + 900.0 * np.arange(int((t1 - t0) / 900.0) + 1)
        have = np.isin(np.round(grid).astype(np.int64), np.round(std_t).astype(np.int64)) if std_t.size else \
            np.zeros(grid.size, bool)
        arrays[f"dart/{d['station']}"] = np.packbits(have)
        days = []
        for k in range(R.BLOCK_DAYS):
            days.append(_gate_dart(span, s + k * R.DAY_S + 12 * 3600.0))
        res["darts"][d["station"]] = {
            "n_rows": {m: sum(1 for r in span if r[1] == m) for m in (1, 2, 3)},
            "coverage_15min": round(float(have.mean()), 4),
            "event_mode": [{"start_utc": iso(e["start"]), "end_utc": iso(e["end"]), "trigger_utc": iso(e["trigger"]),
                            "basis": e["basis"]} for e in eps if e["end"] >= t0 and e["start"] <= t1],
            "retrieved_15s_blocks": [[iso(a), iso(b)] for a, b in blocks15 if b >= t0 and a <= t1],
            "retrieved_1min_blocks": [[iso(a), iso(b)] for a, b in blocks1 if b >= t0 and a <= t1],
            "days": days}
    p = (out_dir or RAW / "blocks") / f"{block['block_id']}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: arrays[k] for k in sorted(arrays)})
    res["masks_npz"] = {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)}
    return res


def _raw_manifest(blocks: list[dict], st: dict, darts_only: bool = False) -> list[dict]:
    rows = []
    for b in ([] if darts_only else blocks):
        bdir = FS.RAW / b["block_id"]
        for p in sorted(bdir.glob("*.json.gz")):
            name = p.name
            if name.startswith("ioc_"):
                code = name[4:].rsplit("_", 1)[0]
                url = _ioc_file(b, code)[0]
                src, lic, nc = "IOC SLSMF", FS.IOC_LICENCE, True
            else:
                sid = name.split("_")[1]
                url = next((u for u, q, _ in _coops_files(b, sid) if q == p), None) or _coops_6min(b, sid)[0]
                src, lic, nc = "NOAA CO-OPS", FS.COOPS_LICENCE, False
            rows.append({"path": str(p.relative_to(ROOT)), "url": url, "bytes": p.stat().st_size,
                         "sha256": sha256_file(p), "source": src, "licence": lic, "nc": nc,
                         "stored": "gzip of the response body"})
    lic = {d["station"]: d["licence"] for d in st["darts"]}
    for p in sorted((FD.RAW / "historical").glob("*.txt.gz")):
        stn, y = p.name[:5], int(p.name[6:10])
        if stn not in lic:
            continue
        rows.append({"path": str(p.relative_to(ROOT)), "url": FD.HIST_FILE.format(st=stn, y=y),
                     "bytes": p.stat().st_size, "sha256": sha256_file(p), "source": "NOAA NDBC DART",
                     "licence": lic[stn], "nc": False, "stored": "response body"})
    return rows


def summarise_gate(results: list[dict]) -> dict:
    out = {}
    for kind, key in (("gauge", "gauges"), ("dart15", "darts")):
        ps, by_station, cov = [], {}, []
        n_days = n_skip = 0
        for r in results:
            for sid, v in r[key].items():
                days = v if kind == "gauge" else v["days"]
                for d in days:
                    if d is None:
                        continue
                    n_days += 1
                    if "skip" in d:
                        n_skip += 1
                        continue
                    for p in d.get("lb_p", []):
                        if p is not None:
                            ps.append(p)
                            by_station.setdefault(sid, []).append(p)
                    cov += [c for c in d.get("pi90", []) if c is not None]
        ps = np.array(ps)
        rate = float((ps < GATE["alpha"]).mean()) if ps.size else float("nan")
        out[kind] = {"station_days": n_days, "skipped": n_skip, "windows": int(ps.size),
                     "reject_rate": round(rate, 4), "median_p": float(np.median(ps)) if ps.size else None,
                     "pass": bool(ps.size and rate <= 0.10),
                     "info_one_step_90pct_interval_coverage": round(float(np.mean(cov)), 4) if cov else None,
                     "worst_stations": sorted(((round(float((np.array(v) < 0.05).mean()), 3), k)
                                               for k, v in by_station.items()), reverse=True)[:5],
                     "best_stations": sorted(((round(float((np.array(v) < 0.05).mean()), 3), k)
                                              for k, v in by_station.items()))[:5]}
    return out


def _build_cached(b: dict, zone: str = KURIL, darts_only: bool = False) -> dict:
    st = json.loads(stations_path(zone).read_text())
    r = build_block(b, st, darts_only=darts_only, out_dir=blocks_dir(zone))
    (blocks_dir(zone) / f"{b['block_id']}.json").write_text(json.dumps(r, sort_keys=True) + "\n")
    return r


def cmd_build(args) -> None:
    blocks = _selected_blocks(args)
    zone = zone_name(args)
    darts_only = bool(args.darts_only)
    if zone != KURIL and not darts_only:
        raise SystemExit("build --zone: only --darts-only (the gauges and blocks are the pool's, built with the "
                         "Kuril-Kamchatka stations)")
    st = json.loads(stations_path(zone).read_text())
    bdir = blocks_dir(zone)
    todo = [b for b in blocks if args.rebuild or not (bdir / f"{b['block_id']}.json").exists()]
    # blocks are independent (each writes its own files), so they are built in parallel processes
    job = functools.partial(_build_cached, zone=zone, darts_only=darts_only)
    with cf.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for i, r in enumerate(ex.map(job, todo)):
            print(f"[realdays] built {r['block_id']} ({i + 1}/{len(todo)})", flush=True)
    results = [json.loads((bdir / f"{b['block_id']}.json").read_text()) for b in blocks]
    if args.blocks or args.first:
        if args.write_partial:
            write_outputs(blocks, results, st, partial=True, zone=zone, darts_only=darts_only)
        else:
            print(json.dumps(summarise_gate(results), indent=1))
        return
    write_outputs(blocks, results, st, zone=zone, darts_only=darts_only)


def write_outputs(blocks: list[dict], results: list[dict], st: dict, partial: bool = False, zone: str = KURIL,
                  darts_only: bool = False) -> None:
    """noise_gate.json and manifest.json for the given built blocks (the whole pool unless ``partial``); for another
    zone (DARTs only), noise_gate_<zone>.json and manifest_<zone>.json."""
    gate = summarise_gate(results)
    if darts_only:
        gate.pop("gauge", None)
    head = {"partial": {"n_blocks_built": len(blocks), "n_blocks_pool": len(load_pool()),
                        "note": "interim: the blocks whose downloads had completed; a full build rewrites this"}} \
        if partial else {}
    extra = {"zone": zone, "gauges": "the pool's (data/v2/realdays/noise_gate.json): the same 62 gauges and blocks "
                                     "for every zone"} if darts_only else {}
    write_json(out_name("noise_gate", zone), dict(head, definition=GATE, result=gate, **extra,
                                                  blocks={r["block_id"]: r["masks_npz"] for r in results}))
    cov = {}
    for r in results:
        for gid, days in r["gauges"].items():
            cov.setdefault(gid, []).extend(d["coverage_day"] if d else 0.0 for d in days)
        for sid, v in r["darts"].items():
            cov.setdefault(f"dart:{sid}", []).append(v["coverage_15min"])
    rows = _raw_manifest(blocks, st, darts_only)
    sources = {}
    for r in rows:
        sources.setdefault(r["source"], {"licence": set(), "nc": r["nc"], "stored": r["stored"]})["licence"].add(
            r["licence"])
    sources = {k: dict(v, licence=sorted(v["licence"])) for k, v in sorted(sources.items())}
    note = ("raw downloads of the real-day pool (git-ignored under raw/v2/realdays/); IOC SLSMF files are CC BY-NC "
            "4.0 (nc: true). Masks: raw/v2/realdays/blocks/<block>.npz (packed bits). DART licences per station: "
            "data/v2/realdays/stations.json.")
    if darts_only:
        note = (f"zone {zone}: the NDBC DART yearly files of its stations (git-ignored under "
                f"raw/v2/realdays/dart/historical/). The gauge files are the pool's, listed in "
                f"data/v2/realdays/manifest.json. Masks: {blocks_dir(zone).relative_to(ROOT)}/<block>.npz. DART "
                f"licences per station: {stations_path(zone).relative_to(ROOT)}.")
    header = dict(head, note=note, sources=sources, coverage_mean={k: round(float(np.mean(v)), 3) for k, v in sorted(cov.items())},
                  columns=["source", "path", "url", "bytes", "sha256"])
    text = json.dumps(header, indent=1, sort_keys=True)[:-2]
    lines = [json.dumps([r["source"], r["path"], r["url"], r["bytes"], r["sha256"]]) for r in rows]
    text += ',\n "files": [\n  ' + ",\n  ".join(lines) + "\n ]\n}\n"
    out_name("manifest", zone).write_text(text)
    print(json.dumps(gate, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["pool", "stations", "fetch", "build"])
    ap.add_argument("--blocks", default="")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--darts-only", action="store_true")
    ap.add_argument("--gauges-only", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--write-partial", action="store_true", help="with --blocks: write the outputs for those blocks")
    ap.add_argument("--zone", default=KURIL, help="the zone (a prior parameter file's name, e.g. japan_trench) whose "
                                                  "DARTs to list, fetch or gate")
    args = ap.parse_args()
    {"pool": cmd_pool, "stations": cmd_stations, "fetch": cmd_fetch, "build": cmd_build}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
