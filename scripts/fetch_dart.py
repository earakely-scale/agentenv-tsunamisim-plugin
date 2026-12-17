#!/usr/bin/env python3
"""Fetch NDBC DART bottom-pressure data for every V1 event and write the per-event DART files.

Sources (all public, NOAA):
  - NDBC historical yearly files   https://www.ndbc.noaa.gov/data/historical/dart/<st>t<YYYY>.txt.gz
  - NDBC monthly files (this year) https://www.ndbc.noaa.gov/data/dart/<Mon>/<st><m>YYYY.txt.gz (m = 1-9, a-c),
                                   or <st>.txt for the most recent month not yet compressed
  - NDBC realtime2 (last ~45 days) https://www.ndbc.noaa.gov/data/realtime2/<st>.dart (newest first)
  - Station name/owner/current position: https://www.ndbc.noaa.gov/station_history.php?station=<st>
  - Per-deployment positions:      https://www.ngdc.noaa.gov/hazard/dart/deployments/<st>/ (NCEI, embedded JSON)

For each event in data/v1/events.json, keep DARTs within 9,000 km of the epicentre (position of the deployment in
place at the origin; NDBC's current position when NCEI has not archived that deployment yet) that have data both
in [origin - 3 d, origin) and [origin, origin + 24 h]. Clean (fill 9999, duplicates, shifted duplicate blocks),
window, attach release times (release model in tsunamisim_core.dart) and write
  data/v1/events/<event_id>/dart/<station>.json
  data/v1/darts.json                (stations, positions, and per event: DARTs with data and trigger state)
  data/v1/manifest.d/dart.json      (manifest rows)
Raw downloads are cached under raw/dart/ (git-ignored); --refresh re-downloads.

Usage: python scripts/fetch_dart.py [--refresh] [--event EVENT_ID ...] [--offline]
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmllib
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsunamisim_core import dart as D

DATA = ROOT / "data" / "v1"
RAW = ROOT / "raw" / "dart"
UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
NDBC = "https://www.ndbc.noaa.gov"
HIST_INDEX = f"{NDBC}/data/historical/dart/"
HIST_FILE = f"{NDBC}/data/historical/dart/{{st}}t{{y}}.txt.gz"
MONTH_DIR = f"{NDBC}/data/dart/{{mon}}/"
RT2 = f"{NDBC}/data/realtime2/{{st}}.dart"
STATION_PAGE = f"{NDBC}/station_history.php?station={{st}}"
NCEI_DEP = "https://www.ngdc.noaa.gov/hazard/dart/deployments/{st}/"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_CHAR = "123456789abc"
WORKERS = 2  # at most 2 concurrent requests per host
_lock = threading.Lock()
LOG: list[str] = []


def log(msg: str) -> None:
    with _lock:
        LOG.append(msg)
        print(msg, flush=True)


def http_get(url: str, tries: int = 5, timeout: float = 90.0) -> bytes | None:
    """GET with retries and exponential backoff. Returns None on 404."""
    delay = 2.0
    last: Exception | None = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            time.sleep(0.25)
            return data
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404, 410):
                return None
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"GET failed after {tries} tries: {url}: {last}")


def cached(url: str, path: Path, refresh: bool, offline: bool) -> bytes | None:
    """Return cached bytes, downloading if needed. A 404 is cached as an empty '.404' marker."""
    miss = path.with_name(path.name + ".404")
    if not refresh:
        if path.exists():
            return path.read_bytes()
        if miss.exists():
            return None
    if offline:
        return None
    data = http_get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    if data is None:
        miss.write_text(url + "\n")
        return None
    path.write_bytes(data)
    return data


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# indexes and station metadata


def parse_hist_index(html: str) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for st, y in re.findall(r'href="(\d{5})t(\d{4})\.txt\.gz"', html):
        out.setdefault(st, set()).add(int(y))
    return out


def parse_month_index(html: str, year: int, month: int) -> dict[str, str]:
    """station -> file name for one monthly directory (compressed or current-month plain text)."""
    out: dict[str, str] = {}
    c = MONTH_CHAR[month - 1]
    for st in re.findall(rf'href="(\d{{5}}){c}{year}\.txt\.gz"', html):
        out[st] = f"{st}{c}{year}.txt.gz"
    for st in re.findall(r'href="(\d{5})\.txt"', html):
        out.setdefault(st, f"{st}.txt")
    return out


def parse_ndbc_station(html: str) -> dict:
    text = re.sub(r"<[^>]*>", " ", html)
    text = re.sub(r"&nbsp;|&#160;", " ", text)
    text = re.sub(r"\s+", " ", text)
    meta: dict = {}
    m = re.search(r"Station (\w{5})(?: \(LLNR [^)]*\))? - (.*?) Owned and maintained by (.*?) (\d+\.\d+) ([NS]) "
                  r"(\d+\.\d+) ([EW])", text)
    if m:
        # NDBC writes accented owner names as HTML entities (DIMAR: "Direcci&#243;n General Mar&#237;tima")
        meta["name"] = htmllib.unescape(m.group(2)).strip()
        meta["owner"] = htmllib.unescape(m.group(3)).strip()
        lat = float(m.group(4)) * (1 if m.group(5) == "N" else -1)
        lon = float(m.group(6)) * (1 if m.group(7) == "E" else -1)
        meta["current"] = {"lat": round(lat, 4), "lon": round(lon, 4), "source": "ndbc_station_page"}
    return meta


def parse_ncei_deployments(html: str) -> list[dict]:
    m = re.search(r"var data = (\{.*?\n\s*\});", html, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    deps = []
    for key, v in data.items():
        km = re.match(r"(\w{5})_(\d{8})to(\d{8})$", key)
        if not km:
            continue
        try:
            lat, lon = float(v["latitude"]), float(v["longitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if lon > 180:
            lon -= 360
        start = datetime.strptime(km.group(2), "%Y%m%d").replace(tzinfo=UTC).timestamp()
        end = datetime.strptime(km.group(3), "%Y%m%d").replace(tzinfo=UTC).timestamp() + 86400
        deps.append({"id": key, "start_utc": D.iso(start), "end_utc": D.iso(end), "lat": round(lat, 4),
                     "lon": round(lon, 4), "source": "ncei_deployment"})
    deps.sort(key=lambda d: d["start_utc"])
    return deps


def position_at(meta: dict, t: float) -> dict | None:
    for dep in meta.get("deployments", []):
        if D.epoch(dep["start_utc"]) <= t < D.epoch(dep["end_utc"]):
            return {"lat": dep["lat"], "lon": dep["lon"], "source": f"ncei_deployment:{dep['id']}"}
    cur = meta.get("current")
    if cur:
        last_end = max((D.epoch(d["end_utc"]) for d in meta.get("deployments", [])), default=None)
        note = "ndbc_current_position"
        if last_end is not None and t < last_end:
            note += " (no NCEI deployment covers this time)"
        return {"lat": cur["lat"], "lon": cur["lon"], "source": note}
    return None


# ---------------------------------------------------------------------------------------------------------------
# main


def files_for_window(st: str, w0: float, w1: float, hist: dict[str, set[int]],
                     monthly: dict[tuple[int, int], dict[str, str]]) -> list[tuple[str, str, Path]]:
    """[(kind, url, raw_path)] needed to cover [w0, w1] for one station."""
    out = []
    y0 = datetime.fromtimestamp(w0, tz=UTC).year
    y1 = datetime.fromtimestamp(w1, tz=UTC).year
    for y in range(y0, y1 + 1):
        if y in hist.get(st, set()):
            out.append(("historical", HIST_FILE.format(st=st, y=y), RAW / "historical" / f"{st}t{y}.txt.gz"))
            continue
        # this year: monthly files
        t = datetime(y, 1, 1, tzinfo=UTC).timestamp()
        for mo in range(1, 13):
            ms = datetime(y, mo, 1, tzinfo=UTC).timestamp()
            me = datetime(y + (mo == 12), mo % 12 + 1, 1, tzinfo=UTC).timestamp()
            if me <= w0 or ms > w1 or ms < t:
                continue
            fn = monthly.get((y, mo), {}).get(st)
            if fn:
                url = MONTH_DIR.format(mon=MONTHS[mo - 1]) + fn
                out.append(("monthly", url, RAW / "monthly" / f"{MONTHS[mo - 1]}{y}_{fn}"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--offline", action="store_true", help="use only cached raw files")
    ap.add_argument("--event", nargs="*")
    ap.add_argument("--latency", type=float, default=D.LATENCY_S)
    args = ap.parse_args()
    events = json.loads((DATA / "events.json").read_text())
    if args.event:
        events = [e for e in events if e["event_id"] in set(args.event)]
    now_utc = datetime.now(UTC)

    # 1. indexes
    hist_html = cached(HIST_INDEX, RAW / "index" / "historical.html", args.refresh, args.offline)
    hist = parse_hist_index(hist_html.decode("utf-8", "replace")) if hist_html else {}
    log(f"historical index: {len(hist)} stations")
    need_months: set[tuple[int, int]] = set()
    for ev in events:
        o = D.epoch(ev["origin_utc"])
        for t in (o - D.WINDOW_BEFORE_S, o + D.WINDOW_AFTER_S):
            dt = datetime.fromtimestamp(t, tz=UTC)
            need_months.add((dt.year, dt.month))
    hist_years = {y for ys in hist.values() for y in ys}
    monthly: dict[tuple[int, int], dict[str, str]] = {}
    for y, mo in sorted(need_months):
        if y in hist_years:
            continue
        html = cached(MONTH_DIR.format(mon=MONTHS[mo - 1]), RAW / "index" / f"monthly_{MONTHS[mo - 1]}{y}.html",
                      args.refresh, args.offline)
        monthly[(y, mo)] = parse_month_index(html.decode("utf-8", "replace"), y, mo) if html else {}
        log(f"monthly index {MONTHS[mo - 1]} {y}: {len(monthly[(y, mo)])} stations")

    # 2. candidate stations and metadata
    cands: set[str] = set()
    for ev in events:
        o = D.epoch(ev["origin_utc"])
        for st in set(hist) | {s for m in monthly.values() for s in m}:
            if files_for_window(st, o - D.WINDOW_BEFORE_S, o + D.WINDOW_AFTER_S, hist, monthly):
                cands.add(st)
    log(f"candidate stations with files for some event window: {len(cands)}")

    def get_meta(st: str) -> tuple[str, dict]:
        meta: dict = {"station": st}
        h = cached(STATION_PAGE.format(st=st), RAW / "meta" / f"ndbc_{st}.html", args.refresh, args.offline)
        if h:
            meta.update(parse_ndbc_station(h.decode("utf-8", "replace")))
        n = cached(NCEI_DEP.format(st=st), RAW / "meta" / f"ncei_{st}.html", args.refresh, args.offline)
        meta["deployments"] = parse_ncei_deployments(n.decode("utf-8", "replace")) if n else []
        return st, meta

    with ThreadPoolExecutor(WORKERS) as ex:
        metas = dict(ex.map(get_meta, sorted(cands)))
    nopos = [st for st, m in metas.items() if not m.get("current") and not m.get("deployments")]
    if nopos:
        log(f"GAP: no position for stations {nopos}")

    # 3. per event: distance filter, download, process
    stations_out: dict[str, dict] = {}
    events_out: dict[str, dict] = {}
    manifest: list[dict] = []
    for ev in events:
        eid, o = ev["event_id"], D.epoch(ev["origin_utc"])
        w0, w1 = o - D.WINDOW_BEFORE_S, o + D.WINDOW_AFTER_S
        evdir = DATA / "events" / eid / "dart"
        within = []
        for st in sorted(cands):
            files = files_for_window(st, w0, w1, hist, monthly)
            if not files:
                continue
            pos = position_at(metas.get(st, {}), o)
            if pos is None:
                continue
            dist = D.haversine_km(ev["lat"], ev["lon"], pos["lat"], pos["lon"])
            if dist <= D.RADIUS_KM:
                within.append((st, pos, dist, files))
        # realtime2 fills the tail of the window when it is past the newest monthly file
        newest_month_end = None
        if monthly:
            y, mo = max(k for k, v in monthly.items() if v)
            newest_month_end = datetime(y + (mo == 12), mo % 12 + 1, 1, tzinfo=UTC).timestamp()
        use_rt2 = newest_month_end is not None and w1 >= newest_month_end and \
            (now_utc.timestamp() - w0) < 44 * 86400

        def fetch_station(item, use_rt2=use_rt2):
            st, _pos, _dist, files = item
            got = []
            for kind, url, path in files:
                b = cached(url, path, args.refresh, args.offline)
                got.append((kind, url, path, b))
            if use_rt2:
                path = RAW / "realtime2" / f"{st}.dart"
                b = cached(RT2.format(st=st), path, args.refresh, args.offline)
                got.append(("realtime2", RT2.format(st=st), path, b))
            return item, got

        with ThreadPoolExecutor(WORKERS) as ex:
            results = list(ex.map(fetch_station, within))

        ev_darts, ev_skipped = [], []
        for (st, pos, dist, _), got in results:
            rows_all: list = []
            used_urls, raw_stats = [], []
            for kind, url, path, b in got:
                if b is None:
                    raw_stats.append({"kind": kind, "url": url, "status": "missing (404)"})
                    continue
                text = (__import__("gzip").decompress(b) if b[:2] == b"\x1f\x8b" else b).decode("ascii", "replace")
                rows, bad = D.parse_ndbc_text(text)
                clean, stats = D.clean_rows(rows)
                stats["malformed"] = bad
                if rows_all:
                    rows_all, added = D.merge_sources(rows_all, clean)
                    stats["added_by_merge"] = added
                else:
                    rows_all = clean
                used_urls.append(url)
                raw_stats.append({"kind": kind, "url": url, **stats})
            built = D.build_samples(rows_all, o, args.latency) if rows_all else None
            n_pre = sum(1 for s in built["samples"] if D.epoch(s[0]) < o) if built else 0
            n_post = sum(1 for s in built["samples"] if D.epoch(s[0]) >= o) if built else 0
            if not built or n_pre == 0 or n_post == 0:
                ev_skipped.append({"station": st, "distance_km": round(dist, 1),
                                   "reason": f"no data in window (pre-origin {n_pre}, post-origin {n_post} samples)",
                                   "sources": raw_stats})
                stale = evdir / f"{st}.json"
                if stale.exists():
                    stale.unlink()
                continue
            qual = D.quality({"samples": built["samples"]}, o)
            meta = metas.get(st, {})
            owner = meta.get("owner", "unknown")
            licence = ("Public domain (U.S. Government work; NOAA NDBC)" if owner == "National Data Buoy Center"
                       else f"Distributed openly by NOAA NDBC; station owned by {owner}; no separate licence stated")
            t_post = [D.epoch(s[0]) for s in built["samples"] if D.epoch(s[0]) >= o]
            t_pre = [D.epoch(s[0]) for s in built["samples"] if D.epoch(s[0]) < o]
            rec = {
                "station": st,
                "name": meta.get("name"),
                "owner": owner,
                "event_id": eid,
                "origin_utc": ev["origin_utc"],
                "lat": pos["lat"],
                "lon": pos["lon"],
                "position_source": pos["source"],
                "distance_km": round(dist, 1),
                "latency_s": args.latency,
                "trigger_utc": built["trigger_utc"],
                "trigger_basis": built["trigger_basis"],
                "event_mode_at_origin": built["event_mode_at_origin"],
                "episodes": built["episodes"],
                "retrieved_15s_blocks": built["retrieved_15s_blocks"],
                "retrieved_1min_blocks": built["retrieved_1min_blocks"],
                "window": [D.iso(w0), D.iso(w1)],
                "coverage": {"first_utc": built["samples"][0][0], "last_utc": built["samples"][-1][0],
                             "pre_origin_span_h": round((o - min(t_pre)) / 3600.0, 2),
                             "post_origin_span_h": round((max(t_post) - o) / 3600.0, 2),
                             **{f"n_mode_{k}": v for k, v in built["stats"]["counts_by_mode"].items()}},
                "quality": qual,
                "release_model": D.RELEASE_MODEL_TEXT,
                "columns": ["t_utc", "height_m", "mode_min", "release_utc"],
                "units": "height_m: water-column height above the bottom pressure recorder (m, NDBC estimate)",
                "source": "NOAA NDBC DART",
                "source_urls": used_urls,
                "licence": licence,
                "nc": False,
                "processing": {"files": raw_stats,
                               "same_time_other_mode_dropped": built["stats"]["same_time_other_mode_dropped"]},
                "samples": built["samples"],
            }
            evdir.mkdir(parents=True, exist_ok=True)
            out = evdir / f"{st}.json"
            body = json.dumps({k: v for k, v in rec.items() if k != "samples"}, indent=1)[:-2]
            body += ',\n "samples": [\n' + ",\n".join(json.dumps(s) for s in rec["samples"]) + "\n ]\n}\n"
            out.write_text(body)
            json.loads(out.read_text())  # self-check
            manifest.append({"path": str(out.relative_to(ROOT)), "sha256": sha256(out), "bytes": out.stat().st_size,
                             "source": "NOAA NDBC DART", "source_url": " ".join(used_urls), "licence": licence,
                             "nc": False})
            ev_darts.append({"station": st, "lat": pos["lat"], "lon": pos["lon"], "position_source": pos["source"],
                             "distance_km": round(dist, 1), "triggered": built["trigger_utc"] is not None,
                             "trigger_utc": built["trigger_utc"], "trigger_basis": built["trigger_basis"],
                             "event_mode_at_origin": built["event_mode_at_origin"],
                             "n_samples": len(built["samples"]), "counts_by_mode": built["stats"]["counts_by_mode"],
                             "quality_flags": qual["flags"],
                             "file": str(out.relative_to(ROOT))})
            s_out = stations_out.setdefault(st, {"station": st, "name": meta.get("name"), "owner": owner,
                                                 "current": meta.get("current"),
                                                 "deployments": meta.get("deployments", []), "events": []})
            s_out["events"].append(eid)
        # remove files for stations no longer kept
        if evdir.exists():
            keep = {d["station"] for d in ev_darts}
            for f in evdir.glob("*.json"):
                if f.stem not in keep:
                    f.unlink()
        ev_darts.sort(key=lambda d: d["distance_km"])
        events_out[eid] = {"origin_utc": ev["origin_utc"], "lat": ev["lat"], "lon": ev["lon"],
                           "radius_km": D.RADIUS_KM, "darts": ev_darts,
                           "within_radius_without_data": sorted(ev_skipped, key=lambda d: d["distance_km"])}
        trig = [f"{d['station']}@{d['trigger_utc'][11:19]}" for d in ev_darts if d["triggered"]]
        log(f"{eid}: {len(within)} DARTs within 9000 km with files, {len(ev_darts)} with data, "
            f"{len(trig)} triggered: {', '.join(trig)}")

    darts = {"version": "v1",
             "radius_km": D.RADIUS_KM, "latency_s": args.latency, "release_model": D.RELEASE_MODEL_TEXT,
             "sources": [HIST_INDEX, f"{NDBC}/data/dart/", f"{NDBC}/data/realtime2/",
                         "https://www.ngdc.noaa.gov/hazard/dart/deployments/"],
             "stations": [stations_out[k] for k in sorted(stations_out)], "events": events_out}
    if args.event:  # merge into an existing darts.json
        prev_path = DATA / "darts.json"
        if prev_path.exists():
            prev = json.loads(prev_path.read_text())
            prev["events"].update(events_out)
            st_map = {s["station"]: s for s in prev["stations"]}
            for s in stations_out.values():
                old = st_map.get(s["station"])
                if old:
                    s["events"] = sorted(set(old["events"]) | set(s["events"]))
                st_map[s["station"]] = s
            prev["stations"] = [st_map[k] for k in sorted(st_map)]
            darts = prev
    dp = DATA / "darts.json"
    dp.write_text(json.dumps(darts, indent=1) + "\n")
    # manifest: rebuild from every file on disk so partial runs stay consistent
    rows = [{"path": str(dp.relative_to(ROOT)), "sha256": sha256(dp), "bytes": dp.stat().st_size,
             "source": "NOAA NDBC DART (derived index) + NCEI DART deployments",
             "source_url": f"{HIST_INDEX} https://www.ngdc.noaa.gov/hazard/dart/deployments/",
             "licence": "Public domain (U.S. Government work; NOAA NDBC / NCEI)", "nc": False}]
    for f in sorted((DATA / "events").glob("*/dart/*.json")):
        rec = json.loads(f.read_text())
        rows.append({"path": str(f.relative_to(ROOT)), "sha256": sha256(f), "bytes": f.stat().st_size,
                     "source": "NOAA NDBC DART", "source_url": " ".join(rec.get("source_urls", [])),
                     "licence": rec.get("licence"), "nc": False})
    md = DATA / "manifest.d"
    md.mkdir(parents=True, exist_ok=True)
    (md / "dart.json").write_text(json.dumps(rows, indent=1) + "\n")
    (RAW / "fetch_log.txt").write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
