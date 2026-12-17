#!/usr/bin/env python3
"""Fetch every released ComCat solution for each V1 event and write comcat_versions.json.

For each event in data/v1/events.json this downloads
  https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=<comcat_id>&format=geojson&includesuperseded=true
into raw/events/comcat/<event_id>.geojson (cached; --refresh to re-download), then extracts every origin,
moment-tensor and finite-fault product version (all sources) into
data/v1/events/<event_id>/comcat_versions.json (contract section 3), oldest first.

release_utc is the product's ComCat updateTime, rounded UP to the whole second (it is an upper bound on when the
solution was public). Products from source "pt" (PTWC's own solutions) are kept but marked "withheld": true, because
the agent plays PTWC and the design withholds PTWC's internal origins. Deleted products (status DELETE) are skipped.

Usage: python scripts/fetch_comcat.py [--refresh] [--event EVENT_ID ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v1"
RAW = ROOT / "raw" / "events" / "comcat"
UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
URL = "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={cid}&format=geojson&includesuperseded=true"
PRODUCT_TYPES = ("origin", "moment-tensor", "finite-fault")
WITHHELD_SOURCES = {"pt"}
LICENCE = "Public domain (USGS)"


def http_get(url: str, tries: int = 5, timeout: float = 120.0) -> bytes:
    """GET with retries and exponential backoff."""
    delay = 2.0
    last: Exception | None = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 404):
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"GET failed after {tries} tries: {url}: {last}")


def iso_ceil_ms(ms: float) -> str:
    """Epoch milliseconds -> ISO-8601 UTC, rounded up to the whole second."""
    sec = math.ceil(float(ms) / 1000.0)
    return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_from_eventtime(s: str | None) -> str | None:
    """ComCat eventtime like 2025-07-29T23:24:50.740Z -> whole-second ISO (rounded to nearest)."""
    if not s:
        return None
    try:
        dt = datetime.strptime(s.replace("Z", ""), "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=UTC)
    except ValueError:
        try:
            dt = datetime.strptime(s.replace("Z", ""), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
        except ValueError:
            return None
    return datetime.fromtimestamp(round(dt.timestamp()), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _event_ms(s: str | None) -> float | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(s.replace("Z", ""), fmt).replace(tzinfo=UTC)
            return dt.timestamp() * 1000.0
        except ValueError:
            continue
    return None


def _f(props: dict, *keys: str) -> float | None:
    for k in keys:
        v = props.get(k)
        if v is None or v == "":
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            return x
    return None


def _s(props: dict, *keys: str) -> str | None:
    for k in keys:
        v = props.get(k)
        if v not in (None, ""):
            return str(v)
    return None


def extract_versions(geo: dict) -> tuple[list[dict], dict]:
    """Return (rows, stats) from a ComCat includesuperseded geojson document."""
    products = (geo.get("properties") or {}).get("products") or {}
    rows: list[dict] = []
    stats = {"deleted": 0, "no_props": 0, "by_type": {}}
    for ptype in PRODUCT_TYPES:
        for prod in products.get(ptype, []) or []:
            if str(prod.get("status", "")).upper() == "DELETE":
                stats["deleted"] += 1
                continue
            props = prod.get("properties") or {}
            if not props:
                stats["no_props"] += 1
                continue
            src = str(prod.get("source", "")).lower()
            if ptype == "origin":
                lat, lon = _f(props, "latitude"), _f(props, "longitude")
                depth = _f(props, "depth")
                mag, mag_type = _f(props, "magnitude"), _s(props, "magnitude-type")
                strike = dip = rake = None
            elif ptype == "moment-tensor":
                lat = _f(props, "derived-latitude", "latitude")
                lon = _f(props, "derived-longitude", "longitude")
                depth = _f(props, "derived-depth", "depth")
                mag, mag_type = _f(props, "derived-magnitude"), _s(props, "derived-magnitude-type")
                strike = _f(props, "nodal-plane-1-strike")
                dip = _f(props, "nodal-plane-1-dip")
                rake = _f(props, "nodal-plane-1-rake")
            else:  # finite-fault
                lat, lon = _f(props, "latitude"), _f(props, "longitude")
                depth = _f(props, "depth")
                mag, mag_type = _f(props, "derived-magnitude"), _s(props, "derived-magnitude-type")
                strike = dip = rake = None
            origin_utc = iso_from_eventtime(_s(props, "derived-eventtime", "eventtime"))
            # A release less than 60 s after the product's own origin time is physically implausible for a
            # magnitude-7+ solution: ComCat's updateTime is then not a real publication time (seen for an NTWC
            # origin whose updateTime equals its eventtime). Keep the row, flag it, never alter it.
            ev_ms = _event_ms(_s(props, "eventtime"))
            suspect = ev_ms is not None and float(prod["updateTime"]) - ev_ms < 60_000 and ptype != "finite-fault"
            row = {
                "release_utc": iso_ceil_ms(prod["updateTime"]),
                "source": src,
                "product": ptype,
                "code": prod.get("code"),
                "origin_utc": origin_utc,
                "lat": lat,
                "lon": lon,
                "depth_km": depth,
                "mag": mag,
                "mag_type": mag_type,
                "strike": strike,
                "dip": dip,
                "rake": rake,
                "review_status": _s(props, "review-status"),
                "withheld": src in WITHHELD_SOURCES,
                "release_suspect": bool(suspect),
            }
            rows.append(row)
            stats["by_type"][ptype] = stats["by_type"].get(ptype, 0) + 1
    order = {p: i for i, p in enumerate(PRODUCT_TYPES)}
    rows.sort(key=lambda r: (r["release_utc"], order[r["product"]], r["source"], r["code"] or ""))
    out: list[dict] = []
    seen: set[str] = set()
    for r in rows:
        key = json.dumps(r, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    stats["dupes_dropped"] = len(rows) - len(out)
    stats["rows"] = len(out)
    return out, stats


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def update_manifest(rows: list[dict]) -> None:
    """Merge rows into data/v1/manifest.d/events.json, replacing rows with the same path."""
    mpath = DATA / "manifest.d" / "events.json"
    existing = json.loads(mpath.read_text()) if mpath.exists() else []
    by_path = {r["path"]: r for r in existing}
    for r in rows:
        by_path[r["path"]] = r
    write_json(mpath, sorted(by_path.values(), key=lambda r: r["path"]))


def manifest_row(path: Path, source: str, source_url: str, licence: str, nc: bool = False) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "source": source,
        "source_url": source_url,
        "licence": licence,
        "nc": nc,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    ap.add_argument("--event", nargs="*", help="only these event_ids")
    args = ap.parse_args(argv)

    events = json.loads((DATA / "events.json").read_text())
    if args.event:
        events = [e for e in events if e["event_id"] in set(args.event)]
    RAW.mkdir(parents=True, exist_ok=True)
    mrows = []
    failures = []
    for ev in events:
        eid, cid = ev["event_id"], ev["comcat_id"]
        raw_path = RAW / f"{eid}.geojson"
        url = URL.format(cid=cid)
        if args.refresh or not raw_path.exists():
            try:
                raw_path.write_bytes(http_get(url))
            except Exception as exc:  # noqa: BLE001
                print(f"[comcat] {eid}: FAILED {exc}", file=sys.stderr)
                failures.append(eid)
                continue
            time.sleep(1.0)
        geo = json.loads(raw_path.read_text())
        rows, stats = extract_versions(geo)
        out = DATA / "events" / eid / "comcat_versions.json"
        write_json(out, rows)
        mrows.append(manifest_row(out, "USGS ComCat (includesuperseded)", url, LICENCE))
        o = datetime.strptime(ev["origin_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()
        visible = [r for r in rows if not r["withheld"] and not r["release_suspect"]]
        first = visible[0] if visible else None
        lag = (
            (datetime.strptime(first["release_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp() - o)
            / 60.0
            if first
            else float("nan")
        )
        print(
            f"[comcat] {eid}: {stats['rows']} versions {stats['by_type']} withheld={sum(r['withheld'] for r in rows)} suspect={sum(r['release_suspect'] for r in rows)}"
            f" deleted={stats['deleted']} dupes={stats['dupes_dropped']} first_visible=+{lag:.1f} min"
        )
    if mrows:
        update_manifest(mrows)
    if failures:
        print(f"[comcat] failures: {failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
