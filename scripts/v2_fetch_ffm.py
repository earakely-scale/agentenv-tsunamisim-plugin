#!/usr/bin/env python3
"""Fetch the USGS finite-fault models (ComCat product "finite-fault") of the V2 hindcast events, SHA-pinned.

For each event this reads the ComCat event page (FDSN event service, GeoJSON detail), picks the preferred
finite-fault product (highest preferredWeight, then latest updateTime, status not DELETE), and downloads its subfault
model and USGS's own surface deformation:

  raw/v2/ffm/<event_id>/event.geojson                 the ComCat detail at fetch time (provenance only; not pinned,
                                                      it changes whenever ComCat adds a product)
  raw/v2/ffm/<event_id>/<product code>/<update time>/{complete_inversion.fsp, basic_inversion.param,
                                                      surface_deformation.disp, properties.json}

and records every product file's URL, size and sha256 in data/v2/hindcast/ffm_sources.json (committed). A later run
verifies the files against those pins and fails on any mismatch; ``--update`` re-selects the products and rewrites
the pins. USGS products are U.S. Government works (public domain).

Usage: .venv/bin/python -I scripts/v2_fetch_ffm.py [--events id,id,...|--m1] [--update] [--offline]
(--offline only verifies files already on disk; --m1 adds the M1 candidate events of docs/v2/PLAN.md, decision 3d.
An event with no finite-fault product is reported and skipped, not pinned.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "v2" / "ffm"
PINS = ROOT / "data" / "v2" / "hindcast" / "ffm_sources.json"
EVENTS_JSON = ROOT / "data" / "v1" / "events.json"
UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
DETAIL = "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={id}&format=geojson"
FILES = ("complete_inversion.fsp", "basic_inversion.param", "surface_deformation.disp", "properties.json")
LICENCE = "Public domain (U.S. Government work; USGS National Earthquake Information Center finite-fault product)"

# The ten V1 events with DART records chosen for the first hindcast slice (docs/v2/PLAN.md).
HINDCAST_EVENTS = (
    "2010-02-27-maule", "2011-03-11-tohoku", "2012-10-28-haida-gwaii", "2013-02-06-santa-cruz", "2014-04-01-iquique",
    "2015-09-16-illapel", "2020-07-22-simeonof", "2021-03-04-kermadec", "2021-07-29-chignik", "2025-07-29-kamchatka",
)
# Pacific V1 events proposed by the lead for the M1 gate (docs/v2/PLAN.md, "Decisions 2026-12-18", 3d).
M1_CANDIDATES = (
    "2006-11-15-kuril", "2007-08-15-pisco", "2009-09-29-samoa", "2016-04-16-ecuador", "2016-11-13-kaikoura",
    "2016-12-17-new-ireland", "2021-02-10-loyalty", "2022-09-19-michoacan", "2023-12-02-mindanao",
    "2025-07-16-sand-point", "2025-07-20-kamchatka-foreshock", "2025-09-18-kamchatka-m78", "2025-10-10-davao",
    "2025-12-08-aomori", "2026-04-20-sanriku", "2026-06-07-sarangani", "2026-11-30-rat-islands",
    # round 3: the remaining V1 events
    "2014-04-03-iquique-aftershock", "2026-03-24-tonga-deep",
)


def _get(url: str, tries: int = 4) -> bytes:
    delay = 3.0
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:  # pragma: no cover - network
            print(f"  attempt {attempt} failed for {url}: {e}", file=sys.stderr)
            if attempt == tries:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pick_product(detail: dict) -> dict:
    prods = [p for p in detail["properties"]["products"].get("finite-fault", []) if p.get("status") != "DELETE"]
    prods = [p for p in prods if any(k.endswith(".fsp") for k in p["contents"])]
    if not prods:
        raise LookupError("no finite-fault product with an .fsp file")
    prods.sort(key=lambda p: (int(p.get("preferredWeight", 0)), int(p["updateTime"])), reverse=True)
    return prods[0]


def _content_key(contents: dict, name: str) -> str | None:
    if name in contents:
        return name
    ext = name.rsplit(".", 1)[-1]
    # older products keep files under web/ with the event code as stem
    cands = sorted(k for k in contents if k.startswith("web/") and k.endswith("." + ext) and "/s20" not in k)
    return cands[0] if cands else None


def fetch_event(event_id: str, comcat_id: str, update: bool, pins: dict, offline: bool) -> dict:
    edir = RAW / event_id
    edir.mkdir(parents=True, exist_ok=True)
    pinned = pins.get(event_id)
    if pinned and not update:
        out = dict(pinned)
        for f in pinned["files"]:
            dest = ROOT / f["path"]
            if not dest.exists():
                if offline:
                    raise FileNotFoundError(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(_get(f["url"]))
            got = sha256_bytes(dest.read_bytes())
            if got != f["sha256"]:
                raise ValueError(f"{dest}: sha256 {got} does not match the pin {f['sha256']}")
        return out
    if offline:
        raise FileNotFoundError(f"{event_id}: no pin and --offline")
    raw = _get(DETAIL.format(id=comcat_id))
    (edir / "event.geojson").write_bytes(raw)
    detail = json.loads(raw)
    p = pick_product(detail)
    pdir = edir / p["code"] / str(p["updateTime"])
    pdir.mkdir(parents=True, exist_ok=True)
    files = []
    for name in FILES:
        key = _content_key(p["contents"], name)
        if key is None:
            continue
        url = p["contents"][key]["url"]
        b = _get(url)
        dest = pdir / name
        dest.write_bytes(b)
        files.append({"name": name, "content_key": key, "url": url, "path": str(dest.relative_to(ROOT)),
                      "bytes": len(b), "sha256": sha256_bytes(b)})
        time.sleep(0.5)
    return {"event_id": event_id, "comcat_id": comcat_id, "comcat_event": detail.get("id"),
            "product": {"type": "finite-fault", "source": p["source"], "code": p["code"],
                        "update_time_ms": int(p["updateTime"]), "preferred_weight": int(p.get("preferredWeight", 0))},
            "licence": LICENCE, "files": files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default=",".join(HINDCAST_EVENTS))
    ap.add_argument("--m1", action="store_true", help="also every M1 candidate event")
    ap.add_argument("--update", action="store_true", help="re-select products and rewrite the pins")
    ap.add_argument("--offline", action="store_true", help="only verify files already on disk")
    args = ap.parse_args()
    events = {e["event_id"]: e for e in json.loads(EVENTS_JSON.read_text())}
    pins = {r["event_id"]: r for r in json.loads(PINS.read_text())} if PINS.exists() else {}
    out = dict(pins)
    todo = [s.strip() for s in args.events.split(",") if s.strip()]
    if args.m1:
        todo += [e for e in M1_CANDIDATES if e not in todo]
    for eid in todo:
        try:
            row = fetch_event(eid, events[eid]["comcat_id"], args.update, pins, args.offline)
        except LookupError as e:
            print(f"{eid}: skipped ({e})")
            continue
        out[eid] = row
        print(f"{eid}: {row['product']['code']} @ {row['product']['update_time_ms']} "
              f"({len(row['files'])} files) ok")
    PINS.parent.mkdir(parents=True, exist_ok=True)
    rows = [out[k] for k in sorted(out)]
    PINS.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
