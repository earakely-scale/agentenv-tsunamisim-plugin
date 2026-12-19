#!/usr/bin/env python3
"""Magnitude-stream emulator (docs/v2/realworld.md, section 3): fetch ComCat histories, fix the split, fit, gate.

Stages (run in order; each is deterministic given its inputs):

  fetch   ComCat search for M >= 7 earthquakes from 2014-01-01 to 2026-12-01, then every event's detail with
          superseded products (the same URL and parser as V1's scripts/fetch_comcat.py). Raw downloads go to
          raw/v2/magstream/ (git-ignored); data/v2/magstream/events.json pins each detail's URL, bytes and sha256.
  split   the train/held-out split, fixed before any fit (data/v2/magstream/split.json): every V1 event that is not
          dev goes to held-out, and of the rest every event whose sha256(comcat id) is 0 mod 3.
  fit     fits tsunamisim_v2.magstream on the train events -> data/v2/magstream/params.json
  gate    held-out calibration of first and W-phase magnitudes, KS tests of the delay distributions
          -> data/v2/magstream/gate.json

ComCat products are U.S. Government works (public domain). PTWC's own products (source "pt") are kept in the raw
files and dropped from the streams, as the V1 session drops them (contract section 3).

Usage: .venv/bin/python -I scripts/v2_fit_magstream.py fetch|split|fit|gate|all [--offline]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
# V1's ComCat fetcher: http_get (User-Agent) and extract_versions
import fetch_comcat as FC

from tsunamisim_v2 import magstream as MS

RAW = ROOT / "raw" / "v2" / "magstream"
OUT = ROOT / "data" / "v2" / "magstream"
SEARCH = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&eventtype=earthquake&orderby=time-asc"
          "&minmagnitude=7&starttime=2014-01-01&endtime=2026-12-01")
LICENCE = "Public domain (U.S. Government work; USGS ComCat)"
SPLIT_RULE = ("held_out = every V1 event (data/v1/events.json) whose split is not 'dev', plus every other event with "
              "int(sha256(comcat_id), 16) % 3 == 0; train = the rest. Fixed before any fit.")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def cmd_fetch(args) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    sp = RAW / "search.geojson"
    if not sp.exists():
        if args.offline:
            raise SystemExit("offline and no cached search")
        sp.write_bytes(FC.http_get(SEARCH))
    feats = json.loads(sp.read_text())["features"]
    rows, failures = [], []
    for i, f in enumerate(feats):
        cid = f["id"]
        url = FC.URL.format(cid=urllib.parse.quote(cid))
        p = RAW / "events" / f"{cid}.geojson"
        if not p.exists():
            if args.offline:
                failures.append(cid)
                continue
            try:
                b = FC.http_get(url)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"[magstream] {cid}: FAILED {exc}", flush=True)
                failures.append(cid)
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            time.sleep(1.0)
        b = p.read_bytes()
        pr = f["properties"]
        lon, lat, dep = f["geometry"]["coordinates"]
        rows.append({"comcat_id": cid, "origin_ms": pr["time"], "mag": pr["mag"], "mag_type": pr["magType"],
                     "lat": lat, "lon": lon, "depth_km": dep, "place": pr.get("place"), "url": url,
                     "path": str(p.relative_to(ROOT)), "bytes": len(b), "sha256": sha256_bytes(b),
                     "licence": LICENCE, "nc": False})
        print(f"[magstream] {i + 1}/{len(feats)} {cid} M{pr['mag']} {pr.get('place')}", flush=True)
    write_json(OUT / "events.json", {"search_url": SEARCH, "licence": LICENCE, "n_events": len(rows),
                                     "failures": failures, "events": rows})
    print(f"[magstream] pinned {len(rows)} events, {len(failures)} failures")


def cmd_split(args) -> None:
    ev = json.loads((OUT / "events.json").read_text())["events"]
    v1 = json.loads((ROOT / "data" / "v1" / "events.json").read_text())
    v1_heldout = {e["comcat_id"] for e in v1 if e["split"] != "dev"}
    v1_ids = {e["comcat_id"]: e for e in v1}
    train, held = [], []
    for e in ev:
        cid = e["comcat_id"]
        if cid in v1_heldout or (cid not in v1_ids and int(hashlib.sha256(cid.encode()).hexdigest(), 16) % 3 == 0):
            held.append(cid)
        else:
            train.append(cid)
    split = {"rule": SPLIT_RULE, "train": sorted(train), "held_out": sorted(held),
             "n_train": len(train), "n_held_out": len(held),
             "v1_events_in_held_out": sorted(c for c in held if c in v1_ids),
             "v1_events_in_train": sorted(c for c in train if c in v1_ids)}
    p = OUT / "split.json"
    if p.exists() and not args.force:
        old = json.loads(p.read_text())
        if old["train"] != split["train"] or old["held_out"] != split["held_out"]:
            raise SystemExit("split.json exists and differs; the split is fixed (use --force only to rebuild it)")
    write_json(p, split)
    print(f"[magstream] split: {len(train)} train, {len(held)} held out")


def load_streams(ids: list[str]) -> list[MS.EventStream]:
    ev = {e["comcat_id"]: e for e in json.loads((OUT / "events.json").read_text())["events"]}
    out = []
    for cid in ids:
        geo = json.loads((ROOT / ev[cid]["path"]).read_text())
        rows, _ = FC.extract_versions(geo)
        s = MS.event_stream(cid, geo, rows)
        if s is not None:
            out.append(s)
    return out


def cmd_fit(args) -> None:
    split = json.loads((OUT / "split.json").read_text())
    train = load_streams(split["train"])
    params = MS.fit(train)
    params["fitted_on"] = {"n_train_events": len(train), "n_in_era": sum(MS.in_era(x) for x in train),
                           "split": "data/v2/magstream/split.json",
                           "events_sha256": hashlib.sha256((OUT / "events.json").read_bytes()).hexdigest()}
    write_json(OUT / "params.json", params)
    print(json.dumps(MS.summary(params), indent=1))


def cmd_gate(args) -> None:
    split = json.loads((OUT / "split.json").read_text())
    params = json.loads((OUT / "params.json").read_text())
    held = load_streams(split["held_out"])
    train = load_streams(split["train"])
    rep = MS.gate(params, held, train)
    write_json(OUT / "gate.json", rep)
    print(json.dumps(rep["verdict"], indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["fetch", "split", "fit", "gate", "all"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for c in (["fetch", "split", "fit", "gate"] if args.cmd == "all" else [args.cmd]):
        {"fetch": cmd_fetch, "split": cmd_split, "fit": cmd_fit, "gate": cmd_gate}[c](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
