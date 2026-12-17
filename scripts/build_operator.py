#!/usr/bin/env python3
"""Build data/v1/events/<event_id>/operator.json (reference R5) from operator_raw.json and data/v1/zones.json.

operator_raw.json holds PTWC's real products parsed by scripts/fetch_bulletins.py; this maps their Hawaii levels and
country levels onto the forecast zones with tsunamisim_core.bulletins.operator_levels and writes the contract's
operator.json: {"products": [{"issued_utc", "pil", "kind", "subkind", "levels": {zone_id: 0..3}, "headline"}]}.

If zones.json does not exist yet, it prints a message and exits 0 without writing anything.

Usage: python scripts/build_operator.py [--zones PATH] [--event EVENT_ID ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core.bulletins import operator_levels

DATA = ROOT / "data" / "v1"
LICENCE = "Public domain (US NWS products; archive: Iowa Environmental Mesonet)"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def update_manifest(rows: list[dict]) -> None:
    mpath = DATA / "manifest.d" / "events.json"
    existing = json.loads(mpath.read_text()) if mpath.exists() else []
    by_path = {r["path"]: r for r in existing}
    for r in rows:
        by_path[r["path"]] = r
    write_json(mpath, sorted(by_path.values(), key=lambda r: r["path"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zones", default=str(DATA / "zones.json"))
    ap.add_argument("--event", nargs="*")
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    zpath = Path(args.zones)
    if not zpath.exists():
        print(f"[operator] {zpath} does not exist yet; nothing to do (run again once zones.json is written).")
        return 0
    zones = json.loads(zpath.read_text())
    events = json.loads((DATA / "events.json").read_text())
    if args.event:
        events = [e for e in events if e["event_id"] in set(args.event)]
    rows = []
    for ev in events:
        eid = ev["event_id"]
        rpath = DATA / "events" / eid / "operator_raw.json"
        if not rpath.exists():
            print(f"[operator] {eid}: no operator_raw.json; skipped", file=sys.stderr)
            continue
        raw = json.loads(rpath.read_text())
        op = operator_levels(raw, zones)
        opath = DATA / "events" / eid / "operator.json"
        write_json(opath, op)
        zones_hit = sorted({z for p in op["products"] for z in p["levels"]})
        print(f"[operator] {eid}: {len(op['products'])} products set levels; {len(zones_hit)} zones mentioned")
        if not args.no_manifest and opath.is_relative_to(ROOT):
            rows.append({
                "path": str(opath.relative_to(ROOT)),
                "sha256": hashlib.sha256(opath.read_bytes()).hexdigest(),
                "bytes": opath.stat().st_size,
                "source": "Derived: PTWC products (IEM AFOS archive) mapped to data/v1/zones.json",
                "source_url": "https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json?cccc=PHEB",
                "licence": LICENCE,
                "nc": False,
            })
    if rows:
        update_manifest(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
