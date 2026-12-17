#!/usr/bin/env python3
"""Assign the dev / eval / showcase split of data/v1/events.json by a fixed rule (decision Q2, 2026-12-17).

Rule (docs/data-events.md section 4, contract section 1):
  1. 2011 Tohoku is the showcase, and every event from 2025 or 2026 is eval (the "recent" slice).
  2. The three events the prompt was developed on in the 2026-12-16 pilot (Haida Gwaii 2012, Iquique 2014,
     Chignik 2021; docs/runner.md) stay dev, so that no eval event was looked at while tuning anything.
  3. Every other pre-2025 threat event goes to eval; the other pre-2025 advisory and null events alternate dev, eval,
     dev, ... in origin-time order within their stratum.

Strata come from truth.json through tsunamisim_core.scoring.stratum (threat: some observed zone with Z >= 1 m;
advisory: some observed H2 >= 0.3 m; null: neither). The split is frozen once written: --check fails if the rule,
run on the current truth, no longer gives the shipped split (for example after a truth change moves an event to
another stratum), so that any change is a deliberate decision rather than a silent drift.

Usage:
  .venv/bin/python scripts/split_events.py            # print the table and the counts
  .venv/bin/python scripts/split_events.py --check    # exit 1 if events.json differs from the rule
  .venv/bin/python scripts/split_events.py --write    # write the split into events.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core.scoring import stratum

DATA = ROOT / "data" / "v1"
SHOWCASE = ("2011-03-11-tohoku",)
RECENT_FROM = "2025-01-01T00:00:00Z"   # events from here on are eval: the "recent" slice
PILOT_EVENTS = ("2012-10-28-haida-gwaii", "2014-04-01-iquique", "2021-07-29-chignik")
STRATA = ("threat", "advisory", "null")


def event_strata(events: list[dict], data: Path = DATA) -> dict[str, str]:
    out = {}
    for e in events:
        p = data / "events" / e["event_id"] / "truth.json"
        out[e["event_id"]] = stratum(json.loads(p.read_text()) if p.exists() else None)
    return out


def assign(events: list[dict], strata: dict[str, str]) -> dict[str, str]:
    """The rule in the module docstring. `events` in any order; returns {event_id: split}."""
    split: dict[str, str] = {}
    rest = []
    for e in sorted(events, key=lambda e: e["origin_utc"]):
        eid = e["event_id"]
        if eid in SHOWCASE:
            split[eid] = "showcase"
        elif e["origin_utc"] >= RECENT_FROM:
            split[eid] = "eval"
        elif eid in PILOT_EVENTS:
            split[eid] = "dev"
        else:
            rest.append(eid)
    for s in STRATA:
        ids = [eid for eid in rest if strata[eid] == s]
        for i, eid in enumerate(ids):
            split[eid] = "eval" if s == "threat" else ("dev" if i % 2 == 0 else "eval")
    return split


def counts(split: dict[str, str], strata: dict[str, str], events: list[dict]) -> dict:
    recent = {e["event_id"] for e in events if e["origin_utc"] >= RECENT_FROM}
    out = {}
    for sp in ("dev", "eval", "showcase"):
        ids = [i for i, v in split.items() if v == sp]
        out[sp] = {"n": len(ids), **{s: sum(strata[i] == s for i in ids) for s in STRATA}}
    ids = [i for i, v in split.items() if v == "eval" and i in recent]
    out["eval-recent"] = {"n": len(ids), **{s: sum(strata[i] == s for i in ids) for s in STRATA}}
    ids = [i for i, v in split.items() if v == "eval" and i not in recent]
    out["eval-historical"] = {"n": len(ids), **{s: sum(strata[i] == s for i in ids) for s in STRATA}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="exit 1 if events.json differs from the rule")
    g.add_argument("--write", action="store_true", help="write the split into events.json")
    a = ap.parse_args()

    path = DATA / "events.json"
    events = json.loads(path.read_text())
    strata = event_strata(events)
    split = assign(events, strata)
    for e in events:
        mark = "" if e["split"] == split[e["event_id"]] else f"  (was {e['split']})"
        print(f"{e['event_id']:34} {strata[e['event_id']]:8} {split[e['event_id']]:8}{mark}")
    for k, v in counts(split, strata, events).items():
        print(f"{k:16} {v}")
    print("eval/dev/showcase:", dict(Counter(split.values())))

    diff = [e["event_id"] for e in events if e["split"] != split[e["event_id"]]]
    if a.check:
        if diff:
            print(f"events.json differs from the rule for {len(diff)} events: {diff}", file=sys.stderr)
            return 1
        return 0
    if a.write:
        if diff:
            for e in events:
                e["split"] = split[e["event_id"]]
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(events, indent=1))  # the file has no trailing newline
            tmp.replace(path)
            print(f"wrote {path} ({len(diff)} events changed)")
        update_manifest_row(path)
    return 0


def update_manifest_row(path: Path) -> None:
    """Refresh sha256 and bytes of the events.json row in data/v1/manifest.d/meta.json."""
    mf = DATA / "manifest.d" / "meta.json"
    rows = json.loads(mf.read_text())
    rel = str(path.relative_to(ROOT))
    blob = path.read_bytes()
    for r in rows:
        if r["path"] == rel:
            r["sha256"], r["bytes"] = hashlib.sha256(blob).hexdigest(), len(blob)
            break
    else:
        raise SystemExit(f"no manifest row for {rel} in {mf}")
    mf.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
