#!/usr/bin/env python3
"""PTWC's real warnings: the real-event track scored on the seven zones PTWC warns directly (docs/v3/model-runs.md,
"PTWC's real warnings").

    .venv/bin/python scripts/v3_ptwc_warnings.py --runs runs/refs-v1c runs/v3real-claude-opus-5-6 runs/v3real-gpt-6.1-terra \\
        [--split eval] [--policies R0 R3 R5] [--out ptwc.json] [--markdown]

For every episode log in the run folders (the last row without an error for each event and tag in results.jsonl)
it scores the log's products again with the current truth and zones.json weights (scoring v1c-1), on the seven zones
only, and reports per event: the cost, its misses and false alarms (de), the minutes after the origin of the first
level at any of the seven zones (``first_alert_min``: advisory or above; ``first_warning_min``: warning or above), and
the highest level issued there. From a reference folder only the ``--policies`` tags are read (R5 is PTWC's real
products, R0 the idle policy, R3 the forecast rule). Nothing here is shown to an agent; the numbers are not on the
0-1 scale and cover no simulated task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import data as D
from tsunamisim_core.logs import products_from_log
from tsunamisim_core.products import level_matrix
from tsunamisim_core.scoring import SCORING_VERSION, minute_grid, score_products

READING_VERSION = "ptwc-us7-1"
# The zones PTWC warns directly: Hawaii's five, Guam and American Samoa (US states and territories in its area).
# Elsewhere PTWC's products are advice to national centres, which decide for themselves.
ZONES = ("HI-HILO", "HI-KAWAIHAE", "HI-KAHULUI", "HI-HONOLULU", "HI-NAWILIWILI", "GU-APRA", "AS-PAGOPAGO")
REF_TAGS = ("R0", "R1", "R2", "R3", "R5", "clairvoyant")


def first_minute(products: list[dict], origin: float, level: int) -> float | None:
    """Minutes after the origin of the first product that puts one of the zones at ``level`` or above."""
    ts = [p["t"] for p in products if any(z in ZONES and v >= level for z, v in p["levels"].items())]
    return round((min(ts) - origin) / 60.0, 1) if ts else None


def score_log(log: dict, zones: list[dict], truth: dict | None, origin: float) -> dict:
    t0, hz = D.iso_to_epoch(log["t_start_utc"]), D.iso_to_epoch(log["horizon_utc"])
    pr = products_from_log(log)
    s = score_products(zones, truth, pr, t0, hz)
    grid = minute_grid(t0, hz)
    lm = level_matrix(pr, [z["zone_id"] for z in zones], grid)
    return {"C": s["C"], "miss": s["miss"], "fa": s["fa"], "C_idle": s["C_idle"],
            "fa_zone_hours": s["fa_zone_hours"], "scored_zones": sorted(s["per_zone"]),
            "first_alert_min": first_minute(pr, origin, 1), "first_warning_min": first_minute(pr, origin, 2),
            "highest_level": int(lm.max()) if lm.size else 0}


def rows_of(run_dir: Path, policies: tuple[str, ...]) -> list[dict]:
    """The last error-free result row per (event, tag) of a run folder; of a reference policy's tags, only ``policies``."""
    last: dict[tuple[str, str], dict] = {}
    for line in (run_dir / "results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error") and (r["tag"] not in REF_TAGS or r["tag"] in policies):
                last[(r["event_id"], r["tag"])] = r
    return list(last.values())


def reading(run_dirs: list[Path], data_root=None, split: str | None = "eval",
            policies: tuple[str, ...] = ("R0", "R3", "R5")) -> dict:
    zones = [z for z in D.load_zones(data_root) if z["zone_id"] in ZONES]
    if sorted(z["zone_id"] for z in zones) != sorted(ZONES):
        raise SystemExit(f"zones.json lacks some of {ZONES}")
    events = {e["event_id"]: e for e in D.load_events(data_root)}
    out = []
    for d in run_dirs:
        for r in rows_of(d, policies):
            ev = events.get(r["event_id"])
            if ev is None or (split and ev["split"] != split):
                continue
            log = json.loads((d / r["log"]).read_text())
            res = score_log(log, zones, D.load_truth(data_root, ev["event_id"]), D.iso_to_epoch(ev["origin_utc"]))
            out.append({"run": d.name, "tag": r["tag"], "player": r["tag"] if r["tag"] in REF_TAGS else log.get("model"),
                        "event": ev["event_id"], "split": ev["split"], **res})
    total: dict[str, dict] = {}
    for x in out:
        t = total.setdefault(f"{x['run']} {x['tag']}", {"n": 0, "C": 0.0, "miss": 0.0, "fa": 0.0, "C_idle": 0.0})
        t["n"] += 1
        for k in ("C", "miss", "fa", "C_idle"):
            t[k] = round(t[k] + x[k], 9)
    return {"reading_version": READING_VERSION, "scoring_version": SCORING_VERSION, "zones": list(ZONES),
            "split": split, "rows": out, "totals": total}


def markdown(rep: dict) -> str:
    """The per-event table: one line per event and player."""
    lines = ["| Event | Player | Cost | Misses | False alarms | First warning (min) | Highest level |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for x in sorted(rep["rows"], key=lambda r: (r["event"], r["run"], r["tag"])):
        fw = "-" if x["first_warning_min"] is None else f"{x['first_warning_min']:g}"
        lines.append(f"| {x['event']} | {x['player']} | {x['C']:.3f} | {x['miss']:.3f} | {x['fa']:.3f} | {fw} | "
                     f"{D.LEVEL_NAMES[x['highest_level']]} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders (results.jsonl and episodes/)")
    ap.add_argument("--data-root", default=None, help="V1 data (default data/v1)")
    ap.add_argument("--split", default="eval", help="eval (the headline), dev, showcase, or all")
    ap.add_argument("--policies", nargs="+", default=["R0", "R3", "R5"], help="reference tags to read")
    ap.add_argument("--out", help="write the JSON here")
    ap.add_argument("--markdown", action="store_true", help="print the per-event table")
    a = ap.parse_args(argv)
    rep = reading([Path(x) for x in a.runs], a.data_root, None if a.split == "all" else a.split, tuple(a.policies))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(markdown(rep) if a.markdown else json.dumps(rep["totals"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
