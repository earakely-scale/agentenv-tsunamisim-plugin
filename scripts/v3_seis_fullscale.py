"""V3 seismic desk, world 6: the full scale of every real day's broadband channel, the generator's and the oracle's
clip level (docs/v3/seismic_likelihood.md, "World 6: clipping at the real full scale").

    .venv/bin/python scripts/v3_seis_fullscale.py FS_TABLE_JSON REALDAYS_DIR OUT_JSON

FS_TABLE_JSON is the tools stream's full-scale table (``rows_by_day``: per day, station and band, the channel that
day's record comes from, its digitizer and full scale in counts, and how the value is known: ``family`` (the counts
per volt match a logger family's nominal gain), ``metadata`` (the datalogger description states the range),
``measured`` (a real record's flat top) or ``assumed`` (no datalogger named: 2^23)). REALDAYS_DIR is the real noise
days (its index.json names each day's channel per station and band); a row must name the same location and channel.
OUT_JSON (``world.FULLSCALE_FORMAT``) holds per day, station and band [full scale in counts, assumed, location,
channel, status], with status ``nominal`` for a Centaur whose range comes from its nominal gain alone (no datasheet
read), and ``no_row`` (2^23, assumed) for a channel of the index the table has no row for; ``assumed`` and ``no_row``
are marked assumed. Prints the counts per status and full scale; nothing else."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v3.seismic.world import FULLSCALE_FORMAT

STATUSES = ("family", "nominal", "metadata", "measured", "assumed", "no_row")
DEFAULT_FS = 2**23            # a 24-bit digitizer's range, where nothing better is known


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def status_of(row: dict) -> str:
    st = row["status"]
    if st == "family" and "centaur" in str(row.get("digitizer", "")).lower():
        return "nominal"
    if st not in STATUSES:
        raise SystemExit(f"{row['id']} {row['band']} {row['day']}: unknown status {st!r}")
    return st


def build(table: dict, index: dict) -> tuple[dict, dict]:
    """({day: {station: {band: [counts, assumed, loc, cha, status]}}}, summary)."""
    rows = {}
    for r in table["rows_by_day"]:
        k = (r["day"], r["id"], r["band"])
        if k in rows:
            raise SystemExit(f"{k}: two rows")
        rows[k] = r
    days: dict = {}
    n = Counter()
    for day, sts in sorted(index["channels"].items()):
        for sid, bands in sorted(sts.items()):
            for band, ch in sorted(bands.items()):
                if ch is None:
                    continue
                r = rows.get((day, sid, band))
                if r is None:
                    days.setdefault(day, {}).setdefault(sid, {})[band] = [DEFAULT_FS, True, ch[0], ch[1], "no_row"]
                    n[f"no_row {DEFAULT_FS}"] += 1
                    continue
                if [r["loc"], r["cha"]] != [ch[0], ch[1]]:
                    raise SystemExit(f"{sid} {band} {day}: the table's channel {r['loc']}.{r['cha']} is not the "
                                     f"day's {ch[0]}.{ch[1]}")
                fs = r["full_scale_counts"]
                if not (isinstance(fs, int) and 0 < fs < 2**31):
                    raise SystemExit(f"{sid} {band} {day}: full scale {fs!r} is not a count inside int32")
                st = status_of(r)
                days.setdefault(day, {}).setdefault(sid, {})[band] = [fs, st in ("assumed", "no_row"), ch[0], ch[1], st]
                n[f"{st} {fs}"] += 1
    by = Counter()
    for k, v in n.items():
        by[k.split()[0]] += v
    return days, {"channel_days": sum(n.values()), "by_status": dict(sorted(by.items())),
                  "by_status_and_counts": dict(sorted(n.items()))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("table", type=Path)
    ap.add_argument("realdays", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    idx_path = a.realdays / "index.json"
    days, summary = build(json.loads(a.table.read_text()), json.loads(idx_path.read_text()))
    out = {"format": FULLSCALE_FORMAT,
           "sources": {"table_sha256": sha256(a.table), "realdays_index_sha256": sha256(idx_path)},
           "summary": summary, "days": days}
    a.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
