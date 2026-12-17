"""CLI: ``python -m collector fast --out DIR`` (one 10-minute cycle) or
``python -m collector dart --out DIR --duration 5h50m`` (DART polling job)."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .dart import parse_duration, run_dart
from .net import Fetcher
from .sources import FAST_SOURCES, run_fast
from .store import Store


def _log(msg: str) -> None:
    print(msg, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m collector", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fast", help="one 10-minute collection cycle")
    f.add_argument("--out", required=True, help="store root (the collect-branch checkout or a temp dir)")
    f.add_argument("--only", default="", help=f"comma list of sources: {','.join(s.name for s in FAST_SOURCES)}")
    f.add_argument("--max-docs", type=int, default=100, help="max new linked documents per feed per cycle")
    f.add_argument("--budget", default="7m", help="stop fetching linked documents after this long")
    f.add_argument("--force", action="store_true", help="run hourly/daily sources even if not due")
    f.add_argument("--report", default="", help="write the full per-source report JSON here")

    d = sub.add_parser("dart", help="poll NDBC realtime2 DART files")
    d.add_argument("--out", required=True)
    d.add_argument("--duration", default="5h50m", help="how long to poll, e.g. 6m, 5h50m")
    d.add_argument("--interval", default="2m", help="poll period")
    d.add_argument("--commit-every", default="15m", help="flush (write batch + state) and run --commit-cmd")
    d.add_argument("--commit-cmd", default="", help="shell command run after each flush (e.g. git commit+push)")
    d.add_argument(
        "--stop-before-boundary",
        default="",
        help="also stop --boundary-margin before the next "
        "multiple of this period in UTC, e.g. 6h, so back-to-back scheduled runs never overlap",
    )
    d.add_argument("--boundary-margin", default="4m")
    d.add_argument("--stations", default="", help="comma list overriding activestations.xml (testing)")
    d.add_argument("--report", default="")

    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "fast":
        store = Store(a.out, "fast")
        rep = run_fast(
            store,
            Fetcher(),
            only=[x for x in a.only.split(",") if x] or None,
            max_docs=a.max_docs,
            budget_s=parse_duration(a.budget),
            force=a.force,
            log=_log,
        )
    else:
        store = Store(a.out, "dart")
        rep = run_dart(
            store,
            Fetcher(min_gap_s=0.2, timeout=30, retries=1),
            duration_s=parse_duration(a.duration),
            interval_s=parse_duration(a.interval),
            commit_every_s=parse_duration(a.commit_every),
            commit_cmd=a.commit_cmd or None,
            stations=[x for x in a.stations.split(",") if x] or None,
            stop_before_boundary_s=parse_duration(a.stop_before_boundary) if a.stop_before_boundary else None,
            boundary_margin_s=parse_duration(a.boundary_margin),
            run_id=os.environ.get("GITHUB_RUN_ID"),
            log=_log,
        )
    if a.report:
        with open(a.report, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, ensure_ascii=False, default=str)
    if isinstance(rep, dict) and rep.get("status") == "error":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
