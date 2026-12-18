#!/usr/bin/env python3
"""V2 hindcast runner: USGS finite-fault sources on the linear long-wave solver vs V1's DART and tide-gauge records.

One command per event, deterministic outputs, no network (run scripts/v2_build_bathy.py and scripts/v2_fetch_ffm.py
first). Everything it writes goes under runs/v2/hindcast/<tag>/ (git-ignored), <tag> naming the grid and options:

  run      --event ID [--grid PATH] [--coarsen K] [--hours 24] [--threads N] [--horizontal] [--no-coriolis]
           -> <tag>/<event>/series.npz, run.json   (byte-identical on rerun, whatever --threads)
  metrics  --tag TAG [--events ...]  -> <tag>/<event>/metrics.json, <tag>/summary.json, a markdown table on stdout
  check-ffm  Okada (this package) vs USGS's own surface_deformation.disp for every pinned product -> JSON on stdout
  all      run + metrics for every event (--events to choose)

Examples (Mac, 8 threads: about 2 min per event at 4', 20 s at 8'):
  .venv/bin/python -I scripts/v2_hindcast.py all --coarsen 2 --threads 8
  .venv/bin/python -I scripts/v2_hindcast.py run --event 2011-03-11-tohoku --threads 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from tsunamisim_v2 import ffm, hindcast, metrics

OUT = ROOT / "runs" / "v2" / "hindcast"
EVENTS = (
    "2010-02-27-maule", "2011-03-11-tohoku", "2012-10-28-haida-gwaii", "2013-02-06-santa-cruz", "2014-04-01-iquique",
    "2015-09-16-illapel", "2020-07-22-simeonof", "2021-03-04-kermadec", "2021-07-29-chignik", "2025-07-29-kamchatka",
)


def _cfg(args) -> hindcast.HindcastConfig:
    return hindcast.HindcastConfig(grid_path=str(Path(args.grid).resolve()), coarsen=args.coarsen, hours=args.hours,
                                   threads=args.threads, horizontal=args.horizontal, coriolis=not args.no_coriolis,
                                   h_wall=args.h_wall, speed_factor=args.speed_factor)


def cmd_run(args, event_id: str) -> Path:
    cfg = _cfg(args)
    out = OUT / cfg.tag() / event_id
    t0 = time.time()
    last = [0.0]

    def progress(k, n):
        if time.time() - last[0] > 30:
            last[0] = time.time()
            print(f"  {event_id}: {100 * k / n:5.1f}% ({time.time() - t0:.0f} s)", file=sys.stderr)

    run = hindcast.run_event(event_id, cfg, out, progress=progress)
    print(f"{event_id}: {cfg.tag()} dt {run['dt_s']} s, {run['n_steps']} steps, {len(run['stations'])} stations, "
          f"eta0 {run['source']['eta0_min_m']:.2f}..{run['source']['eta0_max_m']:.2f} m, "
          f"wall {time.time() - t0:.0f} s -> {out}", file=sys.stderr)
    return out


def _fmt(x, f="{:.2f}"):
    return "-" if x is None else f.format(x)


def cmd_metrics(tag: str, events) -> dict:
    rows = {}
    for eid in events:
        rd = OUT / tag / eid
        if not (rd / "run.json").exists():
            print(f"{eid}: no run under {rd}", file=sys.stderr)
            continue
        m = metrics.event_metrics(rd, hindcast.V1_DATA)
        (rd / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
        rows[eid] = m
    all_d = [d for m in rows.values() for d in m["darts"] if d.get("status") == "ok"]
    all_g = [g for m in rows.values() for g in m["gauges"]
             if g.get("status") == "ok" and (g.get("obs_H2") or 0) >= metrics.GAUGE_MIN_H2]
    arr = [d["arrival_err_pct"] for d in all_d if d.get("arrival_err_pct") is not None]
    pooled = {
        "n_dart": len(all_d),
        "dart_peak_ratio_median": float(np.median([d["peak_ratio"] for d in all_d])) if all_d else None,
        "dart_within_20pct": sum(1 for d in all_d if 0.8 <= d["peak_ratio"] <= 1.2),
        "n_dart_arrival": len(arr),
        "dart_arrival_err_pct_median": float(np.median(arr)) if arr else None,
        "dart_arrival_abs_err_pct_median": float(np.median(np.abs(arr))) if arr else None,
        "dart_arrival_within_3pct": sum(1 for a in arr if abs(a) <= 3.0),
        "gauge_aida_H2": metrics.aida([g["obs_H2"] for g in all_g], [g["model_H2"] for g in all_g]),
    }
    summary = {"tag": tag, "events": {k: v["summary"] for k, v in rows.items()}, "pooled": pooled}
    (OUT / tag / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    d_deg = next(iter(rows.values()))["d_deg"] if rows else None
    print(f"\n### {tag} ({_fmt(d_deg * 60 if d_deg else None, '{:g}')}' grid)\n")
    print("| Event | DARTs | DART peak ratio, median (each) | peaks within 20% | arrivals resolved | arrival err %, "
          "median | arrivals within 3% | gauges (obs H2 >= 0.3 m) | Aida K | kappa |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for eid, m in rows.items():
        s = m["summary"]
        ok = [d for d in m["darts"] if d.get("status") == "ok"]
        each = ", ".join(f"{d['station']} {d['peak_ratio']:.2f}" for d in ok)
        a = s["gauge_aida_H2"]
        print(f"| {eid} | {s['n_dart_ok']} | {_fmt(s['dart_peak_ratio_median'])} ({each}) | {s['dart_within_20pct']} "
              f"| {s['n_dart_arrival']} | {_fmt(s['dart_arrival_err_pct_median'], '{:+.1f}')} "
              f"| {s['dart_arrival_within_3pct']} "
              f"| {a['n']} | {_fmt(a['K'])} | {_fmt(a['kappa'])} |")
    a = pooled["gauge_aida_H2"]
    print(f"| **pooled** | {pooled['n_dart']} | {_fmt(pooled['dart_peak_ratio_median'])} | "
          f"{pooled['dart_within_20pct']} | {pooled['n_dart_arrival']} "
          f"| {_fmt(pooled['dart_arrival_err_pct_median'], '{:+.1f}')} "
          f"(abs {_fmt(pooled['dart_arrival_abs_err_pct_median'], '{:.1f}')}) "
          f"| {pooled['dart_arrival_within_3pct']} | {a['n']} | {_fmt(a['K'])} | {_fmt(a['kappa'])} |")
    return summary


def cmd_check_ffm() -> list:
    out = []
    pins = hindcast.load_pins()
    for eid in sorted(pins):
        files = {f["name"]: ROOT / f["path"] for f in pins[eid]["files"]}
        sfs = ffm.read_fsp(files["complete_inversion.fsp"])
        disp = ffm.read_disp(files["surface_deformation.disp"])
        ue, un, uz = ffm.deformation(sfs, disp[:, 1], disp[:, 0])
        ref = disp[:, 5]
        mx = float(np.max(np.abs(ref)))
        out.append({"event_id": eid, "n_points": int(ref.size), "usgs_uz_max_abs_m": mx,
                    "okada_uz_max_abs_m": float(np.max(np.abs(uz))),
                    "uz_rms_diff_over_max": float(np.sqrt(np.mean((uz - ref) ** 2)) / mx),
                    "uz_max_abs_diff_m": float(np.max(np.abs(uz - ref))),
                    "ue_rms_diff_over_max": float(np.sqrt(np.mean((ue - disp[:, 3]) ** 2)) / np.max(np.abs(disp[:, 3]))),
                    "un_rms_diff_over_max": float(np.sqrt(np.mean((un - disp[:, 4]) ** 2)) / np.max(np.abs(disp[:, 4]))),
                    **ffm.geometry_report(sfs)})
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "all"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("--event", required=True)
        else:
            p.add_argument("--events", default=",".join(EVENTS))
        p.add_argument("--grid", default=str(hindcast.DEFAULT_GRID))
        p.add_argument("--coarsen", type=int, default=1)
        p.add_argument("--hours", type=float, default=24.0)
        p.add_argument("--threads", type=int, default=1)
        p.add_argument("--horizontal", action="store_true")
        p.add_argument("--no-coriolis", action="store_true")
        p.add_argument("--h-wall", type=float, default=10.0)
        p.add_argument("--speed-factor", type=float, default=hindcast.DEFAULT_SPEED_FACTOR)
    p = sub.add_parser("metrics")
    p.add_argument("--tag", required=True)
    p.add_argument("--events", default=",".join(EVENTS))
    sub.add_parser("check-ffm")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args, args.event)
    elif args.cmd == "all":
        evs = [e for e in args.events.split(",") if e]
        for eid in evs:
            cmd_run(args, eid)
        cmd_metrics(_cfg(args).tag(), evs)
    elif args.cmd == "metrics":
        cmd_metrics(args.tag, [e for e in args.events.split(",") if e])
    elif args.cmd == "check-ffm":
        cmd_check_ffm()


if __name__ == "__main__":
    main()
