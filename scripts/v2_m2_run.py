#!/usr/bin/env python3
"""Run the M2 physics and prior chain on the compute box, in order, restartable (docs/v2/greens.md, "Box run").

Every step it calls is idempotent: rerun this script after an interruption (or a box stop) and it continues where it
stopped (finished unit runs, catalogue chunks and so on are skipped when their settings match).

  links      raw/v2/grids and raw/v2/ffm -> the shared checkout's copies (--raw-from, default
             /opt/tsunamisim/repo/raw/v2); nothing is downloaded or copied
  greens     scripts/v2_build_greens.py units direct pack gate at 4' (36 h), on the committed receivers file
  patch      scripts/v2_build_greens.py patch-units patch-pack gate: the receivers the ocean-connected placement
             rule moved, every unit run again at them on the full grid (docs/v2/greens.md, "Receiver patch")
  prior      scripts/v2_prior.py gate with the 4' store
  catalogue  scripts/v2_build_catalogue.py scenarios etas outcomes report with the 4' store

Logs: runs/v2/m2/<step>.log; wall times: runs/v2/m2/timing.json.

Usage (box, inside the M2 checkout; at most ~40 vCPUs):
  nohup /opt/tsunamisim/venv/bin/python -I scripts/v2_m2_run.py links greens prior catalogue > runs/v2/m2/run.log 2>&1 &

--basis kuril_kamchatka_r14 runs the chain on the 14-row basis (25 x 12.5 km) instead of the zone's 7-row one; its
store, gate, predictive and catalogue carry the tag kuril_kamchatka_r14_pacific_4m_36h.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "runs" / "v2" / "m2"
ZONE = "kuril_kamchatka"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def link(raw_from: Path) -> None:
    for name in ("grids", "ffm"):
        dst = ROOT / "raw" / "v2" / name
        src = raw_from / name
        if not src.is_dir():
            raise SystemExit(f"{src} missing")
        if dst.is_symlink() or dst.exists():
            log(f"links: {dst} exists ({os.path.realpath(dst)})")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
        log(f"links: {dst} -> {src}")


def run(step: str, args: list[str], blas_threads: int | None = None) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-I", *args]
    env = dict(os.environ)
    if blas_threads is not None:      # many single-thread workers: no BLAS thread pools on top
        env.update(OPENBLAS_NUM_THREADS=str(blas_threads), OMP_NUM_THREADS=str(blas_threads),
                   MKL_NUM_THREADS=str(blas_threads))
    log(f"{step}: {' '.join(cmd)}")
    t0 = time.time()
    with open(LOGS / f"{step}.log", "a") as fh:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
    wall = time.time() - t0
    tp = LOGS / "timing.json"
    rows = json.loads(tp.read_text()) if tp.exists() else []
    rows.append({"step": step, "wall_s": round(wall, 1), "rc": rc, "cmd": args,
                 "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    tp.write_text(json.dumps(rows, indent=1) + "\n")
    log(f"{step}: rc {rc}, {wall:.0f} s")
    if rc != 0:
        raise SystemExit(rc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["links", "greens", "patch", "prior", "catalogue"])
    ap.add_argument("--raw-from", default="/opt/tsunamisim/repo/raw/v2")
    ap.add_argument("--workers", type=int, default=10, help="unit-run workers (x --threads vCPUs)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpu-workers", type=int, default=36, help="single-thread workers for prior and catalogue")
    ap.add_argument("--basis", default="", help="basis file name in data/v2/faults/ (default: the zone's)")
    a = ap.parse_args()
    greens_tag = f"{a.basis or ZONE}_pacific_4m_36h"
    basis_arg = ["--basis", a.basis] if a.basis else []
    for s in a.steps:
        if s == "links":
            link(Path(a.raw_from))
        elif s == "greens":
            run("greens", ["scripts/v2_build_greens.py", "units", "direct", "pack", "gate",
                           "--workers", str(a.workers), "--threads", str(a.threads), "--block-rows", "8",
                           *basis_arg])
        elif s == "patch":
            run("patch", ["scripts/v2_build_greens.py", "patch-units", "patch-pack", "gate",
                          "--workers", str(a.workers), "--threads", str(a.threads), "--block-rows", "8", *basis_arg])
        elif s == "prior":
            run("prior", ["scripts/v2_prior.py", "gate", "--greens", greens_tag, "--workers", str(a.cpu_workers)],
                blas_threads=1)
        elif s == "catalogue":
            run("catalogue", ["scripts/v2_build_catalogue.py", "scenarios", "etas", "outcomes", "report",
                              "--greens", greens_tag, "--site-grid", "pacific_4m", "--workers", str(a.cpu_workers),
                              *basis_arg],
                blas_threads=1)


if __name__ == "__main__":
    main()
