#!/usr/bin/env python3
"""Run the continuous refinement (``tsunamisim_v2.refine``) on episodes of a generated season and report the SE
certificate per episode (decision 8; decision 15, continued, step 3).

Results go to <season>/refined/<episode>.npz and <season>/refined/summary.json. A season built on a partial store
(dry run) is labelled DRY RUN; no number from it is a gate result.

Usage: .venv/bin/python -I scripts/v2_refine.py <season_dir> [--start 0] [--stop N] [--n 4000] [--minutes M]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import refine as RF
from tsunamisim_v2 import regret as RG


def load_generator():
    spec = importlib.util.spec_from_file_location("v2_generate_season", ROOT / "scripts" / "v2_generate_season.py")
    gen = importlib.util.module_from_spec(spec)
    sys.modules["v2_generate_season"] = gen
    spec.loader.exec_module(gen)
    return gen


def log(msg: str) -> None:
    print(f"[refine] {msg}", file=sys.stderr, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("season_dir")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--n", type=int, default=RF.N_PARTICLES)
    ap.add_argument("--minutes", type=float, default=None, help="stop the episode this many minutes after origin")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    sd = Path(a.season_dir)
    gen = load_generator()
    sj = json.loads((sd / "season.json").read_text())
    cfg = gen.SeasonConfig(**{k: v for k, v in sj.items() if k not in ("generator_version", "input_sha256")},
                           out=str(sd))
    ph = gen.Physics(cfg)
    man = json.loads((sd / "manifest.json").read_text())
    rows = man["episodes"][a.start:a.stop]
    out_dir = sd / "refined"
    out_dir.mkdir(exist_ok=True)
    summ_path = out_dir / "summary.json"
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {"episodes": {}}
    summ["label"] = "DRY RUN" if man.get("dry_run") else "season"
    for row in rows:
        t0 = time.time()
        ed = gen.load_event(sd / "root", row["event_row"])
        origin = float(ed.origin)
        horizon = origin + 86400.0 if a.minutes is None else origin + 60.0 * a.minutes
        rf = RF.Refiner(ph, ed, ed.comcat, origin + 180.0, horizon, seed=row["index"], n_particles=a.n, log=log,
                        workers=a.workers)
        res = rf.run()
        res.meta.update({"episode_id": row["episode_id"], "label": summ["label"]})
        O.write_result(out_dir / f"{row['episode_id']}.npz", res)
        c = RG.se_certificate(res.tables)
        m = np.rint((res.t_grid - origin) / 60.0).astype(int)
        first = c["first_failing_minute_index"]
        summ["episodes"][row["episode_id"]] = {
            "mw": row["scenario"]["mw"], "minutes": [int(m[0]), int(m[-1])], "complete": res.meta["complete"],
            "all_ok": c["all_ok"], "share_minutes_ok": c["share_minutes_ok"], "share_cells_ok": c["share_cells_ok"],
            "max_se": c["max_se"], "first_failing_minute": None if first is None else int(m[first]),
            "n_stages": len(res.meta["stages"]), "seconds": round(time.time() - t0, 1),
            "stages": res.meta["stages"]}
        summ_path.write_text(json.dumps(summ, indent=1))
        log(f"{row['episode_id']}: certificate all_ok={c['all_ok']} minutes ok {c['share_minutes_ok']:.3f} "
            f"max SE {c['max_se']:.4f} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
