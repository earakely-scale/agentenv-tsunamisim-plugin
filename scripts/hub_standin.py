#!/usr/bin/env python3
"""STAND-IN data for a dry run of the Hugging Face builders with a seismic desk. Nothing here is data or a result, and
nothing is uploaded: a toy season of made-up tides, waves and seismograms, and one scripted player (no model, no
network), written under build/standin.

    .venv/bin/python scripts/hub_standin.py
    .venv/bin/python scripts/hub_dataset.py --config hub/v3/dryrun.json --allow-placeholders --no-data --out build/dry-dataset
    .venv/bin/python scripts/hub_space.py --config hub/v3/dryrun.json --allow-placeholders --out build/dry-space

hub/v3/dryrun.json labels everything built from it DRY RUN; the seismograms say STAND-IN and a release build refuses
them."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("src", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / d))


class Scripted:
    """The stand-in player: warns the first zones early, extends the list once, cancels late, else stands by."""

    def __init__(self, zones: list[str]):
        self.plan = {0: dict.fromkeys(zones[:4], 1), 2: {**dict.fromkeys(zones[:4], 2), **dict.fromkeys(zones[4:12], 1)},
                     9: dict.fromkeys(zones[4:12], 0), 12: dict.fromkeys(zones[:4], 0)}
        self.n = 0

    def call(self, method, path, payload=None, stats=None):
        self.n += 1
        done = sum(1 for m in payload["messages"] if m["role"] == "assistant")
        calls = [("issue_product", {"levels": self.plan[done], "headline": "stand-in product"})] if done in self.plan else []
        calls.append(("stand_by", {}))
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{self.n}_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls)]}
        return ({"choices": [{"message": msg, "finish_reason": "tool_calls"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5}}, {})


def build(out: Path, episodes: int = 2) -> dict:
    from fixtures import v2_season_toy as T
    from fixtures import v3_seismic_toy as Q
    from fixtures.common import STUB_FORECAST

    from tsunamisim_core import data as D

    if out.exists():
        if not (out / "STAND-IN").exists():
            raise SystemExit(f"{out} exists and is not a stand-in folder: not touched")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "STAND-IN").write_text("Made-up data for testing the builders. Not data, not a result.\n")
    rep, gen, run_mod = (T.load_script(n) for n in ("v2_season_report", "v2_generate_season", "run_episode"))
    store, darts = T.make_store(out / "greens.npz")
    T.make_catalogue(store, out / "cat.npz")
    cfg = T.season_config(gen, out, out / "cat.npz", store)
    gen.generate(cfg, 0, episodes, 1, pool=T.ToyPool(darts))
    man = gen.merge(cfg.dir)
    rep.play(cfg.dir, ("R0", "R3", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    (cfg.dir / "report.json").write_text(json.dumps(rep.report(cfg.dir)))
    Q.add_seismograms(cfg.dir)
    runs = out / "runs" / "standin"
    (runs / "episodes").mkdir(parents=True)
    zones = [z["zone_id"] for z in D.load_zones(cfg.dir / "root") if z["zone_id"]]
    a = argparse.Namespace(
        model="scripted/stand-in", base_url="http://localhost:9/v1", reasoning_effort="high", temperature=None,
        max_completion_tokens=None, timeout=5.0, retries=0, no_echo=False, drop_unsupported_params=False,
        data_root=str(cfg.dir / "root"), forecast_module=STUB_FORECAST, max_turns=60, max_tool_calls=None, policy=None,
        ssm_param=None, aws_profile=None, aws_region=None, nudges=0, cache_control="auto", world="auto")
    for m in man["episodes"]:
        eid = m["episode_id"]
        run_mod.run_one(eid, a, runs, "standin", run_mod.ModelDriver(a, client=Scripted(zones)))
        p = runs / "episodes" / f"{eid}.standin.json"
        p.write_text(json.dumps(Q.seismic_calls(cfg.dir, json.loads(p.read_text())), indent=1))
    return {"season": str(cfg.dir), "runs": str(runs), "episodes": len(man["episodes"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "build" / "standin"))
    ap.add_argument("--episodes", type=int, default=2)
    args = ap.parse_args()
    print(json.dumps(build(Path(args.out), args.episodes)))
