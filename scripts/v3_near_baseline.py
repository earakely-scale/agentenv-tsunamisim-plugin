#!/usr/bin/env python3
"""A simple baseline that knows the arrival times (``near3-1``), published beside R0-R3 (decided 2027-01-02;
docs/v3/model-runs.md, "A baseline that knows the arrival times").

The policy: level 3 (a warning) in every zone whose true first arrival comes within 3 h of the origin (R2's "near",
taken from the truth instead of the tool's ETA), from the first minute a product can count (R1's: the session's
first page plus one minute, so minute 4 with the seismic desk), never cancelled; level 0 everywhere else. It is
scored like every reference, ``regret.task_score`` over the scored minutes, under the task's published label (the
eval key where there is one). Because it takes the arrival times from the truth, an agent that had to estimate them
would do a little worse. Model results on simulated tasks are shown beside it, on the same tasks, so that a score
near this baseline is not read as skill.

Usage:
  .venv/bin/python -I scripts/v3_near_baseline.py --seasons DIR [DIR ...] --selection FILE --held-out SEASON ... \\
      --out FILE [--tasks FILE] [--workers N]

``--selection``: the (hidden) selection file; its main and quiet tasks are scored. ``--tasks``: a JSON list of
[season, episode id, set] to score instead (the models' tasks, for instance). Writes, per season and pooled
(training, held out, all) and for each set, the baseline's n, mean, standard error and share above 0.8 (``N3``), and
the same for R0-R3 from the play rows on the same tasks, where a row was played on the label used; no id, no seed.
Self-check: the same levels in every zone must give R1's play-row score wherever that row was played on the label
used (``self_check``, at most 1e-9).
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
import v2_season_report as SR

from tsunamisim_core import data as D
from tsunamisim_core import scoring
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

VERSION = "near3-1"
NAME = "near zones only, level 3 (true arrival times)"
NEAR_S = 3 * 3600.0
LEVEL = 3
SETS = ("main", "quiet")
REFS = ("R0", "R1", "R2", "R3")


def near_levels(res: O.OracleResult, zone_ids: list[str], truth: dict | None, k: int,
                everywhere: bool = False) -> tuple[np.ndarray, int]:
    """The levels [Z, T] on the label's minutes: LEVEL from index k + 1 (R1's first counted minute) in the zones whose
    true first arrival is within NEAR_S of the origin (every zone with ``everywhere``: R1's levels), 0 elsewhere."""
    tz = np.asarray(scoring.truth_arrays(zone_ids, truth, res.horizon)["tz"], np.float64)
    near = np.ones(len(zone_ids), bool) if everywhere else np.isfinite(tz) & (tz - res.origin < NEAR_S)
    lv = np.zeros((len(zone_ids), res.t_grid.size), np.int8)
    lv[near, k + 1:] = LEVEL
    return lv, int(near.sum())


def score_task(season_dir: Path, mrow: dict) -> dict:
    """The baseline's regret and score on one task, under its published label; the R1 self-check where it applies."""
    root, eid = season_dir / "root", mrow["episode_id"]
    res = O.read_result(SR.oracle_path(season_dir, mrow))
    zones = D.load_zones(root)
    zone_ids = [z["zone_id"] for z in zones]
    if zone_ids != res.zone_ids:
        raise ValueError(f"{eid}: zones.json order differs from the oracle's zones")
    ec = res.ec(O.Weights.from_zones(zones, zone_ids))
    k = SR.session_cut(root, eid, res)
    cut, r_idle = SR.idle_regret(ec[:, :, :k]), SR.idle_regret(ec[:, :, k:])
    truth = D.load_truth(root, eid)
    lv, n_near = near_levels(res, zone_ids, truth, k)
    r = RG.regret_of_levels(ec, lv)["R"]
    out = {"R": float(r - cut), "score": float(RG.task_score(max(r - cut, 0.0), r_idle)["score"]), "n_near": n_near,
           "label_version": res.meta.get("label_version")}
    rp = season_dir / "rows" / f"{eid}.json"
    if rp.exists():
        row = json.loads(rp.read_text())
        if row.get("label_version") == res.meta.get("label_version"):
            out["refs"] = {q: float(row["policies"][q]["score"]) for q in REFS if q in row["policies"]}
            if "R1" in row["policies"]:
                r1 = RG.regret_of_levels(ec, near_levels(res, zone_ids, truth, k, everywhere=True)[0])["R"]
                out["self_R1"] = abs(float(RG.task_score(max(r1 - cut, 0.0), r_idle)["score"]) - out["refs"]["R1"])
    return out


def _job(job: tuple) -> tuple:
    sd, se, eid, sset = job
    mrow = json.loads((Path(sd) / "manifest.d" / f"{eid}.json").read_text())
    return se, sset, score_task(Path(sd), mrow)


def stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, np.float64)
    return {"n": int(a.size), "mean": float(a.mean()),
            "se": float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else None,
            "share_gt_0.8": float(np.mean(a > 0.8))}


def summarise(results: list[tuple], held_out: list[str]) -> dict:
    seasons = sorted({se for se, _, _ in results})
    groups = {"training": [s for s in seasons if s not in held_out], "held_out": [s for s in seasons if s in held_out],
              "all": seasons}
    selfs = [r["self_R1"] for _, _, r in results if "self_R1" in r]
    out = {"version": VERSION, "policy": NAME, "n_tasks": len(results),
           "labels": sorted({str(r["label_version"] or "label") for _, _, r in results}),
           "self_check": {"n": len(selfs), "max": max(selfs) if selfs else None,
                          "ok": bool(selfs) and max(selfs) <= 1e-9},
           "near_zones_mean": {s: float(np.mean([r["n_near"] for se, _, r in results if se == s])) for s in seasons},
           "seasons": {s: {t: table([r for se, st, r in results if se == s and st == t]) for t in SETS}
                       for s in seasons},
           "pooled": {g: {t: table([r for se, st, r in results if se in ss and st == t]) for t in SETS}
                      for g, ss in groups.items() if ss}}
    return out


def table(rs: list[dict]) -> dict:
    """The baseline's statistics over these tasks, and each reference's over those of them with its play row."""
    return {"N3": stats([r["score"] for r in rs]),
            **{q: stats([r["refs"][q] for r in rs if q in r.get("refs", {})]) for q in REFS}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seasons", nargs="+", required=True, type=Path)
    ap.add_argument("--selection", type=Path)
    ap.add_argument("--tasks", type=Path)
    ap.add_argument("--held-out", nargs="*", default=[])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    if (a.selection is None) == (a.tasks is None):
        ap.error("give one of --selection and --tasks")
    dirs = {p.name: p for p in a.seasons}
    if a.selection is not None:
        sel = json.loads(a.selection.read_text())
        jobs = [(str(dirs[se]), se, t["episode_id"], t["set"]) for se in dirs for t in sel["tasks"][se]
                if t["set"] in SETS]
    else:
        jobs = [(str(dirs[se]), se, eid, st) for se, eid, st in json.loads(a.tasks.read_text())]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            results = pool.map(_job, jobs, chunksize=4)
    else:
        results = [_job(j) for j in jobs]
    out = summarise(results, a.held_out)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"n_tasks": out["n_tasks"], "self_check": out["self_check"],
                      "main": {g: round(v["main"]["N3"].get("mean", float("nan")), 4) for g, v in out["pooled"].items()}}))
    return 0 if out["self_check"]["ok"] or not out["self_check"]["n"] else 2


if __name__ == "__main__":
    sys.exit(main())
