#!/usr/bin/env python3
"""V3's task selection (decided 2026-12-29), run once after the final joined labels and after the calibration gates
have run on every labelled task (selecting first would skew them).

The rule, on each task's idle regret over its scored minutes (``R_idle``: the regret of level 0 in every zone, from
the session's first page to the horizon, so V3's minute-2 cut applies; ``tsunamisim_v2.regret``), and on nothing
else (no model result, no outcome):

- **Main set:** the tasks where doing nothing scores at most 0.3, that is R_idle >= 0.7 (``regret.in_main_set``).
  The others are dropped from the main set.
- **Quiet tasks:** drawn from the dropped tasks, 5 % of the final count (main + quiet), so that an agent is also
  trained and checked on a truly quiet day. The total is round(K x 5 / 95) for K main tasks over every season, split
  between the seasons in proportion to their main counts (largest remainders, ties in the order given). Within a
  season the dropped tasks are ranked by SHA-256 of "<seed>|<season>|<episode id>" and the first ones taken, so the
  draw depends only on the recorded seed and the set of ids. A season with too few dropped tasks gives what it has;
  the shortfall is reported, not moved to another season.

Quiet tasks are in the training mix and are flagged only here and in the scoring files (score-logs, report): the
selection file is hidden, and nothing the agent sees (the season's root, the task bundle) carries the flag or says
that tasks were selected. Their scores are reported in their own row, never in the headline.

Only labelled tasks are selected: an episode without a label (built with V2_SKIP_ORACLE=1 and not labelled) is left
out and counted (``n_unlabelled``). On a season with the seismic desk every label must be a joined one (its meta names
the seismic term); a gauge-only label there is refused, not used.

Writes the selection (hidden: <labels>/selection.json or --out) and, with --tasks-out DIR, one plain list of task
ids per season (main and quiet together, in index order, no flag) for ``scripts/desk_tasks.py --events``.

**The cut (``v3-tasksel-2``, decided 2027-01-02; docs/v3/model-runs.md, "The cut at R_idle 3").** ``--cut FILE``
applies one more rule to the first selection's frozen file: a main task stays only if its R_idle, as that file
recorded it (label A's), is at least 3 (``MAIN_CUTOFF_2``). Every quiet task stays as drawn; there is no new draw and
nothing is added back. The first file is left as it is; the new one names it by version and SHA-256. The cutoff was
added after the labels' noise was measured and before any model played a task.

Usage:
  .venv/bin/python -I scripts/v3_select_tasks.py --seasons DIR [DIR ...] --seed N --out FILE [--tasks-out DIR]
  .venv/bin/python -I scripts/v3_select_tasks.py --cut FIRST_SELECTION --out FILE [--tasks-out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v2_season_report as SR

from tsunamisim_core import data as D
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

SELECTION_VERSION = "v3-tasksel-1"
QUIET_SHARE = 0.05
CUT_VERSION = "v3-tasksel-2"
MAIN_CUTOFF_2 = 3.0          # v3-tasksel-2: a main task stays at R_idle >= 3 (label A's, as the first file recorded it)


def label_of(season_dir: Path, mrow: dict) -> Path | None:
    """The episode's final label (``v2_season_report.oracle_path``), or None when it has none yet. An eval key
    (``evalkey/``) is never used here: the selection is made on the release's labels, before any key exists."""
    ref = season_dir / "refined" / f"{mrow['episode_id']}.npz"
    if mrow.get("oracle") is None and not (ref.exists() and O.read_result(ref).meta.get("complete")):
        return None
    return SR.oracle_path(season_dir, mrow, evalkey=False)


def scored_idle_regret(season_dir: Path, mrow: dict, joined: bool = False) -> float:
    """The task's R_idle over its scored minutes, from its final label (``label_of``). ``joined``: the season has the
    seismic desk, so the label must carry the seismic term."""
    path = label_of(season_dir, mrow)
    if path is None:
        raise ValueError(f"{mrow['episode_id']}: no label")
    res = O.read_result(path)
    if joined and not res.meta.get("seismic"):
        raise SystemExit(f"{mrow['episode_id']}: the season has the seismic desk but its label has no seismic term: "
                         "not a final joined label")
    zones = D.load_zones(season_dir / "root")
    if [z["zone_id"] for z in zones] != res.zone_ids:
        raise ValueError(f"{mrow['episode_id']}: zones.json order differs from the oracle's zones")
    ec = res.ec(O.Weights.from_zones(zones, res.zone_ids))
    k = SR.session_cut(season_dir / "root", mrow["episode_id"], res)
    return SR.idle_regret(ec[:, :, k:])


def quiet_quotas(kept: dict[str, int], share: float = QUIET_SHARE) -> dict[str, int]:
    """Quiet tasks per season: the total round(K share / (1 - share)) for K main tasks (half up), split in proportion
    to each season's main count by largest remainders (ties in the order of ``kept``)."""
    k_all = sum(kept.values())
    if k_all == 0:
        return dict.fromkeys(kept, 0)
    total = math.floor(k_all * share / (1.0 - share) + 0.5)
    exact = {s: total * k / k_all for s, k in kept.items()}
    q = {s: math.floor(x) for s, x in exact.items()}
    order = sorted(kept, key=lambda s: (-(exact[s] - q[s]), list(kept).index(s)))
    for s in order[:total - sum(q.values())]:
        q[s] += 1
    return q


def draw_rank(seed: int, season: str, episode_id: str) -> str:
    return hashlib.sha256(f"{int(seed)}|{season}|{episode_id}".encode()).hexdigest()


def select(r_idle: dict[str, dict[str, float]], seed: int, index: dict[str, dict[str, int]] | None = None) -> dict:
    """The selection from {season: {episode id: R_idle}} (seasons in the order given) and the recorded seed."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("the seed must be a non-negative integer")
    kept = {s: [e for e, r in v.items() if RG.in_main_set(r)] for s, v in r_idle.items()}
    dropped = {s: [e for e, r in v.items() if not RG.in_main_set(r)] for s, v in r_idle.items()}
    quota = quiet_quotas({s: len(v) for s, v in kept.items()})
    seasons, tasks = [], {}
    for s, v in r_idle.items():
        quiet = set(sorted(dropped[s], key=lambda e: draw_rank(seed, s, e))[:quota[s]])
        sets = {e: "main" if e in set(kept[s]) else "quiet" if e in quiet else "dropped" for e in v}
        idx = (index or {}).get(s, {})
        tasks[s] = sorted(({"episode_id": e, **({"index": idx[e]} if e in idx else {}), "R_idle": float(r),
                            "set": sets[e]} for e, r in v.items()), key=lambda t: (t.get("index", 0), t["episode_id"]))
        seasons.append({"season": s, "n_labelled": len(v), "n_main": len(kept[s]), "n_dropped": len(dropped[s]),
                        "quiet_quota": quota[s], "n_quiet": len(quiet), "shortfall": quota[s] - len(quiet)})
    n_main = sum(x["n_main"] for x in seasons)
    n_quiet = sum(x["n_quiet"] for x in seasons)
    return {"selection_version": SELECTION_VERSION, "score_version": RG.SCORE_VERSION,
            "rule": {"main": f"R_idle >= {RG.IDLE_CUTOFF} (idle scores at most 0.3)", "idle_floor": RG.IDLE_FLOOR,
                     "quiet_share_of_final": QUIET_SHARE, "quiet_draw": "sha256(seed|season|episode id), lowest first",
                     "uses": "R_idle from the final joined labels only (no model result, no outcome)"},
            "seed": int(seed), "n_main": n_main, "n_quiet": n_quiet, "n_final": n_main + n_quiet,
            "quiet_share": n_quiet / (n_main + n_quiet) if n_main + n_quiet else None,
            "shortfall": sum(x["shortfall"] for x in seasons), "seasons": seasons, "tasks": tasks}


def cut_selection(first: dict, first_sha256: str, cutoff: float = MAIN_CUTOFF_2) -> dict:
    """``v3-tasksel-2`` from the first selection's file (``select``'s output) and its SHA-256: a main task whose
    recorded R_idle is under ``cutoff`` leaves the main set ("dropped", ``cut`` true); every other task keeps its
    set. The seed, the quiet draw and the seasons are the first file's."""
    if first.get("selection_version") != SELECTION_VERSION:
        raise ValueError(f"the cut applies to a {SELECTION_VERSION} file, not {first.get('selection_version')!r}")
    if first.get("score_version") != RG.SCORE_VERSION:
        raise ValueError(f"the first selection was made for score version {first.get('score_version')!r}")
    if not cutoff >= RG.IDLE_CUTOFF:
        raise ValueError(f"the cutoff {cutoff} is below the first selection's {RG.IDLE_CUTOFF}")
    tasks, seasons = {}, []
    for x in first["seasons"]:
        s = x["season"]
        out = []
        for t in first["tasks"][s]:
            if t["set"] == "main" and float(t["R_idle"]) < cutoff:
                out.append({**t, "set": "dropped", "cut": True})
            else:
                out.append(dict(t))
        tasks[s] = out
        n = {k: sum(1 for t in out if t["set"] == k) for k in ("main", "quiet", "dropped")}
        seasons.append({**{k: v for k, v in x.items() if k not in ("n_main", "n_dropped")}, "n_main": n["main"],
                        "n_dropped": n["dropped"], "n_cut": sum(1 for t in out if t.get("cut")),
                        "n_main_first": x["n_main"]})
        if n["quiet"] != x["n_quiet"]:
            raise ValueError(f"{s}: the quiet tasks changed ({x['n_quiet']} -> {n['quiet']})")
    n_main = sum(x["n_main"] for x in seasons)
    n_quiet = sum(x["n_quiet"] for x in seasons)
    rule = {**first["rule"],
            "main": f"R_idle >= {cutoff:g} under the first selection's labels (label A), as its file recorded it",
            "quiet": "the first selection's quiet tasks, all kept as drawn: no new draw, nothing added back",
            "quiet_share_of_final": None,
            "cut": (f"added on 2027-01-02, after the labels' noise was measured and before any model played a task; "
                    f"main tasks from {RG.IDLE_CUTOFF} to {cutoff:g} leave the main set")}
    return {"selection_version": CUT_VERSION, "score_version": first["score_version"], "rule": rule,
            "parent": {"selection_version": first["selection_version"], "sha256": first_sha256},
            "seed": first["seed"], "n_main": n_main, "n_quiet": n_quiet, "n_final": n_main + n_quiet,
            "quiet_share": n_quiet / (n_main + n_quiet) if n_main + n_quiet else None,
            "shortfall": first.get("shortfall"), "n_cut": sum(x["n_cut"] for x in seasons), "seasons": seasons,
            "tasks": tasks}


def training_ids(selection: dict, season: str) -> list[str]:
    """The season's task ids for the task bundle: main and quiet together, in index order, nothing else."""
    return [t["episode_id"] for t in selection["tasks"][season] if t["set"] in ("main", "quiet")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seasons", nargs="+", help="the final seasons' directories, in order")
    ap.add_argument("--seed", type=int, help="the recorded seed of the quiet draw")
    ap.add_argument("--cut", default=None, help=f"the first selection's file: write {CUT_VERSION} from it")
    ap.add_argument("--out", required=True, help="the selection's JSON file (hidden: never published to agents)")
    ap.add_argument("--tasks-out", default=None, help="a directory for <season>.txt task-id lists")
    a = ap.parse_args()
    if a.cut:
        if a.seasons or a.seed is not None:
            ap.error("--cut takes the first selection's file alone (no --seasons, no --seed)")
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists: the cut writes a new file and never replaces one")
        b = Path(a.cut).read_bytes()
        out = cut_selection(json.loads(b), hashlib.sha256(b).hexdigest())
        Path(a.out).write_bytes(E.dumps(out, indent=1))
        if a.tasks_out:
            Path(a.tasks_out).mkdir(parents=True, exist_ok=True)
            for s in out["tasks"]:
                (Path(a.tasks_out) / f"{s}.txt").write_text("\n".join(training_ids(out, s)) + "\n")
        SR.log(json.dumps({k: out[k] for k in ("n_main", "n_quiet", "n_final", "quiet_share", "n_cut")}))
        for x in out["seasons"]:
            SR.log(json.dumps({k: x[k] for k in ("season", "n_main_first", "n_cut", "n_main", "n_quiet")}))
        return 0
    if not a.seasons or a.seed is None:
        ap.error("--seasons and --seed are needed (or --cut)")
    r_idle, index, unlabelled = {}, {}, {}
    for d in map(Path, a.seasons):
        man = SR.load_manifest(d)
        name = man["season"]["season"]
        if name in r_idle:
            raise SystemExit(f"season {name} given twice")
        joined = bool(man["season"].get("seismic"))     # the season's definition names the seismic desk
        have = [m for m in man["episodes"] if label_of(d, m) is not None]
        unlabelled[name] = len(man["episodes"]) - len(have)
        r_idle[name] = {m["episode_id"]: scored_idle_regret(d, m, joined) for m in have}
        index[name] = {m["episode_id"]: m["index"] for m in have}
        SR.log(f"{name}: {len(have)} labelled tasks, {unlabelled[name]} without a label (left out)")
    out = select(r_idle, a.seed, index)
    for x in out["seasons"]:
        x["n_unlabelled"] = unlabelled[x["season"]]
    Path(a.out).write_bytes(E.dumps(out, indent=1))
    if a.tasks_out:
        Path(a.tasks_out).mkdir(parents=True, exist_ok=True)
        for s in r_idle:
            (Path(a.tasks_out) / f"{s}.txt").write_text("\n".join(training_ids(out, s)) + "\n")
    SR.log(json.dumps({k: out[k] for k in ("n_main", "n_quiet", "n_final", "quiet_share", "shortfall")}))
    for x in out["seasons"]:
        SR.log(json.dumps(x))
    return 0


if __name__ == "__main__":
    sys.exit(main())
