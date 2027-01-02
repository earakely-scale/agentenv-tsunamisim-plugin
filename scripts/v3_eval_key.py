#!/usr/bin/env python3
"""The eval set's key, ``evalkey-1`` (docs/v3/model-runs.md, "The cut at R_idle 3, and an eval key from eight
labels"; ``tsunamisim_v2.evalkey``), for one season's picks:

- ``label``: the picks' labels, ``--labels`` of 0-7 (all by default), each with its own seed and top-up streams at
  label A's budgets, by the label code unchanged (``v2_generate_season.label_episode``). Each label gets its own
  directory ``OUT/<episode id>/L<j>`` (the season's entries linked, the label's outputs left out, the pick's manifest
  row without its ``oracle`` entry). ``--reproduce-a`` also remakes label A itself, with the release's seed and
  streams, into ``OUT/<episode id>/A``. The labels go to a fork pool of ``--workers``, longest first (label A's
  seconds), forked from a parent that loaded and checked the inputs once.
- ``average``: each pick's key, the mean of its 8 labels, written to ``<season>/evalkey/<episode id>.npz`` (never over
  an existing file).
- ``rows``: each pick's play row played again on its key (``v2_season_report.play_episode``), to ``--out``.
- ``check``: the key's check on the halves (labels 0-3 against 4-7), and the readers' agreement: score-logs and the
  grader, reading the key, give the check's R_idle and R3's score (a difference is a fault, not a failure).

Picks (hidden): the eval-set pick file ({"seasons": {season: {"main": [...], "quiet": [...]}}}, each entry with
``episode_id`` and ``index``). Seeds (hidden): {"evalkey_seed": S}. Run ``label`` from the code checkout with the
label job's environment (one thread per worker, TSUNAMISIM_CODE_COMMIT set to the checkout's commit).

Usage:
  python -I scripts/v3_eval_key.py label   --season DIR --picks FILE --seeds FILE --out DIR [--labels 0,1]
                                           [--reproduce-a] [--only ID] [--workers N] [--stats FILE]
  python -I scripts/v3_eval_key.py average --season DIR --picks FILE --runs DIR
  python -I scripts/v3_eval_key.py rows    --season DIR --picks FILE --out DIR
  python -I scripts/v3_eval_key.py check   --season DIR --picks FILE --runs DIR --out FILE [--summary FILE]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import v2_generate_season as G
import v2_season_report as SR

from tsunamisim_core import data as D
from tsunamisim_core import references as REF
from tsunamisim_core.logs import episode_log
from tsunamisim_core.session import Session
from tsunamisim_v2 import evalkey as EK
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

LEAVE_OUT = {"manifest.d", "manifest.json", "oracle", "timing", "refined", "rows", "logs", "report.json", "sbc.json",
             "season.json", EK.DIR}
TOL = 1e-9


def picks_of(path: Path, season: str) -> list[dict]:
    """The season's picks in list order: {episode_id, index, set}."""
    d = json.loads(Path(path).read_text())
    s = (d.get("seasons") or {}).get(season)
    if s is None:
        raise SystemExit(f"the pick file has no season {season}")
    return ([{"episode_id": p["episode_id"], "index": int(p["index"]), "set": "main"} for p in s.get("main", [])]
            + [{"episode_id": p["episode_id"], "index": int(p["index"]), "set": "quiet"} for p in s.get("quiet", [])])


def manifest_row(sd: Path, eid: str) -> dict:
    return json.loads((sd / "manifest.d" / f"{eid}.json").read_text())


def member_path(runs: Path, eid: str, j: int) -> Path:
    return runs / eid / f"L{j}" / "oracle" / f"{eid}.npz"


# ---------------------------------------------------------------- label

_P: dict = {}


def _one(job: tuple) -> dict:
    """In a forked worker: one label of one pick (label j, or label A itself when j is None)."""
    eid, index, j, d = job
    t0 = time.time()
    try:
        cfg = G.season_config(Path(d))
        if j is None:
            row = G.label_episode(cfg, _P["ph"], index)
        else:
            with EK.label_streams(G, cfg.season, index, _P["master"], j):
                row = G.label_episode(cfg, _P["ph"], index)
        res = O.read_result(Path(d) / row["oracle"]["path"])
        ze = res.meta.get("zone_engine") or {}
        return {"j": j, "ok": True, "seconds": round(time.time() - t0, 1), "topups": ze.get("topups"),
                "draws": ze.get("draws"), "maxrss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                             / 1048576, 3), "_eid": eid}
    except Exception as e:  # noqa: BLE001
        return {"j": j, "ok": False, "seconds": round(time.time() - t0, 1), "_eid": eid,
                "error": f"{type(e).__name__}: {str(e)[:300]}"}


def label(a) -> int:
    sd, out = Path(a.season), Path(a.out)
    cfg_a = G.season_config(sd)
    picks = picks_of(Path(a.picks), cfg_a.season)
    if a.only:
        picks = [p for p in picks if p["episode_id"] == a.only]
        if not picks:
            raise SystemExit("--only names no pick of this season")
    labels = list(range(EK.N_LABELS)) if a.labels is None else [int(x) for x in a.labels.split(",")]
    master = int(json.loads(Path(a.seeds).read_text())["evalkey_seed"])
    if out.exists():
        raise SystemExit(f"{out} exists: each run of labels gets a new directory")
    jobs, secs = [], {}
    for p in picks:
        row_a = manifest_row(sd, p["episode_id"])
        if row_a.get("oracle") is None:
            raise SystemExit(f"{p['episode_id']}: label A missing")
        secs[p["episode_id"]] = float(O.read_result(SR.oracle_path(sd, row_a, evalkey=False)).meta.get("seconds") or 0)
        for j in ([None] if a.reproduce_a else []) + labels:
            d = out / p["episode_id"] / ("A" if j is None else f"L{j}")
            d.mkdir(parents=True)
            for q in sd.iterdir():
                if q.name not in LEAVE_OUT and not q.name.startswith(("full", "joined", "report_", "sbc_")):
                    (d / q.name).symlink_to(q)
            (d / "season.json").write_bytes((sd / "season.json").read_bytes())
            (d / "manifest.d").mkdir()
            (d / "manifest.d" / f"{p['episode_id']}.json").write_text(json.dumps({**row_a, "oracle": None}))
            jobs.append((p["episode_id"], p["index"], j, str(d)))
    t0 = time.time()
    cfg0 = G.season_config(Path(jobs[0][3]))
    sj = json.loads((sd / "season.json").read_text())
    now = G.season_json(cfg0)["input_sha256"]
    bad = sorted(k for k in set(now) | set(sj["input_sha256"]) if now.get(k) != sj["input_sha256"].get(k))
    if bad:
        raise SystemExit(f"inputs differ from season.json's: {bad}")
    os.environ.pop("V2_SKIP_ORACLE", None)
    G.check_oracle_inputs(cfg0, now["store"])
    ph = G.Physics(cfg0)
    if cfg0.seismic:
        G.seismic_setup(cfg0, ph)
    zp = getattr(ph, "zprior", None)
    if zp is not None:
        from tsunamisim_v2 import integrated as INT

        INT.zone_summary(zp, 1440.0)
    _P.update(ph=ph, master=master)
    inputs_s = round(time.time() - t0, 1)
    jobs.sort(key=lambda jb: (-secs[jb[0]], -1 if jb[2] is None else jb[2]))
    done = []
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_one, jobs):
            done.append(r)
            print(json.dumps({"done": len(done), "of": len(jobs), "ok": r["ok"], "seconds": r["seconds"],
                              **({"error": r["error"]} if not r["ok"] else {})}), flush=True)
    pos = {p["episode_id"]: k for k, p in enumerate(picks)}
    stats = {"season": cfg_a.season, "version": EK.VERSION, "n_picks": len(picks), "labels": labels,
             "reproduce_a": bool(a.reproduce_a), "workers": a.workers, "inputs_s": inputs_s,
             "wall_s": round(time.time() - t0, 1), "n_jobs": len(jobs), "n_ok": sum(r["ok"] for r in done),
             "runs": sorted(({"pick": pos[r["_eid"]], **{k: v for k, v in r.items() if k != "_eid"}} for r in done),
                            key=lambda r: (r["pick"], -1 if r["j"] is None else r["j"]))}
    if a.stats:
        Path(a.stats).write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("season", "n_jobs", "n_ok", "wall_s", "inputs_s")}))
    return 0 if stats["n_ok"] == len(jobs) else 1


# ---------------------------------------------------------------- average

def members(runs: Path, eid: str, js) -> tuple[list[O.OracleResult], list[str]]:
    ps = [member_path(runs, eid, j) for j in js]
    miss = [p for p in ps if not p.exists()]
    if miss:
        raise SystemExit(f"{eid}: {len(miss)} label(s) missing, e.g. {miss[0].parent.parent.name}")
    return [O.read_result(p) for p in ps], [EK.sha256_file(p) for p in ps]


def average(a) -> int:
    sd, runs = Path(a.season), Path(a.runs)
    season = G.season_config(sd).season
    picks = picks_of(Path(a.picks), season)
    for p in picks:
        if EK.key_path(sd, p["episode_id"]).exists():
            raise SystemExit(f"{p['episode_id']}: a key exists already; a key is written once")
    (sd / EK.DIR).mkdir(exist_ok=True)
    for k, p in enumerate(picks):
        ms, shas = members(runs, p["episode_id"], range(EK.N_LABELS))
        key = EK.average(ms, shas)
        O.write_result(EK.key_path(sd, p["episode_id"]), key)
        print(json.dumps({"pick": k, "set": p["set"], "n_labels": key.meta["n_labels"],
                          "members_differ": key.meta["members_differ"]}), flush=True)
    return 0


# ---------------------------------------------------------------- rows

def rows(a) -> int:
    sd, out = Path(a.season), Path(a.out)
    season = G.season_config(sd).season
    out.mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(picks_of(Path(a.picks), season)):
        mrow = manifest_row(sd, p["episode_id"])
        if SR.oracle_path(sd, mrow) != EK.key_path(sd, p["episode_id"]):
            raise SystemExit(f"{p['episode_id']}: no key to play on")
        row = SR.play_episode(sd, mrow)
        if row.get("label_version") != EK.VERSION:
            raise SystemExit(f"{p['episode_id']}: the row was not played on the key")
        (out / f"{p['episode_id']}.json").write_bytes(E.dumps(row, indent=1))
        print(json.dumps({"pick": k, "set": p["set"], "R_idle": round(row["R_idle"], 6)}), flush=True)
    return 0


# ---------------------------------------------------------------- check

def session_levels(root: Path, eid: str, name: str, opath: Path, zids: list[str], t_grid) -> tuple[np.ndarray, dict,
                                                                                                    Session]:
    s = Session(eid, root, {})
    REF.run_policy(s, SR.make_policy(name, opath))
    lg = episode_log(s, name, "v2-season", score=True)
    return RG.levels_from_log(lg, zids, t_grid), lg, s


def check_pick(sd: Path, runs: Path, p: dict) -> dict:
    from agentenv_tsunamisim.grading import main_score

    eid = p["episode_id"]
    root = sd / "root"
    mrow = manifest_row(sd, eid)
    kp = EK.key_path(sd, eid)
    key = O.read_result(kp)
    faults = []
    if not EK.is_key(key):
        faults.append("the key is not a complete key")
    if SR.oracle_path(sd, mrow) != kp:
        faults.append("score-logs does not read the key")
    ms, shas = members(runs, eid, range(EK.N_LABELS))
    if [m["sha256"] for m in key.meta.get("members", [])] != shas:
        faults.append("the key's member hashes differ from the labels'")
    h1, h2 = (EK.average([ms[j] for j in half]) for half in EK.HALVES)
    full = EK.average(ms)
    if any(not np.array_equal(full.tables[t], key.tables[t]) for t in (*O.TABLE_KEYS, "p_se", "ess")):
        faults.append("the key differs from the labels' mean")
    zones = D.load_zones(root)
    zids = [z["zone_id"] for z in zones]
    if zids != key.zone_ids:
        raise SystemExit(f"{eid}: zones.json order differs from the key's zones")
    w = O.Weights.from_zones(zones, zids)
    ek, e1, e2 = key.ec(w), h1.ec(w), h2.ec(w)
    k = SR.session_cut(root, eid, key)
    lv2, _lg2, _s2 = session_levels(root, eid, "R2", kp, zids, key.t_grid)
    lv3, lg3, s3 = session_levels(root, eid, "R3", kp, zids, key.t_grid)
    out = EK.check(e1, e2, ek, k, lv2, lv3, p["set"])
    # the readers on the key: score-logs' score of R3's log, and the grader's of R3's session
    want = EK.scored(ek, lv3, k)
    sl = SR.score_log(sd, mrow, lg3)
    g = main_score(s3, sd / EK.DIR)
    for name, got in (("score-logs", sl), ("grader", g)):
        if abs(got["R_idle"] - out["r_idle"]["key"]) > TOL or abs(got["score"] - want["score"]) > TOL:
            faults.append(f"{name} on the key gives R_idle {got['R_idle']:.9g} and R3's score {got['score']:.9g}, "
                          f"the check {out['r_idle']['key']:.9g} and {want['score']:.9g}")
    out["readers"] = {"R3_score": want["score"], "score_logs": sl["score"], "grader": g["score"]}
    out["faults"] = faults
    out["topups"] = [m.meta.get("zone_engine", {}).get("topups") for m in ms]
    out["seconds"] = [m.meta.get("seconds") for m in ms]
    return out


def check(a) -> int:
    sd, runs = Path(a.season), Path(a.runs)
    season = G.season_config(sd).season
    picks = picks_of(Path(a.picks), season)
    hidden, summ = [], []
    for k, p in enumerate(picks):
        r = check_pick(sd, runs, p)
        hidden.append({"pick": k, "episode_id": p["episode_id"], "index": p["index"], **r})
        summ.append({"pick": k, **r})
        print(json.dumps({"pick": k, "set": p["set"], "pass": r["pass"], "fail": r["fail"], "faults": r["faults"]}),
              flush=True)
    res = {"season": season, "version": EK.VERSION, "limits": EK.LIMITS, "n": len(picks),
           "n_pass": sum(x["pass"] for x in summ), "n_fault": sum(bool(x["faults"]) for x in summ)}
    Path(a.out).write_text(json.dumps({**res, "picks": hidden}, indent=1))
    if a.summary:
        Path(a.summary).write_text(json.dumps({**res, "picks": summ}, indent=1))
    print(json.dumps(res))
    return 0 if res["n_fault"] == 0 else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("label", "average", "rows", "check"):
        s = sub.add_parser(name)
        s.add_argument("--season", required=True)
        s.add_argument("--picks", required=True)
        if name == "label":
            s.add_argument("--seeds", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--labels", default=None, help="comma-separated label numbers (default: all 8)")
            s.add_argument("--reproduce-a", action="store_true", help="also remake label A itself")
            s.add_argument("--only", default=None, help="one pick's episode id")
            s.add_argument("--workers", type=int, default=1)
            s.add_argument("--stats", default=None)
        elif name in ("average", "check"):
            s.add_argument("--runs", required=True)
        if name == "rows":
            s.add_argument("--out", required=True)
        if name == "check":
            s.add_argument("--out", required=True)
            s.add_argument("--summary", default=None)
    a = ap.parse_args()
    return {"label": label, "average": average, "rows": rows, "check": check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
