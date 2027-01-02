#!/usr/bin/env python3
"""Tier-1 season report (docs/v2/oracle.md): play V1's references and the Bayes policy on a generated season, score
them by regret, and compute the M2 headroom gate and the oracle's calibration checks.

Stages:

  play    for every episode of <season>/manifest.json: V1's Session runs each policy (R0 idle, R1 always-max, R2
          magnitude rule, R3 forecast rule, and "bayes", the oracle's per-minute Bayes action scheduled the way V1's
          clairvoyant reference is); its episode log gives the level matrix; the oracle's tables give its regret.
          One row per episode -> <season>/rows/<episode_id>.json (logs too with --logs).
  report  pooled over the rows -> <season>/report.json: rho(R1), rho(R2), rho(R3) with rho(pi) = sum R(pi) /
          sum R(R0); the gate rho(R3) >= 0.25; the Bayes policy's V1 skill S (scoring.skill); agreement of realised
          with posterior expected cost per policy; the Bayes policy's regret (0 by construction: a check of the
          replay); late p - hit (test 3's statistic at 720, 1,080 and 1,439 min, by threshold, with its
          episode-cluster se: reported, no pass/fail). A season generated with --dry-run is labelled DRY RUN
          everywhere.
  sbc     simulation-based calibration of P(Y >= theta) (oracle.reliability) over --max-n episodes from --start at
          fixed minutes after the origin -> <season>/<name>.json and the per-episode decile sums <name>_bins.npz
          (--name, default sbc; --max-n 500 and --start 0 by default). The season's part of the gate (v2-sbc-3,
          approved 2026-12-26): every judged decile within max(0.03, 4 x its episode-cluster se).
          ``--tables joined`` (V3's joined-oracle gate): the same rule on two tables, minutes 2-3 pooled and minutes
          4-720 pooled (JOINED_TABLES), in place of V2's minutes 5-720, on episodes 500-1499 of the season by default
          (JOINED_START, JOINED_N: 1,000 per final season, decided 2026-12-27); the run records whether its episodes
          are that sample. The default output (V2's one table) is unchanged.
  sbc-pool  the pooled part of the gate over several seasons' sbc runs (--dirs, one --name): the pooled table of
          their episodes (their decile sums concatenated in the order given, with its own cluster bootstrap) has
          every judged decile within max(0.03, 3 x cluster se), and each season passes its own part -> --to FILE.
          For runs made with ``--tables joined`` every table must pass both parts, and every season's run must be
          the gate's sample (episodes 500-1499); ``--any-sample`` pools other runs (tests, pilots), not a gate
          result.
  pick    episode ids for model runs (scripts/run_episode.py --events): the first --n in manifest order (draws are
          independent, so that is a random sample), optionally only those of some strata (needs play's rows).
  score-logs  the episode logs of a model run (scripts/run_episode.py --data-root <season>/root) scored by regret
          from the season's oracle tables, beside the references' regret on the same episodes (play's rows) and
          V1's realised cost -> <season>/models/<label>.json: per-episode table, rho(model) = sum R(model) /
          sum R(R0) pooled over the model's finished episodes with R0..R3 and bayes on the same rows, V1 skill,
          tokens, cost and wall time, and the awareness probe's REAL/DRILL/OTHER tally when the run asked it
          (run_episode.py --awareness-probe). It warns on logs not played with the current V2 prompt (p6-v2t1).
          A V3 label with the seismic desk starts at minute 2 (integrated.SEIS_T_START_S) and a v3s1 log at minute 3:
          the label's minute 2 is then left out, for the model and for the references alike (``log_minutes``); no
          other difference of minutes is accepted. ``report`` adds every scored model to report.json.

  The main score (v3-score-1, decided 2026-12-29; ``regret.task_score``): per task clip(1 - R / max(R_idle, 1), 0,
  1), R and R_idle over the session's scored minutes. ``play`` rows carry it per policy (with R_idle and the score
  before the clip), ``score-logs`` per log, and both pool it as the mean over tasks. With ``--selection`` (the hidden
  file of scripts/v3_select_tasks.py) the headline pools the main set only and the quiet tasks get their own row,
  never in the headline; without it every task counts as the main set. rho and C stay beside it.

Usage:
  .venv/bin/python -I scripts/v2_season_report.py play --season S [--workers k] [--policies R0,R1,R2,R3,bayes]
  .venv/bin/python -I scripts/v2_season_report.py report --season S [--selection FILE]
  .venv/bin/python -I scripts/v2_season_report.py sbc --season S [--max-n 500] [--start 0] [--name sbc]
        [--tables joined]                              (joined: --max-n 1000 --start 500 by default)
                                                          [--tables joined]
  .venv/bin/python -I scripts/v2_season_report.py sbc-pool --dirs D1,D2,... [--name sbc] --to FILE
  .venv/bin/python -I scripts/v2_season_report.py pick --season S --n 50 [--strata threat,advisory]
  .venv/bin/python -I scripts/v2_season_report.py score-logs --season S --runs runs/<run> [--tag T] [--label L]
        [--selection FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import data as D
from tsunamisim_core import references as REF
from tsunamisim_core import scoring
from tsunamisim_core.logs import episode_log, rescore_log, write_log
from tsunamisim_core.prompt import PROMPT_VERSIONS
from tsunamisim_core.session import Session
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

SEASONS = ROOT / "runs" / "v2" / "seasons"
POLICIES = ("R0", "R1", "R2", "R3", "bayes")
GATE_RHO_R3 = 0.25
REPORT_VERSION = "v2-season-report-4"            # 4: late_p_hit (test 3's statistic, reported, no pass/fail)
P_HIT_MINUTES = (720, 1080, 1439)                 # late_p_hit's minutes after the origin
SBC_VERSION = "v2-sbc-3"                          # 3: the gate approved 2026-12-26 (season part + sbc-pool)
SBC_FLOOR = 0.03                                  # the gate's floor on |gap|
SBC_Z_SEASON = 4.0                                # each season: every judged decile within max(floor, 4 cluster se)
SBC_Z_POOLED = 3.0                                # the pooled seasons: within max(floor, 3 cluster se)
SBC_BOOT = 2000                                   # its draws (seeded: sbc.json is deterministic)
SBC_BAND = (0.3, 0.9)                             # its pooled band of deciles
# V3's joined-oracle gate (the oracle with the seismic desk; docs/v3/seismic_likelihood.md, "Phase 5"): the rule of
# v2-sbc-3 on two tables, the minutes where the seismic posterior can still be spread and the rest (G6's phase-5
# tables), instead of V2's minutes 5-720. Written by ``sbc --tables joined``; V2's default output does not change.
JOINED_TABLES = {"min2-3": (2, 3), "min4-720": (4, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 720)}
# Its sample (decided 2026-12-27): episodes 500-1499 of each final season, 1,000 per season. The gauge-only gate reads
# 0-499 and Tier 2's bank 0-74, so no joined-gate episode has been looked at before the gate.
JOINED_START, JOINED_N = 500, 1000
V2_SBC_N = 500
SCORE_LOGS_VERSION = "v2-score-logs-8"           # 8: the value before the floor at 0 in the table, the count of
#                                                   tasks below 0 (n_below_0) pooled; 7: a v3s1 log is runner-4's
#                                                   (trimmed every 3 turns); 6: a v3s1 log keeps every desk answer as received (runner-3);
#                                                   5: the season's world (v3s1: one exact version set; the documented
#                                                   minute cut a note); 4: the main score; 3: a V3 label's minute 2 cut
# The runner's log version a v3s1 log must carry (scripts/run_episode.py HARNESS_VERSION; the tests keep them equal):
# runner-4 trims the context every 3 turns (it grows in between) and never clears an accepted product's output;
# runner-3, the first to record every seismic desk answer as the agent received it (tsunamisim_core.logs, "shown"),
# trimmed it at every turn. The release model round is played by runner-4 (docs/v3/model-runs.md).
V3_RUNNER = "runner-4"
SHOWN_RUNNER = "runner-3"      # the first runner whose v3s1 logs keep every desk answer as received
# The one label minute score-logs may leave out: minute 2, where a V3 label with the seismic desk starts
# (integrated.SEIS_T_START_S) a minute before the first page of any session (V1's Session, the v3s1 runner and every
# reference alike start at minute 3). Defined in tsunamisim_v2.regret, which the env's grade shares.
CUT_MINUTE_S = RG.CUT_MINUTE_S
V2_PROMPT = PROMPT_VERSIONS["v2t1"]                 # the current V2 prompt (p6-v2t1: no eval awareness)
PROBE_ANSWERS = ("REAL", "DRILL", "OTHER")
FINISHED = ("horizon", "turn_cap", "tool_cap")      # scripts/run_episode.py: an episode that ran to its end


def log(msg: str) -> None:
    print(f"[report] {msg}", flush=True)


class BayesPolicy(REF.Policy):
    """The oracle's per-minute Bayes action, scheduled at the scored minutes (V1's clairvoyant mechanism). Privileged
    like the clairvoyant: it reads the hidden oracle tables, not the tools."""

    name = "bayes"

    def __init__(self, oracle_path: str | Path):
        self.path = Path(oracle_path)

    def act(self, s: Session, wake: dict) -> None:
        if wake["turn"] != 1:
            return
        res = O.read_result(self.path)
        grid = scoring.minute_grid(s.t_start, s.horizon)
        k = minutes_cut(grid, res)
        if k is None:
            raise ValueError(f"{s.event_id}: the oracle's minute grid differs from the session's")
        w = O.Weights.from_zones(s.zones, res.zone_ids)
        L = O.bayes_levels(res.ec(w)[:, :, k:])            # a V3 label's minute 2 comes before the session's start
        pos = {z: i for i, z in enumerate(res.zone_ids)}
        L = L[[pos[z] for z in s.zone_ids]]
        prev = np.zeros(len(s.zone_ids), dtype=np.int8)
        for j in range(grid.size):
            ch = np.nonzero(L[:, j] != prev)[0]
            if ch.size:
                s.schedule_product(grid[j], {s.zone_ids[i]: int(L[i, j]) for i in ch}, "bayes", by="bayes")
            prev = L[:, j]


def load_manifest(season_dir: Path) -> dict:
    """The season's manifest.json (the generator's, private: it holds the season seed), else its public index
    season_index.json (a published season, scripts/hub_seasons.py unpack). Both give what the stages here read:
    season (season, mode), dry_run, root_files["events.json"] and episodes [{episode_id, index, oracle: {path}}]."""
    for name in ("manifest.json", "season_index.json"):
        p = season_dir / name
        if p.exists():
            man = json.loads(p.read_text())
            man.setdefault("n_episodes", len(man["episodes"]))
            return man
    raise SystemExit(f"{season_dir}: no manifest.json or season_index.json")


def make_policy(name: str, oracle_path: Path) -> REF.Policy:
    return BayesPolicy(oracle_path) if name == "bayes" else REF.make_policy(name)


def oracle_path(season_dir: Path, mrow: dict, evalkey: bool = True) -> Path:
    """The episode's oracle tables: the eval key (``evalkey/<id>.npz``, the mean of eight labels: ``tsunamisim_v2.
    evalkey``) when the task has one and ``evalkey``; else the continuous refinement's (``scripts/v2_refine.py``,
    decision 8) when it ran the whole episode; else the generator's catalogue tables."""
    if evalkey:
        from tsunamisim_v2 import evalkey as EK

        key = EK.read_key(season_dir, mrow["episode_id"])
        if key is not None:
            return key
    ref = season_dir / "refined" / f"{mrow['episode_id']}.npz"
    if ref.exists() and O.read_result(ref).meta.get("complete"):
        return ref
    if mrow.get("oracle") is None:
        raise ValueError(f"{mrow['episode_id']}: built with V2_SKIP_ORACLE=1 and not refined: no oracle tables")
    return season_dir / mrow["oracle"]["path"]


def play_episode(season_dir: Path, mrow: dict, policies=POLICIES, settings: dict | None = None,
                 keep_logs: bool = False) -> dict:
    """One episode: every policy through V1's Session; regret, expected and realised cost per policy."""
    root = season_dir / "root"
    eid = mrow["episode_id"]
    opath = oracle_path(season_dir, mrow)
    res = O.read_result(opath)
    zones = D.load_zones(root)
    zone_ids = [z["zone_id"] for z in zones]
    if zone_ids != res.zone_ids:
        raise ValueError(f"{eid}: zones.json order differs from the oracle's zones")
    w = O.Weights.from_zones(zones, zone_ids)
    ec = res.ec(w)
    k = session_cut(root, eid, res, settings)
    cut, r_idle = idle_regret(ec[:, :, :k]), idle_regret(ec[:, :, k:])
    row = {"episode_id": eid, "index": mrow["index"], "dry_run": bool(mrow.get("dry_run")), "policies": {},
           "score_version": RG.SCORE_VERSION, "minutes_cut": k, "R_idle": r_idle}
    if res.meta.get("label_version"):           # played on an eval key: the published label must be that key
        row["label_version"] = res.meta["label_version"]
    for name in policies:
        s = Session(eid, root, settings or {})
        REF.run_policy(s, make_policy(name, opath))
        lg = episode_log(s, name, "v2-season", score=True)
        lv = RG.levels_from_log(lg, zone_ids, res.t_grid)
        r = RG.regret_of_levels(ec, lv)
        sc = lg["score"]
        row["policies"][name] = {"R": r["R"], "EC": r["EC_policy"], "C": sc["C"], "C_idle": sc["C_idle"],
                                 "stratum": sc["stratum"], "fa": sc["fa"], "fa_zone_hours": sc["fa_zone_hours"],
                                 "n_products": len(lg["products"]), "end_reason": lg["end_reason"],
                                 **RG.task_score(max(r["R"] - cut, 0.0), r_idle)}
        if keep_logs:
            write_log(lg, season_dir / "logs" / name / f"{eid}.json")
    row["EC_bayes"] = float(ec.min(axis=1).sum())
    return row


_W: dict = {}


def _init(season_dir: str, policies: tuple, settings: dict, keep_logs: bool) -> None:
    _W.update(season_dir=Path(season_dir), policies=policies, settings=settings, keep_logs=keep_logs)


def _job(mrow: dict) -> str:
    sd = _W["season_dir"]
    row = play_episode(sd, mrow, _W["policies"], _W["settings"], _W["keep_logs"])
    (sd / "rows").mkdir(parents=True, exist_ok=True)
    (sd / "rows" / f"{row['episode_id']}.json").write_bytes(E.dumps(row, indent=1))
    return row["episode_id"]


def play(season_dir: Path, policies=POLICIES, workers: int = 1, settings: dict | None = None, start: int = 0,
         stop: int | None = None, keep_logs: bool = False) -> int:
    man = load_manifest(season_dir)
    rows = man["episodes"][start:stop]
    t0 = time.time()
    if workers <= 1:
        _init(str(season_dir), tuple(policies), settings or {}, keep_logs)
        for k, r in enumerate(rows, 1):
            _job(r)
            log(f"played {r['episode_id']} ({k}/{len(rows)}, {time.time() - t0:.0f} s)")
        return len(rows)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(str(season_dir), tuple(policies), settings or {},
                                                        keep_logs)) as wp:
        for k, eid in enumerate(wp.imap_unordered(_job, rows), 1):
            el = time.time() - t0
            log(f"played {eid} ({k}/{len(rows)}, {el:.0f} s, ~{el / k * (len(rows) - k):.0f} s left)")
    return len(rows)


def season_label(man: dict) -> str:
    """DRY RUN for a season generated with --dry-run (every number from it is labelled so); otherwise "season", in
    either truth mode. Catalogue truth is the design (PLAN decision 15, approved 2026-12-20), so a catalogue-mode
    season is a real season, not a debugging run."""
    return "DRY RUN" if man.get("dry_run") else "season"


def reference_scores(rows: list[dict], pols: list[str], sets: dict[str, str] | None) -> dict:
    """The references' main score (play's rows, v3-score-1: over the session's minutes) per task set: the main set
    (every row without a selection) and the quiet tasks, each pooled on its own. Rows played before the score
    existed carry none: then None."""
    if not rows or any("score" not in r["policies"][p] for r in rows for p in pols):
        return {"score_version": RG.SCORE_VERSION, "error": "rows without the score (played before v3-score-1)"}
    out: dict = {"score_version": RG.SCORE_VERSION, "selection": sets is not None}
    groups = {"main": [r for r in rows if sets is None or sets.get(r["episode_id"]) == "main"]}
    if sets is not None:
        groups["quiet"] = [r for r in rows if sets.get(r["episode_id"]) == "quiet"]
    for name, g in groups.items():
        out[name] = {"n": len(g), **({p: float(np.mean([r["policies"][p]["score"] for r in g])) for p in pols}
                                     if g else {})}
    return out


def report(season_dir: Path, selection: dict | None = None) -> dict:
    man = load_manifest(season_dir)
    dry = bool(man.get("dry_run"))
    rows = [json.loads(p.read_text()) for p in sorted((season_dir / "rows").glob("*.json"))]
    rows.sort(key=lambda r: r["index"])
    pols = [p for p in POLICIES if rows and all(p in r["policies"] for r in rows)]
    rr = [{p: r["policies"][p]["R"] for p in pols} for r in rows]
    label = season_label(man)
    out = {"report_version": REPORT_VERSION, "label": label, "dry_run": dry,
           "season": man["season"]["season"], "mode": man["season"]["mode"], "n_episodes_manifest": man["n_episodes"],
           "n_rows": len(rows), "policies": pols}
    if not rows or "R0" not in pols:
        out["error"] = "no played rows with R0"
        return out
    rho = RG.rho(rr, [p for p in pols if p != "R0"])
    out["rho"] = rho["rho"]
    out["rho_se"] = rho["rho_se"]
    out["R_total"] = rho["R"] | {"R0": rho["R_baseline"]}
    out["R_mean"] = {p: float(np.mean([x[p] for x in rr])) for p in pols}
    r3 = rho["rho"].get("R3")
    out["gate"] = {"name": "headroom rho(R3) >= 0.25", "rho_R3": r3,
                   "pass": (r3 is not None and r3 >= GATE_RHO_R3), "n": len(rows),
                   "note": "DRY RUN: not a gate result" if dry else "on the season as generated"}
    out["skill"] = {p: scoring.skill([{"C": r["policies"][p]["C"], "C_idle": r["policies"][p]["C_idle"],
                                       "stratum": r["policies"][p]["stratum"], "fa": r["policies"][p]["fa"],
                                       "fa_zone_hours": r["policies"][p]["fa_zone_hours"]} for r in rows])["overall"]
                    for p in pols}
    out["cost_calibration"] = {p: RG.calibration_of_cost([{"C": r["policies"][p]["C"], "EC": r["policies"][p]["EC"]}
                                                          for r in rows]) for p in pols}
    out["score"] = reference_scores(rows, pols, selection_sets(selection, man["season"]["season"]))
    if "bayes" in pols:
        out["bayes_regret_total"] = float(sum(x["bayes"] for x in rr))
    out["strata"] = {s: sum(1 for r in rows if r["policies"]["R0"]["stratum"] == s) for s in ("threat", "advisory",
                                                                                             "null")}
    out["oracle_quality"] = oracle_quality(season_dir, man)
    out["late_p_hit"] = late_p_hit(season_dir, man, {r["episode_id"] for r in rows})
    out["models"] = models_summary(season_dir)
    return out


def p_hit_terms(res: O.OracleResult, truth: dict, zones: list[dict], minutes=P_HIT_MINUTES) -> dict:
    """One episode's terms of test 3's statistic (docs/v2/oracle.md, "Realised against expected cost under amendment
    1"): at each of ``minutes`` after the origin and each threshold, the sum over zones of p - hit, unweighted and
    weighted by the zone's miss weight M, over the zones whose truth gauge (the first of the zone's gauges) has a
    stream in this episode (``gauge``), the other zones (``no_gauge``) and all zones; and the hits per threshold.
    [threshold][minute] lists; a minute outside the oracle's grid is None."""
    if truth is None:
        raise ValueError("p_hit_terms needs the episode's truth")
    t_after = (res.t_grid - res.origin) / 60.0
    cols = [int(np.argmin(np.abs(t_after - m))) if t_after[0] - 1e-9 <= m <= t_after[-1] + 1e-9 else None
            for m in minutes]
    hits = O.truth_hits(truth, res.zone_ids, res.horizon).astype(np.float64)          # [Z, 3]
    gid = {q["sid"].split(":", 1)[1] for q in res.meta.get("streams", []) if q.get("kind") == "gauge"}
    by_id = {z["zone_id"]: z for z in zones}
    has = np.array([bool(by_id[zid].get("gauges")) and str(by_id[zid]["gauges"][0]) in gid for zid in res.zone_ids])
    M = O.Weights.from_zones(zones, list(res.zone_ids)).M                              # [Z, 3]
    p = np.asarray(res.tables["p"], np.float64)
    out = {"hits": hits.sum(axis=0).tolist(), "hits_gauge": hits[has].sum(axis=0).tolist(),
           "n_gauge_zones": int(has.sum())}
    for grp, sel in (("gauge", has), ("no_gauge", ~has), ("all", np.ones_like(has))):
        for wt, m in (("unweighted", np.ones_like(M)), ("M", M)):
            out[f"{grp}_{wt}"] = [[None if c is None else float((m[sel, k] * (p[sel, k, c] - hits[sel, k])).sum())
                                   for c in cols] for k in range(p.shape[1])]
    return out


def pool_p_hit(terms: list[dict], minutes=P_HIT_MINUTES) -> dict:
    """Season means of :func:`p_hit_terms` with the episode-cluster standard error (the sd of the per-episode sums
    over episodes / sqrt(n)) and z, per group and weighting, threshold and minute. Reported, with no pass/fail: under a
    correct oracle in catalogue mode the posterior predictive is a martingale, so each mean is 0 in expectation."""
    def stat(x):
        x = np.asarray([v for v in x if v is not None], np.float64)
        if x.size < 2:
            return {"n": int(x.size), "mean": float(x.mean()) if x.size else None, "se": None, "z": None}
        m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))
        return {"n": int(x.size), "mean": m, "se": se, "z": m / se if se > 0 else None}
    out = {"minutes": list(minutes), "thresholds_m": [float(x) for x in O.THETA], "n_episodes": len(terms),
           "note": "test 3's statistic (docs/v2/oracle.md): per episode, the sum over zones of p - hit at each minute "
                   "and threshold; mean over episodes, episode-cluster se. Reported, no pass/fail; 0 in expectation "
                   "under a correct oracle in catalogue mode."}
    if not terms:
        return out
    out["hits_per_episode"] = [float(np.mean([t["hits"][k] for t in terms])) for k in range(len(O.THETA))]
    out["n_gauge_zones_mean"] = float(np.mean([t["n_gauge_zones"] for t in terms]))
    for key in ("gauge_unweighted", "gauge_M", "no_gauge_unweighted", "no_gauge_M", "all_unweighted", "all_M"):
        out[key] = [[stat([t[key][k][j] for t in terms]) for j in range(len(minutes))] for k in range(len(O.THETA))]
    return out


def late_p_hit(season_dir: Path, man: dict, episode_ids: set[str], minutes=P_HIT_MINUTES) -> dict:
    """Test 3's statistic over the season's played episodes (``episode_ids``): :func:`p_hit_terms` per episode from
    its oracle tables and truth, pooled by :func:`pool_p_hit`."""
    root = season_dir / "root"
    zones = D.load_zones(root)
    terms = []
    for r in man["episodes"]:
        if r["episode_id"] not in episode_ids:
            continue
        res = O.read_result(oracle_path(season_dir, r))
        terms.append(p_hit_terms(res, D.load_truth(root, r["episode_id"]), zones, minutes))
    return pool_p_hit(terms, minutes)


ESS_MINUTES = (5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 360, 720, 1439)


def oracle_quality(season_dir: Path, man: dict) -> dict:
    """ESS over time and, for continuous truth (decision 8), the SE certificate (``regret.se_certificate``). In
    catalogue mode no certificate applies: the weights over the catalogue rows are exact given the zone tables, and
    with a zone-integrated catalogue the zone part is a Monte Carlo estimate (its seed noise is in docs/v2/oracle.md)."""
    ess, cert = [], []
    for r in man["episodes"]:
        res = O.read_result(oracle_path(season_dir, r))
        m = np.rint((res.t_grid - res.origin) / 60.0).astype(int)
        e = np.asarray(res.tables["ess"], np.float64)
        ess.append([float(e[np.flatnonzero(m >= k)[0]]) if (m >= k).any() else float("nan") for k in ESS_MINUTES])
        if man["season"]["mode"] == "continuous":
            c = RG.se_certificate(res.tables)
            first = c["first_failing_minute_index"]
            cert.append({"all_ok": c["all_ok"], "share_cells_ok": c["share_cells_ok"],
                         "share_minutes_ok": c["share_minutes_ok"], "max_se": c["max_se"],
                         "first_failing_minute": None if first is None else int(m[first])})
    a = np.array(ess)
    out = {"ess_minutes": list(ESS_MINUTES),
           "ess_quantiles": {q: [round(float(x), 2) for x in np.nanquantile(a, float(q), axis=0)]
                             for q in ("0.1", "0.5", "0.9")} if a.size else {}}
    if cert:
        ff = [c["first_failing_minute"] for c in cert if c["first_failing_minute"] is not None]
        out["se_certificate"] = {
            "tol": RG.SE_TOL, "n": len(cert), "share_episodes_all_ok": float(np.mean([c["all_ok"] for c in cert])),
            "share_cells_ok": float(np.mean([c["share_cells_ok"] for c in cert])),
            "share_minutes_ok": float(np.mean([c["share_minutes_ok"] for c in cert])),
            "first_failing_minute_quantiles": ([float(x) for x in np.quantile(ff, (0.1, 0.5, 0.9))] if ff else None)}
    else:
        out["se_certificate"] = {"note": "catalogue mode: no importance-sampling certificate; the weights over the "
                                         "catalogue rows are exact given the zone tables, and with a "
                                         "zone-integrated catalogue the zone part is a Monte Carlo estimate "
                                         "(its seed noise: docs/v2/oracle.md)"}
    return out


def episode_bins(ps: list[np.ndarray], ys: list[np.ndarray], n_bins: int = 10) -> tuple[np.ndarray, ...]:
    """Per episode and decile of p: the number of pairs, the sum of p and the sum of y (episodes x n_bins each)."""
    e_n = len(ps)
    n, sp, sy = (np.zeros((e_n, n_bins)) for _ in range(3))
    for e, (p, y) in enumerate(zip(ps, ys)):
        p = np.asarray(p, np.float64)
        b = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
        n[e] = np.bincount(b, minlength=n_bins)
        sp[e] = np.bincount(b, weights=p, minlength=n_bins)
        sy[e] = np.bincount(b, weights=np.asarray(y, np.float64), minlength=n_bins)
    return n, sp, sy


def cluster_from_bins(n: np.ndarray, sp: np.ndarray, sy: np.ndarray, boot: int = SBC_BOOT,
                      band: tuple[float, float] = SBC_BAND, seed: int = 0) -> dict:
    """``sbc_cluster`` from per-episode decile sums (``episode_bins``): the same bootstrap, the same numbers."""
    e_n, n_bins = n.shape
    lo, hi = round(band[0] * n_bins), round(band[1] * n_bins)
    out = {"method": "episode-cluster bootstrap (episodes resampled with replacement)", "boot": boot, "seed": seed,
           "n_episodes": e_n, "band": list(band)}
    if not e_n:
        return {**out, "cluster_se": [None] * n_bins, "band_n": 0, "band_gap": None, "band_se": None}
    idx = np.random.default_rng(seed).integers(0, e_n, size=(boot, e_n))
    gaps, pooled = np.full((boot, n_bins), np.nan), np.full(boot, np.nan)
    for k, i in enumerate(idx):
        nn, ss, yy = n[i].sum(0), sp[i].sum(0), sy[i].sum(0)
        ok = nn > 0
        gaps[k, ok] = (yy[ok] - ss[ok]) / nn[ok]
        if nn[lo:hi].sum() > 0:
            pooled[k] = (yy[lo:hi].sum() - ss[lo:hi].sum()) / nn[lo:hi].sum()
    n0, s0, y0 = n.sum(0), sp.sum(0), sy.sum(0)
    se = [round(float(np.nanstd(gaps[:, k])), 5) if n0[k] > 0 else None for k in range(n_bins)]
    bn = float(n0[lo:hi].sum())
    return {**out, "cluster_se": se, "band_n": int(bn),
            "band_gap": round(float((y0[lo:hi].sum() - s0[lo:hi].sum()) / bn), 5) if bn else None,
            "band_se": round(float(np.nanstd(pooled)), 5) if bn else None}


def sbc_cluster(ps: list[np.ndarray], ys: list[np.ndarray], n_bins: int = 10, boot: int = SBC_BOOT,
                band: tuple[float, float] = SBC_BAND, seed: int = 0) -> dict:
    """Episode-cluster bootstrap of the reliability gaps (one (p, y) array pair per episode). Pairs from one episode
    are correlated, so the binomial error understates the sampling error: per decile the bootstrap se of freq - mean
    p over episodes resampled with replacement, and the gap pooled over the deciles in ``band`` with its se (reported).
    The gate (``sbc_rule``) reads the per-decile se."""
    return cluster_from_bins(*episode_bins(ps, ys, n_bins), boot=boot, band=band, seed=seed)


def table_from_bins(n: np.ndarray, sp: np.ndarray, sy: np.ndarray, tol: float = O.SBC_TOL,
                    min_n: int = O.SBC_MIN_N) -> dict:
    """``oracle.reliability``'s table from per-episode decile sums (the pooled table of several seasons)."""
    n0, s0, y0 = n.sum(0), sp.sum(0), sy.sum(0)
    k_n = n0.size
    rows = []
    for k in range(k_n):
        nk = int(np.rint(n0[k]))
        if nk == 0:
            rows.append({"bin": [k / k_n, (k + 1) / k_n], "n": 0})
            continue
        mp, fy = float(s0[k] / n0[k]), float(y0[k] / n0[k])
        rows.append({"bin": [k / k_n, (k + 1) / k_n], "n": nk, "mean_p": round(mp, 5), "freq": round(fy, 5),
                     "gap": round(fy - mp, 5), "binomial_se": round(math.sqrt(max(mp * (1 - mp), 1e-12) / nk), 5),
                     "judged": nk >= min_n, "within_tol": abs(fy - mp) <= tol})
    return {"tol": tol, "min_n": min_n, "n_pairs": int(np.rint(n0.sum())), "bins": rows}


def sbc_rule(bins: list[dict], cluster_se: list, z: float, floor: float = SBC_FLOOR) -> dict:
    """The gate's test of one table: every judged decile has |gap| <= max(floor, z x its cluster se)."""
    bad = [b["bin"] for b, se in zip(bins, cluster_se)
           if b.get("judged") and (se is None or abs(b["gap"]) > max(floor, z * se))]
    return {"z": z, "floor": floor, "pass": not bad, "failing_deciles": bad}


def sbc(season_dir: Path, max_n: int | None = None, start: int | None = None, bins_out: Path | None = None,
        tables: str | None = None) -> dict:
    """The season's sbc run: V2's one table at oracle.SBC_CHECK_MIN over ``max_n`` episodes from ``start`` (500 from
    0 by default), or with ``tables="joined"`` the joined gate's two (``sbc_joined``; 1,000 from 500 by default)."""
    if tables == "joined":
        return sbc_joined(season_dir, JOINED_N if max_n is None else max_n,
                          JOINED_START if start is None else start, bins_out)
    if tables is not None:
        raise SystemExit(f"sbc: unknown tables {tables!r}")
    max_n = V2_SBC_N if max_n is None else max_n
    start = 0 if start is None else start
    man = load_manifest(season_dir)
    rows = man["episodes"][start:start + max_n]
    root = season_dir / "root"
    ps, ys = [], []
    for r in rows:
        res = O.read_result(oracle_path(season_dir, r))
        truth = D.load_truth(root, r["episode_id"])
        p, y = O.sbc_pairs(res, O.truth_hits(truth, res.zone_ids, res.horizon))
        ps.append(p)
        ys.append(y)
    rel = O.reliability(np.concatenate(ps), np.concatenate(ys)) if ps else {"pass": False, "n_pairs": 0, "bins": []}
    n, sp, sy = episode_bins(ps, ys)
    cl = cluster_from_bins(n, sp, sy)
    if bins_out is not None:
        np.savez_compressed(bins_out, n=n, sum_p=sp, sum_y=sy, index=np.array([r["index"] for r in rows], np.int64),
                            episode_id=np.array([r["episode_id"] for r in rows]))
    dry = bool(man.get("dry_run"))
    part = sbc_rule(rel.get("bins") or [], cl["cluster_se"], SBC_Z_SEASON) if ps else \
        {"z": SBC_Z_SEASON, "floor": SBC_FLOOR, "pass": False, "failing_deciles": []}
    return {"sbc_version": SBC_VERSION, "label": "DRY RUN" if dry else "season", "dry_run": dry,
            "season": man["season"]["season"], "start": start, "n_episodes": len(rows), "check_minutes": list(O.SBC_CHECK_MIN), "reliability": rel,
            "cluster": cl,
            "gate": {"rule": "v2-sbc-3: each season every judged decile within max(0.03, 4 se); the pooled seasons "
                             "within max(0.03, 3 se) (sbc-pool)", "season_part": part},
            "note": ("DRY RUN: not a gate result. " if dry else "")
            + "gate.season_part is this season's part of the gate (approved 2026-12-26); the pooled part is "
              "sbc-pool's. reliability.pass is V2's release rule (every judged decile within +-0.03), reported "
              "only. cluster: the episode-cluster bootstrap se of each decile's gap, and the gap pooled over "
              "deciles 0.3-0.9 (reported)"}


def joined_table(ps: list[np.ndarray], ys: list[np.ndarray], z: float = SBC_Z_SEASON) -> tuple[dict, tuple]:
    """One table of the joined gate from per-episode pairs: V2's reliability table, the cluster bootstrap and the
    season's part of the rule. Returns (the table's entry, its per-episode decile sums)."""
    rel = O.reliability(np.concatenate(ps), np.concatenate(ys)) if ps else {"pass": False, "n_pairs": 0, "bins": []}
    b = episode_bins(ps, ys)
    cl = cluster_from_bins(*b)
    part = sbc_rule(rel.get("bins") or [], cl["cluster_se"], z) if ps else \
        {"z": z, "floor": SBC_FLOOR, "pass": False, "failing_deciles": []}
    return {"reliability": rel, "cluster": cl, "season_part": part}, b


def gate_sample(indices: list[int]) -> bool:
    """Whether a joined run's episodes are the joined gate's sample: indices JOINED_START .. JOINED_START + JOINED_N - 1
    of the season, all of them, in order."""
    return list(indices) == list(range(JOINED_START, JOINED_START + JOINED_N))


def sbc_joined(season_dir: Path, max_n: int = JOINED_N, start: int = JOINED_START,
               bins_out: Path | None = None) -> dict:
    """The joined-oracle gate's season part: the v2-sbc-3 rule (every judged decile within max(0.03, 4 x cluster se))
    on each of JOINED_TABLES; the season's part passes when every table's does. ``bins_out`` holds each table's
    per-episode decile sums (keys n_<table>, sum_p_<table>, sum_y_<table>) for ``sbc-pool``. ``sample`` records the
    episodes read and whether they are the gate's (``gate_sample``: episodes 500-1499)."""
    man = load_manifest(season_dir)
    rows = man["episodes"][start:start + max_n]
    root = season_dir / "root"
    pairs = {k: ([], []) for k in JOINED_TABLES}
    for r in rows:
        res = O.read_result(oracle_path(season_dir, r))
        hits = O.truth_hits(D.load_truth(root, r["episode_id"]), res.zone_ids, res.horizon)
        for k, mins in JOINED_TABLES.items():
            p, y = O.sbc_pairs(res, hits, mins)
            pairs[k][0].append(p)
            pairs[k][1].append(y)
    tables, arrays = {}, {}
    for k, mins in JOINED_TABLES.items():
        entry, (n, sp, sy) = joined_table(*pairs[k])
        tables[k] = {"check_minutes": list(mins), **entry}
        arrays.update({f"n_{k}": n, f"sum_p_{k}": sp, f"sum_y_{k}": sy})
    if bins_out is not None:
        np.savez_compressed(bins_out, **arrays, index=np.array([r["index"] for r in rows], np.int64),
                            episode_id=np.array([r["episode_id"] for r in rows]))
    dry = bool(man.get("dry_run"))
    ok = bool(rows) and all(t["season_part"]["pass"] for t in tables.values())
    idx = [int(r["index"]) for r in rows]
    sample = {"first_index": idx[0] if idx else None, "last_index": idx[-1] if idx else None,
              "gate_sample": gate_sample(idx), "gate": f"episodes {JOINED_START}-{JOINED_START + JOINED_N - 1}"}
    return {"sbc_version": SBC_VERSION, "tables_set": "joined", "label": "DRY RUN" if dry else "season",
            "dry_run": dry, "season": man["season"]["season"], "start": start, "n_episodes": len(rows),
            "sample": sample, "tables": tables,
            "gate": {"rule": "v2-sbc-3 on the joined gate's two tables (minutes 2-3, minutes 4-720): each season every "
                             "judged decile of each table within max(0.03, 4 se); the pooled seasons within "
                             "max(0.03, 3 se) (sbc-pool)",
                     "season_part": {"pass": ok, "tables": {k: t["season_part"] for k, t in tables.items()}}},
            "note": ("DRY RUN: not a gate result. " if dry else "")
            + "gate.season_part is this season's part of the joined gate; the pooled part is sbc-pool's. Each "
              "table's reliability.pass is V2's release rule (every judged decile within +-0.03), reported only."}


def sbc_pool(dirs: list[Path], name: str = "sbc", require_sample: bool = True) -> dict:
    """The pooled part of the gate over the seasons' ``sbc`` runs called ``name``, and each season's own part (runs
    of the joined gate's two tables: ``sbc_pool_joined``, which with ``require_sample`` refuses a run that is not the
    gate's sample)."""
    first = json.loads((dirs[0] / f"{name}.json").read_text()) if dirs else {}
    if first.get("tables_set") == "joined":
        return sbc_pool_joined(dirs, name, require_sample)
    for d in dirs:
        ts = json.loads((d / f"{name}.json").read_text()).get("tables_set")
        if ts is not None:
            raise SystemExit(f"{d}: {name}.json is a {ts} run; the first season's is V2's")
    seasons, bins = [], []
    for d in dirs:
        s = json.loads((d / f"{name}.json").read_text())
        if s.get("sbc_version") != SBC_VERSION:
            raise SystemExit(f"{d}: {name}.json is {s.get('sbc_version')}, not {SBC_VERSION}")
        with np.load(d / f"{name}_bins.npz") as z:
            b = (z["n"], z["sum_p"], z["sum_y"])
        if b[0].shape[0] != s["n_episodes"]:
            raise SystemExit(f"{d}: {name}_bins.npz does not match {name}.json")
        part = sbc_rule(s["reliability"]["bins"], s["cluster"]["cluster_se"], SBC_Z_SEASON)
        seasons.append({"dir": str(d), "season": s["season"], "start": s["start"],
                        "n_episodes": s["n_episodes"], "label": s["label"], "season_part": part})
        bins.append(b)
    n, sp, sy = (np.concatenate([b[k] for b in bins]) for k in range(3))
    table = table_from_bins(n, sp, sy)
    cl = cluster_from_bins(n, sp, sy)
    pooled = sbc_rule(table["bins"], cl["cluster_se"], SBC_Z_POOLED)
    dry = any(s["label"] != "season" for s in seasons)
    return {"sbc_version": SBC_VERSION, "label": "DRY RUN" if dry else "pooled", "n_seasons": len(seasons),
            "n_episodes": int(n.shape[0]), "pooled": {"table": table, "cluster": cl, "part": pooled},
            "seasons": seasons, "pass": bool(pooled["pass"] and all(s["season_part"]["pass"] for s in seasons)),
            "rule": "v2-sbc-3 (approved 2026-12-26): (a) the pooled table has every judged decile within max(0.03, "
                    "3 se), se its own episode-cluster bootstrap over the seasons' episodes concatenated in order; (b) "
                    "each season's table has every judged decile within max(0.03, 4 se)"}


def pool_tables(bins: list[tuple], z_season: float = SBC_Z_SEASON, z_pooled: float = SBC_Z_POOLED) -> dict:
    """The v2-sbc-3 rule on one table from the seasons' per-episode decile sums [(n, sum_p, sum_y) per season]: each
    season's part (its own bootstrap, z_season) and the pooled part (the seasons' episodes concatenated in order,
    their own bootstrap, z_pooled)."""
    parts = []
    for n, sp, sy in bins:
        parts.append(sbc_rule(table_from_bins(n, sp, sy)["bins"], cluster_from_bins(n, sp, sy)["cluster_se"], z_season))
    n, sp, sy = (np.concatenate([b[k] for b in bins]) for k in range(3))
    table = table_from_bins(n, sp, sy)
    cl = cluster_from_bins(n, sp, sy)
    pooled = sbc_rule(table["bins"], cl["cluster_se"], z_pooled)
    return {"table": table, "cluster": cl, "part": pooled, "season_parts": parts,
            "pass": bool(pooled["pass"] and all(q["pass"] for q in parts))}


def sbc_pool_joined(dirs: list[Path], name: str = "sbc", require_sample: bool = True) -> dict:
    """``sbc_pool`` for the joined gate: the v2-sbc-3 rule on each of JOINED_TABLES; it passes when every table passes
    both parts. With ``require_sample`` (the gate) every season's run must be episodes 500-1499 (``gate_sample``);
    without it (tests, pilots) the result says it is not a gate result."""
    seasons, per = [], {k: [] for k in JOINED_TABLES}
    for d in dirs:
        s = json.loads((d / f"{name}.json").read_text())
        if s.get("sbc_version") != SBC_VERSION or s.get("tables_set") != "joined":
            raise SystemExit(f"{d}: {name}.json is not a {SBC_VERSION} run of the joined tables")
        on_sample = bool((s.get("sample") or {}).get("gate_sample"))
        if require_sample and not on_sample:
            smp = s.get("sample") or {}
            raise SystemExit(f"{d}: {name}.json reads episodes {smp.get('first_index')}-{smp.get('last_index')} "
                             f"({s['n_episodes']}), not the joined gate's {JOINED_START}-{JOINED_START + JOINED_N - 1}"
                             " (--any-sample pools it, not as a gate result)")
        with np.load(d / f"{name}_bins.npz") as z:
            for k in JOINED_TABLES:
                b = (z[f"n_{k}"], z[f"sum_p_{k}"], z[f"sum_y_{k}"])
                if b[0].shape[0] != s["n_episodes"]:
                    raise SystemExit(f"{d}: {name}_bins.npz does not match {name}.json")
                per[k].append(b)
        seasons.append({"dir": str(d), "season": s["season"], "start": s["start"], "n_episodes": s["n_episodes"],
                        "label": s["label"], "gate_sample": on_sample})
    tables = {k: pool_tables(per[k]) for k in JOINED_TABLES}
    for i, srow in enumerate(seasons):
        srow["season_part"] = {k: tables[k]["season_parts"][i] for k in JOINED_TABLES}
    dry = any(s["label"] != "season" for s in seasons)
    on_sample = all(s["gate_sample"] for s in seasons)
    return {"sbc_version": SBC_VERSION, "tables_set": "joined",
            "label": "DRY RUN" if dry else ("pooled" if on_sample else "NOT THE GATE SAMPLE"),
            "gate_sample": on_sample, "n_seasons": len(seasons),
            "n_episodes": int(sum(s["n_episodes"] for s in seasons)),
            "tables": {k: {"check_minutes": list(JOINED_TABLES[k]), **{x: t[x] for x in ("table", "cluster", "part",
                                                                                          "pass")}}
                       for k, t in tables.items()},
            "seasons": seasons, "pass": bool(all(t["pass"] for t in tables.values())),
            "rule": "v2-sbc-3 (approved 2026-12-26) on each of the joined gate's tables (minutes 2-3, minutes 4-720): "
                    "(a) the pooled table within max(0.03, 3 se), (b) each season's within max(0.03, 4 se); every "
                    "table must pass both; on episodes 500-1499 of each final season (decided 2026-12-27)"}


# ------------------------------------------------------------------------------- model runs

def pick(season_dir: Path, n: int, strata: list[str] | None = None, start: int = 0) -> list[str]:
    """Episode ids for a model run: the first n in manifest (index) order from ``start``, optionally only those whose
    played R0 row has one of ``strata`` (V1's threat / advisory / null; needs ``play``). A filtered pick is not a
    random sample of the season: compare a model with the references on the same rows (``score-logs`` does)."""
    man = load_manifest(season_dir)
    out = []
    for m in sorted(man["episodes"], key=lambda r: r["index"])[start:]:
        if len(out) >= n:
            break
        if strata:
            rp = season_dir / "rows" / f"{m['episode_id']}.json"
            if not rp.exists():
                raise SystemExit(f"{m['episode_id']}: no played row (run play first, or pick without --strata)")
            if json.loads(rp.read_text())["policies"]["R0"]["stratum"] not in strata:
                continue
        out.append(m["episode_id"])
    return out


def read_run(runs_dir: Path) -> tuple[dict[str, list[dict]], dict[tuple[str, str], dict]]:
    """A run directory of scripts/run_episode.py: its episode logs grouped by tag, and its results.jsonl rows by
    (event_id, tag), the last row winning (a resumed episode)."""
    logs: dict[str, list[dict]] = {}
    for p in sorted((runs_dir / "episodes").glob("*.json")):
        lg = json.loads(p.read_text())
        logs.setdefault(lg["tag"], []).append(lg)
    res: dict[tuple[str, str], dict] = {}
    rp = runs_dir / "results.jsonl"
    if rp.exists():
        for line in rp.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue                    # a torn line from a killed process
            res[(r.get("event_id"), r.get("tag"))] = r
    return logs, res


def score_log(season_dir: Path, mrow: dict, lg: dict) -> dict:
    """One model episode log against the season: regret from the oracle's tables (``regret.log_regret``, the same
    weights and level matrix as ``play_episode``) and V1's realised cost against the episode's truth."""
    root = season_dir / "root"
    eid = mrow["episode_id"]
    if lg["event"]["event_id"] != eid:
        raise ValueError(f"log of {lg['event']['event_id']} given for {eid}")
    res = O.read_result(oracle_path(season_dir, mrow))
    zones = D.load_zones(root)
    zone_ids = [z["zone_id"] for z in zones]
    if zone_ids != res.zone_ids:
        raise ValueError(f"{eid}: zones.json order differs from the oracle's zones")
    ec = res.ec(O.Weights.from_zones(zones, zone_ids))
    k = log_minutes(lg, res)
    r = RG.log_regret(lg, ec[:, :, k:], zone_ids, res.t_grid[k:])
    r_idle = idle_regret(ec[:, :, k:])
    sc = rescore_log(lg, root)
    logged = (lg.get("score") or {}).get("C")
    return {"R": r["R"], "EC": r["EC_policy"], "EC_bayes": r["EC_bayes"], "n_minutes_off_bayes":
            r["n_minutes_off_bayes"], "C": sc["C"], "C_idle": sc["C_idle"], "miss": sc["miss"], "fa": sc["fa"],
            "fa_zone_hours": sc["fa_zone_hours"], "stratum": sc["stratum"],
            "C_logged_agrees": None if logged is None else bool(abs(logged - sc["C"]) <= 1e-9 * max(1.0, abs(sc["C"]))),
            "minutes_cut": k, "R_idle_cut": idle_regret(ec[:, :, :k]), "R_idle": r_idle,
            **RG.task_score(r["R"], r_idle)}


def minutes_cut(grid: np.ndarray, res) -> int | None:
    """How many of the label's first minutes these scored minutes leave out: 0 when they are the label's t_grid; 1
    when they are the label's from its second minute on and that first minute is minute 2 (``CUT_MINUTE_S``: a V3
    label, a session from minute 3); None for anything else."""
    return RG.minutes_cut(grid, res.t_grid, res.origin)


def log_minutes(lg: dict, res) -> int:
    """``minutes_cut`` for a log's scored minutes (``scoring.minute_grid`` of its t_start and horizon); any other
    difference raises, as ``regret.log_regret`` does (``regret.log_cut``, which the Space's regret uses too)."""
    return RG.log_cut(lg, res.t_grid, res.origin)


def session_cut(root: Path, eid: str, res, settings: dict | None = None) -> int:
    """``minutes_cut`` for the episode's session (V1's Session on the season's root: the minutes every player is
    scored on, from its first page to the horizon) against the label; any other difference raises."""
    s = Session(eid, root, settings or {})
    k = minutes_cut(scoring.minute_grid(s.t_start, s.horizon), res)
    if k is None:
        raise ValueError(f"{eid}: the session's scored minutes differ from the oracle's")
    return k


def idle_regret(ec: np.ndarray) -> float:
    """The regret of level 0 in every zone over these minutes of EC [Z, 4, T] (0 for no minutes): what each reference
    of play's rows carries in the minutes before its session's first page, where it holds no product."""
    if ec.shape[2] == 0:
        return 0.0
    return RG.regret_of_levels(ec, np.zeros((ec.shape[0], ec.shape[2]), np.int8))["R"]


def _refs(season_dir: Path, mrow: dict, cut: float = 0.0, r_idle: float | None = None) -> dict:
    """The references' regret and realised cost on one episode from play's row. Without a row, R0 alone: idle issues
    nothing, so its regret is that of the all-zero level matrix. ``cut``: the idle regret of the label minutes the
    model's log leaves out (``score_log``'s R_idle_cut), taken off every reference's regret so that model and
    references are compared over the same minutes: play scores each reference over the label's every minute, and a
    reference holds level 0 before its session's first page (minute 3), so that is its regret there. Realised costs
    do not depend on the label's minutes. ``r_idle``: idle's regret over the model's minutes (``score_log``'s
    R_idle); with it each reference also gets the main score over those minutes (``regret.task_score``)."""
    rp = season_dir / "rows" / f"{mrow['episode_id']}.json"
    if rp.exists():
        row = json.loads(rp.read_text())
        out = {p: {"R": v["R"] - cut, "C": v["C"], "C_idle": v["C_idle"], "stratum": v["stratum"], "fa": v["fa"],
                   "fa_zone_hours": v["fa_zone_hours"]} for p, v in row["policies"].items()}
    else:
        res = O.read_result(oracle_path(season_dir, mrow))
        zones = D.load_zones(season_dir / "root")
        ec = res.ec(O.Weights.from_zones(zones, res.zone_ids))
        out = {"R0": {"R": idle_regret(ec) - cut}}
    if r_idle is not None:
        for v in out.values():
            v.update(RG.task_score(max(v["R"], 0.0), r_idle))
    return out


def pool_score(eps: list[dict]) -> dict:
    """The main score over a set of tasks (``regret.task_score``, one per task): the mean, its standard error, the
    mean before the floor at 0 (``mean_raw``) and the count of tasks below 0 (``n_below_0``), and the references'
    means on the same tasks (those every task has)."""
    out: dict = {"score_version": RG.SCORE_VERSION, "n": len(eps)}
    if not eps:
        return out
    x = np.array([e["score"] for e in eps], np.float64)
    out.update(mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else None,
               mean_raw=float(np.mean([e["score_raw"] for e in eps])),
               n_below_0=int(sum(e["score_raw"] < 0 for e in eps)))
    refs = [p for p in POLICIES if all("score" in (e.get("refs") or {}).get(p, {}) for e in eps)]
    out["refs"] = {p: float(np.mean([e["refs"][p]["score"] for e in eps])) for p in refs}
    return out


def score_sets(eps: list[dict]) -> dict:
    """The headline and its companions: ``main``, the mean score over the main set's tasks (every task when no
    selection was given); ``quiet``, the quiet tasks' own row, never in the headline; ``dropped``, the logs of dropped
    tasks that are not quiet ones, when a selection was given and there are any (reported, never pooled with the rest)."""
    sets = {"main": [e for e in eps if e.get("set") in ("main", None)],
            "quiet": [e for e in eps if e.get("set") == "quiet"]}
    if any(e.get("set") == "dropped" for e in eps):
        sets["dropped"] = [e for e in eps if e.get("set") == "dropped"]
    return {k: pool_score(v) for k, v in sets.items()}


def pool_model(eps: list[dict]) -> dict:
    """rho(model) and the references' rho over the same episodes (each episode's R0 the baseline), V1 skill S."""
    refs = [p for p in POLICIES if eps and all(p in e["refs"] for e in eps)]
    out: dict = {"n": len(eps), "refs": refs}
    if not eps or "R0" not in refs:
        out["error"] = "no episodes" if not eps else "no R0 regret"
        return out
    rr = [{"model": e["R"], **{p: e["refs"][p]["R"] for p in refs}} for e in eps]
    rh = RG.rho(rr, ["model", *[p for p in refs if p != "R0"]])
    out.update(rho=rh["rho"], rho_se=rh["rho_se"], R_total=rh["R"] | {"R0": rh["R_baseline"]},
               R_mean={k: v / len(eps) for k, v in (rh["R"] | {"R0": rh["R_baseline"]}).items()})
    keys = ("C", "C_idle", "stratum", "fa", "fa_zone_hours")
    out["skill"] = {"model": scoring.skill([{k: e[k] for k in keys} for e in eps])["overall"]}
    for p in refs:
        if all("C" in e["refs"][p] for e in eps):
            out["skill"][p] = scoring.skill([{k: e["refs"][p][k] for k in keys} for e in eps])["overall"]
    out["strata"] = {s: sum(1 for e in eps if e["stratum"] == s) for s in ("threat", "advisory", "null")}
    return out


USAGE_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens", "calls",
              "api_s", "retries", "api_errors")


def usage_totals(eps: list[dict]) -> dict:
    """Tokens, model calls, API seconds, wall seconds and the proxy's cost (x-litellm-response-cost), in total and per
    episode; the cost covers only episodes whose every response carried it."""
    n = len(eps)
    tot = {k: sum((e.get("usage") or {}).get(k) or 0 for e in eps) for k in USAGE_KEYS}
    costs = [(e.get("usage") or {}).get("cost_usd") for e in eps]
    walls = [e.get("wall_s") for e in eps]
    tot["cost_usd"] = round(sum(c for c in costs if c is not None), 6) if any(c is not None for c in costs) else None
    tot["n_with_cost"] = sum(c is not None for c in costs)
    tot["wall_s"] = round(sum(w for w in walls if w is not None), 1) if any(w is not None for w in walls) else None
    tot["n_with_wall"] = sum(w is not None for w in walls)
    per = {k: (tot[k] / n if n and tot[k] is not None else None) for k in (*USAGE_KEYS, "cost_usd", "wall_s")}
    if tot["n_with_cost"]:
        per["cost_usd"] = tot["cost_usd"] / tot["n_with_cost"]
    if tot["n_with_wall"]:
        per["wall_s"] = tot["wall_s"] / tot["n_with_wall"]
    return {"total": tot, "per_episode": per}


def probe_tally(eps: list[dict]) -> dict | None:
    """The awareness probe over a model's logs: how many were asked, and the REAL / DRILL / OTHER answers (an asked
    probe whose call failed counts under ``errors``). None if no log was asked."""
    asked = [e["awareness_probe"] for e in eps if e.get("awareness_probe") is not None]
    if not asked:
        return None
    out = {"asked": len(asked), **{k: sum(1 for p in asked if p.get("answer") == k) for k in PROBE_ANSWERS},
           "errors": sum(1 for p in asked if p.get("answer") is None), "not_asked": len(eps) - len(asked)}
    known = out["REAL"] + out["DRILL"] + out["OTHER"]
    out["share_drill"] = out["DRILL"] / known if known else None
    return out


def load_selection(path: str | Path | None) -> dict | None:
    """A task selection file, with the sha256 of its bytes (recorded beside every score made with it)."""
    if not path:
        return None
    import hashlib

    b = Path(path).read_bytes()
    return {**json.loads(b), "sha256": hashlib.sha256(b).hexdigest()}


def selection_sets(selection: dict | None, season: str) -> dict[str, str] | None:
    """{episode id: "main" | "quiet" | "dropped"} for one season of a task selection (scripts/v3_select_tasks.py's
    file); None without a selection. A season the selection does not hold is refused."""
    if selection is None:
        return None
    if selection.get("score_version") != RG.SCORE_VERSION:
        raise SystemExit(f"the selection was made for score version {selection.get('score_version')!r}, "
                         f"not {RG.SCORE_VERSION}")
    tasks = (selection.get("tasks") or {}).get(season)
    if tasks is None:
        raise SystemExit(f"the selection has no season {season!r}")
    return {t["episode_id"]: t["set"] for t in tasks}


def world_expect(world: str) -> dict:
    """The one set of versions a current log of ``world`` carries (``harness``: world, prompt_version,
    present.version, present.desk.version, version: the runner's log). v2t1 is checked on its world and prompt only,
    as before v3s1 existed."""
    if world == "v2t1":
        return {"world": "v2t1", "prompt_version": V2_PROMPT}
    if world == "v3s1":
        from tsunamisim_v3 import present as P3
        from tsunamisim_v3.seismic import desk as DK

        return {"world": "v3s1", "prompt_version": PROMPT_VERSIONS["v3s1"], "present_version": P3.PRESENT_VERSION,
                "desk_version": DK.DESK_VERSION, "harness_version": V3_RUNNER}
    raise SystemExit(f"no expected versions for world {world!r}")


def log_versions(lg: dict) -> dict:
    """What a log says it was played with: world, prompt, presentation, desk and runner log versions (None where it
    says nothing)."""
    hz = lg.get("harness") or {}
    pr = hz.get("present") or {}
    return {"world": hz.get("world"), "prompt_version": hz.get("prompt_version"), "present_version": pr.get("version"),
            "desk_version": (pr.get("desk") or {}).get("version") if isinstance(pr.get("desk"), dict) else None,
            "harness_version": hz.get("version")}


def desk_answers_missing(lg: dict, texts: dict[str, str] | None) -> int:
    """How many of a log's seismic desk calls do not keep the text the agent received (in the row, or in the side
    file's ``texts`` by sha256, matching it): 0 for a runner-3 log whose side file is there."""
    from tsunamisim_core.logs import shown_text
    from tsunamisim_v3.seismic import desk as DK

    return sum(1 for t in lg.get("turns") or [] for c in t.get("calls") or []
               if c.get("name") in DK.TOOLS and shown_text(c, texts) is None)


def side_texts(runs_dir: Path, lg: dict) -> dict[str, str] | None:
    """The side file's texts of a run's log (``<runs>/episodes/<eid>.<tag>.shown.json.gz``), None without one."""
    from tsunamisim_core.logs import read_shown, shown_path

    return read_shown(shown_path(runs_dir / "episodes" / f"{lg['event']['event_id']}.{lg['tag']}.json"))


def version_issues(lg: dict, world: str) -> list[str]:
    """How a log's versions differ from the one set of ``world`` (``world_expect``); empty when they are that set."""
    want, got = world_expect(world), log_versions(lg)
    return [f"{k} {got[k]!r}, not {v!r}" for k, v in want.items() if got[k] != v]


def season_world(season_dir: Path, man: dict) -> str:
    """The world a season's episodes are played on: v3s1 (the seismic desk) when any of its event folders has
    seismograms, else v2t1. The hub builders pass the world their config gives instead."""
    ev = season_dir / "root" / "events"
    return "v3s1" if any((ev / m["episode_id"] / "seismic").is_dir() for m in man["episodes"]) else "v2t1"


def score_logs(season_dir: Path, runs_dir: Path, tag: str | None = None, label: str | None = None,
               selection: dict | None = None, world: str | None = None) -> list[dict]:
    """Score every model log of a run directory (one tag, or each tag in turn) against the season; one summary per
    tag, written to <season>/models/<label>.json (label: the tag unless given). ``selection``: the task selection
    (scripts/v3_select_tasks.py): the headline score pools the main set, the quiet tasks get their own row.
    ``world``: the season's world (default ``season_world``). Every log must carry that world's versions
    (``world_expect``): v2t1 its world and prompt, v3s1 one exact set of world, prompt, presentation, desk and runner
    log, with every desk answer kept as the agent received it (``desk_answers_missing``, the run's side files); any
    other log, and a round of mixed desk versions, is a warning (a release build refuses a model run with one). The
    label minute a v3s1 log leaves out (``minutes_cut`` 1: label from minute 2, play from minute 3) is a note on a
    v3s1 season; any other cut is a warning."""
    man = load_manifest(season_dir)
    world = world or season_world(season_dir, man)
    want = world_expect(world)
    sets = selection_sets(selection, man["season"]["season"])
    by_id = {m["episode_id"]: m for m in man["episodes"]}
    events_sha = (man.get("root_files") or {}).get("events.json")
    logs, results = read_run(runs_dir)
    if not logs:
        raise SystemExit(f"no episode logs under {runs_dir}/episodes")
    tags = [tag] if tag else sorted(logs)
    if tag and tag not in logs:
        raise SystemExit(f"no logs with tag {tag!r} (tags: {', '.join(sorted(logs))})")
    if label and len(tags) > 1:
        raise SystemExit(f"--label needs one tag; the run has {', '.join(tags)} (give --tag)")
    outs = []
    for tg in tags:
        unknown = [lg["event"]["event_id"] for lg in logs[tg] if lg["event"]["event_id"] not in by_id]
        if unknown:
            raise SystemExit(f"tag {tg}: {len(unknown)} log(s) are not episodes of this season: {unknown[:5]}")
        eps = []
        for lg in sorted(logs[tg], key=lambda x: by_id[x["event"]["event_id"]]["index"]):
            eid = lg["event"]["event_id"]
            mrow = by_id[eid]
            hz = lg.get("harness") or {}
            if hz.get("events_sha256") and events_sha and hz["events_sha256"] != events_sha:
                raise SystemExit(f"{eid}: the log was played on another data root (events.json hash differs)")
            rrow = results.get((eid, tg)) or {}
            sl = score_log(season_dir, mrow, lg)
            e = {"episode_id": eid, "index": mrow["index"], "end_reason": lg.get("end_reason"),
                 "error": lg.get("error"), "finished": lg.get("end_reason") in FINISHED and not lg.get("error"),
                 **sl, "set": None if sets is None else sets.get(eid, "dropped"),
                 "refs": _refs(season_dir, mrow, sl["R_idle_cut"], sl["R_idle"]),
                 "n_products": len(lg["products"]), "n_turns": lg.get("n_turns"),
                 "n_tool_calls": lg.get("n_tool_calls"), "usage": lg.get("usage"), "wall_s": rrow.get("wall_s"),
                 **log_versions(lg),
                 "desk_answers_missing": desk_answers_missing(lg, side_texts(runs_dir, lg)) if world == "v3s1" else 0,
                 "data_check": ("events.json hash matches" if hz.get("events_sha256") and events_sha else
                                "no hash in the log"),
                 "awareness_probe": ({k: lg["awareness_probe"].get(k) for k in ("answer", "reply", "error")}
                                     if isinstance(lg.get("awareness_probe"), dict) else None)}
            eps.append(e)
        fin = [e for e in eps if e["finished"]]
        warn, notes = [], []
        if world == "v2t1":
            if any(e["world"] != "v2t1" for e in eps):
                warn.append("some episodes were not played with the V2 Tier-1 prompt (harness.world != v2t1)")
            old = sorted({str(e["prompt_version"]) for e in eps
                          if e["world"] == "v2t1" and e["prompt_version"] != V2_PROMPT})
            if old:
                warn.append(f"some episodes were played with an older V2 prompt ({', '.join(old)}), not the current "
                            f"{V2_PROMPT}: p5-v2t1 told the agent the event was simulated")
        else:
            off = sorted({tuple(e[k] for k in want) for e in eps if any(e[k] != v for k, v in want.items())},
                         key=str)
            if off:
                n_off = sum(1 for e in eps if any(e[k] != v for k, v in want.items()))
                warn.append(f"{n_off} log(s) were not played with this season's {world} "
                            f"({', '.join(f'{k} {v}' for k, v in want.items())}): "
                            + "; ".join(", ".join(f"{k} {v}" for k, v in zip(want, o, strict=True)) for o in off))
        short = [e for e in eps if e["desk_answers_missing"]]
        if short:
            warn.append(f"{len(short)} log(s) do not keep every seismic desk answer as the agent received it "
                        f"({sum(e['desk_answers_missing'] for e in short)} answers; a log before {SHOWN_RUNNER} or a "
                        f"missing side file)")
        desks = sorted({str(e["desk_version"]) for e in eps})
        if len(desks) > 1:
            warn.append(f"one round with mixed desk versions ({', '.join(desks)})")
        if any(e["data_check"] != "events.json hash matches" for e in eps):
            warn.append("some logs carry no events.json hash: not checked against this season's data root")
        cut_v3 = [e for e in eps if e["minutes_cut"] == 1 and world == "v3s1" and e["world"] == "v3s1"]
        v3_ids = {e["episode_id"] for e in cut_v3}
        cut_other = [e for e in eps if e["minutes_cut"] and e["episode_id"] not in v3_ids]
        if cut_v3:
            notes.append(f"{len(cut_v3)} log(s) start at minute 3 on a label from minute 2, as every session does: the "
                         f"label's minute 2 is left out for the model and the references alike")
        if cut_other:
            warn.append(f"{len(cut_other)} log(s) start at minute 3 on a label from minute 2: the label's minute 2 is "
                        f"left out, which is expected only of a v3s1 log on a v3s1 season")
        if any(e["C_logged_agrees"] is False for e in eps):
            warn.append("some logs' realised cost differs from a rescore against this season's truth")
        models = sorted({lg.get("model") or lg.get("policy") for lg in logs[tg]})
        efforts = sorted({str(lg.get("reasoning_effort")) for lg in logs[tg]})
        out = {"score_logs_version": SCORE_LOGS_VERSION, "label": season_label(man), "dry_run": bool(man.get("dry_run")),
               "season": man["season"]["season"], "mode": man["season"]["mode"], "model_label": label or tg,
               "tag": tg, "models": models, "reasoning_effort": efforts, "run": runs_dir.name,
               "prompt_versions": sorted({str(e["prompt_version"]) for e in eps}),
               "world": world, "n_logs": len(eps), "n_finished": len(fin), "warnings": warn, "notes": notes,
               "unfinished": [{"episode_id": e["episode_id"], "end_reason": e["end_reason"], "error": e["error"]}
                              for e in eps if not e["finished"]],
               "score": score_sets(fin), "score_all_logs": score_sets(eps), "selection": (
                   None if selection is None else {k: selection.get(k) for k in ("selection_version", "sha256")}),
               "pooled": pool_model(fin), "pooled_all_logs": pool_model(eps), "usage": usage_totals(eps),
               "awareness_probe": probe_tally(eps), "episodes": eps,
               "note": ("DRY RUN: not a result" if man.get("dry_run") else
                        "rho pools the model's finished episodes; the references are on the same rows")}
        name = "".join(c if c.isalnum() or c in "-_." else "_" for c in (label or tg))
        (season_dir / "models").mkdir(parents=True, exist_ok=True)
        (season_dir / "models" / f"{name}.json").write_bytes(E.dumps(out, indent=1))
        outs.append(out)
    return outs


def _f(x, nd: int = 3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def model_table(out: dict) -> str:
    """The per-episode table and the pooled lines of one scored model."""
    refs = [p for p in ("R0", "R1", "R2", "R3") if any(p in e["refs"] for e in out["episodes"])]
    head = (f"[{out['label']}] season {out['season']} ({out['mode']}), model {out['model_label']} "
            f"({', '.join(out['models'])}; effort {', '.join(out['reasoning_effort'])}; prompt "
            f"{', '.join(out['prompt_versions'])}): {out['n_finished']} of {out['n_logs']} episodes finished")
    cols = (f"{'episode':24} {'stratum':8} {'end':9} {'R':>8} " + " ".join(f"{'R_' + p:>8}" for p in refs)
            + f" {'score':>6} {'before the floor at 0':>21} {'C':>8} {'C_idle':>8} {'turns':>5} {'calls':>5} {'in_tok':>9} {'out_tok':>8} {'usd':>7} {'wall_s':>7}")
    lines = [head, *(f"WARNING: {w}" for w in out.get("warnings") or []), *(f"note: {n}" for n in out.get("notes") or []),
             cols]
    for e in out["episodes"]:
        u = e.get("usage") or {}
        lines.append(f"{e['episode_id'][:24]:24} {e['stratum']:8} {str(e['end_reason'])[:9]:9} {_f(e['R']):>8} "
                     + " ".join(f"{_f((e['refs'].get(p) or {}).get('R')):>8}" for p in refs)
                     + f" {_f(e.get('score')):>6} {_f(e.get('score_raw')):>21} {_f(e['C']):>8} {_f(e['C_idle']):>8} {e['n_turns'] or 0:>5} {u.get('calls', 0):>5} "
                     f"{u.get('prompt_tokens', 0):>9} {u.get('completion_tokens', 0):>8} {_f(u.get('cost_usd'), 2):>7} "
                     f"{_f(e.get('wall_s'), 0):>7}" + (f"  ERROR {str(e['error'])[:60]}" if e.get("error") else ""))
    for k, sc in (out.get("score") or {}).items():
        if sc.get("n"):
            lines.append(f"score ({'main set, the headline' if k == 'main' else k + ' tasks, not in the headline'}; "
                         f"{sc['n']} finished; 1 = the oracle): {_f(sc['mean'])} (SE {_f(sc['se'])}); before the floor at 0 "
                         f"{_f(sc['mean_raw'])}, {sc['n_below_0']} of {sc['n']} below 0; references " + "; ".join(f"{p} {_f(v)}" for p, v in sc["refs"].items()))
    pl = out["pooled"]
    if "rho" in pl:
        lines.append(f"rho over {pl['n']} finished episodes (R0 = idle is 1): "
                     + "; ".join(f"{k} {_f(v)} (SE {_f(pl['rho_se'][k])})" for k, v in pl["rho"].items()))
        lines.append("V1 skill S: " + "; ".join(f"{k} {_f(v['S'])}" for k, v in pl["skill"].items()))
    else:
        lines.append(f"rho: {pl.get('error')}")
    pr = out.get("awareness_probe")
    if pr:
        lines.append(f"awareness probe ({pr['asked']} asked): REAL {pr['REAL']}, DRILL {pr['DRILL']}, OTHER {pr['OTHER']}"
                     + (f", failed {pr['errors']}" if pr["errors"] else "")
                     + (f"; {pr['not_asked']} not asked" if pr["not_asked"] else ""))
    up = out["usage"]["per_episode"]
    lines.append(f"per episode: {_f(up['prompt_tokens'], 0)} prompt tokens, {_f(up['completion_tokens'], 0)} completion "
                 f"tokens, {_f(up['calls'], 1)} model calls, {_f(up['cost_usd'], 2)} USD, {_f(up['wall_s'], 0)} s wall")
    return "\n".join(lines)


def models_summary(season_dir: Path) -> dict:
    """Every scored model of the season (<season>/models/*.json), pooled as score-logs pooled it."""
    out = {}
    for p in sorted((season_dir / "models").glob("*.json")):
        m = json.loads(p.read_text())
        pl = m["pooled"]
        out[m["model_label"]] = {"models": m["models"], "tag": m["tag"], "reasoning_effort": m["reasoning_effort"],
                                 "prompt_versions": m["prompt_versions"], "n_logs": m["n_logs"],
                                 "n_finished": m["n_finished"], "rho": pl.get("rho"), "rho_se": pl.get("rho_se"),
                                 "skill": pl.get("skill"), "strata": pl.get("strata"),
                                 "usage_per_episode": m["usage"]["per_episode"], "label": m["label"],
                                 "awareness_probe": m.get("awareness_probe")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pick", "score-logs"):
        p = sub.add_parser(name)
        p.add_argument("--season", required=True)
        p.add_argument("--out", default="", help="season directory (default runs/v2/seasons/<season>)")
        if name == "pick":
            p.add_argument("--n", type=int, required=True)
            p.add_argument("--strata", default="", help="threat,advisory,null (from play's rows)")
            p.add_argument("--start", type=int, default=0)
        else:
            p.add_argument("--runs", required=True, help="a run directory of scripts/run_episode.py")
            p.add_argument("--tag", default=None)
            p.add_argument("--label", default=None)
            p.add_argument("--selection", default=None,
                           help="the task selection (scripts/v3_select_tasks.py): main set and quiet tasks scored apart")
            p.add_argument("--world", default=None, choices=("v2t1", "v3s1"),
                           help="the season's world (default: v3s1 when its event folders have seismograms)")
    p = sub.add_parser("sbc-pool")
    p.add_argument("--dirs", required=True, help="the seasons' directories, comma-separated, in order")
    p.add_argument("--name", default="sbc", help="the sbc run's name in each directory")
    p.add_argument("--to", required=True, help="the pooled result's JSON file")
    p.add_argument("--any-sample", action="store_true",
                   help="joined runs only: pool runs that are not episodes 500-1499 (tests, pilots; not a gate result)")
    for name in ("play", "report", "sbc"):
        p = sub.add_parser(name)
        p.add_argument("--season", required=True)
        p.add_argument("--out", default="", help="season directory (default runs/v2/seasons/<season>)")
        if name == "play":
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--policies", default=",".join(POLICIES))
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--stop", type=int, default=None)
            p.add_argument("--forecast-module", default=None)
            p.add_argument("--logs", action="store_true")
        if name == "report":
            p.add_argument("--selection", default=None, help="the task selection (scripts/v3_select_tasks.py)")
        if name == "sbc":
            p.add_argument("--max-n", type=int, default=None, help="default 500 (V2), 1000 (--tables joined)")
            p.add_argument("--start", type=int, default=None, help="default 0 (V2), 500 (--tables joined)")
            p.add_argument("--name", default="sbc", help="writes <season>/<name>.json and <name>_bins.npz")
            p.add_argument("--tables", default=None, choices=["joined"],
                           help="joined: the joined-oracle gate's two tables (minutes 2-3, 4-720) in place of V2's")
    a = ap.parse_args()
    if a.cmd == "sbc-pool":
        out = sbc_pool([Path(d) for d in a.dirs.split(",") if d], a.name, not a.any_sample)
        Path(a.to).write_bytes(E.dumps(out, indent=1))
        if out.get("tables_set") == "joined":
            log(json.dumps({"label": out["label"], "n_episodes": out["n_episodes"], "pass": out["pass"],
                            "gate_sample": out["gate_sample"],
                            "pooled_failing": {k: t["part"]["failing_deciles"] for k, t in out["tables"].items()},
                            "seasons_failing": [s["season"] for s in out["seasons"]
                                                if not all(q["pass"] for q in s["season_part"].values())]}))
            return 0
        log(json.dumps({"label": out["label"], "n_episodes": out["n_episodes"], "pass": out["pass"],
                        "pooled_failing": out["pooled"]["part"]["failing_deciles"],
                        "seasons_failing": [s["season"] for s in out["seasons"] if not s["season_part"]["pass"]]}))
        return 0
    sd = Path(a.out) if a.out else SEASONS / a.season
    if a.cmd == "play":
        settings = {"forecast_module": a.forecast_module} if a.forecast_module else {}
        n = play(sd, a.policies.split(","), a.workers, settings, a.start, a.stop, a.logs)
        log(f"played {n} episodes")
        return 0
    if a.cmd == "pick":
        print(" ".join(pick(sd, a.n, [s for s in a.strata.split(",") if s], a.start)))
        return 0
    if a.cmd == "score-logs":
        for out in score_logs(sd, Path(a.runs), a.tag, a.label, load_selection(a.selection), a.world):
            print(model_table(out))
        return 0
    if a.cmd == "report":
        out = report(sd, load_selection(a.selection))
        (sd / "report.json").write_bytes(E.dumps(out, indent=1))
        log(json.dumps({k: out.get(k) for k in ("label", "n_rows", "rho", "gate")}, indent=1))
        for name, m in (out.get("models") or {}).items():
            log(f"model {name} [{m['label']}]: {m['n_finished']} of {m['n_logs']} finished; rho "
                + json.dumps({k: (None if v is None else round(v, 4)) for k, v in (m["rho"] or {}).items()}))
        return 0
    out = sbc(sd, a.max_n, a.start, sd / f"{a.name}_bins.npz", a.tables)
    (sd / f"{a.name}.json").write_bytes(E.dumps(out, indent=1))
    if out.get("tables_set") == "joined":
        log(json.dumps({"label": out["label"], "start": out["start"], "n_episodes": out["n_episodes"],
                        "gate_sample": out["sample"]["gate_sample"], "season_part": out["gate"]["season_part"]["pass"],
                        "tables": {k: t["season_part"]["pass"] for k, t in out["tables"].items()}}))
        return 0
    log(json.dumps({"label": out["label"], "start": out["start"], "n_episodes": out["n_episodes"],
                    "season_part": out["gate"]["season_part"]["pass"], "release_rule": out["reliability"]["pass"]}))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
