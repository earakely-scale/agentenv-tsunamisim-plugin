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
          replay). A season generated with --dry-run is labelled DRY RUN everywhere.
  sbc     simulation-based calibration of P(Y >= theta) (oracle.reliability) over the first --max-n episodes at
          fixed minutes after the origin -> <season>/sbc.json. The gate: every decile within +-0.03.

Usage:
  .venv/bin/python -I scripts/v2_season_report.py play --season S [--workers k] [--policies R0,R1,R2,R3,bayes]
  .venv/bin/python -I scripts/v2_season_report.py report --season S
  .venv/bin/python -I scripts/v2_season_report.py sbc --season S [--max-n 500]
"""

from __future__ import annotations

import argparse
import json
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
from tsunamisim_core.logs import episode_log, write_log
from tsunamisim_core.session import Session
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

SEASONS = ROOT / "runs" / "v2" / "seasons"
POLICIES = ("R0", "R1", "R2", "R3", "bayes")
GATE_RHO_R3 = 0.25
REPORT_VERSION = "v2-season-report-2"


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
        if not np.array_equal(grid, res.t_grid):
            raise ValueError(f"{s.event_id}: the oracle's minute grid differs from the session's")
        w = O.Weights.from_zones(s.zones, res.zone_ids)
        L = O.bayes_levels(res.ec(w))
        pos = {z: i for i, z in enumerate(res.zone_ids)}
        L = L[[pos[z] for z in s.zone_ids]]
        prev = np.zeros(len(s.zone_ids), dtype=np.int8)
        for j in range(grid.size):
            ch = np.nonzero(L[:, j] != prev)[0]
            if ch.size:
                s.schedule_product(grid[j], {s.zone_ids[i]: int(L[i, j]) for i in ch}, "bayes", by="bayes")
            prev = L[:, j]


def make_policy(name: str, oracle_path: Path) -> REF.Policy:
    return BayesPolicy(oracle_path) if name == "bayes" else REF.make_policy(name)


def oracle_path(season_dir: Path, mrow: dict) -> Path:
    """The episode's oracle tables: the continuous refinement's (``scripts/v2_refine.py``, decision 8) when it ran
    the whole episode, else the generator's catalogue tables."""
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
    row = {"episode_id": eid, "index": mrow["index"], "dry_run": bool(mrow.get("dry_run")), "policies": {}}
    for name in policies:
        s = Session(eid, root, settings or {})
        REF.run_policy(s, make_policy(name, opath))
        lg = episode_log(s, name, "v2-season", score=True)
        lv = RG.levels_from_log(lg, zone_ids, res.t_grid)
        r = RG.regret_of_levels(ec, lv)
        sc = lg["score"]
        row["policies"][name] = {"R": r["R"], "EC": r["EC_policy"], "C": sc["C"], "C_idle": sc["C_idle"],
                                 "stratum": sc["stratum"], "fa": sc["fa"], "fa_zone_hours": sc["fa_zone_hours"],
                                 "n_products": len(lg["products"]), "end_reason": lg["end_reason"]}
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
    man = json.loads((season_dir / "manifest.json").read_text())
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


def report(season_dir: Path) -> dict:
    man = json.loads((season_dir / "manifest.json").read_text())
    dry = bool(man.get("dry_run"))
    rows = [json.loads(p.read_text()) for p in sorted((season_dir / "rows").glob("*.json"))]
    rows.sort(key=lambda r: r["index"])
    pols = [p for p in POLICIES if rows and all(p in r["policies"] for r in rows)]
    rr = [{p: r["policies"][p]["R"] for p in pols} for r in rows]
    label = "DRY RUN" if dry else ("DEBUG (catalogue mode)" if man["season"]["mode"] == "catalogue" else "season")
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
                   "note": ("DRY RUN: not a gate result" if dry else
                            "catalogue mode: not a gate result" if man["season"]["mode"] == "catalogue" else
                            "on the season as generated")}
    out["skill"] = {p: scoring.skill([{"C": r["policies"][p]["C"], "C_idle": r["policies"][p]["C_idle"],
                                       "stratum": r["policies"][p]["stratum"], "fa": r["policies"][p]["fa"],
                                       "fa_zone_hours": r["policies"][p]["fa_zone_hours"]} for r in rows])["overall"]
                    for p in pols}
    out["cost_calibration"] = {p: RG.calibration_of_cost([{"C": r["policies"][p]["C"], "EC": r["policies"][p]["EC"]}
                                                          for r in rows]) for p in pols}
    if "bayes" in pols:
        out["bayes_regret_total"] = float(sum(x["bayes"] for x in rr))
    out["strata"] = {s: sum(1 for r in rows if r["policies"]["R0"]["stratum"] == s) for s in ("threat", "advisory",
                                                                                             "null")}
    out["oracle_quality"] = oracle_quality(season_dir, man)
    return out


ESS_MINUTES = (5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 360, 720, 1439)


def oracle_quality(season_dir: Path, man: dict) -> dict:
    """ESS over time and, for continuous truth (decision 8), the SE certificate (``regret.se_certificate``). In
    catalogue mode the collapse of the weights is the exact posterior, so no certificate applies."""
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
        out["se_certificate"] = {"note": "catalogue mode (tests and debugging): the posterior is exact; no certificate"}
    return out


def sbc(season_dir: Path, max_n: int = 500) -> dict:
    man = json.loads((season_dir / "manifest.json").read_text())
    rows = man["episodes"][:max_n]
    root = season_dir / "root"
    ps, ys = [], []
    for r in rows:
        res = O.read_result(oracle_path(season_dir, r))
        truth = D.load_truth(root, r["episode_id"])
        p, y = O.sbc_pairs(res, O.truth_hits(truth, res.zone_ids, res.horizon))
        ps.append(p)
        ys.append(y)
    rel = O.reliability(np.concatenate(ps), np.concatenate(ys)) if ps else {"pass": False, "n_pairs": 0}
    dry = bool(man.get("dry_run"))
    return {"label": "DRY RUN" if dry else "season", "dry_run": dry, "n_episodes": len(rows),
            "check_minutes": list(O.SBC_CHECK_MIN), "reliability": rel,
            "note": "DRY RUN: not a gate result" if dry else "oracle SBC gate: every judged decile within +-0.03"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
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
        if name == "sbc":
            p.add_argument("--max-n", type=int, default=500)
    a = ap.parse_args()
    sd = Path(a.out) if a.out else SEASONS / a.season
    if a.cmd == "play":
        settings = {"forecast_module": a.forecast_module} if a.forecast_module else {}
        n = play(sd, a.policies.split(","), a.workers, settings, a.start, a.stop, a.logs)
        log(f"played {n} episodes")
        return 0
    if a.cmd == "report":
        out = report(sd)
        (sd / "report.json").write_bytes(E.dumps(out, indent=1))
        log(json.dumps({k: out.get(k) for k in ("label", "n_rows", "rho", "gate")}, indent=1))
        return 0
    out = sbc(sd, a.max_n)
    (sd / "sbc.json").write_bytes(E.dumps(out, indent=1))
    log(json.dumps({"label": out["label"], "n_episodes": out["n_episodes"], "pass": out["reliability"]["pass"]}))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
