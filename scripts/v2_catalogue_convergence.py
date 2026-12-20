#!/usr/bin/env python3
"""Catalogue-truth convergence experiment, v2-catconv-2 (docs/v2/oracle.md, "Amendment 1"; the design and the rule
were committed before the run).

The source is a catalogue row; the zone-level randomness (every gauge's site term eps and every station's
discrepancy, the zone gauges included) is drawn per episode by the generator (v2-season-5 on a zone-int catalogue)
and integrated by the oracle (tsunamisim_v2.integrated, v2-oracle-0.4). Each episode's truth is a row among the
first --truth-rows (10,000); the episode is scored by the oracles over the first N rows for every N in --sizes
(20k, 40k, 80k), from one pass. (v2-catconv-1, run 2, used a catalogue whose rows carried their own zone
discrepancy, with oracle.run_episode_nested; a catalogue without zone-int meta still runs that way.)

Stages:

  build     the 40k catalogue with every row's zone discrepancy (v2_generate_season.build_catalogue --zone-disc)
  generate  episodes [--start, --stop) of the experiment's season (catalogue mode, truths in the first rows; no
            oracle), then the merge
  run       for each episode: the nested oracles, V1's references R0, R2 and R3 played once through V1's Session, and
            per N the Bayes risk (the Bayes action's posterior expected cost), its realised cost, the references'
            regrets and the posterior's effective rows over time -> <out>/rows/<episode_id>.json
  validate  for the first --n episodes: the oracle over the first --size rows without pruning against the pruned one
  cost      for the first --n episodes: each N's oracle on its own (wall time per episode)
  report    the paired Bayes-risk differences with SEs, pooled and by stratum, the pre-stated rule and the N choice,
            ESS over time, rho(R2) and rho(R3) per N, realised minus expected cost, SBC reliability by decile of p,
            the zone engine's and the eps quadrature's tolerances, and the cost per episode -> <out>/report.json

Usage:
  .venv/bin/python -I scripts/v2_catalogue_convergence.py build --catalogue-dir DIR --store greens.npz --out cat.npz
  .venv/bin/python -I scripts/v2_catalogue_convergence.py generate --out DIR --catalogue cat.npz --store greens.npz
        --start 0 --stop 30 [--workers 6]
  .venv/bin/python -I scripts/v2_catalogue_convergence.py run --out DIR --start 0 --stop 30 [--workers 6]
        [--reverse] [--bound-file FILE]
  .venv/bin/python -I scripts/v2_catalogue_convergence.py validate|cost --out DIR --n 2
  .venv/bin/python -I scripts/v2_catalogue_convergence.py report --out DIR
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v2_generate_season as G

from tsunamisim_core import data as D
from tsunamisim_core import references as REF
from tsunamisim_core.logs import episode_log
from tsunamisim_core.session import Session
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import integrated as INT
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

VERSION = "v2-catconv-2"
SEASON = "catconv"
SEED = 7_2026_12_19
SIZES = (20_000, 40_000, 80_000)
TRUTH_ROWS = 10_000
PRUNE_NATS = 50.0
POLICIES = ("R0", "R2", "R3")
ESS_MIN = (3, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120, 180, 240, 360, 720, 1439)
SAVE_ORACLE_BELOW = 6         # oracle tables kept for the first episodes (inspection, validation)
RULE_TOL = 0.02


def log(msg: str) -> None:
    print(f"[catconv] {msg}", flush=True)


def season_dir(out: Path) -> Path:
    return out / "season"


def config(out: Path, catalogue: str | None = None, store: str | None = None, truth_rows: int = TRUTH_ROWS,
           discrepancy: str | None = None) -> G.SeasonConfig:
    sd = season_dir(out)
    p = sd / "season.json"
    if p.exists():
        sj = json.loads(p.read_text())
        return G.SeasonConfig(**{k: v for k, v in sj.items() if k not in ("generator_version", "input_sha256")},
                              out=str(sd))
    if not (catalogue and store):
        raise SystemExit("a new experiment needs --catalogue and --store")
    cfg = G.SeasonConfig(season=SEASON, seed=SEED, n=100_000, catalogue=str(Path(catalogue).resolve()),
                         store=str(Path(store).resolve()), mode="catalogue", truth_rows=truth_rows, out=str(sd))
    if discrepancy:
        cfg.inputs = {**cfg.inputs, "discrepancy": str(Path(discrepancy).resolve())}
    return cfg


# ------------------------------------------------------------------ one episode

_W: dict = {}


def _init(out: str, sizes: tuple, prune: float) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = config(Path(out))
    _W.update(out=Path(out), cfg=cfg, ph=G.Physics(cfg), sizes=tuple(sizes), prune=prune)


def oracles(ph: G.Physics, ed, sizes, prune: float, index: int, zone_rows: bool = True):
    """The nested oracles of one episode: the integrated oracle on a zone-int catalogue (its conditional zone draws
    seeded by the episode, as the generator seeds them), else run 2's oracle."""
    origin = float(ed.origin)
    if ph.zi:
        return INT.run_episode(ph.cat, ph.store, ed, ed.comcat, ph.ms, ph.rmap, ph.site_table, ph.dart_noise,
                               origin + 180.0, origin + 86400.0, ph.disc, ph.zprior, ph.zones, sizes=list(sizes),
                               prune_nats=prune, layer=ph.layer,
                               seed=G.seed_of("oracle-int", _W["cfg"].season, _W["cfg"].seed, index))
    return O.run_episode_nested(ph.cat, ph.store, ed, ed.comcat, ph.ms, ph.rmap, ph.site_table, ph.gauge_cols,
                                ph.dart_noise, origin + 180.0, origin + 86400.0, sizes=list(sizes), prune_nats=prune,
                                layer=ph.layer, disc=ph.disc, zs=ph.zs, zone_rows=zone_rows)


def ess_at(res: O.OracleResult) -> list[float]:
    m = np.rint((res.t_grid - res.origin) / 60.0).astype(int)
    e = np.asarray(res.tables["ess"], np.float64)
    return [float(e[np.flatnonzero(m >= k)[0]]) if (m >= k).any() else math.nan for k in ESS_MIN]


def episode(index: int) -> dict:
    out, cfg, ph = _W["out"], _W["cfg"], _W["ph"]
    sd = season_dir(out)
    eid = G.episode_id(cfg.season, cfg.seed, index)
    mrow = json.loads((sd / "manifest.d" / f"{eid}.json").read_text())
    root = sd / "root"
    ed = G.load_event(root, mrow["event_row"])
    t0 = time.time()
    res, stages = oracles(ph, ed, _W["sizes"], _W["prune"], index)
    t_oracle = time.time() - t0
    zones = D.load_zones(root)
    zone_ids = [z["zone_id"] for z in zones]
    w = O.Weights.from_zones(zones, zone_ids)
    truth = D.load_truth(root, eid)
    any_res = res[_W["sizes"][0]]
    t1 = time.time()
    levels, played = {}, {}
    for name in POLICIES:
        s = Session(eid, root, {})
        REF.run_policy(s, REF.make_policy(name))
        lg = episode_log(s, name, "v2-catconv", score=True)
        levels[name] = RG.levels_from_log(lg, zone_ids, any_res.t_grid)
        sc = lg["score"]
        played[name] = {"C": sc["C"], "C_idle": sc["C_idle"], "stratum": sc["stratum"]}
    t_play = time.time() - t1
    per_n = {}
    for n, r in res.items():
        if r.zone_ids != zone_ids:
            raise ValueError(f"{eid}: zones.json order differs from the oracle's zones")
        ec = r.ec(w)
        bl = O.bayes_levels(ec)
        sp, sy = O.sbc_pairs(r, O.truth_hits(truth, zone_ids, r.horizon))
        b = np.minimum((sp * 10).astype(np.int64), 9)
        per_n[str(n)] = {
            "R_bayes": float(ec.min(axis=1).sum()),
            "C_bayes": RG.realised_cost(bl, truth, zones, r.t_grid, r.horizon),
            "policies": {p: {k: v for k, v in RG.regret_of_levels(ec, levels[p]).items() if k != "per_zone"}
                         for p in POLICIES},
            "ess": ess_at(r),
            # SBC accumulators per decile of p: pairs, sum of p, sum of hits
            "sbc": {"n": np.bincount(b, minlength=10).tolist(),
                    "sum_p": np.bincount(b, weights=sp, minlength=10).tolist(),
                    "sum_y": np.bincount(b, weights=sy, minlength=10).tolist()},
            "p_se_max": float(np.max(r.tables["p_se"])) if "p_se" in r.tables else None}
        if "zone_engine" in r.meta:
            per_n[str(n)]["zone_engine"] = r.meta["zone_engine"]
            per_n[str(n)]["eps_quadrature"] = r.meta["eps_quadrature"]
        if index < SAVE_ORACLE_BELOW:
            O.write_result(out / "oracle" / str(n) / f"{eid}.npz", r)
    row = {"version": VERSION, "episode_id": eid, "index": index, "truth_row": mrow["scenario"]["row"],
           "catalogue_index": mrow["scenario"]["catalogue_index"], "mw": mrow["scenario"]["mw"],
           "prune_nats": _W["prune"], "sizes": list(_W["sizes"]), "played": played, "per_n": per_n,
           "stages": stages, "seconds": {"oracle": round(t_oracle, 2), "play": round(t_play, 2)},
           "ess_minutes": list(ESS_MIN),
           "oracle_version": next(iter(res.values())).meta.get("oracle_version")}
    (out / "rows").mkdir(parents=True, exist_ok=True)
    (out / "rows" / f"{eid}.json").write_bytes(E.dumps(row, indent=1))
    return {"episode_id": eid, "index": index, "oracle_s": t_oracle}


def _pool(workers: int, out: Path, sizes, prune: float):
    """Workers with the season's physics loaded. On Linux they fork from this process once it has loaded it, so the
    Green's functions and the catalogue are one copy that every worker shares (about 1.6 GB less per worker); on
    macOS (fork is unsafe with Accelerate) every spawned worker loads its own."""
    if sys.platform.startswith("linux"):
        _init(str(out), tuple(sizes), prune)
        return cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"))
    return cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                  initargs=(str(out), tuple(sizes), prune))


def _bound(path: str | None) -> int | None:
    """The split point in a --bound-file (its first word), read afresh each time; None without one."""
    if not path or not Path(path).exists():
        return None
    w = Path(path).read_text().split()
    return int(w[0]) if w else None


def run(out: Path, start: int, stop: int, workers: int, sizes=SIZES, prune: float = PRUNE_NATS,
        reverse: bool = False, bound_file: str | None = None, cap_file: str | None = None) -> None:
    """The episodes [start, stop) without a row, in ascending order (descending with ``reverse``), ``workers`` at a
    time. With ``bound_file``, two machines share the range without computing a row twice: the ascending one takes
    only episodes below the file's number B, the descending one only those at or above it. An episode is submitted
    when a worker is free, after the file is read again (so B can be moved while both run, into the gap between the
    two "submit" frontiers in their logs) and after its row is checked for again (a row copied in since the start is
    skipped). With ``cap_file``, at most min(workers, the file's number) episodes are in flight, read again before
    each submission and at least once a minute: on a shared machine the pool is forked at its full size (an idle
    forked worker costs little) and the number running is raised or lowered without stopping the episodes in
    flight."""
    idx = [i for i in range(start, stop)
           if not (out / "rows" / f"{G.episode_id(SEASON, SEED, i)}.json").exists()]
    if reverse:
        idx.reverse()

    def allowed(i: int) -> bool:
        b = _bound(bound_file)
        return b is None or (i >= b if reverse else i < b)

    def cap() -> int:
        c = _bound(cap_file)
        return workers if c is None else max(1, min(workers, c))

    t0 = time.time()
    if workers <= 1:
        _init(str(out), tuple(sizes), prune)
        for k, i in enumerate(idx, 1):
            if not allowed(i):
                log(f"stopped at the bound {_bound(bound_file)}")
                break
            r = episode(i)
            log(f"episode {i}: {r['episode_id']} oracle {r['oracle_s']:.0f} s ({k}/{len(idx)}, "
                f"{time.time() - t0:.0f} s)")
        return
    failed: list[int] = []
    nxt, k = 0, 0
    with _pool(workers, out, sizes, prune) as ex:
        futs: dict = {}

        def submit() -> None:
            nonlocal nxt
            while len(futs) < cap() and nxt < len(idx) and allowed(idx[nxt]):
                i = idx[nxt]
                nxt += 1
                if (out / "rows" / f"{G.episode_id(SEASON, SEED, i)}.json").exists():
                    continue
                futs[ex.submit(episode, i)] = i
                log(f"submit {i}")

        submit()
        while futs:
            done, _ = cf.wait(futs, timeout=60 if cap_file else None, return_when=cf.FIRST_COMPLETED)
            broken = False
            for f in done:
                i = futs.pop(f)
                k += 1
                try:
                    r = f.result()
                except cf.BrokenExecutor:   # a worker died (e.g. out of memory): every episode in flight fails
                    failed = sorted(set(failed) | {i} | set(futs.values()))
                    log(f"the pool broke (a worker died); episodes not done: {failed}: run again to finish them")
                    broken = True
                    break
                except Exception as e:  # noqa: BLE001  (v2-catconv-2: one error no longer hides the others)
                    failed.append(i)
                    log(f"episode {i}: FAILED, no row written\n" + "".join(traceback.format_exception(e)))
                    continue
                el = time.time() - t0
                log(f"episode {r['index']}: {r['episode_id']} oracle {r['oracle_s']:.0f} s ({k} done, {el:.0f} s, "
                    f"{len(idx) - nxt} not yet submitted)")
            if broken:
                break
            submit()
        if nxt < len(idx) and not failed:
            log(f"stopped at the bound {_bound(bound_file)}: next would be {idx[nxt]}")
    if failed:
        raise SystemExit(f"{len(set(failed))} episodes without a row: {sorted(set(failed))}")


# ------------------------------------------------------------------ validation and cost

def _validate_job(args) -> dict:
    index, size = args
    out, cfg, ph = _W["out"], _W["cfg"], _W["ph"]
    sd = season_dir(out)
    eid = G.episode_id(cfg.season, cfg.seed, index)
    mrow = json.loads((sd / "manifest.d" / f"{eid}.json").read_text())
    ed = G.load_event(sd / "root", mrow["event_row"])
    zones = D.load_zones(sd / "root")
    w = O.Weights.from_zones(zones, [z["zone_id"] for z in zones])
    t0 = time.time()
    exact, _ = oracles(ph, ed, [size], math.inf, index)
    t_exact = time.time() - t0
    t0 = time.time()
    pruned, stages = oracles(ph, ed, [size], _W["prune"], index)
    t_pruned = time.time() - t0
    a, b = exact[size], pruned[size]
    ea, eb = a.ec(w), b.ec(w)
    return {"episode_id": eid, "index": index, "size": size, "seconds_exact": round(t_exact, 1),
            "seconds_pruned": round(t_pruned, 1), "R_exact": float(ea.min(axis=1).sum()),
            "R_pruned": float(eb.min(axis=1).sum()),
            "max_abs_diff": {k: float(np.max(np.abs(np.asarray(a.tables[k], np.float64)
                                                    - np.asarray(b.tables[k], np.float64)))) for k in O.TABLE_KEYS},
            "bayes_levels_equal": bool(np.array_equal(O.bayes_levels(ea), O.bayes_levels(eb))),
            "stages": stages}


def _cost_job(args) -> dict:
    index, size = args
    out, cfg, ph = _W["out"], _W["cfg"], _W["ph"]
    sd = season_dir(out)
    eid = G.episode_id(cfg.season, cfg.seed, index)
    mrow = json.loads((sd / "manifest.d" / f"{eid}.json").read_text())
    ed = G.load_event(sd / "root", mrow["event_row"])
    t0 = time.time()
    _, stages = oracles(ph, ed, [size], _W["prune"], index)
    return {"episode_id": eid, "index": index, "size": size, "seconds": round(time.time() - t0, 1), "stages": stages}


def _variant_job(index: int) -> dict:
    """The diagnostic oracle that reads zone gauges like every other station (``zone_rows`` False): it does not
    know each row's own zone residual. Bayes risk and ESS per N on the same episode."""
    out, cfg, ph = _W["out"], _W["cfg"], _W["ph"]
    sd = season_dir(out)
    eid = G.episode_id(cfg.season, cfg.seed, index)
    mrow = json.loads((sd / "manifest.d" / f"{eid}.json").read_text())
    ed = G.load_event(sd / "root", mrow["event_row"])
    zones = D.load_zones(sd / "root")
    w = O.Weights.from_zones(zones, [z["zone_id"] for z in zones])
    t0 = time.time()
    res, stages = oracles(ph, ed, _W["sizes"], _W["prune"], index, zone_rows=False)
    return {"episode_id": eid, "index": index, "seconds": round(time.time() - t0, 1),
            "per_n": {str(n): {"R_bayes": float(r.ec(w).min(axis=1).sum()), "ess": ess_at(r)} for n, r in res.items()},
            "stages": stages}


def side_runs(out: Path, kind: str, n: int, workers: int, sizes, prune: float) -> list[dict]:
    jobs = [(i, s) for i in range(n) for s in sizes]
    fn = _validate_job if kind == "validate" else _cost_job
    if kind == "variant":
        jobs, fn = list(range(n)), _variant_job
    res = []
    with _pool(workers, out, sizes, prune) as ex:
        for r in ex.map(fn, jobs):
            log(json.dumps({k: v for k, v in r.items() if k != "stages"}))
            res.append(r)
    (out / f"{kind}.json").write_bytes(E.dumps({"version": VERSION, "prune_nats": prune, "runs": res}, indent=1))
    return res


# ------------------------------------------------------------------ report

def paired(a: np.ndarray, b: np.ndarray, ref: np.ndarray) -> dict:
    """Mean of b - a relative to the mean of ref, its SE (sd / sqrt(n) over that mean) and the rule's verdict."""
    d = b - a
    n = d.size
    mr = float(ref.mean())
    rel = float(d.mean()) / mr
    se = float(d.std(ddof=1)) / math.sqrt(n) / mr if n > 1 else math.nan
    return {"n": int(n), "mean_diff": float(d.mean()), "mean_ref": mr, "rel": rel, "se_rel": se,
            "bound": abs(rel) + 1.96 * se, "pass": bool(abs(rel) + 1.96 * se < RULE_TOL)}


def _ess(rows: list[list]) -> np.ndarray:
    return np.array([[math.nan if x is None else x for x in r] for r in rows], np.float64)


def report(out: Path) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted((out / "rows").glob("*.json"))]
    rows.sort(key=lambda r: r["index"])
    # a row written before 0.6 has no oracle_version; one report never pools two oracles
    versions = sorted({str(r.get("oracle_version")) for r in rows})
    if len(versions) > 1:
        raise SystemExit(f"{out}: rows from more than one oracle version: {versions}")
    sizes = rows[0]["sizes"]
    R = {n: np.array([r["per_n"][str(n)]["R_bayes"] for r in rows]) for n in sizes}
    C = {n: np.array([r["per_n"][str(n)]["C_bayes"] for r in rows]) for n in sizes}
    truth_rows = json.loads((season_dir(out) / "season.json").read_text())["truth_rows"]
    rep = {"version": VERSION, "n_episodes": len(rows), "sizes": sizes, "truth_rows": truth_rows,
           "prune_nats": rows[0]["prune_nats"],
           "label": "8' catalogue and store (n80000: the physics agent's n40000 extended with main's builder), "
                    "not the final 4' r14 store",
           "R_mean": {str(n): float(R[n].mean()) for n in sizes},
           "R_sd": {str(n): float(R[n].std(ddof=1)) for n in sizes},
           "C_bayes_mean": {str(n): float(C[n].mean()) for n in sizes}}
    doublings = {}
    for a, b in itertools.pairwise(sizes):
        doublings[f"{a}->{b}"] = {"relative_to_larger_N": paired(R[a], R[b], R[b]),
                                  "relative_to_smaller_N": paired(R[a], R[b], R[a])}
    rep["paired"] = doublings
    keys = list(doublings)
    strata = {s_: np.array([r["played"]["R0"]["stratum"] == s_ for r in rows]) for s_ in ("threat", "advisory", "null")}
    rep["paired_by_stratum"] = {k: {s_: (paired(R[a][m], R[b][m], R[b][m]) if m.sum() > 1 else {"n": int(m.sum())})
                                    for s_, m in strata.items()}
                                for k, (a, b) in zip(keys, itertools.pairwise(sizes), strict=True)}
    rule = {"tol": RULE_TOL, "statement": "N passes if |mean delta| / mean R_2N + 1.96 SE < 0.02 (pooled)",
            "pass_by_doubling": {k: doublings[k]["relative_to_larger_N"]["pass"] for k in keys}}
    # the N choice (amendment 1): N* = the smallest N whose doubling passes; 2N* if the threat-stratum bound at N*
    # exceeds 2% and the oracle's cost at 2N* stays under 60 s per episode
    n_star = next((a for k, (a, _b) in zip(keys, itertools.pairwise(sizes), strict=True)
                   if doublings[k]["relative_to_larger_N"]["pass"]), None)
    cost_alone = {}
    cp = out / "cost.json"
    if cp.exists():
        runs = json.loads(cp.read_text())["runs"]
        cost_alone = {n: float(np.mean([r["seconds"] for r in runs if r["size"] == n]))
                      for n in sizes if any(r["size"] == n for r in runs)}
    if n_star is not None:
        k = keys[sizes.index(n_star)]
        thr = rep["paired_by_stratum"][k]["threat"]
        c2 = cost_alone.get(2 * n_star)
        rule.update({"N_star": n_star, "threat_bound_at_N_star": thr.get("bound"),
                     "cost_alone_s_at_2N_star": c2})
        use2 = thr.get("bound") is not None and thr["bound"] > RULE_TOL and c2 is not None and c2 < 60.0
        rule.update({"outcome": "adopt catalogue truth with exact enumeration", "N": 2 * n_star if use2 else n_star,
                     "N_reason": ("2N*: threat bound above 2% and 2N* under 60 s per episode" if use2 else
                                  "N*" + ("" if thr.get("bound") is None or thr["bound"] <= RULE_TOL else
                                          " (threat bound above 2%, but 2N* costs 60 s or more per episode, or its "
                                          "cost was not measured)"))})
    else:
        rule["outcome"] = "no tested doubling passes: the lead decides (trend and implied N below)"
        rels = [abs(doublings[k]["relative_to_larger_N"]["rel"]) for k in keys]
        if len(rels) >= 2 and rels[-2] > rels[-1] > 0:
            a_exp = math.log2(rels[-2] / rels[-1])
            # N whose doubling would pass (the smaller N of a doubling), extrapolating the last two doublings' decay
            rule.update({"power": a_exp, "implied_N": sizes[-2] * (rels[-1] / RULE_TOL) ** (1.0 / a_exp)})
        else:
            rule.update({"power": None, "implied_N": None, "note": "no decreasing trend through the last doublings"})
    rep["rule"] = rule
    rep["realised_minus_expected"] = {str(n): {"mean": float((C[n] - R[n]).mean()),
                                               "se": float((C[n] - R[n]).std(ddof=1) / math.sqrt(len(rows)))}
                                      for n in sizes}
    if "sbc" in rows[0]["per_n"][str(sizes[0])]:
        rep["sbc"] = {}
        for n in sizes:
            acc = {k: np.sum([r["per_n"][str(n)]["sbc"][k] for r in rows], axis=0) for k in ("n", "sum_p", "sum_y")}
            bins = []
            for k in range(10):
                m = float(acc["n"][k])
                if m == 0:
                    bins.append({"bin": [k / 10, (k + 1) / 10], "n": 0})
                    continue
                mp, fy = acc["sum_p"][k] / m, acc["sum_y"][k] / m
                bins.append({"bin": [k / 10, (k + 1) / 10], "n": int(m), "mean_p": round(float(mp), 5),
                             "freq": round(float(fy), 5), "gap": round(float(fy - mp), 5),
                             "binomial_se": round(math.sqrt(max(mp * (1 - mp), 1e-12) / m), 5)})
            rep["sbc"][str(n)] = {"check_min": list(O.SBC_CHECK_MIN), "bins": bins,
                                  "note": "pairs of one episode are correlated: the binomial SE understates"}
    if "zone_engine" in rows[0]["per_n"][str(sizes[0])]:
        ze = [r["per_n"][str(sizes[-1])]["zone_engine"] for r in rows]
        eq = [r["per_n"][str(sizes[-1])]["eps_quadrature"] for r in rows]
        pse = np.array([r["per_n"][str(n)]["p_se_max"] for r in rows for n in sizes], np.float64)
        rep["tolerances"] = {
            "p_se_max": {"median": float(np.median(pse)), "q90": float(np.quantile(pse, 0.9)),
                         "max": float(pse.max())},
            "uncovered_max": {"median": float(np.median([z.get("uncovered_max", 0.0) for z in ze])),
                              "max": float(np.max([z.get("uncovered_max", 0.0) for z in ze]))},
            "ess_min_cond_median": float(np.median([z["ess_min_cond"] for z in ze if z.get("ess_min_cond")]
                                                   or [math.nan])),
            "tail_rows_per_episode": float(np.mean([z.get("tail_rows", 0) for z in ze])),
            "tail_se_max": {"median": float(np.median([z.get("tail_se_max", 0.0) for z in ze])),
                            "max": float(np.max([z.get("tail_se_max", 0.0) for z in ze]))},
            "eps_tail_over_episodes": int(sum(1 for q in eq if q["tail_over"])),
            "eps_tail_over_total": int(sum(q["tail_over"] for q in eq)),
            "eps_quad_over_total": int(sum(q.get("quad_over", 0) for q in eq))}
    ess = {str(n): _ess([r["per_n"][str(n)]["ess"] for r in rows]) for n in sizes}
    rep["ess"] = {"minutes": rows[0]["ess_minutes"],
                  "quantiles": {n: {q: [round(float(x), 2) for x in np.nanquantile(e, float(q), axis=0)]
                                    for q in ("0.1", "0.5", "0.9")} for n, e in ess.items()}}
    rr = {n: [{p: r["per_n"][str(n)]["policies"][p]["R"] for p in POLICIES} for r in rows] for n in sizes}
    rep["rho"] = {}
    for n in sizes:
        q = RG.rho(rr[n], ["R2", "R3"])
        rep["rho"][str(n)] = {"rho": q["rho"], "rho_se": q["rho_se"], "R_total": q["R"] | {"R0": q["R_baseline"]}}
    t = np.array([r["seconds"]["oracle"] for r in rows])
    rep["cost"] = {"joint_pass_s_mean": float(t.mean()), "joint_pass_s_median": float(np.median(t)),
                   "joint_pass_s_max": float(t.max()), "play_s_mean": float(np.mean([r["seconds"]["play"]
                                                                                    for r in rows]))}
    cp = out / "cost.json"
    if cp.exists():
        runs = json.loads(cp.read_text())["runs"]
        rep["cost"]["alone_s_mean"] = {str(n): float(np.mean([r["seconds"] for r in runs if r["size"] == n]))
                                       for n in sizes if any(r["size"] == n for r in runs)}
        rep["cost"]["alone_n_episodes"] = len({r["index"] for r in runs})
    xp = out / "variant.json"
    if xp.exists():
        runs = {r["index"]: r for r in json.loads(xp.read_text())["runs"]}
        both = [r for r in rows if r["index"] in runs]
        rep["zone_rows_diagnostic"] = {
            "n": len(both),
            "note": "the same episodes, the oracle reading zone gauges like every other station (it does not know "
                    "each row's own zone residual)",
            "R_mean_exact": {str(n): float(np.mean([r["per_n"][str(n)]["R_bayes"] for r in both])) for n in sizes},
            "R_mean_zone_integrated": {str(n): float(np.mean([runs[r["index"]]["per_n"][str(n)]["R_bayes"]
                                                              for r in both])) for n in sizes},
            "ess_median_exact": {str(n): [round(float(x), 3) for x in np.nanmedian(
                _ess([r["per_n"][str(n)]["ess"] for r in both]), axis=0)] for n in sizes},
            "ess_median_zone_integrated": {str(n): [round(float(x), 3) for x in np.nanmedian(
                _ess([runs[r["index"]]["per_n"][str(n)]["ess"] for r in both]), axis=0)] for n in sizes}}
    vp = out / "validate.json"
    if vp.exists():
        runs = json.loads(vp.read_text())["runs"]
        rep["pruning_check"] = [{k: r[k] for k in ("index", "size", "R_exact", "R_pruned", "max_abs_diff",
                                                   "bayes_levels_equal", "seconds_exact", "seconds_pruned")}
                                for r in runs]
    kept = [[q["kept"] for q in r["stages"]] for r in rows]
    rep["stages_kept_median"] = {str(n): [float(np.median([k[s][str(n)] for k in kept]))
                                          for s in range(len(kept[0]))] for n in sizes}
    rep["stage_end_min"] = [q["t_end_min"] for q in rows[0]["stages"]]
    rep["strata"] = {s: sum(1 for r in rows if r["played"]["R0"]["stratum"] == s)
                     for s in ("threat", "advisory", "null")}
    md = season_dir(out) / "manifest.d"
    if md.exists():
        # the generator's fixes (v2-season-5): DARTs dropped by the step rule, new (residual of a whole-record tide
        # fit) and old (v4: the raw level across gaps, a diagnostic); gauges whose pre-origin residual steps by more
        # than 0.5 m before and after the despiking of the real noise windows
        ms = [json.loads(q.read_text()) for q in sorted(md.glob("*.json"))]
        new = np.array([len(m["dropped"].get("dart_level_step", [])) for m in ms], np.float64)
        old = np.array([len(m["dropped"].get("dart_level_step_v4", [])) for m in ms], np.float64)
        nd = np.array([m.get("n_darts", 0) for m in ms], np.float64)
        ng = np.array([m.get("n_gauges", 0) for m in ms], np.float64)
        sb = np.array([len((m.get("pre_origin_spike_steps") or {}).get("before", [])) for m in ms], np.float64)
        sa = np.array([len((m.get("pre_origin_spike_steps") or {}).get("after", [])) for m in ms], np.float64)
        desp = np.array([sum((m.get("despiked") or {}).values()) for m in ms], np.float64)
        rep["generator"] = {
            "n_episodes": len(ms), "version": sorted({m.get("generator_version") for m in ms}),
            "dart_step_drops_per_episode": {"new_rule": float(new.mean()), "old_rule_v4": float(old.mean())},
            "dart_step_drop_rate": {"new_rule": float(new.sum() / max(nd.sum() + new.sum(), 1.0)),
                                    "old_rule_v4": float(old.sum() / max(nd.sum() + new.sum(), 1.0))},
            "darts_per_episode": float(nd.mean()),
            "gauge_spike_rate": {"before": float(sb.sum() / max(ng.sum(), 1.0)),
                                 "after": float(sa.sum() / max(ng.sum(), 1.0)), "threshold_m": 0.5},
            "despiked_samples_per_episode": float(desp.mean()), "gauges_per_episode": float(ng.mean())}
    return rep


# ------------------------------------------------------------------ CLI

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--catalogue-dir", required=True)
    b.add_argument("--store", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--workers", type=int, default=6)
    b.add_argument("--zone-disc", default=str(G.DEFAULT_INPUTS["discrepancy"]))
    for name in ("generate", "run", "validate", "cost", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name == "generate":
            p.add_argument("--catalogue", default=None)
            p.add_argument("--store", default=None)
            p.add_argument("--truth-rows", type=int, default=TRUTH_ROWS)
            p.add_argument("--discrepancy", default=None, help="default: data/v2/discrepancy/discrepancy.json")
        if name in ("generate", "run"):
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--stop", type=int, required=True)
        if name == "run":
            p.add_argument("--reverse", action="store_true", help="descending order")
            p.add_argument("--bound-file", default=None,
                           help="split [start, stop) with another machine at the number in this file (run's doc)")
            p.add_argument("--cap-file", default=None,
                           help="at most this file's number of episodes in flight, read again as it runs (run's doc)")
        if name in ("validate", "cost"):
            p.add_argument("--n", type=int, default=2)
        if name != "report":
            p.add_argument("--workers", type=int, default=6)
            p.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
            p.add_argument("--prune", type=float, default=PRUNE_NATS)
    a = ap.parse_args()
    if a.cmd == "build":
        info = G.build_catalogue(Path(a.catalogue_dir), Path(a.store), Path(a.out),
                                 Path(G.DEFAULT_INPUTS["receivers"]), workers=a.workers, zone_disc=Path(a.zone_disc))
        log(json.dumps(info))
        return 0
    out = Path(a.out)
    if a.cmd == "report":
        rep = report(out)
        (out / "report.json").write_bytes(E.dumps(rep, indent=1))
        log(json.dumps({k: rep[k] for k in ("n_episodes", "R_mean", "paired", "rule")}, indent=1))
        return 0
    sizes = tuple(int(x) for x in a.sizes.split(","))
    if a.cmd == "generate":
        cfg = config(out, a.catalogue, a.store, a.truth_rows, a.discrepancy)
        os.environ["V2_SKIP_ORACLE"] = "1"
        G.generate(cfg, a.start, a.stop, a.workers)
        G.merge(cfg.dir)
        return 0
    if a.cmd == "run":
        run(out, a.start, a.stop, a.workers, sizes, a.prune, a.reverse, a.bound_file, a.cap_file)
        return 0
    side_runs(out, a.cmd, a.n, a.workers, sizes, a.prune)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    sys.exit(main())
