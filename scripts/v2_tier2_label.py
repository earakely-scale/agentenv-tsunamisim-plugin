#!/usr/bin/env python3
"""Tier 2's labels and play on one spot box (docs/v2/tier2.md, "The gate's evaluation" and "Decision C"). Private.

From a plan in the bucket (keys and SHA-256 of every input; no seed of any season or catalogue):
  stage 1 (system python)  fetch every input, each checked against its SHA-256; set up the venv; then exec stage 2
  stage 2 (the venv)       the five seasons' inputs loaded once, then forked workers share them (as the season
                           generator's label pool does):
    priors   25 zone priors, zoneint.build_prior's loop and chunks unchanged, per (season, fold) with the fold's gauge
             class and site-term sd and a publicly derived seed (sha256 of "v2-tier2-approx-0/zone-prior/<season>")
    measure  the measuring wave: the plan's measuring episodes (short to long) and the longest of the rest on every
             worker; once enough have ended, the projection decides whether the run goes on (labels())
    labels   the rest, longest first, while memory allows; integrated.run_episode as the relabel runs it, with the
             fold's inputs and the seed sha256 of "v2-tier2-approx-0/oracle-int/<season>/<index>"
    play     the gate's nine policies on both tiers (v2_tier2_gate.play_episode), rows uploaded
Every result is uploaded as it is made; state.json and job.log track the run; the box's life timer bounds it. A later
box resumes: the priors and every finished label are fetched from the bucket and checked against their SHA-256.

usage (box): python3 t2label_job.py --plan KEY --deadline EPOCH [--workers 60]
"""
import os

# One BLAS thread per process, set before anything loads numpy. The parent imports numpy before the workers fork, and
# a forked worker keeps the parent's OpenBLAS thread pool: spot-81 (2026-12-30) set OMP_NUM_THREADS inside each
# worker, too late, and ran 60 workers with 64 BLAS threads each. The variables also reach stage 2 through execv.
BLAS_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS")
for _v in BLAS_ENV:
    os.environ[_v] = "1"

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, "/opt/t2boot")
try:
    import bank  # the bank's S3 helper (scripts/v2_tier2_bank.py, as /opt/t2boot/bank.py on the box)
except ImportError:          # off the box (the tests): the same file from the repo
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("bank", Path(__file__).with_name("v2_tier2_bank.py"))
    bank = _ilu.module_from_spec(_sp)
    _sp.loader.exec_module(bank)

W = Path("/opt/t2l")
CODE = W / "repo"
PY = W / "venv/bin/python"
TAG = "v2-tier2-approx-0"
BASE: dict = {}          # season -> its inputs, loaded in the parent before the workers fork
PLAN: dict = {}


def seed_pub(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blas_threads() -> int | None:
    """The thread count of the OpenBLAS numpy loaded (the wheel's bundled scipy-openblas), None if numpy's BLAS is
    not an OpenBLAS this can find (e.g. Accelerate on macOS)."""
    import ctypes
    import glob

    import numpy as np
    d = os.path.dirname(np.__file__)
    for lib in sorted(glob.glob(os.path.join(d, os.pardir, "numpy.libs", "*openblas*"))
                      + glob.glob(os.path.join(d, ".dylibs", "*openblas*"))):
        h = ctypes.CDLL(lib)
        for name in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads64_", "openblas_get_num_threads"):
            f = getattr(h, name, None)
            if f is not None:
                f.restype = ctypes.c_int
                return int(f())
    return None


def fit_workers(mem_total_gb: float, peak_gb: float, shared_gb: float, free_frac: float = 0.15,
                os_gb: float = 2.0, cap: int = 60) -> int:
    """The most workers whose measured peak private memory each, with the parent's shared pages once and the system's,
    leaves free_frac of the box's memory free."""
    return max(1, min(cap, int((mem_total_gb * (1.0 - free_frac) - shared_gb - os_gb) // peak_gb)))


def lpt_hours(lanes: list, jobs: list, n_lanes: int) -> float:
    """Hours until the last lane ends: lanes start with what their running episodes have left (s), the jobs (s) go
    longest first onto the least-loaded lane."""
    ln = sorted(list(lanes) + [0.0] * max(0, n_lanes - len(lanes)))[:max(n_lanes, len(lanes))]
    for t in sorted(jobs, reverse=True):
        j = ln.index(min(ln))
        ln[j] += t
    return max(ln or [0.0]) / 3600.0


def ratio_estimate(rows: list, boot: int = 4000, q: float = 0.95, seed: int = 0) -> dict:
    """Tier-2 over Tier-1 seconds for measured episodes, rows {"t1": s, "t2": s or None, "elapsed": s}. Point: total
    Tier-2 seconds over total Tier-1 seconds, an unfinished episode counting max(its elapsed time, the finished ones'
    ratio x its Tier-1 time) (a lower bound kept). High: the q-quantile of that ratio over bootstrap resamples of the
    episodes (the spread), never below the point nor below any unfinished episode's lower bound."""
    def point(rs):
        fin = [r for r in rs if r.get("t2") is not None]
        if not fin:
            return None
        rf = sum(r["t2"] for r in fin) / sum(r["t1"] for r in fin)
        t2 = sum(r["t2"] if r.get("t2") is not None else max(r["elapsed"], rf * r["t1"]) for r in rs)
        return t2 / sum(r["t1"] for r in rs)
    R = point(rows)
    if R is None:
        return {"n": len(rows), "n_done": 0, "R": None, "R_hi": None}
    rng = random.Random(seed)
    bs = sorted(x for x in (point([rng.choice(rows) for _ in rows]) for _ in range(boot)) if x is not None)
    per = [r["t2"] / r["t1"] for r in rows if r.get("t2") is not None]
    lbs = [r["elapsed"] / r["t1"] for r in rows if r.get("t2") is None]
    hi = max([R, bs[min(len(bs) - 1, int(q * len(bs)))]] + lbs)     # an unfinished one already past it raises it
    return {"n": len(rows), "n_done": len(per), "R": round(R, 4), "R_hi": round(hi, 4),
            "finished": [round(x, 3) for x in per], "lower_bounds": [round(x, 3) for x in lbs]}


def projection(R: float, running: list, queued: list, n_lanes: int, uptime_h: float, b: dict) -> dict:
    """Hours to the end and the all-in at ratio R: running [(Tier-1 s, elapsed s)] keep their lanes for what they have
    left (at least 10 minutes each), queued [Tier-1 s] longest first; + the plan's overhead (play, evidence, the end).
    Cost of this box at the cap price (b["rate_high"]) and at its launch price (b["rate_launch"])."""
    left = lpt_hours([max(600.0, R * t1 - el) for t1, el in running], [R * t1 for t1 in queued], n_lanes)
    end_h = uptime_h + left + b["overhead_h"] + b.get("launch_margin_h", 0.1)
    return {"R": round(R, 4), "left_h": round(left, 2), "end_h": round(end_h, 2),
            "all_in_high": round(b["spent_before"] + end_h * b["rate_high"], 2),
            "all_in_launch_price": round(b["spent_before"] + end_h * b["rate_launch"], 2)}


def uptime_h() -> float:
    return float(Path("/proc/uptime").read_text().split()[0]) / 3600.0


def private_gb(pid: int) -> float:
    try:
        for x in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if x.startswith("Private_Dirty:"):
                return int(x.split()[1]) / 1048576
    except OSError:
        pass
    return 0.0


def mem_total_gb() -> float:
    return float(next(x for x in Path("/proc/meminfo").read_text().splitlines()
                      if x.startswith("MemTotal:")).split()[1]) / 1048576


class Run:
    def __init__(self, s3, plan):
        self.s3, self.plan, self.out = s3, plan, plan["out"]
        self.state = json.loads((W / "state.json").read_text()) if (W / "state.json").exists() else {}

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with open(W / "job.log", "a") as f:
            f.write(line + "\n")

    def put(self, rel: str, doc) -> None:
        self.s3.put(f"{self.out}/{rel}", json.dumps(doc, indent=1).encode())

    def phase(self, name: str, **kw) -> None:
        self.state.update(phase=name, **{f"t_{name}": time.time()}, **kw)
        (W / "state.json").write_text(json.dumps(self.state))
        self.put("state.json", self.state)
        self.log(f"phase {name}")


# ----------------------------------------------------------------------------------------------- stage 1

def fetch(run: Run) -> None:
    dl = W / "dl"
    dl.mkdir(parents=True, exist_ok=True)
    for item in run.plan["inputs"]:
        dest = W / item["dest"]
        if item.get("unpack"):
            p = dl / Path(item["key"]).name
            run.s3.get_file(item["key"], p, sha256=item["sha256"])
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xf", str(p), "-C", str(dest)], check=True)
            p.unlink()
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            run.s3.get_file(item["key"], dest, sha256=item["sha256"])
        run.log(f"fetched {item['dest']}")
    for cmd in run.plan.get("setup", []):
        subprocess.run(cmd, shell=True, check=True, cwd=W)
        run.log(f"setup: {cmd[:120]}")
    for c in run.plan.get("checks", []):            # files inside the archives (the catalogues, the season inputs)
        if sha(W / c["path"]) != c["sha256"]:
            raise SystemExit(f"{c['path']} does not match its pin")
    run.log(f"checked {len(run.plan.get('checks', []))} files inside the archives")


# ----------------------------------------------------------------------------------------------- stage 2

def _code():
    for p in (CODE / "src", CODE / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def load_base(st: dict) -> dict:
    """Physics' pieces for one season from its seed-free settings (v2_generate_season.Physics without the season's
    seed and without the season's own zone prior)."""
    _code()
    import v2_generate_season as G

    from tsunamisim_v2 import catalogue as C
    from tsunamisim_v2 import greens, prior
    from tsunamisim_v2 import oracle as O
    inp = st["inputs"]
    cat = O.read_catalogue(W / inp["catalogue"])
    store = greens.GreensStore(W / inp["store"], kinds=("dart", "gauge", "zone"))
    rdoc = json.loads((W / inp["receivers"]).read_text())
    G.check_receivers(rdoc["receivers"], store, inp["receivers"], inp["store"])
    params = prior.load_params(W / inp["prior_params"] if inp.get("prior_params") else G.zone_of(cat.n_src))
    site_grid = G.site_grid_of(rdoc)
    if cat.meta.get("site_grid") and cat.meta["site_grid"] != site_grid:
        raise SystemExit(f"{st['season']}: catalogue and receivers are on different site grids")
    if cat.n_src != store.n_src:
        raise SystemExit(f"{st['season']}: catalogue and store differ in unit sources")
    table = prior.load_site_table(params, site_grid)
    zones = C.zone_table(store.ids)
    if [z["zone_id"] for z in zones] != list(cat.zone_ids):
        raise SystemExit(f"{st['season']}: catalogue zones differ from the store's zone table")
    if not cat.meta.get("zone_int"):
        raise SystemExit(f"{st['season']}: not a zone-int catalogue")
    return {"G": G, "cat": cat, "zi0": dict(cat.meta["zone_int"]), "store": store,
            "rmap": O.receiver_rows(store, rdoc["receivers"]), "site_table": table, "zones": zones,
            "fg": [prior.site_factor(table, z["gauge"]) if z["gauge"] else 1.0 for z in zones],
            "ms": json.loads((W / inp["magstream"]).read_text()),
            "layer": json.loads((W / inp["final_error"]).read_text())["layer"] if inp.get("final_error") else None,
            "dart_noise": json.loads((W / inp["dart_noise"]).read_text())}


def fold_inputs(season: str, fold: int, need_prior: bool = True) -> dict:
    _code()
    from tsunamisim_v2 import discrepancy as Dz
    from tsunamisim_v2 import zoneint as ZI
    x = BASE[season]
    fp = W / "approx" / f"discrepancy_f{fold}.json"
    pin = PLAN["folds"][str(fold)]
    if sha(fp) != pin["sha256"]:
        raise SystemExit(f"fold {fold}: discrepancy file does not match its pin")
    fd = json.loads(fp.read_text())
    if fd["tier2_model_error"]["base_sha256"] != PLAN["base_sha256"]:
        raise SystemExit(f"fold {fold}: combined with another base discrepancy file")
    disc = Dz.load_params(fp)
    sig = float(fd["tier2_model_error"]["sigma_eps"])
    x["cat"].meta["zone_int"] = {**x["zi0"], "sigma_eps": sig}     # the fold's site-term sd (this process only)
    out = {"disc": disc, "sigma": sig, "file_sha256": pin["sha256"]}
    if need_prior:
        zp = ZI.ZonePrior(W / "priors" / season / f"f{fold}")
        if zp.meta["discrepancy_gauge"] != disc["gauge"].to_json() or abs(float(zp.meta["sigma_eps"]) - sig) > 1e-12:
            raise SystemExit(f"{season} f{fold}: prior does not match the fold's discrepancy or site-term sd")
        out["zprior"] = zp
    return out


def build_priors(run: Run, st: dict, workers: int) -> list:
    """zoneint.build_prior's loop and chunks, unchanged, with forked workers sharing the parent's store (the
    module's store cache filled before the fork) instead of spawned ones each loading it."""
    import multiprocessing as mp

    import numpy as np
    _code()
    from tsunamisim_v2 import zoneint as ZI
    x = BASE[st["season"]]
    cat = x["cat"]
    store_path = str(W / st["inputs"]["store"])
    etas = np.load(W / st["prior_etas"])
    if not np.array_equal(np.load(W / st["prior_index"]), np.asarray(cat.index)):
        raise SystemExit(f"{st['season']}: the prior ETAs' rows are not the catalogue's")
    ZI._STORE_CACHE.clear()
    ZI._STORE_CACHE[store_path] = x["store"]
    seed = seed_pub(f"{TAG}/zone-prior/{st['season']}")
    infos = []
    with mp.get_context("fork").Pool(workers) as pool:
        for fold in range(5):
            f = fold_inputs(st["season"], fold, need_prior=False)
            p, sigma, M, chunk = f["disc"]["gauge"], f["sigma"], ZI.M0, 200
            out_dir = W / "priors" / st["season"] / f"f{fold}"
            out_dir.mkdir(parents=True, exist_ok=True)
            N, Z = cat.n, len(x["zones"])
            fl = np.lib.format.open_memmap(out_dir / "flags.npy", "w+", np.uint8, (N, Z, M))
            tz = np.lib.format.open_memmap(out_dir / "tz.npy", "w+", np.int16, (N, Z, M))
            te = np.lib.format.open_memmap(out_dir / "te.npy", "w+", np.int16, (N, Z, M, 3))
            np.save(out_dir / "etas.npy", np.asarray(etas, np.float64))
            np.save(out_dir / "index.npy", np.asarray(cat.index, np.int64))
            pj = {"zones": [{"kind": z["kind"], "row": z["row"]} for z in x["zones"]], "params": p.to_json()}
            jobs = []
            for a in range(0, N, chunk):
                b = min(N, a + chunk)
                lo, hi = int(cat.indptr[a]), int(cat.indptr[b])
                jobs.append((store_path, [int(v) for v in cat.index[a:b]], cat.units[lo:hi], cat.slip[lo:hi],
                             cat.indptr[a:b + 1] - lo, np.asarray(etas[a:b]), np.asarray(x["fg"]), pj, float(sigma),
                             M, seed))
            t0 = time.time()
            ns = 0
            for k, res in enumerate(pool.imap(ZI._prior_chunk, jobs)):
                a = k * chunk
                b = a + res[0].shape[0]
                fl[a:b], tz[a:b], te[a:b] = res[0], res[1], res[2]
                ns += res[3]
            for m in (fl, tz, te):
                m.flush()
            info = {"schema": "tsunamisim-v2-zone-prior/1", "n": int(N), "zones": int(Z), "M": int(M),
                    "cat_seed": int(seed), "seed_tag": ZI.PRIOR_SEED_TAG, "sigma_eps": float(sigma),
                    "discrepancy_gauge": p.to_json(), "series_computed": int(ns), "seconds": round(time.time() - t0, 1),
                    "catalogue_tag": cat.tag, "tier2": TAG, "fold": fold, "seed_derivation":
                    f"sha256('{TAG}/zone-prior/{st['season']}')[:8] & (2**63-1)",
                    "discrepancy": f["disc"]["version"], "discrepancy_sha256": f["file_sha256"]}
            (out_dir / "meta.json").write_text(json.dumps(info, indent=1) + "\n")
            run.s3.put(f"{run.out}/priors/{st['season']}-f{fold}-meta.json", out_dir / "meta.json")
            run.log(f"prior {st['season']} f{fold}: {info['seconds']} s, {ns} series")
            infos.append({k: info[k] for k in ("fold", "seconds", "series_computed")} | {"season": st["season"]})
    ZI._STORE_CACHE.clear()
    return infos


def label_job(season: str, ep: dict, recheck: bool = False) -> dict:
    """One episode's oracle tables (the relabel's oracle_int, with the fold's inputs and a public seed). recheck: an
    episode already labelled (on spot-81, before the BLAS pin) labelled again into oracle_recheck/ to compare."""
    _code()
    from tsunamisim_v2 import gaugenoise as GN
    from tsunamisim_v2 import integrated as INT
    from tsunamisim_v2 import oracle as O
    st = next(s for s in PLAN["seasons"] if s["season"] == season)
    t0 = time.time()
    fold = int(ep["index"]) % 5
    x = BASE[season]
    f = fold_inputs(season, fold)
    root = W / st["t2_season_dir"] / "root"
    erow = next(r for r in json.loads((root / "events.json").read_text()) if r["event_id"] == ep["episode_id"])
    ed = x["G"].load_event(root, erow)
    fits = (O.stored_gauge_fits(W / st["t2_season_dir"] / "noise" / f"{ep['episode_id']}.json")
            if st["gauge_noise"] in GN.LAWS else None)          # as the generator's oracle_tables
    origin = float(ed.origin)
    res, _ = INT.run_episode(x["cat"], x["store"], ed, ed.comcat, x["ms"], x["rmap"], x["site_table"],
                             x["dart_noise"], origin + 180.0, origin + 86400.0, f["disc"], f["zprior"], x["zones"],
                             sizes=[x["cat"].n], prune_nats=INT.PRUNE_NATS, layer=x["layer"],
                             seed=seed_pub(f"{TAG}/oracle-int/{season}/{int(ep['index'])}"),
                             dart_te=st["dart_te"], refresh_any=st["refresh_any"], gauge_mix=st["gauge_mix"],
                             gauge_fits=fits)
    r = res[x["cat"].n]
    if r.meta.get("oracle_version") != st["oracle_version"]:
        raise SystemExit(f"oracle version {r.meta.get('oracle_version')} != {st['oracle_version']}")
    r.meta.update({"episode_id": ep["episode_id"], "mode": st.get("mode"), "tier2": TAG, "fold": fold,
                   "fold_discrepancy_sha256": f["file_sha256"], "code_commit": PLAN["code_commit"]})
    od = W / st["t2_season_dir"] / ("oracle_recheck" if recheck else "oracle")
    od.mkdir(parents=True, exist_ok=True)
    p = O.write_result(od / f"{ep['episode_id']}.npz", r)
    return {"episode_id": ep["episode_id"], "season": season, "index": int(ep["index"]), "fold": fold,
            "seconds": round(time.time() - t0, 1), "path": str(p), "sha256": sha(p), "recheck": recheck,
            "blas_threads": blas_threads()}


def mem_avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return -1.0


def oracle_path(e: dict) -> Path:
    st = next(s for s in PLAN["seasons"] if s["season"] == e["season"])
    return W / st["t2_season_dir"] / "oracle" / f"{e['episode_id']}.npz"


def labels(run: Run, workers: int, deadline: float) -> bool:
    """One pool, the measuring wave first (docs/v2/tier2.md, "The resume box"): the plan's measuring episodes, short
    to long, start with the longest of the rest on every worker, and the rest are fed in longest first as workers
    free, while memory allows (a new episode starts only with free_frac of the box's memory and one worker's peak
    free). Once min_done measuring episodes have ended, the plan's must episodes among them, the projection is made
    (ratio_estimate, projection): the run goes on only if its high end is within the line and its end within the
    box's life; otherwise it stops. It is made again at every episode's end, with every finished one; a high end past
    the line stops the run then. The box also stops if the measuring wave has not decided by guard_h, on ctl.json
    {"action": "stop"}, below min_mem_gb of free memory, and ten minutes before its deadline. A stop ends the box at
    once; every finished label is already in the bucket."""
    import multiprocessing as mp
    rule, bud, mem = PLAN["measure_rule"], PLAN["budget"], PLAN["memory"]
    eps = PLAN["episodes"]
    est = {(e["season"], int(e["index"])): float(e["est_s"]) for e in eps}
    est_n = {f"{e['season']}-{int(e['index']):03d}": float(e["est_s"]) for e in eps}
    meas = [e for e in eps if e.get("measure") and (e.get("recheck") or not oracle_path(e).exists())]
    rest = sorted((e for e in eps if not e.get("measure") and not oracle_path(e).exists()),
                  key=lambda e: -float(e.get("est_s", 0)))
    queue = meas + rest
    name_of = lambda e: f"{e['season']}-{int(e['index']):03d}"
    meas_names = {name_of(e) for e in meas}
    done_meas: dict = {}                  # name -> Tier-2 seconds (this box)
    done_all: dict = {}                   # name -> Tier-2 seconds, every episode labelled on this box
    n_done = n_fail = 0
    decided = bool(run.state.get("decision") == "go")
    mem_total = mem_total_gb()
    mem_min, t_log, t_ctl, peak = mem_avail_gb(), 0.0, 0.0, 0.0
    run.phase("measure" if not decided else "labels", n_measure=len(meas), n_rest=len(rest), workers=workers,
              mem_total_gb=round(mem_total, 1), mem_avail_gb_start=round(mem_min, 1))
    pool = mp.get_context("fork").Pool(workers, maxtasksperchild=1)
    running: dict = {}                    # AsyncResult -> (episode, start time)

    def feed() -> None:
        while queue and len(running) < workers and (
                not running or mem_avail_gb() >= mem["free_frac"] * mem_total + mem["peak_gb"]):
            e = queue.pop(0)
            running[pool.apply_async(label_job, (e["season"], e, bool(e.get("recheck"))))] = (e, time.time())

    def stop(phase: str, **kw) -> None:
        run.phase(phase, done=n_done, failed=n_fail, **kw)
        run.s3.put(f"{run.out}/job.log", W / "job.log")
        pool.terminate()
        os._exit(0)

    def rows_meas(now: float) -> list:
        """The measuring episodes started so far: finished ones with their Tier-2 seconds, running ones as lower
        bounds (their elapsed time)."""
        rows = [{"t1": est_n[name_of(e)], "t2": None, "elapsed": now - t0} for e, t0 in running.values()
                if name_of(e) in meas_names]
        return rows + [{"t1": est_n[k], "t2": v, "elapsed": v} for k, v in done_meas.items()]

    def project(now: float, sample: list) -> dict:
        re_ = ratio_estimate(sample)
        if re_["R"] is None:
            return {"ratio": re_}
        run_ = [(est[(e["season"], int(e["index"]))], now - t0) for e, t0 in running.values()
                if not e.get("recheck")]
        qd = [est[(e["season"], int(e["index"]))] for e in queue if not e.get("recheck")]
        hi = projection(re_["R_hi"], run_, qd, workers, uptime_h(), bud)
        pt = projection(re_["R"], run_, qd, workers, uptime_h(), bud)
        life_h = (deadline - time.time()) / 3600 + uptime_h()
        ok = hi["all_in_high"] <= bud["line"] and hi["end_h"] <= life_h - bud["life_margin_h"]
        return {"ratio": re_, "high": hi, "point": pt, "life_h": round(life_h, 2), "fits": ok}

    feed()
    while running or queue:
        dn = [r for r in running if r.ready()]
        lost = [r for r, (e, t0) in running.items() if not r.ready()
                and time.time() - t0 > 10 * float(e.get("est_s", 0)) + 7200]  # a worker killed outright never reports
        if not dn and not lost:
            time.sleep(10)
        mem_min = min(mem_min, mem_avail_gb())
        for r in dn + lost:
            e, _ = running.pop(r)
            name = name_of(e)
            try:
                if r in lost:
                    raise TimeoutError(f"no result after {10 * float(e.get('est_s', 0)) + 7200:.0f} s")
                res = r.get()
                res["mem_avail_gb_min"] = round(mem_min, 1)
                if res.get("blas_threads") not in (None, 1):
                    raise SystemExit(f"{name}: {res['blas_threads']} BLAS threads in the worker")
                if res.get("recheck"):
                    run.s3.put(f"{run.out}/labels_recheck/{e['season']}/oracle/{e['episode_id']}.npz",
                               Path(res["path"]))
                    res["identical_to_spot81"] = res["sha256"] == sha(oracle_path(e))
                    run.put(f"timing_recheck/{name}.json", res)
                    run.state.setdefault("recheck", {})[name] = res["identical_to_spot81"]
                    run.log(f"recheck {name}: {res['seconds']:.0f} s, identical to the spot-81 label: "
                            f"{res['identical_to_spot81']}")
                else:
                    run.s3.put(f"{run.out}/labels/{e['season']}/oracle/{e['episode_id']}.npz", Path(res["path"]))
                    run.put(f"timing/{name}.json", res)
                    n_done += 1
                    done_all[name] = float(res["seconds"])
                if name in meas_names:
                    done_meas[name] = float(res["seconds"])
                run.log(f"label {name} {res['seconds']:.0f} s (done {n_done}, failed {n_fail}, running "
                        f"{len(running)}, queued {len(queue)}; MemAvailable min {mem_min:.1f} GB)")
            except SystemExit:
                raise
            except Exception:  # noqa: BLE001  (recorded, and the run goes on or ends as written)
                n_fail += 1
                run.put(f"failed/{name}.json", {"episode": e, "error": traceback.format_exc()[-3000:]})
                run.log(f"label FAILED {name}")
                if name in meas_names:
                    stop("stopped_measure_failed", episode=name)
            now = time.time()
            if not decided:
                must = set(rule["must"])
                if len(done_meas) >= rule["min_done"] and must <= set(done_meas):
                    pj = project(now, rows_meas(now))
                    run.state["projection_measure"] = pj
                    run.log(f"measured {len(done_meas)}: {json.dumps(pj)}")
                    if not pj.get("fits"):
                        stop("stopped_projection", projection=pj)
                    decided = True
                    run.state["decision"] = "go"
                    run.phase("labels", projection=pj)
            else:
                sample = rows_meas(now) + [{"t1": est_n[k], "t2": v, "elapsed": v}
                                           for k, v in done_all.items() if k not in done_meas]
                pj = project(now, sample)
                run.state["projection"] = pj
                if pj.get("fits") is False:
                    run.log(f"projection past the line or the life: {json.dumps(pj)}")
                    stop("stopped_projection", projection=pj)
        if not decided and uptime_h() > rule["guard_h"]:
            stop("stopped_measure_guard", measured=done_meas)
        if mem_avail_gb() < mem["min_mem_gb"]:
            stop("stopped_memory", mem_avail_gb=round(mem_avail_gb(), 2))
        if time.time() > deadline - 600:
            stop("stopped_deadline")
        if time.time() - t_ctl > 60:
            t_ctl = time.time()
            b = run.s3.get_bytes(f"{run.out}/ctl.json")
            if b and json.loads(b).get("action") == "stop":
                stop("stopped_ctl")
        feed()
        if time.time() - t_log > 600:
            pv = [private_gb(p.pid) for p in getattr(pool, "_pool", [])]
            peak = max([peak] + pv)
            run.state.update(worker_private_gb_peak=round(peak, 2), mem_avail_gb_min=round(mem_min, 1))
            run.log(f"memory: workers' private max {max(pv or [0]):.2f} GB (peak {peak:.2f}), sum {sum(pv):.1f} GB; "
                    f"MemAvailable {mem_avail_gb():.1f} GB (min {mem_min:.1f}); running {len(running)}, queued "
                    f"{len(queue)}")
            run.put("state.json", run.state)
            run.s3.put(f"{run.out}/job.log", W / "job.log")
            t_log = time.time()
    pool.close()
    pool.join()
    run.state.update(labels_done=n_done, labels_failed=n_fail, mem_avail_gb_min=round(mem_min, 1),
                     worker_private_gb_peak=round(peak, 2))
    return n_fail == 0


def play_job(season_dir: str, mrow: dict) -> dict:
    _code()
    import v2_tier2_gate as GT
    return GT.play_episode(Path(season_dir), mrow)


def play_all(run: Run, workers: int, tier: str) -> None:
    import multiprocessing as mp
    rows = []
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        futs = {}
        for st in PLAN["seasons"]:
            sd = W / st[f"{tier}_season_dir"]
            for m in json.loads((sd / "manifest.json").read_text())["episodes"]:
                futs[ex.submit(play_job, str(sd), m)] = (st["season"], tier, m["episode_id"])
        for fu in cf.as_completed(futs):
            se, tier, eid = futs[fu]
            try:
                rows.append({**fu.result(), "season": se, "tier": tier})
            except Exception:  # noqa: BLE001  (recorded, and the run goes on or ends as written)
                rows.append({"season": se, "tier": tier, "episode_id": eid, "error": traceback.format_exc()[-2000:]})
    run.put(f"play/rows_{tier}.json", rows)
    run.log(f"play {tier}: {len(rows)} rows, {sum('error' in r for r in rows)} errors")


def t1_relabel(run: Run, deadline: float) -> bool:
    """The Tier-1 labels remade on the dartsim-4 files (the rebuild job's, where the seasons' seeds are): once
    t1_relabel.json is in the bucket, each listed file is fetched, checked against its SHA-256 and put in place of the
    episode's old label (the manifests' paths are unchanged). Waits until half an hour before the box's end."""
    if not PLAN.get("t1_relabel"):
        return True
    run.phase("wait_t1_relabel")
    while time.time() < deadline - 1800:
        b = run.s3.get_bytes(f"{run.out}/t1_relabel.json")
        if b:
            doc = json.loads(b)
            for it in doc["files"]:
                st = next(x for x in PLAN["seasons"] if x["season"] == it["season"])
                dest = W / st["t1_season_dir"] / "oracle" / f"{it['episode_id']}.npz"
                run.s3.get_file(it["key"], dest, sha256=it["sha256"])
            run.log(f"Tier-1 relabels in place: {len(doc['files'])} files")
            return True
        time.sleep(120)
    return False


def evidence(run: Run, tiers) -> None:
    """The calibration checks' inputs, per season and tier, from the labels and each tier's own truth (small files;
    the gate's rules are read on the laptop): v2_season_report.sbc (its table, cluster se and per-episode decile
    sums) and p_hit_terms per episode (test 3's terms, from which the late p - hit is pooled)."""
    _code()
    import v2_season_report as SR

    from tsunamisim_core import data as D
    from tsunamisim_v2 import oracle as O
    for st in PLAN["seasons"]:
        for tier in tiers:
            sd = W / st[f"{tier}_season_dir"]
            name = f"{st['season']}-{tier}"
            try:
                b = W / "evidence" / f"{name}_sbc_bins.npz"
                b.parent.mkdir(parents=True, exist_ok=True)
                rep = SR.sbc(sd, max_n=10000, bins_out=b)
                run.put(f"evidence/{name}_sbc.json", rep)
                run.s3.put(f"{run.out}/evidence/{name}_sbc_bins.npz", b)
                man = json.loads((sd / "manifest.json").read_text())
                zones = D.load_zones(sd / "root")
                terms = []
                for r in man["episodes"]:
                    res = O.read_result(SR.oracle_path(sd, r))
                    terms.append({"episode_id": r["episode_id"], "index": r["index"],
                                  **SR.p_hit_terms(res, D.load_truth(sd / "root", r["episode_id"]), zones)})
                run.put(f"evidence/{name}_p_hit_terms.json", terms)
                run.log(f"evidence {name}: {rep['n_episodes']} episodes")
            except Exception:  # noqa: BLE001  (recorded, and the run goes on or ends as written)
                run.put(f"evidence/{name}_error.json", {"error": traceback.format_exc()[-3000:]})
                run.log(f"evidence {name} FAILED")


def resume_priors(run: Run) -> bool:
    """A later box: the 25 priors a box built and copied to the bucket (priors_files/, each file with its SHA-256)
    are fetched and checked instead of rebuilt; each prior's meta is checked against its fold as before use."""
    b = run.s3.get_bytes(f"{run.out}/priors_files/manifest.json")
    if not b:
        return False
    man = json.loads(b)
    if len(man) != 25 * 6:
        raise SystemExit(f"priors_files holds {len(man)} files, not 150")
    for rel, x in sorted(man.items()):
        run.s3.get_file(f"{run.out}/priors_files/{rel}", W / "priors" / rel, sha256=x["sha256"])
    for st in PLAN["seasons"]:
        for fold in range(5):
            fold_inputs(st["season"], fold, need_prior=True)          # the meta must match the fold's file
    run.log(f"priors fetched from the bucket: {len(man)} files, checked")
    return True


def resume_labels(run: Run) -> int:
    """A later box: every label already in the bucket (with its timing record's SHA-256) is fetched and checked, so
    labels() skips it."""
    n = 0
    for k, _, _ in run.s3.list(f"{run.out}/timing/"):
        r = json.loads(run.s3.get_bytes(k))
        e = {"season": r["season"], "episode_id": r["episode_id"]}
        run.s3.get_file(f"{run.out}/labels/{r['season']}/oracle/{r['episode_id']}.npz", oracle_path(e),
                        sha256=r["sha256"])
        n += 1
    if n:
        run.log(f"labels fetched from the bucket: {n}, checked")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--stage2", action="store_true")
    a = ap.parse_args()
    s3 = bank.S3(os.environ["T2_BUCKET"])
    plan = json.loads(s3.get_bytes(a.plan))
    PLAN.update(plan)
    W.mkdir(parents=True, exist_ok=True)
    run = Run(s3, plan)
    try:
        if not a.stage2:
            run.phase("fetch")
            fetch(run)
            run.phase("loaded")
            os.execv(str(PY), [str(PY), "-I", __file__, "--stage2", "--plan", a.plan, "--deadline",
                               str(a.deadline), "--workers", str(a.workers)])
        for st in plan["seasons"]:
            BASE[st["season"]] = load_base(st)
        run.log("inputs loaded: " + ", ".join(BASE))
        nb = blas_threads()
        run.log(f"BLAS threads in the parent: {nb}")
        if nb != 1 and sys.platform.startswith("linux"):
            raise SystemExit(f"BLAS threads {nb}, not 1: the pin did not hold")
        m = PLAN["memory"]
        mem_total = mem_total_gb()
        workers = min(a.workers, fit_workers(mem_total, m["peak_gb"], m["shared_gb"], m["free_frac"], m["os_gb"]))
        run.log(f"workers {workers}: {mem_total:.1f} GB, {m['peak_gb']} GB peak a worker, {m['shared_gb']} GB shared, "
                f"{m['free_frac']:.0%} kept free")
        if not run.state.get("priors"):
            if resume_priors(run):
                run.state["priors"] = "fetched from the bucket"
            else:
                run.phase("priors")
                infos = []
                for st in plan["seasons"]:
                    infos += build_priors(run, st, a.workers)
                run.state["priors"] = infos
        resume_labels(run)
        if not labels(run, workers, a.deadline):
            run.phase("stopped_failed", note="an episode failed: Tier 2 is not complete, so it is not played")
            return
        tiers = PLAN.get("box_tiers", ["t2"])     # Tier 1 is played where its relabels land (coordinator, 2026-12-30)
        for tier in tiers:
            run.phase(f"play_{tier}")
            play_all(run, workers, tier)
        if "t1" in tiers and not t1_relabel(run, a.deadline):
            run.phase("stopped_t1", note="the Tier-1 relabels did not arrive in time; Tier 2 is labelled and played")
            return
        run.phase("evidence")
        evidence(run, tiers)
        run.phase("done")
    except (Exception, SystemExit):  # noqa: BLE001  (recorded, and the run goes on or ends as written)
        run.phase("error", error=traceback.format_exc()[-4000:])
    finally:
        if (W / "job.log").exists():
            s3.put(f"{run.out}/job.log", W / "job.log")


if __name__ == "__main__":
    main()
