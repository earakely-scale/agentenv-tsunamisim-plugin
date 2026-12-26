#!/usr/bin/env python3
"""The gauge false-signal test (docs/v2/oracle.md, "The gauge false-signal test: protocol"), the noise-fix harness:
the oracle of a checkout (``code``), any gauge noise model (``--mix``), per record (episode x zone gauge). Results:
docs/v2/oracle.md, "The gauge noise fix: candidates (a), (b), (c) against the false-signal test".

Versions of a record (all scored by the same oracle and noise model):
  real        the episode's real-day record with NO wave: the zone gauge files the baseline harness (fsig.py, run
              on the boxes, not in the repository) exported with m2r1's own generator, gauge_signal set to 0, one
              directory per episode (<nowave>/<index>/: gauges/, meta.json, event_row.json) -- the same records the
              baseline scored. Option A's pilot (docs/v2/oracle.md, "Option A"): the no-wave twins that
              ``v2_generate_season.py nowave`` writes in the same layout, with noise.json (the noise models the
              twins' post-origin draws come from, which the oracle then reads in place of its refit);
  sim0, sim1  the real record's post-origin residual replaced by one draw of the model the oracle fits to it,
              continued from the real pre-origin samples, gaps kept (v2_gauge_fsig_sim.py; no file round trip, so the oracle's
              innovations of the draw are the drawn innovations exactly);
  wave        the season's own file (the real record WITH the episode's true wave).
L_r(m) as the baseline harness: the oracle's per-node filter (StationInt._filter -> discrepancy.station_loglik: the discrepancy
Kalman filter, its shifts, KF_PRUNE, the noise model's own filter) at one stratified prior draw of eps per row, rows
drawn from the catalogue prior (the same rows and eps draws as the baseline harness's for the same episode and gauge).

Models: v08 (v2-oracle-0.8 as on m2r1: AR(2), the gauge mixture gauge-mix-1) or a candidate mixture file (--mix PATH;
its "ar" and "te" keys select AR(p) by BIC and the gauge tide error, oracle.gauge_mix_params).

usage: python -I scripts/v2_gauge_fsig.py <code> <season> <nowave> <out> --mix PATH --tag T --mode run --index-file F
            [--versions real,sim0,sim1,wave] [--workers K] [--R 2000]
       python -I scripts/v2_gauge_fsig.py ... --mode one --index I --gauge G --version V
Writes <out>/<tag>/rec/<index>/<version>__<gauge>.npz (L [R, 4], meta). Never prints season.json or the seed.
"""
import json
import os
import random
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

FSIG_SEED = 20261223          # the baseline harness's: the same rows and eps draws
SIM_STREAM = 11               # this harness's own simulated-noise stream (the baseline's used 1)
MINUTES = (360, 720, 1080, 1439)
_W: dict = {}


def _setup(code: str, sd: str, nowave: str, out: str, mix_path: str, tag: str) -> None:
    sys.path.insert(0, str(Path(code) / "scripts"))
    sys.path.insert(0, str(Path(code) / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v2_generate_season as G

    from tsunamisim_core import data as D
    from tsunamisim_v2 import integrated as INT
    from tsunamisim_v2 import oracle as O

    d = json.loads((Path(sd) / "season.json").read_text())
    names = {f.name for f in fields(G.SeasonConfig)}
    cfg = replace(G.SeasonConfig(**{k: v for k, v in d.items() if k in names}, out=str(Path(out) / "cfgout")),
                  refresh_any=True, gauge_mix=True)
    ph = G.Physics(cfg)
    gmix = O.gauge_mix_params(mix_path)
    _W.update(G=G, D=D, O=O, INT=INT, cfg=cfg, ph=ph, gmix=gmix, te=O.te_params(), sd=Path(sd), nowave=Path(nowave),
              out=Path(out) / tag, tag=tag, Smat=ph.cat.slip_matrix(), sigma=float(ph.cat.meta["zone_int"]["sigma_eps"]),
              seed=str(d.get("seed") or ""), zset={z["gauge"] for z in ph.zones if z.get("gauge")})
    del d


def _rows(index: int, R: int) -> np.ndarray:
    n = int(_W["ph"].cat.n)
    return np.sort(np.random.default_rng([FSIG_SEED, 0, int(index)]).choice(n, size=min(R, n), replace=False)).astype(np.int64)


def _eps_draws(index: int, gid: str, R: int) -> np.ndarray:
    from scipy.special import ndtri
    rng = np.random.default_rng([FSIG_SEED, 4, int(index), zlib.crc32(gid.encode())])
    u = (rng.permutation(R) + rng.random(R)) / R
    return _W["sigma"] * ndtri(u)


def _gauge_file(index: int, gid: str, version: str) -> Path:
    name = json.loads((_W["nowave"] / str(index) / "meta.json").read_text())["files"][gid]
    if version == "wave":
        erow = json.loads((_W["nowave"] / str(index) / "event_row.json").read_text())
        return _W["sd"] / "root" / "events" / erow["event_id"] / "gauges" / name
    return _W["nowave"] / str(index) / "gauges" / name


def record_stream(index: int, gid: str, version: str):
    """The oracle's stream of one zone gauge (``streams_from_event`` on a one-gauge event; the noise model fitted by the
    oracle's own code) and the origin; None if the oracle leaves the gauge out (no usable fit window)."""
    D, O = _W["D"], _W["O"]
    ph = _W["ph"]
    erow = json.loads((_W["nowave"] / str(index) / "event_row.json").read_text())
    g = D.load_gauge_file(_gauge_file(index, gid, version))
    ed = D.EventData(event=erow, path=Path("."), gauges={g.gauge_id: g}, darts={})
    origin = float(ed.origin)
    # option A's twins (v2_generate_season.py nowave on a gauge_noise "model" season) carry the noise models their
    # draws were made from: the oracle reads them, as the season's oracle reads the season's own
    npath = _W["nowave"] / str(index) / "noise.json"
    fits = O.stored_gauge_fits(npath) if npath.exists() else None
    sts = O.streams_from_event(ed, origin, origin + 180.0, origin + 86400.0, ph.rmap, ph.site_table, {},
                               ph.dart_noise, _W["te"], _W["gmix"], fits)
    sts = [s for s in sts if s.kind == "gauge"]
    return (sts or None), origin


def record_terms_mc(sts: list, origin: float, rows: np.ndarray, times: np.ndarray, eps: np.ndarray) -> tuple:
    """The baseline harness's record_terms_mc, unchanged: [rows.size, times.size] log p(data at t | row, eps_row) - log p(data | no
    signal) by the oracle's per-node filter; rows the data cannot see, or whose filter never starts, are 0."""
    INT, ph = _W["INT"], _W["ph"]
    from tsunamisim_v2 import discrepancy as Dz
    si = INT.StationInt(ph.cat, ph.store, sts, origin, ph.disc["gauge"], _W["sigma"], S=_W["Smat"])
    out = np.zeros((rows.size, times.size))
    info = {"n_innov": 0, "n_active": 0, "n_live": 0}
    sq = si.seq
    if sq is None:
        return out, info
    Cn = times.size
    m = np.searchsorted(times, sq["avail"], side="left")
    n_use = int(np.searchsorted(m, Cn, side="left"))
    info["n_innov"] = n_use
    if n_use == 0:
        return out, info
    last_idx = np.searchsorted(m[:n_use], np.arange(Cn), side="right") - 1
    reach = int(sq["lags_k"][:n_use].max()) - (round(si.p.mu_tau) - si.p.tau_cap) + max(1, Dz.ENV_HALF) + 1
    act = np.flatnonzero(si.row_first[rows] <= reach)
    info["n_active"] = int(act.size)
    if act.size == 0:
        return out, info
    F, _tot, _sv, started = si._filter(rows[act], np.asarray(eps, np.float64)[act], n_use, last_idx, [], {})
    out[act] = F
    info["n_live"] = int(started.sum())
    return out, info


def _job(index: int, gid: str, version: str, R: int) -> dict:
    op = _W["out"] / "rec" / str(index) / f"{version}__{gid}.npz"
    if op.exists():
        return {"index": index, "gauge": gid, "version": version, "skipped": True}
    t0 = time.time()
    base = "real" if version.startswith("sim") else version
    sts, origin = record_stream(index, gid, base)
    meta = {"index": index, "gauge": gid, "version": version, "R": R, "tag": _W["tag"]}
    times = origin + 60.0 * np.asarray(MINUTES, np.float64)
    if sts is None:
        meta["no_stream"] = True
        L = np.zeros((0, len(MINUTES)))
    else:
        if version.startswith("sim"):
            import v2_gauge_fsig_sim as SS
            draw = int(version[3:])
            rng = np.random.default_rng([FSIG_SEED, SIM_STREAM, int(index), zlib.crc32(gid.encode()), draw])
            sts, sinfo = SS.simulate_streams(sts, origin, rng)
            meta["sim"] = sinfo
        rows = _rows(index, R)
        L, info = record_terms_mc(sts, origin, rows, times, _eps_draws(index, gid, rows.size))
        st = sts[0]
        mdl = st.model
        post = (st.t >= origin) & (st.t <= origin + 60.0 * MINUTES[-1])
        mx = mdl.get("mix") or {}
        info.update(p=int(mdl["p"]), phi=[float(v) for v in mdl["phi"]], sigma=float(mdl["sigma"]),
                    sigma_fit=mdl.get("sigma_fit"), mix_class=mx.get("class"), f5=mx.get("f5"),
                    te=st.te is not None, n_post=int(np.isfinite(st.e[post]).sum()),
                    dt=float(np.median(np.diff(st.t))))
        meta.update(info)
    meta["seconds"] = round(time.time() - t0, 2)
    op.parent.mkdir(parents=True, exist_ok=True)
    tmp = op.with_name(f".{op.name}.tmp.npz")
    np.savez_compressed(tmp, L=L.astype(np.float64), minutes=np.asarray(MINUTES), meta=json.dumps(meta))
    os.replace(tmp, op)
    return {"index": index, "gauge": gid, "version": version, "s": meta["seconds"]}


def _redact(txt: str) -> str:
    sd = _W.get("seed") or ""
    return txt.replace(sd, "<seed>") if len(sd) >= 6 else txt


def _job_safe(args) -> dict:
    try:
        return _job(*args)
    except Exception:   # noqa: BLE001  (a failed record is reported, the run goes on)
        return {"index": args[0], "gauge": args[1], "version": args[2],
                "error": _redact(traceback.format_exc()[-2500:])}


def zone_gauges(index: int) -> list[str]:
    return sorted(json.loads((_W["nowave"] / str(index) / "meta.json").read_text())["files"])


def main() -> int:
    a = sys.argv[1:]
    code, sd, nowave, out = a[0], a[1], a[2], a[3]
    g = lambda f, dflt=None: (a[a.index(f) + 1] if f in a else dflt)
    mode = g("--mode")
    R = int(g("--R", 2000))
    os.environ["V2_SKIP_ORACLE"] = "1"
    _setup(code, sd, nowave, out, g("--mix"), g("--tag"))
    INT = _W["INT"]
    INT.RESUME_MAX_PAIRS = 0          # (memory; one stage here: nothing to resume)
    INT.PAIR_CHUNK = int(g("--pair-chunk", 2500))   # (memory/speed; the rows are independent: values unchanged)
    if mode == "one":
        r = _job_safe((int(g("--index")), g("--gauge"), g("--version"), R))
        print(json.dumps(r), flush=True)
        return 0
    idx = [int(x) for x in Path(g("--index-file")).read_text().split()]
    versions = g("--versions", "real,sim0,sim1,wave").split(",")
    workers = int(g("--workers", 60))
    jobs = [(i, gid, v, R) for i in idx for gid in zone_gauges(i) for v in versions]
    random.Random(FSIG_SEED).shuffle(jobs)
    jobs = [j for j in jobs if not (_W["out"] / "rec" / str(j[0]) / f"{j[2]}__{j[1]}.npz").exists()]
    print(json.dumps({"jobs": len(jobs)}), flush=True)
    import multiprocessing as mp
    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        futs = [ex.submit(_job_safe, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            n += 1
            if "error" in r or n % 50 == 0:
                print(json.dumps(r), f"{n}/{len(jobs)}", f"{time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
