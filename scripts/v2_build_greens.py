#!/usr/bin/env python3
"""Unit-source Green's functions of a V2 fault basis: receivers, unit runs, pack, direct runs, gates
(docs/v2/greens.md).

Steps (each idempotent; rerun any of them after an interruption and it continues where it stopped):
  receivers   place the receivers on the grid -> data/v2/greens/receivers_<grid>.json (committed)
  units       one run per unit source -> raw/v2/greens/<tag>/units/unit_<k>.npz; a unit whose file exists with the
              same settings (greens version, solver version, config, basis, grid and receiver hashes) is skipped
  pack        stack the units -> raw/v2/greens/<tag>/greens.npz and data/v2/greens/<tag>_manifest.json (committed)
  direct      direct runs for the gates -> raw/v2/greens/<tag>/direct/<name>.npz: ``composite`` (a fixed slip on a
              block of unit sources, the superposition gate) and the USGS finite-fault models of 2006 Kuril and
              2025 Kamchatka (the projection gate)
  gate        superposition (sum of unit runs vs the direct composite run, 1 %) and projection (each finite-fault
              model projected on the basis vs its direct run, DART window peaks within 5 %)
              -> data/v2/greens/<tag>_gate.json (committed)

<tag> = <basis>_<grid>_<hours>h, e.g. kuril_kamchatka_pacific_4m_36h (--basis kuril_kamchatka_r14:
kuril_kamchatka_r14_pacific_4m_36h). The basis is the zone's unless --basis names another file in data/v2/faults/.

Box (c7i.16xlarge, at most ~40 vCPUs): .venv/bin/python -I scripts/v2_build_greens.py receivers units direct pack
gate --workers 10 --threads 4 --block-rows 8. Local coarse check: --coarsen 2 (8') with --units 0,1,2,...
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v2 import faults, ffm, greens, hindcast
from tsunamisim_v2.swe import load_grid

FFM_EVENTS = ("2006-11-15-kuril", "2025-07-29-kamchatka")
# Superposition composite (fixed before any result): unit sources of columns 60-71 and rows 0-4 (a 300 x 125 km block
# off southern Kamchatka), slips drawn log-normal (median 5 m, sigma_ln 0.6) with numpy PCG64 seed 20261219. On a
# basis with other rows the block covers the same depth range: the top 5/7 of the rows (rows 0-9 of 14).
COMPOSITE_COLS = range(60, 72)
COMPOSITE_ROWS = range(5)
COMPOSITE_SEED = 20261219


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def paths(cfg: greens.GreensConfig) -> dict:
    raw = greens.RAW_GREENS / cfg.tag()
    return {"raw": raw, "units": raw / "units", "direct": raw / "direct", "pack": raw / "greens.npz",
            "receivers": greens.DATA_GREENS / f"receivers_{cfg.grid_tag()}.json",
            "manifest": greens.DATA_GREENS / f"{cfg.tag()}_manifest.json",
            "gate": greens.DATA_GREENS / f"{cfg.tag()}_gate.json", "timing": raw / "timing.json"}


def composite_rows(basis: faults.Basis) -> range:
    return range(round(len(COMPOSITE_ROWS) * basis.n_rows / 7))


def composite_slip(basis: faults.Basis) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(COMPOSITE_SEED))
    slip = np.zeros(basis.n)
    for c in COMPOSITE_COLS:
        for r in composite_rows(basis):
            slip[basis.index(r, c)] = 5.0 * float(np.exp(0.6 * rng.standard_normal()))
    return slip


def load_ctx(cfg: greens.GreensConfig) -> dict:
    p = paths(cfg)
    basis = faults.load_basis(cfg.basis_name())
    rec = json.loads(p["receivers"].read_text())["receivers"]
    return {"basis": basis, "basis_sha": greens.sha256_file(faults.basis_path(cfg.basis_name())),
            "grid_sha": greens.sha256_file(cfg.grid_path), "receivers": rec,
            "rec_hash": greens.receivers_hash(rec)}


# ------------------------------------------------------------------ worker pool

_W: dict = {}


def _init_worker(cfg_dict: dict, threads: int, block_rows: int) -> None:
    cfg = greens.GreensConfig(**cfg_dict)
    _W.update(cfg=cfg, ctx=load_ctx(cfg), threads=threads, block_rows=block_rows, model=None)


def _model():
    if _W["model"] is None:
        _W["model"] = greens.make_model(_W["cfg"], _W["threads"], _W["block_rows"])
    return _W["model"]


def _job_unit(k: int):
    cfg, ctx = _W["cfg"], _W["ctx"]
    t0 = time.time()
    model = _model()
    u = ctx["basis"].sources[k]
    js, is_, field = greens.unit_uplift(u, model.grid, cfg.margin_deg)
    eta0 = np.zeros((model.grid.ny, model.grid.nx))
    eta0[js, is_] = field
    _, series, info = greens.run_source(model, eta0, ctx["receivers"], cfg.hours, cfg.out_dt_s)
    meta = greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], k)
    meta["run"] = {**info, "box": [js.start, js.stop, is_.start, is_.stop]}
    greens.write_unit(greens.unit_path(paths(cfg)["units"], k), series, meta)
    return k, time.time() - t0


def _job_direct(name: str):
    cfg, ctx = _W["cfg"], _W["ctx"]
    t0 = time.time()
    model = _model()
    if name == "composite":
        slip = composite_slip(ctx["basis"])
        eta0 = greens.composite_eta0(ctx["basis"], slip, model.grid, cfg.margin_deg)
        src = {"kind": "composite", "slip": [round(float(s), 9) for s in slip], "seed": COMPOSITE_SEED}
    else:
        sfs = ffm.read_fsp(hindcast.fsp_path(name))
        eta0 = hindcast.initial_condition(sfs, model.grid, cfg.hindcast_config())
        src = {"kind": "usgs-ffm", "event_id": name, "fsp_sha256": greens.sha256_file(hindcast.fsp_path(name)),
               **ffm.geometry_report(sfs)}
    _, series, info = greens.run_source(model, eta0, ctx["receivers"], cfg.hours, cfg.out_dt_s)
    meta = {**greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], -1), "direct": name,
            "source": src, "run": info}
    out = paths(cfg)["direct"] / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    hindcast._write_npz(tmp, {"eta": series, "eta0": eta0.astype(np.float32),
                              "meta": np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)})
    tmp.replace(out)
    return name, time.time() - t0


def _pool(cfg: greens.GreensConfig, workers: int, threads: int, block_rows: int):
    return mp.get_context("fork").Pool(workers, initializer=_init_worker,
                                       initargs=(asdict(cfg), threads, block_rows))


# ------------------------------------------------------------------ steps

def cmd_receivers(cfg: greens.GreensConfig) -> None:
    model = greens.make_model(cfg)
    rec = greens.build_receivers(model)
    rec["grid"]["sha256"] = greens.sha256_file(cfg.grid_path)
    rec["grid"]["tag"] = cfg.grid_tag()
    p = paths(cfg)["receivers"]
    write_json(p, rec)
    log(f"receivers: {rec['counts']} ({len(rec['outside'])} outside) -> {p.relative_to(ROOT)}")


def cmd_units(cfg, workers, threads, block_rows, only=None) -> None:
    p = paths(cfg)
    p["units"].mkdir(parents=True, exist_ok=True)
    ctx = load_ctx(cfg)
    todo = []
    ks = range(ctx["basis"].n) if only is None else only
    for k in ks:
        want = greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], k)
        if not greens.unit_done(greens.unit_path(p["units"], k), want):
            todo.append(k)
    first = set(np.flatnonzero(composite_slip(ctx["basis"])).tolist())   # the superposition gate's units first
    todo.sort(key=lambda k: (k not in first, k))
    log(f"units: {len(todo)} to run of {len(list(ks))} ({cfg.tag()}, {workers} workers x {threads} threads)")
    if not todo:
        return
    t0 = time.time()
    walls = []
    with _pool(cfg, workers, threads, block_rows) as pool:
        for n, (k, wall) in enumerate(pool.imap_unordered(_job_unit, todo, chunksize=1), start=1):
            walls.append(wall)
            if n % 10 == 0 or n == len(todo) or n <= 2:
                el = time.time() - t0
                eta = el / n * (len(todo) - n)
                log(f"units: {n}/{len(todo)} done, {el:.0f} s elapsed, ~{eta:.0f} s left (unit {k}: {wall:.1f} s)")
    tim = json.loads(p["timing"].read_text()) if p["timing"].exists() else {"batches": []}
    tim["batches"].append({"units": len(todo), "workers": workers, "threads": threads, "block_rows": block_rows,
                           "wall_s": round(time.time() - t0, 1), "unit_wall_s_median": round(float(np.median(walls)), 1),
                           "box_s_per_unit": round((time.time() - t0) / len(todo), 2)})
    write_json(p["timing"], tim)


def cmd_direct(cfg, workers, threads, block_rows, names) -> None:
    p = paths(cfg)
    ctx = load_ctx(cfg)
    todo = []
    for name in names:
        f = p["direct"] / f"{name}.npz"
        if f.exists():
            m = json.loads(hindcast.read_npz(f)["meta"].tobytes().decode())
            want = greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], -1)
            if greens._meta_key(m) == greens._meta_key(want):
                continue
        todo.append(name)
    log(f"direct: {todo or 'nothing'} to run")
    if not todo:
        return
    with _pool(cfg, min(workers, len(todo)), threads, block_rows) as pool:
        for name, wall in pool.imap_unordered(_job_direct, todo, chunksize=1):
            log(f"direct {name}: {wall:.0f} s")


def cmd_pack(cfg) -> None:
    p = paths(cfg)
    ctx = load_ctx(cfg)

    def want(k):
        return greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], k)

    t0 = time.time()
    info = greens.pack(cfg, ctx["basis"], ctx["receivers"], p["units"], p["pack"], want)
    tim = json.loads(p["timing"].read_text()) if p["timing"].exists() else {}
    man = greens.manifest(cfg, faults.basis_path(cfg.basis_name()), p["receivers"], info, tim)
    write_json(p["manifest"], man)
    log(f"pack: {info['bytes'] / 1e6:.0f} MB in {time.time() - t0:.0f} s -> {p['manifest'].relative_to(ROOT)}")


def _unit_series(cfg, ctx, ks) -> dict[int, np.ndarray]:
    p = paths(cfg)
    out = {}
    for k in ks:
        want = greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], k)
        f = greens.unit_path(p["units"], k)
        if not greens.unit_done(f, want):
            raise FileNotFoundError(f"unit {k} missing or stale ({f})")
        out[k] = greens.read_unit(f)[0].astype(np.float64)
    return out


def cmd_gate(cfg) -> None:
    p = paths(cfg)
    ctx = load_ctx(cfg)
    basis, rec = ctx["basis"], ctx["receivers"]
    ids = [r["id"] for r in rec]
    dart = [n for n, r in enumerate(rec) if r["kind"] == "dart"]
    res: dict = {"tag": cfg.tag(), "greens_version": greens.GREENS_VERSION, "solver_version": hindcast.SOLVER_VERSION}
    # superposition
    d = hindcast.read_npz(p["direct"] / "composite.npz")
    slip = composite_slip(basis)
    ks = [int(k) for k in np.flatnonzero(slip)]
    units = _unit_series(cfg, ctx, ks)
    sup = sum(slip[k] * units[k] for k in ks)
    res["superposition"] = {"source": {"cols": [COMPOSITE_COLS.start, COMPOSITE_COLS.stop - 1],
                                       "rows": [0, len(composite_rows(basis)) - 1],
                                       "seed": COMPOSITE_SEED, "n_units": len(ks)},
                            **greens.superposition_check(d["eta"], sup, ids)}
    log(f"superposition: max rel err {res['superposition']['max_rel_err']:.2e} "
        f"({res['superposition']['n_receivers']} receivers) pass={res['superposition']['pass']}")
    # projection of the finite-fault models
    grid = load_grid(cfg.grid_path, cfg.coarsen)
    model = greens.make_model(cfg, grid=grid)
    cache: dict = {}
    res["projection"] = {}
    for ev in FFM_EVENTS:
        f = p["direct"] / f"{ev}.npz"
        if not f.exists():
            res["projection"][ev] = {"error": "direct run missing"}
            continue
        dd = hindcast.read_npz(f)
        target = dd["eta0"].astype(np.float64)
        s, info = greens.uplift_projection(basis, target, grid, model.wet, cfg.margin_deg, cache)
        ks = [int(k) for k in np.flatnonzero(s)]
        units = _unit_series(cfg, ctx, ks)
        proj = sum(s[k] * units[k] for k in ks) if ks else np.zeros_like(dd["eta"])
        chk = greens.projection_check(dd["eta"][dart], proj[dart], [ids[n] for n in dart], cfg.out_dt_s)
        m0 = sum(4.0e10 * s[k] * basis.sources[k].length_km * basis.sources[k].width_km * 1e6 for k in ks)
        res["projection"][ev] = {"uplift_fit": info, "mw_projected_mu40": round((2 / 3) * (np.log10(m0) - 9.1), 3)
                                 if m0 > 0 else None, "slip": [round(float(x), 6) for x in s], **chk}
        log(f"projection {ev}: {chk['n_within']}/{chk['n_darts']} DARTs within 5 %, median ratio "
            f"{chk['median_ratio']}, worst {chk['worst_ratio']}, uplift residual {info['relative_residual']:.3f}; "
            f"restated (decision 17): {chk['restated'].get('n_within_10pct')} within 10 %, "
            f"pass={chk['restated']['pass']}")
    res["pass"] = bool(res["superposition"]["pass"] and all(v.get("pass") for v in res["projection"].values()))
    res["pass_restated"] = bool(res["superposition"]["pass"] and all(v.get("restated", {}).get("pass")
                                                                     for v in res["projection"].values()))
    write_json(p["gate"], res)
    log(f"gate -> {p['gate'].relative_to(ROOT)} pass={res['pass']} (as written), "
        f"pass_restated={res['pass_restated']} (decision 17)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["receivers", "units", "direct", "pack", "gate"])
    ap.add_argument("--coarsen", type=int, default=1)
    ap.add_argument("--basis", default="", help="basis file name in data/v2/faults/ (default: the zone's)")
    ap.add_argument("--hours", type=float, default=greens.GreensConfig.hours)
    ap.add_argument("--grid", default=str(hindcast.DEFAULT_GRID))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--block-rows", type=int, default=8)
    ap.add_argument("--units", default=None, help="comma-separated unit indices (default: all)")
    ap.add_argument("--direct", default="composite," + ",".join(FFM_EVENTS))
    a = ap.parse_args()
    cfg = greens.GreensConfig(grid_path=a.grid, coarsen=a.coarsen, hours=a.hours, basis=a.basis)
    only = [int(x) for x in a.units.split(",")] if a.units else None
    for step in a.steps:
        if step == "receivers":
            cmd_receivers(cfg)
        elif step == "units":
            cmd_units(cfg, a.workers, a.threads, a.block_rows, only)
        elif step == "direct":
            cmd_direct(cfg, a.workers, a.threads, a.block_rows, a.direct.split(","))
        elif step == "pack":
            cmd_pack(cfg)
        elif step == "gate":
            cmd_gate(cfg)


if __name__ == "__main__":
    main()
