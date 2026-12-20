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

Patching receivers that moved (the ocean-connected placement rule, 2026-12-20: a receiver whose nearest wet cell lay
in water cut off from the ocean carries a ``moved`` record in the receivers file):
  patch-units every unit source run again on the full grid for its full duration, sampled only at the moved receivers
              -> raw/v2/greens/<tag>/patch/units/unit_<k>.npz; in the same worker pool, the direct runs on the new
              receivers file and one unit (CHECK_UNIT) sampled at every receiver -> raw/v2/greens/<tag>/patch/check/
  patch-pack  the old pack with the moved receivers' rows replaced -> raw/v2/greens/<tag>/greens.npz (the old pack is
              kept as greens_superseded_<sha12>.npz); the CHECK_UNIT run must agree with the patched pack at every
              receiver to rounding; the manifest gets a ``patch`` block with the old pack's checksum as superseded
  gate        then reads the unit series from the patched pack (the unit files hold the old receivers)

Dropping receivers the placement rule no longer places (the open-edge margin, 2026-12-20: DART 56001):
  prune       the pack's and the direct runs' rows of receivers not in the receivers file are deleted (the old pack
              kept as greens_superseded_<sha12>.npz); the manifest re-records the receivers file's sha256 and hash
              and gets a ``pruned`` block
  verify      store integrity: pack and receivers checksums against the manifest, the pack's ids per kind against
              the receivers file, shapes, finite values, the direct runs' rows -> the manifest's ``integrity`` block

<tag> = <basis>_<grid>_<hours>h, e.g. kuril_kamchatka_pacific_4m_36h (--basis kuril_kamchatka_r14:
kuril_kamchatka_r14_pacific_4m_36h). The basis is the zone's unless --basis names another file in data/v2/faults/.

M3 zones (docs/v2/greens.md, "M3"): --zone <zone> --basis <zone>_r<rows>. Their direct runs and gate are the
composite and the superposition gate only (no finite-fault model is pinned for them), on the 12 central columns of the
basis. --cols A:B runs the units of columns A to B-1 only, so one zone can be shared out between boxes.

Box (c7i.16xlarge, at most ~40 vCPUs): .venv/bin/python -I scripts/v2_build_greens.py receivers units direct pack
gate --workers 10 --threads 4 --block-rows 8. Local coarse check: --coarsen 2 (8') with --units 0,1,2,...
"""
from __future__ import annotations

import argparse
import hashlib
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
# M3 zones (fixed before any of their results): the same rule on the basis's 12 central columns,
# columns (n_cols - 12) // 2 to that + 11.
COMPOSITE_N_COLS = 12
# The unit run in full (every receiver) for the patch check: row 0, column 66 of the basis, the centre of the
# composite block off southern Kamchatka (fixed before any patch run).
CHECK_UNIT_RC = (0, 66)
ROUNDING_TOL = 1e-6                    # patch check: max |difference| <= ROUNDING_TOL x the receiver's peak


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def paths(cfg: greens.GreensConfig) -> dict:
    raw = greens.RAW_GREENS / cfg.tag()
    return {"raw": raw, "units": raw / "units", "direct": raw / "direct", "pack": raw / "greens.npz",
            "patch_units": raw / "patch" / "units", "check": raw / "patch" / "check",
            "patch_timing": raw / "patch" / "timing.json",
            "receivers": greens.DATA_GREENS / f"receivers_{cfg.grid_tag()}.json",
            "manifest": greens.DATA_GREENS / f"{cfg.tag()}_manifest.json",
            "gate": greens.DATA_GREENS / f"{cfg.tag()}_gate.json", "timing": raw / "timing.json"}


def composite_rows(basis: faults.Basis) -> range:
    return range(round(len(COMPOSITE_ROWS) * basis.n_rows / 7))


def composite_cols(basis: faults.Basis) -> range:
    """Kuril-Kamchatka's fixed block (columns 60-71); for any other zone the basis's 12 central columns."""
    if basis.config.zone == faults.KURIL_KAMCHATKA.zone:
        return COMPOSITE_COLS
    c0 = max(0, (basis.n_cols - COMPOSITE_N_COLS) // 2)
    return range(c0, min(basis.n_cols, c0 + COMPOSITE_N_COLS))


def composite_slip(basis: faults.Basis) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(COMPOSITE_SEED))
    slip = np.zeros(basis.n)
    for c in composite_cols(basis):
        for r in composite_rows(basis):
            slip[basis.index(r, c)] = 5.0 * float(np.exp(0.6 * rng.standard_normal()))
    return slip


def load_ctx(cfg: greens.GreensConfig) -> dict:
    p = paths(cfg)
    basis = faults.load_basis(cfg.basis_name())
    rec = json.loads(p["receivers"].read_text())["receivers"]
    moved = [r for r in rec if "moved" in r]
    old = greens.superseded_receivers(rec)
    return {"basis": basis, "basis_sha": greens.sha256_file(faults.basis_path(cfg.basis_name())),
            "grid_sha": greens.sha256_file(cfg.grid_path), "receivers": rec,
            "rec_hash": greens.receivers_hash(rec), "moved": moved, "moved_hash": greens.receivers_hash(moved),
            "old_hash": greens.receivers_hash(old)}


# ------------------------------------------------------------------ worker pool

_W: dict = {}


def _init_worker(cfg_dict: dict, threads: int, block_rows: int) -> None:
    cfg = greens.GreensConfig(**cfg_dict)
    _W.update(cfg=cfg, ctx=load_ctx(cfg), threads=threads, block_rows=block_rows, model=None)


def _model():
    if _W["model"] is None:
        _W["model"] = greens.make_model(_W["cfg"], _W["threads"], _W["block_rows"])
    return _W["model"]


def _run_unit(k: int, receivers: list[dict], rec_hash: str, out_dir: Path) -> float:
    cfg, ctx = _W["cfg"], _W["ctx"]
    t0 = time.time()
    model = _model()
    u = ctx["basis"].sources[k]
    js, is_, field = greens.unit_uplift(u, model.grid, cfg.margin_deg)
    eta0 = np.zeros((model.grid.ny, model.grid.nx))
    eta0[js, is_] = field
    _, series, info = greens.run_source(model, eta0, receivers, cfg.hours, cfg.out_dt_s)
    meta = greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], rec_hash, k)
    meta["run"] = {**info, "box": [js.start, js.stop, is_.start, is_.stop]}
    out_dir.mkdir(parents=True, exist_ok=True)
    greens.write_unit(greens.unit_path(out_dir, k), series, meta)
    return time.time() - t0


def _job_unit(k: int):
    ctx = _W["ctx"]
    return k, _run_unit(k, ctx["receivers"], ctx["rec_hash"], paths(_W["cfg"])["units"])


def _job_patch(item: tuple[str, object]):
    """One job of the patch pool: ("patch", k) unit k at the moved receivers, ("check", k) unit k at every
    receiver, ("direct", name) a direct run on the receivers file."""
    kind, x = item
    ctx, p = _W["ctx"], paths(_W["cfg"])
    if kind == "direct":
        return item, _job_direct(str(x))[1]
    if kind == "patch":
        return item, _run_unit(int(x), ctx["moved"], ctx["moved_hash"], p["patch_units"])
    return item, _run_unit(int(x), ctx["receivers"], ctx["rec_hash"], p["check"])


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


def _direct_done(cfg, ctx, name: str) -> bool:
    f = paths(cfg)["direct"] / f"{name}.npz"
    if not f.exists():
        return False
    m = json.loads(hindcast.read_npz(f)["meta"].tobytes().decode())
    want = greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], -1)
    return greens._meta_key(m) == greens._meta_key(want)


def cmd_direct(cfg, workers, threads, block_rows, names) -> None:
    ctx = load_ctx(cfg)
    todo = [name for name in names if not _direct_done(cfg, ctx, name)]
    log(f"direct: {todo or 'nothing'} to run")
    if not todo:
        return
    with _pool(cfg, min(workers, len(todo)), threads, block_rows) as pool:
        for name, wall in pool.imap_unordered(_job_direct, todo, chunksize=1):
            log(f"direct {name}: {wall:.0f} s")


def check_unit(basis: faults.Basis) -> int:
    return basis.index(*CHECK_UNIT_RC)


def cmd_patch_units(cfg, workers, threads, block_rows, names) -> None:
    """Every unit again on the full grid, sampled at the moved receivers only; with them in one pool the check unit
    (every receiver) and the direct runs on the new receivers file, first, so the check can be read early."""
    p = paths(cfg)
    ctx = load_ctx(cfg)
    if not ctx["moved"]:
        log("patch-units: no moved receiver in the receivers file: nothing to do")
        return
    basis = ctx["basis"]
    ck = check_unit(basis)
    todo: list[tuple[str, object]] = []
    if not greens.unit_done(greens.unit_path(p["check"], ck),
                            greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], ck)):
        todo.append(("check", ck))
    todo += [("direct", n) for n in names if not _direct_done(cfg, ctx, n)]
    first = set(np.flatnonzero(composite_slip(basis)).tolist())
    ks = sorted(range(basis.n), key=lambda k: (k != ck, k not in first, k))
    for k in ks:
        want = greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["moved_hash"], k)
        if not greens.unit_done(greens.unit_path(p["patch_units"], k), want):
            todo.append(("patch", k))
    log(f"patch-units: {len(todo)} jobs ({sum(t[0] == 'patch' for t in todo)} of {basis.n} units at the "
        f"{len(ctx['moved'])} moved receivers {[r['id'] for r in ctx['moved']]}; check unit {ck}; direct "
        f"{[t[1] for t in todo if t[0] == 'direct']}), {workers} workers x {threads} threads")
    if not todo:
        return
    t0 = time.time()
    walls = []
    with _pool(cfg, workers, threads, block_rows) as pool:
        for n, (item, wall) in enumerate(pool.imap_unordered(_job_patch, todo, chunksize=1), start=1):
            if item[0] == "patch":
                walls.append(wall)
            if n % 16 == 0 or n == len(todo) or n <= 4 or item[0] != "patch":
                el = time.time() - t0
                log(f"patch-units: {n}/{len(todo)} done, {el:.0f} s elapsed, ~{el / n * (len(todo) - n):.0f} s left "
                    f"({item[0]} {item[1]}: {wall:.1f} s)")
    tim = json.loads(p["patch_timing"].read_text()) if p["patch_timing"].exists() else {"batches": []}
    tim["batches"].append({"jobs": len(todo), "patch_units": len(walls), "workers": workers, "threads": threads,
                           "block_rows": block_rows, "wall_s": round(time.time() - t0, 1),
                           "unit_wall_s_median": round(float(np.median(walls)), 1) if walls else None,
                           "box_s_per_job": round((time.time() - t0) / len(todo), 2)})
    write_json(p["patch_timing"], tim)


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def cmd_patch_pack(cfg) -> None:
    """Replace the moved receivers' rows of the pack with the patch units (module docstring)."""
    p = paths(cfg)
    ctx = load_ctx(cfg)
    rec, moved, basis = ctx["receivers"], ctx["moved"], ctx["basis"]
    if not moved:
        raise SystemExit("patch-pack: no moved receiver in the receivers file")
    man = json.loads(p["manifest"].read_text())
    rec_sha = greens.sha256_file(p["receivers"])
    done = man.get("patch", {})
    if done.get("moved_receivers_hash") == ctx["moved_hash"] and man["receivers"]["sha256"] == rec_sha:
        log(f"patch-pack: the manifest already holds this patch (pack {man['pack']['sha256'][:12]})")
        return
    old_sha = man["pack"]["sha256"]
    sup_path = p["raw"] / f"greens_superseded_{old_sha[:12]}.npz"
    src = p["pack"] if p["pack"].exists() and greens.sha256_file(p["pack"]) == old_sha else sup_path
    if not src.exists() or greens.sha256_file(src) != old_sha:
        raise SystemExit(f"patch-pack: no pack with the manifest's sha256 {old_sha[:12]}")
    u0 = greens.unit_path(p["units"], 0)
    if u0.exists() and greens.read_unit(u0)[1]["receivers_sha256"] != ctx["old_hash"]:
        raise SystemExit("patch-pack: the unit files were not run on the superseded receivers")
    t0 = time.time()
    a = hindcast.read_npz(src)
    n_t = cfg.n_out()
    G = {k: np.array(a[f"G_{k}"]) for k in greens.KINDS}
    ids = {k: [str(x) for x in a[f"ids_{k}"]] for k in greens.KINDS}
    for k in greens.KINDS:
        if ids[k] != [r["id"] for r in rec if r["kind"] == k]:
            raise SystemExit(f"patch-pack: the pack's {k} ids differ from the receivers file")
    rows = [(r["kind"], ids[r["kind"]].index(r["id"])) for r in moved]
    unit_sha = []
    for k in range(basis.n):
        f = greens.unit_path(p["patch_units"], k)
        if not greens.unit_done(f, greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["moved_hash"], k)):
            raise SystemExit(f"patch-pack: patch unit {k} missing or stale ({f})")
        eta, _ = greens.read_unit(f)
        if eta.shape != (len(moved), n_t):
            raise SystemExit(f"patch-pack: patch unit {k} has shape {eta.shape}")
        for c, (kind, row) in enumerate(rows):
            G[kind][k, row] = eta[c]
        unit_sha.append(greens.sha256_file(f))
    # the check: one unit run at every receiver against the patched pack, row by row
    ck = check_unit(basis)
    fck = greens.unit_path(p["check"], ck)
    if not greens.unit_done(fck, greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], ck)):
        raise SystemExit(f"patch-pack: check unit {ck} missing or stale ({fck})")
    fresh = greens.read_unit(fck)[0].astype(np.float64)
    idx = {k: 0 for k in greens.KINDS}
    diff, peak = np.zeros(len(rec)), np.zeros(len(rec))
    for n, r in enumerate(rec):
        row = G[r["kind"]][ck, idx[r["kind"]]].astype(np.float64)
        idx[r["kind"]] += 1
        diff[n] = float(np.max(np.abs(row - fresh[n])))
        peak[n] = float(np.max(np.abs(fresh[n])))
    is_moved = np.array(["moved" in r for r in rec])
    ok = bool(np.all(diff <= ROUNDING_TOL * peak))
    check = {"unit": ck, "row_col": list(CHECK_UNIT_RC), "tol": f"max |patched pack - full run| <= {ROUNDING_TOL:g} x "
             "the receiver's peak, every receiver", "n_receivers": len(rec),
             "max_abs_diff_m_moved": float(diff[is_moved].max()), "max_abs_diff_m_other": float(diff[~is_moved].max()),
             "n_identical": int(np.sum(diff == 0.0)),
             "moved_peak_m": {r["id"]: round(float(peak[n]), 6) for n, r in enumerate(rec) if "moved" in r},
             "pass": ok}
    log(f"patch-pack: check unit {ck}: max |diff| moved {check['max_abs_diff_m_moved']:.3g} m, other "
        f"{check['max_abs_diff_m_other']:.3g} m, {check['n_identical']}/{len(rec)} identical, pass={ok}")
    if not ok:
        raise SystemExit("patch-pack: the check unit disagrees with the patched pack")
    arrays = {**{f"G_{k}": G[k] for k in greens.KINDS}, **{f"ids_{k}": a[f"ids_{k}"] for k in greens.KINDS},
              "t_s": a["t_s"]}
    tmp = p["pack"].with_name("greens.npz.patch.tmp")
    hindcast._write_npz(tmp, arrays)
    if src == p["pack"]:
        p["pack"].replace(sup_path)
    tmp.replace(p["pack"])
    tim = json.loads(p["patch_timing"].read_text()) if p["patch_timing"].exists() else {}
    info = {"path": str(p["pack"]), "sha256": greens.sha256_file(p["pack"]), "bytes": p["pack"].stat().st_size,
            "unit_sha256": man["pack"].get("unit_sha256"), "n_units": basis.n,
            "patch_unit_sha256": hashlib.sha256("".join(unit_sha).encode()).hexdigest()}
    new = greens.manifest(cfg, faults.basis_path(cfg.basis_name()), p["receivers"], info, man.get("timing"))
    new["patch"] = {
        "reason": "receivers whose nearest wet cell lay in water cut off from the ocean, moved to the nearest "
                  "ocean-connected cell (receivers file, placement); every unit run again on the full grid for the "
                  "full duration, sampled at the moved receivers, and their rows replaced",
        "receivers": [{"id": r["id"], "kind": r["kind"], "from": r["moved"]["from"], "to": [r["j"], r["i"]],
                       "shift_km": r["moved"]["shift_km"], "from_component_cells": r["moved"]["from_component_cells"],
                       "depth_m": r["depth_m"], "offset_km": r["offset_km"]} for r in moved],
        "moved_receivers_hash": ctx["moved_hash"], "units_dir": _rel(p["patch_units"]),
        "unit_sha256": info["patch_unit_sha256"], "timing": tim, "check": check,
        "superseded": {"pack_sha256": old_sha, "pack_path": _rel(sup_path), "pack_bytes": sup_path.stat().st_size,
                       "receivers_sha256": man["receivers"]["sha256"], "receivers_hash": ctx["old_hash"]},
        "pack_s": round(time.time() - t0, 1)}
    write_json(p["manifest"], new)
    log(f"patch-pack: {len(moved)} receivers x {basis.n} units patched, pack {old_sha[:12]} -> "
        f"{info['sha256'][:12]} in {time.time() - t0:.0f} s -> {p['manifest'].relative_to(ROOT)}")


PRUNE_REASON = ("not placed by the receivers file's rule: its cell lies on or next to the radiating boundary (an "
                "edge cell's value is set by the absorbing condition, not by the ocean a real instrument sees; the "
                "lead's decision of 2026-12-20)")


def cmd_prune(cfg) -> None:
    """Delete from the pack and the direct runs every receiver the receivers file no longer holds."""
    p = paths(cfg)
    ctx = load_ctx(cfg)
    rec = ctx["receivers"]
    man = json.loads(p["manifest"].read_text())
    rec_sha = greens.sha256_file(p["receivers"])
    if man["receivers"]["sha256"] == rec_sha and man["receivers"].get("hash") == ctx["rec_hash"]:
        log("prune: the manifest already records this receivers file: nothing to do")
        return
    old_sha = man["pack"]["sha256"]
    if greens.sha256_file(p["pack"]) != old_sha:
        raise SystemExit(f"prune: the pack is not the manifest's ({old_sha[:12]})")
    a = hindcast.read_npz(p["pack"])
    old_ids = [str(x) for k in greens.KINDS for x in a[f"ids_{k}"]]
    new, removed = greens.prune_arrays(a, rec)
    t0 = time.time()
    sup_path = p["raw"] / f"greens_superseded_{old_sha[:12]}.npz"
    if removed:
        tmp = p["pack"].with_name("greens.npz.prune.tmp")
        hindcast._write_npz(tmp, new)
        p["pack"].replace(sup_path)
        tmp.replace(p["pack"])
    direct = []
    for f in sorted(p["direct"].glob("*.npz")):
        d = hindcast.read_npz(f)
        meta = json.loads(d["meta"].tobytes().decode())
        if d["eta"].shape[0] == len(rec) and meta.get("receivers_sha256") == ctx["rec_hash"]:
            continue
        if d["eta"].shape[0] != len(old_ids):
            raise SystemExit(f"prune: {f.name} has {d['eta'].shape[0]} rows, the pack {len(old_ids)}")
        meta["receivers_sha256"] = ctx["rec_hash"]
        meta["pruned_receivers"] = removed
        arrays = {**d, "eta": greens.prune_rows(d["eta"], old_ids, rec),
                  "meta": np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)}
        tmp = f.with_name(f.name + ".tmp")
        hindcast._write_npz(tmp, arrays)
        tmp.replace(f)
        direct.append(f.name)
    out = dict(man)
    out["pack"] = {**man["pack"], "sha256": greens.sha256_file(p["pack"]), "bytes": p["pack"].stat().st_size}
    out["receivers"] = {"path": _rel(p["receivers"]), "sha256": rec_sha, "hash": ctx["rec_hash"]}
    out["pruned"] = {"receivers": removed, "reason": PRUNE_REASON, "direct_runs": direct,
                     "superseded": {"pack_sha256": old_sha, "pack_path": _rel(sup_path) if removed else None,
                                    "receivers_sha256": man["receivers"]["sha256"],
                                    "receivers_hash": man["receivers"].get("hash")}}
    out.pop("integrity", None)
    write_json(p["manifest"], out)
    log(f"prune: removed {removed} from the pack ({old_sha[:12]} -> {out['pack']['sha256'][:12]}) and from "
        f"{len(direct)} direct runs in {time.time() - t0:.0f} s -> {p['manifest'].relative_to(ROOT)}")


def cmd_verify(cfg) -> None:
    """Store integrity against the manifest and the receivers file (module docstring)."""
    p = paths(cfg)
    ctx = load_ctx(cfg)
    rec, n_t = ctx["receivers"], cfg.n_out()
    man = json.loads(p["manifest"].read_text())
    a = hindcast.read_npz(p["pack"])
    chk = {"pack_sha256": greens.sha256_file(p["pack"]) == man["pack"]["sha256"],
           "receivers_sha256": greens.sha256_file(p["receivers"]) == man["receivers"]["sha256"],
           "receivers_hash": man["receivers"].get("hash") == ctx["rec_hash"],
           "ids": all([str(x) for x in a[f"ids_{k}"]] == [r["id"] for r in rec if r["kind"] == k]
                      for k in greens.KINDS),
           "shapes": all(a[f"G_{k}"].shape == (ctx["basis"].n, sum(r["kind"] == k for r in rec), n_t)
                         for k in greens.KINDS),
           "finite": all(bool(np.isfinite(a[f"G_{k}"]).all()) for k in greens.KINDS),
           "t_s": bool(np.array_equal(a["t_s"], cfg.out_dt_s * np.arange(n_t)))}
    for f in sorted(p["direct"].glob("*.npz")):
        d = hindcast.read_npz(f)
        m = json.loads(d["meta"].tobytes().decode())
        chk[f"direct_{f.stem}"] = bool(d["eta"].shape == (len(rec), n_t) and m.get("receivers_sha256") == ctx["rec_hash"])
    ok = all(chk.values())
    man["integrity"] = {"checks": chk, "pass": ok, "n_receivers": len(rec), "n_units": ctx["basis"].n}
    write_json(p["manifest"], man)
    log(f"verify: {'pass' if ok else 'FAIL'} {chk}")
    if not ok:
        raise SystemExit("verify: store integrity failed")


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
    """Unit series (n_rec, n_t) at every receiver: from the unit files when they hold the receivers file's
    receivers, else from the pack when the manifest says it does (a patched pack)."""
    p = paths(cfg)
    out = {}
    if ctx.get("series_from") is None:
        k0 = ks[0] if len(ks) else 0
        fresh = greens.unit_done(greens.unit_path(p["units"], k0),
                                 greens.unit_meta(cfg, ctx["basis_sha"], ctx["grid_sha"], ctx["rec_hash"], k0))
        ctx["series_from"] = "units" if fresh else "pack"
        if not fresh:
            man = json.loads(p["manifest"].read_text())
            if man["receivers"]["sha256"] != greens.sha256_file(p["receivers"]) or \
                    man["pack"]["sha256"] != greens.sha256_file(p["pack"]):
                raise FileNotFoundError("unit files stale and the pack does not match the receivers file")
            ctx["store"] = greens.GreensStore(p["pack"])
            log(f"gate: unit series from the pack {man['pack']['sha256'][:12]} (unit files hold other receivers)")
    for k in ks:
        if ctx["series_from"] == "pack":
            st, idx = ctx["store"], {kk: 0 for kk in greens.KINDS}
            rows = []
            for r in ctx["receivers"]:
                rows.append(st.G[r["kind"]][k, idx[r["kind"]]])
                idx[r["kind"]] += 1
            out[k] = np.array(rows, dtype=np.float64)
            continue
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
    cc = composite_cols(basis)
    res["superposition"] = {"source": {"cols": [cc.start, cc.stop - 1],
                                       "rows": [0, len(composite_rows(basis)) - 1],
                                       "seed": COMPOSITE_SEED, "n_units": len(ks)},
                            **greens.superposition_check(d["eta"], sup, ids)}
    res["unit_series_from"] = ctx["series_from"]
    mv = [n for n, r in enumerate(rec) if "moved" in r]
    if mv:
        res["superposition"]["moved_receivers"] = greens.superposition_check(d["eta"][mv], sup[mv],
                                                                             [ids[n] for n in mv])
        log(f"superposition at the moved receivers: max rel err "
            f"{res['superposition']['moved_receivers']['max_rel_err']} pass={res['superposition']['moved_receivers']['pass']}")
    log(f"superposition: max rel err {res['superposition']['max_rel_err']:.2e} "
        f"({res['superposition']['n_receivers']} receivers) pass={res['superposition']['pass']}")
    # projection of the finite-fault models
    grid = load_grid(cfg.grid_path, cfg.coarsen)
    model = greens.make_model(cfg, grid=grid)
    cache: dict = {}
    res["projection"] = {}
    if cfg.zone != faults.KURIL_KAMCHATKA.zone:
        res["projection_note"] = "no finite-fault model is pinned for this zone: superposition gate only (M3)"
    for ev in (FFM_EVENTS if cfg.zone == faults.KURIL_KAMCHATKA.zone else ()):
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
    ap.add_argument("steps", nargs="+", choices=["receivers", "units", "direct", "pack", "gate", "patch-units",
                                                 "patch-pack", "prune", "verify"])
    ap.add_argument("--coarsen", type=int, default=1)
    ap.add_argument("--basis", default="", help="basis file name in data/v2/faults/ (default: the zone's)")
    ap.add_argument("--hours", type=float, default=greens.GreensConfig.hours)
    ap.add_argument("--grid", default=str(hindcast.DEFAULT_GRID))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--block-rows", type=int, default=8)
    ap.add_argument("--units", default=None, help="comma-separated unit indices (default: all)")
    ap.add_argument("--cols", default=None, help="A:B, the units of basis columns A to B-1 only (default: all)")
    ap.add_argument("--zone", default=greens.GreensConfig.zone, choices=sorted(faults.ZONES))
    ap.add_argument("--direct", default=None, help="comma-separated direct runs (default: composite and, for "
                    "kuril_kamchatka, the two finite-fault models)")
    a = ap.parse_args()
    cfg = greens.GreensConfig(grid_path=a.grid, coarsen=a.coarsen, hours=a.hours, basis=a.basis, zone=a.zone)
    if a.direct is None:
        a.direct = "composite," + ",".join(FFM_EVENTS) if a.zone == faults.KURIL_KAMCHATKA.zone else "composite"
    only = [int(x) for x in a.units.split(",")] if a.units else None
    if a.cols:
        b = faults.load_basis(cfg.basis_name())
        c0, c1 = (int(x) for x in a.cols.split(":"))
        only = [b.index(r, c) for c in range(c0, min(c1, b.n_cols)) for r in range(b.n_rows)]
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
        elif step == "patch-units":
            cmd_patch_units(cfg, a.workers, a.threads, a.block_rows, a.direct.split(","))
        elif step == "patch-pack":
            cmd_patch_pack(cfg)
        elif step == "prune":
            cmd_prune(cfg)
        elif step == "verify":
            cmd_verify(cfg)


if __name__ == "__main__":
    main()
