#!/usr/bin/env python3
"""The scenario catalogue of a zone: draws from the prior, V1 ETAs, outcomes at every V1 zone, stability report
(docs/v2/catalogue.md).

Steps (each idempotent and restartable; a finished piece whose settings match is skipped):
  scenarios  N prior draws (seed fixed) -> raw/v2/catalogue/<tag>/scenarios.npz
  etas       V1 engine ETAs per scenario and zone -> raw/v2/catalogue/<tag>/etas.npz
  outcomes   truth per scenario and zone, in chunks -> raw/v2/catalogue/<tag>/chunks/chunk_<k>.npz, merged into
             raw/v2/catalogue/<tag>/outcomes.npz; each chunk also holds the sum of V1's zone-minute level costs
             over its scenarios (for the no-data oracle's Bayes risk)
  report     exceedance stability (first n_small vs all) and the no-data oracle's Bayes risk at several sizes
             -> data/v2/catalogue/<tag>_stability.json and <tag>_manifest.json (committed)
  check      the catalogue checks of docs/v2/catalogue.md that need no oracle and are not in the report: every
             scenario's slip x area x rigidity against its M0, scenarios redrawn alone against their stored rows, one
             outcome chunk recomputed against its file, every zone's truth receiver -> data/v2/catalogue/<tag>_check.json

<tag> = <greens tag>_n<N>_s<seed>, e.g. kuril_kamchatka_pacific_4m_36h_n20000_s20261219.

A catalogue is a pure function of (seed, index), so a larger N extends a smaller one: its first rows are the smaller
one's, byte for byte. ``--extend-from N0`` reuses the finished N0 catalogue of the same settings (same tag but n):
its ETA rows, and its full outcome chunks (copied, with this catalogue's metadata), so only rows N0..N are computed.
Without it every row is computed, with the same bytes.

Box: .venv/bin/python -I scripts/v2_build_catalogue.py scenarios etas outcomes report --workers 36
Local coarse run: --greens kuril_kamchatka_pacific_4m_c2_36h --site-grid pacific_4m_c2 --workers 6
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

from tsunamisim_core import forecast
from tsunamisim_v2 import catalogue as C
from tsunamisim_v2 import faults, greens, hindcast, kinematic, prior

RAW = ROOT / "raw" / "v2" / "catalogue"
DATA = ROOT / "data" / "v2" / "catalogue"
SIZES = (2500, 5000, 10000, 15000, 20000)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def write_npz(path: Path, arrays: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    hindcast._write_npz(tmp, arrays)
    os.replace(tmp, path)


def meta_array(meta: dict) -> np.ndarray:
    return np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)


def read_meta(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        a = hindcast.read_npz(path)
        return json.loads(a["meta"].tobytes().decode())
    except Exception:  # noqa: BLE001 - a partial or foreign file counts as missing
        return None


def tojson(x):
    if isinstance(x, np.ndarray):
        return [tojson(v) for v in x.tolist()] if x.ndim else tojson(x.item())
    if isinstance(x, float):
        return round(x, 9)
    if isinstance(x, list):
        return [tojson(v) for v in x]
    if isinstance(x, dict):
        return {k: tojson(v) for k, v in x.items()}
    return x


class Ctx:
    def __init__(self, cfg: C.CatalogueConfig, params_path: Path):
        self.cfg = cfg
        self.params_path = params_path
        self.params = prior.load_params(params_path)
        # a prior variant (e.g. kuril_kamchatka_kinematic.json) gets its own tag, never the default's directory
        stem = Path(params_path).stem
        self.tag = cfg.tag() + ("" if stem == cfg.zone else f"_p{stem.removeprefix(cfg.zone + '_')}")
        self.raw = RAW / self.tag
        self.basis = C.basis_for(cfg)
        self.prior = prior.Prior(self.params, self.basis)
        self.greens_path = greens.RAW_GREENS / cfg.greens_tag / "greens.npz"
        self.site_path = prior.site_table_path(self.params, cfg.site_grid)
        self.table = prior.load_site_table(self.params, cfg.site_grid)
        self._store = None
        self._zones = None
        self.extend_from = 0

    @property
    def store(self) -> greens.GreensStore:
        if self._store is None:
            self._store = greens.GreensStore(self.greens_path, kinds=("gauge", "zone"))
        return self._store

    @property
    def grid_tag(self) -> str:
        """The store's grid tag from its tag <basis>_<grid>_<hours>h."""
        b = self.cfg.basis_name()
        if not self.cfg.greens_tag.startswith(b + "_"):
            raise ValueError(f"greens tag {self.cfg.greens_tag} is not of basis {b}")
        return self.cfg.greens_tag[len(b) + 1:].rsplit("_", 1)[0]

    @property
    def zones(self) -> list[dict]:
        """Zones with their store rows, from the receivers file (the store's row order), so the ETA step can run
        before the Green's functions exist."""
        if self._zones is None:
            rec = json.loads((greens.DATA_GREENS / f"receivers_{self.grid_tag}.json").read_text())["receivers"]
            self._zones = C.zone_table(C.receiver_ids(rec))
        return self._zones

    def scen_meta(self) -> dict:
        return {"catalogue_version": C.CATALOGUE_VERSION, "prior_version": self.params["prior_version"],
                "params_sha256": hindcast.sha256_file(self.params_path),
                "basis_sha256": hindcast.sha256_file(faults.basis_path(self.cfg.basis_name())),
                "seed": self.cfg.seed, "n": self.cfg.n}

    def eta_meta(self) -> dict:
        p = forecast.resolve_params(None)
        return {**self.scen_meta(), "engine": p.get("version"), "zones": [z["zone_id"] for z in self.zones]}

    def smaller(self, n0: int) -> Ctx:
        """The catalogue of the same settings with n0 rows (``--extend-from``)."""
        from dataclasses import replace

        if not 0 < n0 < self.cfg.n:
            raise SystemExit(f"--extend-from {n0}: must lie between 0 and --n {self.cfg.n}")
        return Ctx(replace(self.cfg, n=n0), self.params_path)

    def out_meta(self) -> dict:
        return {**self.eta_meta(), "greens_tag": self.cfg.greens_tag,
                "greens_sha256": _greens_sha(self.cfg.greens_tag, self.greens_path),
                "site_grid": self.cfg.site_grid,
                "site_sha256": hindcast.sha256_file(self.site_path) if self.site_path.exists() else None,
                "sigma_site": prior.site_sigma(self.params), "chunk": self.cfg.chunk,
                "rows": [[z["kind"], z["row"]] for z in self.zones]}


def _greens_sha(tag: str, path: Path) -> str:
    """The pack's sha256 from its committed manifest (hashing 300 MB every time is slow), else hashed."""
    man = greens.DATA_GREENS / f"{tag}_manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        sha = (m.get("pack") or {}).get("sha256") or m.get("sha256")
        if sha:
            return sha
    return hindcast.sha256_file(path)


# ------------------------------------------------------------------ workers

_W: dict = {}


def _job_scen(rng_: tuple[int, int]):
    ctx = _W["ctx"]
    return rng_[0], C.draw_scenarios(ctx.prior, ctx.cfg.seed, *rng_)


def _job_eta(item):
    _, members = item
    ctx = _W["ctx"]
    sc = _W["scen"]
    out = []
    for k in members:
        out.append((k, C.zone_etas(float(sc["hypo_lat"][k]), float(sc["hypo_lon"][k]), float(sc["mw"][k]),
                                   ctx.zones)))
    forecast._FIELDS.clear()
    return out


def _job_chunk(c: int):
    ctx = _W["ctx"]
    sc, etas, meta = _W["scen"], _W["etas"], _W["meta"]
    a, b = c * ctx.cfg.chunk, min(ctx.cfg.n, (c + 1) * ctx.cfg.chunk)
    t0 = time.time()
    sub = {k: (v[a:b] if k not in ("indptr", "units", "slip_m") else None) for k, v in sc.items()}
    lo, hi = int(sc["indptr"][a]), int(sc["indptr"][b])
    sub["indptr"] = sc["indptr"][a:b + 1] - lo
    sub["units"], sub["slip_m"] = sc["units"][lo:hi], sc["slip_m"][lo:hi]
    nz = len(ctx.zones)
    eps = np.stack([C.site_eps(ctx.params, ctx.cfg.seed, int(i), nz) for i in sc["index"][a:b]])
    kins = None
    if kinematic.enabled(ctx.params):
        kins = [kinematic.draw(ctx.params, ctx.cfg.seed, int(i), float(m0))
                for i, m0 in zip(sc["index"][a:b], sc["m0_nm"][a:b], strict=True)]
    out = C.outcomes(ctx.store, ctx.zones, sub, etas[a:b], eps, ctx.table, ctx.basis, kins)
    cost = C.expected_level_cost(ctx.zones, out, range(b - a))
    path = ctx.raw / "chunks" / f"chunk_{c:05d}.npz"
    write_npz(path, {**out, "cost_sum": cost, "meta": meta_array({**meta, "chunk_index": c, "range": [a, b]})})
    return c, time.time() - t0


def _pool(ctx: Ctx, workers: int, **shared):
    """A fork pool: the workers inherit ``_W`` (context, scenarios, ETAs) from the parent without pickling."""
    _W.update(ctx=ctx, **shared)
    return mp.get_context("fork").Pool(workers)


# ------------------------------------------------------------------ steps

def step_scenarios(ctx: Ctx, workers: int) -> None:
    path = ctx.raw / "scenarios.npz"
    meta = ctx.scen_meta()
    if read_meta(path) == meta:
        log(f"scenarios: up to date ({path})")
        return
    t0 = time.time()
    step = 1000
    jobs = [(a, min(ctx.cfg.n, a + step)) for a in range(0, ctx.cfg.n, step)]
    parts = {}
    with _pool(ctx, workers) as pool:
        for a, part in pool.imap_unordered(_job_scen, jobs):
            parts[a] = part
    sc = C.concat_scenarios([parts[a] for a, _ in jobs])
    ctx.raw.mkdir(parents=True, exist_ok=True)
    write_npz(path, {**sc, "meta": meta_array(meta)})
    log(f"scenarios: {ctx.cfg.n} in {time.time() - t0:.0f} s -> {path}")


def load_scen(ctx: Ctx) -> dict:
    a = hindcast.read_npz(ctx.raw / "scenarios.npz")
    a.pop("meta")
    return a


def step_etas(ctx: Ctx, workers: int) -> None:
    path = ctx.raw / "etas.npz"
    meta = ctx.eta_meta()
    if read_meta(path) == meta:
        log(f"etas: up to date ({path})")
        return
    sc = load_scen(ctx)
    etas = None
    k0 = 0
    if ctx.extend_from:
        c0 = ctx.smaller(ctx.extend_from)
        if read_meta(c0.raw / "etas.npz") != {**meta, "n": c0.cfg.n}:
            raise SystemExit(f"--extend-from: {c0.raw / 'etas.npz'} missing or of other settings")
        s0 = load_scen(c0)
        if any(not np.array_equal(s0[k], sc[k][:c0.cfg.n]) for k in C.SCEN_FIELDS):
            raise SystemExit("--extend-from: the smaller catalogue's scenarios are not this one's first rows")
        e0 = hindcast.read_npz(c0.raw / "etas.npz")["eta_s"]
        etas = np.zeros((len(sc["mw"]), e0.shape[1]))
        etas[:c0.cfg.n] = e0
        k0 = c0.cfg.n
        log(f"etas: rows 0..{k0} from {c0.raw.name}")
    groups: dict[tuple, list[int]] = {}
    for k in range(k0, len(sc["mw"])):
        groups.setdefault(C.field_key(float(sc["hypo_lat"][k]), float(sc["hypo_lon"][k]), float(sc["mw"][k])),
                          []).append(k)
    items = sorted(groups.items(), key=lambda kv: kv[1][0])
    log(f"etas: {len(sc['mw'])} scenarios, {len(items)} travel-time fields, {workers} workers")
    _ = ctx.zones
    forecast.travel_time_field(float(sc["hypo_lat"][0]), float(sc["hypo_lon"][0]), float(sc["mw"][0]),
                               use_disk=False)     # build the graph once before forking
    if etas is None:
        etas = np.zeros((len(sc["mw"]), len(ctx.zones)))
    t0, done = time.time(), 0
    with _pool(ctx, workers, scen=sc) as pool:
        for res in pool.imap_unordered(_job_eta, items, chunksize=8):
            for k, e in res:
                etas[k] = e
            done += 1
            if done % 500 == 0:
                log(f"etas: {done}/{len(items)} fields, {time.time() - t0:.0f} s")
    write_npz(path, {"eta_s": etas, "meta": meta_array(meta)})
    log(f"etas: {len(items)} fields in {time.time() - t0:.0f} s -> {path}")


def step_outcomes(ctx: Ctx, workers: int) -> None:
    sc = load_scen(ctx)
    etas = hindcast.read_npz(ctx.raw / "etas.npz")["eta_s"]
    if read_meta(ctx.raw / "etas.npz") != ctx.eta_meta():
        raise SystemExit("etas.npz is stale: run the etas step first")
    meta = ctx.out_meta()
    n_chunks = -(-ctx.cfg.n // ctx.cfg.chunk)
    todo = []
    for c in range(n_chunks):
        m = read_meta(ctx.raw / "chunks" / f"chunk_{c:05d}.npz")
        if not (m and {k: v for k, v in m.items() if k not in ("chunk_index", "range")} == meta):
            todo.append(c)
    if ctx.extend_from and todo:
        c0 = ctx.smaller(ctx.extend_from)
        meta0 = {**meta, "n": c0.cfg.n}
        reused = []
        for c in list(todo):
            a, b = c * ctx.cfg.chunk, (c + 1) * ctx.cfg.chunk
            src = c0.raw / "chunks" / f"chunk_{c:05d}.npz"
            m = read_meta(src)
            if b > c0.cfg.n or not m or m.get("range") != [a, b] or \
                    {k: v for k, v in m.items() if k not in ("chunk_index", "range")} != meta0:
                continue
            arr = hindcast.read_npz(src)
            arr["meta"] = meta_array({**meta, "chunk_index": c, "range": [a, b]})
            (ctx.raw / "chunks").mkdir(parents=True, exist_ok=True)
            write_npz(ctx.raw / "chunks" / f"chunk_{c:05d}.npz", arr)
            todo.remove(c)
            reused.append(c)
        log(f"outcomes: {len(reused)} chunks from {c0.raw.name}")
    log(f"outcomes: {len(todo)} of {n_chunks} chunks to run ({ctx.cfg.chunk} scenarios each, {workers} workers)")
    if not C.receiver_ids_check(ctx.store.ids, ctx.zones):
        raise SystemExit("the store's receivers differ from receivers_<grid>.json")
    t0 = time.time()
    if todo:
        with _pool(ctx, workers, scen=sc, etas=etas, meta=meta) as pool:
            for i, (c, wall) in enumerate(pool.imap_unordered(_job_chunk, todo), 1):
                el = time.time() - t0
                log(f"outcomes: chunk {c} {wall:.0f} s; {i}/{len(todo)} done, {el:.0f} s, ~{el / i * (len(todo) - i):.0f} s left")
    parts = [hindcast.read_npz(ctx.raw / "chunks" / f"chunk_{c:05d}.npz") for c in range(n_chunks)]
    merged = {k: np.concatenate([p[k] for p in parts]) for k in C.OUT_FIELDS}
    write_npz(ctx.raw / "outcomes.npz", {**merged, "meta": meta_array(meta)})
    log(f"outcomes: merged -> {ctx.raw / 'outcomes.npz'} ({time.time() - t0:.0f} s)")


def step_report(ctx: Ctx, n_small: int) -> None:
    meta = ctx.out_meta()
    if read_meta(ctx.raw / "outcomes.npz") != meta:
        raise SystemExit("outcomes.npz missing or stale: run the outcomes step first")
    out = hindcast.read_npz(ctx.raw / "outcomes.npz")
    out.pop("meta")
    zones = ctx.zones
    st = C.exceedance_stability(out, n_small)
    n_chunks = -(-ctx.cfg.n // ctx.cfg.chunk)
    csum = None
    risk = {}
    for c in range(n_chunks):
        p = hindcast.read_npz(ctx.raw / "chunks" / f"chunk_{c:05d}.npz")
        csum = p["cost_sum"] if csum is None else csum + p["cost_sum"]
        n_now = min(ctx.cfg.n, (c + 1) * ctx.cfg.chunk)
        if n_now in SIZES or n_now == ctx.cfg.n or n_now == n_small:
            r = C.prior_bayes_risk(csum, n_now)
            risk[n_now] = {"risk_de": r["risk_de"],
                           "top_zones": sorted(((z["zone_id"], float(v)) for z, v in zip(zones, r["per_zone_de"])),
                                               key=lambda x: -x[1])[:8]}
    rel = abs(risk[n_small]["risk_de"] - risk[ctx.cfg.n]["risk_de"]) / risk[ctx.cfg.n]["risk_de"]
    y = C.Y(out)
    mw = hindcast.read_npz(ctx.raw / "scenarios.npz")["mw"]
    rows = []
    for i, z in enumerate(zones):
        rows.append({"zone_id": z["zone_id"], "gauge": z["gauge"], "receiver": z["kind"],
                     "f_g": prior.site_factor(ctx.table, z["gauge"]) if z["gauge"] else 1.0,
                     "p": [round(float(v), 6) for v in st["p"][i]],
                     "p_small": [round(float(v), 6) for v in st["p_small"][i]],
                     "se": [round(float(v), 6) for v in st["se"][i]],
                     "y_q99": [round(float(np.quantile(y[:, i, k], 0.99)), 3) for k in range(3)],
                     "eta_median_h": round(float(np.median(out["eta"][:, i])) / 3600.0, 3)})
    late = int(np.sum(out["eta"] - 1800.0 + 12 * 3600.0 > float(ctx.store.t_s[-1])))
    rep = {"schema": "tsunamisim-v2-catalogue-stability/1", "tag": ctx.tag, "config": ctx.cfg.to_json(),
           "meta": meta | {"rows": None}, "n": ctx.cfg.n, "n_small": n_small,
           "exceedance": {"max_abs_diff": st["max_abs_diff"], "max_rel_diff_p_ge_0.01": st["max_rel_diff_p_ge_min"],
                          "n_cells_p_ge_0.01": st["n_cells_p_ge_min"],
                          "max_abs_diff_over_se": float(np.max(np.abs(st["abs_diff"]) / np.maximum(st["se"], 1e-12)))},
           "prior_bayes_risk": {"by_n": risk, "rel_change_small_to_n": rel,
                                "note": "the no-data oracle (cheapest level per zone-minute under the catalogue, V1 "
                                        "scoring v1c-1, minutes 0-24 h): a stand-in until the M2 oracle exists; the "
                                        "gate itself is catalogue.bayes_risk_stability(oracle_risk, outcomes)"},
           "bayes_risk_gate": {"status": "pending: needs the oracle", "tol": 0.02},
           "mw": {"quantiles": {str(q): round(float(np.quantile(mw, q)), 3) for q in (0.5, 0.9, 0.99, 1.0)},
                  "share_ge_8.5": round(float(np.mean(mw >= 8.5)), 4)},
           "zone_scenarios_window_past_series_end": late,
           "zones": rows}
    write_json(DATA / f"{ctx.tag}_stability.json", tojson(rep))
    man = {"schema": "tsunamisim-v2-catalogue-manifest/1", "tag": ctx.tag, "config": ctx.cfg.to_json(),
           "catalogue_version": C.CATALOGUE_VERSION, "meta": meta | {"rows": None},
           "files": {name: {"path": str((ctx.raw / name).relative_to(ROOT)),
                            "sha256": hindcast.sha256_file(ctx.raw / name),
                            "bytes": (ctx.raw / name).stat().st_size}
                     for name in ("scenarios.npz", "etas.npz", "outcomes.npz")},
           "zones": [z["zone_id"] for z in zones]}
    write_json(DATA / f"{ctx.tag}_manifest.json", tojson(man))
    log(f"report: exceedance max |dP| {st['max_abs_diff']:.4f}; no-data Bayes risk "
        f"{risk[n_small]['risk_de']:.5f} -> {risk[ctx.cfg.n]['risk_de']:.5f} de ({100 * rel:.2f} %)")


def step_check(ctx: Ctx, redraw: tuple[int, ...] = (0, 1, 4999, 9999, 19999), chunk: int = 0) -> None:
    """Checks of docs/v2/catalogue.md that need no oracle (the ``check`` step)."""
    meta = ctx.out_meta()
    if read_meta(ctx.raw / "outcomes.npz") != meta:
        raise SystemExit("outcomes.npz missing or stale: run the outcomes step first")
    sc = load_scen(ctx)
    n = len(sc["mw"])
    area = np.array([u.length_km * u.width_km * 1e6 for u in ctx.basis.sources])
    mu = float(ctx.params["slip"]["rigidity_pa"])
    rel = np.zeros(n)
    for k in range(n):
        u, s = C.scenario_slip(sc, k)
        rel[k] = abs(mu * float(np.sum(area[u] * s)) / float(sc["m0_nm"][k]) - 1.0)
    bad = []
    for i in (r for r in redraw if r < n):
        one = C.draw_scenarios(ctx.prior, ctx.cfg.seed, i, i + 1)
        u, s = C.scenario_slip(sc, i)
        same = all(np.array_equal(one[f], sc[f][i:i + 1]) for f in C.SCEN_FIELDS) and \
            np.array_equal(one["units"], u) and np.array_equal(one["slip_m"], s)
        if not same:
            bad.append(i)
    path = ctx.raw / "chunks" / f"chunk_{chunk:05d}.npz"
    old = hindcast.read_npz(path)
    etas = hindcast.read_npz(ctx.raw / "etas.npz")["eta_s"]
    _W.update(ctx=ctx, scen=sc, etas=etas, meta=meta)
    tmp_dir = ctx.raw / "check"
    raw0, ctx.raw = ctx.raw, tmp_dir
    try:
        (tmp_dir / "chunks").mkdir(parents=True, exist_ok=True)
        _job_chunk(chunk)
        new = hindcast.read_npz(tmp_dir / "chunks" / f"chunk_{chunk:05d}.npz")
    finally:
        ctx.raw = raw0
    same_chunk = all(np.array_equal(old[k], new[k], equal_nan=old[k].dtype.kind == "f") for k in old)
    zones = ctx.zones
    span = None
    if isinstance(ctx.basis, faults.ZoneBasis):
        j = ctx.basis.parts[0][1].n_cols
        span = int(np.sum((sc["col0"] < j) & (sc["col0"] + sc["n_col"] > j)))
    out = {"schema": "tsunamisim-v2-catalogue-check/1", "tag": ctx.tag, "n": n,
           "m0": {"max_rel_err": float(rel.max()), "tol": 3e-7, "pass": bool(rel.max() <= 3e-7)},
           "redraw": {"indices": [r for r in redraw if r < n], "mismatch": bad, "pass": not bad},
           "chunk_recomputed": {"chunk": chunk, "identical": bool(same_chunk)},
           "zones": {"n": len(zones), "truth_gauge_receiver": sum(z["kind"] == "gauge" for z in zones),
                     "zone_point_fallback": [z["zone_id"] for z in zones if z["kind"] != "gauge"]},
           "scenarios_spanning_join": span,
           "units_per_scenario": {"mean": round(float(np.diff(sc["indptr"]).mean()), 2),
                                  "median": float(np.median(np.diff(sc["indptr"])))}}
    write_json(DATA / f"{ctx.tag}_check.json", tojson(out))
    log(f"check: M0 max rel err {rel.max():.2e}; redraws {'ok' if not bad else bad}; chunk {chunk} "
        f"{'identical' if same_chunk else 'DIFFERS'}; {out['zones']['truth_gauge_receiver']}/{len(zones)} zones on "
        f"a gauge receiver")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["scenarios", "etas", "outcomes", "report", "check"])
    ap.add_argument("--zone", default="kuril_kamchatka")
    ap.add_argument("--basis", default="", help="basis file name in data/v2/faults/ (default: the zone's)")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--greens", default="kuril_kamchatka_pacific_4m_36h")
    ap.add_argument("--site-grid", default="pacific_4m")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--n-small", type=int, default=10000)
    ap.add_argument("--params", default=None, help="prior params file (default data/v2/prior/<zone>.json)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extend-from", type=int, default=0,
                    help="reuse the finished catalogue of the same settings with this many rows (its first rows)")
    a = ap.parse_args()
    cfg = C.CatalogueConfig(zone=a.zone, n=a.n, seed=a.seed, greens_tag=a.greens, site_grid=a.site_grid,
                            chunk=a.chunk, basis=a.basis)
    ctx = Ctx(cfg, Path(a.params) if a.params else prior.params_path(a.zone))
    ctx.extend_from = a.extend_from
    for s in a.steps:
        t0 = time.time()
        if s == "scenarios":
            step_scenarios(ctx, a.workers)
        elif s == "etas":
            step_etas(ctx, a.workers)
        elif s == "outcomes":
            step_outcomes(ctx, a.workers)
        elif s == "report":
            step_report(ctx, min(a.n_small, a.n))
        elif s == "check":
            step_check(ctx)
        timing = ctx.raw / "timing.json"
        rows = json.loads(timing.read_text()) if timing.exists() else []
        rows.append({"step": s, "wall_s": round(time.time() - t0, 1), "workers": a.workers,
                     "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        ctx.raw.mkdir(parents=True, exist_ok=True)
        timing.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
