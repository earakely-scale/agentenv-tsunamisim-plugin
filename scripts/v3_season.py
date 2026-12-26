#!/usr/bin/env python3
"""V3 seasons: V2's season generator (scripts/v2_generate_season.py) with the seismic desk joined
(tsunamisim_v3.seismic.world; docs/v3/seismic_likelihood.md, "Integration").

  timing   the rupture timing of every row of a zone-int catalogue (``world.catalogue_timing``) -> an npz the
           season's seismic inputs name. The catalogue's seed is read from its meta and never printed.
  prep     build the zone's response caches (unit responses at the zone's stations, and filtered by every response
           the real days use) once, before any worker needs them
  rebuild  episodes of a rebuilt season (v2_generate_season.py rebuild) with the seismic desk on: ``--seismic``
           names a JSON of its inputs (world.INPUT_KEYS). Without ``--seismic`` it is V2's rebuild.
  seismic  add the seismic desk to episodes built without it (V2's generator, unlabelled): the same files, hidden
           fields and manifest rows as building them with it on (its draws are on their own streams), and the
           season.json of a season with it
  label    the oracle tables of built episodes (listed indices, or a range), the joined oracle when the season has
           the seismic desk
  compare  two season directories' files for the listed indices, byte for byte (root/events/<id>/, noise/, disc/,
           seismic/, oracle/ and the manifest rows less the keys named)

Season seeds never reach the output: seed files are read by v2_generate_season.read_seed_file and only episode ids
and file names are printed.

usage:
  v3_season.py timing --catalogue CAT.npz --kin data/v2/prior/kuril_kamchatka_kinematic.json --out T.npz [--workers k]
  v3_season.py prep --seismic SEIS.json --catalogue CAT.npz [--workers k]
  v3_season.py rebuild --from SRC_DIR --season S --seed-file F --out DIR [--seismic SEIS.json] (--indices 0,3,... |
        --start a --stop b) [--workers k]          (V2_SKIP_ORACLE=1 to build without tables)
  v3_season.py seismic --season-dir DIR --seismic SEIS.json (--indices ... | --start a --stop b) [--workers k]
  v3_season.py label --season-dir DIR (--indices ... | --start a --stop b) [--workers k]
  v3_season.py compare A_DIR B_DIR --indices ... [--ignore-row-keys oracle,files,...]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v2_generate_season as G

from tsunamisim_v2 import faults, hindcast, prior
from tsunamisim_v2 import oracle as O
from tsunamisim_v3.seismic import world as SW


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def indices_of(a) -> list[int]:
    if a.indices:
        return [int(x) for x in a.indices.split(",")]
    return list(range(a.start, a.stop))


# ---------------------------------------------------------------- timing

_T: dict = {}


def _timing_part(r):
    cat, params, basis, kin, seed = _T["args"]
    sub = cat.subset(np.arange(r[0], r[1]))
    return r, SW.catalogue_timing(sub, params, basis, kin, seed)


def cmd_timing(a) -> None:
    cat = O.read_catalogue(a.catalogue)
    zone = G.zone_of(cat.n_src)
    params = prior.load_params(zone)
    basis = faults.load_basis(G.basis_of(zone))
    kin = json.loads(Path(a.kin).read_text())
    seed = int(cat.meta["catalogue_meta"]["seed"])
    _T["args"] = (cat, params, basis, kin, seed)
    step = max(1, -(-cat.n // (4 * a.workers)))
    parts = [(i, min(cat.n, i + step)) for i in range(0, cat.n, step)]
    t0 = time.time()
    ip = np.asarray(cat.indptr, np.int64)
    out = {"onset_s": np.zeros(int(ip[-1])), "rise_s": np.zeros(cat.n), "v_r_km_s": np.zeros(cat.n),
           "v_shallow_km_s": np.zeros(cat.n)}
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
        for (r0, r1), arr in ex.map(_timing_part, parts):
            out["onset_s"][ip[r0]:ip[r1]] = arr["onset_s"]
            for k in ("rise_s", "v_r_km_s", "v_shallow_km_s"):
                out[k][r0:r1] = arr[k]
    meta = {"catalogue_digest": cat.digest(), "catalogue_n": cat.n, "zone": zone,
            "catalogue_sha256": hindcast.sha256_file(a.catalogue), "kinematic_sha256": hindcast.sha256_file(a.kin),
            "params_sha256": (hindcast.sha256_file(ROOT / "data" / "v2" / "prior" / f"{zone}.json")
                              if (ROOT / "data" / "v2" / "prior" / f"{zone}.json").exists() else None),
            "kinematic": kin["kinematic"]}
    sha = SW.write_timing(a.out, out, meta)
    log(f"timing: {cat.n} rows, {int(ip[-1])} (row, unit) entries in {time.time() - t0:.0f} s; rise "
        f"{out['rise_s'].min():.1f}-{out['rise_s'].max():.1f} s, onsets to {out['onset_s'].max():.0f} s; "
        f"{a.out} sha256 {sha[:16]}")


# ---------------------------------------------------------------- prep

def cmd_prep(a) -> None:
    inp = json.loads(Path(a.seismic).read_text())
    cat = O.read_catalogue(a.catalogue)
    zone = G.zone_of(cat.n_src)
    basis = faults.load_basis(G.basis_of(zone))
    t0 = time.time()
    st = SW.load_setup(inp, zone, basis, workers=a.workers, build=True, timing=False)
    log(f"prep {zone}: {len(st.modelled)} of {len(st.stations)} stations modelled; responses "
        + ", ".join(f"{k} {sum(d.nbytes for d in R.data) / 1e9:.1f} GB" for k, R in st.Rs.items())
        + "; instrument pairs " + ", ".join(f"{k} {len(v)}" for k, v in st.F.items())
        + f"; {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- rebuild

def _season(a) -> G.SeasonConfig:
    cfg = G.rebuild_config(Path(getattr(a, "from")), a.season, Path(a.seed_file), a.out, a.gauge_noise)
    if a.seismic:
        cfg = replace(cfg, seismic=json.loads(Path(a.seismic).read_text()))
    return cfg


def cmd_rebuild(a) -> None:
    cfg = _season(a)
    idx = indices_of(a)
    sj = G.season_json(cfg)
    G.check_oracle_inputs(cfg, sj["input_sha256"]["store"])
    cfg.dir.mkdir(parents=True, exist_ok=True)
    p = cfg.dir / "season.json"
    if p.exists() and json.loads(p.read_text()) != json.loads(G.E.dumps(sj)):
        raise SystemExit(f"{p} holds another season's inputs: use a new directory")
    p.write_bytes(G.E.dumps(sj, indent=1))
    G.E.write_static(cfg.dir / "root")
    mdir = cfg.dir / "manifest.d"
    todo = [i for i in idx if not (mdir / f"{G.episode_id(cfg.season, cfg.seed, i)}.json").exists()]
    log(f"rebuild {cfg.season}{' with the seismic desk' if cfg.seismic else ''}: {len(todo)} of {len(idx)} episodes "
        "to build")
    t0 = time.time()
    out: list[str] = []
    failed: dict[int, str] = {}
    if a.workers <= 1:
        ph = G.Physics(cfg)
        pool = G.RealDays(cfg.inputs["stations"], cfg.inputs["pool"])
        for i in todo:
            out.append(G.build_episode(cfg, ph, pool, i)["episode_id"])
            log(f"episode {i}: {out[-1]} ({time.time() - t0:.0f} s)")
    else:
        ctx = G._context()
        G._W.update(cfg=cfg, ph=G.Physics(cfg), pool=G.RealDays(cfg.inputs["stations"], cfg.inputs["pool"]))
        if cfg.seismic:
            G.seismic_setup(cfg, G._W["ph"])
        G._pool_pass(cfg, ctx, a.workers, todo, out, failed, t0)
    if failed:
        raise SystemExit(f"failed: {failed}")


# ---------------------------------------------------------------- seismic (added to built episodes)

def add_seismic(cfg: G.SeasonConfig, ph, pool, index: int) -> str:
    """The seismic step of ``build_episode`` on an episode built without it: the episode's draw, block, origin and
    scenario recomputed as the generator draws them (checked against its row and event files), then
    ``seismic_step`` and the row's ``generator_version``, ``files`` and ``seismic`` as ``_finish`` writes them. An
    episode with an oracle entry is refused (its tables would be V2's); one with a seismic entry is left alone."""
    eid = G.episode_id(cfg.season, cfg.seed, index)
    mpath = cfg.dir / "manifest.d" / f"{eid}.json"
    row = json.loads(mpath.read_text())
    if row.get("seismic") is not None:
        return f"{eid} (had it)"
    if row.get("oracle") is not None:
        raise SystemExit(f"{eid}: labelled already (V2's tables); build the season with V2_SKIP_ORACLE=1")
    t0 = time.time()
    dr = G.draw(cfg, index, ph.cat.n, len(pool.blocks))
    block = pool.blocks[dr["block"]]
    origin = pool.block_start(block) + 60.0 * dr["minute"]
    sc = G.scenario_of(cfg, ph, index, dr["row"])
    ed = G.load_event(cfg.dir / "root", row["event_row"])
    if (block["block_id"] != row["real_day"]["block_id"] or float(ed.origin) != origin
            or G.sha256_bytes(np.asarray(sc["slip"]).tobytes()) != row["scenario"]["slip_sha256"]):
        raise SystemExit(f"{eid}: the redrawn block, origin or scenario is not the built episode's")
    sfiles, seis_row = G.seismic_step(cfg, ph, block, origin, eid, index, sc, cfg.dir / "root")
    row["generator_version"] = G.GENERATOR_VERSION_SEIS
    row["files"].update(sfiles)
    row["seismic"] = seis_row
    tmp = mpath.with_name(f".{eid}.json.tmp")
    tmp.write_bytes(G.E.dumps(row, indent=1))
    tmp.replace(mpath)
    tpath = cfg.dir / "timing" / f"{eid}.json"
    if tpath.exists():
        tm = json.loads(tpath.read_text())
        tm["seismic_s"] = time.time() - t0
        tpath.write_text(json.dumps(tm) + "\n")
    return eid


_S: dict = {}


def _seis_job(i: int) -> tuple[int, str]:
    return i, add_seismic(_S["cfg"], _S["ph"], _S["pool"], i)


def cmd_seismic(a) -> None:
    sd = Path(a.season_dir)
    cfg0 = G.season_config(sd)
    if cfg0.seismic:
        raise SystemExit(f"{sd}: the season has the seismic desk already")
    sj = json.loads((sd / "season.json").read_text())
    now = G.season_json(cfg0)["input_sha256"]
    bad = sorted(k for k in set(now) | set(sj["input_sha256"]) if now.get(k) != sj["input_sha256"].get(k))
    if bad:
        raise SystemExit(f"{sd}: inputs differ from season.json's: {bad}")
    cfg = replace(cfg0, seismic=json.loads(Path(a.seismic).read_text()))
    ph = G.Physics(cfg)
    pool = G.RealDays(cfg.inputs["stations"], cfg.inputs["pool"])
    G.seismic_setup(cfg, ph)
    (sd / "season.json").write_bytes(G.E.dumps(G.season_json(cfg), indent=1))
    idx = indices_of(a)
    t0 = time.time()
    _S.update(cfg=cfg, ph=ph, pool=pool)
    if a.workers <= 1:
        for i in idx:
            log(f"episode {i}: {add_seismic(cfg, ph, pool, i)} ({time.time() - t0:.0f} s)")
        return
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
        for i, eid in ex.map(_seis_job, idx):
            log(f"episode {i}: {eid} ({time.time() - t0:.0f} s)")


# ---------------------------------------------------------------- label

def cmd_label(a) -> None:
    sd = Path(a.season_dir)
    cfg = G.season_config(sd)
    sj = json.loads((sd / "season.json").read_text())
    now = G.season_json(cfg)["input_sha256"]
    bad = sorted(k for k in set(now) | set(sj["input_sha256"]) if now.get(k) != sj["input_sha256"].get(k))
    if bad:
        raise SystemExit(f"{sd}: inputs differ from season.json's: {bad}")
    idx = indices_of(a)
    todo = [i for i in idx if (sd / "manifest.d" / f"{G.episode_id(cfg.season, cfg.seed, i)}.json").exists()]
    t0 = time.time()
    out: list[str] = []
    failed: dict[int, str] = {}
    if a.workers <= 1:
        ph = G.Physics(cfg)
        for i in todo:
            out.append(G.label_episode(cfg, ph, i)["episode_id"])
            log(f"episode {i}: {out[-1]} labelled ({time.time() - t0:.0f} s)")
    else:
        ctx = G._context()
        G._W.update(cfg=cfg, ph=G.Physics(cfg))
        if cfg.seismic:
            G.seismic_setup(cfg, G._W["ph"])
        G._pool_pass(cfg, ctx, a.workers, todo, out, failed, t0, job=G._label_job)
    if failed:
        raise SystemExit(f"failed: {failed}")


# ---------------------------------------------------------------- compare

def _tree(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()} \
        if d.exists() else {}


def cmd_compare(a) -> None:
    A, B = Path(a.a), Path(a.b)
    ca, cb = G.season_config(A), G.season_config(B)
    if (ca.season, ca.seed) != (cb.season, cb.seed):
        raise SystemExit("the two directories are not the same season")
    ign = set(a.ignore_row_keys.split(",")) if a.ignore_row_keys else set()
    res = {}
    for i in indices_of(a):
        eid = G.episode_id(ca.season, ca.seed, i)
        r = {}
        ta, tb = _tree(A / "root" / "events" / eid), _tree(B / "root" / "events" / eid)
        common = sorted(set(ta) & set(tb))
        r["event_files_same"] = sum(ta[k] == tb[k] for k in common)
        r["event_files_differ"] = [k for k in common if ta[k] != tb[k]]
        r["only_a"], r["only_b"] = sorted(set(ta) - set(tb)), sorted(set(tb) - set(ta))
        for sub in ("noise", "disc", "seismic", "oracle"):
            pa = next(iter(sorted((A / sub).glob(f"{eid}.*"))), None) if (A / sub).exists() else None
            pb = next(iter(sorted((B / sub).glob(f"{eid}.*"))), None) if (B / sub).exists() else None
            if pa is None and pb is None:
                continue
            r[sub] = "same" if (pa and pb and pa.read_bytes() == pb.read_bytes()) else \
                ("missing" if not (pa and pb) else "differ")
        ma = json.loads((A / "manifest.d" / f"{eid}.json").read_text())
        mb = json.loads((B / "manifest.d" / f"{eid}.json").read_text())
        for m in (ma, mb):
            m.pop("season_seed", None)
            for k in ign:
                m.pop(k, None)
        r["manifest_keys_differ"] = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
        res[str(i)] = r
    print(json.dumps(res, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("timing")
    p.add_argument("--catalogue", required=True)
    p.add_argument("--kin", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("prep")
    p.add_argument("--seismic", required=True)
    p.add_argument("--catalogue", required=True)
    p.add_argument("--workers", type=int, default=8)
    for name in ("rebuild", "label"):
        p = sub.add_parser(name)
        if name == "rebuild":
            p.add_argument("--from", required=True)
            p.add_argument("--season", required=True)
            p.add_argument("--seed-file", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--seismic", default="")
            p.add_argument("--gauge-noise", default="gauss")
        else:
            p.add_argument("--season-dir", required=True)
        p.add_argument("--indices", default="")
        p.add_argument("--start", type=int, default=0)
        p.add_argument("--stop", type=int, default=0)
        p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("seismic")
    p.add_argument("--season-dir", required=True)
    p.add_argument("--seismic", required=True)
    p.add_argument("--indices", default="")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--indices", default="")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--ignore-row-keys", default="")
    a = ap.parse_args()
    {"timing": cmd_timing, "prep": cmd_prep, "rebuild": cmd_rebuild, "seismic": cmd_seismic, "label": cmd_label,
     "compare": cmd_compare}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
