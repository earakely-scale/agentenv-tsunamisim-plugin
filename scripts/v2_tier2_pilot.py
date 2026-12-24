#!/usr/bin/env python3
"""Tier-2 pilot (docs/v2/tier2.md, "Pilot"): Tier-1 episodes re-run nonlinearly with GeoClaw, their cost measured and
their gauges compared with the linear truth.

Stages (each idempotent; run on a box with Clawpack 5.14.0 at $CLAW and, for SGN, PETSc):

  topo      raw/v2/tier2/topo/: the 4' Tier-1 grid as GeoClaw nodes (base_pacific_4m.tt3) and a 15" ETOPO 2022 patch
            around every tide gauge (ERDDAP, the build User-Agent); each gauge's read position on its patch ->
            data/v2/tier2/gauges_fine.json (positions, depths, offsets, request URLs, SHA-256 of every patch).
  case      one run directory runs/v2/tier2/pilot/<case>/: the source as dtopo, case.json, GeoClaw's data files.
            A Tier-1 episode by index from a seed-free episode list (--episodes; made from a season manifest by the
            ``episodes`` stage, which keeps only each episode's index, catalogue row, Mw and hypocentre), or a USGS
            finite-fault model (--ffm EVENT_ID, an outer-rise case).
  run       xgeoclaw (or xgeoclaw_bouss under mpiexec) in the case's _output; wall, CPU and peak memory -> cost.json.
  collect   the gauge files -> series.npz (eta on the 1-min lattice 0..hours for every receiver; DARTs also 15 s).
  compare   the linear Tier-1 series of the same source (the zone's packed store; an FFM case runs the 4' linear
            solver) against the nonlinear series -> compare.json.
  report    every case's cost and comparison -> runs/v2/tier2/pilot/report.json, with the cost projection.
  episodes  (local) a season manifest -> the seed-free episode list the other stages read.

Usage (box):
  python -I scripts/v2_tier2_pilot.py topo
  python -I scripts/v2_tier2_pilot.py case --name m2r2_e0003 --episodes E --index 3 --catalogue CAT --kinematic
  python -I scripts/v2_tier2_pilot.py run --name m2r2_e0003 --threads 8
  python -I scripts/v2_tier2_pilot.py collect --name m2r2_e0003
  python -I scripts/v2_tier2_pilot.py compare --name m2r2_e0003 --store greens.npz
  python -I scripts/v2_tier2_pilot.py report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v2 import faults, ffm, kinematic, prior, tier2
from tsunamisim_v2.swe import load_grid

UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s"
TOPO = ROOT / "raw" / "v2" / "tier2" / "topo"
PILOT = ROOT / "runs" / "v2" / "tier2" / "pilot"
GAUGES_FINE = ROOT / "data" / "v2" / "tier2" / "gauges_fine.json"
RECEIVERS = ROOT / "data" / "v2" / "greens" / "receivers_pacific_4m.json"
GRID = ROOT / "raw" / "v2" / "grids" / "pacific_4m.npz"
PILOT_SEED = 20261224              # the pilot's kinematic draws (published; not a season seed)
PATCH_HALF_DEG = 1.0
N15 = 240


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def receivers() -> list[dict]:
    return json.loads(RECEIVERS.read_text())["receivers"]


# ------------------------------------------------------------------ topo

def _erddap(lat0, lat1, lon0, lon1, dest: Path) -> str:
    url = f"{ERDDAP}.nc?z%5B({lat0:.6f}):1:({lat1:.6f})%5D%5B({lon0:.6f}):1:({lon1:.6f})%5D"
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                os.replace(tmp, dest)
                break
            except OSError as e:  # pragma: no cover - network (URLError and timeouts are OSErrors)
                print(f"  {dest.name}: attempt {attempt + 1} failed: {e}", file=sys.stderr)
                time.sleep(5 * 2 ** attempt)
        else:
            raise RuntimeError(f"download failed: {url}")
    return url


def _read_nc(p: Path):
    import netCDF4
    with netCDF4.Dataset(p) as ds:
        return (np.asarray(ds["latitude"][:], np.float64), np.asarray(ds["longitude"][:], np.float64),
                np.asarray(ds["z"][:], np.float64))


def gauge_patch(g: dict, raw: Path) -> dict:
    """15" ETOPO patch of +- PATCH_HALF_DEG deg lat (and the same km in lon) around a gauge, in 0..360 longitudes."""
    lat, lon = float(g["lat"]), float(g["lon"]) % 360.0
    hl = PATCH_HALF_DEG / max(0.2, math.cos(math.radians(min(abs(lat) + PATCH_HALF_DEG, 89))))
    d = 1.0 / N15
    la0 = round((lat - PATCH_HALF_DEG) / d) * d + d / 2
    la1 = round((lat + PATCH_HALF_DEG) / d) * d - d / 2
    lo0 = round((lon - hl) / d) * d + d / 2
    lo1 = round((lon + hl) / d) * d - d / 2
    pieces, urls = [], []
    # ERDDAP longitudes are -180..180: split a 0..360 box at 180
    spans = [(lo0, lo1)] if (lo1 <= 180 or lo0 >= 180) else [(lo0, 180 - d / 2), (180 + d / 2, lo1)]
    for k, (a, b) in enumerate(spans):
        a2, b2 = (a - 360, b - 360) if a >= 180 else (a, b)
        dest = raw / f"{g['id'].replace(':', '_')}_{k}.nc"
        urls.append(_erddap(la0, la1, a2, b2, dest))
        la, lo, z = _read_nc(dest)
        pieces.append((la, lo % 360.0, z, dest))
    la = pieces[0][0]
    lo = np.concatenate([p[1] for p in pieces])
    z = np.concatenate([p[2] for p in pieces], axis=1)
    order = np.argsort(lo)
    return {"lat": la, "lon": lo[order], "z": z[:, order], "urls": urls,
            "nc_sha256": {p[3].name: sha256(p[3]) for p in pieces}}


def cmd_topo(a) -> None:
    TOPO.mkdir(parents=True, exist_ok=True)
    raw = TOPO / "etopo15_nc"
    raw.mkdir(exist_ok=True)
    grid = load_grid(GRID)
    base = TOPO / "base_pacific_4m.tt3"
    if not base.exists():
        lon, lat, z = tier2.base_topo(grid)
        tier2.write_topo_tt3(base, lon, lat, z)
    rows = []
    for g in [r for r in receivers() if r["kind"] == "gauge"]:
        p = gauge_patch(g, raw)
        tt3 = TOPO / f"etopo15_{g['id'].replace(':', '_')}.tt3"
        if not tt3.exists():
            tier2.write_topo_tt3(tt3, p["lon"], p["lat"], p["z"], fmt="%.1f")
        pl = tier2.place_fine(p["lon"], p["lat"], p["z"], g["lat"], g["lon"], a.min_depth)
        rows.append({"id": g["id"], "lat": g["lat"], "lon": g["lon"], "tier1_cell_depth_m": g["depth_m"],
                     "tier1_offset_km": g["offset_km"], "fine": pl, "patch": tt3.name, "patch_sha256": sha256(tt3),
                     "patch_shape": list(p["z"].shape), "erddap": p["urls"], "nc_sha256": p["nc_sha256"]})
        print(g["id"], json.dumps(pl), flush=True)
    out = {"schema": "tsunamisim-v2-tier2-gauges/1", "version": tier2.TIER2_VERSION,
           "rule": f"nearest node of the 15\" ETOPO 2022 patch that is ocean-connected within the patch and at least "
                   f"{a.min_depth} m deep", "patch_half_deg": PATCH_HALF_DEG,
           "source": "NOAA NCEI ETOPO 2022 v1 15 arc-second (surface), via NOAA CoastWatch ERDDAP ETOPO_2022_v1_15s",
           "licence": "Public domain (U.S. Government work, NOAA NCEI); doi:10.25921/fd45-gt74",
           "base_topo": {"file": base.name, "sha256": sha256(base), "grid_sha256": sha256(GRID)},
           "gauges": rows}
    GAUGES_FINE.parent.mkdir(parents=True, exist_ok=True)
    tier2.dump(GAUGES_FINE, out)
    print("wrote", GAUGES_FINE)


# ------------------------------------------------------------------ case

def cmd_episodes(a) -> None:
    """A season manifest -> its seed-free episode list: per episode only the index, catalogue row, Mw and
    hypocentre (no seed, no world draws)."""
    m = json.loads(Path(a.manifest).read_text())
    eps = [{"index": int(e["index"]), "row": int(e["scenario"]["row"]),
            "mw": float(e["scenario"]["mw"]), "hypo": [float(x) for x in e["scenario"]["hypo"]]}
           for e in m["episodes"]]
    out = {"season": a.season, "n": len(eps), "kept": "index, catalogue row, Mw, hypocentre",
           "episodes": eps}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tier2.dump(Path(a.out), out)
    print("wrote", a.out, len(eps), "episodes")


def _episode_row(episodes: Path, index: int) -> dict:
    d = json.loads(episodes.read_text())
    for e in d["episodes"]:
        if int(e["index"]) == index:
            return {**e, "season": d["season"]}
    raise KeyError(index)


def _gauge_list(cfg: tier2.RunConfig) -> tuple[list[list], list[dict]]:
    """GeoClaw gauges: every receiver of the Tier-1 store (DARTs and zone points at their positions; tide gauges at
    their fine read positions), numbered 1.. in the receivers file's order."""
    fine = {g["id"]: g for g in json.loads(GAUGES_FINE.read_text())["gauges"]}
    grid = load_grid(GRID) if cfg.zone_read == "cell" else None
    gauges, recs = [], []
    for n, r in enumerate(receivers(), start=1):
        lat, lon = float(r["lat"]), float(r["lon"]) % 360.0
        moved, read_at = None, "position"
        if r["kind"] == "gauge" and fine.get(r["id"], {}).get("fine", {}).get("ok"):
            f = fine[r["id"]]["fine"]
            lat, lon, moved, read_at = f["lat"], f["lon"] % 360.0, f, "fine node"
        elif r["kind"] == "zone" and grid is not None:      # the store's own 4' cell (ocean-connected, wet)
            lat, lon, read_at = grid.lat0 + grid.d * int(r["j"]), (grid.lon0 + grid.d * int(r["i"])) % 360.0, "tier1 cell"
        gauges.append([n, lon, lat, 0.0, 1e10])
        recs.append({"gauge": n, "id": r["id"], "kind": r["kind"], "lat": lat, "lon": lon, "fine": moved,
                     "read_at": read_at})
    return gauges, recs


def write_rundata(out: Path, cfg: tier2.RunConfig, dtopo: Path, src_box: tuple, t_src_end: float) -> list[dict]:
    """GeoClaw data files in ``out`` via Clawpack's ClawRunData."""
    from clawpack.clawutil import data as cdata

    rd = cdata.ClawRunData("geoclaw", 2)
    cd = rd.clawdata
    cd.lower[0], cd.upper[0], cd.lower[1], cd.upper[1] = cfg.lon_w, cfg.lon_e, cfg.lat_s, cfg.lat_n
    cd.num_cells[0] = round((cfg.lon_e - cfg.lon_w) * 60 / cfg.level1_arcmin)
    cd.num_cells[1] = round((cfg.lat_n - cfg.lat_s) * 60 / cfg.level1_arcmin)
    cd.num_eqn, cd.num_aux, cd.capa_index = (5 if cfg.bouss else 3), 3, 2      # SGN carries two more fields
    cd.t0 = 0.0
    cd.output_style = 1
    cd.num_output_times = 1
    cd.tfinal = cfg.hours * 3600.0
    cd.output_t0 = False
    cd.output_format = "binary"
    cd.output_q_components = "all"
    cd.output_aux_components = "none"
    cd.verbosity = 1
    cd.dt_variable = True
    cd.dt_initial = 1.0
    cd.dt_max = 1e99
    cd.cfl_desired = cfg.cfl
    cd.cfl_max = 1.0
    cd.steps_max = 10 ** 7
    cd.order = 2
    cd.dimensional_split = "unsplit"
    cd.transverse_waves = 2
    cd.num_waves = 3
    cd.limiter = ["mc", "mc", "mc"]
    cd.use_fwaves = True
    cd.source_split = "godunov"
    cd.num_ghost = 2
    cd.bc_lower = ["extrap", "extrap"]
    cd.bc_upper = ["extrap", "extrap"]
    cd.checkpt_style = 0

    am = rd.amrdata
    am.max1d = 60
    am.amr_levels_max = cfg.max_levels
    rat = list(cfg.ratios[: cfg.max_levels - 1])
    am.refinement_ratios_x = rat
    am.refinement_ratios_y = rat
    am.refinement_ratios_t = rat
    am.aux_type = ["center", "capacity", "yleft"]
    am.flag_richardson = False
    am.flag2refine = True
    am.regrid_interval = 3
    am.regrid_buffer_width = 2
    am.clustering_cutoff = 0.7
    am.verbosity_regrid = 0

    geo = rd.geo_data
    geo.gravity = cfg.g * cfg.speed_factor ** 2
    geo.coordinate_system = 2
    geo.earth_radius = cfg.earth_radius_m
    geo.coriolis_forcing = cfg.coriolis
    geo.sea_level = 0.0
    geo.dry_tolerance = cfg.dry_tol_m
    geo.friction_forcing = True
    geo.manning_coefficient = cfg.manning
    geo.friction_depth = 1e6
    rf = rd.refinement_data
    rf.variable_dt_refinement_ratios = True
    rf.wave_tolerance = cfg.wave_tol_m
    rd.topo_data.topofiles = [[3, str(TOPO / "base_pacific_4m.tt3")]]
    fine = json.loads(GAUGES_FINE.read_text())["gauges"]
    for g in fine:
        rd.topo_data.topofiles.append([3, str(TOPO / g["patch"])])
    rd.dtopo_data.dtopofiles = [[3, str(dtopo)]]
    rd.dtopo_data.dt_max_dtopo = cfg.frame_dt_s
    rd.qinit_data.qinit_type = 0

    # flag regions: the whole domain to level 2; the source forced to level 2 until rupture end + 10 min;
    # around every tide gauge level 3 (1') and level 4 (15") allowed.
    from clawpack.amrclaw.data import FlagRegion
    fr = []

    def region(name, minl, maxl, t1, t2, box):
        r = FlagRegion(num_dim=2)
        r.name, r.minlevel, r.maxlevel, r.t1, r.t2 = name, minl, maxl, t1, t2
        r.spatial_region_type = 1
        r.spatial_region = list(box)
        fr.append(r)

    region("domain", cfg.domain_minlevel, min(2, cfg.max_levels), 0.0, 1e10, (cfg.lon_w, cfg.lon_e, cfg.lat_s, cfg.lat_n))
    region("source", 2, 2, 0.0, t_src_end + 600.0, src_box)
    for g in fine:
        f = g["fine"]
        if not f.get("ok"):
            continue
        lo, la = f["lon"] % 360.0, f["lat"]
        c = max(0.2, math.cos(math.radians(la)))
        if cfg.max_levels >= 3:
            h = cfg.gauge_l3_half_deg
            region(f"l3_{g['id']}", 1, 3, 0.0, 1e10, (lo - h / c, lo + h / c, la - h, la + h))
        if cfg.max_levels >= 4:
            h = cfg.gauge_l4_half_deg
            region(f"l4_{g['id']}", 1, 4, 0.0, 1e10, (lo - h / c, lo + h / c, la - h, la + h))
    rd.flagregiondata.flagregions = fr

    gauges, recs = _gauge_list(cfg)
    rd.gaugedata.gauges = gauges
    rd.gaugedata.file_format = "ascii"
    rd.gaugedata.display_format = "e14.6"
    rd.gaugedata.q_out_fields = [0]                 # h, so a coarse dry read can be told apart
    rd.gaugedata.min_time_increment = cfg.gauge_dt_s

    if cfg.bouss:
        from clawpack.geoclaw.data import BoussData
        rd.add_data(BoussData(), "bouss_data")
        bd = rd.bouss_data
        bd.bouss_equations = 2
        bd.bouss_min_level = 1
        bd.bouss_max_level = cfg.bouss_max_level
        bd.bouss_min_depth = cfg.bouss_min_depth_m
        bd.bouss_solver = 3
        bd.bouss_tstart = 0.0
    out.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(out)
    try:
        rd.write()
    finally:
        os.chdir(cwd)
    return recs


def cmd_case(a) -> None:
    cfg = tier2.RunConfig(bouss=a.bouss, hours=a.hours, max_levels=a.max_levels, wave_tol_m=a.wave_tol,
                          domain_minlevel=a.domain_minlevel, zone_read=a.zone_read,
                          **({"ratios": tuple(int(x) for x in a.ratios.split(","))} if a.ratios else {}))
    d = PILOT / a.name
    d.mkdir(parents=True, exist_ok=True)
    case = {"name": a.name, "version": tier2.TIER2_VERSION, "geoclaw": tier2.GEOCLAW, "config": cfg.to_json()}
    if a.ffm:
        pins = json.loads((ROOT / a.ffm_pins).read_text())
        rec = next(e for e in pins if e["event_id"] == a.ffm)
        fsp = next(f for f in rec["files"] if f["name"] == "complete_inversion.fsp")
        path = ROOT / fsp["path"]
        if sha256(path) != fsp["sha256"]:
            raise SystemExit(f"{path}: sha256 does not match the pin")
        subs = ffm.read_fsp(path)
        sources, slips = subs, [s.slip_m for s in subs]
        onsets = np.array([s.t_rup_s for s in subs]) if a.kinematic else None
        rise = float(np.median([s.rise_s for s in subs])) if a.kinematic else 0.0
        case.update({"kind": "ffm", "event_id": a.ffm, "fsp_sha256": fsp["sha256"], "mw": float(
            prior.m0_to_mw(ffm.moment_nm(subs))), "n_sources": len(subs),
            "kinematics": {"from": "FSP TRUP, median RISE", "rise_s": rise} if a.kinematic else None})
    else:
        from tsunamisim_v2 import oracle
        ep = _episode_row(Path(a.episodes), a.index)
        cat = oracle.read_catalogue(a.catalogue)
        k = int(np.nonzero(cat.index == ep["row"])[0][0])
        units, slip = cat.scenario_slip(k)
        basis = faults.load_basis(a.basis)
        srcs = basis.sources
        sources = [srcs[int(u)] for u in units]
        slips = [float(s) for s in slip]
        hypo = ep["hypo"]
        # the hypocentre's unit: the row's unit nearest the hypocentre (3-D, km)
        dist = [math.hypot(faults.gc_km(hypo[0], hypo[1], s.lat, s.lon), hypo[2] - s.depth_km) for s in sources]
        hu = int(units[int(np.argmin(dist))])
        onsets, rise, kin = None, 0.0, None
        if a.kinematic:
            params = json.loads((ROOT / "data" / "v2" / "prior" / "kuril_kamchatka_kinematic.json").read_text())
            m0 = prior.mw_to_m0(float(cat.mw[k]))
            kin = kinematic.draw(params, PILOT_SEED, a.index, m0)
            scen = {"units": units, "slip_m": slip, "hypo_unit": hu, "hypo_lat": hypo[0], "hypo_lon": hypo[1],
                    "hypo_depth_km": hypo[2]}
            onsets = kinematic.unit_onsets_s(basis, scen, kin)
            rise = kin.rise_s
        case.update({"kind": "episode", **ep, "catalogue": Path(a.catalogue).name, "basis": a.basis,
                     "n_units": len(units), "hypo_unit": hu, "units": [int(u) for u in units],
                     "slip_m": [float(s) for s in slip],
                     "kinematics": None if kin is None else {**kin.to_json(), "seed": PILOT_SEED,
                                                              "onset_max_s": float(np.max(onsets))}})
    t0 = time.time()
    dt = tier2.slip_dtopo(sources, slips, cfg, onsets, rise)
    dtopo = d / "dtopo.tt3"
    tier2.write_dtopo_tt3(dtopo, dt)
    np.savez_compressed(d / "dtopo.npz", **dt)
    lats = [s.lat for s in sources]
    lons = [s.lon % 360.0 for s in sources]
    m = cfg.source_margin_deg
    c = max(0.2, math.cos(math.radians(max(abs(min(lats)), abs(max(lats))))))
    src_box = (min(lons) - m / c, max(lons) + m / c, min(lats) - m, max(lats) + m)
    t_src_end = float(dt["t"][-1])
    recs = write_rundata(d / "_output", cfg, dtopo, src_box, t_src_end)
    case.update({"dtopo": {"shape": list(dt["dz"].shape), "t_end_s": t_src_end, "max_up_m": float(dt["dz"][-1].max()),
                           "max_down_m": float(dt["dz"][-1].min()), "build_s": round(time.time() - t0, 1)},
                 "source_box": list(src_box), "receivers": recs})
    tier2.dump(d / "case.json", case)
    print(a.name, "dtopo", dt["dz"].shape, "t_end", t_src_end, "max", case["dtopo"]["max_up_m"])


# ------------------------------------------------------------------ run

def cmd_run(a) -> None:
    d = PILOT / a.name
    out = d / "_output"
    case = json.loads((d / "case.json").read_text())
    bouss = case["config"]["bouss"]
    exe = Path(os.environ["T2_EXE_BOUSS" if bouss else "T2_EXE"])
    tree = os.environ["T2_TREE_BOUSS" if bouss else "T2_TREE"]           # the Clawpack tree the exe was built from
    topo_sha = tier2.check_geoclaw_tree(tree)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_STACKSIZE="64M")
    cmd = [str(exe)]
    if bouss:
        env["BOUSS_MPI_PROCS"] = str(a.mpi)
        cmd = [os.environ.get("CLAW_MPIEXEC", "mpiexec"), "-n", str(a.mpi), str(exe)]
    t0 = time.time()
    with open(d / "run.log", "w") as log:
        p = subprocess.run(cmd, check=False, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    rec = tier2.CostRecord(case=a.name, mw=float(case["mw"]), threads=a.threads * (a.mpi if bouss else 1),
                           wall_s=wall, cpu_s=ru.ru_utime + ru.ru_stime, max_rss_mb=ru.ru_maxrss / 1024.0,
                           sim_hours=case["config"]["hours"],
                           notes={"returncode": p.returncode, "bouss": bouss, "omp_threads": a.threads,
                                  "exe_sha256": sha256(exe), "topo_module_sha256": topo_sha,
                                  "mpi": a.mpi if bouss else 0, "host_cpus": os.cpu_count(),
                                  "timing": tier2.parse_timing((d / "run.log").read_text(errors="replace"))})
    tier2.dump(d / "cost.json", rec.to_json())
    print(json.dumps(rec.to_json()))
    if p.returncode != 0:
        raise SystemExit(f"xgeoclaw returned {p.returncode}; see {d / 'run.log'}")


# ------------------------------------------------------------------ collect

def cmd_collect(a) -> None:
    d = PILOT / a.name
    case = json.loads((d / "case.json").read_text())
    hours = case["config"]["hours"]
    t_min = 60.0 * np.arange(round(hours * 60) + 1)
    t15 = 15.0 * np.arange(round(hours * 240) + 1)
    recs = case["receivers"]
    eta = np.full((len(recs), t_min.size), np.nan)
    lev = np.zeros((len(recs), 5), np.int64)
    dry = np.zeros(len(recs), np.int64)
    darts = [i for i, r in enumerate(recs) if r["kind"] == "dart"]
    eta15 = np.full((len(darts), t15.size), np.nan)
    for i, r in enumerate(recs):
        p = d / "_output" / f"gauge{r['gauge']:05d}.txt"
        if not p.exists():
            continue
        lv, t, h, e = tier2.read_gauge_txt(p)
        # a tide gauge read on a coarse dry cell (before its region refines, |eta| < the wave tolerance there) is at
        # rest: sea level 0, not the cell's land elevation
        e = np.where(h > case["config"]["dry_tol_m"], e, 0.0)
        eta[i] = tier2.resample(t, e, t_min)
        for k in range(1, 6):
            lev[i, k - 1] = int(np.sum(lv == k))
        if r["kind"] == "dart":
            eta15[darts.index(i)] = tier2.resample(t, e, t15)
        dry[i] = int(np.sum(h <= case["config"]["dry_tol_m"]))
    ids = np.array([r["id"] for r in recs])
    np.savez_compressed(d / "series.npz", t_s=t_min, eta=eta, ids=ids, levels=lev, dry=dry, t15_s=t15,
                        eta15=eta15, ids15=ids[darts])
    print(a.name, "collected", len(recs), "receivers;", int(np.isfinite(eta[:, -1]).sum()), "finite at the end")


# ------------------------------------------------------------------ compare

def _dz_at(case_dir: Path, lat: float, lon: float, t: np.ndarray) -> np.ndarray:
    dt = np.load(case_dir / "dtopo.npz")
    lo, la, tt, dz = dt["lon"], dt["lat"], dt["t"], dt["dz"]
    lon = lon % 360.0
    if not (lo[0] <= lon <= lo[-1] and la[0] <= lat <= la[-1]):
        return np.zeros_like(t)
    i = int(np.argmin(np.abs(lo - lon)))
    j = int(np.argmin(np.abs(la - lat)))
    return np.interp(t, tt, dz[:, j, i].astype(np.float64))


def linear_series(case: dict, store_path: str | None, recs: list[dict]) -> dict:
    """The Tier-1 linear series of the case's source at every receiver (60-s samples from the origin), instantaneous
    and, when the case is timed, kinematic: {"inst": (n_rec, n_t), "kin": ... or None}."""
    from tsunamisim_v2 import greens
    store = greens.GreensStore(store_path)
    out = {}
    basis = faults.load_basis(case["basis"])
    units, slip = np.array(case["units"]), np.array(case["slip_m"])
    for flavour in ("inst", "kin"):
        if flavour == "kin" and not case.get("kinematics"):
            out["kin"] = None
            continue
        kin = None
        if flavour == "kin":
            kk = case["kinematics"]
            kin = kinematic.Kinematics(kk["v_r_km_s"], kk["v_shallow_km_s"], kk["rise_s"], kk["z_shallow_km"])
        scen = {"units": units, "slip_m": slip, "hypo_unit": case["hypo_unit"], "hypo_lat": case["hypo"][0],
                "hypo_lon": case["hypo"][1], "hypo_depth_km": case["hypo"][2]}
        X = np.full((len(recs), store.t_s.size), np.nan)
        for kind in ("dart", "gauge", "zone"):
            rows = [store.index(kind, r["id"]) for r in recs if r["kind"] == kind]
            pos = [i for i, r in enumerate(recs) if r["kind"] == kind]
            if rows:
                # a DART's bottom pressure rides the seafloor: its dynamic part (as Tier 1 builds DART records)
                X[pos] = kinematic.station_series(store, basis, scen, kind, rows, kin, dynamic=(kind == "dart"))
        out[flavour] = X
    out["t_s"] = store.t_s
    return out


def cmd_compare(a) -> None:
    d = PILOT / a.name
    case = json.loads((d / "case.json").read_text())
    ser = np.load(d / "series.npz")
    recs = case["receivers"]
    if case["kind"] == "ffm":
        lin = np.load(d / "linear.npz")
        L = {"inst": lin["series"], "kin": None, "t_s": lin["t_s"]}
    else:
        L = linear_series(case, a.store, recs)
    t = ser["t_s"]
    n = min(t.size, L["t_s"].size)
    nl = ser["eta"][:, :n]
    dt = float(t[1] - t[0])
    full_h = 24.0
    res = {"name": a.name, "mw": case["mw"], "per_receiver": [], "horizon_h": full_h}
    ends = []
    for i, r in enumerate(recs):
        fin = np.nonzero(np.isfinite(nl[i]))[0]
        end_s = float(t[fin[-1]]) if fin.size else 0.0
        ends.append(end_s)
        hz = min(full_h * 3600.0, end_s)
        x_nl = nl[i].copy()
        x_li = L["inst"][i, :n].copy()
        x_lk = None if L["kin"] is None else L["kin"][i, :n].copy()
        dz = _dz_at(d, r["lat"], r["lon"], t[:n])
        if r["kind"] == "dart":           # a bottom-pressure sensor rides the seafloor: the dynamic part
            x_nl = x_nl - dz
            if case["kind"] == "ffm":
                x_li = x_li - x_li[0]
        # a run still going (or stopped early): a receiver counts only if the linear series' 24-h peak falls
        # within the nonlinear record, and both are compared up to the record's end
        k24 = round(full_h * 3600.0 / dt) + 1
        k_pk = int(np.argmax(np.abs(np.nan_to_num(x_li[:k24]))))
        within = bool(t[min(k_pk, n - 1)] <= hz)
        row = {"id": r["id"], "kind": r["kind"], "fine": r.get("fine"), "dz_final_m": float(dz[-1]),
               "record_end_h": end_s / 3600.0, "within_record": within,
               "nl_vs_lin_inst": tier2.pair_metrics(x_li, x_nl, dt_s=dt, horizon_s=hz)}
        if x_lk is not None:
            row["nl_vs_lin_kin"] = tier2.pair_metrics(x_lk, x_nl, dt_s=dt, horizon_s=hz)
            row["lin_kin_vs_lin_inst"] = tier2.pair_metrics(x_li, x_lk, dt_s=dt, horizon_s=hz)
        res["per_receiver"].append(row)
    res["record_end_h_min"] = min(ends) / 3600.0 if ends else 0.0
    res["partial"] = res["record_end_h_min"] < full_h
    for kind in sorted({r["kind"] for r in recs}):
        rows = [r["nl_vs_lin_inst"] for r in res["per_receiver"] if r["kind"] == kind and r["within_record"]]
        res[f"{kind}_n_beyond_record"] = sum(1 for r in res["per_receiver"]
                                             if r["kind"] == kind and not r["within_record"])
        res[f"{kind}_peak_ratio"] = tier2.summarise_ratios(rows, "ratio")
        res[f"{kind}_first_wave_ratio"] = tier2.summarise_ratios(rows, "first_wave_ratio")
        sh = [r["arrival_shift_min"] for r in rows if r.get("arrival_shift_min") is not None]
        res[f"{kind}_arrival_shift_min"] = {"n": len(sh), "median": float(np.median(sh)) if sh else None,
                                           "p10": float(np.percentile(sh, 10)) if sh else None,
                                           "p90": float(np.percentile(sh, 90)) if sh else None}
        if L["kin"] is not None:
            rk = [r["nl_vs_lin_kin"] for r in res["per_receiver"] if r["kind"] == kind and r["within_record"]]
            res[f"{kind}_peak_ratio_vs_kin"] = tier2.summarise_ratios(rk, "ratio")
    tier2.dump(d / "compare.json", res)
    print(a.name, json.dumps({k: v for k, v in res.items() if k.endswith(("ratio", "_min"))}))


def cmd_linear(a) -> None:
    """For an FFM case: the 4' linear solver (Tier 1's, v2-linear-0.2) on the same Okada source, sampled at the
    store's receivers, so the FFM case pairs like an episode."""
    from tsunamisim_v2 import greens, hindcast
    d = PILOT / a.name
    case = json.loads((d / "case.json").read_text())
    pins = json.loads((ROOT / a.ffm_pins).read_text())
    rec = next(e for e in pins if e["event_id"] == case["event_id"])
    fsp = next(f for f in rec["files"] if f["name"] == "complete_inversion.fsp")
    subs = ffm.read_fsp(ROOT / fsp["path"])
    grid = load_grid(GRID)
    cfg = hindcast.HindcastConfig(threads=a.threads)
    model = hindcast.make_model(cfg, grid)
    eta0 = hindcast.initial_condition(subs, grid, cfg)
    t, X, info = greens.run_source(model, eta0, receivers(), case["config"]["hours"])
    np.savez_compressed(d / "linear.npz", t_s=t, series=X, ids=np.array([r["id"] for r in receivers()]))
    print(a.name, "linear", X.shape, info)


# ------------------------------------------------------------------ report

def cmd_report(a) -> None:
    rows = []
    for d in sorted(PILOT.iterdir()):
        if not (d / "cost.json").exists():
            continue
        c = json.loads((d / "cost.json").read_text())
        cmp_ = json.loads((d / "compare.json").read_text()) if (d / "compare.json").exists() else {}
        case = json.loads((d / "case.json").read_text())
        if "timing" not in c.get("notes", {}) and (d / "run.log").exists():
            c.setdefault("notes", {})["timing"] = tier2.parse_timing((d / "run.log").read_text(errors="replace"))
        patched = c.get("notes", {}).get("topo_module_sha256") == tier2.GEOCLAW_PATCH["sha256_patched"]
        rows.append({"case": d.name, "kind": case["kind"], "mw": case["mw"], "bouss": case["config"]["bouss"],
                     "kinematic": bool(case.get("kinematics")), "cost": c,
                     "geoclaw_build": "5.14.0+topo0save" if patched else "5.14.0 stock (uplift misapplied)",
                     **{k: v for k, v in cmp_.items() if k != "per_receiver"}})
    out = {"version": tier2.TIER2_VERSION, "cases": rows}
    for key, want in (("projection_swe", "5.14.0+topo0save"), ("projection_swe_stock_build", "5.14.0 stock")):
        eps = [(r["mw"], r["cost"]["core_h"]) for r in rows
               if r["kind"] == "episode" and not r["bouss"] and not r["kinematic"] and r["case"].endswith("_swe")
               and r["geoclaw_build"].startswith(want) and r["cost"].get("notes", {}).get("returncode") == 0]
        if a.episodes and len(eps) >= 2:
            mws = np.array([float(e["mw"]) for e in json.loads(Path(a.episodes).read_text())["episodes"]])
            out[key] = {**tier2.project_cost(eps, mws, n_episodes=mws.size), "from": sorted(eps)}
    tier2.dump(PILOT / "report.json", out)
    print(json.dumps(out.get("projection_swe"), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("topo")
    p.add_argument("--min-depth", type=float, default=tier2.RunConfig.min_gauge_depth_m)
    p = sub.add_parser("case")
    p.add_argument("--name", required=True)
    p.add_argument("--episodes")
    p.add_argument("--index", type=int)
    p.add_argument("--catalogue")
    p.add_argument("--basis", default="kuril_kamchatka_r14")
    p.add_argument("--ffm")
    p.add_argument("--ffm-pins", default="data/v2/m1/prospective/ffm_sources.json")
    p.add_argument("--kinematic", action="store_true")
    p.add_argument("--bouss", action="store_true")
    p.add_argument("--hours", type=float, default=36.0)
    p.add_argument("--max-levels", type=int, default=4)
    p.add_argument("--wave-tol", type=float, default=0.001)
    p.add_argument("--domain-minlevel", type=int, default=1)
    p.add_argument("--zone-read", choices=("cell", "point"), default="cell")
    p.add_argument("--ratios", default="", help="refinement ratios, e.g. 10 for a 2' level 2 (default 5,4,4)")
    p = sub.add_parser("run")
    p.add_argument("--name", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--mpi", type=int, default=1)
    p = sub.add_parser("collect")
    p.add_argument("--name", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--name", required=True)
    p.add_argument("--store")
    p = sub.add_parser("linear")
    p.add_argument("--name", required=True)
    p.add_argument("--ffm-pins", default="data/v2/m1/prospective/ffm_sources.json")
    p.add_argument("--threads", type=int, default=8)
    p = sub.add_parser("report")
    p.add_argument("--episodes")
    p = sub.add_parser("episodes")
    p.add_argument("--manifest", required=True)
    p.add_argument("--season", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"topo": cmd_topo, "case": cmd_case, "run": cmd_run, "collect": cmd_collect, "compare": cmd_compare,
     "linear": cmd_linear, "report": cmd_report, "episodes": cmd_episodes}[a.cmd](a)


if __name__ == "__main__":
    main()
