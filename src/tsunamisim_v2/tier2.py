"""Tier 2 (V2 M4): nonlinear truth with GeoClaw, and its pairing with the Tier-1 linear store (docs/v2/tier2.md).

A Tier-2 episode keeps the Tier-1 source (a catalogue row: slip on the zone's unit sources, Okada on Slab2) and
replaces the linear 4' propagation by a nonlinear GeoClaw run (Clawpack 5.14.0, BSD-3-Clause) with adaptive refinement
down to 15" around every tide gauge, Coriolis, Manning friction, wetting and drying, the seafloor moving on land and
sea, and optionally the rupture's timing (``kinematic.py``) and SGN Boussinesq dispersion (GeoClaw's ``bouss``
solver, which needs PETSc). This module holds the numpy-only parts, so they can be tested without Clawpack:

- the source as a GeoClaw dtopo (``slip_dtopo``, ``write_dtopo_tt3``): the same Okada vertical displacement the
  Tier-1 store uses (``ffm.deformation``, no horizontal term, no Kajiura filter), on a lon/lat lattice, as cumulative
  frames when the rupture is timed;
- topography files (``write_topo_tt3``, ``base_topo``): the 4' grid that Tier 1 runs on, as GeoClaw node values,
  plus 15" ETOPO 2022 patches around the gauges;
- gauge placement on the fine patches (``place_fine``): the nearest ocean-connected node at least ``min_depth`` deep;
- reading GeoClaw's gauge files (``read_gauge_txt``) and resampling them on the minute lattice (``resample``);
- the pairing metrics against the linear store (``pair_metrics``).

The run data files themselves are written by ``scripts/v2_tier2_pilot.py`` with Clawpack's own ``ClawRunData``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from . import faults, ffm

TIER2_VERSION = "v2-tier2-pilot-1"
GEOCLAW = {"name": "Clawpack (GeoClaw)", "version": "5.15.0",
           "url": "https://github.com/clawpack/clawpack/releases/download/v5.15.0/clawpack-v5.15.0.tar.gz",
           "sha256": "2e5badab02406921c08b669ee66c3e2a8ee4ccbc41c556c9cea4b0d5e3ce1ba0", "size": 10675290,
           "licence": "BSD-3-Clause"}
# The pilot (2026-12-24) ran 5.14.0 with our two-line fix. GeoClaw 5.14.0's topo_module.f90 marks which topo files the
# moving seafloor updates (topo0save) by comparing each file with the last *original* topo file instead of the dtopo's
# own topo entries (the loop's bounds were not moved when 5.14.0 changed the order of the topo ranking). With a single
# topo file the uplift is applied in full; with our 62 gauge patches the cell bathymetry moved by 40% of the uplift,
# displaced ~0.5 deg (measured: 36-s run of m2r2 episode 4). Upstream made the same fix in GeoClaw PR #742, released
# in Clawpack 5.15.0 (2026-12-13), which Tier 2 now uses (decision T2-6 B, 2026-12-24).
GEOCLAW_514 = {"name": "Clawpack (GeoClaw)", "version": "5.14.0",
               "url": "https://github.com/clawpack/clawpack/releases/download/v5.14.0/clawpack-v5.14.0.tar.gz",
               "sha256": "ecf9297ca3e483c466fd8ade93192d3c08dec4c30dc1069f501f62c6c4eecb8e", "licence": "BSD-3-Clause"}
GEOCLAW_PATCH = {"file": "geoclaw/src/2d/shallow/topo_module.f90",
                 "sha256_upstream": "09e953173c8f4c846a04506b854502106005bc3b1b39231f7eeef066bba16847",
                 "sha256_patched": "926a6f22001b321486f45555f74fa6c57de60c1973dd14e97a5b8b2757e1e5a1",
                 "patch": "data/v2/tier2/geoclaw-5.14.0-topo0save.patch", "licence": "BSD-3-Clause (as GeoClaw)"}
# topo_module.f90 of the builds a run may use, by SHA-256: 5.15.0 as released (the fix upstream), and the pilot's
# patched 5.14.0 (kept so its runs stay reproducible).
GEOCLAW_BUILDS = {"d2e679771c86eba19b3204aa3ea2ea3049b1f25ede7d278444044c2381b7114f": "5.15.0",
                  GEOCLAW_PATCH["sha256_patched"]: "5.14.0+topo0save"}
# AMRClaw keeps its storage's free blocks in a list of fixed length (``lfdim`` in amr_module.f90, 5000 in 5.15.0).
# Large sources overflow it late in a run ("free list full with 5000 items"), and AMRClaw then STOPs with exit status
# 0 (6 of 9 bank runs at Mw >= 8, 2026-12-25). The bank builds with a longer list: an array length, no change to the
# numerics (checked: the rerun of a stopped run is bit-identical up to where the old build stopped).
AMR_LFDIM = 200000
AMR_LFDIM_PATCH = {"file": "amrclaw/src/2d/amr_module.f90", "lfdim_upstream": 5000, "lfdim": AMR_LFDIM,
                   "sha256_upstream": "01e7dc8e84892c6ed2df7d28554b76b8bf921f547ad3f744c09327ab6e8780ce",
                   "sha256_patched": "bb59eafbaddbbc40c32534a120dd8bd97966ae928e6812de28f4156e8505f41c",
                   "patch": "data/v2/tier2/amrclaw-5.15.0-lfdim.patch", "licence": "BSD-3-Clause (as AMRClaw)"}
PETSC = {"name": "PETSc", "version": "3.24.6",
         "url": "https://web.cels.anl.gov/projects/petsc/download/release-snapshots/petsc-3.24.6.tar.gz",
         "sha256": "d6ad14652996b0e0d3da51068eec902118057f275de867e8cf258ffd64d90a7d", "licence": "BSD-2-Clause",
         "use": "linear solves of GeoClaw's SGN Boussinesq solver (separate library)"}
# Clawpack 5.15.0's Python data writer (geoclaw/data.py, the topography list) imports xarray, and xarray pandas: the
# box venv's added packages (PyPI wheels as installed 2026-12-25; numpy, netCDF4 and scipy were already there).
GEOCLAW_PY_DEPS = (
    {"name": "xarray", "version": "2026.12.0", "wheel": "xarray-2026.12.0-py3-none-any.whl",
     "sha256": "3fd23e27b7eb5d61d49db8fd6aa533338b97432984969ca39df2c2af9f18e78d", "licence": "Apache-2.0"},
    {"name": "pandas", "version": "3.1.2",
     "wheel": "pandas-3.1.2-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
     "sha256": "fd9db4e343bdea7949c1daa8c532839ebf3ab00176b435b51cd8528af1e3d045", "licence": "BSD-3-Clause"},
    {"name": "python-dateutil", "version": "4.0.0", "wheel": "python_dateutil-4.0.0-py3-none-any.whl",
     "sha256": "a5e246f79eb80475e691bf93862cead98decd8a498cf53ba0516fcdc0f50dc1c", "licence": "BSD-3-Clause"},
    {"name": "tzdata", "version": "2026.6", "wheel": "tzdata-2026.6-py2.py3-none-any.whl",
     "sha256": "0a10eec6e13ef16b627fabed9a5f2ba61a62b1c67f327305f4e7e412a70b4aec", "licence": "Apache-2.0"},
)
KM_PER_DEG = math.pi * 6371.0 / 180.0


@dataclass(frozen=True)
class RunConfig:
    """One Tier-2 run's physics and refinement. Levels: 20' -> 4' -> 1' -> 15" (ratios 5, 4, 4)."""
    hours: float = 36.0                       # as the Tier-1 store (far zones' truth windows end near 34 h)
    lon_w: float = 110.0                      # the Tier-1 grid's extent (cell faces)
    lon_e: float = 295.0
    lat_s: float = -62.0
    lat_n: float = 65.0
    level1_arcmin: float = 20.0
    ratios: tuple = (5, 4, 4)
    wave_tol_m: float = 0.001                 # refine where |eta| exceeds this (and a flag region allows it)
    source_margin_deg: float = 1.0            # level 2 forced over the rupture's units +- this, until rupture end + 10 min
    gauge_l3_half_deg: float = 0.75           # 1' allowed within this box around each tide gauge
    gauge_l4_half_deg: float = 0.15           # 15" allowed within this box
    gauge_dt_s: float = 10.0                  # GeoClaw gauge min_time_increment
    min_gauge_depth_m: float = 5.0            # a tide gauge is read at the nearest ocean node at least this deep
    manning: float = 0.025
    speed_factor: float = 0.985               # as Tier 1: g -> g sf^2 (Watada et al. 2014's slowing, applied everywhere)
    g: float = 9.81
    earth_radius_m: float = 6371000.0         # as Tier 1 (GeoClaw's default is 6367.5 km)
    coriolis: bool = True
    dry_tol_m: float = 1e-3
    cfl: float = 0.75                         # GeoClaw's cfl_desired (cfl_max 1.0)
    max1d: int = 60                           # AMRClaw's largest grid patch, cells per side
    checkpt_times: tuple = ()                 # simulated seconds at which to write a restart checkpoint
    bouss: bool = False                       # SGN (Bonneton et al. 2011 form, alpha 1.153) where deeper than min depth
    bouss_alpha: float = 1.153
    bouss_min_depth_m: float = 10.0
    bouss_max_level: int = 2
    dtopo_arcmin: float = 2.0
    dtopo_margin_deg: float = 3.0             # Tier 1 computes the uplift within 3 deg of the source
    frame_dt_s: float = 10.0                  # dtopo frame spacing for a timed rupture
    max_levels: int = 4
    domain_minlevel: int = 1                  # 2: level 2 (Tier 1's 4') forced over the whole ocean, all the time
    zone_read: str = "fine"                   # zone points: "fine" = like a tide gauge (decision T2-7 B): every zone
                                              # point is its zone's first tide gauge's position, so it reads at that
                                              # gauge's 15" node; "cell" = the Tier-1 store's 4' cell; "point" = the
                                              # zone's own position (often land at 4')
    unscored_max_level: int = 4               # tide gauges no zone scores (observed only): 4 = refined like the
                                              # scored ones; 3 = 1' at most, read at their 1' node (a bank saving)
    unscored_l3_half_deg: float = 0.75        # their 1' box half-width when unscored_max_level is 3

    def level_arcsec(self) -> list[float]:
        out = [self.level1_arcmin * 60.0]
        for r in self.ratios[: self.max_levels - 1]:
            out.append(out[-1] / r)
        return out

    def to_json(self) -> dict:
        d = asdict(self)
        d["ratios"] = list(self.ratios)
        d["checkpt_times"] = list(self.checkpt_times)
        d["level_arcsec"] = self.level_arcsec()
        return d

    @classmethod
    def from_json(cls, d: dict) -> RunConfig:
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in names}
        for k in ("ratios", "checkpt_times"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return cls(**kw)


# ------------------------------------------------------------------ source as dtopo

def _lattice(lo: float, hi: float, d: float) -> np.ndarray:
    """Nodes k*d covering [lo, hi] (whole multiples of d, so every dtopo shares one lattice)."""
    k0, k1 = math.floor(lo / d), math.ceil(hi / d)
    return d * np.arange(k0, k1 + 1, dtype=np.float64)


def unit_box_deg(lat: float, lon: float, margin: float) -> tuple[float, float, float, float]:
    cosm = max(0.2, math.cos(math.radians(min(abs(lat) + margin, 89.0))))
    return lat - margin, lat + margin, lon - margin / cosm, lon + margin / cosm


def slope_on_nodes(grid, lat_nodes: np.ndarray, lon_nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dh/dx, dh/dy) of the water depth h = max(-z, 0) of ``grid`` (a ``swe.Grid``), as Tier 1's horizontal term
    takes them (``hindcast.box_uplift``: numpy's centred differences on the grid's cells, metres), interpolated
    bilinearly to the nodes lat_nodes x lon_nodes. Shapes (n_lat, n_lon)."""
    R = 6371000.0
    glat = grid.lats()
    glon = grid.lons()
    lon_n = glon[0] + (np.asarray(lon_nodes) - glon[0]) % 360.0
    j0 = max(int(np.searchsorted(glat, float(np.min(lat_nodes)))) - 2, 0)
    j1 = min(int(np.searchsorted(glat, float(np.max(lat_nodes)))) + 2, glat.size)
    i0 = max(int(np.searchsorted(glon, float(np.min(lon_n)))) - 2, 0)
    i1 = min(int(np.searchsorted(glon, float(np.max(lon_n)))) + 2, glon.size)
    h = np.maximum(-grid.z[j0:j1, i0:i1], 0.0)
    la = glat[j0:j1]
    dy = R * math.radians(grid.d)
    dx = R * np.cos(np.radians(la))[:, None] * math.radians(grid.d)
    gy, gx = np.gradient(h, axis=0) / dy, np.gradient(h, axis=1) / dx

    def interp(f):
        fy = (np.asarray(lat_nodes) - la[0]) / grid.d
        fx = (lon_n - glon[i0]) / grid.d
        jj = np.clip(np.floor(fy).astype(int), 0, la.size - 2)
        ii = np.clip(np.floor(fx).astype(int), 0, i1 - i0 - 2)
        ty, tx = (fy - jj)[:, None], (fx - ii)[None, :]
        J, I = jj[:, None], ii[None, :]
        return ((1 - ty) * (1 - tx) * f[J, I] + (1 - ty) * tx * f[J, I + 1] + ty * (1 - tx) * f[J + 1, I]
                + ty * tx * f[J + 1, I + 1])

    return interp(gx), interp(gy)


def slip_dtopo(sources: list, slips, cfg: RunConfig, onsets_s=None, rise_s: float = 0.0,
               horizontal_grid=None) -> dict:
    """Seafloor deformation of slip ``slips`` (m) on ``sources`` (``faults.UnitSource`` or ``ffm.Subfault``) as
    GeoClaw dtopo frames: {"lon", "lat", "t", "dz" (n_t, n_lat, n_lon) float32}.

    Each source's Okada vertical field is computed on its own box (the source +- ``dtopo_margin_deg``) of one global
    lattice of ``dtopo_arcmin`` spacing, as Tier 1 does on its 4' cells, and summed. Instantaneous (``onsets_s`` None):
    two frames, t = 0 (zero) and t = 1 s (the full field). Timed: frames every ``frame_dt_s`` from 0 to the last
    source's onset + rise, source j's field ramping linearly from its onset over ``rise_s`` (a boxcar slip rate).

    ``horizontal_grid`` (a ``swe.Grid``; instantaneous only): add the horizontal-motion term of Tanioka & Satake
    (1996), u_e dh/dx + u_n dh/dy, as Tier 1 adds it (``hindcast.box_uplift``), with the Okada horizontal
    displacements on this lattice and the depth slopes of that grid (:func:`slope_on_nodes`). Only for published
    sources whose authors used it (V2's rule (ii)); the bank's sources stay vertical-only."""
    if horizontal_grid is not None and onsets_s is not None:
        raise ValueError("the horizontal term is implemented for instantaneous sources only")
    d = cfg.dtopo_arcmin / 60.0
    subs = []
    for s, sl in zip(sources, slips):
        if isinstance(s, faults.UnitSource):
            subs.append(faults.subfaults([s], [float(sl)])[0])
        else:
            subs.append(ffm.Subfault(**{**asdict(s), "slip_m": float(sl)}))
    lons = np.array([x.lon % 360.0 for x in subs])
    lats = np.array([x.lat for x in subs])
    boxes = [unit_box_deg(la, lo, cfg.dtopo_margin_deg) for la, lo in zip(lats, lons)]
    lat_all = _lattice(min(b[0] for b in boxes), max(b[1] for b in boxes), d)
    lon_all = _lattice(min(b[2] for b in boxes), max(b[3] for b in boxes), d)
    if onsets_s is None:
        t = np.array([0.0, 1.0])
        ramp = np.ones((len(subs), 2))
        ramp[:, 0] = 0.0
    else:
        on = np.asarray(onsets_s, dtype=np.float64)
        t_end = float(on.max()) + float(rise_s)
        n_t = max(2, math.ceil(t_end / cfg.frame_dt_s) + 2)
        t = cfg.frame_dt_s * np.arange(n_t)
        if rise_s > 0:
            ramp = np.clip((t[None, :] - on[:, None]) / rise_s, 0.0, 1.0)
        else:
            ramp = (t[None, :] >= on[:, None]).astype(np.float64)
        ramp[:, 0] = 0.0
    dz = np.zeros((t.size, lat_all.size, lon_all.size), dtype=np.float64)
    if horizontal_grid is not None:
        ue_all = np.zeros((lat_all.size, lon_all.size))
        un_all = np.zeros((lat_all.size, lon_all.size))
    for k, (sf, b) in enumerate(zip(subs, boxes)):
        if sf.slip_m == 0.0:
            continue
        j0 = int(np.searchsorted(lat_all, b[0] - 1e-9))
        j1 = int(np.searchsorted(lat_all, b[1] + 1e-9))
        i0 = int(np.searchsorted(lon_all, b[2] - 1e-9))
        i1 = int(np.searchsorted(lon_all, b[3] + 1e-9))
        la = lat_all[j0:j1][:, None] * np.ones((1, i1 - i0))
        lo = np.ones((j1 - j0, 1)) * lon_all[i0:i1][None, :]
        ue, un, uz = ffm.deformation([sf], la, lo)     # okada.local_en wraps longitudes to the nearest branch
        for n in np.nonzero(ramp[k] > 0)[0]:
            dz[n, j0:j1, i0:i1] += ramp[k, n] * uz
        if horizontal_grid is not None:
            ue_all[j0:j1, i0:i1] += ue
            un_all[j0:j1, i0:i1] += un
    if horizontal_grid is not None:
        gx, gy = slope_on_nodes(horizontal_grid, lat_all, lon_all)
        dz[-1] += ue_all * gx + un_all * gy
    return {"lon": lon_all, "lat": lat_all, "t": t, "dz": dz.astype(np.float32)}


def write_dtopo_tt3(path: str | Path, dt: dict) -> None:
    """GeoClaw dtopo type 3: header (mx, my, mt, xlower, ylower, t0, dx, dy, dt), then each frame's rows from north
    to south. Node-registered (xlower/ylower are the first nodes)."""
    lon, lat, t, dz = dt["lon"], dt["lat"], dt["t"], dt["dz"]
    dx = float(lon[1] - lon[0]) if lon.size > 1 else 1.0
    dy = float(lat[1] - lat[0]) if lat.size > 1 else 1.0
    dtt = float(t[1] - t[0]) if t.size > 1 else 1.0
    with open(path, "w") as f:
        f.write(f"{lon.size:d}  mx\n{lat.size:d}  my\n{t.size:d}  mt\n")
        f.write(f"{lon[0]:.12f}  xlower\n{lat[0]:.12f}  ylower\n{t[0]:.6f}  t0\n")
        f.write(f"{dx:.12f}  dx\n{dy:.12f}  dy\n{dtt:.6f}  dt\n")
        for n in range(t.size):
            np.savetxt(f, dz[n, ::-1, :], fmt="%.5e")


# ------------------------------------------------------------------ topography

def write_topo_tt3(path: str | Path, lon: np.ndarray, lat: np.ndarray, z: np.ndarray, fmt: str = "%.2f") -> None:
    """GeoClaw topo type 3, node-registered ('xlower', no half-cell shift): z[j, i] at (lat[j], lon[i]), rows written
    north to south."""
    d = float(lon[1] - lon[0])
    if abs(float(lat[1] - lat[0]) - d) > 1e-9 * max(1.0, d):
        raise ValueError("topo type 3 needs equal spacing in lon and lat")
    with open(path, "w") as f:
        f.write(f"{lon.size:d}  ncols\n{lat.size:d}  nrows\n{lon[0]:.12f}  xlower\n{lat[0]:.12f}  ylower\n")
        f.write(f"{d:.12f}  cellsize\n-99999  nodata_value\n")
        np.savetxt(f, np.asarray(z)[::-1, :], fmt=fmt)


def base_topo(grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Tier-1 grid (cell means at its cell centres) as GeoClaw nodes, padded by one replicated row and column on
    every side so the nodes cover the cell-face domain."""
    z = np.pad(np.asarray(grid.z, dtype=np.float64), 1, mode="edge")
    lon = grid.lon0 + grid.d * np.arange(-1, grid.nx + 1)
    lat = grid.lat0 + grid.d * np.arange(-1, grid.ny + 1)
    return lon, lat, z


def ocean_connected(z: np.ndarray, wet_below: float = 0.0) -> np.ndarray:
    """Nodes with z < wet_below that connect, through 4-neighbours, to the patch's deepest node."""
    wet = z < wet_below
    out = np.zeros_like(wet)
    j, i = np.unravel_index(int(np.argmin(z)), z.shape)
    if not wet[j, i]:
        return out
    stack = [(j, i)]
    out[j, i] = True
    ny, nx = z.shape
    while stack:
        a, b = stack.pop()
        for c, e in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
            if 0 <= c < ny and 0 <= e < nx and wet[c, e] and not out[c, e]:
                out[c, e] = True
                stack.append((c, e))
    return out


def place_fine(lon: np.ndarray, lat: np.ndarray, z: np.ndarray, glat: float, glon: float,
               min_depth_m: float) -> dict:
    """Where a tide gauge is read on a fine patch: the nearest node (great-circle) that is ocean-connected and at least
    ``min_depth_m`` deep. Returns its position, depth and offset from the gauge's own position."""
    ok = ocean_connected(z) & (z <= -min_depth_m)
    if not ok.any():
        return {"ok": False}
    jj, ii = np.nonzero(ok)
    la, lo = lat[jj], lon[ii]
    glon = glon % 360.0 if lon.max() > 180 else glon
    dkm = faults.gc_km(glat, glon, la, lo)
    k = int(np.argmin(dkm))
    return {"ok": True, "lat": float(la[k]), "lon": float(lo[k]), "depth_m": float(-z[jj[k], ii[k]]),
            "offset_km": float(dkm[k]), "own_node_z_m": float(z[int(np.argmin(np.abs(lat - glat))),
                                                                  int(np.argmin(np.abs(lon - glon)))])}


def read_topo_tt3(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A topo type 3 file as written by ``write_topo_tt3``: (lon, lat, z) with z[j, i] at (lat[j], lon[i]), lat
    ascending."""
    with open(path) as f:
        head = [f.readline().split()[0] for _ in range(6)]
        z = np.loadtxt(f, dtype=np.float64)
    nx, ny, x0, y0, d = int(head[0]), int(head[1]), float(head[2]), float(head[3]), float(head[4])
    z = np.asarray(z, np.float64).reshape(ny, nx)[::-1, :]
    return x0 + d * np.arange(nx), y0 + d * np.arange(ny), z


def coarsen_cells(lon: np.ndarray, lat: np.ndarray, z: np.ndarray, cell_deg: float, lon0: float,
                  lat0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean of the nodes inside each cell of the lattice lon0 + k cell_deg (and lat0 + m cell_deg) that the nodes
    cover completely: what a cell of that size sees of the patch (GeoClaw averages the topography over each cell).
    Returns the cell centres and the means."""
    d = float(lon[1] - lon[0])
    r = round(cell_deg / d)
    if abs(r * d - cell_deg) > 1e-6 * cell_deg:
        raise ValueError("the cell size is not a whole number of node spacings")
    k0 = math.ceil((lon[0] - d / 2 - lon0) / cell_deg - 1e-9)
    m0 = math.ceil((lat[0] - d / 2 - lat0) / cell_deg - 1e-9)
    i0 = int(np.rint((lon0 + k0 * cell_deg + d / 2 - lon[0]) / d))
    j0 = int(np.rint((lat0 + m0 * cell_deg + d / 2 - lat[0]) / d))
    nx, ny = (lon.size - i0) // r, (lat.size - j0) // r
    zz = z[j0: j0 + ny * r, i0: i0 + nx * r].reshape(ny, r, nx, r).mean(axis=(1, 3))
    lo = lon0 + (k0 + 0.5 + np.arange(nx)) * cell_deg
    la = lat0 + (m0 + 0.5 + np.arange(ny)) * cell_deg
    return lo, la, zz


# ------------------------------------------------------------------ gauges out

def read_gauge_txt(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GeoClaw ascii gauge file written with q_out_fields [0]: (level, t, h, eta), eta = h + B. Rows with another
    field count (a line still being written by a running solver) are dropped."""
    rows = [ln.split() for ln in Path(path).read_text(errors="replace").splitlines() if ln and not ln.startswith("#")]
    rows = [r for r in rows if len(r) == 4]
    try:
        a = np.array(rows, dtype=np.float64).reshape(-1, 4)
    except ValueError:
        a = np.array([r for r in rows if all(_is_float(x) for x in r)], dtype=np.float64).reshape(-1, 4)
    if a.size == 0:
        z = np.zeros(0)
        return np.zeros(0, int), z, z, z
    return a[:, 0].astype(int), a[:, 1], a[:, 2], a[:, -1]


def _is_float(x: str) -> bool:
    try:
        float(x)
    except ValueError:
        return False
    return True


def resample(t: np.ndarray, x: np.ndarray, t_out: np.ndarray, hold_s: float = 30.0) -> np.ndarray:
    """Linear interpolation on t_out; a time GeoClaw recorded twice (a regrid) keeps its last value. NaN outside the
    record, except that the last value holds for ``hold_s`` (the run's last step need not land on a gauge time)."""
    if t.size == 0:
        return np.full(t_out.shape, np.nan)
    keep = np.r_[t[1:] > t[:-1], True]
    t, x = t[keep], x[keep]
    y = np.interp(t_out, t, x)
    y[(t_out < t[0]) | (t_out > t[-1] + hold_s)] = np.nan
    return y


# ------------------------------------------------------------------ pairing with the linear store

def arrival_index(x: np.ndarray, frac: float = 0.05) -> int | None:
    """First sample with |x| >= frac max|x| (the discrepancy model's arrival, docs/v2/oracle.md)."""
    a = np.abs(np.nan_to_num(x))
    m = float(a.max()) if a.size else 0.0
    if m <= 0:
        return None
    return int(np.argmax(a >= frac * m))


def pair_metrics(lin: np.ndarray, nl: np.ndarray, dt_s: float = 60.0, t0_index: int = 0,
                 horizon_s: float = 24 * 3600.0, floor_m: float = 0.01) -> dict:
    """Peak and timing of the nonlinear series against the linear one at one receiver, over [origin, horizon]:
    peak |x| of each, their ratio, the arrival shift (min), the first-wave peak ratio (arrival to arrival + 40 min of
    the linear series) and the rms of the difference over the rms of the linear series."""
    n = t0_index + round(horizon_s / dt_s) + 1
    a, b = np.nan_to_num(lin[t0_index:n]), np.nan_to_num(nl[t0_index:n])
    pa, pb = float(np.max(np.abs(a))), float(np.max(np.abs(b)))
    out = {"peak_lin": pa, "peak_nl": pb, "ratio": (pb / pa) if pa >= floor_m else None}
    ka, kb = arrival_index(a), arrival_index(b)
    out["arrival_lin_min"] = None if ka is None else ka * dt_s / 60.0
    out["arrival_nl_min"] = None if kb is None else kb * dt_s / 60.0
    out["arrival_shift_min"] = None if (ka is None or kb is None or pa < floor_m) else (kb - ka) * dt_s / 60.0
    if ka is not None and pa >= floor_m:
        w = slice(ka, min(a.size, ka + round(2400 / dt_s) + 1))
        fa, fb = float(np.max(np.abs(a[w]))), float(np.max(np.abs(b[w])))
        out["first_wave_ratio"] = fb / fa if fa > 0 else None
        out["rms_diff_over_rms_lin"] = float(np.sqrt(np.mean((b - a) ** 2)) / max(np.sqrt(np.mean(a ** 2)), 1e-12))
    else:
        out["first_wave_ratio"] = None
        out["rms_diff_over_rms_lin"] = None
    return out


def summarise_ratios(rows: list[dict], key: str = "ratio") -> dict:
    v = np.array([r[key] for r in rows if r.get(key) is not None and r[key] > 0], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    lv = np.log(v)
    return {"n": int(v.size), "median": float(np.median(v)), "mean_ln": float(lv.mean()),
            "sd_ln": float(lv.std(ddof=1)) if v.size > 1 else 0.0, "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)), "within_20pct": float(np.mean(np.abs(v - 1.0) <= 0.2))}


def last_sim_time(run_log: str) -> float | None:
    """The simulated time of the last level-1 step GeoClaw printed ("final t = ..."), or None. A run is complete
    only if this reaches its end time: AMRClaw stops with exit status 0 on some fatal errors ("free list full")."""
    m = re.findall(r"final t =\s*([0-9.Ee+-]+)", run_log)
    return float(m[-1]) if m else None


def run_complete(run_log: str, hours: float, returncode: int) -> bool:
    t = last_sim_time(run_log)
    return returncode == 0 and t is not None and t >= hours * 3600.0 * (1.0 - 1e-5)


def parse_timing(log_text: str) -> dict:
    """GeoClaw's end-of-run "Timing Data" table: per level wall and CPU seconds and cell updates, and the total."""
    out: dict = {"levels": []}
    lines = log_text.splitlines()
    try:
        k = max(i for i, ln in enumerate(lines) if ln.strip().startswith("Level") and "Cell Updates" in ln)
    except ValueError:
        return out
    for ln in lines[k + 1:]:
        f = ln.split()
        if len(f) != 4:
            break
        rec = {"wall_s": float(f[1]), "cpu_s": float(f[2]), "cell_updates": float(f[3].replace("D", "E"))}
        if f[0] == "total":
            out["total"] = rec
            break
        out["levels"].append({"level": int(f[0]), **rec})
    return out


@dataclass
class CostRecord:
    case: str
    mw: float
    threads: int
    wall_s: float
    cpu_s: float                              # user + system of the solver process and its children
    max_rss_mb: float
    sim_hours: float
    notes: dict = field(default_factory=dict)

    def cpu_h(self) -> float:
        return self.cpu_s / 3600.0

    def core_h(self) -> float:
        """Physical-core hours held: wall x threads (what a box-hour pays for)."""
        return self.wall_s * self.threads / 3600.0

    def to_json(self) -> dict:
        d = asdict(self)
        d["cpu_h"], d["core_h"] = self.cpu_h(), self.core_h()
        return d


def project_cost(core_h_by_mw: list[tuple[float, float]], mw_sample: np.ndarray, box_cores: int = 32,
                 box_usd_h: float = 2.86, n_episodes: int = 2000) -> dict:
    """Mean core-hours per episode for a season whose magnitudes are ``mw_sample``, by log-linear interpolation of
    the measured (Mw, core-h) pairs (constant beyond the measured range), and the season's box-hours and cost."""
    pts = sorted(core_h_by_mw)
    m = np.array([p[0] for p in pts])
    c = np.log(np.array([p[1] for p in pts]))
    per = np.exp(np.interp(np.asarray(mw_sample, dtype=np.float64), m, c))
    mean = float(per.mean())
    box_h = mean * n_episodes / box_cores
    return {"core_h_per_episode_mean": mean, "core_h_per_episode_median": float(np.median(per)),
            "episodes": n_episodes, "box_hours": box_h, "usd": box_h * box_usd_h,
            "box_cores": box_cores, "box_usd_h": box_usd_h}


def dump(path: str | Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")


def check_geoclaw_tree(tree: str | Path) -> str:
    """The SHA-256 of the Clawpack tree's ``topo_module.f90``; raises unless it is a build Tier 2 accepts
    (GEOCLAW_BUILDS: 5.15.0, or 5.14.0 with GEOCLAW_PATCH). ``geoclaw_build`` names it."""
    import hashlib

    p = Path(tree) / GEOCLAW_PATCH["file"]
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h == GEOCLAW_PATCH["sha256_upstream"]:
        raise RuntimeError(f"{p} is GeoClaw 5.14.0's unpatched topo_module.f90 (the moving seafloor is misapplied with "
                           f"several topo files); use Clawpack {GEOCLAW['version']}")
    if h not in GEOCLAW_BUILDS:
        raise RuntimeError(f"{p} has sha256 {h}, not the pinned file of an accepted build")
    return h


def amr_lfdim(tree: str | Path) -> tuple[int, str]:
    """The free-list length ``lfdim`` of the Clawpack tree's AMRClaw ``amr_module.f90``, and the file's SHA-256."""
    import hashlib

    p = Path(tree) / AMR_LFDIM_PATCH["file"]
    b = p.read_bytes()
    m = re.search(rb"lfdim\s*=\s*(\d+)", b)
    if m is None:
        raise RuntimeError(f"{p}: no lfdim parameter")
    return int(m.group(1)), hashlib.sha256(b).hexdigest()


def check_amr_tree(tree: str | Path) -> tuple[int, str]:
    """``amr_lfdim``, raising unless the free list is at least AMR_LFDIM long (the upstream 5000 overflows)."""
    n, h = amr_lfdim(tree)
    if n < AMR_LFDIM:
        raise RuntimeError(f"{Path(tree) / AMR_LFDIM_PATCH['file']}: lfdim {n} < {AMR_LFDIM}; large sources overflow "
                           f"AMRClaw's free list and stop with exit status 0 (build with {AMR_LFDIM_PATCH['patch']})")
    return n, h


def geoclaw_build(topo_module_sha256: str | None) -> str:
    """The build label of a run's recorded topo_module.f90 hash (GEOCLAW_BUILDS), or the stock 5.14.0 the pilot's
    first runs used (the uplift misapplied)."""
    if topo_module_sha256 in GEOCLAW_BUILDS:
        return GEOCLAW_BUILDS[topo_module_sha256]
    return "5.14.0 stock (uplift misapplied)"
