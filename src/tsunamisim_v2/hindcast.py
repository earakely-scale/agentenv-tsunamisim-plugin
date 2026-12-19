"""Hindcast set-up and run: a V1 event's USGS finite-fault source on the linear solver, sampled at its DARTs and
tide gauges every minute for 24 h (docs/v2/solver.md).

Inputs: the V2 grid (scripts/v2_build_bathy.py), the pinned finite-fault model (scripts/v2_fetch_ffm.py,
data/v2/hindcast/ffm_sources.json) and the station positions in data/v1/events/<id>/{dart,gauges}/*.json.
Outputs (``run_event``): ``series.npz`` (times, eta per station, max |eta| map as float32, initial eta) and
``run.json`` (settings, stations with their grid cells, source summary), both byte-identical on rerun: no wall-clock
field, sorted JSON keys, fixed-date zip entries.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import ffm
from . import kajiura as kaj
from .swe import DEFAULT_SPEED_FACTOR, Grid, LinearSWE, Station, load_grid

REPO_ROOT = Path(__file__).resolve().parents[2]
PINS = REPO_ROOT / "data" / "v2" / "hindcast" / "ffm_sources.json"
V1_DATA = REPO_ROOT / "data" / "v1"
DEFAULT_GRID = REPO_ROOT / "raw" / "v2" / "grids" / "pacific_4m.npz"
SOLVER_VERSION = "v2-linear-0.2"     # 0.2: speed factor 0.985 by default; sources given as eta0 (inversions)


@dataclass
class HindcastConfig:
    grid_path: str = str(DEFAULT_GRID)
    coarsen: int = 1
    hours: float = 24.0
    h_wall: float = 10.0
    coriolis: bool = True
    courant: float = 0.8
    speed_factor: float = DEFAULT_SPEED_FACTOR
    horizontal: bool = False         # Tanioka & Satake (1996) uplift from horizontal motion of the sloping seafloor
    kajiura: bool = False            # Kajiura (1963) low-pass of the seafloor displacement through the water column
    source_margin_deg: float = 3.0
    threads: int = 1
    block_rows: int = 0              # solver cache blocking (performance only; results are bit-identical)
    extra: dict = field(default_factory=dict)

    def tag(self) -> str:
        g = Path(self.grid_path).stem
        t = f"{g}_c{self.coarsen}" if self.coarsen != 1 else g
        if self.horizontal:
            t += "_th"
        if self.kajiura:
            t += "_kj"
        if not self.coriolis:
            t += "_nocor"
        if self.h_wall != 10.0:
            t += f"_hw{self.h_wall:g}"
        if self.speed_factor != 1.0:
            t += f"_sf{self.speed_factor:g}"
        return t


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pins() -> dict:
    return {r["event_id"]: r for r in json.loads(PINS.read_text())}


def event_record(event_id: str) -> dict:
    for e in json.loads((V1_DATA / "events.json").read_text()):
        if e["event_id"] == event_id:
            return e
    raise KeyError(event_id)


def fsp_path(event_id: str) -> Path:
    pin = load_pins()[event_id]
    for f in pin["files"]:
        if f["name"] == "complete_inversion.fsp":
            p = REPO_ROOT / f["path"]
            got = sha256_file(p)
            if got != f["sha256"]:
                raise ValueError(f"{p}: sha256 {got} != pin {f['sha256']}")
            return p
    raise FileNotFoundError(f"{event_id}: no FSP in the pins")


def station_list(event_id: str) -> list[dict]:
    """DARTs then gauges of the event, each {id, kind, lat, lon}, sorted within kind."""
    edir = V1_DATA / "events" / event_id
    out = []
    for p in sorted((edir / "dart").glob("*.json")):
        d = json.loads(p.read_text())
        out.append({"id": f"dart:{d['station']}", "kind": "dart", "lat": float(d["lat"]), "lon": float(d["lon"])})
    for p in sorted((edir / "gauges").glob("*.json")):
        g = json.loads(p.read_text())
        out.append({"id": g["gauge_id"], "kind": "gauge", "lat": float(g["lat"]), "lon": float(g["lon"])})
    return out


def source_box(subfaults: list[ffm.Subfault], grid: Grid, margin_deg: float) -> tuple[slice, slice]:
    lats = np.array([s.lat for s in subfaults])
    lons = np.array([grid.lon0 + ((s.lon - grid.lon0) % 360.0) for s in subfaults])
    lat_lo, lat_hi = lats.min() - margin_deg, lats.max() + margin_deg
    cosm = max(0.2, math.cos(math.radians(min(abs(lat_lo), abs(lat_hi)) if lat_lo * lat_hi > 0 else 0.0)))
    lon_lo, lon_hi = lons.min() - margin_deg / cosm, lons.max() + margin_deg / cosm
    j0 = max(0, math.floor((lat_lo - grid.lat0) / grid.d))
    j1 = min(grid.ny, math.ceil((lat_hi - grid.lat0) / grid.d) + 1)
    i0 = max(0, math.floor((lon_lo - grid.lon0) / grid.d))
    i1 = min(grid.nx, math.ceil((lon_hi - grid.lon0) / grid.d) + 1)
    return slice(j0, j1), slice(i0, i1)


def box_uplift(subfaults: list[ffm.Subfault], grid: Grid, js: slice, is_: slice, horizontal: bool,
               kajiura: bool = False) -> np.ndarray:
    """Okada vertical seafloor displacement of the subfaults on the grid cells of the box (js, is_), plus the
    horizontal-motion term (Tanioka & Satake 1996) when ``horizontal``; low-passed through the water column
    (Kajiura 1963, :mod:`kajiura`) when ``kajiura``."""
    lat = grid.lats()[js][:, None] * np.ones((1, is_.stop - is_.start))
    lon = np.ones((js.stop - js.start, 1)) * grid.lons()[is_][None, :]
    ue, un, uz = ffm.deformation(subfaults, lat, lon)
    box = uz.copy()
    if horizontal:
        h = np.maximum(-grid.z[js, is_], 0.0)
        R = 6371000.0
        dy = R * math.radians(grid.d)
        dx = R * np.cos(np.radians(lat)) * math.radians(grid.d)
        dhdy, dhdx = np.gradient(h, axis=0) / dy, np.gradient(h, axis=1) / dx
        box += ue * dhdx + un * dhdy
    if kajiura:
        box = kajiura_box(box, grid, js, is_)
    return box


def kajiura_box(field: np.ndarray, grid: Grid, js: slice, is_: slice) -> np.ndarray:
    """The Kajiura filter of a seafloor displacement given on the box (js, is_) of ``grid``."""
    lat_mid = float(grid.lats()[js].mean())
    dy, dx = kaj.grid_spacing_m(grid.d, lat_mid)
    return kaj.kajiura_filter(field, -grid.z[js, is_], dy, dx)


def initial_condition(subfaults: list[ffm.Subfault], grid: Grid, cfg: HindcastConfig) -> np.ndarray:
    """Sea-surface initial condition: Okada vertical seafloor displacement on the grid (instantaneous rupture),
    plus the horizontal-motion term when cfg.horizontal; zero outside the source box."""
    js, is_ = source_box(subfaults, grid, cfg.source_margin_deg)
    eta0 = np.zeros((grid.ny, grid.nx))
    eta0[js, is_] = box_uplift(subfaults, grid, js, is_, cfg.horizontal, cfg.kajiura)
    return eta0


@dataclass
class KinematicSource:
    """A seafloor uplift that grows during the rupture: at time t the uplift on the box (js, is_) is
    sum_i ramp((t - t0_i) / rise_i) fields[i] (linear ramp from 0 to 1; rise 0 is a step at t0), low-passed by the
    Kajiura filter when ``kajiura_grid`` is given. Use as ``forcing`` of :meth:`LinearSWE.run`, with
    ``initial()`` as the initial sea surface."""
    js: slice
    is_: slice
    fields: np.ndarray               # (n, rows, columns), unfiltered seafloor uplift of each subfault
    t0_s: np.ndarray
    rise_s: np.ndarray
    kajiura_grid: Grid | None = None

    @property
    def t_end_s(self) -> float:
        return float(np.max(self.t0_s + self.rise_s))

    def weights(self, t: float) -> np.ndarray:
        r = np.maximum(self.rise_s, 1e-9)
        return np.where(self.rise_s > 0, np.clip((t - self.t0_s) / r, 0.0, 1.0), (t >= self.t0_s).astype(float))

    def _filt(self, box: np.ndarray) -> np.ndarray:
        return box if self.kajiura_grid is None else kajiura_box(box, self.kajiura_grid, self.js, self.is_)

    def uplift(self, t: float) -> np.ndarray:
        return self._filt(np.tensordot(self.weights(t), self.fields, axes=1))

    def increment(self, t0: float, t1: float) -> tuple[slice, slice, np.ndarray]:
        dw = self.weights(t1) - self.weights(t0)
        return self.js, self.is_, self._filt(np.tensordot(dw, self.fields, axes=1))

    def initial(self, shape: tuple[int, int]) -> np.ndarray:
        eta0 = np.zeros(shape)
        eta0[self.js, self.is_] = self.uplift(0.0)
        return eta0

    def final(self, shape: tuple[int, int]) -> np.ndarray:
        eta = np.zeros(shape)
        eta[self.js, self.is_] = self._filt(self.fields.sum(axis=0))
        return eta


def kinematic_source(subfaults: list[ffm.Subfault], grid: Grid, cfg: HindcastConfig,
                     t0_s: np.ndarray | None = None, rise_s: np.ndarray | None = None) -> KinematicSource:
    """The kinematic source of the subfaults on their source box: rupture time and rise time from the FSP (TRUP,
    RISE) unless given; horizontal term and Kajiura filter as in ``cfg``."""
    js, is_ = source_box(subfaults, grid, cfg.source_margin_deg)
    fields = np.stack([box_uplift([s], grid, js, is_, cfg.horizontal) for s in subfaults])
    t0 = np.array([s.t_rup_s for s in subfaults], float) if t0_s is None else np.asarray(t0_s, float)
    rise = np.array([s.rise_s for s in subfaults], float) if rise_s is None else np.asarray(rise_s, float)
    return KinematicSource(js, is_, fields, t0, rise, grid if cfg.kajiura else None)


def patch_fields(subfaults: list[ffm.Subfault], patches, grid: Grid, cfg: HindcastConfig):
    """Uplift of every inversion patch for 1 m of slip in the patch rake (``inversion.make_patches``), all on the
    source box of the whole fault, so that sum_p s_p field_p is exactly the uplift of slip s.
    Returns (js, is_, fields (n_patch, box rows, box columns))."""
    from .inversion import patch_subfaults

    js, is_ = source_box(subfaults, grid, cfg.source_margin_deg)
    fields = np.stack([box_uplift(patch_subfaults(subfaults, p), grid, js, is_, cfg.horizontal, cfg.kajiura)
                       for p in patches])
    return js, is_, fields


def _write_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())


def read_npz(path: str | Path) -> dict:
    with zipfile.ZipFile(path) as zf:
        return {n[:-4]: np.lib.format.read_array(zf.open(n), allow_pickle=False) for n in zf.namelist()}


def make_model(cfg: HindcastConfig, grid: Grid | None = None) -> LinearSWE:
    grid = grid if grid is not None else load_grid(cfg.grid_path, cfg.coarsen)
    return LinearSWE(grid, h_wall=cfg.h_wall, coriolis=cfg.coriolis, courant=cfg.courant, threads=cfg.threads,
                     speed_factor=cfg.speed_factor, block_rows=cfg.block_rows)


def run_event(event_id: str, cfg: HindcastConfig, out_dir: str | Path, progress=None, *, eta0: np.ndarray | None = None,
              source_meta: dict | None = None, model: LinearSWE | None = None,
              forcing: KinematicSource | None = None) -> dict:
    """Run one event and write series.npz and run.json. By default the source is the pinned USGS finite-fault
    model; ``eta0`` (with ``source_meta`` describing it) replaces it, e.g. an inverted slip. ``model`` reuses a
    solver built by :func:`make_model` with the same cfg (it is reset and left open). ``forcing``: a kinematic
    source (``eta0`` is then its initial surface; series.npz keeps the final uplift as ``eta0``)."""
    ev = event_record(event_id)
    fsp = fsp_path(event_id)
    subfaults = ffm.read_fsp(fsp)
    own = model is None
    if own:
        model = make_model(cfg)
    grid = model.grid
    try:
        if eta0 is None:
            eta0 = initial_condition(subfaults, grid, cfg)
        model.set_initial(eta0)
        stations: list[Station] = []
        skipped = []
        for s in station_list(event_id):
            st = model.locate(s["id"], s["lat"], s["lon"])
            if st is None:
                skipped.append(s["id"])
            else:
                stations.append(st)
        times, series, emax = model.run(cfg.hours * 3600.0, stations, progress=progress, forcing=forcing)
        if forcing is not None:
            eta0 = forcing.final(eta0.shape)
        vol_end = model.volume()
    finally:
        if own:
            model.close()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_npz(out_dir / "series.npz", {"t_s": times, "eta": series, "emax": emax.astype(np.float32),
                                         "eta0": eta0.astype(np.float32)})
    pin = load_pins()[event_id]
    run = {
        "schema": "tsunamisim-v2-hindcast/1",
        "solver_version": SOLVER_VERSION,
        "event_id": event_id,
        "origin_utc": ev["origin_utc"],
        "config": {k: v for k, v in asdict(cfg).items() if k not in ("threads", "block_rows")},
        "grid": {"path": str(Path(cfg.grid_path).resolve().relative_to(REPO_ROOT))
                 if Path(cfg.grid_path).resolve().is_relative_to(REPO_ROOT) else str(cfg.grid_path),
                 "sha256": sha256_file(cfg.grid_path), "coarsen": cfg.coarsen, "d_deg": grid.d,
                 "shape": [grid.ny, grid.nx], "lon0": grid.lon0, "lat0": grid.lat0},
        "dt_s": model.dt, "dt_cfl_s": round(model.dt_cfl, 4), "n_steps": model.nstep,
        "source": {"fsp": str(fsp.relative_to(REPO_ROOT)), "product": pin["product"], "licence": pin["licence"],
                   **ffm.geometry_report(subfaults), **(source_meta or {"kind": "usgs-ffm"}),
                   "eta0_max_m": float(eta0.max()), "eta0_min_m": float(eta0.min()),
                   "eta0_volume_m3": float(np.sum(np.where(model.wet, eta0, 0.0) * model.area))},
        "volume_end_m3": vol_end,
        "stations": [asdict(s) for s in stations],
        "stations_outside_grid": skipped,
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=1, sort_keys=True) + "\n")
    return run
