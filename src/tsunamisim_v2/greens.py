"""Unit-source Green's functions: run, store, superpose (docs/v2/greens.md).

One linear run per unit source of a fault basis (``faults.py``): 1 m of slip on the source (Okada uplift, the M1
source box rule: wet cells within ``margin_deg`` of the source), propagated by the V2 solver (``swe.py``, solver
version ``hindcast.SOLVER_VERSION``) for ``hours`` and sampled every minute at every receiver. The solver is linear,
so the sea surface of any slip vector s at a receiver is sum_j s_j G_j(t) (:class:`GreensStore`).

Receivers (:func:`build_receivers`), each read at the nearest ocean-connected wet cell within 12 cells
(:func:`locate_ocean`: ``LinearSWE.locate`` restricted to :func:`ocean_mask`, the solver's wet cells reached by a
flood fill from the deepest wet cell on the open edge). M1's rule, the nearest wet cell, put the Petropavlovsk gauge
and zone point at 4' in a 3-cell remnant of Avacha Bay that no tsunami reaches; a receiver that the ocean rule moves
carries a ``moved`` record (its old cell) and a note. A position outside the grid's cell-face extent, or whose cell lies
on or next to an open (radiating) edge, is not placed (:func:`place`):
  - DARTs: every distinct grid cell taken by a DART station over V1's event files (``data/v1/events/*/dart``);
    stations moved between deployments, so a station may have several receivers (id ``dart:<station>:<j>:<i>``);
  - gauges: every gauge of ``data/v1/zones.json`` and ``gauges_extra.json`` at its gauge-file position (id = the V1
    gauge id);
  - zone points: every zone's lat/lon in ``zones.json`` (id ``zone:<zone_id>``).
Positions not placed (Atlantic and Indian Ocean DARTs, DART 56001 in the western edge column) are listed under
``outside`` with the reason.

Why forward runs, not reciprocity: one forward run per unit source costs 1.6-3.2 min of box time at 40 vCPUs (4',
36 h; measured), 16-32 h for the 602 sources of the 7-row basis and twice that for the 14-row one; reciprocity needs
one adjoint run per receiver (240 at 4', 6-13 h whatever the basis) plus an exact discrete adjoint of the leapfrog
scheme with Coriolis and radiation edges, which does not exist yet and would need its own verification. At M2 the
forward runs need no new solver code; from M3 on (six zones, the same receivers) one adjoint set would replace all
forward runs (docs/v2/greens.md).

Storage. Every unit run is written on its own (``unit_<k>.npz``: float32 series, run metadata), so a run that stops
can resume where it stopped and a finished unit is never recomputed (:func:`unit_done` checks the metadata, not
only the file). :func:`pack` stacks the units into ``greens.npz`` (float32, deflate) with one array per receiver
kind, and :func:`manifest` writes the small committed manifest with every hash.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import faults, hindcast
from .swe import DEFAULT_SPEED_FACTOR, Grid, LinearSWE, Station, _gc_km, load_grid

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DATA = REPO_ROOT / "data" / "v1"
GREENS_VERSION = "v2-greens-0.1"
RAW_GREENS = REPO_ROOT / "raw" / "v2" / "greens"
DATA_GREENS = REPO_ROOT / "data" / "v2" / "greens"
KINDS = ("dart", "gauge", "zone")


@dataclass(frozen=True)
class GreensConfig:
    zone: str = "kuril_kamchatka"
    grid_path: str = str(hindcast.DEFAULT_GRID)
    coarsen: int = 1
    hours: float = 36.0
    out_dt_s: float = 60.0
    h_wall: float = 10.0
    coriolis: bool = True
    courant: float = 0.8
    speed_factor: float = DEFAULT_SPEED_FACTOR
    margin_deg: float = 3.0
    basis: str = ""                   # basis file name in data/v2/faults/ (default: the zone's)

    def basis_name(self) -> str:
        return self.basis or self.zone

    def grid_tag(self) -> str:
        g = Path(self.grid_path).stem
        return f"{g}_c{self.coarsen}" if self.coarsen != 1 else g

    def tag(self) -> str:
        return f"{self.basis_name()}_{self.grid_tag()}_{self.hours:g}h"

    def n_out(self) -> int:
        return round(self.hours * 3600.0 / self.out_dt_s) + 1

    def hindcast_config(self, threads: int = 1, block_rows: int = 0) -> hindcast.HindcastConfig:
        return hindcast.HindcastConfig(grid_path=self.grid_path, coarsen=self.coarsen, hours=self.hours,
                                       h_wall=self.h_wall, coriolis=self.coriolis, courant=self.courant,
                                       speed_factor=self.speed_factor, source_margin_deg=self.margin_deg,
                                       threads=threads, block_rows=block_rows)


def sha256_file(path: str | Path) -> str:
    return hindcast.sha256_file(path)


def make_model(cfg: GreensConfig, threads: int = 1, block_rows: int = 0, grid: Grid | None = None) -> LinearSWE:
    grid = grid if grid is not None else load_grid(cfg.grid_path, cfg.coarsen)
    return LinearSWE(grid, h_wall=cfg.h_wall, coriolis=cfg.coriolis, courant=cfg.courant, threads=threads,
                     speed_factor=cfg.speed_factor, block_rows=block_rows)


# ------------------------------------------------------------------ receivers

def receiver_points(v1_data: str | Path = V1_DATA, extra_darts: str | Path | None = None) -> list[dict]:
    """Candidate receiver positions before placement: every DART position in V1's event files and in ``extra_darts``
    (default ``data/v2/greens/extra_darts.json``; one row per distinct rounded position, sorted), every zone and extra
    gauge, every zone point."""
    v1 = Path(v1_data)
    zones = json.loads((v1 / "zones.json").read_text())
    extras = json.loads((v1 / "gauges_extra.json").read_text())
    dpos: dict[tuple, dict] = {}
    gpos: dict[str, tuple[float, float]] = {}
    for p in sorted(glob.glob(str(v1 / "events" / "*" / "dart" / "*.json"))):
        d = json.loads(Path(p).read_text())
        key = (str(d["station"]), round(float(d["lat"]), 4), round(float(d["lon"]), 4))
        dpos.setdefault(key, {"station": key[0], "lat": key[1], "lon": key[2], "events": []})
        dpos[key]["events"].append(Path(p).parts[-3])
    xp = Path(extra_darts) if extra_darts is not None else EXTRA_DARTS
    for d in json.loads(xp.read_text())["darts"] if xp.exists() else []:
        key = (str(d["station"]), round(float(d["lat"]), 4), round(float(d["lon"]), 4))
        dpos.setdefault(key, {"station": key[0], "lat": key[1], "lon": key[2], "events": []})
        dpos[key]["events"].append(f"extra:{xp.name}")
    for p in sorted(glob.glob(str(v1 / "events" / "*" / "gauges" / "*.json"))):
        g = json.loads(Path(p).read_text())
        gpos.setdefault(str(g["gauge_id"]), (float(g["lat"]), float(g["lon"])))
    pts = [{"kind": "dart", **v} for _, v in sorted(dpos.items())]
    gids = [gid for z in zones for gid in z["gauges"]] + [e["gauge_id"] for e in extras]
    epos = {e["gauge_id"]: (float(e["lat"]), float(e["lon"])) for e in extras}
    for gid in dict.fromkeys(gids):
        la, lo = gpos.get(gid) or epos.get(gid) or next((float(z["lat"]), float(z["lon"])) for z in zones
                                                        if gid in z["gauges"])
        pts.append({"kind": "gauge", "id": gid, "lat": la, "lon": lo})
    for z in zones:
        pts.append({"kind": "zone", "id": f"zone:{z['zone_id']}", "lat": float(z["lat"]), "lon": float(z["lon"])})
    return pts


ATLANTIC_DART_BLOCKS = ("41", "42", "44")     # WMO blocks of NDBC's Atlantic, Caribbean and Gulf of Mexico DARTs
EXTRA_DARTS = DATA_GREENS / "extra_darts.json"
EDGE_SEARCH_CELLS = 12                        # as Model.locate's search radius
EDGE_MARGIN_CELLS = 2                         # a placed cell must lie at least this many cells from an open edge
OUTSIDE_EXTENT = "outside the grid's extent"
NO_OCEAN_CELL = "no ocean-connected cell within 12 cells"
AT_OPEN_EDGE = "on or next to the radiating boundary"


def wet_components(model: LinearSWE) -> tuple[np.ndarray, np.ndarray]:
    """(labels, sizes): the face-connected components of the solver's wet mask (depth >= h_wall). The scheme moves
    water only through faces shared by two wet cells, so 4-neighbour connectivity is exactly the solver's; label 0 is
    land and sizes[label] counts the cells of a component."""
    from scipy import ndimage

    lab, _ = ndimage.label(np.asarray(model.wet, dtype=bool))
    return lab, np.bincount(lab.ravel())


def ocean_seed(model: LinearSWE, components: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[int, int]:
    """The flood fill's seed: the deepest open-edge cell (ties to the lowest (j, i)) of the largest wet component
    that reaches the domain's open (radiating) edge. Largest, not simply deepest: the Pacific grid's eastern edge
    (65 W) cuts the Atlantic north of Puerto Rico, whose deepest edge cell (8.1 km at 4') is deeper than any edge cell
    of the Pacific component (7.1 km, the Java Trench on the western edge), and the grid's closed Central American
    isthmus keeps that water apart from the Pacific."""
    if not model.open_boundary:
        raise ValueError("ocean_seed needs a model with open edges")
    lab, sizes = components if components is not None else wet_components(model)
    edge = np.zeros(model.wet.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    cand = edge & model.wet
    if not cand.any():
        raise ValueError("no wet cell on the open edge")
    labels = np.unique(lab[cand])
    big = labels[int(np.argmax(sizes[labels]))]
    j, i = np.unravel_index(int(np.argmax(np.where(cand & (lab == big), model.h, -1.0))), model.wet.shape)
    return int(j), int(i)


def ocean_mask(model: LinearSWE, components: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """The wet cells connected to the open ocean: a flood fill (face-connected, :func:`wet_components`) of the
    solver's own wet mask from :func:`ocean_seed`. A wet cell outside it (a bay or lagoon whose entrance is shallower
    than ``h_wall`` or narrower than a cell at this resolution) never sees a tsunami from the zone."""
    comps = components if components is not None else wet_components(model)
    j, i = ocean_seed(model, comps)
    return comps[0] == comps[0][j, i]


def in_extent(grid: Grid, lat: float, lon: float) -> bool:
    """True if (lat, lon) lies inside the grid's cell-face extent: lat in [lat0 - d/2, lat0 + (ny - 1/2) d) and the
    longitude, wrapped to within 180 degrees of lon0, in [lon0 - d/2, lon0 + (nx - 1/2) d). ``Grid.index_of`` wraps
    before it rounds, so it sends a point in the western half of the edge column 360 degrees away; this does not."""
    dlon = (lon - grid.lon0 + 180.0) % 360.0 - 180.0
    return (-0.5 * grid.d <= lat - grid.lat0 < (grid.ny - 0.5) * grid.d
            and -0.5 * grid.d <= dlon < (grid.nx - 0.5) * grid.d)


def edge_cells(model: LinearSWE, j: int, i: int) -> int | None:
    """How many cells (j, i) lies from the nearest open edge (0 on the edge row or column); None without open edges."""
    if not model.open_boundary:
        return None
    return min(j, model.grid.ny - 1 - j, i, model.grid.nx - 1 - i)


def locate_ocean(model: LinearSWE, ocean: np.ndarray, sid: str, lat: float, lon: float,
                 search_cells: int = EDGE_SEARCH_CELLS) -> Station | None:
    """The nearest ``ocean`` cell (:func:`ocean_mask`) within ``search_cells`` cells of a position inside the grid's
    extent (:func:`in_extent`), with ``LinearSWE.locate``'s distance and tie rule; None outside the extent or if
    there is none. Unlike ``LinearSWE.locate``, no position outside the extent is placed (that one searches up to
    12 cells past the northern, southern and eastern edges)."""
    g = model.grid
    if not in_extent(g, lat, lon):
        return None
    j0 = round((lat - g.lat0) / g.d)
    i0 = round(((lon - g.lon0 + 180.0) % 360.0 - 180.0) / g.d)
    best = None
    for j in range(max(0, j0 - search_cells), min(g.ny, j0 + search_cells + 1)):
        for i in range(max(0, i0 - search_cells), min(g.nx, i0 + search_cells + 1)):
            if not ocean[j, i]:
                continue
            dkm = _gc_km(lat, lon, g.lat0 + j * g.d, g.lon0 + i * g.d)
            if best is None or dkm < best[0] - 1e-12 or (abs(dkm - best[0]) <= 1e-12 and (j, i) < best[1:]):
                best = (dkm, j, i)
    if best is None:
        return None
    dkm, j, i = best
    return Station(id=sid, lat=lat, lon=lon, j=j, i=i, depth_m=float(model.h[j, i]), offset_km=float(dkm))


def place(model: LinearSWE, ocean: np.ndarray, sid: str, lat: float, lon: float) -> tuple[Station | None, str | None]:
    """A receiver's cell under the placement rule, as (station, None), or (station or None, reason) if it is not
    placed: outside the grid's extent, no ocean-connected cell within 12 cells, or a cell fewer than
    EDGE_MARGIN_CELLS cells from an open edge. An edge cell's value is set by the absorbing condition, not by the
    ocean a real instrument sees, so a synthetic truth there would be an artefact of where the domain is cut (the
    lead's decision of 2026-12-20; it removes DART 56001, in the 4' and 8' western edge column)."""
    if not in_extent(model.grid, lat, lon):
        return None, OUTSIDE_EXTENT
    st = locate_ocean(model, ocean, sid, lat, lon)
    if st is None:
        return None, NO_OCEAN_CELL
    e = edge_cells(model, st.j, st.i)
    if e is not None and e < EDGE_MARGIN_CELLS:
        return st, AT_OPEN_EDGE
    return st, None


MOVED_NOTE = ("the nearest wet cell ({j}, {i}), {km:.1f} km from the position, lies in a {n}-cell water body that "
              "is not connected to the open ocean at this resolution, so no tsunami reaches it; read instead at the "
              "nearest ocean-connected cell. The enclosed water body's own response (such as a bay's resonance) is "
              "not represented: the site factor f_g and the residual eps carry the amplitude difference.")


def _moved(model: LinearSWE, comps, old, new, note_extra: str | None = None) -> dict | None:
    """The ``moved`` record of a receiver whose ocean-connected cell differs from M1's nearest wet cell."""
    if old is None or (old.j, old.i) == (new.j, new.i):
        return None
    lab, sizes = comps
    n = int(sizes[lab[old.j, old.i]])
    return {"from": [old.j, old.i], "from_depth_m": round(old.depth_m, 3), "from_offset_km": round(old.offset_km, 4),
            "from_component_cells": n, "shift_km": round(_gc_km(model.grid.lat0 + old.j * model.grid.d,
                                                                model.grid.lon0 + old.i * model.grid.d,
                                                                model.grid.lat0 + new.j * model.grid.d,
                                                                model.grid.lon0 + new.i * model.grid.d), 4),
            "note": MOVED_NOTE.format(j=old.j, i=old.i, km=old.offset_km, n=n) + (f" {note_extra}" if note_extra else "")}


def build_receivers(model: LinearSWE, v1_data: str | Path = V1_DATA) -> dict:
    """Receivers placed on the model grid (module docstring): each at the nearest ocean-connected wet cell. DART
    positions that fall in the same cell are one receiver; its ``positions`` list keeps every V1 position (and the
    events that used it). Atlantic, Caribbean and Gulf DARTs (WMO blocks 41, 42, 44) lie partly inside the grid's box
    but no Pacific wave reaches them: they are listed under ``outside``. A receiver whose cell differs from M1's rule
    (the nearest wet cell, ``LinearSWE.locate``) carries a ``moved`` record."""
    rec: list[dict] = []
    outside: list[dict] = []
    dart_cells: dict[tuple, dict] = {}
    comps = wet_components(model)
    ocean = ocean_mask(model, comps)
    seed = ocean_seed(model, comps)
    def out(p: dict, reason: str, st: Station | None) -> None:
        o = {"kind": p["kind"], **({"station": p["station"]} if p["kind"] == "dart" else {"id": p["id"]}),
             "lat": p["lat"], "lon": p["lon"], "reason": reason}
        if st is not None:
            o["cell"] = [st.j, st.i]
        outside.append(o)

    for p in receiver_points(v1_data):
        if p["kind"] == "dart" and p["station"][:2] in ATLANTIC_DART_BLOCKS:
            out(p, "Atlantic basin", None)
            continue
        sid = p["station"] if p["kind"] == "dart" else p["id"]
        st, why = place(model, ocean, sid, p["lat"], p["lon"])
        if why is not None:
            out(p, why, st)
            continue
        if p["kind"] == "dart":
            key = (p["station"], st.j, st.i)
            if key not in dart_cells:
                dart_cells[key] = {"id": f"dart:{p['station']}:{st.j}:{st.i}", "kind": "dart", "station": p["station"],
                                   "lat": p["lat"], "lon": p["lon"], "j": st.j, "i": st.i,
                                   "depth_m": round(st.depth_m, 3), "offset_km": round(st.offset_km, 4),
                                   "positions": []}
                mv = _moved(model, comps, model.locate(sid, p["lat"], p["lon"]), st)
                if mv:
                    dart_cells[key]["moved"] = mv
                rec.append(dart_cells[key])
            dart_cells[key]["positions"].append({"lat": p["lat"], "lon": p["lon"], "events": p["events"]})
        else:
            r = {"id": p["id"], "kind": p["kind"], "lat": p["lat"], "lon": p["lon"], "j": st.j, "i": st.i,
                 "depth_m": round(st.depth_m, 3), "offset_km": round(st.offset_km, 4)}
            mv = _moved(model, comps, model.locate(p["id"], p["lat"], p["lon"]), st)
            if mv:
                r["moved"] = mv
            rec.append(r)
    order = {k: n for n, k in enumerate(KINDS)}
    rec.sort(key=lambda r: (order[r["kind"]], r["id"]))
    g = model.grid
    reasons: dict[str, int] = {}
    for o in outside:
        reasons[o["reason"]] = reasons.get(o["reason"], 0) + 1
    return {"schema": "tsunamisim-v2-receivers/1", "grid": {"lon0": g.lon0, "lat0": g.lat0, "d": g.d,
                                                            "shape": [g.ny, g.nx]},
            "placement": {"rule": "nearest ocean-connected wet cell within 12 cells: the solver's wet mask (depth >= "
                                  "h_wall) flood-filled through cell faces from the deepest open-edge cell of the "
                                  "largest edge-touching component; only positions inside the grid's cell-face extent, "
                                  "and only cells at least edge_margin_cells from an open (radiating) edge",
                          "edge_margin_cells": EDGE_MARGIN_CELLS, "h_wall_m": model.h_wall, "ocean_seed": list(seed),
                          "ocean_seed_depth_m": round(float(model.h[seed]), 3), "ocean_cells": int(ocean.sum()),
                          "wet_cells": int(model.wet.sum()), "n_moved": sum("moved" in r for r in rec)},
            "n": len(rec), "counts": {k: sum(r["kind"] == k for r in rec) for k in KINDS},
            "outside_reasons": dict(sorted(reasons.items())), "receivers": rec, "outside": outside}


def superseded_receivers(receivers: list[dict]) -> list[dict]:
    """The receivers as M1's rule placed them (each ``moved`` receiver back at its ``from`` cell): the receiver list
    a store built before the ocean rule was run on."""
    out = []
    for r in receivers:
        r = dict(r)
        mv = r.pop("moved", None)
        if mv:
            r["j"], r["i"] = mv["from"]
            r["depth_m"], r["offset_km"] = mv["from_depth_m"], mv["from_offset_km"]
        out.append(r)
    return out


def receivers_hash(receivers: list[dict]) -> str:
    key = [[r["id"], r["j"], r["i"]] for r in receivers]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def nearest_receiver(receivers: list[dict], station: str, lat: float, lon: float) -> dict | None:
    """The receiver of DART ``station`` nearest to (lat, lon), or None if the station has none."""
    best = None
    for r in receivers:
        if r["kind"] == "dart" and r["station"] == station:
            d = faults.gc_km(lat, lon, r["lat"], r["lon"])
            if best is None or d < best[0]:
                best = (float(d), r)
    return None if best is None else best[1]


# ------------------------------------------------------------------ unit runs

def unit_box(u: faults.UnitSource, grid: Grid, margin_deg: float) -> tuple[slice, slice]:
    return hindcast.source_box(faults.subfaults([u]), grid, margin_deg)


def unit_uplift(u: faults.UnitSource, grid: Grid, margin_deg: float, slip: float = 1.0):
    """(js, is_, field): Okada vertical seafloor displacement of ``slip`` metres on unit source ``u`` on its box."""
    js, is_ = unit_box(u, grid, margin_deg)
    field = hindcast.box_uplift(faults.subfaults([u], [slip]), grid, js, is_, horizontal=False)
    return js, is_, field


def composite_eta0(basis: faults.Basis, slip, grid: Grid, margin_deg: float, cache: dict | None = None) -> np.ndarray:
    """Initial sea surface of the slip vector ``slip`` (per unit source): the sum of the unit fields, each on its
    own box, so a direct run of it is exactly the superposition of the unit runs (up to round-off)."""
    eta0 = np.zeros((grid.ny, grid.nx))
    for k, s in enumerate(np.asarray(slip, dtype=float)):
        if s == 0.0:
            continue
        if cache is not None and k in cache:
            js, is_, f = cache[k]
        else:
            js, is_, f = unit_uplift(basis.sources[k], grid, margin_deg)
            if cache is not None:
                cache[k] = (js, is_, f)
        eta0[js, is_] += s * f
    return eta0


def run_source(model: LinearSWE, eta0: np.ndarray, receivers: list[dict], hours: float,
               out_dt_s: float = 60.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run the model from eta0 and sample eta at the receivers' cells. Returns (t_s, series (n_rec, n_t), info)."""

    sts = [Station(id=r["id"], lat=r["lat"], lon=r["lon"], j=r["j"], i=r["i"], depth_m=r["depth_m"],
                   offset_km=r["offset_km"]) for r in receivers]
    model.set_initial(eta0)
    t, series, _ = model.run(hours * 3600.0, sts, out_dt_s=out_dt_s, track_max=False)
    eta_w = np.where(model.wet, eta0, 0.0)
    info = {"eta0_max_m": float(eta_w.max()), "eta0_min_m": float(eta_w.min()),
            "eta0_volume_m3": float(np.sum(eta_w * model.area)), "n_steps": model.nstep, "dt_s": model.dt}
    return t, series, info


def unit_path(out_dir: str | Path, k: int) -> Path:
    return Path(out_dir) / f"unit_{k:04d}.npz"


def unit_meta(cfg: GreensConfig, basis_sha: str, grid_sha: str, rec_hash: str, k: int) -> dict:
    return {"greens_version": GREENS_VERSION, "solver_version": hindcast.SOLVER_VERSION, "config": asdict(cfg),
            "basis_sha256": basis_sha, "grid_sha256": grid_sha, "receivers_sha256": rec_hash, "unit": k}


def _meta_key(m: dict) -> dict:
    """The part of a unit's metadata that must match for the unit to count as done (not the run statistics)."""
    keep = ("greens_version", "solver_version", "config", "basis_sha256", "grid_sha256", "receivers_sha256", "unit")
    c = dict(m["config"])
    c.pop("grid_path", None)          # the grid is identified by its hash, not by where it lies
    c.pop("basis", None)              # the basis likewise by its hash, not by its file name
    return {k: (c if k == "config" else m[k]) for k in keep}


def write_unit(path: Path, series: np.ndarray, meta: dict) -> None:
    """Atomic: written next to the target and renamed, so a killed run never leaves a truncated unit."""
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    hindcast._write_npz(tmp, {"eta": series.astype(np.float32),
                              "meta": np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)})
    os.replace(tmp, path)


def read_unit(path: str | Path) -> tuple[np.ndarray, dict]:
    a = hindcast.read_npz(path)
    return a["eta"], json.loads(a["meta"].tobytes().decode())


def unit_done(path: Path, want: dict) -> bool:
    if not path.exists():
        return False
    try:
        _, m = read_unit(path)
    except Exception:  # noqa: BLE001 - a corrupt or foreign file counts as not done
        return False
    return _meta_key(m) == _meta_key(want)


# ------------------------------------------------------------------ pack, manifest, store

def pack(cfg: GreensConfig, basis: faults.Basis, receivers: list[dict], unit_dir: str | Path,
         out_path: str | Path, want_meta) -> dict:
    """Stack every unit into one ``greens.npz``: G_<kind> (n_src, n_rec_kind, n_t) float32 per receiver kind, t_s,
    receiver ids per kind. Fails if a unit is missing or was run with other settings."""
    n_t = cfg.n_out()
    arrays: dict[str, np.ndarray] = {}
    idx = {k: [n for n, r in enumerate(receivers) if r["kind"] == k] for k in KINDS}
    stacks = {k: np.zeros((basis.n, len(idx[k]), n_t), dtype=np.float32) for k in KINDS}
    unit_sha = []
    for k in range(basis.n):
        p = unit_path(unit_dir, k)
        if not unit_done(p, want_meta(k)):
            raise FileNotFoundError(f"unit {k} missing or stale: {p}")
        eta, _ = read_unit(p)
        if eta.shape != (len(receivers), n_t):
            raise ValueError(f"unit {k}: shape {eta.shape} != {(len(receivers), n_t)}")
        for kind in KINDS:
            stacks[kind][k] = eta[idx[kind]]
        unit_sha.append(sha256_file(p))
    for kind in KINDS:
        arrays[f"G_{kind}"] = stacks[kind]
        arrays[f"ids_{kind}"] = np.array([receivers[n]["id"] for n in idx[kind]])
    arrays["t_s"] = cfg.out_dt_s * np.arange(n_t)
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".tmp")
    hindcast._write_npz(tmp, arrays)
    os.replace(tmp, out_path)
    return {"path": str(out_path), "sha256": sha256_file(out_path), "bytes": out_path.stat().st_size,
            "unit_sha256": hashlib.sha256("".join(unit_sha).encode()).hexdigest(), "n_units": basis.n}


def prune_arrays(arrays: dict, receivers: list[dict]) -> tuple[dict, list[str]]:
    """A pack's arrays restricted to ``receivers`` (a receivers file's list), in its order, and the ids dropped. Every
    receiver of the list must be in the pack, in the same order; the pack's others are dropped (a receiver the
    placement rule no longer places)."""
    out = dict(arrays)
    removed: list[str] = []
    for k in KINDS:
        ids = [str(x) for x in arrays[f"ids_{k}"]]
        want = [r["id"] for r in receivers if r["kind"] == k]
        pos = {x: n for n, x in enumerate(ids)}
        missing = [x for x in want if x not in pos]
        if missing:
            raise ValueError(f"{k} receivers not in the pack: {missing}")
        keep = [pos[x] for x in want]
        if keep != sorted(keep):
            raise ValueError(f"{k} receivers in another order than the pack's")
        removed += [x for x in ids if x not in set(want)]
        out[f"G_{k}"] = arrays[f"G_{k}"][:, keep]
        out[f"ids_{k}"] = arrays[f"ids_{k}"][keep]
    return out, removed


def prune_rows(series: np.ndarray, old_ids: list[str], receivers: list[dict]) -> np.ndarray:
    """Rows of a run sampled at ``old_ids`` (receivers-file order), restricted to ``receivers`` in its order."""
    pos = {x: n for n, x in enumerate(old_ids)}
    keep = [pos[r["id"]] for r in receivers]
    if keep != sorted(keep):
        raise ValueError("receivers in another order than the run's")
    return series[keep]


class GreensStore:
    """Packed Green's functions of one zone: ``series(slip, kind)`` = sum_j slip_j G_j at every receiver of the
    kind (n_rec, n_t); ``batch(S, kind, rows)`` the same for many slip vectors at once (BLAS)."""

    def __init__(self, path: str | Path, kinds: tuple[str, ...] = KINDS):
        a = hindcast.read_npz(path)
        self.t_s = a["t_s"]
        self.G = {k: a[f"G_{k}"] for k in kinds}
        self.ids = {k: [str(x) for x in a[f"ids_{k}"]] for k in kinds}

    @property
    def n_src(self) -> int:
        return next(iter(self.G.values())).shape[0]

    def index(self, kind: str, rid: str) -> int:
        return self.ids[kind].index(rid)

    def series(self, slip, kind: str, rows=None) -> np.ndarray:
        G = self.G[kind] if rows is None else self.G[kind][:, rows]
        return np.tensordot(np.asarray(slip, dtype=np.float64), G.astype(np.float64), axes=(0, 0))

    def series_sparse(self, units, slips, kind: str, rows=None) -> np.ndarray:
        """sum_j slips_j G_units[j] (n_rec, n_t) in float64, accumulated in the given order with elementwise numpy
        only (no BLAS), so the bytes do not depend on the machine's thread count."""
        G = self.G[kind]
        r = slice(None) if rows is None else rows
        out = np.zeros(G[0][r].shape, dtype=np.float64)
        for u, s in zip(units, slips):
            out += float(s) * G[int(u)][r].astype(np.float64)
        return out

    def batch(self, S: np.ndarray, kind: str, rows=None, dtype=np.float32) -> np.ndarray:
        """S (n_scen, n_src) -> (n_scen, n_rec, n_t) in ``dtype`` (float32 BLAS by default)."""
        G = self.G[kind] if rows is None else self.G[kind][:, rows]
        n_src, n_r, n_t = G.shape
        out = np.asarray(S, dtype=dtype) @ G.reshape(n_src, n_r * n_t).astype(dtype, copy=False)
        return out.reshape(len(S), n_r, n_t)


# ------------------------------------------------------------------ projection of a source on the basis

def uplift_projection(basis: faults.Basis, target: np.ndarray, grid: Grid, wet: np.ndarray, margin_deg: float,
                      cache: dict | None = None, min_overlap: float = 1e-3) -> tuple[np.ndarray, dict]:
    """Non-negative slips s on the unit sources whose summed uplift best fits ``target`` (an initial sea surface on
    the full grid) in least squares over the wet cells: min ||sum_j s_j u_j - target||, s >= 0.

    Only unit sources whose own uplift overlaps the target's support (``min_overlap`` of the target's peak) enter;
    the others get zero. The NNLS runs on the Cholesky factor of the normal equations (same minimiser)."""
    from .inversion import nnls

    tw = np.where(wet, target, 0.0)
    peak = float(np.max(np.abs(tw)))
    sup = np.abs(tw) >= min_overlap * peak
    jj, ii = np.nonzero(sup)
    j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
    cols, fields = [], []
    for k, u in enumerate(basis.sources):
        if cache is not None and k in cache:
            js, is_, f = cache[k]
        else:
            js, is_, f = unit_uplift(u, grid, margin_deg)
            if cache is not None:
                cache[k] = (js, is_, f)
        if js.stop <= j0 or js.start >= j1 or is_.stop <= i0 or is_.start >= i1:
            continue
        cols.append(k)
        fields.append((js, is_, f))
    # common window: the union of the target support and the selected unit boxes
    J0 = min([j0] + [f[0].start for f in fields])
    J1 = max([j1] + [f[0].stop for f in fields])
    I0 = min([i0] + [f[1].start for f in fields])
    I1 = max([i1] + [f[1].stop for f in fields])
    w = wet[J0:J1, I0:I1].ravel()
    b = tw[J0:J1, I0:I1].ravel()[w]
    A = np.zeros((b.size, len(cols)))
    for c, (js, is_, f) in enumerate(fields):
        m = np.zeros((J1 - J0, I1 - I0))
        m[js.start - J0:js.stop - J0, is_.start - I0:is_.stop - I0] = f
        A[:, c] = m.ravel()[w]
    AtA = A.T @ A
    Atb = A.T @ b
    scale = float(np.mean(np.diag(AtA)))
    R = np.linalg.cholesky(AtA + 1e-12 * scale * np.eye(len(cols))).T
    d = np.linalg.solve(R.T, Atb)
    s_cols = nnls(R, d)
    slip = np.zeros(basis.n)
    slip[cols] = s_cols
    r = A @ s_cols - b
    info = {"n_candidates": len(cols), "n_nonzero": int(np.count_nonzero(s_cols)),
            "rms_target_m": float(math.sqrt(np.mean(b * b))), "rms_residual_m": float(math.sqrt(np.mean(r * r))),
            "max_slip_m": float(s_cols.max()) if s_cols.size else 0.0}
    info["relative_residual"] = info["rms_residual_m"] / info["rms_target_m"] if info["rms_target_m"] > 0 else None
    return slip, info


# ------------------------------------------------------------------ gates

SUPERPOSITION_TOL = 0.01
SUPERPOSITION_MIN_PEAK_M = 1e-3
PROJECTION_TOL = 0.05
PROJECTION_MIN_PEAK_M = 0.02          # M1's observed-peak floor (metrics.OBS_MIN_PEAK_M)
# PLAN decision 17 (2026-12-19): the strict gate (every DART within 5 %) failed as written on every basis tried; it is
# restated per event as: median ratio within 2 % and at least 90 % of the DARTs within 10 %, on the adopted basis.
RESTATED_MEDIAN_TOL = 0.02
RESTATED_TOL = 0.10
RESTATED_MIN_SHARE = 0.90
PEAK_ONSET_FRAC = 0.10                # M1's DART window rule (metrics): onset at 10 % of the 24-h maximum,
PEAK_BEFORE_MIN, PEAK_AFTER_MIN = 10, 120   # window [onset - 10 min, onset + 120 min]
COMPARE_HOURS = 24.0


def superposition_check(direct: np.ndarray, superposed: np.ndarray, ids: list[str],
                        tol: float = SUPERPOSITION_TOL, min_peak: float = SUPERPOSITION_MIN_PEAK_M) -> dict:
    """Per receiver: max_t |superposed - direct| / max_t |direct|, over receivers whose direct peak >= min_peak."""
    peak = np.max(np.abs(direct), axis=1)
    err = np.max(np.abs(superposed - direct), axis=1) / np.where(peak > 0, peak, np.inf)
    use = peak >= min_peak
    worst = int(np.argmax(np.where(use, err, -1.0)))
    return {"tol": tol, "min_peak_m": min_peak, "n_receivers": int(use.sum()), "n_total": len(ids),
            "max_rel_err": float(err[use].max()) if use.any() else None,
            "median_rel_err": float(np.median(err[use])) if use.any() else None,
            "worst_receiver": ids[worst] if use.any() else None,
            "pass": bool(use.any() and float(err[use].max()) <= tol)}


def dart_window_peak(series: np.ndarray, n_min: int) -> tuple[float, int | None]:
    """(peak |eta| over M1's DART window, onset minute) of a modelled 1-min series's first ``n_min`` minutes."""
    x = np.abs(series[:n_min])
    m = float(x.max())
    if m <= 0:
        return 0.0, None
    on = int(np.argmax(x >= PEAK_ONSET_FRAC * m))
    a, b = max(0, on - PEAK_BEFORE_MIN), min(n_min, on + PEAK_AFTER_MIN + 1)
    return float(x[a:b].max()), on


def projection_check(direct: np.ndarray, projected: np.ndarray, ids: list[str], out_dt_s: float = 60.0,
                     tol: float = PROJECTION_TOL, min_peak: float = PROJECTION_MIN_PEAK_M) -> dict:
    """DART gate for a source projected on the basis: per DART with a direct-run window peak >= min_peak, the ratio
    of the projected run's window peak to the direct run's (same window, from the direct run's onset) and the window
    NRMS; passes if every ratio is within 1 +/- tol."""
    n_min = round(COMPARE_HOURS * 3600.0 / out_dt_s)
    rows = []
    for k, rid in enumerate(ids):
        pd, on = dart_window_peak(direct[k], n_min)
        if on is None or pd < min_peak:
            continue
        a, b = max(0, on - PEAK_BEFORE_MIN), min(n_min, on + PEAK_AFTER_MIN + 1)
        pp = float(np.max(np.abs(projected[k, a:b])))
        nrms = float(np.sqrt(np.mean((projected[k, a:b] - direct[k, a:b]) ** 2))) / pd
        rows.append({"id": rid, "onset_min": on, "direct_peak_m": round(pd, 5), "projected_peak_m": round(pp, 5),
                     "ratio": round(pp / pd, 5), "nrms": round(nrms, 5)})
    r = np.array([x["ratio"] for x in rows])
    within = int(np.sum(np.abs(r - 1.0) <= tol)) if r.size else 0
    return {"tol": tol, "min_peak_m": min_peak, "n_darts": len(rows), "n_within": within,
            "median_ratio": float(np.median(r)) if r.size else None,
            "worst_ratio": float(r[np.argmax(np.abs(r - 1.0))]) if r.size else None,
            "median_nrms": float(np.median([x["nrms"] for x in rows])) if rows else None,
            "pass": bool(r.size and within == r.size), "restated": projection_restated(rows), "darts": rows}


def projection_restated(rows: list[dict]) -> dict:
    """Decision 17's reading of the projection gate for one event, from projection_check's per-DART rows: the median
    ratio within 1 +/- RESTATED_MEDIAN_TOL and at least RESTATED_MIN_SHARE of the ratios within 1 +/- RESTATED_TOL."""
    r = np.array([x["ratio"] for x in rows], dtype=float)
    if not r.size:
        return {"pass": False, "n_darts": 0}
    med = float(np.median(r))
    n10 = int(np.sum(np.abs(r - 1.0) <= RESTATED_TOL))
    return {"rule": f"median ratio within {RESTATED_MEDIAN_TOL:.0%} and >= {RESTATED_MIN_SHARE:.0%} of DARTs within "
                    f"{RESTATED_TOL:.0%} (PLAN decision 17)",
            "n_darts": int(r.size), "median_ratio": round(med, 5), "n_within_10pct": n10,
            "share_within_10pct": round(n10 / r.size, 4),
            "ratio_q05_q95": [round(float(np.quantile(r, 0.05)), 4), round(float(np.quantile(r, 0.95)), 4)],
            "pass": bool(abs(med - 1.0) <= RESTATED_MEDIAN_TOL and n10 >= RESTATED_MIN_SHARE * r.size)}


def manifest(cfg: GreensConfig, basis_path: str | Path, receivers_path: str | Path, pack_info: dict,
             timing: dict | None = None) -> dict:
    return {"schema": "tsunamisim-v2-greens-manifest/1", "greens_version": GREENS_VERSION,
            "solver_version": hindcast.SOLVER_VERSION, "config": {**asdict(cfg), "grid_path": None},
            "grid_tag": cfg.grid_tag(), "grid_sha256": sha256_file(cfg.grid_path),
            "basis": {"path": str(Path(basis_path).resolve().relative_to(REPO_ROOT)),
                      "sha256": sha256_file(basis_path)},
            "receivers": {"path": str(Path(receivers_path).resolve().relative_to(REPO_ROOT)),
                          "sha256": sha256_file(receivers_path),
                          "hash": receivers_hash(json.loads(Path(receivers_path).read_text())["receivers"])},
            "pack": {**pack_info, "path": str(Path(pack_info["path"]).resolve().relative_to(REPO_ROOT))
                     if Path(pack_info["path"]).resolve().is_relative_to(REPO_ROOT) else pack_info["path"]},
            "timing": timing or {}}
