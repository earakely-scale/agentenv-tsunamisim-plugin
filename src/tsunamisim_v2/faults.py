"""Per-zone fault basis: unit sources of about 25 x 25 km on the USGS Slab2 plate interface (docs/v2/faults.md).

Slab2 (Hayes et al. 2018; Hayes 2018, USGS data release doi:10.5066/F7PV6JNV, public domain) gives the depth of the
subducting plate's upper surface on a 0.05 degree grid (``<slab>_slab2_dep_<date>.xyz``: lon, lat, elevation in km,
negative down, NaN off the slab). The basis is a structured mesh of quadrilaterals on that surface, each replaced by
one Okada rectangle (pure thrust, rake 90 degrees).

Construction (:func:`build_basis`), deterministic, no free choice per zone beyond :class:`BasisConfig`:

  1. Reference curve. The ``ref_depth_km`` (30 km) depth contour, found on every 0.05 degree latitude row by
     scanning west from the slab's trench-side edge to the first crossing (linear interpolation). Trench-parallel
     zones whose strike never runs east-west only. The contour is resampled every 1 km of arc length and smoothed
     with a Gaussian of ``smooth_km`` (50 km) along the arc, so that its normals turn smoothly.
  2. Columns. Nodes on the smoothed curve every ``target_km`` (25 km) of arc length between the latitudes
     ``lat_start`` and ``lat_end`` (both on the curve). The node count fixes the column count.
  3. Profiles. Through every node a horizontal great-circle line normal to the curve (up-dip towards the trench,
     down-dip towards the arc), sampled every 0.25 km. Its trace on the slab runs from the trench-side end, where
     the slab ends (Slab2 NaN) or reaches ``top_depth_km`` (5 km), whichever comes first going up-dip, down to the
     ``bottom_depth_km`` (60 km) depth. Arc length s on the slab surface: sqrt(horizontal^2 + depth^2) per step.
  4. Rows. Every profile's trace is cut into ``n_rows`` pieces of equal slab arc length; ``n_rows`` = the median trace
     length over ``target_km``, rounded. Mesh node (r, c) is the r-th cut on profile c (r = 0 at the top).
  5. Unit source (r, c) = the quadrilateral of nodes (r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1). Its rectangle:
       - centre: the horizontal mean of the four corners, at the Slab2 depth there (on the slab);
       - dip direction: from the midpoint of the top edge to the midpoint of the bottom edge (horizontal azimuth);
         strike = dip direction - 90 degrees (Aki & Richards: the fault dips to the right of strike);
       - dip: the secant dip between the top-edge and bottom-edge midpoints (Slab2 depths there);
       - length: the mean of the top and bottom edge lengths; width: the mean slab arc length of the two side edges.
  6. Index: unit sources are numbered column-major from the south-west end, row 0 (shallowest) first.

The gate (:func:`check_basis`) compares every rectangle with Slab2: the depth of its centre and of its four corners
against Slab2 at the same horizontal positions, and its length and width against the quadrilateral's own edges.

Okada sources: :func:`subfaults` turns unit sources into ``ffm.Subfault`` rows (centre coordinates, as USGS FSP), so
the M1 Okada code computes their uplift unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import ffm

REPO_ROOT = Path(__file__).resolve().parents[2]
EARTH_RADIUS_KM = 6371.0
BASIS_VERSION = "v2-faults-0.1"
SLAB2_DIR = REPO_ROOT / "raw" / "v2" / "slab2" / "Slab2Distribute_Mar2018"
SLAB2_PINS = REPO_ROOT / "data" / "v2" / "faults" / "slab2_pins.json"
# McCrory et al. (2012) Juan de Fuca slab, USGS Data Series 633 v1.2 (public domain): the "Modeled" 5-minute grid,
# used north of Slab2's 60 km coverage in Cascadia (docs/v2/faults.md, "Cascadia north").
MCCRORY_DIR = REPO_ROOT / "raw" / "v2" / "mccrory2012"
MCCRORY_PINS = REPO_ROOT / "data" / "v2" / "faults" / "mccrory2012_pins.json"
MCCRORY_GRID = "DS633_Data/DS633_ASCII_GIS_Data/Modeled_slab_XYZ_Grid_GCS_WGS84.txt"
BASIS_DIR = REPO_ROOT / "data" / "v2" / "faults"


@dataclass(frozen=True)
class BasisConfig:
    zone: str = "kuril_kamchatka"
    slab: str = "kur"
    slab_date: str = "02.24.18"
    ref_depth_km: float = 30.0
    top_depth_km: float = 5.0
    bottom_depth_km: float = 60.0
    target_km: float = 25.0
    smooth_km: float = 50.0
    lat_start: float = 41.0       # south end on the reference curve (off Cape Erimo, Hokkaido)
    lat_end: float = 55.0         # north end on the reference curve (the trench's end at the Commander Islands)
    rake: float = 90.0
    profile_step_km: float = 0.25
    profile_half_km: float = 400.0
    # M3 (additive; the defaults are Kuril-Kamchatka's construction and are left out of the basis file, so its bytes
    # do not change). ``trench``: the side of the reference curve the trench lies on. "east" or "west": the contour is
    # found per latitude row, scanning from that side, and the curve runs south to north (``lat_start`` to
    # ``lat_end``). "south": per longitude column, scanning north from the slab's southern edge, and the curve runs
    # west to east (``lon_start`` to ``lon_end``, degrees east, 0-360). ``curve_clip``: keep only contour points whose
    # running coordinate (latitude, or longitude for "south") lies in [lo, hi] before smoothing (None: all).
    # ``join_profile``: (lat, lon, up-dip azimuth) of the first column's profile, taken from the last profile of the
    # basis this one continues (so the two share that profile exactly); None: from this basis's own curve.
    # ``slab_model``: "slab2" (the ``slab``/``slab_date`` files) or "mccrory2012" (the McCrory et al. 2012 grid,
    # MCCRORY_GRID; ``slab`` and ``slab_date`` then only name it). ``join_zone``: the zone whose slab model the first
    # profile (``join_profile``) is traced on, when it is not this basis's own, so the two bases share that trace
    # exactly; None: this basis's own slab.
    trench: str = "east"
    lon_start: float | None = None
    lon_end: float | None = None
    curve_clip: tuple | None = None
    join_profile: tuple | None = None
    slab_model: str = "slab2"
    join_zone: str | None = None

    def slab_file(self, kind: str = "dep") -> str:
        return f"{self.slab}_slab2_{kind}_{self.slab_date}.xyz"

    def to_json(self) -> dict:
        d = asdict(self)
        for k in M3_FIELDS:                      # Kuril-Kamchatka's files predate these fields: omit them at default
            if d[k] == M3_DEFAULTS[k]:
                del d[k]
        for k in ("curve_clip", "join_profile"):
            if d.get(k) is not None:
                d[k] = list(d[k])
        return d

    @staticmethod
    def from_json(d: dict) -> BasisConfig:
        d = dict(d)
        for k in ("curve_clip", "join_profile"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return BasisConfig(**d)


M3_FIELDS = ("trench", "lon_start", "lon_end", "curve_clip", "join_profile", "slab_model", "join_zone")
M3_DEFAULTS = {"trench": "east", "lon_start": None, "lon_end": None, "curve_clip": None, "join_profile": None,
               "slab_model": "slab2", "join_zone": None}

KURIL_KAMCHATKA = BasisConfig()

# M3 zones (docs/v2/faults.md, "M3 zones"). Each keeps Kuril-Kamchatka's construction (30 km reference contour,
# 50 km smoothing, 25 km columns, 5-60 km); only the slab, the trench side and the ends differ, except where noted.
# The adopted basis of each has twice the default row count (rows of about 12.5 km, as kuril_kamchatka_r14), named
# by :func:`m3_basis_name`.
JAPAN_TRENCH = BasisConfig(zone="japan_trench", slab="kur", slab_date="02.24.18",
                           lat_start=35.5,     # Slab2 'kur' ends at 35.0 N; the first profile's top stays inside it
                           lat_end=41.0)       # Kuril-Kamchatka's lat_start: the two bases share that profile
CASCADIA = BasisConfig(zone="cascadia", slab="cas", slab_date="02.24.18", trench="west",
                       lat_start=40.4,         # just north of the Mendocino triple junction
                       # its column-36 node with lat_end 49.3 (where Slab2's profiles stop reaching 60 km): cut there,
                       # where Slab2 and McCrory agree at depth, so columns 0-35 are unchanged; CASCADIA_NORTH goes on
                       lat_end=48.25462546441815)
ALEUTIANS = BasisConfig(zone="aleutians", slab="alu", slab_date="02.23.18", trench="south", lat_start=None,
                        lat_end=None,
                        lon_start=172.5,       # west of about 171.5 E Slab2 'alu' does not reach 60 km
                        lon_end=205.0)         # 155 W, the south-west end of Kodiak; east of it ALEUTIANS_KODIAK_PWS
TONGA_KERMADEC = BasisConfig(zone="tonga_kermadec", slab="ker", slab_date="02.24.18",
                             lat_start=-37.0,  # the Kermadec-Hikurangi junction
                             lat_end=-15.5)    # the northern end of the Tonga trench
PERU_CHILE = BasisConfig(zone="peru_chile", slab="sam", slab_date="02.23.18", trench="west",
                         lat_start=-44.0,      # south of about 44.1 S the profiles do not reach 60 km on Slab2 'sam'
                         lat_end=-3.0)         # the Gulf of Guayaquil
# The Aleutian zone's second basis, Kodiak to Prince William Sound (the 1964 segment). The 5-60 km band is 270-450 km
# wide here and the 30 km contour wraps round Cook Inlet, so its profiles are normal to the 20 km contour smoothed over
# 150 km; the first profile is ALEUTIANS's last (``join_profile`` = end_profile(ALEUTIANS)), so the two meet exactly
# at 155 W. Its gate fails in the deepest 5 rows only (docs/v2/faults.md, "Kodiak-PWS").
ALEUTIANS_KODIAK_PWS = BasisConfig(zone="aleutians_kodiak_pws", slab="alu", slab_date="02.23.18", trench="south",
                                   lat_start=None, lat_end=None, ref_depth_km=20.0, smooth_km=150.0,
                                   lon_start=205.5,  # its second node; the first profile is the join
                                   lon_end=213.0,    # 147 W: the last profile's top lies at the trench off PWS
                                   join_profile=(56.823682183762415, 205.0, 140.41657735548847))
# Cascadia's second basis, on McCrory et al. (2012)'s modelled Juan de Fuca slab, where Slab2 'cas' flattens at the
# edge of its coverage (maintainer's choice, 2026-12-20; join and settings chosen by the lead). The first profile is
# CASCADIA's last (``join_profile`` = end_profile(CASCADIA)), traced on Slab2 'cas' (``join_zone``), so the two meet
# exactly at 48.255 N; every other profile is on McCrory's grid. Settings from the search declared in
# docs/v2/faults.md ("Cascadia north"): smoothing 30 km. Its gate fails in two deep quads; adopted under decision 18.
CASCADIA_NORTH = BasisConfig(zone="cascadia_north", slab="jdf", slab_date="ds633v1.2", slab_model="mccrory2012",
                             trench="west", smooth_km=30.0,
                             lat_start=48.25462546441815,  # CASCADIA's lat_end; the first profile is the join
                             lat_end=50.23868036764539,    # the smoothed 30 km contour's north end on McCrory's grid
                             join_zone="cascadia",
                             join_profile=(48.25462546441815, 235.54890568990535, 235.03539237056754))
ZONES = {c.zone: c for c in (KURIL_KAMCHATKA, JAPAN_TRENCH, CASCADIA, ALEUTIANS, TONGA_KERMADEC, PERU_CHILE,
                             ALEUTIANS_KODIAK_PWS, CASCADIA_NORTH)}
M3_ZONES = ("japan_trench", "cascadia", "aleutians", "tonga_kermadec", "peru_chile")


def m3_basis_name(zone: str, n_rows: int) -> str:
    """File name of a zone's adopted M3 basis: ``<zone>_r<rows>`` (rows = twice the default row count)."""
    return f"{zone}_r{n_rows}"


@dataclass(frozen=True)
class UnitSource:
    index: int
    row: int                     # 0 = shallowest
    col: int                     # 0 = south-west end
    lat: float                   # rectangle centre
    lon: float
    depth_km: float              # centre depth (Slab2 there)
    strike: float
    dip: float
    rake: float
    length_km: float
    width_km: float
    along_km: float              # along-strike position of the centre (reference-curve arc length from lat_start)
    downdip_km: float            # slab arc length from the trench-side top of the column profile to the centre
    corners: tuple               # ((lat, lon, depth_km) x 4): top-left, top-right, bottom-right, bottom-left (mesh)

    def to_json(self) -> dict:
        d = asdict(self)
        d["corners"] = [list(c) for c in self.corners]
        return d


@dataclass
class Basis:
    config: BasisConfig
    sources: list[UnitSource]
    n_rows: int
    n_cols: int
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.sources)

    def index(self, row: int, col: int) -> int:
        return col * self.n_rows + row

    def to_json(self) -> dict:
        return {"schema": "tsunamisim-v2-faults/1", "basis_version": BASIS_VERSION, "config": self.config.to_json(),
                "n_rows": self.n_rows, "n_cols": self.n_cols, "n_sources": self.n, "meta": self.meta,
                "sources": [s.to_json() for s in self.sources]}


# ------------------------------------------------------------------ spherical helpers

def destination(lat, lon, bearing_deg, dist_km):
    """Point at great-circle distance dist_km from (lat, lon) along the initial bearing (arrays broadcast)."""
    p1 = np.radians(lat)
    l1 = np.radians(lon)
    b = np.radians(bearing_deg)
    d = np.asarray(dist_km, dtype=float) / EARTH_RADIUS_KM
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), np.degrees(l2)


def gc_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360.0


# ------------------------------------------------------------------ Slab2 grid

@dataclass
class SlabGrid:
    """A Slab2 field on its regular grid: v[j, i] at (lat0 + j d, lon0 + i d), NaN off the slab. Depth fields are
    stored positive down in km."""
    v: np.ndarray
    lon0: float
    lat0: float
    d: float

    def at(self, lat, lon) -> np.ndarray:
        """Bilinear interpolation; NaN where any of the four grid nodes is NaN or outside the grid."""
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        x = (lon - self.lon0) / self.d
        y = (lat - self.lat0) / self.d
        i0 = np.floor(x).astype(np.int64)
        j0 = np.floor(y).astype(np.int64)
        fx, fy = x - i0, y - j0
        ny, nx = self.v.shape
        ok = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < nx) & (j0 + 1 < ny)
        i0c, j0c = np.clip(i0, 0, nx - 2), np.clip(j0, 0, ny - 2)
        v00 = self.v[j0c, i0c]
        v01 = self.v[j0c, i0c + 1]
        v10 = self.v[j0c + 1, i0c]
        v11 = self.v[j0c + 1, i0c + 1]
        out = (v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) + v10 * (1 - fx) * fy + v11 * fx * fy)
        return np.where(ok, out, np.nan)

    def angle_at(self, lat, lon) -> np.ndarray:
        """Bilinear interpolation of an angle field in degrees (Slab2 strike) through its unit-vector components:
        sin and cos interpolated, then atan2, in [0, 360). Interpolating the angle itself goes wrong where the field
        wraps through 0/360 (359 and 1 would give 180). NaN as :meth:`at`."""
        r = np.radians(self.v)
        s = SlabGrid(v=np.sin(r), lon0=self.lon0, lat0=self.lat0, d=self.d).at(lat, lon)
        c = SlabGrid(v=np.cos(r), lon0=self.lon0, lat0=self.lat0, d=self.d).at(lat, lon)
        return np.degrees(np.arctan2(s, c)) % 360.0


def angle_diff_deg(a, b) -> np.ndarray:
    """a - b on the circle, in [-180, 180)."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def load_slab_xyz(path: str | Path, negate: bool = False) -> SlabGrid:
    """Read a Slab2 ``.xyz`` text grid (lon, lat, value; comma separated; NaN off the slab). ``negate`` turns
    Slab2 elevations (km, negative down) into depths."""
    a = np.loadtxt(path, delimiter=",", dtype=np.float64)
    lons = np.unique(a[:, 0])
    lats = np.unique(a[:, 1])
    d = float(np.round(np.median(np.diff(lons)), 6))
    if abs(float(np.round(np.median(np.diff(lats)), 6)) - d) > 1e-9:
        raise ValueError("Slab2 grid is not square")
    lon0, lat0 = float(lons[0]), float(lats[0])
    i = np.rint((a[:, 0] - lon0) / d).astype(np.int64)
    j = np.rint((a[:, 1] - lat0) / d).astype(np.int64)
    v = np.full((int(j.max()) + 1, int(i.max()) + 1), np.nan)
    v[j, i] = -a[:, 2] if negate else a[:, 2]
    return SlabGrid(v=v, lon0=lon0, lat0=lat0, d=d)


def load_mccrory_xyz(path: str | Path) -> SlabGrid:
    """Read a McCrory et al. (2012) DS 633 slab grid (header line, then lon, lat, depth in km negative down; regular
    5-minute grid, step 0.0833 degrees). Longitudes become 0-360 (Slab2 'cas' convention), depths positive down."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    a[:, 0] = a[:, 0] % 360.0
    d = 0.0833
    lon0, lat0 = float(a[:, 0].min()), float(a[:, 1].min())
    i = np.rint((a[:, 0] - lon0) / d).astype(np.int64)
    j = np.rint((a[:, 1] - lat0) / d).astype(np.int64)
    if np.max(np.abs(lon0 + i * d - a[:, 0])) > 1e-4 or np.max(np.abs(lat0 + j * d - a[:, 1])) > 1e-4:
        raise ValueError(f"{path}: not a regular {d} degree grid")
    v = np.full((int(j.max()) + 1, int(i.max()) + 1), np.nan)
    v[j, i] = -a[:, 2]
    return SlabGrid(v=v, lon0=lon0, lat0=lat0, d=d)


def derived_dip_strike(depth: SlabGrid, kind: str) -> SlabGrid:
    """Dip ("dip", degrees) or strike ("str", degrees, the dip direction - 90) of a depth grid from its own gradient
    (central differences; NaN next to the slab's edge). For slab models that ship depth only (McCrory et al. 2012)."""
    km = 111.195 * depth.d
    lat = depth.lat0 + depth.d * np.arange(depth.v.shape[0])
    dz_dy, dz_dx = np.gradient(depth.v, km, km)
    dz_dx = dz_dx / np.cos(np.radians(lat))[:, None]
    if kind == "dip":
        v = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    elif kind == "str":
        v = (np.degrees(np.arctan2(dz_dx, dz_dy)) - 90.0) % 360.0
    else:
        raise ValueError(kind)
    return SlabGrid(v=v, lon0=depth.lon0, lat0=depth.lat0, d=depth.d)


def load_slab(cfg: BasisConfig = KURIL_KAMCHATKA, kind: str = "dep", slab_dir: str | Path | None = None) -> SlabGrid:
    """The zone's slab field ("dep" positive down in km, "dip", "str"). McCrory et al. (2012) ships depth only: its
    dip and strike are derived from the depth grid (:func:`derived_dip_strike`)."""
    if cfg.slab_model == "mccrory2012":
        g = load_mccrory_xyz(Path(slab_dir or MCCRORY_DIR) / MCCRORY_GRID)
        return g if kind == "dep" else derived_dip_strike(g, kind)
    if cfg.slab_model != "slab2":
        raise ValueError(f"unknown slab model {cfg.slab_model!r}")
    p = Path(slab_dir or SLAB2_DIR) / "Slab2_TXT" / cfg.slab_file(kind)
    return load_slab_xyz(p, negate=(kind == "dep"))


def verify_slab_pins(cfg: BasisConfig = KURIL_KAMCHATKA, slab_dir: str | Path | None = None,
                     pins_path: str | Path = SLAB2_PINS) -> list[dict]:
    """Check the zone's Slab2 files against data/v2/faults/slab2_pins.json (McCrory et al. 2012: its grid against
    data/v2/faults/mccrory2012_pins.json); raises on a mismatch."""
    if cfg.slab_model == "mccrory2012":
        pins = json.loads(MCCRORY_PINS.read_text())
        out = []
        for f in pins["files"]:
            got = hashlib.sha256((Path(slab_dir or MCCRORY_DIR) / f["member"]).read_bytes()).hexdigest()
            if got != f["sha256"]:
                raise ValueError(f"{f['member']}: sha256 {got} != pin {f['sha256']}")
            out.append({"name": f["name"], "sha256": got})
        return out
    pins = json.loads(Path(pins_path).read_text())
    base = Path(slab_dir or SLAB2_DIR)
    out = []
    for f in pins["files"]:
        if not f["name"].startswith(f"{cfg.slab}_slab2_"):
            continue
        p = base / f["member"].split("/", 1)[1]
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != f["sha256"]:
            raise ValueError(f"{p}: sha256 {got} != pin {f['sha256']}")
        out.append({"name": f["name"], "sha256": got})
    if not out:
        raise ValueError(f"no Slab2 pins for slab {cfg.slab!r} in {pins_path}")
    return out


# ------------------------------------------------------------------ reference curve

def contour_by_rows(slab: SlabGrid, depth_km: float) -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) of the depth contour, one point per grid row: scanning west from the row's easternmost slab node
    (the trench side) to the first node at or below ``depth_km``, interpolated linearly."""
    lats, lons = [], []
    for j in range(slab.v.shape[0]):
        row = slab.v[j]
        fin = np.flatnonzero(np.isfinite(row))
        if fin.size == 0:
            continue
        k = int(fin[-1])
        if row[k] >= depth_km:
            continue
        while k > 0 and np.isfinite(row[k - 1]) and row[k - 1] < depth_km:
            k -= 1
        if k == 0 or not np.isfinite(row[k - 1]):
            continue
        a, b = row[k], row[k - 1]          # a < depth <= b, b is one node west
        f = (depth_km - a) / (b - a)
        lats.append(slab.lat0 + j * slab.d)
        lons.append(slab.lon0 + (k - f) * slab.d)
    return np.array(lats), np.array(lons)


def _first_crossing(v: np.ndarray, depth_km: float, step: int) -> float | None:
    """Fractional index of the first ``depth_km`` crossing in the 1-D slab profile ``v``, scanning from its trench-side
    finite end (the first finite node for step +1, the last for step -1) in the direction ``step``."""
    fin = np.flatnonzero(np.isfinite(v))
    if fin.size == 0:
        return None
    k = int(fin[0] if step > 0 else fin[-1])
    if v[k] >= depth_km:
        return None
    n = v.size
    while 0 <= k + step < n and np.isfinite(v[k + step]) and v[k + step] < depth_km:
        k += step
    if not (0 <= k + step < n) or not np.isfinite(v[k + step]):
        return None
    a, b = v[k], v[k + step]
    return k + step * (depth_km - a) / (b - a)


def contour(slab: SlabGrid, depth_km: float, trench: str = "east") -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) of the depth contour, one point per grid row (``trench`` "east" or "west": scanning from the row's
    easternmost or westernmost slab node) or per grid column ("south": scanning north from the column's southernmost
    slab node) to the first node at or below ``depth_km``, interpolated linearly. Points run south to north, or west
    to east for "south". "east" is :func:`contour_by_rows` (Kuril-Kamchatka's construction)."""
    if trench == "east":
        return contour_by_rows(slab, depth_km)
    lats, lons = [], []
    if trench == "west":
        for j in range(slab.v.shape[0]):
            x = _first_crossing(slab.v[j], depth_km, +1)
            if x is not None:
                lats.append(slab.lat0 + j * slab.d)
                lons.append(slab.lon0 + x * slab.d)
    elif trench == "south":
        for i in range(slab.v.shape[1]):
            y = _first_crossing(slab.v[:, i], depth_km, +1)
            if y is not None:
                lats.append(slab.lat0 + y * slab.d)
                lons.append(slab.lon0 + i * slab.d)
    else:
        raise ValueError(f"trench side {trench!r} is not east, west or south")
    return np.array(lats), np.array(lons)


def smooth_curve(lat: np.ndarray, lon: np.ndarray, step_km: float = 1.0, sigma_km: float = 50.0):
    """Resample a polyline every ``step_km`` of arc length and smooth it with a Gaussian of ``sigma_km`` (in a local
    equirectangular frame, edges handled by renormalising the kernel). Returns (lat, lon, s_km)."""
    lat0 = float(np.mean(lat))
    kx = math.cos(math.radians(lat0)) * math.pi / 180.0 * EARTH_RADIUS_KM
    ky = math.pi / 180.0 * EARTH_RADIUS_KM
    x, y = lon * kx, lat * ky
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    sn = np.arange(0.0, s[-1], step_km)
    xn, yn = np.interp(sn, s, x), np.interp(sn, s, y)
    h = math.ceil(3 * sigma_km / step_km)
    k = np.exp(-0.5 * ((np.arange(-h, h + 1) * step_km) / sigma_km) ** 2)
    ones = np.ones_like(xn)
    norm = np.convolve(ones, k, mode="same")
    xs = np.convolve(xn, k, mode="same") / norm
    ys = np.convolve(yn, k, mode="same") / norm
    seg = np.hypot(np.diff(xs), np.diff(ys))
    ss = np.concatenate([[0.0], np.cumsum(seg)])
    return ys / ky, xs / kx, ss


# ------------------------------------------------------------------ basis

def _profile_trace(slab: SlabGrid, lat: float, lon: float, updip_az: float, cfg: BasisConfig):
    """The slab trace along the horizontal normal through (lat, lon): returns (lat, lon, depth, s) from the top
    (trench side) down to bottom_depth_km, or raises if the profile does not reach both ends."""
    step = cfg.profile_step_km
    n = round(cfg.profile_half_km / step)
    x = step * np.arange(-n, n + 1)                    # > 0 up-dip (towards the trench)
    plat, plon = destination(lat, lon, updip_az, x)
    z = slab.at(plat, plon)
    c = n
    if not np.isfinite(z[c]):
        raise ValueError(f"profile centre ({lat:.3f}, {lon:.3f}) is off the slab")
    # up-dip: walk towards the trench while finite and deeper than top_depth_km
    k = c
    while k + 1 < x.size and np.isfinite(z[k + 1]) and z[k + 1] > cfg.top_depth_km:
        k += 1
    top = k
    top_z = z[top]
    top_x = x[top]
    if k + 1 < x.size and np.isfinite(z[k + 1]):          # crossed top_depth_km between k and k + 1
        f = (z[k] - cfg.top_depth_km) / (z[k] - z[k + 1])
        top_x, top_z = x[k] + f * step, cfg.top_depth_km
    # down-dip: walk to bottom_depth_km
    k = c
    while k - 1 >= 0 and np.isfinite(z[k - 1]) and z[k - 1] < cfg.bottom_depth_km:
        k -= 1
    if k - 1 < 0 or not np.isfinite(z[k - 1]):
        raise ValueError(f"profile through ({lat:.3f}, {lon:.3f}) does not reach {cfg.bottom_depth_km} km")
    f = (cfg.bottom_depth_km - z[k]) / (z[k - 1] - z[k])
    bot_x = x[k] - f * step
    # fine trace from top_x down to bot_x
    m = max(2, math.ceil((top_x - bot_x) / step) + 1)
    xs = np.linspace(top_x, bot_x, m)
    tl, tn = destination(lat, lon, updip_az, xs)
    tz = slab.at(tl, tn)
    tz[0], tz[-1] = top_z, cfg.bottom_depth_km if np.isfinite(tz[-1]) else tz[-1]
    if not np.all(np.isfinite(tz)):
        bad = np.flatnonzero(~np.isfinite(tz))
        tz[bad] = np.interp(xs[bad], xs[np.isfinite(tz)][::-1], tz[np.isfinite(tz)][::-1])
    tz[-1] = cfg.bottom_depth_km
    ds = np.hypot(np.abs(np.diff(xs)), np.diff(tz))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    return tl, tn, tz, s


def _interp_trace(trace, s_target):
    tl, tn, tz, s = trace
    return np.interp(s_target, s, tl), np.interp(s_target, s, tn), np.interp(s_target, s, tz)


def column_profiles(slab: SlabGrid, cfg: BasisConfig = KURIL_KAMCHATKA):
    """The column nodes on the smoothed reference curve and their profiles' up-dip azimuths (steps 1-3 of the module
    docstring): (nlat, nlon, updip, s_nodes, s_a, s_b, n_cols). With ``cfg.join_profile`` the first profile is that
    one (another basis's last), not this curve's."""
    clat, clon = contour(slab, cfg.ref_depth_km, cfg.trench)
    run_lon = cfg.trench == "south"               # the curve's running coordinate: longitude for "south"
    if cfg.curve_clip is not None:
        x = clon if run_lon else clat
        keep = (x >= cfg.curve_clip[0]) & (x <= cfg.curve_clip[1])
        clat, clon = clat[keep], clon[keep]
    slat, slon, ss = smooth_curve(clat, clon, 1.0, cfg.smooth_km)
    srun = slon if run_lon else slat
    x_a, x_b = (cfg.lon_start, cfg.lon_end) if run_lon else (cfg.lat_start, cfg.lat_end)
    s_a = float(np.interp(x_a, srun, ss)) if np.all(np.diff(srun) > 0) else None
    s_b = float(np.interp(x_b, srun, ss)) if np.all(np.diff(srun) > 0) else None
    if s_a is None or s_b is None:
        raise ValueError(f"reference curve is not monotone in {'longitude' if run_lon else 'latitude'}")
    n_cols = round((s_b - s_a) / cfg.target_km)
    s_nodes = s_a + (s_b - s_a) * np.arange(n_cols + 1) / n_cols
    nlat, nlon = np.interp(s_nodes, ss, slat), np.interp(s_nodes, ss, slon)
    # tangent by central difference on the smoothed curve (1 km either side), up-dip = tangent + 90 (towards the
    # trench, east of a north-going curve; south of an east-going one), tangent - 90 for a trench to the west
    e = 1.0
    la1, lo1 = np.interp(s_nodes - e, ss, slat), np.interp(s_nodes - e, ss, slon)
    la2, lo2 = np.interp(s_nodes + e, ss, slat), np.interp(s_nodes + e, ss, slon)
    tang = bearing_deg(la1, lo1, la2, lo2)
    updip = (tang + (-90.0 if cfg.trench == "west" else 90.0)) % 360.0
    if cfg.join_profile is not None:                # continue another basis: start on its last profile
        nlat, nlon, updip = (np.array(a, dtype=float) for a in (nlat, nlon, updip))
        nlat[0], nlon[0], updip[0] = cfg.join_profile
    return nlat, nlon, updip, s_nodes, s_a, s_b, n_cols


def end_profile(slab: SlabGrid, cfg: BasisConfig) -> tuple[float, float, float]:
    """(lat, lon, up-dip azimuth) of the basis's last column profile: the ``join_profile`` of a basis continuing it."""
    nlat, nlon, updip, *_ = column_profiles(slab, cfg)
    return float(nlat[-1]), float(nlon[-1]), float(updip[-1])


def build_basis(slab: SlabGrid, cfg: BasisConfig = KURIL_KAMCHATKA, n_rows: int | None = None,
                join_slab: SlabGrid | None = None) -> Basis:
    """The unit-source mesh of the module docstring. With ``cfg.join_zone`` the first profile is traced on that zone's
    slab (``join_slab``, loaded if not given) with that zone's profile settings, so it is the other basis's last trace
    exactly; every other profile, and every rectangle, uses ``slab``."""
    nlat, nlon, updip, s_nodes, s_a, s_b, n_cols = column_profiles(slab, cfg)
    traces = [_profile_trace(slab, float(nlat[c]), float(nlon[c]), float(updip[c]), cfg) for c in range(n_cols + 1)]
    if cfg.join_zone is not None:
        jcfg = ZONES[cfg.join_zone]
        jslab = join_slab if join_slab is not None else load_slab(jcfg)
        traces[0] = _profile_trace(jslab, float(nlat[0]), float(nlon[0]), float(updip[0]), jcfg)
    lengths = np.array([t[3][-1] for t in traces])
    if n_rows is None:
        n_rows = round(float(np.median(lengths)) / cfg.target_km)
    node = np.zeros((n_rows + 1, n_cols + 1, 3))           # lat, lon, depth
    node_s = np.zeros((n_rows + 1, n_cols + 1))
    for c, t in enumerate(traces):
        st = t[3][-1] * np.arange(n_rows + 1) / n_rows
        node[:, c, 0], node[:, c, 1], node[:, c, 2] = _interp_trace(t, st)
        node_s[:, c] = st
    sources = []
    for c in range(n_cols):
        for r in range(n_rows):
            tl, tr, br, bl = node[r, c], node[r, c + 1], node[r + 1, c + 1], node[r + 1, c]
            mid_top = _gc_mid(tl, tr)
            mid_bot = _gc_mid(bl, br)
            ztop = float(slab.at(mid_top[0], mid_top[1]))
            zbot = float(slab.at(mid_bot[0], mid_bot[1]))
            if not math.isfinite(ztop):
                ztop = 0.5 * (tl[2] + tr[2])
            if not math.isfinite(zbot):
                zbot = 0.5 * (bl[2] + br[2])
            dip_az = float(bearing_deg(mid_top[0], mid_top[1], mid_bot[0], mid_bot[1]))
            hdist = float(gc_km(mid_top[0], mid_top[1], mid_bot[0], mid_bot[1]))
            dip = math.degrees(math.atan2(zbot - ztop, hdist))
            clat_, clon_ = _horizontal_mean([tl, tr, br, bl])
            if abs(clon_ - float(tl[1])) > 180.0:          # keep the slab's longitudes (0-360 east of 180 E)
                clon_ += 360.0 if clon_ < float(tl[1]) else -360.0
            cz = float(slab.at(clat_, clon_))
            if not math.isfinite(cz):
                cz = 0.25 * (tl[2] + tr[2] + br[2] + bl[2])
            l_top = _dist3(tl, tr)
            l_bot = _dist3(bl, br)
            w_l = node_s[r + 1, c] - node_s[r, c]
            w_r = node_s[r + 1, c + 1] - node_s[r, c + 1]
            along = 0.5 * (s_nodes[c] + s_nodes[c + 1]) - s_a
            dd = 0.25 * (node_s[r, c] + node_s[r + 1, c] + node_s[r, c + 1] + node_s[r + 1, c + 1])
            sources.append(UnitSource(
                index=len(sources), row=r, col=c, lat=round(clat_, 6), lon=round(clon_, 6),
                depth_km=round(cz, 4), strike=round((dip_az - 90.0) % 360.0, 4), dip=round(dip, 4),
                rake=cfg.rake, length_km=round(0.5 * (l_top + l_bot), 4), width_km=round(0.5 * (w_l + w_r), 4),
                along_km=round(along, 4), downdip_km=round(dd, 4),
                corners=tuple(tuple(round(float(v), 6) for v in p) for p in (tl, tr, br, bl))))
    meta = {"reference_curve_km": round(s_b - s_a, 3), "profile_lengths_km": {
        "min": round(float(lengths.min()), 3), "median": round(float(np.median(lengths)), 3),
        "max": round(float(lengths.max()), 3)}}
    return Basis(config=cfg, sources=sources, n_rows=n_rows, n_cols=n_cols, meta=meta)


def _gc_mid(a, b) -> tuple[float, float]:
    az = float(bearing_deg(a[0], a[1], b[0], b[1]))
    d = float(gc_km(a[0], a[1], b[0], b[1]))
    la, lo = destination(a[0], a[1], az, 0.5 * d)
    return float(la), float(lo)


def _horizontal_mean(pts) -> tuple[float, float]:
    v = np.zeros(3)
    for p in pts:
        la, lo = math.radians(p[0]), math.radians(p[1])
        v += [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]
    v /= np.linalg.norm(v)
    return math.degrees(math.asin(v[2])), math.degrees(math.atan2(v[1], v[0]))


def _dist3(a, b) -> float:
    return float(math.hypot(float(gc_km(a[0], a[1], b[0], b[1])), b[2] - a[2]))


# ------------------------------------------------------------------ rectangles, checks

def rectangle_corners(u: UnitSource) -> np.ndarray:
    """The Okada rectangle's four corners (lat, lon, depth_km): top-left, top-right, bottom-right, bottom-left
    looking along strike (top = up-dip edge), from its centre, strike, dip, length and width."""
    dip = math.radians(u.dip)
    hw = 0.5 * u.width_km * math.cos(dip)          # horizontal half-width
    vz = 0.5 * u.width_km * math.sin(dip)
    dip_az = (u.strike + 90.0) % 360.0
    out = []
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):   # (along strike sign, down-dip sign)
        la, lo = destination(u.lat, u.lon, u.strike, a * 0.5 * u.length_km)
        la, lo = destination(float(la), float(lo), dip_az, b * hw)
        out.append((float(la), float(lo), u.depth_km + b * vz))
    return np.array(out)


def check_basis(basis: Basis, slab: SlabGrid, dip_grid: SlabGrid | None = None,
                strike_grid: SlabGrid | None = None, tol_km: float = 2.0) -> dict:
    """The fault-basis gate: rectangle depths (centre and four corners) against Slab2 at the same horizontal
    positions, and rectangle length and width against the mesh quadrilateral's edges, all within ``tol_km``."""
    dz_c, dz_k, dl, dw, dip_d, str_d = [], [], [], [], [], []
    n_off = 0
    if strike_grid is not None:                  # Slab2 strike through its unit vector: it may wrap through 0/360
        g_str = strike_grid.angle_at([u.lat for u in basis.sources], [u.lon for u in basis.sources])
    for k, u in enumerate(basis.sources):
        zc = float(slab.at(u.lat, u.lon))
        dz_c.append(abs(u.depth_km - zc) if math.isfinite(zc) else math.nan)
        rc = rectangle_corners(u)
        zs = slab.at(rc[:, 0], rc[:, 1])
        fin = np.isfinite(zs)
        n_off += int((~fin).sum())
        dz_k.append(float(np.max(np.abs(rc[fin, 2] - zs[fin]))) if fin.any() else math.nan)
        tl, tr, br, bl = u.corners
        l_top, l_bot = _dist3(tl, tr), _dist3(bl, br)
        w_l, w_r = _dist3(tl, bl), _dist3(tr, br)
        dl.append(max(abs(u.length_km - l_top), abs(u.length_km - l_bot)))
        dw.append(max(abs(u.width_km - w_l), abs(u.width_km - w_r)))
        if dip_grid is not None:
            g = float(dip_grid.at(u.lat, u.lon))
            dip_d.append(u.dip - g if math.isfinite(g) else math.nan)
        if strike_grid is not None:
            g = float(g_str[k])
            str_d.append(float(angle_diff_deg(u.strike, g)) if math.isfinite(g) else math.nan)

    def stats(x):
        a = np.asarray(x, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return None
        return {"n": int(a.size), "median": round(float(np.median(a)), 4), "p95": round(float(np.percentile(a, 95)), 4),
                "max": round(float(np.max(np.abs(a))), 4)}

    L = np.array([u.length_km for u in basis.sources])
    W = np.array([u.width_km for u in basis.sources])
    Z = np.array([u.depth_km for u in basis.sources])
    out = {
        "tol_km": tol_km,
        "n_sources": basis.n, "n_rows": basis.n_rows, "n_cols": basis.n_cols,
        "length_km": {"min": round(float(L.min()), 3), "median": round(float(np.median(L)), 3),
                      "max": round(float(L.max()), 3)},
        "width_km": {"min": round(float(W.min()), 3), "median": round(float(np.median(W)), 3),
                     "max": round(float(W.max()), 3)},
        "centre_depth_km": {"min": round(float(Z.min()), 3), "max": round(float(Z.max()), 3)},
        "top_depth_km": {"min": round(min(min(c[0][2], c[1][2]) for c in (u.corners for u in basis.sources)), 3)},
        "bottom_depth_km": {"max": round(max(max(c[2][2], c[3][2]) for c in (u.corners for u in basis.sources)), 3)},
        "abs_dz_centre_km": stats(dz_c),
        "abs_dz_corners_km": stats(dz_k),
        "n_corner_points_off_slab": n_off,
        "abs_dlength_km": stats(dl),
        "abs_dwidth_km": stats(dw),
        "dip_minus_slab2_deg": stats(dip_d) if dip_d else None,
        "strike_minus_slab2_deg": stats(str_d) if str_d else None,
        "area_km2": round(float(np.sum(L * W)), 1),
    }
    worst = max(out["abs_dz_centre_km"]["max"], out["abs_dz_corners_km"]["max"], out["abs_dlength_km"]["max"],
                out["abs_dwidth_km"]["max"])
    out["worst_km"] = worst
    out["pass"] = bool(worst <= tol_km)
    return out


def subfaults(basis_or_sources, slip=None) -> list[ffm.Subfault]:
    """Unit sources as ``ffm.Subfault`` rows (centre coordinates), slip 1 m unless ``slip`` (per source) is given."""
    srcs = basis_or_sources.sources if isinstance(basis_or_sources, Basis) else list(basis_or_sources)
    out = []
    for k, u in enumerate(srcs):
        s = 1.0 if slip is None else float(slip[k])
        out.append(ffm.Subfault(lat=u.lat, lon=u.lon, depth_km=u.depth_km, slip_m=s, rake=u.rake, strike=u.strike,
                                dip=u.dip, length_km=u.length_km, width_km=u.width_km, t_rup_s=0.0, rise_s=0.0,
                                segment=1))
    return out


# ------------------------------------------------------------------ files

def basis_path(zone: str = KURIL_KAMCHATKA.zone) -> Path:
    return BASIS_DIR / f"{zone}.json"


def write_basis(basis: Basis, path: str | Path | None = None) -> Path:
    p = Path(path or basis_path(basis.config.zone))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(basis.to_json(), indent=1, sort_keys=True) + "\n")
    return p


def load_basis(zone_or_path: str | Path = KURIL_KAMCHATKA.zone) -> Basis | ZoneBasis:
    """A basis file, or a zone file (:data:`ZONE_SCHEMA`), which gives the :class:`ZoneBasis` of its parts."""
    p = Path(zone_or_path)
    if not p.suffix:
        p = basis_path(str(zone_or_path))
    d = json.loads(p.read_text())
    if d.get("schema") == ZONE_SCHEMA:
        return load_zone(d)
    cfg = BasisConfig.from_json(d["config"])
    srcs =[UnitSource(**{**s, "corners": tuple(tuple(c) for c in s["corners"])}) for s in d["sources"]]
    return Basis(config=cfg, sources=srcs, n_rows=d["n_rows"], n_cols=d["n_cols"], meta=d.get("meta", {}))


# ------------------------------------------------------------------ zones of two bases (M3)

# A zone made of bases joined end to end along strike, each continuing the last profile of the one before it
# (docs/v2/faults.md, "For the prior and the catalogue"): the Aleutians (aleutians_r12, then Kodiak-PWS at 155 W) and
# Cascadia (cascadia_r20 on Slab2, then cascadia_north_r18 on McCrory et al. 2012 at 48.255 N). Ruptures may span the
# join. The zone file names the parts in along-strike order with their sha256; the zone's unit sources are the parts'
# concatenated in that order (global index = the part's unit offset + its own index), and its columns are the parts'
# columns in that order.
ZONE_SCHEMA = "tsunamisim-v2-zone/1"
ZONE_PARTS = {"aleutians": ("aleutians_r12", "aleutians_kodiak_pws_r30"),
              "cascadia": ("cascadia_r20", "cascadia_north_r18")}


def zone_basis_name(zone: str) -> str:
    """File name of a zone of several bases: ``<zone>_zone`` (``data/v2/faults/<zone>_zone.json``)."""
    return f"{zone}_zone"


@dataclass
class ZoneBasis:
    """The unit sources of a zone of several bases (:data:`ZONE_PARTS`).

    - ``sources``: the parts' unit sources in order, each with ``index`` the global index, ``col`` the zone column and
      ``along_km`` the zone's along-strike position of its column's centre; ``row``, ``downdip_km`` and the geometry
      are the part's own.
    - ``columns``: for each zone column, its global unit indices from the top row down. The parts have different row
      counts (each part cuts its profiles into its own number of rows of equal slab arc length).
    - ``col_length_km``: each column's along-strike length from its units' own lengths (area-weighted mean length,
      sum of areas / sum of widths), as docs/v2/faults.md asks for Alaska and Cascadia; ``along_km`` is the running sum
      of these lengths to the column's centre."""
    zone: str
    parts: list
    sources: list[UnitSource]
    columns: list[list[int]]
    col_length_km: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.sources)

    @property
    def n_cols(self) -> int:
        return len(self.columns)

    def rows_of(self, col: int) -> int:
        return len(self.columns[col])


def zone_doc(zone: str) -> dict:
    """The zone file of a zone of several bases: its parts in along-strike order, with their sha256 and offsets."""
    parts, off_u, off_c = [], 0, 0
    for name in ZONE_PARTS[zone]:
        p = basis_path(name)
        b = load_basis(p)
        parts.append({"name": name, "path": str(p.relative_to(REPO_ROOT)),
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_sources": b.n, "n_rows": b.n_rows,
                      "n_cols": b.n_cols, "unit_offset": off_u, "col_offset": off_c})
        off_u += b.n
        off_c += b.n_cols
    return {"schema": ZONE_SCHEMA, "basis_version": BASIS_VERSION, "zone": zone, "parts": parts,
            "n_sources": off_u, "n_cols": off_c,
            "rule": "unit sources and columns of the parts concatenated in along-strike order; column length = sum of "
                    "its units' areas / sum of their widths; along_km = running sum of column lengths to the column "
                    "centre (docs/v2/faults.md, 'For the prior and the catalogue')"}


def load_zone(doc: dict) -> ZoneBasis:
    """The :class:`ZoneBasis` of a zone file (checks each part's sha256)."""
    parts, srcs, columns, lengths = [], [], [], []
    for part in doc["parts"]:
        p = REPO_ROOT / part["path"]
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != part["sha256"]:
            raise ValueError(f"{p}: sha256 {got} != the zone file's {part['sha256']}")
        b = load_basis(p)
        if len(srcs) != part["unit_offset"] or len(columns) != part["col_offset"]:
            raise ValueError(f"{doc['zone']}: offsets of part {part['name']} do not match its place")
        parts.append((part["name"], b))
        for c in range(b.n_cols):
            us = [b.sources[b.index(r, c)] for r in range(b.n_rows)]
            area = sum(u.length_km * u.width_km for u in us)
            lengths.append(area / sum(u.width_km for u in us))
            columns.append([part["unit_offset"] + u.index for u in us])
        srcs.extend(b.sources)
    lengths = np.array(lengths)
    centre = np.cumsum(lengths) - 0.5 * lengths
    out, col_of = [], {}
    for c, units in enumerate(columns):
        for g in units:
            col_of[g] = c
    for g, u in enumerate(srcs):
        c = col_of[g]
        out.append(UnitSource(**{**asdict(u), "index": g, "col": c, "along_km": round(float(centre[c]), 4),
                                 "corners": u.corners}))
    if len(out) != doc["n_sources"] or len(columns) != doc["n_cols"]:
        raise ValueError(f"{doc['zone']}: the parts give {len(out)} units and {len(columns)} columns")
    return ZoneBasis(zone=doc["zone"], parts=parts, sources=out, columns=columns, col_length_km=lengths,
                     meta={"parts": [p["name"] for p in doc["parts"]], "length_km": round(float(lengths.sum()), 3)})
