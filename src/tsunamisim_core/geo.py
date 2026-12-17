"""Geodesy helpers and the global bathymetry grid used by the forecast engine.

Spherical Earth (R = 6371 km). Longitudes are wrapped to [-180, 180). All functions accept scalars or numpy arrays.
Runtime dependencies: numpy and the standard library only.
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EARTH_RADIUS_KM = 6371.0
_PKG = Path(__file__).resolve().parent


_BATHY_NAME = "global_0p25.npz"


def data_dir() -> Path:
    """The ``data/v1`` folder holding ``bathy/`` and ``forecast_params.json``.

    Order: $TSUNAMISIM_FORECAST_DATA; the session's data root (``paths.data_root()``, i.e. $TSUNAMISIM_DATA or the
    repo) if it has the bathymetry; the repo checkout's data/v1; the copy packaged in the wheel. A test fixture root
    without bathymetry therefore still gets the real grid."""
    env = os.environ.get("TSUNAMISIM_FORECAST_DATA")
    if env:
        return Path(env)
    from .paths import data_root

    cands = [data_root()]
    cands += [_PKG.parents[1] / "data" / "v1", _PKG / "data" / "v1"]
    for cand in cands:
        if (Path(cand) / "bathy" / _BATHY_NAME).exists():
            return Path(cand)
    return _PKG.parents[1] / "data" / "v1"


def cache_dir() -> Path:
    """Where derived caches go: $TSUNAMISIM_CACHE_DIR, else <repo>/raw (git-ignored), else ~/.cache/tsunamisim."""
    env = os.environ.get("TSUNAMISIM_CACHE_DIR")
    if env:
        return Path(env)
    repo = _PKG.parents[1]
    if (repo / "pyproject.toml").exists() and (repo / "src" / "tsunamisim_core").is_dir():
        return repo / "raw"
    return Path.home() / ".cache" / "tsunamisim"


def wrap_lon(lon):
    """Wrap longitude(s) to [-180, 180)."""
    out = (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0
    return float(out) if np.ndim(out) == 0 else out


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    d = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(d) if np.ndim(d) == 0 else d


def angular_distance_deg(lat1, lon1, lat2, lon2):
    """Great-circle distance in degrees of arc."""
    d = np.degrees(np.asarray(haversine_km(lat1, lon1, lat2, lon2)) / EARTH_RADIUS_KM)
    return float(d) if np.ndim(d) == 0 else d


def initial_bearing_deg(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing from point 1 to point 2, degrees clockwise from north in [0, 360)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    b = (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0
    return float(b) if np.ndim(b) == 0 else b


def destination(lat, lon, bearing_deg, dist_km):
    """Point reached from (lat, lon) after dist_km along the initial bearing. Returns (lat, lon)."""
    p1, l1 = np.radians(lat), np.radians(lon)
    th = np.radians(bearing_deg)
    d = np.asarray(dist_km, dtype=np.float64) / EARTH_RADIUS_KM
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(th))
    l2 = l1 + np.arctan2(np.sin(th) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    lat2, lon2 = np.degrees(p2), wrap_lon(np.degrees(l2))
    if np.ndim(lat2) == 0:
        return float(lat2), float(lon2)
    return lat2, lon2


@dataclass(frozen=True)
class BathyGrid:
    """Regular lat/lon grid of elevation (m, positive up; negative = ocean). Row 0 is the southernmost row."""

    z: np.ndarray          # (nlat, nlon) int16
    lat0: float            # centre latitude of row 0
    lon0: float            # centre longitude of column 0
    dlat: float
    dlon: float
    meta: dict
    key: str               # short content hash, used to key caches

    @property
    def nlat(self) -> int:
        return self.z.shape[0]

    @property
    def nlon(self) -> int:
        return self.z.shape[1]

    @functools.cached_property
    def lats(self) -> np.ndarray:
        return self.lat0 + self.dlat * np.arange(self.nlat)

    @functools.cached_property
    def lons(self) -> np.ndarray:
        return self.lon0 + self.dlon * np.arange(self.nlon)

    @functools.cached_property
    def ocean(self) -> np.ndarray:
        return self.z < 0

    @functools.cached_property
    def depth(self) -> np.ndarray:
        """Water depth in m (0 on land), float64."""
        return np.where(self.z < 0, -self.z.astype(np.float64), 0.0)

    def row(self, lat) -> np.ndarray | int:
        i = np.rint((np.asarray(lat, dtype=np.float64) - self.lat0) / self.dlat).astype(np.int64)
        i = np.clip(i, 0, self.nlat - 1)
        return int(i) if np.ndim(i) == 0 else i

    def col(self, lon) -> np.ndarray | int:
        j = np.rint((wrap_lon(lon) - self.lon0) / self.dlon).astype(np.int64) % self.nlon
        return int(j) if np.ndim(j) == 0 else j

    def cells_within(self, lat: float, lon: float, radius_deg: float):
        """(rows, cols, dist_deg) of all cells whose centre lies within radius_deg of arc of (lat, lon)."""
        lat = float(lat)
        lon = float(wrap_lon(lon))
        i0 = max(0, int(np.floor((lat - radius_deg - self.lat0) / self.dlat)))
        i1 = min(self.nlat - 1, int(np.ceil((lat + radius_deg - self.lat0) / self.dlat)))
        if i1 < i0:
            return (np.zeros(0, np.int64),) * 2 + (np.zeros(0),)
        maxlat = min(89.999, max(abs(lat - radius_deg), abs(lat + radius_deg)))
        dlon_span = radius_deg / max(np.cos(np.radians(maxlat)), 1e-3)
        if dlon_span >= 180.0 or abs(lat) + radius_deg >= 89.9:
            js = np.arange(self.nlon)
        else:
            jc = (lon - self.lon0) / self.dlon
            js = np.arange(int(np.floor(jc - dlon_span / self.dlon)), int(np.ceil(jc + dlon_span / self.dlon)) + 1)
            js = np.unique(js % self.nlon)
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), js, indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        d = np.asarray(angular_distance_deg(lat, lon, self.lats[ii], self.lons[jj]))
        keep = d <= radius_deg
        return ii[keep], jj[keep], d[keep]


def _read_npz_deterministic(path: Path) -> dict:
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            with zf.open(name) as f:
                out[name.removesuffix(".npy")] = np.lib.format.read_array(io.BytesIO(f.read()), allow_pickle=False)
    return out


@functools.lru_cache(maxsize=4)
def load_bathy(path: str | None = None) -> BathyGrid:
    """Load the global bathymetry grid (default data/v1/bathy/global_0p25.npz)."""
    p = Path(path) if path else data_dir() / "bathy" / _BATHY_NAME
    arr = _read_npz_deterministic(p)
    z = np.ascontiguousarray(arr["z"]).astype(np.int16, copy=False)
    z.setflags(write=False)
    meta = json.loads(str(arr["meta"])) if "meta" in arr else {}
    key = hashlib.sha256(z.tobytes()).hexdigest()[:12]
    return BathyGrid(z=z, lat0=float(arr["lat0"]), lon0=float(arr["lon0"]), dlat=float(arr["dlat"]),
                     dlon=float(arr["dlon"]), meta=meta, key=key)
