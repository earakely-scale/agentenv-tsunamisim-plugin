#!/usr/bin/env python3
"""Build a V2 bathymetry grid for the linear long-wave solver from NOAA NCEI ETOPO 2022 (15 arc-second, surface).

The grid covers a lon/lat box (default the Pacific domain: 110E to 65W, 62S to 65N) at ``--res`` arc-minutes. Each
model cell is the mean of ``--sub`` x ``--sub`` ETOPO 2022 15" cells sampled evenly inside it (stride 4*res/sub
cells; the sample pattern is centred to within 7.5"), land and sea alike, so the solver decides what is wet. The
15" cells are read from NOAA CoastWatch's ERDDAP mirror (dataset ``ETOPO_2022_v1_15s``, the same mirror as V1's
build_bathy.py, whose NCEI origin servers failed on 2026-12-16/17) in latitude bands, one request per band and
longitude piece (the box may cross 180 degrees).

Outputs (all git-ignored):
  raw/v2/etopo2022/<tag>/band<k>_<piece>.nc     downloaded lattice, skipped if present
  raw/v2/grids/<name>.npz                       float32 elevation (m, positive up), rows south to north, with
                                                lon0/lat0 (first cell centre), d (deg) and provenance metadata,
                                                written as a fixed-date zip so a rebuild is byte-identical
and a JSON summary on stdout with every file's sha256.

Reproducibility. The grid's ``meta`` records a sha256 of each downloaded band's decoded data (latitude, longitude and
elevation arrays as served), not of the netCDF file: ERDDAP stamps every response with the request time in its
global ``history`` attribute, so two downloads of the same data differ in bytes. With that, the grid file depends
only on the data and on the numpy ``.npy`` format and zlib deflate output; it is byte-identical on macOS (Python
3.11.9, numpy 2.4.6, zlib 1.2.12) and Ubuntu 24.04 (Python 3.12.3, numpy 2.4.6, zlib 1.3). ``z_sha256`` on stdout
(the float32 elevation array's bytes) identifies the grid independently of the container.

ETOPO 2022: NOAA National Centers for Environmental Information (2022), ETOPO 2022 15 Arc-Second Global Relief
Model, doi:10.25921/fd45-gt74. Public domain (U.S. Government work).

Usage: .venv/bin/python -I scripts/v2_build_bathy.py [--res 4] [--sub 2] [--west 110 --east 295 --south -62
       --north 65] [--name pacific_4m]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "v2" / "etopo2022"
GRIDS = ROOT / "raw" / "v2" / "grids"
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s"
UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
N15 = 240           # 15" cells per degree
NLAT15, NLON15 = 180 * N15, 360 * N15
SOURCE = ("NOAA NCEI ETOPO 2022 v1 15 arc-second global relief model (surface, cell-centred, EGM2008 heights), via "
          "NOAA CoastWatch ERDDAP ETOPO_2022_v1_15s")
LICENCE = ("Public domain (U.S. Government work, NOAA NCEI); cite NOAA National Centers for Environmental Information "
           "(2022), ETOPO 2022 15 Arc-Second Global Relief Model, doi:10.25921/fd45-gt74")


def _fetch(url: str, dest: Path, tries: int = 5) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    delay = 5.0
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=900) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:  # pragma: no cover - network
            print(f"  attempt {attempt} failed: {e}", file=sys.stderr)
            if attempt == tries:
                raise
            time.sleep(delay)
            delay *= 2


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(res_min: float, sub: int, west: float, east: float, south: float, north: float) -> dict:
    """Index arithmetic for the request: model cells of n = 4*res 15" cells, sub x sub samples each."""
    n = round(res_min * 4)
    if abs(n - res_min * 4) > 1e-9 or n < 1:
        raise ValueError("--res must be a multiple of 0.25 arc-minute")
    if n % sub:
        raise ValueError(f"--sub {sub} must divide the {n} 15-arc-second cells per model cell")
    stride = n // sub
    off = stride // 2            # samples at off, off+stride, ...: centred to within half a 15" cell
    res_deg = res_min / 60.0
    nx = round((east - west) / res_deg)
    ny = round((north - south) / res_deg)
    for v, name in ((west, "west"), (east, "east"), (south, "south"), (north, "north")):
        if abs(round(v / res_deg) - v / res_deg) > 1e-6:
            raise ValueError(f"--{name} must be a multiple of the resolution")
    i_w = round((west + 180.0) * N15) % NLON15      # first 15" cell of the box (lon)
    j_s = round((south + 90.0) * N15)               # first 15" cell of the box (lat)
    return {"n": n, "sub": sub, "stride": stride, "off": off, "nx": nx, "ny": ny, "res_deg": res_deg,
            "i_w": i_w, "j_s": j_s, "west": west, "south": south}


def lon_pieces(p: dict) -> list[tuple[int, int, int]]:
    """[(first sample col, last sample col, number of samples)] in ERDDAP lon indices, split at 180 degrees."""
    ns = p["nx"] * p["sub"]
    first = p["i_w"] + p["off"]
    cols = (first + p["stride"] * np.arange(ns)) % NLON15
    pieces = []
    start = 0
    for k in range(1, ns + 1):
        if k == ns or cols[k] < cols[k - 1]:
            pieces.append((int(cols[start]), int(cols[k - 1]), k - start))
            start = k
    return pieces


def download(p: dict, tag: str, nbands: int, force: bool) -> list[list[Path]]:
    d = RAW / tag
    d.mkdir(parents=True, exist_ok=True)
    rows_s = p["ny"] * p["sub"]
    per = -(-rows_s // nbands)
    out = []
    for b in range(nbands):
        r0, r1 = b * per, min(rows_s, (b + 1) * per) - 1
        if r0 > r1:
            break
        j0 = p["j_s"] + p["off"] + p["stride"] * r0
        j1 = p["j_s"] + p["off"] + p["stride"] * r1
        band = []
        for k, (c0, c1, _) in enumerate(lon_pieces(p)):
            dest = d / f"band{b}_{k}.nc"
            band.append(dest)
            if dest.exists() and not force:
                continue
            url = f"{ERDDAP}.nc?z%5B{j0}:{p['stride']}:{j1}%5D%5B{c0}:{p['stride']}:{c1}%5D"
            print(f"band {b} piece {k}: {url}", file=sys.stderr)
            _fetch(url, dest)
            time.sleep(1.0)
        out.append(band)
    return out


def data_sha256(*arrays: np.ndarray) -> str:
    """sha256 over each array's dtype, shape and C-order bytes: a hash of the data, not of the file holding it."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load(paths: list[list[Path]], p: dict, data_hashes: dict | None = None) -> np.ndarray:
    import netCDF4  # build-time only

    rows = []
    for band in paths:
        parts = []
        for f in band:
            with netCDF4.Dataset(f) as ds:
                ds.set_auto_mask(False)
                lat_raw = np.asarray(ds.variables["latitude"][:])
                lon_raw = np.asarray(ds.variables["longitude"][:])
                z_raw = np.asarray(ds.variables["z"][:])
            if data_hashes is not None:
                data_hashes[f.stem] = data_sha256(lat_raw, lon_raw, z_raw)
            lat = lat_raw.astype(np.float64)
            z = z_raw.astype(np.float64)
            if lat.size > 1 and lat[0] > lat[-1]:
                z = z[::-1]
            parts.append(z)
        rows.append(np.concatenate(parts, axis=1))
    z = np.concatenate(rows, axis=0)
    want = (p["ny"] * p["sub"], p["nx"] * p["sub"])
    if z.shape != want:
        raise ValueError(f"lattice shape {z.shape}, expected {want}")
    if not np.all(np.isfinite(z)) or np.any(np.abs(z) > 12000):
        raise ValueError("fill or non-finite values in the lattice")
    return z


def aggregate(z: np.ndarray, sub: int) -> np.ndarray:
    ny, nx = z.shape[0] // sub, z.shape[1] // sub
    return z.reshape(ny, sub, nx, sub).mean(axis=(1, 3))


def write_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=float, default=4.0, help="cell size, arc-minutes (multiple of 0.25)")
    ap.add_argument("--sub", type=int, default=2, help="samples per cell side averaged into each cell")
    ap.add_argument("--west", type=float, default=110.0)
    ap.add_argument("--east", type=float, default=295.0)
    ap.add_argument("--south", type=float, default=-62.0)
    ap.add_argument("--north", type=float, default=65.0)
    ap.add_argument("--bands", type=int, default=8)
    ap.add_argument("--name", default=None)
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()
    p = plan(args.res, args.sub, args.west, args.east, args.south, args.north)
    tag = (f"r{args.res:g}m_s{args.sub}_w{args.west:g}_e{args.east:g}_s{args.south:g}_n{args.north:g}"
           .replace("-", "m"))
    paths = download(p, tag, args.bands, args.force_download)
    data_hashes: dict[str, str] = {}
    z = aggregate(load(paths, p, data_hashes), args.sub).astype(np.float32)
    name = args.name or f"pacific_{args.res:g}m"
    out = GRIDS / f"{name}.npz"
    meta = {"source": SOURCE, "source_url": ERDDAP + ".html", "licence": LICENCE,
            "method": f"mean of {args.sub}x{args.sub} ETOPO 2022 15\" cells per {args.res:g}' cell "
                      f"(stride {p['stride']}, offset {p['off']}), land and sea alike",
            "units": "m, positive up", "registration": "cell centres at lat0 + j*d, lon0 + i*d; row 0 = south",
            "raw_data_sha256": dict(sorted(data_hashes.items()))}
    res_deg = p["res_deg"]
    write_npz(out, {"z": z, "lon0": np.array(args.west + 0.5 * res_deg), "lat0": np.array(args.south + 0.5 * res_deg),
                    "d": np.array(res_deg), "meta": np.array(json.dumps(meta, sort_keys=True))})
    wet = int((z < 0).sum())
    print(json.dumps({"grid": str(out.relative_to(ROOT)), "sha256": sha256(out), "bytes": out.stat().st_size,
                      "z_sha256": data_sha256(z),
                      "raw_file_bytes_sha256": {str(f.relative_to(ROOT)): sha256(f) for band in paths for f in band},
                      "shape": list(z.shape), "wet_cells": wet, "min_m": float(z.min()), "max_m": float(z.max()),
                      **meta}, indent=1))


if __name__ == "__main__":
    main()
