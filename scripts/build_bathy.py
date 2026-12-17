#!/usr/bin/env python3
"""Build the forecast engine's global bathymetry grid: data/v1/bathy/global_0p25.npz.

Source (default, and the one the shipped file was built from): NOAA NGDC ETOPO1 1 arc-minute global relief model,
ice-surface, grid-registered, served by NOAA CoastWatch's ERDDAP mirror (dataset ``etopo180``). ETOPO1 is a U.S.
Government work (public domain). ETOPO 2022 (NCEI THREDDS) was the first choice but its host returned HTTP 503 for
the whole build session (2026-12-16); see docs/forecast-v1.md.

Method (deterministic):
  1. Download ETOPO1 sub-sampled every 3rd node starting at node 1 (a 3 arc-minute lattice, 3600 x 7200 int16) in
     six latitude bands, saved under raw/forecast/ (git-ignored). Downloads are skipped if already present.
  2. Aggregate 5 x 5 sub-samples into each 0.25 degree cell (1440 x 720 cells, centres at -179.875 .. 179.875 and
     -89.875 .. 89.875): a cell is ocean if at least half its sub-samples are below 0 m; an ocean cell stores the
     mean of its ocean sub-samples (at most -1 m), a land cell the mean of its land sub-samples (at least 0 m).
  3. Save int16 metres (negative = ocean) as a compressed npz with the grid geometry and provenance.

Usage: .venv/bin/python scripts/build_bathy.py [--force-download]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "forecast"
OUT = ROOT / "data" / "v1" / "bathy" / "global_0p25.npz"
MANIFEST = ROOT / "data" / "v1" / "manifest.d" / "forecast.json"

UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
ERDDAP = "https://upwell.pfeg.noaa.gov/erddap/griddap/etopo180"
SOURCE = "NOAA NGDC ETOPO1 1 arc-minute global relief model (ice surface, grid-registered), via NOAA CoastWatch ERDDAP etopo180"
SOURCE_URL = ERDDAP + ".html"
LICENCE = "Public domain (U.S. Government work, NOAA NGDC/NCEI); cite Amante & Eakins (2009) NOAA Tech. Memo. NESDIS NGDC-24, doi:10.7289/V5C8276M"

STRIDE = 3          # arc-minutes between sub-samples
OFFSET = 1          # first node index used (so the 5 x 5 sub-samples sit near each cell centre)
NSUB = 5            # sub-samples per cell side: 5 * 3' = 15' = 0.25 deg
NLAT_S = 3600       # sub-sample rows (3' lattice)
NLON_S = 7200
NBANDS = 6


def _fetch(url: str, dest: Path, tries: int = 5) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    delay = 5.0
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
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


def download(force: bool = False) -> list[Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    rows = NLAT_S // NBANDS
    paths = []
    for b in range(NBANDS):
        i0 = OFFSET + STRIDE * rows * b
        i1 = OFFSET + STRIDE * (rows * (b + 1) - 1)
        j0 = OFFSET
        j1 = OFFSET + STRIDE * (NLON_S - 1)
        dest = RAW / f"etopo1_s{STRIDE}o{OFFSET}_band{b}.nc"
        paths.append(dest)
        if dest.exists() and not force:
            continue
        url = f"{ERDDAP}.nc?altitude%5B{i0}:{STRIDE}:{i1}%5D%5B{j0}:{STRIDE}:{j1}%5D"
        print(f"band {b}: {url}")
        _fetch(url, dest)
        time.sleep(2.0)
    return paths


def load_lattice(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import netCDF4  # build-time only

    zs, lats = [], []
    lons = None
    for p in paths:
        with netCDF4.Dataset(p) as ds:
            ds.set_auto_mask(False)
            lat = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
            lon = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
            z = np.asarray(ds.variables["altitude"][:], dtype=np.int32)
        if lat[0] > lat[-1]:
            lat, z = lat[::-1], z[::-1]
        if lons is None:
            lons = lon
        elif not np.allclose(lons, lon):
            raise ValueError("longitude mismatch between bands")
        zs.append(z)
        lats.append(lat)
    lat = np.concatenate(lats)
    z = np.concatenate(zs, axis=0)
    if z.shape != (NLAT_S, NLON_S):
        raise ValueError(f"unexpected lattice shape {z.shape}")
    if np.any(z == 32767):
        raise ValueError("fill values present in the lattice")
    if not np.all(np.diff(lat) > 0):
        raise ValueError("latitudes not ascending")
    return lat, lons, z


def aggregate(z: np.ndarray) -> np.ndarray:
    nlat, nlon = z.shape[0] // NSUB, z.shape[1] // NSUB
    blk = z.reshape(nlat, NSUB, nlon, NSUB).transpose(0, 2, 1, 3).reshape(nlat, nlon, NSUB * NSUB)
    ocean = blk < 0
    n_ocean = ocean.sum(axis=2)
    n_land = NSUB * NSUB - n_ocean
    sum_ocean = np.where(ocean, blk, 0).sum(axis=2)
    sum_land = np.where(~ocean, blk, 0).sum(axis=2)
    is_ocean = n_ocean * 2 >= NSUB * NSUB
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_ocean = np.where(n_ocean > 0, sum_ocean / np.maximum(n_ocean, 1), -1.0)
        mean_land = np.where(n_land > 0, sum_land / np.maximum(n_land, 1), 0.0)
    out = np.where(is_ocean, np.minimum(np.rint(mean_ocean), -1), np.maximum(np.rint(mean_land), 0))
    return out.astype(np.int16)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest_row(path: Path, row: dict) -> None:
    rows = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
    rows = [r for r in rows if r.get("path") != row["path"]]
    rows.append(row)
    rows.sort(key=lambda r: r["path"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(rows, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    paths = download(force=args.force_download)
    lat, lon, z = load_lattice(paths)
    # sanity: the lattice must be the 3' lattice starting at node 1
    assert abs(lat[0] - (-90 + OFFSET / 60)) < 1e-6 and abs(lon[0] - (-180 + OFFSET / 60)) < 1e-6
    grid = aggregate(z)
    nlat, nlon = grid.shape
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # np.savez_compressed writes zip timestamps; write deterministically via a fixed-date zip instead.
    import io
    import zipfile

    arrays = {
        "z": grid,
        "lat0": np.array(-90.0 + 0.125),
        "lon0": np.array(-180.0 + 0.125),
        "dlat": np.array(0.25),
        "dlon": np.array(0.25),
    }
    meta = {
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "licence": LICENCE,
        "method": "ETOPO1 nodes every 3' from node 1; 5x5 sub-samples per 0.25 deg cell; ocean if >=50% of "
        "sub-samples < 0 m; ocean cells = mean ocean depth (<= -1 m), land cells = mean land elevation (>= 0 m)",
        "units": "m, positive up (negative = ocean)",
        "registration": "cell centres at lat0 + i*dlat, lon0 + j*dlon; row 0 = southernmost",
    }
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, arr in list(arrays.items()) + [("meta", np.array(json.dumps(meta, sort_keys=True)))]:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())

    n_ocean = int((grid < 0).sum())
    print(f"wrote {OUT} {OUT.stat().st_size} bytes; grid {nlat}x{nlon}; ocean cells {n_ocean} "
          f"({100 * n_ocean / grid.size:.1f}%); min {grid.min()} max {grid.max()}")
    write_manifest_row(OUT, {
        "path": str(OUT.relative_to(ROOT)),
        "sha256": sha256(OUT),
        "bytes": OUT.stat().st_size,
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "licence": LICENCE,
        "nc": False,
    })


if __name__ == "__main__":
    main()
