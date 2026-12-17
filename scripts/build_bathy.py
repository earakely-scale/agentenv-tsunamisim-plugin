#!/usr/bin/env python3
"""Build the forecast engine's global bathymetry grid: data/v1/bathy/global_0p25.npz.

Source (default since 2026-12-17, ``--source etopo2022``): NOAA NCEI ETOPO 2022 v1, the 15 arc-second global relief
model (surface elevation, cell-centred, heights relative to EGM2008), served by NOAA CoastWatch's ERDDAP mirror
(dataset ``ETOPO_2022_v1_15s``). NCEI's own THREDDS server (www.ngdc.noaa.gov) returned HTTP 503 on 2026-12-16
and timed out on 2026-12-17, and its HTTP download directory returned 404, so the ERDDAP mirror is used; see
docs/forecast-v1.md.
The previous source, NOAA NGDC ETOPO1 (1 arc-minute, ice surface, grid-registered; ERDDAP ``etopo180``), stays
available with ``--source etopo1``. Both are U.S. Government works (public domain).

Method (deterministic):
  1. Download a 3 arc-minute lattice (3600 x 7200 nodes) in six latitude bands, saved under raw/forecast/
     (git-ignored); downloads are skipped if already present. ETOPO 2022: every 12th 15-arc-second cell starting at
     cell 6, so the 5 x 5 sub-samples of each 0.25 degree cell sit symmetrically around its centre (7.5 arc-seconds
     off). ETOPO1: every 3rd node starting at node 1.
  2. Aggregate 5 x 5 sub-samples into each 0.25 degree cell (1440 x 720 cells, centres at -179.875 .. 179.875 and
     -89.875 .. 89.875): a cell is ocean if at least half its sub-samples are below 0 m; an ocean cell stores the
     mean of its ocean sub-samples (at most -1 m), a land cell the mean of its land sub-samples (at least 0 m).
  3. Save int16 metres (negative = ocean) as a compressed npz with the grid geometry and provenance.

Usage: .venv/bin/python scripts/build_bathy.py [--source etopo2022|etopo1] [--force-download]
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

# Each source: ERDDAP dataset, variable, lattice stride/offset in source nodes, the expected first lattice
# coordinate (degrees), provenance strings.
SOURCES = {
    "etopo2022": {
        "erddap": "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s",
        "var": "z",
        "stride": 12,          # 12 x 15" = 3'
        "offset": 6,           # cells 6, 18, 30, 42, 54 of each 60-cell (0.25 deg) block
        "first_deg": -90.0 + 6.5 / 240.0,   # cell-centred: cell i at -90 + (i + 0.5) * 15"
        "raw_name": "etopo2022_15s_s12o6_band{b}.nc",
        "source": "NOAA NCEI ETOPO 2022 v1 15 arc-second global relief model (surface, cell-centred, EGM2008 heights), "
                  "via NOAA CoastWatch ERDDAP ETOPO_2022_v1_15s",
        "licence": "Public domain (U.S. Government work, NOAA NCEI); cite NOAA National Centers for Environmental "
                   "Information (2022), ETOPO 2022 15 Arc-Second Global Relief Model, doi:10.25921/fd45-gt74",
        "method": "ETOPO 2022 15\" cells every 12th (3') from cell 6; 5x5 sub-samples per 0.25 deg cell; ocean if "
                  ">=50% of sub-samples < 0 m; ocean cells = mean ocean depth (<= -1 m), land cells = mean land "
                  "elevation (>= 0 m)",
    },
    "etopo1": {
        "erddap": "https://upwell.pfeg.noaa.gov/erddap/griddap/etopo180",
        "var": "altitude",
        "stride": 3,           # 3 x 1' = 3'
        "offset": 1,
        "first_deg": -90.0 + 1 / 60.0,      # grid-registered: node i at -90 + i * 1'
        "raw_name": "etopo1_s3o1_band{b}.nc",
        "source": "NOAA NGDC ETOPO1 1 arc-minute global relief model (ice surface, grid-registered), via NOAA "
                  "CoastWatch ERDDAP etopo180",
        "licence": "Public domain (U.S. Government work, NOAA NGDC/NCEI); cite Amante & Eakins (2009) NOAA Tech. "
                   "Memo. NESDIS NGDC-24, doi:10.7289/V5C8276M",
        "method": "ETOPO1 nodes every 3' from node 1; 5x5 sub-samples per 0.25 deg cell; ocean if >=50% of "
                  "sub-samples < 0 m; ocean cells = mean ocean depth (<= -1 m), land cells = mean land elevation "
                  "(>= 0 m)",
    },
}
DEFAULT_SOURCE = "etopo2022"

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


def download(src: dict, force: bool = False) -> list[Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    rows = NLAT_S // NBANDS
    stride, offset = src["stride"], src["offset"]
    paths = []
    for b in range(NBANDS):
        i0 = offset + stride * rows * b
        i1 = offset + stride * (rows * (b + 1) - 1)
        j0 = offset
        j1 = offset + stride * (NLON_S - 1)
        dest = RAW / src["raw_name"].format(b=b)
        paths.append(dest)
        if dest.exists() and not force:
            continue
        url = f"{src['erddap']}.nc?{src['var']}%5B{i0}:{stride}:{i1}%5D%5B{j0}:{stride}:{j1}%5D"
        print(f"band {b}: {url}")
        _fetch(url, dest)
        time.sleep(2.0)
    return paths


def load_lattice(paths: list[Path], var: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import netCDF4  # build-time only

    zs, lats = [], []
    lons = None
    for p in paths:
        with netCDF4.Dataset(p) as ds:
            ds.set_auto_mask(False)
            lat = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
            lon = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
            z = np.asarray(ds.variables[var][:], dtype=np.float64)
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
    if np.any(z == 32767) or not np.all(np.isfinite(z)) or np.any(np.abs(z) > 12000):
        raise ValueError("fill or non-finite values present in the lattice")
    if not np.all(np.diff(lat) > 0):
        raise ValueError("latitudes not ascending")
    return lat, lons, z


def aggregate(z: np.ndarray) -> np.ndarray:
    nlat, nlon = z.shape[0] // NSUB, z.shape[1] // NSUB
    blk = z.reshape(nlat, NSUB, nlon, NSUB).transpose(0, 2, 1, 3).reshape(nlat, nlon, NSUB * NSUB)
    ocean = blk < 0
    n_ocean = ocean.sum(axis=2)
    n_land = NSUB * NSUB - n_ocean
    sum_ocean = np.where(ocean, blk, 0).sum(axis=2, dtype=np.float64)
    sum_land = np.where(~ocean, blk, 0).sum(axis=2, dtype=np.float64)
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
    ap.add_argument("--source", choices=sorted(SOURCES), default=DEFAULT_SOURCE)
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()
    src = SOURCES[args.source]

    paths = download(src, force=args.force_download)
    lat, lon, z = load_lattice(paths, src["var"])
    # sanity: the lattice must be the 3' lattice starting at the source's first sub-sample node
    first = src["first_deg"]
    assert abs(lat[0] - first) < 1e-6, (lat[0], first)
    assert abs(lon[0] - (-180.0 + (first + 90.0))) < 1e-6, (lon[0], first)
    assert np.allclose(np.diff(lat), 0.05) and np.allclose(np.diff(lon), 0.05)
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
    source_url = src["erddap"] + ".html"
    meta = {
        "source": src["source"],
        "source_url": source_url,
        "licence": src["licence"],
        "method": src["method"],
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
        "source": src["source"],
        "source_url": source_url,
        "licence": src["licence"],
        "nc": False,
    })


if __name__ == "__main__":
    main()
