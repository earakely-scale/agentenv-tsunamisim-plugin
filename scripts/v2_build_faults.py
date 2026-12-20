#!/usr/bin/env python3
"""Build a V2 fault basis (unit sources on USGS Slab2), check it against Slab2 and plot it (docs/v2/faults.md).

Steps:
  fetch   download Slab2 (USGS ScienceBase item 5aa1b00ee4b0b1c392e86467, ``Slab2Distribute_Mar2018.tar.gz``) into
          raw/v2/slab2/ (git-ignored) if absent, extract the zone's members, and verify them against
          data/v2/faults/slab2_pins.json (``--pin`` writes the pins instead)
  build   build the basis (tsunamisim_v2.faults.build_basis), write data/v2/faults/<zone>.json and the gate report
          data/v2/faults/<zone>_check.json, and plot docs/v2/faults_<zone>.png (land from the 4' V2 grid)
  check   re-run the gate on committed basis files (``--basis NAME``, repeatable) and rewrite their
          data/v2/faults/<name>_check.json; no rebuild, no plot

Slab2: Hayes, G. (2018), Slab2 - A Comprehensive Subduction Zone Geometry Model, U.S. Geological Survey data release,
doi:10.5066/F7PV6JNV; Hayes et al. (2018), Science 362, 58-61. Public domain (U.S. Government work).

Usage: .venv/bin/python -I scripts/v2_build_faults.py [fetch [--pin]] [build] [--no-plot] [--rows N --name NAME]
       [--zone ZONE [--double-rows]]
       .venv/bin/python -I scripts/v2_build_faults.py check --basis NAME [--basis NAME ...]

``--rows N`` fixes the number of rows (default: the median trace length / 25 km, i.e. 7) and ``--name`` names the
files of such a variant: ``--rows 14 --name kuril_kamchatka_r14`` gives the 25 x 12.5 km basis whose rows are the
exact halves of the default's (docs/v2/greens.md, projection gate).

``--zone`` picks a zone of ``faults.ZONES`` (default kuril_kamchatka). ``--double-rows`` builds the zone's adopted M3
basis: twice the default row count, named ``<zone>_r<rows>`` (docs/v2/faults.md, "M3 zones"). ``fetch --pin`` adds the
zone's three Slab2 grids to the pins file and keeps the other zones' pins.

cascadia_north uses McCrory et al. (2012), USGS Data Series 633 v1.2 (doi:10.3133/ds633; public domain), not Slab2:
``fetch --zone cascadia_north`` downloads https://pubs.usgs.gov/ds/633/DS633_Data.zip into raw/v2/mccrory2012/, extracts
the Modeled grid and verifies it against data/v2/faults/mccrory2012_pins.json (``--pin`` writes them).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import struct
import sys
import tarfile
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v2 import faults as F
from tsunamisim_v2.swe import load_grid

UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
SB_ITEM = "https://www.sciencebase.gov/catalog/item/5aa1b00ee4b0b1c392e86467"
TAR_URL = ("https://www.sciencebase.gov/catalog/file/get/5aa1b00ee4b0b1c392e86467?f=__disk__d5%2F91%2F39%2F"
           "d591399bf4f249ab49ffec8a366e5070fe96e0ba")
TAR_NAME = "Slab2Distribute_Mar2018.tar.gz"
RAW = ROOT / "raw" / "v2" / "slab2"
LICENCE = "Public domain (U.S. Government work; USGS data release doi:10.5066/F7PV6JNV, Slab2, Hayes 2018)"
CITATION = ("Hayes, G., 2018, Slab2 - A Comprehensive Subduction Zone Geometry Model: U.S. Geological Survey data "
            "release, https://doi.org/10.5066/F7PV6JNV; Hayes, G.P., Moore, G.L., Portner, D.E., Hearne, M., Flamme, "
            "H., Furtney, M., Smoczyk, G.M. (2018), Slab2, a comprehensive subduction zone geometry model, Science "
            "362, 58-61, doi:10.1126/science.aat4723")
KINDS = ("dep", "dip", "str")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def members(cfg: F.BasisConfig) -> list[str]:
    return [f"Slab2Distribute_Mar2018/Slab2_TXT/{cfg.slab_file(k)}" for k in KINDS]


MCC_URL = "https://pubs.usgs.gov/ds/633/DS633_Data.zip"
MCC_ZIP = "DS633_Data.zip"
MCC_CITATION = ("McCrory, P.A., Blair, J.L., Waldhauser, F., and Oppenheimer, D.H., 2012, Juan de Fuca slab geometry and "
                "its relation to Wadati-Benioff zone seismicity: Journal of Geophysical Research, v. 117, B09306, "
                "doi:10.1029/2012JB009407; grid from Blair, J.L., McCrory, P.A., Oppenheimer, D.H., and Waldhauser, F., "
                "2011, revised 2013, A Geo-referenced 3D model of the Juan de Fuca Slab and associated seismicity: U.S. "
                "Geological Survey Data Series 633, v.1.2, https://pubs.usgs.gov/ds/633/, doi:10.3133/ds633")
MCC_LICENCE = ("Public domain: U.S. Government work (USGS Data Series 633). Its metadata states no access or use "
               "constraints beyond the standard USGS disclaimer and the note on trade names.")


def fetch_mccrory(pin: bool) -> None:
    """McCrory et al. (2012), USGS DS 633 v1.2: download the data zip into raw/v2/mccrory2012/ (git-ignored) if absent,
    extract the Modeled grid, and verify (or with ``pin`` write) data/v2/faults/mccrory2012_pins.json."""
    F.MCCRORY_DIR.mkdir(parents=True, exist_ok=True)
    z = F.MCCRORY_DIR / MCC_ZIP
    if not z.exists():
        print(f"downloading {MCC_URL}", file=sys.stderr)
        req = urllib.request.Request(MCC_URL, headers={"User-Agent": UA})
        tmp = z.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(z)
    m = F.MCCRORY_GRID
    if not (F.MCCRORY_DIR / m).exists():
        with zipfile.ZipFile(z) as zf:
            zf.extract(m, F.MCCRORY_DIR)
    pins = {"source": "USGS Data Series 633 v1.2 (McCrory et al. 2012 Juan de Fuca slab model)",
            "doi": "10.3133/ds633", "licence": MCC_LICENCE, "citation": MCC_CITATION,
            "grid": "Modeled (GMT Surface, smoothed; 5-minute; the DS 633 alternative 'Drafted' grid is not used)",
            "archive": {"name": MCC_ZIP, "url": MCC_URL, "bytes": z.stat().st_size, "sha256": sha256(z),
                        "path": str(z.relative_to(ROOT))},
            "files": [{"name": Path(m).name, "member": m, "bytes": (F.MCCRORY_DIR / m).stat().st_size,
                       "sha256": sha256(F.MCCRORY_DIR / m)}]}
    if pin:
        F.MCCRORY_PINS.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")
        print(f"pinned -> {F.MCCRORY_PINS.relative_to(ROOT)}")
        return
    old = json.loads(F.MCCRORY_PINS.read_text())
    if old["archive"]["sha256"] != pins["archive"]["sha256"]:
        sys.exit(f"{z}: sha256 {pins['archive']['sha256']} != pin {old['archive']['sha256']}")
    print(json.dumps(F.verify_slab_pins(F.CASCADIA_NORTH), indent=1))


def fetch(cfg: F.BasisConfig, pin: bool) -> None:
    if cfg.slab_model == "mccrory2012":
        fetch_mccrory(pin)
        return
    RAW.mkdir(parents=True, exist_ok=True)
    tar = RAW / TAR_NAME
    if not tar.exists():
        print(f"downloading {TAR_URL}", file=sys.stderr)
        req = urllib.request.Request(TAR_URL, headers={"User-Agent": UA})
        tmp = tar.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(tar)
    want = members(cfg)
    with tarfile.open(tar) as tf:
        for m in want:
            if not (RAW / m).exists():
                tf.extract(m, RAW, filter="data")
    rows = [{"name": Path(m).name, "member": m, "bytes": (RAW / m).stat().st_size, "sha256": sha256(RAW / m)}
            for m in want]
    pins = {"source": "USGS Slab2 (ScienceBase)", "item": SB_ITEM, "doi": "10.5066/F7PV6JNV",
            "licence": LICENCE, "citation": CITATION,
            "archive": {"name": TAR_NAME, "url": TAR_URL, "bytes": tar.stat().st_size, "sha256": sha256(tar),
                        "path": str(tar.relative_to(ROOT))},
            "files": rows}
    if pin:
        F.SLAB2_PINS.parent.mkdir(parents=True, exist_ok=True)
        if F.SLAB2_PINS.exists():                     # keep the other slabs' pins
            keep = [f for f in json.loads(F.SLAB2_PINS.read_text())["files"] if f["name"] not in {r["name"] for r in rows}]
            pins["files"] = sorted(keep + rows, key=lambda f: f["name"])
        F.SLAB2_PINS.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")
        print(f"pinned {len(rows)} files -> {F.SLAB2_PINS.relative_to(ROOT)}")
        return
    old = json.loads(F.SLAB2_PINS.read_text())
    if old["archive"]["sha256"] != pins["archive"]["sha256"]:
        sys.exit(f"{tar}: sha256 {pins['archive']['sha256']} != pin {old['archive']['sha256']}")
    print(json.dumps(F.verify_slab_pins(cfg), indent=1))


# ------------------------------------------------------------------ plot (numpy + zlib PNG writer, no matplotlib)

def _png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[j].astype(np.uint8).tobytes() for j in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _depth_colour(z: float, zmax: float = 60.0) -> tuple[int, int, int]:
    # yellow (shallow) -> red -> dark purple (deep)
    stops = [(0.0, (255, 237, 160)), (0.35, (253, 141, 60)), (0.7, (189, 0, 38)), (1.0, (63, 0, 90))]
    f = min(1.0, max(0.0, z / zmax))
    for (f0, c0), (f1, c1) in itertools.pairwise(stops):
        if f <= f1:
            t = (f - f0) / (f1 - f0)
            return tuple(round(c0[k] + t * (c1[k] - c0[k])) for k in range(3))
    return stops[-1][1]


def plot(basis: F.Basis, path: Path, grid_path: Path, box=(138.0, 168.0, 38.0, 58.0), px_per_deg: float = 30.0):
    lon_w, lon_e, lat_s, lat_n = box
    kx = math.cos(math.radians(0.5 * (lat_s + lat_n)))
    W = round((lon_e - lon_w) * kx * px_per_deg)
    H = round((lat_n - lat_s) * px_per_deg)
    xs = lon_w + (np.arange(W) + 0.5) / (kx * px_per_deg)
    ys = lat_n - (np.arange(H) + 0.5) / px_per_deg
    img = np.zeros((H, W, 3))
    if grid_path.exists():
        g = load_grid(grid_path)
        ii = np.clip(np.rint((xs - g.lon0) / g.d).astype(int), 0, g.nx - 1)
        jj = np.clip(np.rint((ys - g.lat0) / g.d).astype(int), 0, g.ny - 1)
        z = g.z[jj[:, None], ii[None, :]]
        sea = np.clip(-z / 9000.0, 0.0, 1.0)[..., None]
        img = np.where(z[..., None] > 0, np.array([200, 200, 196]), (1 - sea) * np.array([222, 235, 247]) +
                       sea * np.array([66, 114, 170]))
    else:
        img[...] = (222, 235, 247)

    def to_px(lat, lon):
        return (lon - lon_w) * kx * px_per_deg, (lat_n - lat) * px_per_deg

    X, Y = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    for u in basis.sources:
        pts = [to_px(c[0], c[1]) for c in u.corners]
        x0, x1 = int(max(0, min(p[0] for p in pts))), int(min(W - 1, max(p[0] for p in pts)) + 1)
        y0, y1 = int(max(0, min(p[1] for p in pts))), int(min(H - 1, max(p[1] for p in pts)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        sx, sy = X[y0:y1, x0:x1], Y[y0:y1, x0:x1]
        inside = np.ones(sx.shape, dtype=bool)
        signs = []
        for k in range(4):
            (ax, ay), (bx, by) = pts[k], pts[(k + 1) % 4]
            signs.append((bx - ax) * (sy - ay) - (by - ay) * (sx - ax))
        pos = np.all([s >= 0 for s in signs], axis=0)
        neg = np.all([s <= 0 for s in signs], axis=0)
        inside = pos | neg
        img[y0:y1, x0:x1][inside] = _depth_colour(u.depth_km)
    for u in basis.sources:                      # outlines
        pts = [to_px(c[0], c[1]) for c in u.corners]
        for k in range(4):
            (ax, ay), (bx, by) = pts[k], pts[(k + 1) % 4]
            n = int(max(abs(bx - ax), abs(by - ay))) + 2
            for t in np.linspace(0, 1, n):
                px, py = int(ax + t * (bx - ax)), int(ay + t * (by - ay))
                if 0 <= px < W and 0 <= py < H:
                    img[py, px] = (40, 40, 40)
    # graticule every 5 degrees
    for lon in np.arange(math.ceil(lon_w / 5) * 5, lon_e + 1e-9, 5.0):
        px = int(to_px(lat_s, lon)[0])
        if 0 <= px < W:
            img[::3, px] = (120, 120, 120)
    for lat in np.arange(math.ceil(lat_s / 5) * 5, lat_n + 1e-9, 5.0):
        py = int(to_px(lat, lon_w)[1])
        if 0 <= py < H:
            img[py, ::3] = (120, 120, 120)
    # depth legend (0-60 km) in the lower right
    for k in range(120):
        img[H - 30:H - 14, W - 140 + k] = _depth_colour(60.0 * k / 119)
    _png(path, img)


def plot_box(basis: F.Basis, pad: float = 3.0) -> tuple[float, float, float, float]:
    lats = [c[0] for u in basis.sources for c in u.corners]
    lons = [c[1] for u in basis.sources for c in u.corners]
    return (math.floor(min(lons) - pad), math.ceil(max(lons) + pad), math.floor(min(lats) - pad),
            math.ceil(max(lats) + pad))


def write_check(name: str, basis: F.Basis, slab: F.SlabGrid, dipg: F.SlabGrid, strg: F.SlabGrid) -> dict:
    """The gate of a basis file -> data/v2/faults/<name>_check.json."""
    chk = F.check_basis(basis, slab, dipg, strg)
    chk["basis_sha256"] = sha256(F.basis_path(name))
    if basis.config.slab_model == "mccrory2012":
        chk["mccrory2012"] = {r["name"]: r["sha256"] for r in json.loads(F.MCCRORY_PINS.read_text())["files"]}
    else:
        chk["slab2"] = {r["name"]: r["sha256"] for r in json.loads(F.SLAB2_PINS.read_text())["files"]
                        if r["name"].startswith(f"{basis.config.slab}_slab2_")}
    cp = F.BASIS_DIR / f"{name}_check.json"
    cp.write_text(json.dumps(chk, indent=1, sort_keys=True) + "\n")
    return chk


def check(name: str) -> None:
    """Re-run the gate on a committed basis file (no rebuild, no plot)."""
    basis = F.load_basis(name)
    cfg = basis.config
    F.verify_slab_pins(cfg)
    if cfg.join_zone is not None:
        F.verify_slab_pins(F.ZONES[cfg.join_zone])
    chk = write_check(name, basis, *(F.load_slab(cfg, k) for k in KINDS))
    print(json.dumps({"basis": name, "pass": chk["pass"], "worst_km": chk["worst_km"],
                      "strike_minus_slab2_deg": chk["strike_minus_slab2_deg"]}))


def build(cfg: F.BasisConfig, do_plot: bool, n_rows: int | None = None, name: str | None = None,
          double_rows: bool = False) -> None:
    F.verify_slab_pins(cfg)
    if cfg.join_zone is not None:                # the first profile is traced on the joined zone's slab
        F.verify_slab_pins(F.ZONES[cfg.join_zone])
    slab = F.load_slab(cfg)
    dipg = F.load_slab(cfg, "dip")
    strg = F.load_slab(cfg, "str")
    if double_rows:
        n_rows = 2 * F.build_basis(slab, cfg).n_rows
        name = name or F.m3_basis_name(cfg.zone, n_rows)
    basis = F.build_basis(slab, cfg, n_rows=n_rows)
    name = name or cfg.zone
    p = F.write_basis(basis, F.basis_path(name))
    chk = write_check(name, basis, slab, dipg, strg)
    print(json.dumps({"basis": str(p.relative_to(ROOT)), "sha256": chk["basis_sha256"], "n": basis.n,
                      "rows": basis.n_rows, "cols": basis.n_cols, "pass": chk["pass"], "worst_km": chk["worst_km"]}))
    if do_plot:
        out = ROOT / "docs" / "v2" / f"faults_{name}.png"
        box = (138.0, 168.0, 38.0, 58.0) if cfg.zone == F.KURIL_KAMCHATKA.zone else plot_box(basis)
        plot(basis, out, ROOT / "raw" / "v2" / "grids" / "pacific_4m.npz", box=box)
        print(f"plot -> {out.relative_to(ROOT)} ({out.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", default=["build"], choices=["fetch", "build", "check"])
    ap.add_argument("--pin", action="store_true", help="fetch: write the pins instead of verifying them")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--rows", type=int, default=None, help="build: number of rows (default: from the 25 km target)")
    ap.add_argument("--name", default=None, help="build: file name of the basis (default: the zone)")
    ap.add_argument("--zone", default=F.KURIL_KAMCHATKA.zone, choices=sorted(F.ZONES))
    ap.add_argument("--basis", action="append", default=[],
                    help="check: basis file name in data/v2/faults/ (repeatable)")
    ap.add_argument("--double-rows", action="store_true",
                    help="build: twice the default row count, named <zone>_r<rows> (the adopted M3 basis)")
    a = ap.parse_args()
    cfg = F.ZONES[a.zone]
    if "fetch" in a.steps:
        fetch(cfg, a.pin)
    if "build" in a.steps:
        build(cfg, not a.no_plot, a.rows, a.name, a.double_rows)
    if "check" in a.steps:
        for name in a.basis:
            check(name)


if __name__ == "__main__":
    main()
