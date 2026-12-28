"""Small geometry and file helpers for V3 M2 (stdlib and numpy only): Japanese standard grid squares, web-mercator
tiles, a PNG decoder for map tiles, a dBASE reader, point-in-polygon and an xlsx sheet reader."""
from __future__ import annotations

import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import numpy as np

EARTH_R_KM = 6371.0088


# --- Japanese standard grid squares (JIS X 0410) -----------------------------------------------------------------

def mesh_bbox(code: str) -> tuple[float, float, float, float]:
    """(lat0, lon0, lat1, lon1) of a first (4-digit), second (6), third (8, 1 km) or half (9, 500 m) grid square."""
    c = str(code)
    lat, lon = int(c[:2]) / 1.5, int(c[2:4]) + 100.0
    dlat, dlon = 2 / 3, 1.0
    if len(c) >= 6:
        dlat, dlon = dlat / 8, dlon / 8
        lat, lon = lat + int(c[4]) * dlat, lon + int(c[5]) * dlon
    if len(c) >= 8:
        dlat, dlon = dlat / 10, dlon / 10
        lat, lon = lat + int(c[6]) * dlat, lon + int(c[7]) * dlon
    if len(c) >= 9:
        q = int(c[8])
        if q not in (1, 2, 3, 4):
            raise ValueError(f"bad half-mesh digit in {c}")
        dlat, dlon = dlat / 2, dlon / 2
        lat += dlat * (q >= 3)
        lon += dlon * (q in (2, 4))
    return lat, lon, lat + dlat, lon + dlon


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def unit_xyz(lat, lon) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


# --- web-mercator tiles ---------------------------------------------------------------------------------------------

def global_px(lat, lon, z: int):
    """Global pixel coordinates (x, y; floats) of a point at zoom z with 256-pixel tiles."""
    n = 256 * 2 ** z
    la = np.radians(np.asarray(lat, float))
    x = (np.asarray(lon, float) + 180.0) / 360.0 * n
    y = (1.0 - np.arcsinh(np.tan(la)) / math.pi) / 2.0 * n
    return x, y


def px_size_m(lat: float, z: int) -> float:
    return 2 * math.pi * EARTH_R_KM * 1000 * math.cos(math.radians(lat)) / (256 * 2 ** z)


def tile_bounds(x: int, y: int, z: int) -> tuple[float, float, float, float]:
    """(south, west, north, east) of a tile."""
    n = 2 ** z

    def lat(yy):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / n))))
    return lat(y + 1), x / n * 360 - 180, lat(y), (x + 1) / n * 360 - 180


def decode_png(data: bytes) -> np.ndarray:
    """RGBA uint8 array of an 8-bit, non-interlaced PNG (colour types 2, 3 and 6)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, plte, trns = 8, [], None, None
    w = h = depth = ctype = interlace = None
    while pos < len(data):
        n, typ = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if typ == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
        elif typ == b"PLTE":
            plte = np.frombuffer(body, np.uint8).reshape(-1, 3)
        elif typ == b"tRNS":
            trns = np.frombuffer(body, np.uint8)
        elif typ == b"IDAT":
            idat.append(body)
        elif typ == b"IEND":
            break
    if depth != 8 or interlace != 0 or ctype not in (2, 3, 6):
        raise ValueError(f"unsupported PNG (depth {depth}, colour type {ctype}, interlace {interlace})")
    bpp = {2: 3, 3: 1, 6: 4}[ctype]
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8).reshape(h, 1 + w * bpp)
    out = np.zeros((h, w * bpp), np.int32)
    prev = np.zeros(w * bpp, np.int32)
    for r in range(h):
        f, line = raw[r, 0], raw[r, 1:].astype(np.int32)
        if f == 0:
            cur = line
        elif f == 1:
            cur = line.reshape(w, bpp).cumsum(axis=0).reshape(-1) % 256
        elif f == 2:
            cur = (line + prev) % 256
        else:
            cur = np.zeros_like(line)
            for i in range(w * bpp):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                if f == 3:
                    cur[i] = (line[i] + (a + b) // 2) % 256
                else:
                    c = prev[i - bpp] if i >= bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    cur[i] = (line[i] + pr) % 256
        out[r] = cur
        prev = cur
    px = out.astype(np.uint8).reshape(h, w, bpp)
    if ctype == 6:
        return px
    if ctype == 2:
        return np.concatenate([px, np.full((h, w, 1), 255, np.uint8)], axis=2)
    alpha = np.full(len(plte), 255, np.uint8)
    if trns is not None:
        alpha[:len(trns)] = trns
    idx = px[..., 0]
    return np.concatenate([plte[idx], alpha[idx][..., None]], axis=2)


# --- dBASE III table ------------------------------------------------------------------------------------------------

def read_dbf(path: Path, fields: list[str] | None = None) -> dict[str, list[str]]:
    """Columns of a dBASE III file as lists of stripped strings (deleted records skipped)."""
    b = Path(path).read_bytes()
    nrec, hlen, rlen = struct.unpack("<IHH", b[4:12])
    specs, off = [], 1
    for i in range(32, hlen - 1, 32):
        name = b[i:i + 11].split(b"\0")[0].decode("ascii")
        ln = b[i + 16]
        specs.append((name, off, ln))
        off += ln
    want = [s for s in specs if fields is None or s[0] in fields]
    cols: dict[str, list[str]] = {s[0]: [] for s in want}
    for k in range(nrec):
        rec = b[hlen + k * rlen: hlen + (k + 1) * rlen]
        if rec[:1] == b"*":
            continue
        for name, o, ln in want:
            cols[name].append(rec[o:o + ln].decode("utf-8", "replace").strip())
    return cols


# --- point in polygon -----------------------------------------------------------------------------------------------

def points_in_rings(lat: np.ndarray, lon: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    """Even-odd test of points against a set of rings (each an (n, 2) array of lon, lat); the rings of one polygon
    with its holes, or of several polygons whose interiors do not overlap."""
    inside = np.zeros(len(lat), bool)
    for ring in rings:
        x0, y0 = ring[:, 0].min(), ring[:, 1].min()
        x1, y1 = ring[:, 0].max(), ring[:, 1].max()
        cand = np.nonzero((lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1))[0]
        if len(cand) == 0:
            continue
        px, py = lon[cand], lat[cand]
        xa, ya = ring[:-1, 0], ring[:-1, 1]
        xb, yb = ring[1:, 0], ring[1:, 1]
        cross = np.zeros(len(cand), bool)
        for start in range(0, len(xa), 4096):
            s = slice(start, start + 4096)
            ya_, yb_, xa_, xb_ = ya[s][None, :], yb[s][None, :], xa[s][None, :], xb[s][None, :]
            cond = (ya_ > py[:, None]) != (yb_ > py[:, None])
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = xa_ + (py[:, None] - ya_) * (xb_ - xa_) / (yb_ - ya_)
            cross ^= (np.sum(cond & (px[:, None] < xint), axis=1) % 2).astype(bool)
        inside[cand] ^= cross
    return inside


def read_shp_polygons(path: Path) -> list[list[np.ndarray]]:
    """The polygons (shape types 5, 15, 25) of an ESRI shapefile, in record order: per record its rings as (n, 2)
    arrays of x, y (a null shape gives no rings)."""
    b = Path(path).read_bytes()
    if struct.unpack(">i", b[0:4])[0] != 9994:
        raise ValueError(f"{path}: not a shapefile")
    end = struct.unpack(">i", b[24:28])[0] * 2
    off, out = 100, []
    while off < end:
        clen = struct.unpack(">i", b[off + 4: off + 8])[0] * 2
        off += 8
        st = struct.unpack("<i", b[off: off + 4])[0]
        if st == 0:
            out.append([])
        elif st in (5, 15, 25):
            nparts, npts = struct.unpack("<ii", b[off + 36: off + 44])
            parts = list(np.frombuffer(b, "<i4", nparts, off + 44)) + [npts]
            pts = np.frombuffer(b, "<f8", 2 * npts, off + 44 + 4 * nparts).reshape(npts, 2)
            out.append([pts[parts[k]: parts[k + 1]].copy() for k in range(nparts)])
        else:
            raise ValueError(f"{path}: shape type {st} is not a polygon")
        off += clen
    return out


def geojson_rings(geom: dict) -> list[list[np.ndarray]]:
    """Polygons of a GeoJSON Polygon or MultiPolygon as lists of rings (lon, lat arrays)."""
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return [[np.asarray(r, float)[:, :2] for r in p] for p in polys]


# --- xlsx -----------------------------------------------------------------------------------------------------------

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_sheet(path: Path, sheet: int = 1) -> dict[str, object]:
    """Cells of one worksheet as {"C70": value}, numbers as float, shared and inline strings as str (stdlib only)."""
    z = zipfile.ZipFile(path)
    strings: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            strings.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml"))
    out: dict[str, object] = {}
    for c in root.iter(f"{{{_NS['m']}}}c"):
        t, v = c.get("t"), c.find("m:v", _NS)
        if t == "s" and v is not None:
            out[c.get("r")] = strings[int(v.text)]
        elif t == "inlineStr":
            out[c.get("r")] = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
        elif v is not None and v.text is not None:
            out[c.get("r")] = float(v.text)
    return out


def sheet_rows(cells: dict) -> dict[int, dict[str, object]]:
    rows: dict[int, dict[str, object]] = {}
    for ref, val in cells.items():
        m = re.fullmatch(r"([A-Z]+)(\d+)", ref)
        rows.setdefault(int(m.group(2)), {})[m.group(1)] = val
    return rows
