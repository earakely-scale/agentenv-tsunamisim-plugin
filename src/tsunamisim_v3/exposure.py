"""In-zone population and zone covariates for the behaviour track (V3 M2, version v3e-1).

Japan: the 2020 census 500 m mesh population (e-Stat T001141) over the maximum-class tsunami inundation of the
hazard-map portal (GSI tiles of the prefectures' 津波浸水想定, zoom 12, about 30 m pixels), with GSI elevation tiles
as the land mask. Hawaii: 2020 census blocks (TIGER POP20 at the block's internal point) inside the state's tsunami
evacuation zone and extreme tsunami evacuation zone. Zones are V1's (data/v1/zones.json): within 100 km of the zone
point, on its side of the Voronoi boundary with the other zones of the same country, Tokyo Bay excluded (D2 memo C).

Covariates, each relative to a reference so that the calibrated parameters stay the reference's values:
- car use: census commuting by car (JP table 18, 自家用車; US ACS B08301, car, truck or van), weighted by in-zone
  population; `car_shift` = C_CAR x (logit s - logit s_ref). References differ by country because the two censuses
  define the share differently (JP counts students and allows several modes): JP against the sanriku2026 region, US
  against all Hawaii zones pooled.
- distance to safety: the population-weighted median straight-line distance from in-zone people to the nearest dry
  land (JP: 30 m pixels; US: the nearest populated block outside the zones); `dist_shift` = ln(d / d_ref). The two
  methods differ (blocks are coarser than pixels), so the references differ by country as for car use.
- road load: in-zone population per unit of exit capacity, P / C, with C from OpenStreetMap roads that leave the
  zone (roads.py); `t_clear_factor` = (P / C) / (P / C)_ref, within each country again (JP: sanriku2026; US: all
  Hawaii zones). The zone boundaries differ in kind (JP: a raster of the inundation; US: evacuation-zone polygons),
  and the US level of load is already set by the uncalibrated shadow multiplier (x12.5, decision 8), so across
  countries the factor would stack a method difference on it; within the US it ranks Hawaii's zones.
- urbanity: the in-zone share living in densely inhabited districts (JP, census DID by municipality) or urban blocks
  (US, UR20). Recorded only: the tuning data cannot fit its own coefficient, and it acts through car use and distance.

Builds from the pinned files in data/v3/sources/m2/ (`python -m tsunamisim_v3.exposure --build`) and writes
data/v3/exposure_v3e1.json, with the population gate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import geo

VERSION = "v3e-1"
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "v3" / "sources" / "m2"
OUT_PATH = ROOT / "data" / "v3" / "exposure_v3e1.json"
ZONES_PATH = ROOT / "data" / "v1" / "zones.json"

JAPAN_TOTAL_2020 = 126_146_099
HAWAII_COUNTIES_2020 = {"001": 200_629, "003": 1_016_508, "005": 82, "007": 73_298, "009": 164_754}
PREF_TOLERANCE = 0.01
EXTENT_KM = 100.0
# Tokyo Bay north of the Uraga channel (lat, lon), excluded from JP-BOSO as in D2 memo C.
TOKYO_BAY = np.array([(35.256, 139.745), (35.30, 139.60), (35.80, 139.60), (35.80, 140.20), (35.35, 140.05),
                      (35.31, 139.79), (35.256, 139.745)])
TILE_Z = 12
# The portal's depth legend (RGB -> class): <0.3, 0.3-0.5, 0.5-1, 1-3, 3-5, 5-10, 10-20, >=20 m.
DEPTH_CLASSES = ("<0.3", "0.3-0.5", "0.5-1", "1-3", "3-5", "5-10", "10-20", ">=20", "other")
DEPTH_RGB = {(255, 255, 179): 1, (247, 245, 169): 2, (248, 225, 166): 3, (255, 216, 192): 4, (255, 183, 183): 5,
             (255, 145, 145): 6, (242, 133, 201): 7, (220, 122, 220): 8}
DIST_CAP_PX = 384
C_CAR = 1.0  # [A] logit coefficient of census car use (decision B8)
JP_REF, US_REF = "sanriku2026", "HI-ALL"
CALIBRATION = {"sanriku2026": {"prefs": ("01", "02", "03"), "per_pref_sample": 1000},
               "shingu2025": {"munis": ("30207",)}}
SCENARIO_REGION = {"sanriku2026": "sanriku2026", "shingu2025": "shingu2025", "ho2_aomori2025": "sanriku2026"}

FILES = {
    "mesh_dir": "estat_mesh500",
    "meshlist": "stat_meshlist.zip",
    "census_t1_1": "census2020_t1-1.xlsx",
    "census_t1_2": "census2020_t1-2.xlsx",
    "census_t18": "census2020_t18.xlsx",
    "tsunami_tiles": "gsi_tsunami_z12.zip",
    "land_mask": "gsi_landmask_z12.zip",
    "hi_blocks": "tiger2020_hi_tabblock20.dbf",
    "hi_tez": "hi_tsunami_evacuation_zones.geojson",
    "hi_xtez": "hi_extreme_tsunami_evacuation_zones.geojson",
    "hi_acs_b08301": "acs2024_5y_b08301_hi.dat",
    "osm_crossings": "osm_crossings.json",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = w > 0
    if not m.any():
        return float("nan")
    o = np.argsort(x[m])
    xs, cw = x[m][o], np.cumsum(w[m][o])
    return float(xs[np.searchsorted(cw, q * cw[-1])])


# ------------------------------------------------------------------------------------------------- Japan: sources

def read_mesh_zip(path: Path) -> tuple[list[str], np.ndarray, int]:
    """(codes, population, suppressed totals) of one e-Stat T001141 file (CP932 CSV; second line holds labels)."""
    z = zipfile.ZipFile(path)
    name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
    rows = csv.reader(io.StringIO(z.read(name).decode("cp932")))
    header = next(rows)
    next(rows)
    i_code, i_pop = header.index("KEY_CODE"), header.index("T001141001")
    codes, pops, bad = [], [], 0
    for r in rows:
        if not r or not r[i_code].strip():
            continue
        v = r[i_pop].strip()
        if v in ("*", "", "-"):
            bad += 1
            v = "0"
        codes.append(r[i_code].strip())
        pops.append(int(v))
    return codes, np.array(pops, np.int64), bad


def read_meshlists(path: Path) -> dict[str, list[str]]:
    """1 km mesh code -> municipality codes (Statistics Bureau 市区町村別メッシュ・コード一覧, one CSV per prefecture)."""
    out: dict[str, list[str]] = {}
    z = zipfile.ZipFile(path)
    for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
        r = csv.reader(io.StringIO(z.read(name).decode("cp932")))
        next(r)
        for row in r:
            if len(row) >= 3 and row[2].strip():
                out.setdefault(row[2].strip(), []).append(row[0].strip())
    return out


def census_totals(path: Path) -> tuple[dict[str, int], dict[str, int]]:
    """(prefecture totals, municipality totals) from census table 1-1 (column F code, H population)."""
    rows = geo.sheet_rows(geo.read_sheet(path))
    pref, muni = {}, {}
    for r in rows.values():
        code, kind, pop = str(r.get("F", "")), str(r.get("A", "")), r.get("H")
        if not isinstance(pop, float) or len(code) != 5 or not code.isdigit() or kind == "9":
            continue
        if code == "00000":
            continue
        if code.endswith("000"):
            pref[code[:2]] = int(pop)
        else:
            muni[code] = int(pop)
    return pref, muni


def census_did_share(t11: dict[str, int], path: Path) -> dict[str, float]:
    rows = geo.sheet_rows(geo.read_sheet(path))
    out = {}
    for r in rows.values():
        c, d, v = str(r.get("C", "")), str(r.get("D", "")), r.get("E")
        if d.startswith("DID00") and isinstance(v, float):
            code = c.split("_")[0]
            if code in t11 and t11[code] > 0:
                out[code] = v / t11[code]
    return out


def census_car_share(path: Path) -> dict[str, float]:
    """Municipality -> share commuting by private car (自家用車 / (総数 - 不詳)), by place of residence."""
    rows = geo.sheet_rows(geo.read_sheet(path))
    acc: dict[str, dict[str, float]] = {}
    for r in rows.values():
        c, d, v = str(r.get("C", "")), str(r.get("D", "")), r.get("E")
        if isinstance(v, float) and "_" in c:
            acc.setdefault(c.split("_")[0], {})[d.split("_")[0]] = v
    out = {}
    for code, m in acc.items():
        den = m.get("00", 0.0) - m.get("10", 0.0)
        if den > 0 and "05" in m:
            out[code] = m["05"] / den
    return out


class Tiles:
    """Depth classes (0 dry, 1-8 legend, 9 other colour) and land masks of zoom-12 tiles from pinned zips (the land
    mask zip holds packed bits of 'elevation is valid' in GSI's dem_png tiles, with the tiles' SHA-256)."""

    def __init__(self, tsunami_zip: Path, dem_zip: Path | None):
        self.tz = zipfile.ZipFile(tsunami_zip)
        self.names = {self._key(n) for n in self.tz.namelist() if n.endswith(".png")}
        # every tile requested (status.tsv: z, x, y, HTTP status); a 404 tile has no inundation
        self.requested = set(self.names)
        if "status.tsv" in self.tz.namelist():
            for ln in self.tz.read("status.tsv").decode().splitlines():
                f = ln.split("\t")
                if len(f) >= 4 and f[3] in ("200", "404"):
                    self.requested.add((int(f[1]), int(f[2])))
        self.dz = zipfile.ZipFile(dem_zip) if dem_zip else None
        self.dnames = {self._key(n[:-5] + ".png") for n in self.dz.namelist() if n.endswith(".land")} if self.dz \
            else set()
        self._c: dict = {}
        self._l: dict = {}

    @staticmethod
    def _key(name: str) -> tuple[int, int]:
        _z, x, y = name[:-4].split("/")[-3:]
        return int(x), int(y)

    def cls(self, x: int, y: int) -> np.ndarray:
        if (x, y) not in self._c:
            a = np.zeros((256, 256), np.uint8)
            if (x, y) in self.names:
                px = geo.decode_png(self.tz.read(f"{TILE_Z}/{x}/{y}.png"))
                on = px[..., 3] > 0
                a[on] = 9
                for rgb, k in DEPTH_RGB.items():
                    a[on & (px[..., 0] == rgb[0]) & (px[..., 1] == rgb[1]) & (px[..., 2] == rgb[2])] = k
            self._c[(x, y)] = a
        return self._c[(x, y)]

    def land(self, x: int, y: int) -> np.ndarray:
        if (x, y) not in self._l:
            a = np.zeros((256, 256), bool)
            if (x, y) in self.dnames:
                bits = np.frombuffer(self.dz.read(f"{TILE_Z}/{x}/{y}.land"), np.uint8)
                a = np.unpackbits(bits)[:65536].reshape(256, 256).astype(bool)
            self._l[(x, y)] = a
        return self._l[(x, y)]

    def distance_m(self, x: int, y: int) -> np.ndarray:
        """Distance (m) from each pixel of tile (x, y) to the nearest dry land pixel, over the 3 x 3 tile mosaic."""
        cls = np.zeros((768, 768), np.uint8)
        land = np.zeros((768, 768), bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                s = (slice((dy + 1) * 256, (dy + 2) * 256), slice((dx + 1) * 256, (dx + 2) * 256))
                cls[s] = self.cls(x + dx, y + dy)
                land[s] = self.land(x + dx, y + dy)
        target = land & (cls == 0)
        if not target.any():
            d = np.full((256, 256), float(DIST_CAP_PX))
        else:
            d = np.minimum(ndimage.distance_transform_edt(~target)[256:512, 256:512], DIST_CAP_PX)
        lat = geo.tile_bounds(x, y, TILE_Z)
        return d * geo.px_size_m((lat[0] + lat[2]) / 2, TILE_Z)


def cell_pixel_rects(codes: list[str]) -> np.ndarray:
    """Global zoom-12 pixel rectangles [x0, x1, y0, y1) of 500 m cells (pixel centres inside the cell)."""
    bb = np.array([geo.mesh_bbox(c) for c in codes])
    x0, y1 = geo.global_px(bb[:, 0], bb[:, 1], TILE_Z)
    x1, y0 = geo.global_px(bb[:, 2], bb[:, 3], TILE_Z)
    return np.stack([np.ceil(x0 - 0.5), np.ceil(x1 - 0.5), np.ceil(y0 - 0.5), np.ceil(y1 - 0.5)], 1).astype(np.int64)


def cell_inundation(tiles: Tiles, rects: np.ndarray, with_distance: bool = True):
    """Per cell: pixel count, inundated pixel count per depth class (n x 10, column 0 dry) and the distances (m) of its
    inundated pixels as a list of arrays (empty arrays for dry cells)."""
    n = len(rects)
    counts = np.zeros((n, 10), np.int64)
    dists: list[list[np.ndarray]] = [[] for _ in range(n)]
    tx0, tx1 = rects[:, 0] // 256, (rects[:, 1] - 1) // 256
    ty0, ty1 = rects[:, 2] // 256, (rects[:, 3] - 1) // 256
    pairs: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        for tx in range(tx0[i], tx1[i] + 1):
            for ty in range(ty0[i], ty1[i] + 1):
                pairs.setdefault((int(tx), int(ty)), []).append(i)
    for (tx, ty), idx in pairs.items():
        if (tx, ty) not in tiles.names:
            for i in idx:
                r = rects[i]
                w = min(r[1], (tx + 1) * 256) - max(r[0], tx * 256)
                h = min(r[3], (ty + 1) * 256) - max(r[2], ty * 256)
                counts[i, 0] += max(w, 0) * max(h, 0)
            continue
        c = tiles.cls(tx, ty)
        dm = tiles.distance_m(tx, ty) if with_distance and (c > 0).any() else None
        for i in idx:
            r = rects[i]
            xa, xb = max(r[0], tx * 256) - tx * 256, min(r[1], (tx + 1) * 256) - tx * 256
            ya, yb = max(r[2], ty * 256) - ty * 256, min(r[3], (ty + 1) * 256) - ty * 256
            if xb <= xa or yb <= ya:
                continue
            sub = c[ya:yb, xa:xb]
            counts[i] += np.bincount(sub.ravel(), minlength=10)
            if dm is not None:
                wet = sub > 0
                if wet.any():
                    dists[i].append(dm[ya:yb, xa:xb][wet])
    return counts, [np.concatenate(d) if d else np.zeros(0) for d in dists]


# ------------------------------------------------------------------------------------------------- regions

def load_zones() -> list[dict]:
    return json.loads(ZONES_PATH.read_text())


def jp_zone_of(lat: np.ndarray, lon: np.ndarray, zones: list[dict]) -> np.ndarray:
    """Index into the JP zone list (or -1) of each point: within EXTENT_KM, nearest JP zone point, not Tokyo Bay."""
    jp = [z for z in zones if z["country"] == "JAPAN"]
    d = np.stack([geo.haversine_km(lat, lon, z["lat"], z["lon"]) for z in jp])
    k = np.argmin(d, axis=0)
    ok = d[k, np.arange(len(lat))] <= EXTENT_KM
    bay = geo.points_in_rings(lat, lon, [TOKYO_BAY[:, ::-1]])
    boso = [i for i, z in enumerate(jp) if z["zone_id"] == "JP-BOSO"]
    if boso:
        ok &= ~((k == boso[0]) & bay)
    return np.where(ok, k, -1)


def _region_summary(pop, wet_frac, depth_pop, dists, dist_w, car, did) -> dict:
    p_in = float(np.sum(pop * wet_frac))
    out = {"population_total": int(np.sum(pop)), "population_in_zone": round(p_in, 1),
           "population_in_zone_by_depth": {k: round(float(v), 1) for k, v in zip(DEPTH_CLASSES, depth_pop)}}
    out["distance_km_median"] = round(weighted_quantile(dists, dist_w, 0.5) / 1000.0, 4) if len(dists) else None
    out["distance_km_p90"] = round(weighted_quantile(dists, dist_w, 0.9) / 1000.0, 4) if len(dists) else None
    out["car_share"] = None if car is None else round(car, 4)
    out["urban_share"] = None if did is None else round(did, 4)
    return out


def build_japan(src: Path, zones: list[dict]) -> tuple[dict, dict, dict]:
    """(regions, gate, cell table) for Japan."""
    codes, pops, bad, files = [], [], 0, 0
    for f in sorted((src / FILES["mesh_dir"]).glob("T001141_*.zip")):
        c, p, b = read_mesh_zip(f)
        codes += c
        pops.append(p)
        bad += b
        files += 1
    pop = np.concatenate(pops)
    lists = read_meshlists(src / FILES["meshlist"])
    pref_tot, muni_tot = census_totals(src / FILES["census_t1_1"])
    national = int(pop.sum())
    # prefecture and municipality shares of each cell (equal split over the municipalities of its 1 km square)
    muni_of = [lists.get(c[:8], []) for c in codes]
    pref_sum: dict[str, float] = {}
    for m, p in zip(muni_of, pop):
        for mm in m:
            pref_sum[mm[:2]] = pref_sum.get(mm[:2], 0.0) + p / len(m)
    unassigned = int(sum(p for m, p in zip(muni_of, pop) if not m))
    pref_err = {k: round(pref_sum.get(k, 0.0) / v - 1.0, 5) for k, v in sorted(pref_tot.items())}

    # study cells: JP zone extents and the calibration regions
    bb = np.array([geo.mesh_bbox(c) for c in codes])
    clat, clon = (bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2
    zk = jp_zone_of(clat, clon, zones)
    prefs_cal = set(CALIBRATION["sanriku2026"]["prefs"])
    munis_cal = set(CALIBRATION["shingu2025"]["munis"])
    in_cal = np.array([any(m[:2] in prefs_cal or m in munis_cal for m in ms) for ms in muni_of])
    # the pre-registered check covers the prefectures with population in a zone extent or a calibration region
    scope = sorted({m[:2] for i in np.nonzero((zk >= 0) | in_cal)[0] for m in muni_of[i] if pop[i] > 0})
    gate = {"national_mesh_sum": national, "national_census": JAPAN_TOTAL_2020, "files": files,
            "suppressed_totals": bad, "unassigned_population": unassigned,
            "prefecture_rel_error": pref_err, "prefecture_tolerance": PREF_TOLERANCE, "prefectures_in_scope": scope,
            "prefectures_failing": {k: pref_err[k] for k in scope if abs(pref_err[k]) > PREF_TOLERANCE},
            "pass_national": national == JAPAN_TOTAL_2020 and bad == 0}
    gate["pass_prefectures"] = not gate["prefectures_failing"]
    study = np.nonzero((zk >= 0) | in_cal)[0]
    tiles = Tiles(src / FILES["tsunami_tiles"], src / FILES["land_mask"])
    counts, dists = cell_inundation(tiles, cell_pixel_rects([codes[i] for i in study]))
    npx = counts.sum(1)
    wet = np.where(npx > 0, counts[:, 1:].sum(1) / np.maximum(npx, 1), 0.0)

    car_m = census_car_share(src / FILES["census_t18"])
    did_m = census_did_share(muni_tot, src / FILES["census_t1_2"])
    sp = pop[study].astype(float)

    def summarise(sel: np.ndarray) -> dict:
        p, wf = sp[sel], wet[sel]
        depth = (counts[sel, 1:] / np.maximum(npx[sel], 1)[:, None] * p[:, None]).sum(0)
        dd, dw = [], []
        for j in np.nonzero(sel)[0]:
            if len(dists[j]):
                dd.append(dists[j])
                dw.append(np.full(len(dists[j]), sp[j] / max(npx[j], 1)))
        dd = np.concatenate(dd) if dd else np.zeros(0)
        dw = np.concatenate(dw) if dw else np.zeros(0)
        wc = wd = sc = sd = 0.0
        for j in np.nonzero(sel)[0]:
            ms = muni_of[study[j]]
            w = sp[j] * wet[j] / max(len(ms), 1)
            for m in ms:
                if m in car_m:
                    wc += w
                    sc += w * car_m[m]
                if m in did_m:
                    wd += w
                    sd += w * did_m[m]
        return _region_summary(p, wf, depth, dd, dw, sc / wc if wc else None, sd / wd if wd else None)

    regions = {}
    jp = [z for z in zones if z["country"] == "JAPAN"]
    for k, z in enumerate(jp):
        regions[z["zone_id"]] = summarise(zk[study] == k)
    pref_of = np.array([(muni_of[i][0][:2] if muni_of[i] else "") for i in study])
    muni_first = np.array([(muni_of[i][0] if muni_of[i] else "") for i in study])
    for pf in CALIBRATION["sanriku2026"]["prefs"]:
        regions[f"sanriku2026/{pf}"] = summarise(pref_of == pf)
    regions["shingu2025"] = summarise(np.isin(muni_first, list(munis_cal)))
    regions["sanriku2026"] = _pool([regions[f"sanriku2026/{pf}"] for pf in CALIBRATION["sanriku2026"]["prefs"]],
                                   [CALIBRATION["sanriku2026"]["per_pref_sample"] * regions[f"sanriku2026/{pf}"]
                                    ["population_in_zone"] / max(regions[f"sanriku2026/{pf}"]["population_total"], 1)
                                    for pf in CALIBRATION["sanriku2026"]["prefs"]])
    cells = {"codes": [codes[i] for i in study], "population": sp, "wet": wet, "lat": clat[study],
             "lon": clon[study], "zone": zk[study], "pref": pref_of, "muni": muni_first}
    return regions, gate, cells


def _pool(parts: list[dict], w: list[float]) -> dict:
    """Covariates of a survey frame made of several regions, each weighted by its expected in-zone respondents."""
    w = np.asarray(w, float) / np.sum(w)
    out = {"population_total": int(sum(p["population_total"] for p in parts)),
           "population_in_zone": round(sum(p["population_in_zone"] for p in parts), 1), "pooled_weights":
           [round(float(x), 4) for x in w]}
    for key in ("car_share", "urban_share"):
        out[key] = round(float(sum(wi * p[key] for wi, p in zip(w, parts))), 4)
    out["distance_km_median"] = round(float(math.exp(sum(wi * math.log(p["distance_km_median"])
                                                         for wi, p in zip(w, parts)))), 4)
    return out


# ------------------------------------------------------------------------------------------------- Hawaii

def read_acs_car_share(path: Path) -> dict[str, float]:
    """Tract GEOID (11 digits) -> share commuting by car, truck or van among workers not working from home."""
    out = {}
    with open(path, newline="") as fh:
        r = csv.reader(fh, delimiter="|")
        h = next(r)
        i_id, i1, i2, i21 = h.index("GEO_ID"), h.index("B08301_E001"), h.index("B08301_E002"), h.index("B08301_E021")
        for row in r:
            if row[i_id].startswith("1400000US"):
                den = float(row[i1]) - float(row[i21])
                if den > 0:
                    out[row[i_id][9:]] = float(row[i2]) / den
    return out


def _zone_union(*paths: Path) -> list[list[np.ndarray]]:
    polys: list[list[np.ndarray]] = []
    for p in paths:
        for ft in json.loads(Path(p).read_text())["features"]:
            polys += geo.geojson_rings(ft["geometry"])
    return polys


def in_any_polygon(lat: np.ndarray, lon: np.ndarray, polys: list[list[np.ndarray]]) -> np.ndarray:
    inside = np.zeros(len(lat), bool)
    for rings in polys:
        inside |= geo.points_in_rings(lat, lon, rings)
    return inside


def build_hawaii(src: Path, zones: list[dict]) -> tuple[dict, dict, dict]:
    b = geo.read_dbf(src / FILES["hi_blocks"], ["GEOID20", "POP20", "UR20", "INTPTLAT20", "INTPTLON20"])
    gid = np.array(b["GEOID20"])
    pop = np.array([int(v or 0) for v in b["POP20"]], np.int64)
    lat = np.array([float(v) for v in b["INTPTLAT20"]])
    lon = np.array([float(v) for v in b["INTPTLON20"]])
    urban = np.array([v == "U" for v in b["UR20"]])
    county = {c: int(pop[np.char.startswith(gid, "15" + c)].sum()) for c in HAWAII_COUNTIES_2020}
    gate = {"state_block_sum": int(pop.sum()), "state_census": sum(HAWAII_COUNTIES_2020.values()),
            "county_block_sum": county, "county_census": HAWAII_COUNTIES_2020,
            "pass": int(pop.sum()) == sum(HAWAII_COUNTIES_2020.values()) and county == HAWAII_COUNTIES_2020}
    tez = in_any_polygon(lat, lon, _zone_union(src / FILES["hi_tez"]))
    xtez = in_any_polygon(lat, lon, _zone_union(src / FILES["hi_xtez"]))
    inz = tez | xtez
    safe = (~inz) & (pop > 0)
    tree = cKDTree(geo.unit_xyz(lat[safe], lon[safe]))
    chord, _ = tree.query(geo.unit_xyz(lat, lon))
    dist_m = 2 * geo.EARTH_R_KM * 1000 * np.arcsin(np.minimum(chord / 2, 1.0))
    car_t = read_acs_car_share(src / FILES["hi_acs_b08301"])
    car = np.array([car_t.get(g[:11], np.nan) for g in gid])
    hi = [z for z in zones if z["zone_id"].startswith("HI-")]
    d = np.stack([geo.haversine_km(lat, lon, z["lat"], z["lon"]) for z in hi])
    k = np.argmin(d, axis=0)
    zk = np.where(d[k, np.arange(len(lat))] <= EXTENT_KM, k, -1)

    def summarise(sel: np.ndarray) -> dict:
        p = pop[sel].astype(float)
        w_in = p * inz[sel]
        cs = car[sel]
        okc = np.isfinite(cs) & (w_in > 0)
        out = _region_summary(p, inz[sel].astype(float), np.zeros(9), dist_m[sel][inz[sel]], p[inz[sel]],
                              float(np.sum(w_in[okc] * cs[okc]) / np.sum(w_in[okc])) if okc.any() else None,
                              float(np.sum(w_in * urban[sel]) / np.sum(w_in)) if w_in.sum() > 0 else None)
        out["population_in_zone"] = int(w_in.sum())
        out["population_standard_zone"] = int((p * tez[sel]).sum())
        del out["population_in_zone_by_depth"]
        return out

    regions = {z["zone_id"]: summarise(zk == i) for i, z in enumerate(hi)}
    regions["HI-ALL"] = summarise(zk >= 0)
    blocks = {"lat": lat, "lon": lon, "zone": zk, "in_zone": inz, "population": pop}
    return regions, gate, blocks


# ------------------------------------------------------------------------------------------------- covariates

def covariates(regions: dict, capacity: dict) -> dict:
    """Zone and scenario covariates relative to the references (see the module docstring)."""
    ref = regions[JP_REF]
    out = {}
    for name, r in regions.items():
        if "/" in name or name in ("HI-ALL",):
            continue
        us = name.startswith("HI-")
        cref = regions[US_REF] if us else ref
        cov = {"car_shift": round(C_CAR * (_logit(r["car_share"]) - _logit(cref["car_share"])), 4)
               if r.get("car_share") is not None else 0.0,
               "dist_shift": round(math.log(r["distance_km_median"] / cref["distance_km_median"]), 4)
               if r.get("distance_km_median") else 0.0}
        ref_name = US_REF if us else JP_REF
        c, cr = capacity.get(name), capacity.get(ref_name)
        if c and cr and c["capacity_veh_h"] > 0:
            pc = r["population_in_zone"] / c["capacity_veh_h"]
            pcr = regions[ref_name]["population_in_zone"] / cr["capacity_veh_h"]
            cov["t_clear_factor"] = round(pc / pcr, 4)
        else:
            cov["t_clear_factor"] = 1.0
        out[name] = cov
    return out


def build(src: Path = SRC, out_path: Path = OUT_PATH) -> dict:
    from . import roads
    zones = load_zones()
    jp_regions, jp_gate, cells = build_japan(src, zones)
    hi_regions, hi_gate, blocks = build_hawaii(src, zones)
    regions = {**jp_regions, **hi_regions}
    capacity = roads.region_capacity(src / FILES["osm_crossings"], cells, blocks, zones)
    for name, c in capacity.items():
        if name in regions:
            regions[name]["exit_capacity_veh_h"] = c["capacity_veh_h"]
            regions[name]["exit_crossings"] = c["crossings"]
            regions[name]["population_per_capacity"] = (round(regions[name]["population_in_zone"]
                                                              / c["capacity_veh_h"], 4)
                                                        if c["capacity_veh_h"] > 0 else None)
    cov = covariates(regions, capacity)
    sources = {k: (_sha(src / v) if (src / v).is_file() else
                   {f.name: _sha(f) for f in sorted((src / v).iterdir()) if f.is_file()})
               for k, v in FILES.items() if (src / v).exists()}
    obj = {"version": VERSION, "built_from": "data/v3/sources/m2", "sources_sha256": sources,
           "settings": {"extent_km": EXTENT_KM, "tile_zoom": TILE_Z, "c_car": C_CAR, "jp_reference": JP_REF,
                        "us_car_reference": US_REF, "distance_cap_px": DIST_CAP_PX,
                        "scenario_region": SCENARIO_REGION},
           "population_gate": {"japan": jp_gate, "hawaii": hi_gate,
                               "pass": bool(jp_gate["pass_national"] and jp_gate["pass_prefectures"]
                                            and hi_gate["pass"])},
           "regions": regions, "covariates": cov,
           "not_covered": {z["zone_id"]: "no open evacuation-zone layer; D2 values kept, covariates at reference"
                           for z in zones if z["zone_id"] in ("AS-PAGOPAGO", "GU-APRA")}}
    out_path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    return obj


def load(path: Path = OUT_PATH) -> dict:
    return json.loads(Path(path).read_text())


def zone_covariates(zone_id: str, path: Path = OUT_PATH) -> dict:
    """Covariates of a zone or scenario ({} if not covered: the calibrated reference applies)."""
    obj = load(path)
    key = obj["settings"]["scenario_region"].get(zone_id, zone_id)
    return dict(obj["covariates"].get(key, {}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    a = ap.parse_args(argv)
    if a.build:
        obj = build(a.src, a.out)
        print(json.dumps({"population_gate": obj["population_gate"]["pass"], "covariates": obj["covariates"]},
                         indent=1))


if __name__ == "__main__":
    main()
