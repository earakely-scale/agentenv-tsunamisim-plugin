"""V3 towns (docs/v3/towns.md): flooding on land and deaths per cell, Hilo first.

Pieces, numpy only:
- ``TOWNS``: each town's box, gauge, elevation data pin and datum offsets;
- the town grid: the elevation data cropped and shifted from its datum to mean sea level (``town_topo``), and G1's
  comparison of what the 1" cells see against the source at their centres (``g1_stats``);
- people per 1" land cell from census blocks (``allocate_blocks``), checked by G5 (``g5_stats``);
- lethality: Jonkman, Vrijling and Vrouwenvelder (2008) and Koshimura, Namegaya and Yanagisawa (2009), with G6's
  hand-computed points (``G6_POINTS``);
- the rise rate over the 30 minutes before the maximum depth (``rise_rate``) and D0 = sum_j P_j F(h_j, v_j, w_j).

Longitudes are east-positive in [0, 360), as in the Tier-2 domain (110 to 295 E).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

ARCSEC = 1.0 / 3600.0

# ---------------------------------------------------------------------------------------------------------- towns

TOWNS = {
    "hilo": {
        "zone": "HI-HILO",
        "gauge": "coops:1617760",
        # levels 5 (3") and 6 (1") are allowed only in this box; its edges are whole multiples of 15" (level 4's
        # cell), so every level's cells tile it. It holds the standard and extreme evacuation zones of Hilo town
        # (Wainaku to Keaukaha, about 155.098 W to 154.985 W, 19.700 N to 19.762 N) with 0.6 km or more to spare
        # on land and Hilo Bay to beyond the breakwater.
        "box": (360.0 - (155.0 + 6.0 / 60 + 15.0 / 3600), 360.0 - (154.0 + 58.0 / 60 + 45.0 / 3600),
                19.0 + 41.0 / 60 + 45.0 / 3600, 19.0 + 46.0 / 60 + 45.0 / 3600),
        "dem": {
            "name": "Hilo, Hawaii 1/3 arc-second MHW Coastal Digital Elevation Model (NOAA NGDC, 2011)",
            "doi": "10.25923/t53r-vs76",
            "url": "https://www.ngdc.noaa.gov/thredds/fileServer/regional/hilo_13_mhw_2011.nc",
            "file": "hilo_13_mhw_2011.nc",
            "bytes": 513915672,
            "sha256": "e1983997f445b48e50448786e662a83647fe51669c9c66cf97eb5cb48ee7388d",
            "report_url": "https://www.ngdc.noaa.gov/thredds/fileServer/regional/hilo_13_mhw_2011.pdf",
            "report_sha256": "1ccc9b860cbe509313b23f0808c9df526d989827342bc60f28de84cf79d3f059",
            "licence": "U.S. Government work (NOAA), public domain; data.gov lists it under CC0",
            "datum": "MHW",
        },
        "datum": {
            # The DEM was built by moving MSL sources down by NGDC's offset (its report, table 5, from station
            # 1617760): adding it back recovers the sources' MSL elevations exactly. CO-OPS's accepted datums
            # (epoch 1983-2001, accepted 2017) put MHW 0.250 m above MSL; the 0.10 m between them is reported.
            "used": "dem_report",
            "mhw_minus_msl_m": {"dem_report": 0.35052, "coops_1983_2001": 0.250},
            "coops_datums_url": "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/1617760/datums.json",
        },
    },
}


# The second G4 try's run R1 (docs/v3/towns.md, "G4, a time-limited second try"): a more resolved configuration.
# Every edge is a whole multiple of 15" (level 4's cell). The 3" strip was widened before any run, from the plan's
# 154.80-155.104 W, 19.45-19.80 N, so that the reported-only points Kapoho (154.813 W) and Opihikau (19.425 N) lie
# inside it with a margin.
R1 = {
    "hilo": {
        "island15_box": (360.0 - 156.10, 360.0 - 154.75, 18.85, 20.35),     # 15" allowed over the Island of Hawaii
        "strip3_box": (360.0 - (155.0 + 6.0 / 60 + 15.0 / 3600), 360.0 - (154.0 + 47.0 / 60), 19.40, 19.80),
        "ext1_box": (360.0 - (154.0 + 58.0 / 60 + 45.0 / 3600), 360.0 - (154.0 + 57.0 / 60),
                     19.0 + 41.0 / 60 + 45.0 / 3600, 19.0 + 46.0 / 60 + 45.0 / 3600),   # 1" east of the town box
        "t_start_s": 6.5 * 3600.0,                                           # all of R1's levels, and the town's
        "strip_topo_step": 3,                                                # the DEM's 1/3" nodes, every 3rd: 1"
    },
}


def town_box(town: str) -> tuple[float, float, float, float]:
    return tuple(float(x) for x in TOWNS[town]["box"])


def msl_offset(town: str, which: str | None = None) -> float:
    """Metres to add to the town DEM's elevations to put them on mean sea level."""
    d = TOWNS[town]["datum"]
    return float(d["mhw_minus_msl_m"][which or d["used"]])


# ------------------------------------------------------------------------------------------------- the town grid

def crop(lon: np.ndarray, lat: np.ndarray, z: np.ndarray, box: tuple, margin_deg: float = 0.0):
    """The nodes of (lon, lat, z[j, i]) inside box +- margin (lon ascending, lat ascending)."""
    w, e, s, n = box
    i = np.nonzero((lon >= w - margin_deg) & (lon <= e + margin_deg))[0]
    j = np.nonzero((lat >= s - margin_deg) & (lat <= n + margin_deg))[0]
    if i.size < 2 or j.size < 2:
        raise ValueError("the box is outside the elevation data")
    return lon[i[0]: i[-1] + 1], lat[j[0]: j[-1] + 1], z[j[0]: j[-1] + 1, i[0]: i[-1] + 1]


def town_topo(lon: np.ndarray, lat: np.ndarray, z_dem: np.ndarray, town: str, margin_deg: float = 0.02,
              offset_m: float | None = None):
    """The town's topography file content: the DEM's nodes over the box +- margin, unchanged in position, shifted
    to mean sea level. GeoClaw integrates them over each cell itself, so no resampling is done here."""
    return box_topo(lon, lat, z_dem, town, town_box(town), margin_deg, offset_m)


def box_topo(lon: np.ndarray, lat: np.ndarray, z_dem: np.ndarray, town: str, box: tuple, margin_deg: float = 0.02,
             offset_m: float | None = None, step: int = 1):
    """As town_topo for any box: the DEM's nodes over box +- margin (every ``step``-th node), shifted to MSL."""
    if np.ma.isMaskedArray(z_dem):
        lo, la, zz = crop(lon, lat, z_dem, box, margin_deg)
        if np.ma.count_masked(zz[::step, ::step]):
            raise ValueError("the DEM has missing nodes in the box")
        zz = np.ma.filled(zz, np.nan)
    else:
        lo, la, zz = crop(lon, lat, np.asarray(z_dem), box, margin_deg)
    zz = np.asarray(zz, np.float64)[::step, ::step]
    if not np.isfinite(zz).all():
        raise ValueError("the DEM has missing nodes in the box")
    off = msl_offset(town) if offset_m is None else float(offset_m)
    return lo[::step], la[::step], zz + off


def cell_centres(box: tuple, cell_arcsec: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Centres of the cells of size ``cell_arcsec`` that tile ``box`` (edges on whole multiples of the cell)."""
    w, e, s, n = box
    d = cell_arcsec * ARCSEC
    nx, ny = round((e - w) / d), round((n - s) / d)
    if abs(nx * d - (e - w)) > 1e-9 or abs(ny * d - (n - s)) > 1e-9:
        raise ValueError("the box is not a whole number of cells")
    return w + d * (np.arange(nx) + 0.5), s + d * (np.arange(ny) + 0.5)


def bilinear(lon: np.ndarray, lat: np.ndarray, z: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """z (on the regular nodes lon x lat) at the points (x, y), bilinear."""
    dx, dy = float(lon[1] - lon[0]), float(lat[1] - lat[0])
    fx, fy = (np.asarray(x) - lon[0]) / dx, (np.asarray(y) - lat[0]) / dy
    i = np.clip(np.floor(fx).astype(int), 0, lon.size - 2)
    j = np.clip(np.floor(fy).astype(int), 0, lat.size - 2)
    tx, ty = fx - i, fy - j
    return ((1 - tx) * (1 - ty) * z[j, i] + tx * (1 - ty) * z[j, i + 1] + (1 - tx) * ty * z[j + 1, i]
            + tx * ty * z[j + 1, i + 1])


def cell_average(lon: np.ndarray, lat: np.ndarray, z: np.ndarray, xc: np.ndarray, yc: np.ndarray,
                 cell_deg: float, sub: int = 6) -> np.ndarray:
    """The average over each cell (centres xc x yc, size cell_deg) of z's bilinear interpolant, by the midpoint rule
    on sub x sub points per cell: what GeoClaw's cell sees of the topography (it integrates the same interpolant)."""
    off = (np.arange(sub) + 0.5) / sub - 0.5
    acc = np.zeros((yc.size, xc.size))
    for oy in off:
        for ox in off:
            X, Y = np.meshgrid(xc + ox * cell_deg, yc + oy * cell_deg)
            acc += bilinear(lon, lat, z, X, Y)
    return acc / sub ** 2


def g1_stats(lon: np.ndarray, lat: np.ndarray, z_src: np.ndarray, z_topo_msl: np.ndarray, town: str,
             offset_m: float) -> dict:
    """G1 (towns.md section 7): (a) the topography file against the source at every node, after removing the datum
    shift; (b) the 1" cells' averages against the source at their centres, over the box. Median absolute difference
    must be <= 0.1 m."""
    box = town_box(town)
    back = z_topo_msl - offset_m
    lo, la, zs = crop(lon, lat, z_src, box, 0.02)
    a = np.abs(back - zs)
    xc, yc = cell_centres(box, 1.0)
    avg = cell_average(lo, la, z_topo_msl - offset_m, xc, yc, ARCSEC)
    X, Y = np.meshgrid(xc, yc)
    at = bilinear(lo, la, zs, X, Y)
    b = np.abs(avg - at)
    land = at > 0.0
    return {"file_nodes": int(a.size), "file_median_abs_m": float(np.median(a)), "file_max_abs_m": float(a.max()),
            "cells_1s": int(b.size), "cells_median_abs_m": float(np.median(b)),
            "cells_p90_abs_m": float(np.percentile(b, 90)), "cells_max_abs_m": float(b.max()),
            "land_cells_median_abs_m": float(np.median(b[land])) if land.any() else None,
            "land_cells_p90_abs_m": float(np.percentile(b[land], 90)) if land.any() else None,
            "offset_m": offset_m, "pass_median_le_0.1": bool(np.median(b) <= 0.1 and np.median(a) <= 0.1)}


# --------------------------------------------------------------------------------------------------- population

def allocate_blocks(xc: np.ndarray, yc: np.ndarray, land: np.ndarray, blocks: list[dict], inside) -> tuple:
    """People per cell from census blocks: each block's population spread evenly over its land cells (the cells
    whose centre is in the block and on land); a block with none gets it all in the land cell nearest its internal
    point (any cell if no land cell exists). ``blocks``: dicts with 'pop', 'rings', 'ilat', 'ilon';
    ``inside(lat, lon, rings)`` the point-in-polygon test. Returns (pop [ny, nx], how [per block])."""
    X, Y = np.meshgrid(xc, yc)
    px, py = X.ravel(), Y.ravel()
    lnd = np.asarray(land, bool).ravel()
    pop = np.zeros(px.size)
    how = []
    for b in blocks:
        p = float(b["pop"])
        if p <= 0:
            how.append("empty")
            continue
        m = inside(py, px, b["rings"]) & lnd
        k = np.nonzero(m)[0]
        if k.size:
            pop[k] += p / k.size
            how.append("land_cells")
            continue
        pool = np.nonzero(lnd)[0] if lnd.any() else np.arange(px.size)
        d2 = (px[pool] - b["ilon"]) ** 2 * math.cos(math.radians(b["ilat"])) ** 2 + (py[pool] - b["ilat"]) ** 2
        pop[pool[int(np.argmin(d2))]] += p
        how.append("nearest_land_cell")
    return pop.reshape(X.shape), how


def ring_edges(rings: list[np.ndarray], box: tuple) -> np.ndarray:
    """The edges (xa, ya, xb, yb) of closed rings that an eastward ray from a point in ``box`` can cross: those
    spanning part of the box's latitudes and not wholly west of it. Even-odd parity over them equals the parity over
    all edges for every point in the box."""
    w, _, s, n = box
    out = []
    for r in rings:
        xa, ya, xb, yb = r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]
        keep = (np.maximum(ya, yb) >= s) & (np.minimum(ya, yb) <= n) & (np.maximum(xa, xb) >= w)
        out.append(np.stack([xa[keep], ya[keep], xb[keep], yb[keep]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 4))


def points_in_edges(x: np.ndarray, y: np.ndarray, edges: np.ndarray, chunk_e: int = 1024,
                    chunk_p: int = 16384) -> np.ndarray:
    """Even-odd test of points (x, y) against a set of ring edges (from ``ring_edges``), in bounded memory."""
    x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    inside = np.zeros(x.size, bool)
    for k in range(0, len(edges), chunk_e):
        xa, ya, xb, yb = (edges[k: k + chunk_e, i][None, :] for i in range(4))
        for p0 in range(0, x.size, chunk_p):
            px, py = x[p0: p0 + chunk_p, None], y[p0: p0 + chunk_p, None]
            cond = (ya > py) != (yb > py)
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = xa + (py - ya) * (xb - xa) / (yb - ya)
            inside[p0: p0 + chunk_p] ^= (np.sum(cond & (px < xint), axis=1) % 2).astype(bool)
    return inside


def g5_stats(pop_cells: np.ndarray, blocks: list[dict], county_total_published: float | None = None,
             county_total_read: float | None = None) -> dict:
    """G5: the cells' people against the census totals of the blocks allocated (within 1 %), and, if given, the
    county's total as read against its published figure (within 1 %)."""
    tot_blocks = float(sum(float(b["pop"]) for b in blocks))
    tot_cells = float(pop_cells.sum())
    out = {"blocks": len(blocks), "blocks_pop": tot_blocks, "cells_pop": tot_cells,
           "rel_diff": (tot_cells - tot_blocks) / tot_blocks if tot_blocks else 0.0}
    ok = abs(out["rel_diff"]) <= 0.01
    if county_total_published is not None and county_total_read is not None:
        out["county_published"] = float(county_total_published)
        out["county_read"] = float(county_total_read)
        out["county_rel_diff"] = (county_total_read - county_total_published) / county_total_published
        ok = ok and abs(out["county_rel_diff"]) <= 0.01
    out["pass_within_1pct"] = bool(ok)
    return out


# ----------------------------------------------------------------------------------------------------- lethality

JONKMAN = {"breach_hv_m2s": 7.0, "breach_v_ms": 2.0, "rapid_h_m": 2.1, "rapid_w_mh": 0.5,
           "rapid_mu": 1.46, "rapid_sigma": 0.28, "slow_mu": 7.60, "slow_sigma": 2.75}
KOSHIMURA = {"mu_m": 3.92, "sigma_m": 1.15}


def jonkman(h, v, w, hv=None) -> np.ndarray:
    """Jonkman, Vrijling and Vrouwenvelder (2008) mortality F(h, v, w), h depth (m), v speed (m/s), w rise rate (m/h);
    ``hv`` the maximum of h v over time if known (else h v). Breach zone (h v >= 7 m2/s and v >= 2 m/s): 1. Rapidly
    rising water (h >= 2.1 m and w >= 0.5 m/h): Phi((ln h - 1.46) / 0.28). Elsewhere: Phi((ln h - 7.60) / 2.75).
    A cell never wet (h <= 0) has F = 0."""
    h = np.asarray(h, np.float64)
    v = np.broadcast_to(np.asarray(v, np.float64), h.shape)
    w = np.broadcast_to(np.asarray(w, np.float64), h.shape)
    hv = h * v if hv is None else np.broadcast_to(np.asarray(hv, np.float64), h.shape)
    J = JONKMAN
    wet = h > 0.0
    lnh = np.log(np.where(wet, h, 1.0))
    slow = ndtr((lnh - J["slow_mu"]) / J["slow_sigma"])
    rapid = ndtr((lnh - J["rapid_mu"]) / J["rapid_sigma"])
    is_rapid = (h >= J["rapid_h_m"]) & (w >= J["rapid_w_mh"])
    is_breach = (hv >= J["breach_hv_m2s"]) & (v >= J["breach_v_ms"])
    f = np.where(is_breach, 1.0, np.where(is_rapid, rapid, slow))
    return np.where(wet, f, 0.0)


def jonkman_branch(h, v, w, hv=None) -> np.ndarray:
    """Which of Jonkman's zones each cell falls in: 0 dry, 1 remaining, 2 rapidly rising, 3 breach."""
    h = np.asarray(h, np.float64)
    v = np.broadcast_to(np.asarray(v, np.float64), h.shape)
    w = np.broadcast_to(np.asarray(w, np.float64), h.shape)
    hv = h * v if hv is None else np.broadcast_to(np.asarray(hv, np.float64), h.shape)
    J = JONKMAN
    b = np.where(h > 0, 1, 0)
    b = np.where((h > 0) & (h >= J["rapid_h_m"]) & (w >= J["rapid_w_mh"]), 2, b)
    return np.where((h > 0) & (hv >= J["breach_hv_m2s"]) & (v >= J["breach_v_ms"]), 3, b)


def koshimura(h) -> np.ndarray:
    """Koshimura, Namegaya and Yanagisawa (2009) death ratio Phi((h - 3.92) / 1.15), h depth (m); 0 if never wet."""
    h = np.asarray(h, np.float64)
    return np.where(h > 0.0, ndtr((h - KOSHIMURA["mu_m"]) / KOSHIMURA["sigma_m"]), 0.0)


def _phi_by_hand(x: float) -> float:
    """The standard normal CDF from the complementary error function (independent of ``ndtr``)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _g6_expected(h: float, v: float, w: float) -> float:
    if h <= 0:
        return 0.0
    if h * v >= 7.0 and v >= 2.0:
        return 1.0
    if h >= 2.1 and w >= 0.5:
        return _phi_by_hand((math.log(h) - 1.46) / 0.28)
    return _phi_by_hand((math.log(h) - 7.60) / 2.75)


# G6's 12 listed points (h m, v m/s, w m/h): every branch, each side of every threshold, and the dry cell.
G6_POINTS = [
    (0.0, 0.0, 0.0),        # dry
    (0.5, 0.2, 0.1),        # remaining zone, shallow
    (2.0, 1.0, 3.0),        # remaining: below the rapid-rise depth although rising fast
    (2.1, 0.5, 0.5),        # rapid rise, both thresholds met exactly
    (2.1, 0.5, 0.49),       # remaining: rise just too slow
    (3.0, 1.0, 1.0),        # rapid rise
    (4.306, 1.0, 2.0),      # rapid rise near its 50 % depth
    (6.0, 1.1, 0.2),        # remaining, deep but slow
    (3.5, 2.0, 0.1),        # breach: h v = 7 exactly and v = 2 exactly
    (3.5, 1.99, 5.0),       # rapid rise: v just under 2 (h v = 6.965)
    (1.0, 7.5, 0.0),        # breach in shallow fast flow
    (10.0, 0.6, 0.6),       # rapid rise, deep (h v = 6)
]
G6_EXPECTED = [_g6_expected(*p) for p in G6_POINTS]


# ---------------------------------------------------------------------------------------------- rise rate and D0

def rise_rate(t_s: np.ndarray, h: np.ndarray, t_hmax_s: np.ndarray, hmax: np.ndarray,
              window_s: float = 1800.0) -> np.ndarray:
    """w (m/h): the rise of the depth over the ``window_s`` before each cell's maximum, (hmax - h(t_max - window)) /
    window, h from the output frames (t_s [nt], h [nt, ...]) linearly interpolated in time (0 before the first
    frame, as the cell was dry before the town's output starts)."""
    t_s = np.asarray(t_s, np.float64)
    h = np.asarray(h, np.float64)
    tq = np.asarray(t_hmax_s, np.float64) - window_s
    k = np.clip(np.searchsorted(t_s, tq, side="right") - 1, 0, t_s.size - 2)
    t0, t1 = t_s[k], t_s[k + 1]
    flat = h.reshape(t_s.size, -1)
    idx = np.arange(flat.shape[1])
    kk = k.ravel()
    a = np.clip((tq.ravel() - t0.ravel()) / (t1.ravel() - t0.ravel()), 0.0, 1.0)
    hq = (1 - a) * flat[kk, idx] + a * flat[kk + 1, idx]
    hq = np.where(tq.ravel() < t_s[0], 0.0, hq)
    w = (np.asarray(hmax, np.float64).ravel() - hq) / (window_s / 3600.0)
    return np.maximum(w, 0.0).reshape(np.shape(hmax))


def d0(pop: np.ndarray, f: np.ndarray) -> float:
    """D0 = sum over cells of people x mortality: the deaths if nobody leaves."""
    return float(np.sum(np.asarray(pop, np.float64) * np.asarray(f, np.float64)))


# ---------------------------------------------------------------------------------------------- G4 hindcasts (Aida)

G4 = {"k_lo": 0.8, "k_hi": 1.25, "kappa_max": 1.6,          # docs/v3/towns.md, gate G4 (fixed before any town run)
      "dedupe_m": 150.0,                                     # one observation: same place name and height within this
      "near_m": 50.0, "far_m": 150.0}                        # model height: wet cells within near_m, else far_m


def _dist_m(lat0: float, lon0: float, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    k = np.radians(1.0) * 6371000.0
    return np.hypot((np.asarray(lat) - lat0) * k, ((np.asarray(lon) - lon0 + 180.0) % 360.0 - 180.0) * k
                    * np.cos(np.radians(lat0)))


def dedupe_observations(rows: list[dict], radius_m: float = G4["dedupe_m"]) -> list[dict]:
    """NCEI runup records -> observations: records with the same place name and the same height within radius_m of
    the group's first record are one observation at their mean position (the database repeats a survey point)."""
    out: list[dict] = []
    for r in sorted(rows, key=lambda r: int(r["id"])):
        for o in out:
            if (o["name"] == r["locationName"] and abs(o["height_m"] - float(r["runupHt"])) < 1e-9
                    and float(_dist_m(o["lat0"], o["lon0"], r["latitude"], r["longitude"])) <= radius_m):
                o["ids"].append(int(r["id"]))
                o["_lat"].append(float(r["latitude"]))
                o["_lon"].append(float(r["longitude"]))
                break
        else:
            out.append({"name": r["locationName"], "height_m": float(r["runupHt"]), "ids": [int(r["id"])],
                        "type": int(r["typeMeasurementId"]), "lat0": float(r["latitude"]),
                        "lon0": float(r["longitude"]), "_lat": [float(r["latitude"])],
                        "_lon": [float(r["longitude"])]})
    for o in out:
        o["lat"] = float(np.mean(o.pop("_lat")))
        o["lon"] = float(np.mean(o.pop("_lon")))
        del o["lat0"], o["lon0"]
    return out


def model_height(lat0: float, lon0: float, lat: np.ndarray, lon: np.ndarray, eta_max: np.ndarray,
                 wet: np.ndarray) -> tuple[float | None, float | None]:
    """The model's height at an observation: the largest maximum surface elevation over cells ever wet within
    G4["near_m"] of the point, else within G4["far_m"]; (None, None) if none (dry in the model). Also the radius used."""
    la, lo = np.meshgrid(lat, lon % 360.0, indexing="ij")
    d = _dist_m(lat0, lon0 % 360.0, la, lo)
    for r in (G4["near_m"], G4["far_m"]):
        m = wet & (d <= r) & np.isfinite(eta_max)
        if m.any():
            return float(eta_max[m].max()), r
    return None, None


def aida(obs: np.ndarray, mod: np.ndarray) -> tuple[float, float]:
    """Aida's (1978) K (geometric mean of obs/model) and kappa (its geometric standard deviation)."""
    x = np.log(np.asarray(obs, np.float64) / np.asarray(mod, np.float64))
    return float(np.exp(x.mean())), float(np.exp(np.sqrt(max(0.0, float((x ** 2).mean() - x.mean() ** 2)))))


# ------------------------------------------------------------------------------------------------ G3 convergence

G3 = {"area_rel": 0.15, "depth_abs_m": 0.3, "depth_rel": 0.15, "d0_factor": 1.5}   # docs/v3/towns.md, gate G3


def split_people(people_1s: np.ndarray, land_fine: np.ndarray, r: int = 3) -> tuple[np.ndarray, int]:
    """People of each 1" cell spread evenly over its r x r sub-cells that are land on the fine grid; a cell with no
    land sub-cell puts its people on its middle sub-cell. Returns the fine array and how many cells fell back."""
    ny, nx = people_1s.shape
    lf = land_fine.reshape(ny, r, nx, r)
    n_land = lf.sum(axis=(1, 3))
    share = np.where(n_land[:, None, :, None] > 0, lf / np.maximum(n_land, 1)[:, None, :, None], 0.0)
    fall = (n_land == 0) & (people_1s > 0)
    c = r // 2
    share[:, c, :, c] = np.where(fall, 1.0, share[:, c, :, c])
    out = (share * people_1s[:, None, :, None]).reshape(ny * r, nx * r)
    return out, int(fall.sum())


def g3_compare(area_1s: float, area_fine: float, h_1s_wet_both: np.ndarray, h_fine_wet_both: np.ndarray,
               d0_1s: float, d0_fine: float) -> dict:
    """G3's three tests (1" against 1/3"): inundated land area, the median absolute difference of maximum depth over
    land cells wet in both (at the 1" cell centres), and D0."""
    g = G3
    area_rel = area_fine / area_1s - 1.0 if area_1s > 0 else (0.0 if area_fine == 0 else float("inf"))
    dd = np.abs(np.asarray(h_fine_wet_both, np.float64) - np.asarray(h_1s_wet_both, np.float64))
    med = float(np.median(dd)) if dd.size else 0.0
    med_h = float(np.median(h_1s_wet_both)) if dd.size else 0.0
    if d0_1s > 0 and d0_fine > 0:
        fac = max(d0_1s / d0_fine, d0_fine / d0_1s)
    else:
        fac = 1.0 if d0_1s == d0_fine else float("inf")
    tests = {"area": abs(area_rel) <= g["area_rel"],
             "depth": med <= g["depth_abs_m"] or med <= g["depth_rel"] * med_h,
             "d0": fac <= g["d0_factor"]}
    return {"area_1s_km2": area_1s, "area_fine_km2": area_fine, "area_rel_diff": area_rel,
            "cells_wet_both": int(dd.size), "depth_median_abs_diff_m": med, "depth_median_1s_m": med_h,
            "d0_1s": d0_1s, "d0_fine": d0_fine, "d0_factor": fac, "tests": tests, "pass": all(tests.values()),
            "pass_mark": dict(g)}


# ------------------------------------------------------------------------------------------------- hotel visitors

VISITORS = {
    "hilo": {
        "total": 4400.0,     # V1's E2: 44 % of the 2024 average daily visitor census (docs/weights-d2.md)
        "factor": 1.1,       # E2 = (P_warn + V) x tau_res: visitors take the residents' 24-hour factor too
        "radius_m": 60.0,    # each property's visitors over the standard-zone land cells this close to it
        "default_rooms": 18,  # a property with no count: the smallest in the 2014 study's Table 19 (Dolphin Bay Hotel)
        "rooms": {           # rooms where OSM has no rooms tag: DLNR (2014), Tourism Market Study, Banyan Drive, Table 19
            "Grand Naniloa Hotel": 325,     # "Naniloa Volcanoes Resort"
            "Hilo Hawaiian Hotel": 286,
            "Reeds Bay Hotel": 25,          # "Reed's Bay Resort": 25 of its 60 units in hotel use
            "Arnott's Lodge": 20,
        },
        "tourism": ("hotel", "hostel", "guest_house", "apartment", "motel"),
    },
}


def place_visitors(props: list[dict], lat: np.ndarray, lon: np.ndarray, land: np.ndarray, zone_std: np.ndarray,
                   town: str = "hilo") -> tuple[np.ndarray, list[dict]]:
    """Hotel visitors per 1" cell. props: lodging features {name, lat, lon, rooms (or None), tourism}; one per name.
    A property counts if its cell is in the standard zone; its weight is its rooms (OSM's tag, else VISITORS' table,
    else the default); its share of the total goes evenly to the standard-zone land cells within radius_m of it (the
    nearest such cell if none)."""
    v = VISITORS[town]
    L, O = np.meshgrid(lat, lon % 360.0, indexing="ij")
    std_land = land & zone_std
    rows = []
    for p in props:
        i = int(np.argmin(np.abs(lat - p["lat"])))
        j = int(np.argmin(np.abs(lon % 360.0 - p["lon"] % 360.0)))
        if p.get("tourism") not in v["tourism"] or not zone_std[i, j]:
            continue
        if p.get("rooms"):
            rooms, src = int(p["rooms"]), "OSM rooms tag"
        elif p["name"] in v["rooms"]:
            rooms, src = int(v["rooms"][p["name"]]), "DLNR 2014 Table 19"
        else:
            rooms, src = int(v["default_rooms"]), "default"
        d = _dist_m(p["lat"], p["lon"] % 360.0, L, O)
        m = std_land & (d <= v["radius_m"])
        if not m.any():
            m = np.zeros_like(std_land)
            k = np.unravel_index(np.argmin(np.where(std_land, d, np.inf)), d.shape)
            m[k] = True
        rows.append({**p, "rooms": rooms, "rooms_source": src, "cells": int(m.sum()), "_m": m})
    tot = sum(r["rooms"] for r in rows)
    out = np.zeros(land.shape)
    for r in rows:
        r["visitors"] = v["total"] * r["rooms"] / tot
        m = r.pop("_m")
        out[m] += r["visitors"] / m.sum()
    return out, rows


# ---------------------------------------------------------------------------------------------- the town bank draw

DRAW = {
    "seed": 20261228,      # published; not a season seed
    # (name, key, lo, hi, n): rows with lo <= key < hi; "peak" is the unperturbed series' peak |x| (>= Z), so rows
    # with peak < 0.3 m have Z < 0.3 m (below the screen, D0 = 0 assigned; these 10 check that rule)
    "strata": [("below_screen", "peak", 0.2, 0.3, 10), ("Z_0.3_1", "Z", 0.3, 1.0, 10),
               ("Z_1_3", "Z", 1.0, 3.0, 25), ("Z_ge_3", "Z", 3.0, 1e9, 25)],     # 1e9: no upper bound
    "after_h": 6.0,
}


def draw_rows(frame: list[dict], seed: int = DRAW["seed"], strata=DRAW["strata"]) -> list[dict]:
    """The town bank's rows: frame = every catalogue row {catalogue, row, Z, peak, ...} of the season catalogues
    (never a season's episode list). Sorted by (catalogue, row); then each stratum in order draws n rows uniformly
    without replacement with one numpy PCG64 generator. Every row is a catalogue row, so no hidden truth is used."""
    fr = sorted(frame, key=lambda r: (r["catalogue"], int(r["row"])))
    g = np.random.Generator(np.random.PCG64(seed))
    out = []
    for name, key, lo, hi, n in strata:
        pool = [r for r in fr if np.isfinite(r[key]) and lo <= r[key] < hi]
        if len(pool) < n:
            raise ValueError(f"stratum {name}: {len(pool)} rows < {n}")
        for k in sorted(g.choice(len(pool), size=n, replace=False)):
            out.append({**pool[int(k)], "stratum": name})
    return out


# Cost model for scheduling and the projection only (never for results): the scratch run (row 9912, 10.3 h, 16
# threads) took 12.3 core-h, 32 % of it in the nest; the nest's span is always 6.5 h, the 2' base grows with the run.
COST = {"nest_core_h": 3.9, "base_core_h": 8.4, "base_hours": 10.3, "base_exp": 1.5, "third_nest_factor": 27.0,
        "usd_per_core_h": 1.18 / 32.0}


def est_core_h(hours: float, third: bool = False) -> float:
    c = COST
    nest = c["nest_core_h"] * (c["third_nest_factor"] if third else 1.0)
    return round(nest + c["base_core_h"] * (float(hours) / c["base_hours"]) ** c["base_exp"], 1)
