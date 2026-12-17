"""TsunamiSimEnv forecast engine (v1, "SIFT-lite").

Three parts, all deterministic and numpy/scipy only:

1. Travel times: ``travel_time_field(lat, lon, mw)`` runs a multi-source Dijkstra over the 0.25 degree ocean grid
   (8 or 16 neighbour edges, great-circle edge lengths, long-wave speed sqrt(g * max(depth, h_min))), seeded at t = 0
   from every ocean cell within the rupture half-length L/2 of the epicentre. Fields are cached in memory and on disk
   keyed by (round(lat, 1), round(lon, 1), round(mw, 1)) and the grid/params hash. ``eta_at`` reads a point's
   arrival as the minimum over ocean cells within ``eta_radius_deg`` of it.
2. Amplitude: ``forecast(source, points, dart_obs=None, params=None)`` builds a scaling-law source (M0, L, W, mean
   slip, uplift by mechanism and depth), spreads the outgoing wave over the sphere with a strike-dependent
   directivity, applies Green's-law coastal amplification and a per-zone site factor at zones and gauges, and
   returns lognormal exceedance probabilities. With DART observations the medians are rescaled by the median
   observed / predicted DART amplitude (max |residual| from the ETA to ETA + 2 h, glitches dropped, DARTs with a
   measurable predicted signal only) and the log-error shrinks.
3. Calibration: ``calibrate(rows)`` fits a global log-scale constant, an optional magnitude slope and ridge-shrunk
   per-zone log site factors from (observed, predicted) pairs, plus the residual log-error, and writes
   ``data/v1/forecast_params.json`` (scripts/calibrate_forecast.py builds the rows from dev events only).

Every tunable number lives in ``data/v1/forecast_params.json`` (see docs/forecast-v1.md).
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .geo import (
    EARTH_RADIUS_KM,
    BathyGrid,
    cache_dir,
    data_dir,
    haversine_km,
    initial_bearing_deg,
    load_bathy,
    wrap_lon,
)

G = 9.81

# Defaults; data/v1/forecast_params.json overrides any of them. Keep in sync with docs/forecast-v1.md.
DEFAULT_PARAMS: dict = {
    "version": "v1-sift-lite-1",
    "travel_time": {
        "neighbours": 16,          # 8 = king moves; 16 adds knight moves (max metric error ~2.7% instead of ~7.6%)
        "h_min_m": 20.0,           # minimum depth in the speed law
        "speed_factor": 0.985,     # c = speed_factor * sqrt(g h): ~1.5% far-field delay (elastic Earth, compressible
                                   # sea water, gravity; Watada, Kusumoto & Satake 2014, JGR 119:4287)
        "eta_radius_deg": 0.6,     # a point's ETA = min over ocean cells within this arc distance
        "seed_radius_over_l": 0.5, # seeds: ocean cells within this fraction of L of the epicentre (t = 0)
    },
    "source": {
        "mu_pa": 4.0e10,           # rigidity
        "l_a": 0.5, "l_b": -1.8,   # L_km = 10**(l_a * Mw + l_b)
        "w_max_km": 150.0,         # W = min(L / 2, w_max_km)
        "c_thrust": 0.3,           # uplift / mean slip, dip-slip reverse
        "c_normal": 0.2,           # uplift / mean slip, dip-slip normal
        "c_strike_slip": 0.05,     # uplift / mean slip, pure strike-slip
        "depth_taper_km": [[0.0, 1.0], [60.0, 1.0], [100.0, 0.05], [200.0, 0.01]],
        "default_depth_km": 20.0,  # used when the solution has no depth
    },
    "propagation": {
        "split": 0.5,              # share of the initial hump that leaves as the outgoing wave
        "r0_over_l": 0.5,          # R0 = r0_over_l * L
        "spherical": True,         # spread with R_eff = Re * sin(delta) (refocusing past 90 degrees)
        "antipode_floor_km": 2000.0,
        "directivity_gmax": 0.6,   # g = gmax * (1 - W / L) * sin^2(rake); d = 1 - g * cos(2 * (az - strike))
    },
    "coast": {
        "h_coast_m": 10.0,         # Green's law target depth
        "green_exponent": 0.25,
        "h_off_annulus_deg": [0.35, 0.65],   # h_off = median depth of ocean cells in this annulus around the point
        "h_off_fallback_deg": 2.0,           # else the nearest ocean cell within this radius
        "h_off_clip_m": [10.0, 6000.0],
    },
    "uncertainty": {
        "sigma_ln": 0.9,
        "sigma_ln_dart": 0.6,
        "dart_min_minutes_after_eta": 15.0,
        "dart_scale_clip": [0.1, 10.0],
        "dart_window_h": 2.0,      # observed DART amplitude = max |residual| over [ETA, ETA + this] (None: no limit)
        "dart_spike_m": 3.0,       # drop residual samples > this from an 11-sample running median (glitches)
        "dart_min_pred_m": 0.05,   # use a DART only if its uncalibrated deep-water prediction is >= this
        "dart_aggregate": "median",  # "median" or "mean" of the per-DART log ratios
        "min_amp_m": 0.001,
    },
    "calibration": {
        "log_scale_source": 0.0,   # deep-water bias (applied to DART and coastal predictions unless DART-scaled)
        "log_scale_coast": 0.0,    # coastal bias (zones and gauges, always)
        "zh_log_ratio": 0.0,       # ln(Z / H2): medians for the 1 m and 3 m warnings use median * exp(this)
        "site_log": {},            # zone_id or gauge_id -> ln site factor a_z
        "mw_slope": 0.0,           # ln-bias per magnitude unit, applied with the source term: exp(slope*(Mw-ref))
        "mw_ref": 8.0,
        "mw_slope_lambda": 4.0,    # ridge penalty on mw_slope (fitted only when every row carries "mw")
        "ridge_lambda": 1.0,
        "obs_floor_m": 0.05,
        "sigma_clip": [0.4, 1.5],
        "fitted": None,
    },
}

_PARAMS_PATH = None  # resolved lazily so tests can point TSUNAMISIM_DATA_DIR elsewhere


def params_path() -> Path:
    return Path(_PARAMS_PATH) if _PARAMS_PATH else data_dir() / "forecast_params.json"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "site_log":
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


_PARAMS_CACHE: dict = {}


def load_params(path: str | Path | None = None) -> dict:
    """DEFAULT_PARAMS overlaid with data/v1/forecast_params.json (if present). Returns a fresh copy."""
    p = Path(path) if path else params_path()
    try:
        st = p.stat()
        sig = (str(p), st.st_mtime_ns, st.st_size)
    except OSError:
        sig = (str(p), None, None)
    hit = _PARAMS_CACHE.get(sig)
    if hit is None:
        over = json.loads(p.read_text()) if sig[1] is not None else {}
        over.pop("_resolved", None)
        hit = _merge(DEFAULT_PARAMS, over)
        hit["_resolved"] = True
        _PARAMS_CACHE.clear()
        _PARAMS_CACHE[sig] = hit
    return copy.deepcopy(hit)


def resolve_params(params=None) -> dict:
    """None -> load_params(); a str/Path -> that file over the defaults; a dict -> merged over load_params() (so a
    partial override such as {"uncertainty": {"sigma_ln": 1.0}} works)."""
    if params is None:
        return load_params()
    if isinstance(params, (str, Path)):
        return load_params(params)
    if isinstance(params, dict):
        if params.get("_resolved"):
            return params
        out = _merge(load_params(), params)
        out["_resolved"] = True
        return out
    raise TypeError("params must be None, a path or a dict")


def uncalibrated_params(params: dict | None = None) -> dict:
    """``params`` with everything ``calibrate`` fits reset: no global scale, no site factors, no magnitude slope,
    Z = H2, and the default log-errors (sigma_ln, sigma_ln_dart). Refitting from this is idempotent."""
    p = copy.deepcopy(resolve_params(params))
    cal = p.setdefault("calibration", {})
    cal.update({"log_scale_source": 0.0, "log_scale_coast": 0.0, "zh_log_ratio": 0.0, "site_log": {}, "mw_slope": 0.0,
                "fitted": None})
    u = p.setdefault("uncertainty", {})
    u["sigma_ln"] = DEFAULT_PARAMS["uncertainty"]["sigma_ln"]
    u["sigma_ln_dart"] = DEFAULT_PARAMS["uncertainty"]["sigma_ln_dart"]
    return p


# --------------------------------------------------------------------------------------------------------------------
# time helpers (ISO-8601 'Z' <-> epoch seconds)

def _to_epoch(t) -> float:
    if isinstance(t, (int, float)):
        return float(t)
    s = str(t).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _to_iso(epoch: float) -> str:
    return datetime.fromtimestamp(round(epoch), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------------------------------------
# travel times

def rupture_length_km(mw: float, params: dict | None = None) -> float:
    s = (resolve_params(params) if params is not None else DEFAULT_PARAMS)["source"]
    return 10 ** (s["l_a"] * float(mw) + s["l_b"])


class _Graph:
    """Ocean-cell graph (CSR, seconds) for one grid and travel-time parameter set."""

    def __init__(self, grid: BathyGrid, tt: dict):
        self.grid = grid
        nlat, nlon = grid.nlat, grid.nlon
        ocean = grid.ocean
        depth = np.maximum(grid.depth, float(tt["h_min_m"]))
        slow = np.where(ocean, 1.0 / (float(tt.get("speed_factor", 1.0)) * np.sqrt(G * depth)), 0.0)  # s/m
        n = int(ocean.sum())
        node = -np.ones((nlat, nlon), dtype=np.int32)
        node[ocean] = np.arange(n, dtype=np.int32)
        self.node = node
        self.n = n
        lat_r = np.radians(grid.lats)
        dlon_r = math.radians(grid.dlon)

        if int(tt["neighbours"]) == 8:
            half = [(0, 1), (1, 0), (1, 1), (1, -1)]
        elif int(tt["neighbours"]) == 16:
            half = [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]
        else:
            raise ValueError("travel_time.neighbours must be 8 or 16")
        offsets = half + [(-di, -dj) for di, dj in half]

        # Build the CSR directly in two passes (count, then scatter): rows come out grouped, columns in the fixed
        # offset order, no COO round trip and no (node x offset) float table; peak ~1.3x the final matrix.
        # Edge rules are symmetric, so a->b exists iff b->a does.
        I, J = np.nonzero(ocean)
        I = I.astype(np.int32)
        J = J.astype(np.int32)
        slow_a = slow[I, J]

        def edges(di: int, dj: int, want_weights: bool):
            i2 = I + di
            inside = (i2 >= 0) & (i2 < nlat)
            i2c = np.clip(i2, 0, nlat - 1)
            j2 = (J + dj) % nlon
            valid = inside & ocean[i2c, j2]
            if abs(di) == 1 and abs(dj) == 1:
                # diagonal: at least one of the two orthogonal cells must be ocean (no leaking through land corners)
                valid &= ocean[i2c, J] | ocean[I, j2]
            elif abs(di) == 1 and abs(dj) == 2:
                # knight move: both cells it crosses must be ocean
                js = (J + (1 if dj > 0 else -1)) % nlon
                valid &= ocean[I, js] & ocean[i2c, js]
            elif abs(di) == 2:
                ic = np.clip(I + (1 if di > 0 else -1), 0, nlat - 1)
                valid &= ocean[ic, J] & ocean[ic, j2]
            if not want_weights:
                return valid
            idx = np.nonzero(valid)[0]
            p1 = lat_r[I[idx]]
            p2 = lat_r[i2c[idx]]
            # great-circle length between the two cell centres (haversine), metres
            h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dj * dlon_r / 2) ** 2
            dist_m = 2 * EARTH_RADIUS_KM * 1000.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
            w = dist_m * 0.5 * (slow_a[idx] + slow[i2c[idx], j2[idx]])
            return idx, node[i2c[idx], j2[idx]], w

        counts = np.zeros(n, dtype=np.int32)
        for di, dj in offsets:
            counts += edges(di, dj, False)
        indptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(counts, out=indptr[1:])
        nnz = int(indptr[-1])
        indices = np.empty(nnz, dtype=np.int32)
        data = np.empty(nnz, dtype=np.float64)
        pos = indptr[:-1].copy()
        for di, dj in offsets:
            idx, tgt, w = edges(di, dj, True)
            at = pos[idx]
            indices[at] = tgt
            data[at] = w
            pos[idx] += 1
        del pos, counts
        self.csr = csr_matrix((data, indices, indptr), shape=(n, n), copy=False)


_GRAPH_LOCK = threading.Lock()
_GRAPHS: dict = {}
_FIELDS: dict = {}
_FIELDS_MAX = 16  # ~4 MB each
_FIELDS_LOCK = threading.Lock()  # eviction must not race under the runner's --parallel threads


def _tt_params(params: dict | None) -> dict:
    return resolve_params(params)["travel_time"]


def _seed_radius_frac(params: dict | None) -> float:
    return float(_tt_params(params).get("seed_radius_over_l", 0.5))


def _gkey(grid: BathyGrid, tt: dict) -> tuple:
    return (grid.key, int(tt["neighbours"]), float(tt["h_min_m"]), float(tt.get("speed_factor", 1.0)))


def _graph(grid: BathyGrid, tt: dict) -> _Graph:
    gk = _gkey(grid, tt)
    with _GRAPH_LOCK:
        g = _GRAPHS.get(gk)
        if g is None:
            g = _Graph(grid, tt)
            _GRAPHS[gk] = g
    return g


def field_key(lat: float, lon: float, mw: float | None) -> tuple:
    """The cache key: the epicentre and magnitude rounded to 0.1 (the field is computed for the rounded values)."""
    la = round(float(lat), 1) + 0.0
    lo = round(float(wrap_lon(lon)), 1) + 0.0
    if lo >= 180.0:
        lo -= 360.0
    m = None if mw is None else round(float(mw), 1) + 0.0
    return (la, lo, m)


def field_tag(grid: BathyGrid, params: dict | None) -> str:
    """Hash of everything besides (lat, lon, mw) that changes a travel-time field: grid, edges, speeds, seeding."""
    p = resolve_params(params)
    tt, s = p["travel_time"], p["source"]
    blob = json.dumps(["graph-v2", grid.key, int(tt["neighbours"]), float(tt["h_min_m"]), float(tt.get("speed_factor", 1.0)),
                       float(tt.get("seed_radius_over_l", 0.5)), float(s["l_a"]), float(s["l_b"])])
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def _disk_path(tag: str, key: tuple) -> Path:
    la, lo, m = key
    name = f"{la:+06.1f}_{lo:+06.1f}_{'none' if m is None else f'{m:.1f}'}.npy"
    return cache_dir() / "ttt_cache" / tag / name


def travel_time_field(lat: float, lon: float, mw: float | None = None, params: dict | None = None,
                      grid: BathyGrid | None = None, use_disk: bool = True) -> np.ndarray:
    """Tsunami travel-time field (seconds after origin, float32, shape (nlat, nlon); inf where unreachable/land).

    Seeds (t = 0): every ocean cell within seed_radius_over_l * L (default L/2) of the epicentre rounded to 0.1 deg,
    L = 10**(0.5 * Mw - 1.8) km with Mw rounded to 0.1; with no Mw (or no ocean cell in that radius) the nearest
    ocean cell to the epicentre. Fields are float32 whether computed or read from the disk cache (bit-identical).
    """
    grid = grid or load_bathy()
    params = resolve_params(params)
    tt = _tt_params(params)
    key = field_key(lat, lon, mw)
    tag = field_tag(grid, params)
    mkey = (tag,) + key
    f = _FIELDS.get(mkey)
    if f is not None:
        return f
    path = _disk_path(tag, key)
    if use_disk and path.exists():
        try:
            f = np.load(path, allow_pickle=False)
            if f.shape != (grid.nlat, grid.nlon) or f.dtype != np.float32:
                f = None
        except (OSError, ValueError):
            f = None
    if f is None:
        f = _compute_field(grid, tt, key, params)
        if use_disk:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
                with open(tmp, "wb") as fh:
                    np.save(fh, f, allow_pickle=False)
                os.replace(tmp, path)
            except OSError:
                pass
    f.setflags(write=False)
    with _FIELDS_LOCK:
        while len(_FIELDS) >= _FIELDS_MAX:
            _FIELDS.pop(next(iter(_FIELDS)), None)
        _FIELDS[mkey] = f
    return f


def _seed_nodes(grid: BathyGrid, g: _Graph, key: tuple, params: dict | None) -> np.ndarray:
    la, lo, m = key
    if m is not None:
        radius_km = rupture_length_km(m, resolve_params(params)) * _seed_radius_frac(params)
        ii, jj, _ = grid.cells_within(la, lo, math.degrees(radius_km / EARTH_RADIUS_KM))
        nodes = g.node[ii, jj]
        nodes = nodes[nodes >= 0]
        if nodes.size:
            return np.unique(nodes)
    # nearest ocean cell (expanding search)
    for rad in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 45.0, 180.0):
        ii, jj, d = grid.cells_within(la, lo, rad)
        nodes = g.node[ii, jj]
        ok = nodes >= 0
        if ok.any():
            d, nodes = d[ok], nodes[ok]
            return np.array([nodes[np.lexsort((nodes, d))[0]]])
    raise ValueError("no ocean cell found")


def _compute_field(grid: BathyGrid, tt: dict, key: tuple, params: dict | None) -> np.ndarray:
    g = _graph(grid, tt)
    seeds = _seed_nodes(grid, g, key, params)
    dist = dijkstra(g.csr, directed=True, indices=seeds, min_only=True)
    out = np.full((grid.nlat, grid.nlon), np.inf, dtype=np.float32)
    out[grid.ocean] = dist.astype(np.float32)
    return out


@functools.lru_cache(maxsize=8192)
def _cells_near(grid_key: str, lat: float, lon: float, radius: float) -> tuple:
    grid = load_bathy()
    if grid.key != grid_key:  # pragma: no cover - only with a custom grid
        raise KeyError("grid changed")
    ii, jj, _ = grid.cells_within(lat, lon, radius)
    ok = grid.ocean[ii, jj]
    return ii[ok], jj[ok]


def eta_at(field: np.ndarray, lat: float, lon: float, params: dict | None = None,
           grid: BathyGrid | None = None) -> float | None:
    """Travel time (s) to a point: minimum of the field over ocean cells within eta_radius_deg; None if none."""
    grid = grid or load_bathy()
    radius = float(_tt_params(params)["eta_radius_deg"])
    if grid is load_bathy():
        ii, jj = _cells_near(grid.key, round(float(lat), 4), round(float(wrap_lon(lon)), 4), radius)
    else:
        ii, jj, _ = grid.cells_within(lat, lon, radius)
        ok = grid.ocean[ii, jj]
        ii, jj = ii[ok], jj[ok]
    if ii.size == 0:
        return None
    v = float(np.min(field[ii, jj]))
    return v if math.isfinite(v) else None


def travel_times(source: dict, points: list[dict], params: dict | None = None) -> dict:
    """{point_id: eta_utc or None} for a source {origin_utc, lat, lon, mag}."""
    p = resolve_params(params)
    f = travel_time_field(source["lat"], source["lon"], source.get("mag"), params=p)
    t0 = _to_epoch(source["origin_utc"])
    out = {}
    for pt in points:
        tt = eta_at(f, pt["lat"], pt["lon"], params=p)
        out[pt["id"]] = None if tt is None else _to_iso(t0 + tt)
    return out


def etas(source: dict, points: list[dict], params: dict | None = None) -> dict:
    """Alias of travel_times (the session's ETA hook): {point_id: eta_utc or None}."""
    return travel_times(source, points, params)


# --------------------------------------------------------------------------------------------------------------------
# amplitude

def _interp_pairs(x: float, pairs: list) -> float:
    xs = [float(a) for a, _ in pairs]
    ys = [float(b) for _, b in pairs]
    return float(np.interp(x, xs, ys))


def auxiliary_plane(strike: float, dip: float, rake: float) -> tuple[float, float, float]:
    """The other nodal plane (strike, dip, rake) of a double couple, degrees (Aki & Richards conventions)."""
    f, d, r = (math.radians(x) for x in (strike, dip, rake))
    # normal and slip of plane 1 in (north, east, down)
    n = (-math.sin(d) * math.sin(f), math.sin(d) * math.cos(f), -math.cos(d))
    sl = (math.cos(r) * math.cos(f) + math.sin(r) * math.cos(d) * math.sin(f),
          math.cos(r) * math.sin(f) - math.sin(r) * math.cos(d) * math.cos(f),
          -math.sin(r) * math.sin(d))
    n2, s2 = sl, n
    if n2[2] > 0:  # keep the normal pointing up (hanging-wall convention)
        n2, s2 = tuple(-x for x in n2), tuple(-x for x in s2)
    d2 = math.acos(max(-1.0, min(1.0, -n2[2])))
    f2 = math.atan2(-n2[0], n2[1])
    if abs(math.sin(d2)) < 1e-12:
        r2 = 0.0
    else:
        sin_r = -s2[2] / math.sin(d2)
        cos_r = s2[0] * math.cos(f2) + s2[1] * math.sin(f2)
        r2 = math.atan2(sin_r, cos_r)
    strike2 = math.degrees(f2) % 360.0
    if strike2 >= 360.0:  # -1e-14 % 360 rounds to 360.0
        strike2 = 0.0
    return (strike2, math.degrees(d2), math.degrees(r2))


def mechanism(strike, dip, rake) -> dict:
    """Plane-independent mechanism summary: dip-slip share max(sin^2 rake) over both planes, sense, and the strike of
    the shallower-dipping plane (taken as the fault plane for directivity). Missing angles give an unknown mechanism."""
    if rake is None:
        return {"known": False, "dip_share": 1.0, "reverse": True, "strike": strike}
    rake = float(rake)
    share = math.sin(math.radians(rake)) ** 2
    fault_strike = None if strike is None else float(strike)
    if strike is not None and dip is not None:
        s2, d2, r2 = auxiliary_plane(float(strike), float(dip), rake)
        share = max(share, math.sin(math.radians(r2)) ** 2)
        if d2 < float(dip):
            fault_strike = s2
    return {"known": True, "dip_share": share, "reverse": math.sin(math.radians(rake)) >= 0, "strike": fault_strike}


def source_terms(source: dict, params: dict | None = None) -> dict:
    """Scaling-law source: M0, L, W, mean slip D, mechanism coefficient, uplift u0, R0 and directivity gain g."""
    p = resolve_params(params)
    s, pr = p["source"], p["propagation"]
    mw = float(source["mag"])
    depth = source.get("depth_km")
    depth = float(s["default_depth_km"]) if depth is None else float(depth)
    rake = source.get("rake")
    m0 = 10 ** (1.5 * mw + 9.1)
    L = rupture_length_km(mw, p)
    W = min(L / 2.0, float(s["w_max_km"]))
    D = m0 / (float(s["mu_pa"]) * L * 1e3 * W * 1e3)
    mech = mechanism(source.get("strike"), source.get("dip"), rake)
    dip_share = mech["dip_share"]
    if not mech["known"]:
        # unknown rake: assume a thrust (conservative); the depth taper handles intermediate and deep events
        c = float(s["c_thrust"])
    else:
        c_dip = float(s["c_thrust"]) if mech["reverse"] else float(s["c_normal"])
        c = float(s["c_strike_slip"]) + (c_dip - float(s["c_strike_slip"])) * dip_share
    taper = _interp_pairs(depth, s["depth_taper_km"])
    u0 = c * taper * D
    g = float(pr["directivity_gmax"]) * max(0.0, 1.0 - W / L) * dip_share
    return {"m0": m0, "L_km": L, "W_km": W, "slip_m": D, "c_mech": c, "dip_share": dip_share, "depth_taper": taper,
            "u0_m": u0, "R0_km": float(pr["r0_over_l"]) * L, "directivity_g": g, "fault_strike": mech["strike"],
            "depth_km": depth}


def deep_amplitude(source: dict, lat, lon, params: dict | None = None, terms: dict | None = None):
    """Deep-water (no coastal amplification, no calibration) amplitude in m at point(s)."""
    p = resolve_params(params)
    pr = p["propagation"]
    t = terms or source_terms(source, p)
    R = np.asarray(haversine_km(source["lat"], source["lon"], lat, lon), dtype=np.float64)
    if pr.get("spherical", True):
        delta = R / EARTH_RADIUS_KM
        X = EARTH_RADIUS_KM * np.sin(np.minimum(delta, math.pi))
        X = np.where(delta > math.pi / 2, np.maximum(X, float(pr["antipode_floor_km"])), X)
    else:
        X = R
    spread = np.sqrt(t["R0_km"] / (t["R0_km"] + X))
    strike = t.get("fault_strike")
    if strike is None or t["directivity_g"] == 0.0:
        d = np.ones_like(R)
    else:
        az = np.asarray(initial_bearing_deg(source["lat"], source["lon"], lat, lon), dtype=np.float64)
        d = 1.0 - t["directivity_g"] * np.cos(2.0 * np.radians(az - float(strike)))
    a = float(pr["split"]) * t["u0_m"] * spread * d
    return float(a) if np.ndim(a) == 0 else a


@functools.lru_cache(maxsize=8192)
def _h_off_cached(grid_key: str, lat: float, lon: float, ann0: float, ann1: float, fb: float, lo: float,
                  hi: float) -> float:
    grid = load_bathy()
    return _h_off(grid, lat, lon, ann0, ann1, fb, lo, hi)


def _h_off(grid: BathyGrid, lat, lon, ann0, ann1, fb, lo, hi) -> float:
    ii, jj, d = grid.cells_within(lat, lon, ann1)
    ok = grid.ocean[ii, jj] & (d >= ann0)
    if ok.any():
        h = float(np.median(grid.depth[ii[ok], jj[ok]]))
    else:
        ii, jj, d = grid.cells_within(lat, lon, fb)
        ok = grid.ocean[ii, jj]
        if not ok.any():
            return float("nan")
        d, ii, jj = d[ok], ii[ok], jj[ok]
        k = np.lexsort((jj, ii, d))[0]
        h = float(grid.depth[ii[k], jj[k]])
    return float(min(max(h, lo), hi))


def offshore_depth(lat: float, lon: float, params: dict | None = None, grid: BathyGrid | None = None) -> float:
    """h_off: median depth of ocean cells in the annulus around a point (fallback: nearest ocean cell)."""
    c = resolve_params(params)["coast"]
    a0, a1 = c["h_off_annulus_deg"]
    lo, hi = c["h_off_clip_m"]
    grid = grid or load_bathy()
    args = (round(float(lat), 4), round(float(wrap_lon(lon)), 4), float(a0), float(a1), float(c["h_off_fallback_deg"]),
            float(lo), float(hi))
    if grid is load_bathy():
        return _h_off_cached(grid.key, *args)
    return _h_off(grid, *args)


def coastal_amplification(lat: float, lon: float, params: dict | None = None) -> float:
    c = resolve_params(params)["coast"]
    h = offshore_depth(lat, lon, params)
    if not math.isfinite(h):
        return 1.0
    return (h / float(c["h_coast_m"])) ** float(c["green_exponent"])


def _p_exceed(median: float, sigma: float, theta: float) -> float:
    if median <= 0:
        return 0.0
    z = (math.log(theta) - math.log(median)) / (sigma * math.sqrt(2.0))
    return 0.5 * math.erfc(z)


def _mw_term(source: dict, cal: dict) -> float:
    slope = float(cal.get("mw_slope", 0.0) or 0.0)
    if slope == 0.0 or source.get("mag") is None:
        return 0.0
    return slope * (float(source["mag"]) - float(cal.get("mw_ref", 8.0)))


def _spike_free(r: np.ndarray, spike_m: float | None, window: int = 11) -> np.ndarray:
    """Mask of samples within spike_m of the centred running median (window samples); all True if spike_m is None.
    Drops transmission glitches (single samples or short blocks metres off) that dart.spike_mask flags in the data."""
    if spike_m is None or r.size < 3:
        return np.ones(r.size, dtype=bool)
    h = window // 2
    pad = np.pad(r, h, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, window), axis=1)
    return np.abs(r - med) <= float(spike_m)


def normalize_dart_obs(dart_obs, params: dict | None = None) -> list[dict]:
    """Accept either form and return [{station, lat, lon, eta_utc, max_abs_resid_m, minutes_after_eta}]:

    - a list of such dicts (the engine's own form), returned as given (sorted by station), or
    - the session's form {station: {lat, lon, eta_utc, t_utc: [...], residual_m: [...]}}: max |residual| over samples
      from the ETA to ETA + ``dart_window_h`` (glitches more than ``dart_spike_m`` from the running median dropped),
      and minutes_after_eta = (last such sample - ETA) / 60. This matches the DART rows of the calibration.
    """
    if not dart_obs:
        return []
    u = resolve_params(params)["uncertainty"]
    win = u.get("dart_window_h")
    spike = u.get("dart_spike_m")
    if isinstance(dart_obs, dict):
        rows = []
        for st in sorted(dart_obs, key=str):
            e = dart_obs[st] or {}
            row = {"station": str(st), "lat": e.get("lat"), "lon": e.get("lon"), "eta_utc": e.get("eta_utc"),
                   "max_abs_resid_m": e.get("max_abs_resid_m"), "minutes_after_eta": e.get("minutes_after_eta")}
            ts, rs = e.get("t_utc"), e.get("residual_m")
            if ts is not None and rs is not None:
                eta = _to_epoch(e["eta_utc"]) if e.get("eta_utc") is not None else None
                pairs = sorted((_to_epoch(t), float(r)) for t, r in zip(ts, rs)
                               if r is not None and math.isfinite(float(r)) and (eta is None or _to_epoch(t) >= eta))
                if pairs and spike is not None:
                    keep = _spike_free(np.array([r for _, r in pairs]), spike)
                    pairs = [pr for pr, k in zip(pairs, keep) if k]
                if pairs and eta is not None and win is not None:
                    pairs = [pr for pr in pairs if pr[0] <= eta + float(win) * 3600.0]
                if pairs:
                    row["max_abs_resid_m"] = max(abs(r) for _, r in pairs)
                    if eta is not None:
                        row["minutes_after_eta"] = (max(t for t, _ in pairs) - eta) / 60.0
                else:
                    row["max_abs_resid_m"], row["minutes_after_eta"] = None, None
            rows.append(row)
        return rows
    return sorted((dict(o) for o in dart_obs), key=lambda o: str(o.get("station")))


def dart_scale(source: dict, dart_obs, params: dict | None = None) -> dict:
    """Observed / predicted DART amplitude: exp(median, or mean, of the per-DART log ratios) over DARTs with at least
    dart_min_minutes_after_eta of data after their ETA and an uncalibrated deep-water prediction >= dart_min_pred_m
    (weaker predicted signals are mostly noise and tide-fit error). Clipped to dart_scale_clip."""
    p = resolve_params(params)
    u, cal = p["uncertainty"], p["calibration"]
    used = []
    obs_rows = normalize_dart_obs(dart_obs, p)
    min_pred = float(u.get("dart_min_pred_m") or 0.0)
    if obs_rows:
        terms = source_terms(source, p)
        for ob in obs_rows:
            mins = ob.get("minutes_after_eta")
            obs = ob.get("max_abs_resid_m")
            if (mins is None or obs is None or ob.get("lat") is None or ob.get("lon") is None
                    or float(mins) < float(u["dart_min_minutes_after_eta"])):
                continue
            raw = deep_amplitude(source, float(ob["lat"]), float(ob["lon"]), p, terms)
            if raw < min_pred:
                continue
            pred = raw * math.exp(float(cal["log_scale_source"]) + _mw_term(source, cal))
            floor = float(u["min_amp_m"])
            used.append({"station": ob.get("station"), "observed_m": float(obs), "predicted_m": round(pred, 4),
                         "ratio": max(float(obs), floor) / max(pred, floor)})
    if not used:
        return {"scale": 1.0, "n": 0, "used": []}
    logs = [math.log(x["ratio"]) for x in used]
    agg = float(np.median(logs)) if u.get("dart_aggregate", "median") == "median" else sum(logs) / len(logs)
    s = math.exp(agg)
    lo, hi = u["dart_scale_clip"]
    s = min(max(s, float(lo)), float(hi))
    return {"scale": s, "n": len(used), "used": used}


def forecast(source: dict, points: list[dict], dart_obs: list[dict] | None = None, params: dict | None = None,
             details: bool = False) -> dict:
    """Deterministic amplitude + arrival forecast.

    source: {origin_utc, lat, lon, depth_km, mag, strike, dip, rake} (strike/dip/rake/depth may be None).
    points: [{id, lat, lon, kind: "zone" | "dart" | "gauge"}].
    dart_obs: [{station, lat, lon, eta_utc, max_abs_resid_m, minutes_after_eta}], or the session's
    {station: {lat, lon, eta_utc, t_utc, residual_m}} (see normalize_dart_obs), or None.
    params: None (data/v1/forecast_params.json over the defaults), a path, or a (partial) dict merged over that.
    Returns {point_id: {eta_utc, median_m, median_z_m, sigma_ln, p03, p1, p3}}; median_m is the H2 (half-swing)
    median used for P(>=0.3 m), median_z_m the crest median used for P(>=1 m) and P(>=3 m).
    With details=True a "_meta" entry carries the source terms and the DART scaling.
    """
    p = resolve_params(params)
    cal, u, c = p["calibration"], p["uncertainty"], p["coast"]
    terms = source_terms(source, p)
    field = travel_time_field(source["lat"], source["lon"], source.get("mag"), params=p)
    t0 = _to_epoch(source["origin_utc"])
    ds = dart_scale(source, dart_obs, p)
    scaled = ds["n"] > 0
    sigma = float(u["sigma_ln_dart"]) if scaled else float(u["sigma_ln"])
    src_factor = ds["scale"] * math.exp(float(cal["log_scale_source"]) + _mw_term(source, cal))
    zh = math.exp(float(cal["zh_log_ratio"]))
    site_log = cal.get("site_log") or {}
    floor = float(u["min_amp_m"])
    out: dict = {}
    if points:
        lats = np.array([float(pt["lat"]) for pt in points])
        lons = np.array([float(pt["lon"]) for pt in points])
        deep = np.atleast_1d(deep_amplitude(source, lats, lons, p, terms))
    for k, pt in enumerate(points):
        tt = eta_at(field, pt["lat"], pt["lon"], params=p)
        kind = pt.get("kind", "zone")
        a = float(deep[k]) * src_factor
        if kind != "dart":
            h = offshore_depth(pt["lat"], pt["lon"], p)
            amp = 1.0 if not math.isfinite(h) else (h / float(c["h_coast_m"])) ** float(c["green_exponent"])
            a *= amp * math.exp(float(cal["log_scale_coast"]) + float(site_log.get(pt["id"], 0.0)))
        med = max(a, floor)
        med_z = med * zh
        out[pt["id"]] = {
            "eta_utc": None if tt is None else _to_iso(t0 + tt),
            "median_m": round(med, 4),
            "median_z_m": round(med_z, 4),
            "sigma_ln": sigma,
            "p03": round(_p_exceed(med, sigma, 0.3), 4),
            "p1": round(_p_exceed(med_z, sigma, 1.0), 4),
            "p3": round(_p_exceed(med_z, sigma, 3.0), 4),
        }
    if details:
        out["_meta"] = {"terms": terms, "dart": ds, "sigma_ln": sigma, "field_key": list(field_key(
            source["lat"], source["lon"], source.get("mag")))}
    return out


# --------------------------------------------------------------------------------------------------------------------
# calibration

def calibrate(rows: list[dict], dart_rows: list[dict] | None = None, params: dict | None = None,
              write: bool = True, path: str | Path | None = None) -> dict:
    """Fit the calibration block from dev-event truth and (optionally) write forecast_params.json.

    rows: [{event_id, zone_id, observed_H2, observed_Z, predicted_median}] where predicted_median is the coastal
    median from ``forecast(..., params=uncalibrated_params())`` (no site factors, no global scale). If every row also
    carries "mw" (the event magnitude used for the prediction), a ridge-shrunk magnitude slope is fitted too.
    dart_rows (optional): [{event_id, station, observed_m, predicted_m}] with predicted_m the uncalibrated deep-water
    DART prediction; they set log_scale_source (deep-water bias), and log_scale_coast becomes the rest.

    Model: ln(max(H2, f)) - ln(max(pred, f)) = b + s_zone + e, with a ridge penalty lambda * sum(s_zone^2) (shrinks
    zones with few events toward 0), b unpenalised. sigma_ln = residual RMS with n - trace(hat) dof, clipped.
    zh_log_ratio = mean ln(Z / H2) over rows with both above the floor. Deterministic (rows are sorted first).
    """
    p = copy.deepcopy(resolve_params(params))
    p.pop("_resolved", None)
    cal = p["calibration"]
    f = float(cal["obs_floor_m"])
    lam = float(cal["ridge_lambda"])
    use = [r for r in rows if r.get("observed_H2") is not None and r.get("predicted_median") is not None]
    use.sort(key=lambda r: (str(r["event_id"]), str(r["zone_id"])))
    if not use:
        raise ValueError("calibrate: no usable rows")
    zones = sorted({str(r["zone_id"]) for r in use})
    zi = {z: k for k, z in enumerate(zones)}
    n, m = len(use), len(zones)
    y = np.array([math.log(max(float(r["observed_H2"]), f)) - math.log(max(float(r["predicted_median"]), f))
                  for r in use])
    fit_mw = all(r.get("mw") is not None for r in use) and len({float(r["mw"]) for r in use}) > 1
    ncol = 1 + m + (1 if fit_mw else 0)
    X = np.zeros((n, ncol))
    X[:, 0] = 1.0
    for k, r in enumerate(use):
        X[k, 1 + zi[str(r["zone_id"])]] = 1.0
        if fit_mw:
            X[k, -1] = float(r["mw"]) - float(cal.get("mw_ref", 8.0))
    P = np.diag([0.0] + [lam] * m + ([float(cal.get("mw_slope_lambda", 4.0))] if fit_mw else []))
    A = X.T @ X + P
    beta = np.linalg.solve(A, X.T @ y)
    resid = y - X @ beta
    hat_trace = float(np.trace(X @ np.linalg.solve(A, X.T)))
    dof = max(n - hat_trace, 1.0)
    sigma_fit = math.sqrt(float(resid @ resid) / dof)
    lo, hi = cal["sigma_clip"]
    sigma = min(max(sigma_fit, float(lo)), float(hi))

    b_src = 0.0
    if dart_rows:
        dr = [d for d in dart_rows if d.get("observed_m") is not None and d.get("predicted_m") is not None]
        if dr:
            b_src = float(np.mean([math.log(max(float(d["observed_m"]), f)) - math.log(max(float(d["predicted_m"]), f))
                                   for d in dr]))
    zh = [math.log(float(r["observed_Z"]) / float(r["observed_H2"])) for r in use
          if r.get("observed_Z") is not None and float(r["observed_Z"]) >= f and float(r["observed_H2"]) >= f]
    zh_ratio = float(np.clip(np.mean(zh), -1.0, 1.0)) if zh else 0.0

    cal["log_scale_source"] = round(b_src, 6)
    cal["log_scale_coast"] = round(float(beta[0]) - b_src, 6)
    cal["site_log"] = {z: round(float(beta[1 + zi[z]]), 6) for z in zones}
    cal["zh_log_ratio"] = round(zh_ratio, 6)
    cal["mw_slope"] = round(float(beta[-1]), 6) if fit_mw else 0.0
    cal["fitted"] = {
        "n_rows": n,
        "n_zones": m,
        "events": sorted({str(r["event_id"]) for r in use}),
        "n_dart_rows": len(dart_rows or []),
        "global_log_scale": round(float(beta[0]), 6),
        "sigma_fit": round(sigma_fit, 6),
        "dof": round(dof, 3),
    }
    p["uncertainty"]["sigma_ln"] = round(sigma, 6)
    p["uncertainty"]["sigma_ln_dart"] = round(min(float(p["uncertainty"]["sigma_ln_dart"]), sigma), 6)
    if write:
        out = Path(path) if path else params_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(p, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, out)
    return p


def write_default_params(path: str | Path | None = None) -> Path:
    """Write DEFAULT_PARAMS (uncalibrated) to forecast_params.json."""
    out = Path(path) if path else params_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(DEFAULT_PARAMS, indent=1, sort_keys=True) + "\n")
    return out
