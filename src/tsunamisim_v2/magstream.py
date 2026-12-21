"""Magnitude-stream emulator, magstream-2 (docs/v2/realworld.md, section 3; docs/v2/PLAN.md, M2 table).

ComCat releases a stream of earthquake solutions for a large earthquake: a fast NTWC origin (Mi), NEIC origins with
early magnitudes (Mwp, mb), NEIC W-phase solutions (an origin and a moment tensor, Mww) and their revisions, body-wave
and centroid moment tensors (Mwb, Mwc), and finite-fault models. This module fits a generative model of that stream
on ComCat histories (scripts/v2_fit_magstream.py) and draws streams for synthetic scenarios, in V1's
``comcat_versions.json`` row format (contract section 3). It also gives the exact log probability of a stream under
the model, vectorised over scenarios (``loglik``, which the oracle uses) and for one scenario (``logpdf``).

The model, per channel c (``CHANNELS``), independent across channels given the scenario except where a channel is
timed from another (``ANCHOR``):

- presence within 24 h: logistic in Mw, p_c(Mw) = 1 / (1 + exp(-(a_c + b_c (Mw - 7.5)))); NEIC's W-phase channel
  (us_ww) is always present (ComCat: 130 of the 131 M >= 7 events from 2017 on), so every episode has an origin;
- release times are whole seconds after the origin. The first release comes ceil(60 tau) s after the origin, or
  after the anchor channel's first release for a timed channel (Mwb, Mwc and finite-fault products come after NEIC's
  first W-phase solution), with log tau ~ a mixture of normals (mu_k + beta_c (Mw - 7.5), s_k), truncated to the 24 h;
- further releases: after each release the channel continues with probability q_c; the next release comes
  ceil(60 g) s later, with log(g / tau_prev) ~ N(mg_c, sg_c) truncated to g > GAP_MIN (tau_prev the previous
  release's recorded time, in minutes); releases after 24 h are not emitted;
- magnitude of the channel's first release: rounded to the channel's resolution from N(Mw + a + b (Mw - 7.5),
  sigma(Mw)), or (with probability p_exact) the rounded Mw itself; of a later release: rounded from
  N(Mw + rho (M_prev - Mw), tau) (revisions converge on the truth);
- magnitude type: categorical per channel; rows per release: a categorical pattern for the first release (us_ww:
  always with its origin) and one for later releases;
- origin rows: latitude and longitude Gaussian around the hypocentre (in degrees, sd_km / R and
  sd_km / (R cos lat0)), reported to a number of decimals drawn per row (NTWC: one decimal outside Alaska, three in
  Alaska); depth: a fixed depth with some probability (NEIC 10 km, more often for the first solution and for shallow
  events, probit in the hypocentre's depth; 35 km; NTWC 10 and 33 km), else Gaussian around the hypocentre's depth
  truncated below at ORIGIN_FLOOR_KM and reported to a drawn number of decimals;
- moment-tensor rows: north/east Gaussian offsets (km) from the centroid, reported to 4 decimals; depth on each
  product's own lattice (W-phase: NEIC's grid of nodes 11.5, 13.5, ... km, with its floor and its excess at
  23.5 km; Mwb whole km; Mwc 0.1 km) from a Gaussian around the centroid depth; strike, dip and rake Gaussian offsets
  from the scenario's; the centroid time lags the hypocentre by a delay drawn from the row's own reported magnitude
  (none for a share of solutions), so it carries no information about the scenario;
- finite-fault rows: the location, depth and time of the latest NEIC origin released before them (as ComCat's
  are), at a drawn precision: a deterministic function of released rows and scenario-free draws.

Every reported value is a rounding cell and enters the density as the cell's probability (normal CDF differences in
both tails; ``log_cell``), except the moment tensor's 4-decimal centroid and 2-decimal angles, whose density stands
for the cell (cells of 11 m and 0.01 degree against spreads of at least 1 km and 0.5 degree: relative error below
1e-5, and a scenario-independent factor). Only the us (NEIC) and at (NTWC) networks are modelled: PTWC's own products
(pt) are withheld in V1, and the US regional networks (ak, hv, ...) do not cover the zones.

Deterministic for a given seed. Release times assume a whole-second origin (the season generator's origins are
whole minutes).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import log_ndtr, ndtr, ndtri

VERSION = "magstream-2"
CHANNELS = ("at", "us_fast", "us_ww", "us_mwb", "us_mwc", "us_ff")
US_CHANNELS = ("us_fast", "us_ww", "us_mwb", "us_mwc", "us_ff")
SOURCES = {c: ("at" if c == "at" else "us") for c in CHANNELS}
ANCHOR = {"us_mwb": "us_ww", "us_mwc": "us_ww", "us_ff": "us_ww"}     # timed from the anchor's first release
MT_CHANNELS = ("us_ww", "us_mwb", "us_mwc")
HORIZON_MIN = 1440.0
HORIZON_S = 86400
MW_REF = 7.5
GROUP_S = 60.0           # rows of one channel released within this many seconds form one release
GAP_MIN = (GROUP_S + 2.0) / 60.0   # the model's gaps between releases of a channel are longer than this (minutes)
RESOLUTION = {"at": 0.1, "us_fast": 0.1, "us_ww": 0.1, "us_mwb": 0.1, "us_mwc": 0.1, "us_ff": 1e-4}
PATTERNS = ("origin", "moment-tensor", "origin+moment-tensor", "finite-fault")
REVIEW = {c: ("REVIEWED" if c == "at" else "reviewed") for c in CHANNELS}
# The emulator models the product stream of present-day operations. The train events show NEIC's first W-phase
# solution taking a median 33-41 min in 2014-2016 and 16-20 min from 2017 on, so every fit and the gate use the
# events from 2017 on (the split itself is unchanged).
ERA_START_UTC = "2017-01-01T00:00:00Z"
GAMMA_MAX = 1.5          # bound of the first-magnitude scatter's growth with Mw (per magnitude unit, log scale)
MIN_N_SLOPES = 10        # fewer events than this: no Mw slopes in a channel's first-magnitude or presence model
EARTH_R_KM = 6371.0
LOG_FLOOR = math.log(1e-300)
ORIGIN_FLOOR_KM = 5.0    # free origin depths are truncated below here (ComCat 2017+: no NEIC origin depth under
                         # 8.7 km that is not fixed; 1 of 104 NTWC depths under 5 km)
# NEIC's W-phase centroid depth grid (every Mww moment tensor of 2017+ sits on it: 2 km steps to 25.5, 5 km to 50.5,
# then 10 km)
MWW_NODES = tuple([11.5 + 2.0 * i for i in range(8)] + [30.5 + 5.0 * i for i in range(5)]
                  + [60.5 + 10.0 * i for i in range(65)])
DEPTH_REF_KM = 20.0      # the probit of NEIC's fixed 10-km depth is in (z_hypo - 20) / 10
MW_GRID_PER_SD = 32      # quadrature of the final-solution layer: grid step sd / 32
MW_KERNEL_SD = 8.0       # and the Gaussian kernel cut at 8 sd
DEPTH_STEP_PER_SD = 8    # the depth quadrature's step is also at most a moment tensor's depth spread / 8
DEPTH_SD_NEGLIGIBLE_KM = 1e-6   # a layer depth spread below this (1 mm) is no spread: the plain probability


# ---------------------------------------------------------------- small maths

def _phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _logpdf_norm(x: float, mu: float, s: float) -> float:
    return -0.5 * ((x - mu) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))


def _norm_logpdf_v(x, mu, s):
    s = np.asarray(s, np.float64)
    return -0.5 * ((np.asarray(x, np.float64) - mu) / s) ** 2 - np.log(s) - 0.5 * math.log(2.0 * math.pi)


def log_cell(lo, hi, mu, s) -> np.ndarray:
    """log P(lo < X <= hi), X ~ N(mu, s^2), vectorised; lo may be -inf and hi +inf. Taken in the tail the cell lies
    in (log_ndtr), so it stays accurate far out; an empty cell gives -inf."""
    lo, hi, mu, s = np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (lo, hi, mu, s)))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        a = (lo - mu) / s
        b = (hi - mu) / s
        flip = a > 0.0
        la = log_ndtr(np.where(flip, -b, a))
        lb = log_ndtr(np.where(flip, -a, b))
        out = lb + np.log(-np.expm1(np.minimum(la - lb, 0.0)))
    out = np.where(b > a, out, -np.inf)
    return np.where(np.isnan(out), -np.inf, out)


def _lse(parts: list) -> np.ndarray:
    if not parts:
        return np.array(-np.inf)
    return np.logaddexp.reduce(np.stack(np.broadcast_arrays(*parts)), axis=0)


def _floor(x):
    return np.maximum(x, LOG_FLOOR)


def _log_rounded(m: float, mu: float, s: float, res: float) -> float:
    """log P(round_res(X) = m), X ~ N(mu, s): the rounding cell's probability."""
    return float(_floor(log_cell(m - res / 2, m + res / 2, mu, s)))


def _round_res(x: float, res: float) -> float:
    return round(round(x / res) * res, 4 if res < 0.01 else 1)


def _round_res_v(x: np.ndarray, res: float) -> np.ndarray:
    return np.round(np.rint(np.asarray(x, np.float64) / res) * res, 4 if res < 0.01 else 1)


def _round_dec(x: float, j: int) -> float:
    """x reported to j decimals, halves away from zero as ComCat's products round (a finite fault's 3-decimal copy of
    -78.7545 is -78.755); for a continuous value the cell of v is (v - h, v + h) either way."""
    f = 10.0 ** j
    a = math.floor(abs(x) * f + 0.5 + 1e-9) / f
    return round(math.copysign(a, x), j) if a else 0.0


def _on_lattice(x: float, j: int) -> bool:
    f = 10.0 ** j
    return abs(x * f - round(x * f)) < 1e-6


def n_decimals(x: float) -> int:
    """The fewest decimals that write x (up to 6)."""
    for j in range(7):
        if _on_lattice(x, j):
            return j
    return 6


def _lognorm_cdf(t: float, mu: float, s: float) -> float:
    return 0.0 if t <= 0 else _phi((math.log(t) - mu) / s)


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _wrap180_v(a):
    return np.mod(np.asarray(a, np.float64) + 180.0, 360.0) - 180.0


def aux_plane(strike: float, dip: float, rake: float) -> tuple[float, float, float]:
    """The auxiliary nodal plane (strike, dip, rake) of a double couple, degrees."""
    s, d, r = map(math.radians, (strike, dip, rake))
    # slip vector and normal in (north, east, down)
    n = np.array([-math.sin(d) * math.sin(s), math.sin(d) * math.cos(s), -math.cos(d)])
    u = np.array([math.cos(r) * math.cos(s) + math.sin(r) * math.cos(d) * math.sin(s),
                  math.cos(r) * math.sin(s) - math.sin(r) * math.cos(d) * math.cos(s),
                  -math.sin(r) * math.sin(d)])
    n2, u2 = u, n                       # the planes swap normal and slip
    if n2[2] > 0:                       # normal pointing up (negative down)
        n2, u2 = -n2, -u2
    d2 = math.acos(max(-1.0, min(1.0, -n2[2])))
    s2 = math.atan2(-n2[0], n2[1])
    r2 = math.atan2(-u2[2] / max(math.sin(d2), 1e-12),
                    u2[0] * math.cos(s2) + u2[1] * math.sin(s2))
    return (math.degrees(s2) % 360.0, math.degrees(d2), _wrap180(math.degrees(r2)))


def offsets_km(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
    """(north, east) of (lat, lon) from (lat0, lon0) in km (local tangent plane)."""
    dn = math.radians(lat - lat0) * EARTH_R_KM
    de = math.radians(_wrap180(lon - lon0)) * EARTH_R_KM * math.cos(math.radians(0.5 * (lat + lat0)))
    return dn, de


def _offsets_v(lat, lon, lat0: np.ndarray, lon0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dn = np.radians(lat - lat0) * EARTH_R_KM
    de = np.radians(_wrap180_v(lon - lon0)) * EARTH_R_KM * np.cos(np.radians(0.5 * (lat + lat0)))
    return dn, de


def move_km(lat0: float, lon0: float, dn: float, de: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(dn / EARTH_R_KM)
    lon = lon0 + math.degrees(de / (EARTH_R_KM * math.cos(math.radians(0.5 * (lat + lat0)))))
    return lat, _wrap180(lon)


def alaska(lat, lon):
    """NTWC's own area of responsibility as its solutions' precision shows it (three decimals there): north of 50 N
    and east of 165 E through 129 W (Aleutians, Komandorski, Alaska). Vectorised."""
    lat, lon = np.asarray(lat, np.float64), _wrap180_v(lon)
    return (lat > 50.0) & ((lon > 165.0) | (lon < -129.0))


# ---------------------------------------------------------------- streams from ComCat

@dataclass
class Release:
    delay_min: float
    mag: float
    mag_type: str
    pattern: str
    rows: list[dict] = field(default_factory=list)
    s: int = 0                      # release time, whole seconds after the origin


@dataclass
class EventStream:
    comcat_id: str
    origin: float
    mw: float
    lat: float
    lon: float
    depth_km: float
    channels: dict[str, list[Release]]
    mech: tuple[float, float, float] | None = None       # final us Mww nodal plane 1
    centroid: tuple[float, float, float] | None = None   # final us Mww centroid (lat, lon, depth)


def _epoch(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def channel_of(row: dict) -> str | None:
    """The model channel of a V1 comcat row, or None for rows the model does not cover."""
    src, prod, mt = row.get("source"), row.get("product"), str(row.get("mag_type") or "").lower()
    if row.get("mag") is None or row.get("withheld") or row.get("release_suspect"):
        return None
    if src == "at" and prod == "origin":
        return "at"
    if src != "us":
        return None
    if prod == "finite-fault":
        return "us_ff"
    if mt == "mww":
        return "us_ww"
    if mt == "mwb" and prod in ("origin", "moment-tensor"):
        return "us_mwb"
    if mt in ("mwc", "mwr", "mw") and prod in ("origin", "moment-tensor"):
        return "us_mwc"
    if prod == "origin":
        return "us_fast"
    return None


def _pattern(rows: list[dict]) -> str:
    prods = {r["product"] for r in rows}
    if "finite-fault" in prods:
        return "finite-fault"
    if prods == {"origin"}:
        return "origin"
    if prods == {"moment-tensor"}:
        return "moment-tensor"
    return "origin+moment-tensor"


def _group(rs: list[dict]) -> list[Release]:
    groups: list[list[dict]] = []
    for r in rs:
        if groups and (r["_delay"] - groups[-1][0]["_delay"]) * 60.0 <= GROUP_S:
            groups[-1].append(r)
        else:
            groups.append([r])
    return [Release(delay_min=g[0]["_delay"], mag=float(g[0]["mag"]), mag_type=str(g[0]["mag_type"] or "").lower(),
                    pattern=_pattern(g), rows=g, s=round(g[0]["_delay"] * 60.0)) for g in groups]


def event_stream(comcat_id: str, geo: dict, rows: list[dict]) -> EventStream | None:
    """Group an event's V1-format rows (fetch_comcat.extract_versions) into channel releases within 24 h."""
    pr = geo.get("properties") or {}
    coords = (geo.get("geometry") or {}).get("coordinates") or [None, None, None]
    if pr.get("mag") is None or pr.get("time") is None:
        return None
    origin = pr["time"] / 1000.0
    by: dict[str, list[dict]] = {c: [] for c in CHANNELS}
    for r in rows:
        c = channel_of(r)
        if c is None:
            continue
        d = (_epoch(r["release_utc"]) - origin) / 60.0
        if 0 < d <= HORIZON_MIN:
            by[c].append(dict(r, _delay=d))
    chans = {}
    for c, rs in by.items():
        rs.sort(key=lambda r: r["_delay"])
        chans[c] = _group(rs)
    mech = cen = None
    mts = [r for r in rows if r.get("source") == "us" and r.get("product") == "moment-tensor"
           and str(r.get("mag_type") or "").lower() == "mww" and r.get("strike") is not None]
    if mts:
        last = mts[-1]
        mech = (float(last["strike"]), float(last["dip"]), float(last["rake"]))
        if last.get("lat") is not None:
            cen = (float(last["lat"]), float(last["lon"]), float(last["depth_km"] or 0.0))
    return EventStream(comcat_id=comcat_id, origin=origin, mw=float(pr["mag"]), lat=float(coords[1]),
                       lon=float(coords[0]), depth_km=float(coords[2] or 0.0), channels=chans, mech=mech,
                       centroid=cen)


# ---------------------------------------------------------------- the model's pieces

def log_presence(p: dict, mw) -> tuple[np.ndarray, np.ndarray]:
    """(log p_c(Mw), log(1 - p_c(Mw))), vectorised."""
    pr = p["presence"]
    mw = np.asarray(mw, np.float64)
    if "fixed" in pr:
        v = float(pr["fixed"])
        return (np.full(mw.shape, math.log(v) if v > 0 else -np.inf),
                np.full(mw.shape, math.log1p(-v) if v < 1 else -np.inf))
    x = pr["a"] + pr["b"] * (mw - MW_REF)
    return -np.logaddexp(0.0, -x), -np.logaddexp(0.0, x)


def presence(p: dict, mw: float) -> float:
    return float(np.exp(log_presence(p, mw)[0]))


def delay_logcell(t0: float, t1: float, d: dict, mw) -> np.ndarray:
    """log P(t0 < tau <= t1) under the first-delay mixture at Mw (minutes; t0 >= 0, t1 may be inf), vectorised."""
    sh = d["beta"] * (np.asarray(mw, np.float64) - MW_REF)
    l0 = math.log(t0) if t0 > 0 else -math.inf
    l1 = math.log(t1) if math.isfinite(t1) else math.inf
    return _lse([math.log(c["w"]) + log_cell(l0, l1, c["mu"] + sh, c["sigma"]) for c in d["components"]])


def delay_cdf(t: float, d: dict, mw: float) -> float:
    if t <= 0:
        return 0.0
    sh = d["beta"] * (mw - MW_REF)
    return sum(c["w"] * _phi((math.log(t) - c["mu"] - sh) / c["sigma"]) for c in d["components"])


def delay_logpdf(t: float, d: dict, mw: float) -> float:
    sh = d["beta"] * (mw - MW_REF)
    p = sum(c["w"] * math.exp(_logpdf_norm(math.log(t), c["mu"] + sh, c["sigma"])) for c in d["components"])
    return math.log(max(p, 1e-300)) - math.log(t)


def _delay_sample(rng: np.random.Generator, d: dict, mw: float, upper: float) -> float:
    """tau from the mixture truncated to (0, upper]: the component with probability w_k F_k(upper) / F(upper), then
    the component's truncated inverse CDF."""
    sh = d["beta"] * (mw - MW_REF)
    comps = d["components"]
    fk = np.array([c["w"] * float(ndtr((math.log(upper) - c["mu"] - sh) / c["sigma"])) for c in comps])
    k = int(rng.choice(len(comps), p=fk / fk.sum()))
    c = comps[k]
    v = float(rng.random())
    z = float(ndtri(max(1e-300, v * float(ndtr((math.log(upper) - c["mu"] - sh) / c["sigma"])))))
    return min(upper, math.exp(c["mu"] + sh + c["sigma"] * z))


def first_release_logp(p: dict, s: int, base: int, mw) -> np.ndarray:
    """log P(the first release at second s | the anchor's first release at second base, or the origin: base 0)."""
    u = s - base
    top = HORIZON_MIN - base / 60.0
    if u < 1:
        return np.full(np.shape(mw), -np.inf)
    return (delay_logcell((u - 1) / 60.0, min(u / 60.0, top), p["delay"], mw)
            - delay_logcell(0.0, top, p["delay"], mw))


def not_yet_logp(p: dict, t_s: int, base: int, mw) -> np.ndarray:
    """log P(no release of the channel by second t_s | its anchor's first release at second base (0: the origin))."""
    lp1, lp0 = log_presence(p, mw)
    x = t_s - base
    if x <= 0:
        return np.zeros(np.shape(mw))
    top = HORIZON_MIN - base / 60.0
    lsf = (delay_logcell(min(x / 60.0, top), top, p["delay"], mw) - delay_logcell(0.0, top, p["delay"], mw))
    return np.logaddexp(lp0, lp1 + lsf)


def _gap_logcell(g0: float, g1: float, tau_prev: float, gp: dict) -> float:
    l0 = math.log(g0 / tau_prev) if g0 > 0 else -math.inf
    l1 = math.log(g1 / tau_prev) if math.isfinite(g1) else math.inf
    return float(log_cell(l0, l1, gp["mu"], gp["sigma"]))


def gap_logp(p: dict, s_prev: int, s: int) -> float:
    """log P(continue, then the next release at second s | the previous at s_prev): scenario-free."""
    u = s - s_prev
    lo, hi = max((u - 1) / 60.0, GAP_MIN), u / 60.0
    if hi <= GAP_MIN or p["continue"] <= 0:
        return LOG_FLOOR
    tp = s_prev / 60.0
    return (math.log(p["continue"]) + _gap_logcell(lo, hi, tp, p["gap"])
            - _gap_logcell(GAP_MIN, math.inf, tp, p["gap"]))


def trailing_logp(p: dict, s_last: int, t_s: int) -> float:
    """log P(no further release by second t_s | the last at s_last): scenario-free."""
    x = (t_s - s_last) / 60.0
    if x <= GAP_MIN:
        return 0.0
    tp = s_last / 60.0
    lsf = _gap_logcell(x, math.inf, tp, p["gap"]) - _gap_logcell(GAP_MIN, math.inf, tp, p["gap"])
    q = p["continue"]
    return float(np.logaddexp(math.log1p(-q) if q < 1 else -np.inf, (math.log(q) if q > 0 else -np.inf) + lsf))


def _gap_sample(rng: np.random.Generator, gp: dict, tau_prev: float) -> float:
    sf0 = float(ndtr(-(math.log(GAP_MIN / tau_prev) - gp["mu"]) / gp["sigma"]))
    v = float(rng.random())
    z = -float(ndtri(max(1e-300, v * sf0)))
    return max(GAP_MIN * (1 + 1e-12), tau_prev * math.exp(gp["mu"] + gp["sigma"] * z))


def sigma_first(m: dict, mw):
    """The sd of a channel's first magnitude at Mw: sigma exp(gamma (Mw - 7.5)) (errors grow with magnitude)."""
    return m["sigma"] * np.exp(m.get("gamma", 0.0) * (np.asarray(mw, np.float64) - MW_REF))


def _p_exact(m: dict, res: float) -> float:
    return m.get("p_exact", 0.0) if res >= 0.01 else 0.0


def log_first_mag_v(mag: float, mw, m: dict, res: float) -> np.ndarray:
    """log P(first magnitude = mag | Mw), vectorised. With probability p_exact the first solution is the final Mw
    itself (rounded to the channel's resolution): ComCat's final Mw is usually NEIC's W-phase Mww, and its first
    W-phase solution already equals it for most events. Otherwise mag = round(N(Mw + a + b (Mw - 7.5), sd(Mw)))."""
    mw = np.asarray(mw, np.float64)
    lp = log_cell(mag - res / 2, mag + res / 2, mw + m["a"] + m["b"] * (mw - MW_REF), sigma_first(m, mw))
    pe = _p_exact(m, res)
    if pe <= 0.0:
        return lp
    point = np.abs(mag - _round_res_v(mw, res)) < 1e-6
    return np.logaddexp(np.where(point, math.log(pe), -np.inf), math.log1p(-pe) + lp)


def log_first_mag(mag: float, mw: float, m: dict, res: float) -> float:
    return float(_floor(log_first_mag_v(mag, mw, m, res)))


def first_mag_cdf(mag: float, mw: float, m: dict, res: float) -> tuple[float, float]:
    """(P(first magnitude < mag), P(first magnitude = mag)) given Mw, for a lattice channel."""
    mu, sd, h = mw + m["a"] + m["b"] * (mw - MW_REF), float(sigma_first(m, mw)), res / 2
    f_lo, f_hi = _phi((mag - h - mu) / sd), _phi((mag + h - mu) / sd)
    pe, pt = _p_exact(m, res), _round_res(mw, res)
    below = (1 - pe) * f_lo + (pe if pt < mag - 1e-6 else 0.0)
    at = (1 - pe) * (f_hi - f_lo) + (pe if abs(pt - mag) < 1e-6 else 0.0)
    return below, at


def next_mag_logp(mag: float, prev: float, mw, m: dict, res: float) -> np.ndarray:
    mw = np.asarray(mw, np.float64)
    return log_cell(mag - res / 2, mag + res / 2, mw + m["rho"] * (prev - mw), m["tau"])


# ------------------------------------------------ reported values: depths, coordinates, centroid times, copies

def _mass_logps(dm: dict, k: int, zh, shape) -> list[tuple[float, np.ndarray]]:
    """[(value, log probability)] of a depth model's fixed depths for release index k and hypocentre depth zh."""
    out = []
    for m in dm.get("masses", []):
        if "probit" in m:
            a0, a1, b = m["probit"]
            x = (a0 if k == 0 else a1) + b * (np.asarray(zh, np.float64) - DEPTH_REF_KM) / 10.0
            out.append((float(m["value"]), np.broadcast_to(log_ndtr(x), shape)))
        else:
            out.append((float(m["value"]), np.full(shape, math.log(m["p"]) if m["p"] > 0 else -np.inf)))
    return out


def _free_depth_logp(d: float, mu: np.ndarray, dm: dict) -> np.ndarray:
    """The free part: a narrow Gaussian (bias, sd) and, for moment tensors, a wide one ``dm["wide"]`` (weight w,
    its own bias and sd: most revisions repeat a depth, a few jump), each on the model's lattice."""
    wide = dm.get("wide")
    if wide is None:
        return _free_one(d, mu, dm, dm["sd"])
    w = float(wide["w"])
    return np.logaddexp(math.log1p(-w) + _free_one(d, mu, dm, dm["sd"]),
                        math.log(w) + _free_one(d, mu + (wide["bias"] - dm["bias"]), dm, wide["sd"]))


def _free_one(d: float, mu: np.ndarray, dm: dict, s: float) -> np.ndarray:
    lat = dm["lattice"]
    if "nodes" in lat:
        nodes = lat["nodes"]
        i = int(np.argmin(np.abs(np.asarray(nodes) - d)))
        if abs(nodes[i] - d) > 1e-6:
            return np.full(mu.shape, -np.inf)
        lo = -np.inf if i == 0 else 0.5 * (nodes[i - 1] + nodes[i])
        hi = np.inf if i == len(nodes) - 1 else 0.5 * (nodes[i] + nodes[i + 1])
        return log_cell(lo, hi, mu, s)
    floor, kind = dm.get("floor"), dm.get("floor_kind", "truncate")
    parts = []
    for js, q in lat["decimals"].items():
        j = int(js)
        if q <= 0 or not _on_lattice(d, j):
            continue
        h = 0.5 * 10.0 ** -j
        lo, hi = d - h, d + h
        if floor is None:
            lp = log_cell(lo, hi, mu, s)
        elif kind == "absorb":                 # reported: round(max(y, floor))
            f0 = _round_dec(floor, j)
            if d < f0 - 1e-9:
                continue
            lp = log_cell(-np.inf if abs(d - f0) < 1e-9 else lo, hi, mu, s)
        else:                                  # y truncated to (floor, inf)
            if hi <= floor:
                continue
            lp = log_cell(max(lo, floor), hi, mu, s) - log_cell(floor, np.inf, mu, s)
        parts.append(math.log(q) + lp)
    return _lse(parts) if parts else np.full(mu.shape, -np.inf)


def depth_logp(d: float, mu, dm: dict, k: int = 0, zh=None) -> np.ndarray:
    """log P(reported depth d | latent mean mu) under depth model ``dm`` (release index k, hypocentre depth zh for a
    probit fixed depth), vectorised over mu and zh: sum_m pi_m [d = v_m] + (1 - sum_m pi_m) P_free(d | mu)."""
    mu = np.asarray(mu, np.float64)
    free = _free_depth_logp(float(d), mu, dm)
    ms = _mass_logps(dm, k, mu if zh is None else zh, mu.shape)
    if not ms:
        return free
    tot = np.sum(np.exp(np.stack([lp for _, lp in ms])), axis=0)
    parts = [np.log(np.maximum(1.0 - tot, 1e-300)) + free]
    parts += [lp for v, lp in ms if abs(float(d) - v) < 1e-6]
    return _lse(parts)


def depth_sample(rng: np.random.Generator, mu: float, dm: dict, k: int = 0, zh: float | None = None) -> float:
    u = float(rng.random())
    acc = 0.0
    for v, lp in _mass_logps(dm, k, mu if zh is None else zh, ()):
        acc += float(np.exp(lp))
        if u < acc:
            return float(v)
    s, lat = dm["sd"], dm["lattice"]
    floor, kind = dm.get("floor"), dm.get("floor_kind", "truncate")
    wide = dm.get("wide")
    if wide is not None and float(rng.random()) < float(wide["w"]):
        s, mu = wide["sd"], mu + (wide["bias"] - dm["bias"])
    v = float(rng.random())
    if floor is not None and kind == "truncate":
        y = mu - s * float(ndtri(max(1e-300, v * float(ndtr(-(floor - mu) / s)))))
        y = max(y, floor)
    else:
        y = mu + s * float(ndtri(min(max(v, 1e-300), 1 - 1e-16)))
    if "nodes" in lat:
        nodes = np.asarray(lat["nodes"])
        mids = 0.5 * (nodes[1:] + nodes[:-1])
        return float(nodes[int(np.searchsorted(mids, y, side="left"))])
    if floor is not None and kind == "absorb":
        y = max(y, floor)
    j = int(_choice(rng, lat["decimals"]))
    return _round_dec(y, j)


def latlon_logp(lat: float, lon: float, lat0, lon0, sd_km: float, decs: dict) -> np.ndarray:
    """log P(reported (lat, lon) | Gaussian around (lat0, lon0) with sd_km in each direction), the precision (number
    of decimals) a categorical ``decs``; vectorised over (lat0, lon0)."""
    lat0, lon0 = np.asarray(lat0, np.float64), np.asarray(lon0, np.float64)
    s_lat = math.degrees(sd_km / EARTH_R_KM)
    s_lon = s_lat / np.cos(np.radians(lat0))
    dlon = _wrap180_v(lon - lon0)
    parts = []
    for js, q in decs.items():
        j = int(js)
        if q <= 0 or not (_on_lattice(lat, j) and _on_lattice(lon, j)):
            continue
        h = 0.5 * 10.0 ** -j
        parts.append(math.log(q) + log_cell(lat - h, lat + h, lat0, s_lat) + log_cell(dlon - h, dlon + h, 0.0, s_lon))
    return _lse(parts) if parts else np.full(lat0.shape, -np.inf)


def latlon_sample(rng: np.random.Generator, lat0: float, lon0: float, sd_km: float, decs: dict) -> tuple[float, float]:
    s_lat = math.degrees(sd_km / EARTH_R_KM)
    z = rng.standard_normal(2)
    lat = lat0 + s_lat * float(z[0])
    lon = _wrap180(lon0 + s_lat / math.cos(math.radians(lat0)) * float(z[1]))
    j = int(_choice(rng, decs))
    return _round_dec(lat, j), _round_dec(lon, j)


def origin_decimals(loc: dict, lat0, lon0) -> tuple[dict, dict | None]:
    d = loc["latlon_decimals"]
    return d["default"], d.get("alaska")


def lag_logp(lag_s: int, mag: float, lg: dict | None) -> float:
    """log P(a moment tensor's centroid time lags the origin by lag_s seconds | its own reported magnitude):
    0 with probability p0, else round(exp(N(a + b (M - 7.5), s))). Scenario-free given the row."""
    if lg is None:
        return 0.0 if lag_s == 0 else LOG_FLOOR
    parts = []
    if lag_s == 0 and lg["p0"] > 0:
        parts.append(math.log(lg["p0"]))
    if lg["p0"] < 1 and lag_s >= 0:
        mu = lg["a"] + lg["b"] * (mag - MW_REF)
        lo = math.log(lag_s - 0.5) if lag_s > 0.5 else -math.inf
        parts.append(math.log1p(-lg["p0"]) + float(log_cell(lo, math.log(lag_s + 0.5), mu, lg["s"])))
    return float(_floor(_lse(parts))) if parts else LOG_FLOOR


def lag_sample(rng: np.random.Generator, mag: float, lg: dict | None) -> int:
    if lg is None:
        return 0
    u, z = float(rng.random()), float(rng.standard_normal())
    if u < lg["p0"]:
        return 0
    return math.floor(math.exp(lg["a"] + lg["b"] * (mag - MW_REF) + lg["s"] * z) + 0.5)


def ff_source(rows: list[dict], origin: float, s_ff: int) -> dict | None:
    """The NEIC origin a finite-fault row released at second s_ff copies: the latest us origin row released at or
    before it (ties: the later in channel order)."""
    best, key = None, None
    for r in rows:
        if r.get("source") != "us" or r.get("product") != "origin" or r.get("lat") is None:
            continue
        s = round(_epoch(r["release_utc"]) - origin)
        if s > s_ff:
            continue
        c = channel_of(r)
        kk = (s, CHANNELS.index(c) if c in CHANNELS else -1)
        if key is None or kk >= key:
            best, key = r, kk
    return best


def ff_copy_logp(row: dict, src: dict | None, cp: dict) -> float:
    """log P(a finite-fault row's location, depth and time | the origin it copies): latitude and longitude as they
    are (q_keep) or to three decimals; depth to j decimals (categorical); the origin's time. Scenario-free."""
    if src is None:
        return LOG_FLOOR
    keep = abs(row["lat"] - src["lat"]) < 1e-9 and abs(row["lon"] - src["lon"]) < 1e-9
    r3 = (abs(row["lat"] - _round_dec(src["lat"], 3)) < 1e-9 and abs(row["lon"] - _round_dec(src["lon"], 3)) < 1e-9)
    p_ll = cp["q_keep"] * keep + (1 - cp["q_keep"]) * r3
    p_d = sum(q for js, q in cp["depth_decimals"].items()
              if abs(row["depth_km"] - _round_dec(src["depth_km"], int(js))) < 1e-9)
    p_t = 1.0 if row.get("origin_utc") == src.get("origin_utc") else 0.0
    return math.log(max(p_ll * p_d * p_t, 1e-300))


def ff_copy_sample(rng: np.random.Generator, src: dict, cp: dict) -> tuple[float, float, float, str]:
    if float(rng.random()) < cp["q_keep"]:
        lat, lon = src["lat"], src["lon"]
    else:
        lat, lon = _round_dec(src["lat"], 3), _round_dec(src["lon"], 3)
    j = int(_choice(rng, cp["depth_decimals"]))
    return lat, lon, _round_dec(src["depth_km"], j), src["origin_utc"]


# ---------------------------------------------------------------- fitting

def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """y = a + b x + e: (a, b, residual sd with n - 2 dof)."""
    if x.size < 3:
        a = float(np.mean(y)) if y.size else 0.0
        return a, 0.0, float(np.std(y, ddof=1)) if y.size > 1 else 0.3
    X = np.column_stack([np.ones_like(x), x])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ c
    return float(c[0]), float(c[1]), float(math.sqrt(np.sum(r * r) / max(1, x.size - 2)))


def _latent_sd(sd_obs: float, res: float, floor: float = 0.02) -> float:
    """The sd of the unrounded value: the rounding adds res^2 / 12 of variance."""
    return max(floor, math.sqrt(max(0.0, sd_obs ** 2 - (res ** 2 / 12.0 if res >= 0.01 else 0.0))))


def in_era(s: EventStream) -> bool:
    return s.origin >= _epoch(ERA_START_UTC)


def _nelder_mead(f, x0, step, iters: int = 3000, tol: float = 1e-10) -> np.ndarray:
    """Deterministic Nelder-Mead minimiser (standard coefficients)."""
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(x) for x in pts]
    for _ in range(iters):
        order = np.argsort(vals, kind="stable")
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (1 + abs(vals[0])):
            break
        cen = np.mean(pts[:-1], axis=0)
        xr = cen + (cen - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = cen + 2 * (cen - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = cen + 0.5 * (pts[-1] - cen)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (x - pts[0]) for x in pts[1:]]
                vals = [vals[0]] + [f(x) for x in pts[1:]]
    return pts[int(np.argmin(vals))]


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _fit_mag_first(mags: np.ndarray, mw: np.ndarray, res: float) -> dict:
    """Maximum likelihood (rounded values) of the first-magnitude model of ``log_first_mag``: the exact-match share
    p_exact (lattice channels only) and M = round(Mw + a + b (Mw - 7.5) + sigma exp(gamma (Mw - 7.5)) z).
    gamma is held in [0, GAMMA_MAX]: the scatter may grow with magnitude but never shrinks towards zero for the great
    events the train set barely samples. Channels with fewer than MIN_N_SLOPES events fit a, sigma and p_exact only."""
    d = mw - MW_REF
    if mags.size < 3:
        return {"a": float(np.mean(mags - mw)) if mags.size else 0.0, "b": 0.0, "sigma": 0.2, "gamma": 0.0,
                "p_exact": 0.0, "n": int(mags.size)}
    a0, b0, s0 = _ols(d, mags - mw)
    lattice = res >= 0.01
    slopes = mags.size >= MIN_N_SLOPES
    if not slopes:
        a0, b0 = float(np.mean(mags - mw)), 0.0

    def unpack(x):
        pe = _sig(x[4]) if lattice else 0.0
        return {"a": x[0], "b": x[1] if slopes else 0.0, "sigma": max(0.005, math.exp(x[2])),
                "gamma": max(0.0, min(GAMMA_MAX, x[3])) if slopes else 0.0, "p_exact": pe}

    def nll(x):
        m = unpack(x)
        return -sum(log_first_mag(float(v), float(w), m, res) for v, w in zip(mags, mw, strict=True))

    x0 = [a0, b0, math.log(_latent_sd(s0, res)), 0.0, 0.0 if lattice else -30.0]
    x = _nelder_mead(nll, x0, [0.05, 0.05 if slopes else 0.0, 0.2, 0.2 if slopes else 0.0, 1.0 if lattice else 0.0])
    m = {k: float(v) for k, v in unpack(x).items()}
    m["n"] = int(mags.size)
    return m


def _logpdf_norm_mix(x: float, comps, sh: float) -> float:
    return math.log(max(1e-300, sum(c["w"] * math.exp(_logpdf_norm(x, c["mu"] + sh, c["sigma"])) for c in comps)))


def _fit_delay(dmw: np.ndarray, ltau: np.ndarray) -> dict:
    """log delay = beta (Mw - 7.5) + r, r from a mixture of one or two normals (EM), the number chosen by BIC."""
    if ltau.size < 3:
        return {"beta": 0.0, "components": [{"w": 1.0, "mu": float(np.mean(ltau)) if ltau.size else 3.0,
                                             "sigma": 0.5}], "n": int(ltau.size)}
    _a, beta, _s = _ols(dmw, ltau)
    r = ltau - beta * dmw
    n = r.size
    mu1, s1 = float(np.mean(r)), max(0.03, float(np.std(r, ddof=1)))
    ll1 = float(np.sum([_logpdf_norm(x, mu1, s1) for x in r]))
    best = {"beta": float(beta), "components": [{"w": 1.0, "mu": mu1, "sigma": s1}]}
    bic1 = -2 * ll1 + 3 * math.log(n)
    if n >= 12:
        med = float(np.median(r))
        mad = max(0.03, 1.4826 * float(np.median(np.abs(r - med))))
        w, mu, sd = np.array([0.9, 0.1]), np.array([med, med + 3 * mad]), np.array([mad, max(s1, 2 * mad)])
        for _ in range(500):
            dens = np.array([[w[k] * math.exp(_logpdf_norm(x, mu[k], sd[k])) for k in range(2)] for x in r])
            resp = dens / np.maximum(dens.sum(axis=1, keepdims=True), 1e-300)
            nk = resp.sum(axis=0)
            if np.any(nk < 1.0):
                break
            w = nk / n
            mu = (resp * r[:, None]).sum(axis=0) / nk
            sd = np.maximum(0.03, np.sqrt((resp * (r[:, None] - mu) ** 2).sum(axis=0) / nk))
        dens = np.array([[w[k] * math.exp(_logpdf_norm(x, mu[k], sd[k])) for k in range(2)] for x in r])
        ll2 = float(np.sum(np.log(np.maximum(dens.sum(axis=1), 1e-300))))
        bic2 = -2 * ll2 + 6 * math.log(n)
        if bic2 < bic1 and np.all(np.isfinite(mu)):
            k_order = np.argsort(-w, kind="stable")
            best = {"beta": float(beta), "components": [{"w": float(w[k]), "mu": float(mu[k]), "sigma": float(sd[k])}
                                                        for k in k_order]}
    best["n"] = int(n)
    return best


def _fit_presence(mw: np.ndarray, y: np.ndarray, ridge: float = 0.1) -> dict:
    """Logistic regression of presence on Mw - 7.5 (Newton, a small ridge on the slope; no slope under MIN_N_SLOPES
    present events)."""
    x = mw - MW_REF
    slope = int(y.sum()) >= MIN_N_SLOPES and int((1 - y).sum()) >= 3
    beta = np.array([math.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)), 0.0])
    X = np.column_stack([np.ones_like(x), x]) if slope else np.ones((x.size, 1))
    beta = beta[:X.shape[1]]
    R = np.diag([1e-6] + [ridge] * (X.shape[1] - 1))
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ beta)))
        g = X.T @ (y - p) - R @ beta
        H = X.T @ (X * (p * (1 - p))[:, None]) + R
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"a": float(beta[0]), "b": float(beta[1]) if slope else 0.0, "n": int(y.size), "n_present": int(y.sum())}


def _normalise(d: dict[str, float]) -> dict[str, float]:
    if not d:
        return {}
    tot = sum(v + 0.5 for v in d.values())
    return {k: round((v + 0.5) / tot, 6) for k, v in sorted(d.items())}


def _robust_sd(x: list[float], floor: float) -> float:
    if len(x) < 3:
        return floor * 5
    a = np.asarray(x)
    return max(floor, float(1.4826 * np.median(np.abs(a - np.median(a)))))


def _fit_decimals(mins: list[int], choices: tuple[int, ...], per_value: int = 1) -> dict[str, float]:
    """The categorical precision (number of decimals) from the fewest decimals m that write each observation, by EM:
    an observation fits every precision j >= m, with relative probability 10^(-j per_value) (a value on a finer
    lattice is less likely to land on a coarser one)."""
    if not mins:
        return {str(choices[0]): 1.0}
    q = np.full(len(choices), 1.0 / len(choices))
    ch = np.asarray(choices)
    for _ in range(500):
        acc = np.zeros(len(choices))
        for m in mins:
            w = q * (ch >= m) * 10.0 ** (-per_value * ch)
            if w.sum() <= 0:
                w = (ch == ch.max()).astype(float)
            acc += w / w.sum()
        q = acc / acc.sum()
    return {str(j): round(float(v), 6) for j, v in zip(choices, q, strict=True) if v > 1e-6}


def _fit_depth(obs: list[tuple[float, float, int, float]], template: dict, free_x0: tuple[float, float]) -> dict:
    """Maximum likelihood of a depth model on (reported depth, reference depth, release index, hypocentre depth):
    the free part's bias and log sd, each constant mass's logit and each probit mass's (a_first, a_next, b)."""
    masses = template.get("masses", [])

    def unpack(x):
        dm = {k: v for k, v in template.items() if k != "masses"}
        dm["bias"], dm["sd"] = float(x[0]), float(max(0.05, math.exp(x[1])))
        i = 2
        if "wide" in template:
            dm["wide"] = {"w": _sig(x[2]), "bias": float(x[3]), "sd": float(max(0.05, math.exp(x[4])))}
            i = 5
        out = []
        for m in masses:
            if "probit" in m:
                out.append({"value": m["value"], "probit": [float(x[i]), float(x[i + 1]), float(x[i + 2])]})
                i += 3
            else:
                out.append({"value": m["value"], "p": _sig(x[i])})
                i += 1
        dm["masses"] = out
        return dm

    def nll(x):
        dm = unpack(x)
        return -sum(float(_floor(depth_logp(d, ref + dm["bias"], dm, k, zh))) for d, ref, k, zh in obs)

    x0 = [free_x0[0], math.log(free_x0[1])]
    step = [1.0, 0.3]
    if "wide" in template:
        x0 += [math.log(0.3 / 0.7), free_x0[0], math.log(max(3.0, 4.0 * free_x0[1]))]
        step += [0.5, 2.0, 0.3]
    for m in masses:
        if "probit" in m:
            x0 += [-0.5, -1.0, 0.0]
            step += [0.5, 0.5, 0.3]
        else:
            n_at = sum(abs(d - m["value"]) < 1e-6 for d, *_ in obs)
            p = (n_at + 0.5) / (len(obs) + 1.0)
            x0.append(math.log(p / (1 - p)))
            step.append(0.5)
    x = _nelder_mead(nll, x0, step, iters=4000)
    dm = unpack(x)
    dm["n"] = len(obs)
    return dm


def _origin_rows(present: list[EventStream], channels) -> list[tuple[EventStream, int, dict]]:
    return [(s, k, r) for s in present for c in channels for k, rel in enumerate(s.channels.get(c, []))
            for r in rel.rows if r["product"] == "origin" and r.get("lat") is not None]


def _fit_origin_location(streams: list[EventStream], channels, depth_template: dict, region: bool) -> dict:
    rows = _origin_rows(streams, channels)
    dn, de = [], []
    for s, _k, r in rows:
        n_, e_ = offsets_km(s.lat, s.lon, r["lat"], r["lon"])
        dn.append(n_)
        de.append(e_)
    mins = {"default": [], "alaska": []}
    for s, _k, r in rows:
        key = "alaska" if region and bool(alaska(s.lat, s.lon)) else "default"
        mins[key].append(max(n_decimals(r["lat"]), n_decimals(r["lon"])))
    decs = {"default": _fit_decimals(mins["default"], (1, 2, 3, 4), per_value=2)}
    if region and mins["alaska"]:
        decs["alaska"] = _fit_decimals(mins["alaska"], (1, 2, 3, 4), per_value=2)
    obs = [(float(r["depth_km"]), s.depth_km, k, s.depth_km) for s, k, r in rows if r.get("depth_km") is not None]
    fixed = {float(m["value"]) for m in depth_template.get("masses", [])}
    free = [d for d, *_ in obs if not any(abs(d - v) < 1e-6 for v in fixed)]
    tmpl = dict(depth_template)
    if "decimals" in tmpl["lattice"]:
        tmpl["lattice"] = {"decimals": _fit_decimals([n_decimals(d) for d in free],
                                                     tuple(int(j) for j in tmpl["lattice"]["decimals"]))}
    resid = [d - ref for d, ref, *_ in obs if not any(abs(d - v) < 1e-6 for v in fixed)]
    x0 = (float(np.median(resid)) if resid else 0.0, _robust_sd(resid, 1.0))
    return {"sd_horizontal_km": _robust_sd(dn + de, 1.0), "n": len(rows), "latlon_decimals": decs,
            "depth": _fit_depth(obs, tmpl, x0)}


def _mt_rows(present: list[EventStream], c: str) -> list[tuple[EventStream, int, dict]]:
    return [(s, k, r) for s in present for k, rel in enumerate(s.channels.get(c, [])) for r in rel.rows
            if r["product"] == "moment-tensor" and r.get("lat") is not None]


_WIDE = {"w": 0.3, "bias": 0.0, "sd": 15.0}
MT_DEPTH_TEMPLATES = {
    "us_ww": {"lattice": {"nodes": list(MWW_NODES)}, "masses": [{"value": 23.5, "p": 0.1}], "wide": _WIDE},
    "us_mwb": {"lattice": {"decimals": {"0": 1.0}}, "floor": 8.0, "floor_kind": "absorb"},
    "us_mwc": {"lattice": {"decimals": {"0": 0.5, "1": 0.5}}, "floor": 10.0, "floor_kind": "absorb"},
}


def _fit_mt_location(present: list[EventStream], c: str) -> dict | None:
    rows = _mt_rows(present, c)
    if not rows:
        return None
    dn, de, obs = [], [], []
    for s, k, r in rows:
        ref = s.centroid or (s.lat, s.lon, s.depth_km)
        n_, e_ = offsets_km(ref[0], ref[1], r["lat"], r["lon"])
        dn.append(n_)
        de.append(e_)
        if r.get("depth_km") is not None:
            obs.append((float(r["depth_km"]), float(ref[2]), k, s.depth_km))
    tmpl = dict(MT_DEPTH_TEMPLATES[c])
    if "decimals" in tmpl["lattice"]:
        tmpl["lattice"] = {"decimals": _fit_decimals([n_decimals(d) for d, *_ in obs],
                                                     tuple(int(j) for j in tmpl["lattice"]["decimals"]))}
    resid = [d - ref for d, ref, *_ in obs]
    x0 = (float(np.median(resid)) if resid else 0.0, max(0.5, _robust_sd(resid, 0.5)))
    return {"sd_horizontal_km": _robust_sd(dn + de, 1.0), "n": len(rows), "depth": _fit_depth(obs, tmpl, x0)}


def _fit_lag(present: list[EventStream], c: str) -> dict:
    """The centroid time's lag behind the origin (s) of moment tensors: share with none (|lag| < 3.5 s), and log lag
    linear in the row's own magnitude on the rest (negative lags, a missing derived time, are left out)."""
    zero, pos = 0, []
    for s, _k, r in _mt_rows(present, c):
        lag = _epoch(r["origin_utc"]) - round(s.origin)
        if abs(lag) < 3.5:
            zero += 1
        elif lag > 0:
            pos.append((float(r["mag"]) - MW_REF, math.log(lag)))
    n = zero + len(pos)
    if len(pos) < 3:
        return {"p0": 1.0, "a": 0.0, "b": 0.0, "s": 1.0, "n": n, "n_lagged": len(pos)}
    x, y = np.array([p[0] for p in pos]), np.array([p[1] for p in pos])
    a, b, sd = _ols(x, y) if len(pos) >= MIN_N_SLOPES else (float(np.mean(y)), 0.0, float(np.std(y, ddof=1)))
    return {"p0": round(zero / n, 6), "a": a, "b": b, "s": max(0.05, sd), "n": n, "n_lagged": len(pos)}


def _fit_ff_copy(present: list[EventStream]) -> dict:
    """How finite-fault rows copy the latest NEIC origin before them (ComCat 2017+): latitude/longitude as they are
    or to three decimals, depth to 0, 1 or 3 decimals (EM over the choices each row fits); rows that fit no choice
    (a location of their own) are counted and left out."""
    keep = r3 = other = 0
    sets = []
    for s in present:
        allrows = [r for c in US_CHANNELS for rel in s.channels.get(c, []) for r in rel.rows]
        for rel in s.channels.get("us_ff", []):
            for r in rel.rows:
                src = ff_source(allrows, s.origin, rel.s + 1)
                if src is None or r.get("lat") is None:
                    other += 1
                    continue
                k = abs(r["lat"] - src["lat"]) < 1e-9 and abs(r["lon"] - src["lon"]) < 1e-9
                t = (abs(r["lat"] - _round_dec(src["lat"], 3)) < 1e-9
                     and abs(r["lon"] - _round_dec(src["lon"], 3)) < 1e-9)
                js = [j for j in (0, 1, 3) if abs(r["depth_km"] - _round_dec(src["depth_km"], j)) < 1e-9]
                if not (k or t) or not js:
                    other += 1
                    continue
                keep += k and not t
                r3 += t and not k
                sets.append(js)
    q_keep = (keep + 0.5) / (keep + r3 + 1.0)
    q = np.full(3, 1 / 3)
    for _ in range(500):
        acc = np.zeros(3)
        for js in sets:
            w = q * np.array([j in js for j in (0, 1, 3)])
            acc += w / w.sum()
        q = acc / max(acc.sum(), 1e-12)
    return {"q_keep": round(q_keep, 6), "depth_decimals": {str(j): round(float(v), 6) for j, v in zip((0, 1, 3), q,
                                                                                                        strict=True)},
            "n_fit": len(sets), "n_own_location": other}


ORIGIN_DEPTH_TEMPLATES = {
    "us": {"lattice": {"decimals": {"0": 0.25, "1": 0.25, "2": 0.25, "3": 0.25}}, "floor": ORIGIN_FLOOR_KM,
           "floor_kind": "truncate", "masses": [{"value": 10.0, "probit": [0, 0, 0]}, {"value": 35.0, "p": 0.03}]},
    "at": {"lattice": {"decimals": {"0": 1.0}}, "floor": ORIGIN_FLOOR_KM, "floor_kind": "truncate",
           "masses": [{"value": 10.0, "p": 0.25}, {"value": 33.0, "p": 0.1}]},
}


def _patterns(present: list[EventStream], c: str, first: bool) -> dict[str, float]:
    pats: dict[str, float] = {}
    for s in present:
        rel = s.channels[c][:1] if first else s.channels[c][1:]
        for r in rel:
            pats[r.pattern] = pats.get(r.pattern, 0) + 1
    if c == "us_ww" and first:
        pats = {k: v for k, v in pats.items() if "origin" in k}      # the first W-phase release carries its origin
    return _normalise(pats)


def fit(streams: list[EventStream]) -> dict:
    """Fit every channel's parameters on the given (train) streams from ERA_START_UTC on. Returns a JSON-able dict."""
    streams = [s for s in streams if in_era(s)]
    n = len(streams)
    params: dict = {"version": VERSION, "mw_ref": MW_REF, "horizon_min": HORIZON_MIN, "group_s": GROUP_S,
                    "n_events": n, "era_start_utc": ERA_START_UTC, "channels": {}}
    us_origin = _fit_origin_location(streams, ("us_fast", "us_ww", "us_mwb", "us_mwc"),
                                     ORIGIN_DEPTH_TEMPLATES["us"], region=False)
    for c in CHANNELS:
        present = [s for s in streams if s.channels.get(c)]
        a = ANCHOR.get(c)
        if c == "us_ww":
            pres = {"fixed": 1.0, "n": n, "n_present": len(present)}
        else:
            base = [s for s in streams if a is None or s.channels.get(a)]
            pres = _fit_presence(np.array([s.mw for s in base]), np.array([1.0 if s.channels.get(c) else 0.0
                                                                            for s in base]))
        timed = [s for s in present if a is None or s.channels.get(a)]
        dmw = np.array([s.mw - MW_REF for s in timed])
        ltau = np.array([math.log(max(0.05, s.channels[c][0].delay_min
                                      - (s.channels[a][0].delay_min if a else 0.0))) for s in timed])
        delay = _fit_delay(dmw, ltau)
        n_rel = sum(len(s.channels[c]) for s in present)
        n_cont = n_rel - len(present)
        q = n_cont / n_rel if n_rel else 0.0
        lg = [math.log((r2.delay_min - r1.delay_min) / r1.delay_min) for s in present
              for r1, r2 in zip(s.channels[c][:-1], s.channels[c][1:], strict=True)
              if r2.delay_min > r1.delay_min]
        mg, sg = (float(np.mean(lg)), float(np.std(lg, ddof=1))) if len(lg) > 2 else (0.0, 1.0)
        res = RESOLUTION[c]
        mag_first = _fit_mag_first(np.array([s.channels[c][0].mag for s in present]),
                                   np.array([s.mw for s in present]), res)
        prev, nxt = [], []
        for s in present:
            for r1, r2 in zip(s.channels[c][:-1], s.channels[c][1:], strict=True):
                prev.append(r1.mag - s.mw)
                nxt.append(r2.mag - s.mw)
        prev_a, nxt_a = np.array(prev), np.array(nxt)
        if prev_a.size >= 3 and float(np.sum(prev_a ** 2)) > 0:
            rho = float(np.sum(prev_a * nxt_a) / np.sum(prev_a ** 2))
            rho = min(1.0, max(0.0, rho))
            tau = float(math.sqrt(np.mean((nxt_a - rho * prev_a) ** 2)))
        else:
            rho, tau = 1.0, res
        types: dict[str, float] = {}
        for s in present:
            for r in s.channels[c]:
                types[r.mag_type] = types.get(r.mag_type, 0) + 1
        spell: dict[str, dict[str, int]] = {}
        for s_ in present:
            for r in s_.channels[c]:
                for row in r.rows:
                    lt = str(row.get("mag_type") or "").lower()
                    spell.setdefault(f"{lt}|{row['product']}", {}).setdefault(str(row.get("mag_type")), 0)
                    spell[f"{lt}|{row['product']}"][str(row.get("mag_type"))] += 1
        loc: dict = {}
        if c == "at":
            loc["origin"] = _fit_origin_location(present, ("at",), ORIGIN_DEPTH_TEMPLATES["at"], region=True)
        elif c != "us_ff":
            o = _fit_origin_location(present, (c,), ORIGIN_DEPTH_TEMPLATES["us"], region=False) \
                if _origin_rows(present, (c,)) else None
            loc["origin"] = {"sd_horizontal_km": o["sd_horizontal_km"] if o else us_origin["sd_horizontal_km"],
                             "n": o["n"] if o else 0, "latlon_decimals": us_origin["latlon_decimals"],
                             "depth": us_origin["depth"]}
        if c in MT_CHANNELS:
            mt = _fit_mt_location(present, c)
            if mt is not None:
                loc["moment-tensor"] = mt
        if c == "us_ff":
            loc["finite-fault"] = _fit_ff_copy(present)
        params["channels"][c] = {
            "presence": pres, "n_present": len(present),
            "anchor": a, "delay": delay,
            "continue": round(q, 6), "n_releases": n_rel,
            "gap": {"mu": mg, "sigma": max(0.1, sg)},
            "mag_first": mag_first,
            "mag_next": {"rho": rho, "tau": _latent_sd(tau, res, floor=0.01)},
            "resolution": res, "mag_types": _normalise(types),
            "patterns_first": _patterns(present, c, True), "patterns_next": _patterns(present, c, False),
            "location": loc,
            "spelling": {k: max(sorted(v), key=lambda x: v[x]) for k, v in sorted(spell.items())},
        }
        if c in MT_CHANNELS:
            params["channels"][c]["centroid_lag"] = _fit_lag(present, c)
    params["mechanism"] = _fit_mechanism(streams)
    return params


def _fit_mechanism(streams: list[EventStream]) -> dict:
    """Robust sd of strike/dip/rake of every us Mww moment tensor against the event's final one (the closer of its two
    nodal planes)."""
    ds, dd, dr = [], [], []
    for s in streams:
        if s.mech is None:
            continue
        planes = (s.mech, aux_plane(*s.mech))
        for rel in s.channels.get("us_ww", []):
            for r in rel.rows:
                if r["product"] != "moment-tensor" or r.get("strike") is None:
                    continue
                best = min(planes, key=lambda p: abs(_wrap180(r["strike"] - p[0])) + abs(r["dip"] - p[1]))
                ds.append(_wrap180(r["strike"] - best[0]))
                dd.append(r["dip"] - best[1])
                dr.append(_wrap180(r["rake"] - best[2]))
    return {"sd_strike": _robust_sd(ds, 1.0), "sd_dip": _robust_sd(dd, 0.5), "sd_rake": _robust_sd(dr, 1.0),
            "n": len(ds)}


def summary(params: dict) -> dict:
    out = {}
    for c, p in params["channels"].items():
        out[c] = {"presence": p["presence"], "delay": p["delay"], "continue": p["continue"],
                  "mag_first": {k: round(v, 3) for k, v in p["mag_first"].items()},
                  "mag_next": {k: round(v, 3) for k, v in p["mag_next"].items()},
                  "patterns_first": p["patterns_first"], "patterns_next": p["patterns_next"]}
    return out


# ---------------------------------------------------------------- sampling

@dataclass
class Scenario:
    """What the emulator needs from a synthetic scenario. ``centroid`` defaults to the hypocentre."""

    mw: float
    lat: float
    lon: float
    depth_km: float
    origin: float                    # epoch seconds (whole seconds)
    strike: float
    dip: float
    rake: float
    centroid: tuple[float, float, float] | None = None


FINAL_KEYS = ("sd_horizontal_km", "sd_depth_km", "sd_strike", "sd_dip", "sd_rake", "sd_mw")


def layer_on(layer: dict | None) -> bool:
    """Whether a final-solution error layer moves anything."""
    return bool(layer) and any(float(layer.get(k, 0.0)) > 0.0 for k in FINAL_KEYS)


def final_solution(sc: Scenario, layer: dict | None, rng: np.random.Generator) -> tuple[Scenario, dict]:
    """The episode's hidden final solution F (decision 15): the true source moved by one draw of the error layer
    (``data/v2/magstream/final_error.json``, its "layer" block). The centroid moves north and east by N(0, sd_h^2)
    km each and down by N(0, sd_z^2) km; strike, dip and rake move by N(0, sd^2) degrees each; Mw by N(0, sd_mw^2).
    The hypocentre does not move: origin rows keep scattering around it. Every released solution then scatters around
    F with the within-history model, ``sample(F, ...)``, because the model's spreads were fitted against ComCat's
    final solution, not against the truth.

    The draws come in a fixed order (dn, de, dz, strike, dip, rake, Mw), seven standard normals, so F is a
    deterministic function of the generator's stream. F is not clipped (a dip or a depth can leave its physical
    range by a few sigma), so the oracle's integral over the layer is exact; the released depths are physical by
    their own models (lattices with floors), and the sampler clips each released dip to [1, 90] as before. With no
    layer, F is the true source and nothing is drawn."""
    if not layer_on(layer):
        return sc, {}
    z = rng.standard_normal(7)
    d = {"dn_km": float(layer["sd_horizontal_km"] * z[0]), "de_km": float(layer["sd_horizontal_km"] * z[1]),
         "dz_km": float(layer["sd_depth_km"] * z[2]), "dstrike": float(layer["sd_strike"] * z[3]),
         "ddip": float(layer["sd_dip"] * z[4]), "drake": float(layer["sd_rake"] * z[5]),
         "dmw": float(layer["sd_mw"] * z[6])}
    cen = sc.centroid or (sc.lat, sc.lon, sc.depth_km)
    lat, lon = move_km(cen[0], cen[1], d["dn_km"], d["de_km"])
    f = Scenario(mw=sc.mw + d["dmw"], lat=sc.lat, lon=sc.lon, depth_km=sc.depth_km, origin=sc.origin,
                 strike=(sc.strike + d["dstrike"]) % 360.0, dip=sc.dip + d["ddip"],
                 rake=_wrap180(sc.rake + d["drake"]), centroid=(lat, lon, cen[2] + d["dz_km"]))
    return f, d


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _choice(rng: np.random.Generator, probs: dict[str, float]) -> str:
    keys = sorted(probs)
    p = np.array([probs[k] for k in keys])
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def sample(sc: Scenario, params: dict, seed: int, code: str = "v2syn") -> list[dict]:
    """Draw one stream for a scenario: V1 comcat_versions rows, oldest first, at whole-second release times.
    Deterministic for (scenario, params, seed)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    cen = sc.centroid or (sc.lat, sc.lon, sc.depth_km)
    rows: list[dict] = []
    first_s: dict[str, int] = {}
    for c in CHANNELS:
        p = params["channels"][c]
        if rng.uniform() >= presence(p, sc.mw):
            continue
        a = ANCHOR.get(c)
        if a is not None and a not in first_s:
            continue
        base = first_s.get(a, 0) if a else 0
        tau = _delay_sample(rng, p["delay"], sc.mw, HORIZON_MIN - base / 60.0)
        s = min(HORIZON_S, base + max(1, math.ceil(tau * 60.0 - 1e-9)))
        k, mag = 0, None
        while True:
            res = p["resolution"]
            if k == 0:
                m = p["mag_first"]
                exact = rng.random() < _p_exact(m, res)
                z = rng.standard_normal()
                mag = _round_res(sc.mw if exact else sc.mw + m["a"] + m["b"] * (sc.mw - MW_REF)
                                 + float(sigma_first(m, sc.mw)) * z, res)
                first_s[c] = s
            else:
                m = p["mag_next"]
                mag = _round_res(sc.mw + m["rho"] * (mag - sc.mw) + m["tau"] * rng.standard_normal(), res)
            mtype = _choice(rng, p["mag_types"])
            pat = _choice(rng, p["patterns_first"] if k == 0 else p["patterns_next"])
            rows += _emit(rng, c, p, params["mechanism"], sc, cen, s, k, mag, mtype, pat, f"{code}{c[:2]}{k}", rows)
            k += 1
            if rng.uniform() >= p["continue"]:
                break
            g = _gap_sample(rng, p["gap"], s / 60.0)
            s = s + math.ceil(g * 60.0 - 1e-9)
            if s > HORIZON_S:
                break
    order = {"origin": 0, "moment-tensor": 1, "finite-fault": 2}
    rows.sort(key=lambda r: (r["release_utc"], order[r["product"]], r["source"], r["code"]))
    return rows


def _emit(rng, c, p, mech, sc: Scenario, cen, s, k, mag, mtype, pat, code, prior_rows) -> list[dict]:
    out = []
    kinds = {"origin": ["origin"], "moment-tensor": ["moment-tensor"], "finite-fault": ["finite-fault"],
             "origin+moment-tensor": ["origin", "moment-tensor"]}[pat]
    rel_t = sc.origin + s
    o_utc = _iso(round(sc.origin))
    for kind in kinds:
        strike = dip = rake = None
        if kind == "origin":
            loc = p["location"]["origin"]
            dflt, ak = origin_decimals(loc, sc.lat, sc.lon)
            decs = ak if (ak is not None and bool(alaska(sc.lat, sc.lon))) else dflt
            lat, lon = latlon_sample(rng, sc.lat, sc.lon, loc["sd_horizontal_km"], decs)
            dm = loc["depth"]
            depth = depth_sample(rng, sc.depth_km + dm["bias"], dm, k, sc.depth_km)
            t_utc = o_utc
        elif kind == "moment-tensor":
            loc = p["location"]["moment-tensor"]
            dn = loc["sd_horizontal_km"] * rng.standard_normal()
            de = loc["sd_horizontal_km"] * rng.standard_normal()
            la, lo = move_km(cen[0], cen[1], dn, de)
            lat, lon = round(la, 4), round(lo, 4)
            dm = loc["depth"]
            depth = depth_sample(rng, cen[2] + dm["bias"], dm, k)
            strike = round((sc.strike + mech["sd_strike"] * rng.standard_normal()) % 360.0, 2)
            dip = round(min(90.0, max(1.0, sc.dip + mech["sd_dip"] * rng.standard_normal())), 2)
            rake = round(_wrap180(sc.rake + mech["sd_rake"] * rng.standard_normal()), 2)
            t_utc = _iso(round(sc.origin) + lag_sample(rng, mag, p.get("centroid_lag")))
        else:
            src = ff_source(prior_rows + out, sc.origin, s)
            if src is None:                    # cannot happen: finite faults come after NEIC's first origin
                continue
            lat, lon, depth, t_utc = ff_copy_sample(rng, src, p["location"]["finite-fault"])
        out.append({"release_utc": _iso(rel_t), "source": SOURCES[c], "product": kind, "code": code,
                    "origin_utc": t_utc, "lat": lat, "lon": lon, "depth_km": depth,
                    "mag": mag, "mag_type": p.get("spelling", {}).get(f"{mtype}|{kind}", _display_type(mtype, kind)),
                    "strike": strike, "dip": dip,
                    "rake": rake, "review_status": REVIEW[c], "withheld": False, "release_suspect": False})
    return out


def _display_type(mtype: str, kind: str) -> str:
    """ComCat spells moment-tensor magnitude types with a capital M (Mww) and origin ones in lower case (mww)."""
    if kind in ("moment-tensor", "finite-fault") and mtype.startswith("m"):
        return "M" + mtype[1:]
    return mtype


# ---------------------------------------------------------------- the exact log probability

def _releases_by_channel(rows: list[dict], origin: float, t: float) -> dict[str, list[Release]]:
    by: dict[str, list[dict]] = {c: [] for c in CHANNELS}
    for r in rows:
        c = channel_of(r)
        rt = _epoch(r["release_utc"])
        if c is None or rt > t:
            continue
        by[c].append(dict(r, _delay=(rt - origin) / 60.0))
    out = {}
    for c, rs in by.items():
        rs.sort(key=lambda r: (r["_delay"], r["product"]))
        out[c] = _group(rs)
    return out


def mw_grid(mw: np.ndarray, sd: float) -> tuple[np.ndarray, float]:
    """The quadrature grid of F's Mw: step sd / MW_GRID_PER_SD, covering every scenario's Mw +- MW_KERNEL_SD sd."""
    h = sd / MW_GRID_PER_SD
    lo = float(np.min(mw)) - MW_KERNEL_SD * sd - 2 * h
    hi = float(np.max(mw)) + MW_KERNEL_SD * sd + 2 * h
    return lo + h * np.arange(math.ceil((hi - lo) / h) + 1), h


def grid_marginal(G: np.ndarray, grid: np.ndarray, h: float, x: np.ndarray, sd: float) -> np.ndarray:
    """log int exp(G(f, t)) N(f; x_i, sd^2) df for every scenario i and column t, from G on the grid: a direct
    convolution with the sampled Gaussian kernel (trapezoid rule; the grid extends 8 sd past every x_i, so the end
    corrections vanish), then linear interpolation at x_i, which is smooth on the scale sd."""
    nk = math.ceil(MW_KERNEL_SD * sd / h)
    k = np.arange(-nk, nk + 1) * h
    kern = np.exp(-0.5 * (k / sd) ** 2) * h / (sd * math.sqrt(2.0 * math.pi))
    A = G.max(axis=0)
    C = convolve1d(np.exp(G - A[None, :]), kern, axis=0, mode="constant", cval=0.0)
    pos = (np.asarray(x, np.float64) - grid[0]) / h
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, grid.size - 2)
    f = (pos - i0)[:, None]
    val = C[i0] * (1.0 - f) + C[i0 + 1] * f
    return A[None, :] + np.log(np.maximum(val, 1e-300))


def _origin_terms(row: dict, p: dict, cat, k: int) -> np.ndarray:
    """An origin row's location terms, around the hypocentre (which the final-solution layer does not move)."""
    loc = p["location"].get("origin")
    if loc is None or row.get("lat") is None:
        return np.zeros(cat.n)
    lat0, lon0, z0 = cat.hypo[:, 0], cat.hypo[:, 1], cat.hypo[:, 2]
    dflt, ak = origin_decimals(loc, lat0, lon0)
    lp = latlon_logp(row["lat"], row["lon"], lat0, lon0, loc["sd_horizontal_km"], dflt)
    if ak is not None:
        sel = alaska(lat0, lon0)
        if sel.any():
            lp = np.where(sel, latlon_logp(row["lat"], row["lon"], lat0, lon0, loc["sd_horizontal_km"], ak), lp)
    if row.get("depth_km") is not None:
        dm = loc["depth"]
        lp = lp + depth_logp(float(row["depth_km"]), z0 + dm["bias"], dm, k, z0)
    return _floor(lp)


def _sm_terms(sm_rows: list[tuple[dict, float]], cat, mech_sd: dict, sig: dict) -> np.ndarray:
    """log E_delta[prod_i p(row_i | F)] over the horizontal centroid and the mechanism of the moment tensors.

    Each coordinate x (north, east, strike, dip, rake) of a released solution is Gaussian around F's:
    r_i = x_i - x_scenario = delta + e_i, e_i ~ N(0, s_i^2), delta ~ N(0, sigma^2), so r ~ N(0, D + sigma^2 1 1')
    with D = diag(s_i^2). Sherman-Morrison gives the inverse and the determinant: with w_i = 1/s_i^2, W = sum w_i,
    log p(r) = -1/2 [sum w r^2 - sigma^2 (sum w r)^2 / (1 + sigma^2 W)] - 1/2 sum log(2 pi s_i^2)
    - 1/2 log(1 + sigma^2 W). With sigma = 0 this is the plain density. The offsets are taken from each scenario's
    centroid in its local tangent plane (as the sampler takes them from F's), so a shift of F is a shift of every
    offset up to the plane's curvature (well under 0.1% at these distances)."""
    acc: dict[str, list] = {}

    def add(coord: str, r: np.ndarray, s: float) -> None:
        w = 1.0 / (s * s)
        a = acc.setdefault(coord, [0.0, np.zeros(cat.n), np.zeros(cat.n), 0.0])
        a[0] += w
        a[1] += w * r
        a[2] += w * r * r
        a[3] += math.log(2.0 * math.pi * s * s)

    for row, sd_h in sm_rows:
        if row.get("lat") is not None:
            dn, de = _offsets_v(row["lat"], row["lon"], cat.centroid[:, 0], cat.centroid[:, 1])
            add("n", dn, sd_h)
            add("e", de, sd_h)
        if row.get("strike") is not None:
            add("strike", _wrap180_v(row["strike"] - cat.mech[:, 0]), mech_sd["sd_strike"])
            add("dip", row["dip"] - cat.mech[:, 1], mech_sd["sd_dip"])
            add("rake", _wrap180_v(row["rake"] - cat.mech[:, 2]), mech_sd["sd_rake"])
    lp = np.zeros(cat.n)
    for coord, (W, S1, S2, c) in acc.items():
        s2 = float(sig.get(coord, 0.0)) ** 2
        lp += -0.5 * (S2 - s2 * S1 * S1 / (1.0 + s2 * W)) - 0.5 * c - 0.5 * math.log1p(s2 * W)
    return lp


def _depth_terms(z_rows: list[tuple[float, dict]], cat, sd_z: float) -> np.ndarray:
    """log E_dz[prod_i P(depth_i | F_z = c_z + dz + bias_i)], dz ~ N(0, sd_z^2), over the moment tensors' reported
    depths (lattice cells and fixed depths, so not Gaussian): quadrature on a grid of F_z shared by every scenario
    (``grid_marginal``), its step sd_z / 32 and at most the narrowest row model's sd / 8. With sd_z = 0 the plain
    probability at each scenario's centroid depth."""
    cz = np.asarray(cat.centroid[:, 2], np.float64)
    if not z_rows:
        return np.zeros(cat.n)
    if sd_z <= DEPTH_SD_NEGLIGIBLE_KM:
        return sum(_floor(depth_logp(d, cz + dm["bias"], dm)) for d, dm in z_rows)
    h = min(sd_z / MW_GRID_PER_SD, min(float(dm["sd"]) for _, dm in z_rows) / DEPTH_STEP_PER_SD)
    lo = float(cz.min()) - MW_KERNEL_SD * sd_z - 2 * h
    hi = float(cz.max()) + MW_KERNEL_SD * sd_z + 2 * h
    grid = lo + h * np.arange(math.ceil((hi - lo) / h) + 1)
    Gz = sum(_floor(depth_logp(d, grid + dm["bias"], dm)) for d, dm in z_rows)
    return grid_marginal(np.asarray(Gz, np.float64)[:, None], grid, h, cz, sd_z)[:, 0]


def _state(by: dict[str, list[Release]], cat, params: dict, grid: np.ndarray, origin: float, sig: dict,
           sd_z: float) -> dict:
    """The terms of one visible set of rows: in F's Mw (on ``grid``), in each scenario's hypocentre, centroid and
    mechanism (with the layer's spreads ``sig`` and ``sd_z``), and constants; the channels still empty (with their
    anchor's first release second) and those with releases (for the trailing terms)."""
    g = np.zeros(grid.size)
    r = np.zeros(cat.n)
    const = 0.0
    sm_rows, z_rows, empty, full = [], [], [], []
    first_s = {c: rel[0].s for c, rel in by.items() if rel}
    visible = [row for c in CHANNELS for rel in by.get(c, []) for row in rel.rows]
    for c in CHANNELS:
        p = params["channels"][c]
        rel = by.get(c, [])
        a = ANCHOR.get(c)
        base = 0
        if a is not None:
            if a not in first_s:                 # the anchor has not released: neither has this channel
                if rel:
                    const += LOG_FLOOR
                continue
            base = first_s[a]
        if not rel:
            empty.append((c, base))
            continue
        full.append((c, rel))
        res = p["resolution"]
        g = g + _floor(log_presence(p, grid)[0] + first_release_logp(p, rel[0].s, base, grid))
        prev = None
        for k, rl in enumerate(rel):
            if k == 0:
                g = g + _floor(log_first_mag_v(rl.mag, grid, p["mag_first"], res))
            else:
                const += gap_logp(p, rel[k - 1].s, rl.s)
                g = g + _floor(next_mag_logp(rl.mag, prev, grid, p["mag_next"], res))
            prev = rl.mag
            const += math.log(max(1e-300, p["mag_types"].get(rl.mag_type, 0.0)))
            pats = p["patterns_first"] if k == 0 else p["patterns_next"]
            const += math.log(max(1e-300, pats.get(rl.pattern, 0.0)))
            for row in rl.rows:
                kind = row["product"]
                if kind == "origin":
                    r = r + _origin_terms(row, p, cat, k)
                elif kind == "moment-tensor":
                    loc = p["location"]["moment-tensor"]
                    sm_rows.append((row, loc["sd_horizontal_km"]))
                    if row.get("depth_km") is not None:
                        z_rows.append((float(row["depth_km"]), loc["depth"]))
                    const += lag_logp(round(_epoch(row["origin_utc"]) - round(origin)), float(row["mag"]),
                                      p.get("centroid_lag"))
                else:
                    const += ff_copy_logp(row, ff_source(visible, origin, rl.s), p["location"]["finite-fault"])
    r = r + _sm_terms(sm_rows, cat, params["mechanism"], sig) + _depth_terms(z_rows, cat, sd_z)
    return {"g": g, "r": r, "const": const, "empty": empty, "full": full}


def loglik(rows: list[dict], cat, params: dict, origin: float, times: np.ndarray,
           layer: dict | None = None) -> np.ndarray:
    """log P(the rows released by t | scenario i) for every scenario i of ``cat`` (anything with n, mw [n],
    hypo [n, 3], centroid [n, 3] and mech [n, 3]) and every t in ``times``: [n, len(times)].

    With a final-solution layer (decision 15) the released solutions scatter around a hidden final solution
    F = scenario + delta, delta ~ N(0, diag(layer)), and this is the exact marginal log E_delta[P(rows | F)]. The
    log probability is a sum of terms in F's Mw (presence, release times, magnitudes), in the hypocentre (origin rows,
    not moved), in F's horizontal centroid and mechanism (moment tensors: Gaussian, closed form ``_sm_terms``), in
    F's centroid depth (moment tensors' depth lattices: quadrature ``_depth_terms``) and constants, and the layer's
    components are independent, so the integral factorises; Mw by quadrature on a grid shared by every scenario."""
    times = np.asarray(times, np.float64)
    lay = layer if layer_on(layer) else None
    sd_m = float(lay.get("sd_mw", 0.0)) if lay else 0.0
    sd_z = float(lay.get("sd_depth_km", 0.0)) if lay else 0.0
    sig = ({"n": lay["sd_horizontal_km"], "e": lay["sd_horizontal_km"], "strike": lay["sd_strike"],
            "dip": lay["sd_dip"], "rake": lay["sd_rake"]} if lay else {})
    mw = np.asarray(cat.mw, np.float64)
    grid, h = mw_grid(mw, sd_m) if sd_m > 0.0 else (mw, 0.0)
    G = np.zeros((grid.size, times.size))
    rest = np.zeros((cat.n, times.size))
    rel_t = np.array(sorted(_epoch(r["release_utc"]) for r in rows if channel_of(r) is not None), np.float64)
    state = np.searchsorted(rel_t, times, side="right")
    for s in np.unique(state):
        cols = np.flatnonzero(state == s)
        st = _state(_releases_by_channel(rows, origin, float(times[cols[0]])), cat, params, grid, origin, sig, sd_z)
        for j in cols:
            t_s = math.floor(float(times[j]) - origin + 1e-6)
            gcol = st["g"].copy()
            for c, base in st["empty"]:
                gcol += _floor(not_yet_logp(params["channels"][c], t_s, base, grid))
            G[:, j] = gcol
            rest[:, j] = st["r"] + st["const"] + sum(trailing_logp(params["channels"][c], rel[-1].s, t_s)
                                                     for c, rel in st["full"])
    if sd_m > 0.0:
        return rest + grid_marginal(G, grid, h, mw, sd_m)
    return rest + G


def scenario_arrays(sc: Scenario) -> SimpleNamespace:
    cen = sc.centroid or (sc.lat, sc.lon, sc.depth_km)
    return SimpleNamespace(n=1, mw=np.array([sc.mw]), hypo=np.array([[sc.lat, sc.lon, sc.depth_km]]),
                           centroid=np.array([cen], np.float64), mech=np.array([[sc.strike, sc.dip, sc.rake]]))


def logpdf(rows: list[dict], sc: Scenario, params: dict, t: float | None = None) -> float:
    """log P(every row released by time t | scenario) under the model (``loglik`` for one scenario), including the
    probability that each channel's next release has not come by t. ``t`` defaults to the 24-h horizon."""
    t = sc.origin + HORIZON_MIN * 60.0 if t is None else t
    return float(loglik(rows, scenario_arrays(sc), params, sc.origin, np.array([t]))[0, 0])


# ---------------------------------------------------------------- the gate

def _first_release(s: EventStream) -> tuple[str, Release] | None:
    best = None
    for c, rel in s.channels.items():
        if rel and (best is None or rel[0].delay_min < best[1].delay_min):
            best = (c, rel[0])
    return best


def _scenario_of(s: EventStream) -> Scenario:
    mech = s.mech or (0.0, 45.0, 90.0)
    return Scenario(mw=s.mw, lat=s.lat, lon=s.lon, depth_km=s.depth_km, origin=0.0, strike=mech[0], dip=mech[1],
                    rake=mech[2], centroid=s.centroid)


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:15], 16)


def _ks_uniform(u: np.ndarray) -> tuple[float, float]:
    """One-sample Kolmogorov-Smirnov of u against U(0, 1): (D, asymptotic p with Stephens' small-n correction)."""
    u = np.sort(np.asarray(u, float))
    n = u.size
    if n == 0:
        return float("nan"), float("nan")
    i = np.arange(1, n + 1)
    d = float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))
    x = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * x * x) for k in range(1, 101))
    return d, float(min(1.0, max(0.0, p)))


def _lattice_interval(mw: float, m: dict, res: float) -> tuple[float, float]:
    """The narrowest-tail lattice interval [lo, hi] with P(< lo) <= 0.05 and P(> hi) <= 0.05."""
    lo = hi = _round_res(mw, res)
    for k in range(200):
        x = _round_res(mw - k * res, res)
        if first_mag_cdf(x, mw, m, res)[0] <= 0.05:
            lo = x
            break
    for k in range(200):
        x = _round_res(mw + k * res, res)
        b, a = first_mag_cdf(x, mw, m, res)
        if 1 - b - a <= 0.05:
            hi = x
            break
    return lo, hi


def _rpit(f_below: float, p_at: float, v: float) -> float:
    """Randomized probability integral transform of a discrete observation (Czado, Gneiting and Held 2009):
    F(m-) + V p(m), V ~ U(0, 1). Uniform under a correct model, so the share in [0.05, 0.95] is the coverage of a
    (randomized) central 90% interval, free of the rounding lattice's over-coverage."""
    return f_below + v * p_at


def gate(params: dict, held: list[EventStream], train: list[EventStream], n_draws: int = 4000) -> dict:
    """Held-out checks (docs/v2/realworld.md, section 3) on the held-out events from ERA_START_UTC on: coverage of the
    central 90% predictive intervals of the first released magnitude and of the first W-phase magnitude (channel
    us_ww) given the final Mw, and one-sample KS tests of the probability integral transforms of the delays (first
    release, first W-phase, every channel's first release) under the model. Magnitudes are reported on a 0.1 lattice,
    so coverage is that of the randomized PIT (the share in [0.05, 0.95]); the conservative lattice interval's
    coverage is reported beside it. The first release is a race between channels, so its predictive distribution is
    by simulation, seeded per event."""
    held = [s for s in held if in_era(s)]
    rep: dict = {"era_start_utc": ERA_START_UTC, "n_held_out": len(held), "n_draws": n_draws, "checks": {},
                 "info": {}}
    u_first, u_ww, lat_first, lat_ww, pit_first, pit_ww = [], [], [], [], [], []
    rows_first, rows_ww = [], []
    pit_ch: dict[str, list[float]] = {c: [] for c in CHANNELS}
    for s in held:
        sc = _scenario_of(s)
        rng = np.random.Generator(np.random.PCG64(_seed("gate-rpit", s.comcat_id)))
        v_first, v_ww = float(rng.random()), float(rng.random())
        draws_first_mag, draws_first_t = [], []
        for k in range(n_draws):
            rows = sample(sc, params, _seed("gate", s.comcat_id, k))
            if rows:
                r0 = min(rows, key=lambda r: _epoch(r["release_utc"]))
                draws_first_mag.append(r0["mag"])
                draws_first_t.append((_epoch(r0["release_utc"]) - sc.origin) / 60.0)
        fr = _first_release(s)
        if fr is not None and draws_first_mag:
            a = np.round(np.array(draws_first_mag), 2)
            m = round(fr[1].mag, 2)
            u = _rpit(float(np.mean(a < m - 1e-9)), float(np.mean(np.abs(a - m) <= 1e-9)), v_first)
            lo, hi = float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))
            u_first.append(u)
            lat_first.append(bool(lo - 1e-9 <= m <= hi + 1e-9))
            tt = np.array(draws_first_t)
            pit_first.append(float(np.mean(tt < fr[1].delay_min) + 0.5 * np.mean(tt == fr[1].delay_min)))
            rows_first.append({"comcat_id": s.comcat_id, "mw": s.mw, "channel": fr[0], "mag": fr[1].mag,
                               "type": fr[1].mag_type, "delay_min": round(fr[1].delay_min, 2),
                               "rpit": round(u, 4), "covered": bool(0.05 <= u <= 0.95),
                               "lattice_interval": [lo, hi]})
        p = params["channels"]["us_ww"]
        if s.channels.get("us_ww"):
            r = s.channels["us_ww"][0]
            m = p["mag_first"]
            below, at = first_mag_cdf(r.mag, s.mw, m, p["resolution"])
            u = _rpit(below, at, v_ww)
            lo, hi = _lattice_interval(s.mw, m, p["resolution"])
            u_ww.append(u)
            lat_ww.append(bool(lo - 1e-9 <= r.mag <= hi + 1e-9))
            rows_ww.append({"comcat_id": s.comcat_id, "mw": s.mw, "mag": r.mag, "delay_min": round(r.delay_min, 2),
                            "rpit": round(u, 4), "covered": bool(0.05 <= u <= 0.95), "lattice_interval": [lo, hi]})
        for c in CHANNELS:
            if s.channels.get(c):
                d = params["channels"][c]["delay"]
                a = ANCHOR.get(c)
                if a is not None and not s.channels.get(a):
                    continue
                base = s.channels[a][0].delay_min if a else 0.0
                x = max(1e-6, s.channels[c][0].delay_min - base)
                u = delay_cdf(x, d, s.mw) / delay_cdf(HORIZON_MIN - base, d, s.mw)
                pit_ch[c].append(u)
                if c == "us_ww":
                    pit_ww.append(u)
    for name, u, lat in (("first_magnitude", u_first, lat_first), ("wphase_magnitude", u_ww, lat_ww)):
        ua = np.array(u)
        cov = float(np.mean((ua >= 0.05) & (ua <= 0.95))) if ua.size else float("nan")
        d, pv = _ks_uniform(ua)
        rep["checks"][f"{name}_90pct_coverage"] = {"n": int(ua.size), "coverage": round(cov, 4),
                                                   "pass": bool(0.85 <= cov <= 0.95)}
        rep["info"][f"{name}_lattice_interval_coverage"] = round(float(np.mean(lat)), 4) if lat else None
        rep["info"][f"{name}_rpit_ks"] = {"D": round(d, 4), "p": round(pv, 4)}
        rep["info"][f"{name}_rpit_below_0.05"] = int(np.sum(ua < 0.05))
        rep["info"][f"{name}_rpit_above_0.95"] = int(np.sum(ua > 0.95))
    for name, u in (("first_release_delay", pit_first), ("wphase_delay", pit_ww)):
        d, pv = _ks_uniform(np.array(u))
        rep["checks"][f"ks_{name}"] = {"n": len(u), "D": round(d, 4), "p": round(pv, 4), "pass": pv > 0.05}
    for c, u in pit_ch.items():
        d, pv = _ks_uniform(np.array(u))
        rep["checks"][f"ks_first_delay_{c}"] = {"n": len(u), "D": round(d, 4), "p": round(pv, 4),
                                               "pass": bool(len(u) < 5 or pv > 0.05)}
    # presence of each channel: held-out share vs the model's p
    rep["presence"] = {c: {"model_mean": round(float(np.mean([presence(params["channels"][c], s.mw) for s in held])), 4),
                           "held_out": round(float(np.mean([bool(s.channels.get(c)) for s in held])), 4)}
                       for c in CHANNELS}
    rep["first_release_rows"] = rows_first
    rep["wphase_rows"] = rows_ww
    rep["verdict"] = {k: v["pass"] for k, v in rep["checks"].items()}
    rep["verdict"]["all"] = all(rep["verdict"].values())
    return rep
