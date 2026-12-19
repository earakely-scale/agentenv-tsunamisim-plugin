"""Magnitude-stream emulator (docs/v2/realworld.md, section 3; docs/v2/PLAN.md, M2 table).

ComCat releases a stream of earthquake solutions for a large earthquake: a fast NTWC origin (Mi), NEIC origins with
early magnitudes (Mwp, mb), NEIC W-phase solutions (an origin and a moment tensor, Mww) and their revisions, body-wave
and centroid moment tensors (Mwb, Mwc), and finite-fault models. This module fits a generative model of that stream
on ComCat histories (scripts/v2_fit_magstream.py) and draws streams for synthetic scenarios, in V1's
``comcat_versions.json`` row format (contract section 3). It also gives the exact log density of a stream under the
model, ``logpdf(rows, scenario, params, t)``, which the oracle needs (p(solution | scenario)).

The model, per channel c (``CHANNELS``), independent across channels given the scenario:

- presence within 24 h: Bernoulli(p_c);
- first release delay (minutes after origin): log-normal, log tau ~ N(mu_c + beta_c (Mw - 7.5), s_c), truncated to
  (0, 1440];
- further releases: after each release the channel continues with probability q_c; the next gap g satisfies
  log(g / tau_prev) ~ N(mg_c, sg_c) (scale-free: gaps grow with time); releases after 24 h are not emitted;
- magnitude of the channel's first release: rounded to the channel's resolution r_c from N(Mw + a_c + b_c (Mw - 7.5),
  sigma_c); of a later release: rounded from N(Mw + rho_c (M_prev - Mw), tau_c) (revisions converge on the truth);
- magnitude type: categorical per channel (scenario-independent);
- rows emitted per release: a categorical pattern per channel (origin only, moment tensor only, both);
- locations: Gaussian north/east/depth offsets (km) from the hypocentre (origin rows) or the centroid (moment
  tensors, finite faults); moment-tensor angles: Gaussian offsets from the scenario's strike, dip and rake.

Rounded magnitudes have an exact probability mass (normal CDF differences), so the stream's density is exact and
matches the sampler. Only the us (NEIC) and at (NTWC) networks are modelled: PTWC's own products (pt) are withheld in
V1, and the US regional networks (ak, hv, ...) do not cover the Kuril-Kamchatka zone.

numpy and the standard library only. Deterministic for a given seed.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np

CHANNELS = ("at", "us_fast", "us_ww", "us_body", "us_ff")
SOURCES = {"at": "at", "us_fast": "us", "us_ww": "us", "us_body": "us", "us_ff": "us"}
HORIZON_MIN = 1440.0
MW_REF = 7.5
GROUP_S = 60.0           # rows of one channel released within this many seconds form one release
GAP_MIN = (GROUP_S + 2.0) / 60.0   # the model's gaps between releases of a channel are longer than this (minutes)
RESOLUTION = {"at": 0.1, "us_fast": 0.1, "us_ww": 0.1, "us_body": 0.1, "us_ff": 1e-4}
PATTERNS = ("origin", "moment-tensor", "origin+moment-tensor", "finite-fault")
REVIEW = {"at": "REVIEWED", "us_fast": "reviewed", "us_ww": "reviewed", "us_body": "reviewed", "us_ff": "reviewed"}
VERSION = "magstream-1"
# The emulator models the product stream of present-day operations. The train events show NEIC's first W-phase
# solution taking a median 33-41 min in 2014-2016 and 16-20 min from 2017 on, so every fit and the gate use the
# events from 2017 on (the split itself is unchanged).
ERA_START_UTC = "2017-01-01T00:00:00Z"
GAMMA_MAX = 1.5          # bound of the first-magnitude scatter's growth with Mw (per magnitude unit, log scale)
MIN_N_SLOPES = 10        # fewer events than this: no Mw slopes in a channel's first-magnitude model


# ---------------------------------------------------------------- small maths

def _phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _logpdf_norm(x: float, mu: float, s: float) -> float:
    return -0.5 * ((x - mu) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))


def _log_rounded(m: float, mu: float, s: float, res: float) -> float:
    """log P(round_res(X) = m), X ~ N(mu, s). For a fine resolution, the density times res."""
    if res < 0.01:
        return _logpdf_norm(m, mu, s) + math.log(res)
    p = _phi((m + res / 2 - mu) / s) - _phi((m - res / 2 - mu) / s)
    return math.log(max(p, 1e-300))


def _round_res(x: float, res: float) -> float:
    return round(round(x / res) * res, 4 if res < 0.01 else 1)


def _lognorm_cdf(t: float, mu: float, s: float) -> float:
    return 0.0 if t <= 0 else _phi((math.log(t) - mu) / s)


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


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
    dn = math.radians(lat - lat0) * 6371.0
    de = math.radians(_wrap180(lon - lon0)) * 6371.0 * math.cos(math.radians(0.5 * (lat + lat0)))
    return dn, de


def move_km(lat0: float, lon0: float, dn: float, de: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(dn / 6371.0)
    lon = lon0 + math.degrees(de / (6371.0 * math.cos(math.radians(0.5 * (lat + lat0)))))
    return lat, _wrap180(lon)


# ---------------------------------------------------------------- streams from ComCat

@dataclass
class Release:
    delay_min: float
    mag: float
    mag_type: str
    pattern: str
    rows: list[dict] = field(default_factory=list)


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
    if mt in ("mwb", "mwc", "mwr", "mw") and prod in ("origin", "moment-tensor"):
        return "us_body"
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
    chans: dict[str, list[Release]] = {}
    for c, rs in by.items():
        rs.sort(key=lambda r: r["_delay"])
        groups: list[list[dict]] = []
        for r in rs:
            if groups and (r["_delay"] - groups[-1][0]["_delay"]) * 60.0 <= GROUP_S:
                groups[-1].append(r)
            else:
                groups.append([r])
        rel = []
        for g in groups:
            mags = [x for x in g if x["mag"] is not None]
            m = mags[0]
            rel.append(Release(delay_min=g[0]["_delay"], mag=float(m["mag"]),
                               mag_type=str(m["mag_type"] or "").lower(), pattern=_pattern(g), rows=g))
        chans[c] = rel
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


def fit(streams: list[EventStream]) -> dict:
    """Fit every channel's parameters on the given (train) streams from ERA_START_UTC on. Returns a JSON-able dict."""
    streams = [s for s in streams if in_era(s)]
    n = len(streams)
    params: dict = {"version": VERSION, "mw_ref": MW_REF, "horizon_min": HORIZON_MIN, "group_s": GROUP_S,
                    "n_events": n, "era_start_utc": ERA_START_UTC, "channels": {}}
    for c in CHANNELS:
        present = [s for s in streams if s.channels.get(c)]
        p = (len(present) + 0.5) / (n + 1.0)                      # Jeffreys-like shrinkage away from 0 and 1
        dmw = np.array([s.mw - MW_REF for s in present])
        ltau = np.array([math.log(s.channels[c][0].delay_min) for s in present])
        delay = _fit_delay(dmw, ltau)
        # continuation and gaps
        n_rel = sum(len(s.channels[c]) for s in present)
        n_cont = n_rel - len(present)
        q = n_cont / n_rel if n_rel else 0.0
        lg = [math.log((r2.delay_min - r1.delay_min) / r1.delay_min) for s in present
              for r1, r2 in zip(s.channels[c][:-1], s.channels[c][1:], strict=True)
              if r2.delay_min > r1.delay_min]
        mg, sg = (float(np.mean(lg)), float(np.std(lg, ddof=1))) if len(lg) > 2 else (0.0, 1.0)
        # magnitudes: first release error vs Mw; revisions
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
        # categorical: magnitude types and row patterns (add-half smoothing over the observed categories)
        types: dict[str, float] = {}
        pats: dict[str, float] = {}
        for s in present:
            for r in s.channels[c]:
                types[r.mag_type] = types.get(r.mag_type, 0) + 1
                pats[r.pattern] = pats.get(r.pattern, 0) + 1
        types = _normalise(types)
        pats = _normalise(pats)
        spell: dict[str, dict[str, int]] = {}
        for s_ in present:
            for r in s_.channels[c]:
                for row in r.rows:
                    lt = str(row.get("mag_type") or "").lower()
                    spell.setdefault(f"{lt}|{row['product']}", {}).setdefault(str(row.get("mag_type")), 0)
                    spell[f"{lt}|{row['product']}"][str(row.get("mag_type"))] += 1
        loc = _fit_locations(present, c)
        params["channels"][c] = {
            "presence": round(p, 6), "n_present": len(present),
            "delay": delay,
            "continue": round(q, 6), "n_releases": n_rel,
            "gap": {"mu": mg, "sigma": max(0.1, sg)},
            "mag_first": mag_first,
            "mag_next": {"rho": rho, "tau": _latent_sd(tau, res, floor=0.01)},
            "resolution": res, "mag_types": types, "patterns": pats, "location": loc,
            "spelling": {k: max(sorted(v), key=lambda x: v[x]) for k, v in sorted(spell.items())},
        }
    params["mechanism"] = _fit_mechanism(streams)
    return params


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


def sigma_first(m: dict, mw: float) -> float:
    """The sd of a channel's first magnitude at Mw: sigma exp(gamma (Mw - 7.5)) (errors grow with magnitude)."""
    return m["sigma"] * math.exp(m.get("gamma", 0.0) * (mw - MW_REF))


def _p_exact(m: dict, res: float) -> float:
    return m.get("p_exact", 0.0) if res >= 0.01 else 0.0


def log_first_mag(mag: float, mw: float, m: dict, res: float) -> float:
    """log P(first magnitude = mag | Mw). With probability p_exact the first solution is the final Mw itself (rounded
    to the channel's resolution): ComCat's final Mw is usually NEIC's W-phase Mww, and its first W-phase solution
    already equals it for two thirds of the train events. Otherwise mag = round(N(Mw + a + b (Mw - 7.5), sd(Mw)))."""
    lp = _log_rounded(mag, mw + m["a"] + m["b"] * (mw - MW_REF), sigma_first(m, mw), res)
    pe = _p_exact(m, res)
    if pe <= 0.0:
        return lp
    point = 1.0 if abs(mag - _round_res(mw, res)) < 1e-6 else 0.0
    return math.log(max(pe * point + (1 - pe) * math.exp(lp), 1e-300))


def first_mag_cdf(mag: float, mw: float, m: dict, res: float) -> tuple[float, float]:
    """(P(first magnitude < mag), P(first magnitude = mag)) given Mw, for a lattice channel."""
    mu, sd, h = mw + m["a"] + m["b"] * (mw - MW_REF), sigma_first(m, mw), res / 2
    f_lo, f_hi = _phi((mag - h - mu) / sd), _phi((mag + h - mu) / sd)
    pe, pt = _p_exact(m, res), _round_res(mw, res)
    below = (1 - pe) * f_lo + (pe if pt < mag - 1e-6 else 0.0)
    at = (1 - pe) * (f_hi - f_lo) + (pe if abs(pt - mag) < 1e-6 else 0.0)
    return below, at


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
        pe = 1 / (1 + math.exp(-max(-30.0, min(30.0, x[4])))) if lattice else 0.0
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


def _fit_delay(dmw: np.ndarray, ltau: np.ndarray) -> dict:
    """log delay = beta (Mw - 7.5) + r, r from a mixture of one or two normals (EM), the number chosen by BIC."""
    if ltau.size < 3:
        return {"beta": 0.0, "components": [{"w": 1.0, "mu": float(np.mean(ltau)) if ltau.size else 3.0,
                                             "sigma": 0.5}]}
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
    sh = d["beta"] * (mw - MW_REF)
    w = np.array([c["w"] for c in d["components"]])
    for _ in range(100000):
        c = d["components"][int(rng.choice(w.size, p=w / w.sum()))]
        t = math.exp(c["mu"] + sh + c["sigma"] * rng.standard_normal())
        if t <= upper:
            return t
    return upper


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


def _fit_locations(present: list[EventStream], c: str) -> dict:
    """Per row kind: robust sd of the north/east offsets and the depth offset (km), against the final hypocentre for
    origin rows and against the final us Mww centroid (else the hypocentre) for moment-tensor and finite-fault rows.
    Robust (MAD) because ComCat holds a few gross early mislocations; the model is Gaussian."""
    out = {}
    for kind in ("origin", "moment-tensor", "finite-fault"):
        dn, de, dd = [], [], []
        for s in present:
            ref = (s.lat, s.lon, s.depth_km) if kind == "origin" or s.centroid is None else s.centroid
            for rel in s.channels[c]:
                for r in rel.rows:
                    if r["product"] != kind or r.get("lat") is None:
                        continue
                    n_, e_ = offsets_km(ref[0], ref[1], r["lat"], r["lon"])
                    dn.append(n_)
                    de.append(e_)
                    if r.get("depth_km") is not None:
                        dd.append(r["depth_km"] - ref[2])
        if dn:
            out[kind] = {"sd_horizontal_km": _robust_sd(dn + de, 1.0),
                         "depth_bias_km": float(np.median(dd)) if dd else 0.0,
                         "sd_depth_km": _robust_sd(dd, 1.0), "n": len(dn)}
    return out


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
                  "mag_next": {k: round(v, 3) for k, v in p["mag_next"].items()}}
    return out


# ---------------------------------------------------------------- sampling

@dataclass
class Scenario:
    """What the emulator needs from a synthetic scenario. ``centroid`` defaults to the hypocentre."""

    mw: float
    lat: float
    lon: float
    depth_km: float
    origin: float                    # epoch seconds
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
    range by a few sigma), so the oracle's Gaussian integral over the layer is exact; the sampler clips each released
    dip to [1, 90] as before. With no layer, F is the true source and nothing is drawn."""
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
    """Draw one stream for a scenario: V1 comcat_versions rows, oldest first (release_utc rounded up to the second,
    as V1 does). Deterministic for (scenario, params, seed)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    cen = sc.centroid or (sc.lat, sc.lon, sc.depth_km)
    rows: list[dict] = []
    for c in CHANNELS:
        p = params["channels"][c]
        if rng.uniform() >= p["presence"]:
            continue
        tau = _delay_sample(rng, p["delay"], sc.mw, HORIZON_MIN)
        k, mag = 0, None
        while tau <= HORIZON_MIN:
            res = p["resolution"]
            if k == 0:
                m = p["mag_first"]
                exact = rng.random() < _p_exact(m, res)
                z = rng.standard_normal()
                mag = _round_res(sc.mw if exact else sc.mw + m["a"] + m["b"] * (sc.mw - MW_REF)
                                 + sigma_first(m, sc.mw) * z, res)
            else:
                m = p["mag_next"]
                mag = _round_res(sc.mw + m["rho"] * (mag - sc.mw) + m["tau"] * rng.standard_normal(), res)
            mtype = _choice(rng, p["mag_types"])
            pat = _choice(rng, p["patterns"])
            rel = sc.origin + math.ceil(tau * 60.0)
            rows += _emit(rng, c, p, params["mechanism"], sc, cen, rel, mag, mtype, pat, f"{code}{c[:2]}{k}")
            k += 1
            if rng.uniform() >= p["continue"]:
                break
            for _ in range(1000):
                g = tau * math.exp(p["gap"]["mu"] + p["gap"]["sigma"] * rng.standard_normal())
                if g > GAP_MIN:
                    break
            tau = tau + g
    order = {"origin": 0, "moment-tensor": 1, "finite-fault": 2}
    rows.sort(key=lambda r: (r["release_utc"], order[r["product"]], r["source"], r["code"]))
    return rows


def _emit(rng, c, p, mech, sc: Scenario, cen, rel_t, mag, mtype, pat, code) -> list[dict]:
    out = []
    kinds = {"origin": ["origin"], "moment-tensor": ["moment-tensor"], "finite-fault": ["finite-fault"],
             "origin+moment-tensor": ["origin", "moment-tensor"]}[pat]
    for kind in kinds:
        loc = p["location"].get(kind) or p["location"].get("origin") or {"sd_horizontal_km": 10.0,
                                                                        "depth_bias_km": 0.0, "sd_depth_km": 10.0}
        ref = (sc.lat, sc.lon, sc.depth_km) if kind == "origin" else cen
        dn = loc["sd_horizontal_km"] * rng.standard_normal()
        de = loc["sd_horizontal_km"] * rng.standard_normal()
        lat, lon = move_km(ref[0], ref[1], dn, de)
        depth = ref[2] + loc["depth_bias_km"] + loc["sd_depth_km"] * rng.standard_normal()
        strike = dip = rake = None
        if kind == "moment-tensor":
            strike = round((sc.strike + mech["sd_strike"] * rng.standard_normal()) % 360.0, 2)
            dip = round(min(90.0, max(1.0, sc.dip + mech["sd_dip"] * rng.standard_normal())), 2)
            rake = round(_wrap180(sc.rake + mech["sd_rake"] * rng.standard_normal()), 2)
        if kind == "finite-fault":
            o_utc = datetime.fromtimestamp(sc.origin, tz=UTC).strftime("%Y-%m-%dT00:00:00Z")
        else:
            o_utc = _iso(round(sc.origin))
        out.append({"release_utc": _iso(rel_t), "source": SOURCES[c], "product": kind, "code": code,
                    "origin_utc": o_utc, "lat": round(lat, 4), "lon": round(lon, 4), "depth_km": round(depth, 2),
                    "mag": mag, "mag_type": p.get("spelling", {}).get(f"{mtype}|{kind}", _display_type(mtype, kind)),
                    "strike": strike, "dip": dip,
                    "rake": rake, "review_status": REVIEW[c], "withheld": False, "release_suspect": False})
    return out


def _display_type(mtype: str, kind: str) -> str:
    """ComCat spells moment-tensor magnitude types with a capital M (Mww) and origin ones in lower case (mww)."""
    if kind in ("moment-tensor", "finite-fault") and mtype.startswith("m"):
        return "M" + mtype[1:]
    return mtype


# ---------------------------------------------------------------- the exact log density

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
        groups: list[list[dict]] = []
        for r in rs:
            if groups and (r["_delay"] - groups[-1][0]["_delay"]) * 60.0 <= GROUP_S:
                groups[-1].append(r)
            else:
                groups.append([r])
        out[c] = [Release(delay_min=g[0]["_delay"], mag=float(g[0]["mag"]),
                          mag_type=str(g[0]["mag_type"] or "").lower(), pattern=_pattern(g), rows=g) for g in groups]
    return out


def logpdf(rows: list[dict], sc: Scenario, params: dict, t: float | None = None) -> float:
    """log p(every row released by time t | scenario) under the model, including the probability that each channel's
    next release has not come by t. ``t`` defaults to the 24-h horizon. Release times are taken at their recorded
    second (the sampler rounds up, so the density is that of the continuous delay at the recorded time: the same
    one-second discretisation applies to every scenario and cancels in a posterior)."""
    t = sc.origin + HORIZON_MIN * 60.0 if t is None else t
    tmin = (t - sc.origin) / 60.0
    cen = sc.centroid or (sc.lat, sc.lon, sc.depth_km)
    mech = params["mechanism"]
    by = _releases_by_channel(rows, sc.origin, t)
    lp = 0.0
    for c in CHANNELS:
        p = params["channels"][c]
        rel = by.get(c, [])
        fu = delay_cdf(HORIZON_MIN, p["delay"], sc.mw)
        if not rel:
            lp += math.log(max(1e-300, (1 - p["presence"]) + p["presence"]
                               * (1 - delay_cdf(tmin, p["delay"], sc.mw) / fu)))
            continue
        tau1 = rel[0].delay_min
        lp += math.log(p["presence"]) + delay_logpdf(tau1, p["delay"], sc.mw) - math.log(fu)
        res = p["resolution"]
        prev_mag = None
        for k, r in enumerate(rel):
            if k == 0:
                m = p["mag_first"]
                lp += log_first_mag(r.mag, sc.mw, m, res)
            else:
                g = r.delay_min - rel[k - 1].delay_min
                lp += math.log(p["continue"]) + _logpdf_norm(math.log(g / rel[k - 1].delay_min), p["gap"]["mu"],
                                                             p["gap"]["sigma"]) - math.log(g) \
                    - math.log(_gap_sf(GAP_MIN, rel[k - 1].delay_min, p["gap"]))
                m = p["mag_next"]
                lp += _log_rounded(r.mag, sc.mw + m["rho"] * (prev_mag - sc.mw), m["tau"], res)
            prev_mag = r.mag
            lp += math.log(max(1e-12, p["mag_types"].get(r.mag_type, 0.0)))
            lp += math.log(max(1e-12, p["patterns"].get(r.pattern, 0.0)))
            for row in r.rows:
                lp += _row_location_logpdf(row, p, sc, cen, mech)
        # the next release has not come by t
        last = rel[-1].delay_min
        if tmin - last > GAP_MIN:
            sf = _gap_sf(tmin - last, last, p["gap"]) / _gap_sf(GAP_MIN, last, p["gap"])
            lp += math.log(max(1e-300, (1 - p["continue"]) + p["continue"] * sf))
    return lp


def _gap_sf(g: float, tau_prev: float, gp: dict) -> float:
    """P(gap > g) for the untruncated gap model log(gap / tau_prev) ~ N(mu, sigma)."""
    return max(1e-300, 1.0 - _phi((math.log(g / tau_prev) - gp["mu"]) / gp["sigma"]))


def _row_location_logpdf(row: dict, p: dict, sc: Scenario, cen, mech) -> float:
    kind = row["product"]
    loc = p["location"].get(kind) or p["location"].get("origin")
    if loc is None or row.get("lat") is None:
        return 0.0
    ref = (sc.lat, sc.lon, sc.depth_km) if kind == "origin" else cen
    dn, de = offsets_km(ref[0], ref[1], row["lat"], row["lon"])
    s = loc["sd_horizontal_km"]
    lp = _logpdf_norm(dn, 0.0, s) + _logpdf_norm(de, 0.0, s)
    if row.get("depth_km") is not None:
        lp += _logpdf_norm(row["depth_km"] - ref[2], loc["depth_bias_km"], loc["sd_depth_km"])
    if kind == "moment-tensor" and row.get("strike") is not None:
        lp += _logpdf_norm(_wrap180(row["strike"] - sc.strike), 0.0, mech["sd_strike"])
        lp += _logpdf_norm(row["dip"] - sc.dip, 0.0, mech["sd_dip"])
        lp += _logpdf_norm(_wrap180(row["rake"] - sc.rake), 0.0, mech["sd_rake"])
    return lp


def magnitude_logpmf(rows: list[dict], sc: Scenario, params: dict, t: float | None = None) -> float:
    """The magnitude part of ``logpdf`` only (first-release and revision terms of every channel), for an oracle that
    treats locations and timing as uninformative."""
    t = sc.origin + HORIZON_MIN * 60.0 if t is None else t
    lp = 0.0
    for c, rel in _releases_by_channel(rows, sc.origin, t).items():
        p = params["channels"][c]
        for k, r in enumerate(rel):
            if k == 0:
                m = p["mag_first"]
                lp += log_first_mag(r.mag, sc.mw, m, p["resolution"])
            else:
                m = p["mag_next"]
                lp += _log_rounded(r.mag, sc.mw + m["rho"] * (rel[k - 1].mag - sc.mw), m["tau"], p["resolution"])
    return lp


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
                u = delay_cdf(s.channels[c][0].delay_min, d, s.mw) / delay_cdf(HORIZON_MIN, d, s.mw)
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
    rep["presence"] = {c: {"model": params["channels"][c]["presence"],
                           "held_out": round(float(np.mean([bool(s.channels.get(c)) for s in held])), 4)}
                       for c in CHANNELS}
    rep["first_release_rows"] = rows_first
    rep["wphase_rows"] = rows_ww
    rep["verdict"] = {k: v["pass"] for k, v in rep["checks"].items()}
    rep["verdict"]["all"] = all(rep["verdict"].values())
    return rep
