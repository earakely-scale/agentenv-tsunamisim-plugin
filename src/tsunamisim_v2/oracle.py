"""Tier-1 oracle: the exact posterior over the scenario catalogue by enumeration, and the zone-minute tables the
regret is computed from (docs/v2/oracle.md; docs/v2/PLAN.md, "Oracle (Tier 1: exact by enumeration)").

The prior is the uniform distribution over a catalogue of scenarios (``Catalogue``: a source and its site terms per
row, with its V1 truth outcomes at every zone). At every scored minute t of an episode the oracle's information is
I_t, everything the agent could have read by t:

- every visible ComCat row (released by t), through the magnitude-stream emulator's exact density
  (``magstream.logpdf``, vectorised here over the catalogue and checked against it in the tests);
- every gauge sample visible by t (sample time + latency), through a Gaussian AR(p) likelihood of the residual
  raw - tide_agent - f_g exp(eps) s_i(t), with the AR model fitted on the 24 h before the origin;
- every DART sample released by t: the standard 15-min samples (AR at 15 min, fitted on the 3 days before the
  origin) and the whole-minute event-mode samples (AR at 1 min, fitted on the DART emulator's own 1-min background
  over the day before the origin), residuals against a tide fitted on the samples visible at the page; the
  event-mode residuals are re-levelled on their own back-filled samples before the origin (``dart_streams``).

The log likelihood of a station is the conditional AR likelihood of ``realday.ar_loglik`` (conditional on the first
p samples of every run of finite samples), so it is a sum of one-step innovation terms; an innovation counts from the
time its sample and the p samples before it are all visible. The AR models are the oracle's stated likelihood
(decision 12: an approximation of the real noise windows the episode carries; the SBC gate judges it).

Tables, not actions. V1's scorer (v1c-1) charges, per zone z, threshold k and scored minute t,

    c = M_zk m_zk(t) 1(Y_zk >= th_k) 1(l < k) + (A_zk / 60) 1(not ok_zk(t)) 1(l >= k),
    m_zk(t) = beta [F(L) - F(L - 1)] before T_z (L = (T_z - t) / 60 min), (1 - beta) / N_post(z, k) on the N_post
              scored minutes T_z <= t <= T_end(z, k), 0 after.

T_z and every scored minute lie on the episode's minute lattice, so F(L) - F(L - 1) is the slope of F in one of the
lead bins [1, 15], [16, 30], [31, 60] min. The posterior expected cost of any level is therefore linear in six
posterior quantities per (zone, threshold, minute), the tables (``TABLE_KEYS``):

    a1, a2, a3  P(scored, Y >= th and T_z - t in lead bin 1, 2, 3 | I_t)
    apost       E[1(scored, Y >= th, T_z <= t <= T_end) / N_post | I_t]
    b           P(scored and not ok(t) | I_t)
    p           P(scored and Y >= th | I_t)     (not needed for the cost; the SBC reliability uses it)

Any M, A, beta and any F with the same knots re-score from them without a new run (``Weights``,
``expected_cost``). numpy and scipy only; deterministic (sparse products run in CSR order, no BLAS).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.special import erfc

from tsunamisim_core import scoring
from tsunamisim_core.data import iso_to_epoch

from . import discrepancy as Dz
from . import magstream as MS
from . import realday as R

ORACLE_VERSION = "v2-oracle-0.3"
TABLE_KEYS = ("a1", "a2", "a3", "apost", "b", "p")
THETA = scoring.THETA
LEAD_BINS_MIN = ((1, 15), (16, 30), (31, 60))
# AR innovation sd floors (m): a flat or nearly flat noise window would otherwise make a station's likelihood
# arbitrarily sharp. Gauges and DART 15-min samples are written to 1 mm; the DART 1-min floor is a quarter of the
# emulator's pooled 1-min innovation sd (0.8 mm).
SIGMA_FLOOR_M = {"gauge": 1e-3, "dart15": 1e-3, "dart1": 2e-4}
AR_ORDER = 2
GAUGE_FIT_S = 86400.0          # gauge AR fit window: the 24 h before the origin
DART15_FIT_S = 3 * 86400.0     # DART 15-min AR fit window: the 3 days before the origin
DART1_FIT_S = 86400.0          # DART 1-min AR fit window (emulated background): the day before the origin
DART1_LEVEL_N = 15             # event-mode residuals re-levelled on the median of their last 15 samples before the origin
CHUNK = 2048                   # scenarios per block in the station likelihood
# v2-oracle-0.6: the DART tide error (docs/v2/realworld.md, "Decision 12, option C": results), the class's fitted
# parameters in the relative form (multiples of the window's in-sample residual rms; kappa per band amplitude)
TE_PARAMS_PATH = Path(__file__).resolve().parents[2] / "data" / "v2" / "realdays" / "noise_gate_te.json"


# v2-oracle-0.8: the gauge innovations' Gaussian scale mixture (docs/v2/oracle.md, "v2-oracle-0.8"), fitted on the
# real-day pool by scripts/v2_fit_gauge_mix.py: the scales lam (multiples of the record's core sd), the in-sample
# weights the AR fit uses, and per gauge the post-origin weights per record class (the fit window's fraction of
# innovations beyond MIX_CLASS_Z core sds, binned at classes_f5) and lead band
MIX_CLASS_Z = 5.0
GAUGE_MIX_PATH = Path(__file__).resolve().parents[2] / "data" / "v2" / "realdays" / "gauge_noise_mix.json"


def gauge_mix_params(path: str | Path | None = None) -> dict:
    """The gauge noise mixture (``scripts/v2_fit_gauge_mix.py``'s output): lam [K], w_pre [K], bands_min [B],
    classes_f5 [C], and per gauge (``gauges``, else ``pooled``) w_post [C, B, K]."""
    d = json.loads(Path(path or GAUGE_MIX_PATH).read_text())
    return {"version": d["version"], "lam": d["lam"], "w_pre": d["w_pre"], "bands_min": d["bands_min"],
            "classes_f5": d["classes_f5"], "pooled": d["pooled"], "gauges": d["gauges"]}


def gauge_mix_of(gm: dict | None, gauge_id: str) -> dict | None:
    """One gauge's mixture (its own post-origin weights, else the pooled ones) from ``gauge_mix_params``."""
    if gm is None:
        return None
    g = gm["gauges"].get(gauge_id) or gm["pooled"]
    return {"lam": gm["lam"], "w_pre": gm["w_pre"], "bands_min": gm["bands_min"], "classes_f5": gm["classes_f5"],
            "w_post": g["w_post"]}


def te_params(path: str | Path | None = None) -> dict:
    """The DART tide-error parameters adopted by the gate (the chosen form's fit)."""
    fit = json.loads(Path(path or TE_PARAMS_PATH).read_text())["fit"]["dart"]
    return dict(fit["forms"][fit["chosen"]]["params"])


# ======================================================================== the catalogue

@dataclass
class Catalogue:
    """The oracle's view of a scenario catalogue. Times are seconds after the origin; NaN T_end = never reached."""

    tag: str
    index: np.ndarray              # [n] catalogue row ids
    mw: np.ndarray                 # [n]
    hypo: np.ndarray               # [n, 3] lat, lon, depth_km
    centroid: np.ndarray           # [n, 3] moment centroid lat, lon, depth_km
    mech: np.ndarray               # [n, 3] strike, dip, rake (deg)
    indptr: np.ndarray             # slip in CSR form: units[indptr[i]:indptr[i+1]], slip[...]
    units: np.ndarray
    slip: np.ndarray
    n_src: int
    zone_ids: list[str]
    observed: np.ndarray           # [n, Z] bool
    Y: np.ndarray                  # [n, Z, 3]: H2 for 0.3 m, Z for 1 m and 3 m (decision D1)
    T_z: np.ndarray                # [n, Z]
    T_end: np.ndarray              # [n, Z, 3]
    gauge_ids: list[str]           # the columns of eps
    eps: np.ndarray                # [n, G] site terms (natural log)
    censored: np.ndarray | None = None  # [n, Z] bool (V1: a censored zone is scored only at thresholds it reached)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.censored is None:
            self.censored = np.zeros_like(np.asarray(self.observed, bool))

    @property
    def n(self) -> int:
        return int(self.mw.size)

    def slip_matrix(self) -> sp.csr_matrix:
        return sp.csr_matrix((self.slip.astype(np.float64), self.units.astype(np.int64), self.indptr.astype(np.int64)),
                             shape=(self.n, self.n_src))

    def scenario_slip(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.indptr[i]), int(self.indptr[i + 1])
        return self.units[a:b], self.slip[a:b]

    def subset(self, idx) -> Catalogue:
        idx = np.asarray(idx, dtype=np.int64)
        units, slips, ptr = [], [], [0]
        for i in idx:
            u, s = self.scenario_slip(int(i))
            units.append(u)
            slips.append(s)
            ptr.append(ptr[-1] + u.size)
        return replace(self, index=self.index[idx], mw=self.mw[idx], hypo=self.hypo[idx], centroid=self.centroid[idx],
                       mech=self.mech[idx], indptr=np.asarray(ptr, np.int64),
                       units=np.concatenate(units) if units else np.zeros(0, np.int64),
                       slip=np.concatenate(slips) if slips else np.zeros(0),
                       observed=self.observed[idx], Y=self.Y[idx], T_z=self.T_z[idx], T_end=self.T_end[idx],
                       eps=self.eps[idx], censored=self.censored[idx])

    def digest(self) -> str:
        h = hashlib.sha256()
        for a in (self.index, self.mw, self.hypo, self.centroid, self.mech, self.indptr, self.units, self.slip,
                  self.observed, self.Y, self.T_z, self.T_end, self.eps, self.censored):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(json.dumps([self.tag, self.zone_ids, self.gauge_ids, self.n_src]).encode())
        return h.hexdigest()


def source_geometry(basis, units, slip) -> dict:
    """Moment centroid (lat, lon, depth_km) and moment-weighted mechanism (strike: circular mean; dip: mean; rake:
    mean) of a slip vector on the basis. The episode generator and the oracle both use this for the magnitude
    stream's scenario (``magstream.Scenario``)."""
    src = basis.sources
    u = np.asarray(units, dtype=np.int64)
    s = np.asarray(slip, dtype=np.float64)
    w = s * np.array([src[k].length_km * src[k].width_km for k in u])
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()
    lat = np.array([src[k].lat for k in u])
    lon = np.array([src[k].lon for k in u])
    dep = np.array([src[k].depth_km for k in u])
    stk = np.radians([src[k].strike for k in u])
    dip = np.array([src[k].dip for k in u])
    rake = np.array([src[k].rake for k in u])
    lon0 = float(lon[0])
    clon = lon0 + float(np.sum(w * (((lon - lon0) + 180.0) % 360.0 - 180.0)))
    strike = math.degrees(math.atan2(float(np.sum(w * np.sin(stk))), float(np.sum(w * np.cos(stk))))) % 360.0
    return {"centroid": (float(np.sum(w * lat)), ((clon + 180.0) % 360.0) - 180.0, float(np.sum(w * dep))),
            "strike": strike, "dip": float(np.sum(w * dip)), "rake": float(np.sum(w * rake))}


def magstream_scenario(mw: float, hypo, geom: dict, origin: float) -> MS.Scenario:
    return MS.Scenario(mw=float(mw), lat=float(hypo[0]), lon=float(hypo[1]), depth_km=float(hypo[2]),
                       origin=float(origin), strike=float(geom["strike"]), dip=float(geom["dip"]),
                       rake=float(geom["rake"]), centroid=tuple(float(x) for x in geom["centroid"]))


def catalogue_from_arrays(tag: str, scen: dict, out: dict, basis, zone_ids: list[str], gauge_ids: list[str],
                          eps: np.ndarray, meta: dict | None = None) -> Catalogue:
    """Build the oracle's catalogue from the physics catalogue's arrays: ``scen`` as ``catalogue.draw_scenarios``
    (scalars and CSR slip), ``out`` as ``catalogue.outcomes`` (H2, Z, T_z, T_end, observed, ...) and the site terms
    ``eps`` [n, G] in the order of ``gauge_ids`` (zone truth gauges in zone order first)."""
    n = len(scen["mw"])
    cen = np.zeros((n, 3))
    mech = np.zeros((n, 3))
    for i in range(n):
        a, b = int(scen["indptr"][i]), int(scen["indptr"][i + 1])
        g = source_geometry(basis, scen["units"][a:b], scen["slip_m"][a:b])
        cen[i] = g["centroid"]
        mech[i] = (g["strike"], g["dip"], g["rake"])
    Y = np.stack([out["H2"], out["Z"], out["Z"]], axis=-1).astype(np.float64)
    return Catalogue(tag=tag, index=np.asarray(scen.get("index", np.arange(n)), np.int64),
                     mw=np.asarray(scen["mw"], np.float64),
                     hypo=np.column_stack([scen["hypo_lat"], scen["hypo_lon"], scen["hypo_depth_km"]]).astype(float),
                     centroid=cen, mech=mech, indptr=np.asarray(scen["indptr"], np.int64),
                     units=np.asarray(scen["units"], np.int64), slip=np.asarray(scen["slip_m"], np.float64),
                     n_src=basis.n, zone_ids=list(zone_ids), observed=np.asarray(out["observed"], bool),
                     Y=Y, T_z=np.asarray(out["T_z"], np.float64), T_end=np.asarray(out["T_end"], np.float64),
                     gauge_ids=list(gauge_ids), eps=np.asarray(eps, np.float64),
                     censored=np.asarray(out.get("censored", np.zeros_like(out["observed"])), bool),
                     meta=dict(meta or {}))


_CAT_ARRAYS = ("index", "mw", "hypo", "centroid", "mech", "indptr", "units", "slip", "observed", "Y", "T_z", "T_end",
               "eps", "censored")


def write_catalogue(path: str | Path, cat: Catalogue) -> Path:
    """The oracle's catalogue as one deterministic npz (arrays plus a JSON header)."""
    from .hindcast import _write_npz

    head = {"tag": cat.tag, "n_src": cat.n_src, "zone_ids": cat.zone_ids, "gauge_ids": cat.gauge_ids,
            "meta": cat.meta, "digest": cat.digest()}
    arrays = {k: np.ascontiguousarray(getattr(cat, k)) for k in _CAT_ARRAYS}
    arrays["head_json"] = np.frombuffer(json.dumps(head, sort_keys=True, default=_json_default).encode(), np.uint8)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    _write_npz(tmp, arrays)
    tmp.replace(p)
    return p


def read_catalogue(path: str | Path) -> Catalogue:
    from .hindcast import read_npz

    a = read_npz(path)
    head = json.loads(bytes(a["head_json"]).decode())
    cat = Catalogue(tag=head["tag"], n_src=int(head["n_src"]), zone_ids=list(head["zone_ids"]),
                    gauge_ids=list(head["gauge_ids"]), meta=dict(head["meta"]), **{k: a[k] for k in _CAT_ARRAYS})
    if cat.digest() != head["digest"]:
        raise ValueError(f"{path}: catalogue digest mismatch")
    return cat


TRUTH_VERSION = "v2-tier1-1"


def catalogue_truth(cat: Catalogue, i: int, origin: float, event_id: str) -> dict:
    """Row i's outcomes as a V1 truth.json (contract section 4: the fields the scorer reads), times in UTC. A Tier-1
    truth is noise-free, so no threshold is inside a noise band and a censored zone has no loss time."""
    from tsunamisim_core.data import epoch_to_iso

    zones = {}
    for z, zid in enumerate(cat.zone_ids):
        te = cat.T_end[i, z]
        zones[zid] = {"observed": bool(cat.observed[i, z]),
                      "H2": round(float(cat.Y[i, z, 0]), 3), "Z": round(float(cat.Y[i, z, 1]), 3),
                      "T_z": epoch_to_iso(origin + float(cat.T_z[i, z])),
                      "T_end": {key: (None if math.isnan(float(te[k])) else epoch_to_iso(origin + float(te[k])))
                                for k, key in enumerate(scoring.TEND_KEYS)},
                      "censored": bool(cat.censored[i, z])}
    return {"truth_version": TRUTH_VERSION, "event_id": event_id, "eta_source": "tier-1 catalogue", "zones": zones}


# ======================================================================== the cost weights

@dataclass(frozen=True)
class Weights:
    """A cost weight set: M [Z, 3] (de per full miss), A [Z, 3] (de per needless zone-hour, increments over the level
    below), beta (the pre-arrival share of a miss) and F's values at its knots 15, 30, 60 min (F(0) = 0)."""

    M: np.ndarray
    A: np.ndarray
    beta: float = scoring.BETA
    f_values: tuple[float, float, float] = tuple(float(x) for x in scoring.F_KNOTS_VAL[1:])

    @staticmethod
    def from_zones(zones: list[dict], zone_ids: list[str] | None = None, **kw) -> Weights:
        ids = zone_ids or [z["zone_id"] for z in zones]
        M, A = scoring.cost_arrays(ids, zones)
        return Weights(M=M, A=A, **kw)

    def slopes(self) -> np.ndarray:
        """F's slope per minute in the three lead bins."""
        if tuple(scoring.F_KNOTS_MIN) != (0.0, 15.0, 30.0, 60.0):
            raise ValueError("the tables assume F's knots at 15, 30 and 60 min")
        f1, f2, f3 = self.f_values
        return np.array([f1 / 15.0, (f2 - f1) / 15.0, (f3 - f2) / 30.0])


def expected_cost(tables: dict, w: Weights) -> np.ndarray:
    """EC [Z, 4, T] (de): the posterior expected V1 cost of holding level 0..3 at each zone-minute."""
    s = w.slopes()
    a1, a2, a3 = (np.asarray(tables[k], np.float64) for k in ("a1", "a2", "a3"))
    apost = np.asarray(tables["apost"], np.float64)
    b = np.asarray(tables["b"], np.float64)
    dens = w.beta * (s[0] * a1 + s[1] * a2 + s[2] * a3) + (1.0 - w.beta) * apost
    miss = np.asarray(w.M, np.float64)[:, :, None] * dens
    fa = (np.asarray(w.A, np.float64)[:, :, None] / 60.0) * b
    ec = np.empty((miss.shape[0], 4, miss.shape[2]))
    for lv in range(4):
        ec[:, lv] = fa[:, :lv].sum(axis=1) + miss[:, lv:].sum(axis=1)
    return ec


def bayes_levels(ec: np.ndarray) -> np.ndarray:
    """The per-minute Bayes action [Z, T] (int8): the level of least expected cost, ties to the lower level."""
    return np.argmin(ec, axis=1).astype(np.int8)


# ======================================================================== the magnitude stream, vectorised

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = math.log(math.sqrt(2.0 * math.pi))


def _phi_v(x):
    return 0.5 * erfc(-np.asarray(x, dtype=np.float64) / _SQRT2)


def _norm_logpdf_v(x, mu, s):
    s = np.asarray(s, dtype=np.float64)
    return -0.5 * ((np.asarray(x, np.float64) - mu) / s) ** 2 - np.log(s) - _LOG_SQRT_2PI


def _delay_cdf_v(t: float, d: dict, mw: np.ndarray) -> np.ndarray:
    if t <= 0:
        return np.zeros_like(mw)
    sh = d["beta"] * (mw - MS.MW_REF)
    lt = math.log(t)
    out = np.zeros_like(mw)
    for c in d["components"]:
        out = out + c["w"] * _phi_v((lt - c["mu"] - sh) / c["sigma"])
    return out


def _delay_logpdf_v(t: float, d: dict, mw: np.ndarray) -> np.ndarray:
    sh = d["beta"] * (mw - MS.MW_REF)
    lt = math.log(t)
    p = np.zeros_like(mw)
    for c in d["components"]:
        p = p + c["w"] * np.exp(_norm_logpdf_v(lt, c["mu"] + sh, c["sigma"]))
    return np.log(np.maximum(p, 1e-300)) - lt


def _log_rounded_v(m: float, mu: np.ndarray, s: np.ndarray, res: float) -> np.ndarray:
    if res < 0.01:
        return _norm_logpdf_v(m, mu, s) + math.log(res)
    p = _phi_v((m + res / 2 - mu) / s) - _phi_v((m - res / 2 - mu) / s)
    return np.log(np.maximum(p, 1e-300))


def _round_res_v(x: np.ndarray, res: float) -> np.ndarray:
    return np.round(np.rint(x / res) * res, 4 if res < 0.01 else 1)


def _log_first_mag_v(mag: float, mw: np.ndarray, m: dict, res: float) -> np.ndarray:
    sd = m["sigma"] * np.exp(m.get("gamma", 0.0) * (mw - MS.MW_REF))
    lp = _log_rounded_v(mag, mw + m["a"] + m["b"] * (mw - MS.MW_REF), sd, res)
    pe = MS._p_exact(m, res)
    if pe <= 0.0:
        return lp
    point = (np.abs(mag - _round_res_v(mw, res)) < 1e-6).astype(np.float64)
    return np.log(np.maximum(pe * point + (1 - pe) * np.exp(lp), 1e-300))


def _wrap180_v(a):
    return np.mod(np.asarray(a, np.float64) + 180.0, 360.0) - 180.0


def _row_location_v(row: dict, p: dict, cat: Catalogue, mech_sd: dict) -> np.ndarray:
    kind = row["product"]
    loc = p["location"].get(kind) or p["location"].get("origin")
    if loc is None or row.get("lat") is None:
        return np.zeros(cat.n)
    ref = cat.hypo if kind == "origin" else cat.centroid
    lat0, lon0 = ref[:, 0], ref[:, 1]
    dn = np.radians(row["lat"] - lat0) * 6371.0
    de = np.radians(_wrap180_v(row["lon"] - lon0)) * 6371.0 * np.cos(np.radians(0.5 * (row["lat"] + lat0)))
    s = loc["sd_horizontal_km"]
    lp = _norm_logpdf_v(dn, 0.0, s) + _norm_logpdf_v(de, 0.0, s)
    if row.get("depth_km") is not None:
        lp = lp + _norm_logpdf_v(row["depth_km"] - ref[:, 2], loc["depth_bias_km"], loc["sd_depth_km"])
    if kind == "moment-tensor" and row.get("strike") is not None:
        lp = lp + _norm_logpdf_v(_wrap180_v(row["strike"] - cat.mech[:, 0]), 0.0, mech_sd["sd_strike"])
        lp = lp + _norm_logpdf_v(row["dip"] - cat.mech[:, 1], 0.0, mech_sd["sd_dip"])
        lp = lp + _norm_logpdf_v(_wrap180_v(row["rake"] - cat.mech[:, 2]), 0.0, mech_sd["sd_rake"])
    return lp


def _channel_static(c: str, rel: list, cat: Catalogue, params: dict) -> np.ndarray:
    """The part of ``magstream.logpdf`` of one channel with releases that does not depend on t."""
    p = params["channels"][c]
    mw = cat.mw
    res = p["resolution"]
    fu = _delay_cdf_v(MS.HORIZON_MIN, p["delay"], mw)
    lp = math.log(p["presence"]) + _delay_logpdf_v(rel[0].delay_min, p["delay"], mw) - np.log(fu)
    prev = None
    for k, r in enumerate(rel):
        if k == 0:
            lp = lp + _log_first_mag_v(r.mag, mw, p["mag_first"], res)
        else:
            g = r.delay_min - rel[k - 1].delay_min
            lp = lp + (math.log(p["continue"]) + MS._logpdf_norm(math.log(g / rel[k - 1].delay_min), p["gap"]["mu"],
                                                                 p["gap"]["sigma"]) - math.log(g)
                       - math.log(MS._gap_sf(MS.GAP_MIN, rel[k - 1].delay_min, p["gap"])))
            m = p["mag_next"]
            lp = lp + _log_rounded_v(r.mag, mw + m["rho"] * (prev - mw), np.full_like(mw, m["tau"]), res)
        prev = r.mag
        lp = lp + math.log(max(1e-12, p["mag_types"].get(r.mag_type, 0.0)))
        lp = lp + math.log(max(1e-12, p["patterns"].get(r.pattern, 0.0)))
        for row in r.rows:
            lp = lp + _row_location_v(row, p, cat, params["mechanism"])
    return lp


def _channel_trailing(rel: list, tmin: float, p: dict) -> float:
    last = rel[-1].delay_min
    if tmin - last > MS.GAP_MIN:
        sf = MS._gap_sf(tmin - last, last, p["gap"]) / MS._gap_sf(MS.GAP_MIN, last, p["gap"])
        return math.log(max(1e-300, (1 - p["continue"]) + p["continue"] * sf))
    return 0.0


def comcat_loglik(rows: list[dict], cat: Catalogue, params: dict, origin: float, times: np.ndarray,
                  layer: dict | None = None) -> np.ndarray:
    """log p(ComCat rows released by t | scenario i) for every catalogue scenario and every t in ``times``.

    With no final-solution layer this is exactly ``magstream.logpdf(rows, scenario_i, params, t)`` (the tests check
    it), computed once per set of visible rows. With a layer (decision 15) the released solutions scatter around a
    hidden final solution F = scenario + delta, delta ~ N(0, diag(layer)), and this is the exact marginal
    log E_delta[p(rows | F)] (``_comcat_loglik_layer``)."""
    if MS.layer_on(layer):
        return _comcat_loglik_layer(rows, cat, params, origin, times, layer)
    times = np.asarray(times, np.float64)
    out = np.zeros((cat.n, times.size))
    rel_t = np.array(sorted(iso_to_epoch(r["release_utc"]) for r in rows), dtype=np.float64)
    state = np.searchsorted(rel_t, times, side="right")
    mw = cat.mw
    fus = {c: _delay_cdf_v(MS.HORIZON_MIN, params["channels"][c]["delay"], mw) for c in MS.CHANNELS}
    for s in np.unique(state):
        cols = np.flatnonzero(state == s)
        t_any = float(times[cols[0]])
        by = MS._releases_by_channel(rows, origin, t_any)
        static = np.zeros(cat.n)
        empty, full = [], []
        for c in MS.CHANNELS:
            rel = by.get(c, [])
            if rel:
                static = static + _channel_static(c, rel, cat, params)
                full.append((c, rel))
            else:
                empty.append(c)
        for j in cols:
            tmin = (float(times[j]) - origin) / 60.0
            col = static.copy()
            for c in empty:
                p = params["channels"][c]
                col += np.log(np.maximum(1e-300, (1 - p["presence"]) + p["presence"]
                                         * (1 - _delay_cdf_v(tmin, p["delay"], mw) / fus[c])))
            for c, rel in full:
                col += _channel_trailing(rel, tmin, params["channels"][c])
            out[:, j] = col
    return out


# ------------------------------------------------------------------------ the final-solution layer (decision 15)

MW_GRID_PER_SD = 32          # Mw quadrature: grid step sd_mw / 32
MW_KERNEL_SD = 8.0           # and the Gaussian kernel cut at 8 sd


def _channel_mw_terms(c: str, rel: list, mw: np.ndarray, params: dict) -> np.ndarray:
    """The Mw-dependent part of a channel with releases: presence, first delay (truncated at 24 h), magnitudes."""
    p = params["channels"][c]
    res = p["resolution"]
    lp = (math.log(p["presence"]) + _delay_logpdf_v(rel[0].delay_min, p["delay"], mw)
          - np.log(_delay_cdf_v(MS.HORIZON_MIN, p["delay"], mw)))
    prev = None
    for k, r in enumerate(rel):
        if k == 0:
            lp = lp + _log_first_mag_v(r.mag, mw, p["mag_first"], res)
        else:
            m = p["mag_next"]
            lp = lp + _log_rounded_v(r.mag, mw + m["rho"] * (prev - mw), np.full_like(mw, m["tau"]), res)
        prev = r.mag
    return lp


def _channel_const_terms(rel: list, p: dict) -> float:
    """The part of a channel with releases that no scenario changes: gaps, magnitude types, row patterns."""
    lp = 0.0
    for k, r in enumerate(rel):
        if k > 0:
            g = r.delay_min - rel[k - 1].delay_min
            lp += (math.log(p["continue"]) + MS._logpdf_norm(math.log(g / rel[k - 1].delay_min), p["gap"]["mu"],
                                                             p["gap"]["sigma"]) - math.log(g)
                   - math.log(MS._gap_sf(MS.GAP_MIN, rel[k - 1].delay_min, p["gap"])))
        lp += math.log(max(1e-12, p["mag_types"].get(r.mag_type, 0.0)))
        lp += math.log(max(1e-12, p["patterns"].get(r.pattern, 0.0)))
    return lp


def _offsets_v(lat, lon, lat0: np.ndarray, lon0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dn = np.radians(lat - lat0) * 6371.0
    de = np.radians(_wrap180_v(lon - lon0)) * 6371.0 * np.cos(np.radians(0.5 * (lat + lat0)))
    return dn, de


def _origin_location_v(row: dict, p: dict, cat: Catalogue) -> np.ndarray:
    """An origin row's location terms (around the hypocentre, which the layer does not move)."""
    loc = p["location"].get("origin")
    if loc is None or row.get("lat") is None:
        return np.zeros(cat.n)
    dn, de = _offsets_v(row["lat"], row["lon"], cat.hypo[:, 0], cat.hypo[:, 1])
    s = loc["sd_horizontal_km"]
    lp = _norm_logpdf_v(dn, 0.0, s) + _norm_logpdf_v(de, 0.0, s)
    if row.get("depth_km") is not None:
        lp = lp + _norm_logpdf_v(row["depth_km"] - cat.hypo[:, 2], loc["depth_bias_km"], loc["sd_depth_km"])
    return lp


def _solution_terms_layer(sol_rows: list[tuple[dict, dict]], cat: Catalogue, mech_sd: dict,
                          layer: dict) -> np.ndarray:
    """log E_delta[prod_i p(row_i | F)] over the centroid and mechanism of every moment-tensor and finite-fault row.

    Each coordinate x (north, east, depth, strike, dip, rake) of a released solution is Gaussian around F's:
    r_i = x_i - x_scenario = delta + e_i, e_i ~ N(0, s_i^2), delta ~ N(0, sigma^2), so r ~ N(0, D + sigma^2 1 1')
    with D = diag(s_i^2). Sherman-Morrison gives the inverse and the determinant: with w_i = 1/s_i^2, W = sum w_i,
    log p(r) = -1/2 [sum w r^2 - sigma^2 (sum w r)^2 / (1 + sigma^2 W)] - 1/2 sum log(2 pi s_i^2)
    - 1/2 log(1 + sigma^2 W). With sigma = 0 this is magstream's own density. The offsets are taken from each
    scenario's centroid in its local tangent plane (as magstream takes them from F's), so a shift of F is a shift of
    every offset up to the plane's curvature (well under 0.1% at these distances)."""
    acc: dict[str, list] = {}

    def add(coord: str, r: np.ndarray, s: float) -> None:
        w = 1.0 / (s * s)
        a = acc.setdefault(coord, [0.0, np.zeros(cat.n), np.zeros(cat.n), 0.0])
        a[0] += w
        a[1] += w * r
        a[2] += w * r * r
        a[3] += math.log(2.0 * math.pi * s * s)

    for row, p in sol_rows:
        kind = row["product"]
        loc = p["location"].get(kind) or p["location"].get("origin")
        if loc is not None and row.get("lat") is not None:
            dn, de = _offsets_v(row["lat"], row["lon"], cat.centroid[:, 0], cat.centroid[:, 1])
            add("n", dn, loc["sd_horizontal_km"])
            add("e", de, loc["sd_horizontal_km"])
            if row.get("depth_km") is not None:
                add("z", row["depth_km"] - cat.centroid[:, 2] - loc["depth_bias_km"], loc["sd_depth_km"])
        if kind == "moment-tensor" and row.get("strike") is not None:
            add("strike", _wrap180_v(row["strike"] - cat.mech[:, 0]), mech_sd["sd_strike"])
            add("dip", row["dip"] - cat.mech[:, 1], mech_sd["sd_dip"])
            add("rake", _wrap180_v(row["rake"] - cat.mech[:, 2]), mech_sd["sd_rake"])
    sig = {"n": layer["sd_horizontal_km"], "e": layer["sd_horizontal_km"], "z": layer["sd_depth_km"],
           "strike": layer["sd_strike"], "dip": layer["sd_dip"], "rake": layer["sd_rake"]}
    lp = np.zeros(cat.n)
    for coord, (W, S1, S2, c) in acc.items():
        s2 = float(sig[coord]) ** 2
        lp += -0.5 * (S2 - s2 * S1 * S1 / (1.0 + s2 * W)) - 0.5 * c - 0.5 * math.log1p(s2 * W)
    return lp


def mw_grid(mw: np.ndarray, sd: float) -> tuple[np.ndarray, float]:
    """The quadrature grid of F's Mw: step sd / MW_GRID_PER_SD, covering every scenario's Mw +- MW_KERNEL_SD sd."""
    h = sd / MW_GRID_PER_SD
    lo = float(np.min(mw)) - MW_KERNEL_SD * sd - 2 * h
    hi = float(np.max(mw)) + MW_KERNEL_SD * sd + 2 * h
    return lo + h * np.arange(math.ceil((hi - lo) / h) + 1), h


def _mw_marginal(G: np.ndarray, grid: np.ndarray, h: float, mw: np.ndarray, sd: float) -> np.ndarray:
    """log int exp(G(m, t)) N(m; mw_i, sd^2) dm for every scenario i and column t, from G on the grid: a direct
    (not FFT) convolution with the sampled Gaussian kernel (trapezoid rule; the grid extends 8 sd past every mw_i, so
    the end corrections vanish), then linear interpolation at mw_i, which is smooth on the scale sd."""
    from scipy.ndimage import convolve1d

    nk = math.ceil(MW_KERNEL_SD * sd / h)
    k = np.arange(-nk, nk + 1) * h
    kern = np.exp(-0.5 * (k / sd) ** 2) * h / (sd * math.sqrt(2.0 * math.pi))
    A = G.max(axis=0)
    C = convolve1d(np.exp(G - A[None, :]), kern, axis=0, mode="constant", cval=0.0)
    pos = (mw - grid[0]) / h
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, grid.size - 2)
    f = (pos - i0)[:, None]
    val = C[i0] * (1.0 - f) + C[i0 + 1] * f
    return A[None, :] + np.log(np.maximum(val, 1e-300))


def _comcat_loglik_layer(rows: list[dict], cat: Catalogue, params: dict, origin: float, times: np.ndarray,
                         layer: dict) -> np.ndarray:
    """``comcat_loglik`` with the final-solution layer: the exact marginal over delta. The stream's log density is a
    sum of terms in F's Mw (presence, delays, magnitudes), in F's centroid and mechanism (moment-tensor and
    finite-fault rows), in the hypocentre (origin rows, not moved) and constants, and the layer's components are
    independent, so the integral factorises: Mw by quadrature on a grid shared by every scenario (``_mw_marginal``),
    centroid and mechanism in closed form (``_solution_terms_layer``)."""
    times = np.asarray(times, np.float64)
    sd_m = float(layer.get("sd_mw", 0.0))
    if sd_m > 0.0:
        grid, h = mw_grid(cat.mw, sd_m)
    else:
        grid, h = cat.mw, 0.0
    G = np.zeros((grid.size, times.size))
    rest = np.zeros((cat.n, times.size))
    rel_t = np.array(sorted(iso_to_epoch(r["release_utc"]) for r in rows), dtype=np.float64)
    state = np.searchsorted(rel_t, times, side="right")
    fus = {c: _delay_cdf_v(MS.HORIZON_MIN, params["channels"][c]["delay"], grid) for c in MS.CHANNELS}
    for s in np.unique(state):
        cols = np.flatnonzero(state == s)
        by = MS._releases_by_channel(rows, origin, float(times[cols[0]]))
        g_static = np.zeros(grid.size)
        r_static = np.zeros(cat.n)
        const = 0.0
        empty, full, sol_rows = [], [], []
        for c in MS.CHANNELS:
            rel = by.get(c, [])
            p = params["channels"][c]
            if not rel:
                empty.append(c)
                continue
            full.append((c, rel))
            g_static = g_static + _channel_mw_terms(c, rel, grid, params)
            const += _channel_const_terms(rel, p)
            for r in rel:
                for row in r.rows:
                    if row["product"] == "origin":
                        r_static = r_static + _origin_location_v(row, p, cat)
                    else:
                        sol_rows.append((row, p))
        if sol_rows:
            r_static = r_static + _solution_terms_layer(sol_rows, cat, params["mechanism"], layer)
        for j in cols:
            tmin = (float(times[j]) - origin) / 60.0
            gcol = g_static.copy()
            for c in empty:
                p = params["channels"][c]
                gcol += np.log(np.maximum(1e-300, (1 - p["presence"]) + p["presence"]
                                          * (1 - _delay_cdf_v(tmin, p["delay"], grid) / fus[c])))
            G[:, j] = gcol
            rest[:, j] = r_static + const + sum(_channel_trailing(rel, tmin, params["channels"][c])
                                                for c, rel in full)
    if sd_m > 0.0:
        return rest + _mw_marginal(G, grid, h, cat.mw, sd_m)
    return rest + G


# ======================================================================== station likelihoods

@dataclass
class Stream:
    """One station's observations on a regular grid, as the oracle uses them."""

    sid: str                     # "gauge:<gauge_id>", "dart15:<station>", "dart1:<station>"
    kind: str                    # gauge | dart15 | dart1
    rkind: str                   # receiver kind in the Green's-function store: gauge | dart
    row: int                     # receiver row
    t: np.ndarray                # grid times (epoch s), constant step
    e: np.ndarray                # residual obs - tide on the grid (NaN = no sample)
    release: np.ndarray          # release time per grid sample (inf = never)
    model: dict                  # AR model {p, phi, sigma, mean} (sigma floored)
    scale_col: int | None = None # eps column of the gauge's site term (None: scale 1)
    f_g: float = 1.0             # the gauge's fixed site factor
    uplift: bool = False         # subtract the coseismic uplift G(0) (a bottom-pressure sensor rides the seafloor)
    te: dict | None = None       # the tide error (v2-oracle-0.6, DARTs): {t_end, p0 [6], q, rrms, A_D, A_S}

    def to_json(self) -> dict:
        return {"sid": self.sid, "kind": self.kind, "rkind": self.rkind, "row": self.row, "n": int(self.t.size),
                "n_finite": int(np.isfinite(self.e).sum()), "model": self.model, "scale_col": self.scale_col,
                "f_g": self.f_g, "uplift": self.uplift}


def unit_series(store, rkind: str, row: int, t: np.ndarray, origin: float, uplift: bool) -> np.ndarray:
    """[n_src, len(t)] float64: every unit source's modelled series at the receiver at times t (0 before the
    origin; minus its value at the origin when ``uplift``). Times must lie on the store's 60-s lattice."""
    G = store.G[rkind][:, row, :].astype(np.float64)
    dt = float(store.t_s[1] - store.t_s[0])
    k = (np.asarray(t, np.float64) - origin) / dt
    ki = np.rint(k).astype(np.int64)
    if np.any(np.abs(k - ki) > 1e-6):
        raise ValueError("stream times are not on the Green's-function sampling lattice")
    out = np.zeros((G.shape[0], ki.size))
    ok = (ki >= 0) & (ki < G.shape[1])
    if np.any(ki >= G.shape[1]):
        raise ValueError("stream times run past the Green's functions")
    out[:, ok] = G[:, ki[ok]]
    if uplift:
        out[:, ok] -= G[:, :1]
    return out


def innovation_terms(st: Stream, origin: float) -> dict:
    """The stream's one-step innovations that involve post-origin samples (with the tide error, those from t_end on:
    the samples after the tide fit's data, signal-free before the origin, inform the tide error): index k,
    availability time (the latest release of samples k-p..k), u_k (the filtered residual) and the filter."""
    p = int(st.model["p"])
    c = np.concatenate([[1.0], -np.asarray(st.model["phi"], np.float64)])
    y = st.e - float(st.model["mean"])
    n = y.size
    if n <= p:
        return {"k": np.zeros(0, np.int64), "avail": np.zeros(0), "u": np.zeros(0), "c": c, "p": p}
    k = np.arange(p, n)
    fin = np.ones(k.size, bool)
    u = np.zeros(k.size)
    av = np.full(k.size, -np.inf)
    for l in range(p + 1):
        yl = y[k - l]
        fin &= np.isfinite(yl)
        u += c[l] * np.where(np.isfinite(yl), yl, 0.0)
        av = np.maximum(av, st.release[k - l])
    t_from = origin if st.te is None else min(origin, float(st.te["t_end"]))
    keep = fin & (st.t[k] >= t_from) & np.isfinite(av)
    return {"k": k[keep], "avail": av[keep], "u": u[keep], "c": c, "p": p}


def station_loglik_increments(cat: Catalogue, store, streams: list[Stream], origin: float, times: np.ndarray,
                              chunk: int = CHUNK, out: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """D [n, T]: per scenario, the sum of the station log-likelihood terms that become available in the minute
    (times[j-1], times[j]] (the first column takes everything up to times[0]); their cumulative sum over j is the
    log likelihood of the station data visible at times[j], up to a scenario-independent constant. ``out`` (an
    [n, T] float64 array) is added to in place when given."""
    times = np.asarray(times, np.float64)
    T = times.size
    D = np.zeros((cat.n, T)) if out is None else out
    S = cat.slip_matrix()
    info = []
    for st in streams:
        it = innovation_terms(st, origin)
        k = it["k"]
        if k.size == 0:
            info.append({"sid": st.sid, "n_innov": 0, "n_active": 0})
            continue
        p, c = it["p"], it["c"]
        U = unit_series(store, st.rkind, st.row, st.t, origin, st.uplift)
        W = np.zeros((U.shape[0], k.size))
        for lag in range(p + 1):
            W += c[lag] * U[:, k - lag]
        m = np.searchsorted(times, it["avail"], side="left")
        active = np.any(W != 0.0, axis=0) & (m < T)
        info.append({"sid": st.sid, "n_innov": int(k.size), "n_active": int(active.sum())})
        if not active.any():
            continue
        order = np.argsort(m[active], kind="stable")
        W, u, m = W[:, active][:, order], it["u"][active][order], m[active][order]
        starts = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
        cols = m[starts]
        inv_s2 = 1.0 / float(st.model["sigma"]) ** 2
        for a in range(0, cat.n, chunk):
            b = min(cat.n, a + chunk)
            V = np.asarray(S[a:b] @ W)
            if st.scale_col is not None:
                V *= (st.f_g * np.exp(cat.eps[a:b, st.scale_col]))[:, None]
            inc = V * (u[None, :] - 0.5 * V)          # (u V - V^2 / 2), times 1 / sigma^2 below
            D[a:b, cols] += inv_s2 * np.add.reduceat(inc, starts, axis=1)
    return D, info


def station_key(st: Stream) -> str:
    """The station a stream belongs to: its two DART streams share one discrepancy."""
    return f"{st.rkind}:{st.sid.split(':', 1)[1]}"


def disc_sequence(sts: list[Stream], origin: float) -> dict | None:
    """One station's innovations for the discrepancy filter, in time order: lattice minutes of each innovation's
    samples (lags_k [n, p+1]), filter rows, innovation sd, u, and availability. A DART with event-mode samples uses
    its 1-min stream alone: its 15-min samples after the origin come in 6-hour batches and see the same signal and
    discrepancy as the 1-min samples, so the filter, which needs each station's data as a prefix in time, leaves them
    out (docs/v2/oracle.md). Availability is the running maximum over the sequence (an innovation counts once every
    earlier one of its station is in)."""
    if any(s.kind == "dart1" for s in sts):
        sts = [s for s in sts if s.kind == "dart1"]
    parts = []
    for st in sts:
        it = innovation_terms(st, origin)
        k = it["k"]
        if k.size == 0:
            continue
        p = it["p"]
        lt = np.stack([st.t[k - lag] for lag in range(p + 1)], axis=1)
        lk = np.rint((lt - origin) / 60.0).astype(np.int64)
        if np.any(np.abs(lt - origin - 60.0 * lk) > 1e-6):
            raise ValueError(f"{st.sid}: samples off the 60-s lattice")
        part = {"lags_k": lk, "coef": np.broadcast_to(it["c"], lk.shape), "sigma": np.full(k.size,
                float(st.model["sigma"])), "u": it["u"], "avail": it["avail"]}
        mx = st.model.get("mix")
        if mx is not None:              # (v2-oracle-0.8: each innovation's mixture weights, by its lead band)
            wp = np.log(np.maximum(np.asarray(mx["w_post"], np.float64), 1e-300))
            band = np.clip(np.searchsorted(np.asarray(mx["bands_min"], np.float64), lk[:, 0], side="right") - 1,
                           0, wp.shape[0] - 1)
            part["mix_logw"] = wp[band]
            part["mix_lam"] = np.asarray(mx["lam"], np.float64)
        parts.append(part)
    if not parts:
        return None
    if len({q["lags_k"].shape[1] for q in parts}) != 1:
        raise ValueError("streams of one station with different AR orders")
    if len({"mix_lam" in q for q in parts}) != 1:
        raise ValueError("streams of one station with and without the noise mixture")
    lam = parts[0].pop("mix_lam", None)
    for q in parts[1:]:
        q.pop("mix_lam", None)
    seq = {key: np.concatenate([q[key] for q in parts]) for key in parts[0]}
    order = np.argsort(seq["lags_k"][:, 0], kind="stable")
    seq = {key: v[order] for key, v in seq.items()}
    seq["avail"] = np.maximum.accumulate(seq["avail"])
    if lam is not None:
        seq["mix_lam"] = lam
    te = [s.te for s in sts if s.te is not None]
    if te:                       # (v2-oracle-0.6: a DART's streams share its tide error)
        seq["te"] = dict(te[0], k_end=round((float(te[0]["t_end"]) - origin) / 60.0))
    return seq


def station_loglik_disc(cat: Catalogue, store, streams: list[Stream], origin: float, times: np.ndarray, disc: dict,
                        chunk: int = CHUNK, out: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """As ``station_loglik_increments``, with each station's discrepancy (``discrepancy.py``: shift, amplitude and
    timing coefficients) integrated out exactly per scenario by the Kalman filter."""
    times = np.asarray(times, np.float64)
    T = times.size
    D = np.zeros((cat.n, T)) if out is None else out
    S = cat.slip_matrix()
    groups: dict[str, list[Stream]] = {}
    for st in streams:
        groups.setdefault(station_key(st), []).append(st)
    info = []
    for key in sorted(groups):
        sts = groups[key]
        seq = disc_sequence(sts, origin)
        st0 = sts[0]
        if seq is None:
            info.append({"station": key, "n_innov": 0, "n_used": 0})
            continue
        m = np.searchsorted(times, seq["avail"], side="left")
        n_use = int(np.searchsorted(m, T, side="left"))          # m is non-decreasing
        info.append({"station": key, "n_innov": int(m.size), "n_used": n_use,
                     "streams": [s.sid for s in sts if s.kind != "dart15" or not any(q.kind == "dart1" for q in sts)]})
        if n_use == 0:
            continue
        m = m[:n_use]
        starts = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
        cols = m[starts]
        cls = "dart" if st0.rkind == "dart" else "gauge"
        p = disc[cls]
        U = store.G[st0.rkind][:, st0.row, :].astype(np.float64)
        if st0.uplift:
            U = U - U[:, :1]
        # a row whose series is still 0 at every minute these innovations can touch (shifts, the derivative's
        # neighbours, the residual's envelope) has V = 0 and h = 0 in all of them: its increments are exactly 0
        reach = int(seq["lags_k"][:n_use].max()) - (round(p.mu_tau) - p.tau_cap) + max(1, Dz.ENV_HALF) + 1
        act = np.flatnonzero(row_first(cat, unit_first(U)) <= reach)
        info[-1]["n_rows_active"] = int(act.size)
        for a in range(0, act.size, chunk):
            r = act[a:a + chunk]
            X = np.asarray(S[r] @ U)
            Tarr = Dz.arrival_index(X)
            if st0.scale_col is not None:
                X *= (st0.f_g * np.exp(cat.eps[r, st0.scale_col]))[:, None]
            elif st0.f_g != 1.0:
                X *= st0.f_g
            inc = Dz.station_loglik(X, Tarr, p, seq["lags_k"][:n_use], seq["coef"][:n_use],
                                    seq["u"][:n_use], seq["sigma"][:n_use])
            D[r[:, None], cols[None, :]] += np.add.reduceat(inc, starts, axis=1)
    return D, info


def unit_first(U: np.ndarray) -> np.ndarray:
    """[n_src]: each unit source's first lattice minute with a non-zero series (U [n_src, K]); K if none."""
    nz = U != 0.0
    return np.where(nz.any(axis=1), np.argmax(nz, axis=1), U.shape[1]).astype(np.int64)


def row_first(cat: Catalogue, uf: np.ndarray) -> np.ndarray:
    """[n]: each row's first minute with a non-zero series, the earliest of its unit sources' (``unit_first``)."""
    out = np.full(cat.n, np.iinfo(np.int64).max, np.int64)
    ne = np.flatnonzero(np.diff(cat.indptr) > 0)
    if ne.size:
        out[ne] = np.minimum.reduceat(uf[cat.units], cat.indptr[ne])
    return out


def zone_gauge_loglik(cat: Catalogue, zs, rows: np.ndarray, streams: list[Stream], origin: float, times: np.ndarray,
                      chunk: int = 4 * CHUNK, out: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """Station terms of the zone gauges of a catalogue whose rows carry their own zone discrepancy (``zonedisc``):
    the AR likelihood of each row's own perturbed series (``zs``, a ``zonedisc.ZoneSeries``), with nothing left to
    integrate. ``rows`` [cat.n]: the positions of cat's rows in the catalogue ``zs`` belongs to. As
    ``station_loglik_increments`` otherwise (increments per minute of ``times``, added to ``out`` when given)."""
    times = np.asarray(times, np.float64)
    T = times.size
    D = np.zeros((cat.n, T)) if out is None else out
    rows = np.asarray(rows, np.int64)
    sidx = {sid: i for i, sid in enumerate(zs.stations)}
    info = []
    for st in streams:
        si = sidx[st.sid.split(":", 1)[1]]
        it = innovation_terms(st, origin)
        k = it["k"]
        m = np.searchsorted(times, it["avail"], side="left")
        use = m < T
        info.append({"sid": st.sid, "n_innov": int(k.size), "n_used": int(use.sum()), "zone_disc": True})
        if not use.any():
            continue
        p, c = it["p"], it["c"]
        lt = np.stack([st.t[k - lag] for lag in range(p + 1)], axis=1)[use]
        lk = np.rint((lt - origin) / 60.0).astype(np.int64)
        if np.any(np.abs(lt - origin - 60.0 * lk) > 1e-6):
            raise ValueError(f"{st.sid}: samples off the 60-s lattice")
        u, m = it["u"][use], m[use]
        order = np.argsort(m, kind="stable")
        lk, u, m = lk[order], u[order], m[order]
        starts = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
        cols = m[starts]
        kmax = int(lk.max())
        if kmax >= zs.series_min:
            raise ValueError(f"{st.sid}: samples past the zone series kept ({zs.series_min} min)")
        idx = np.where(lk >= 0, lk + 1, 0)          # column 0 of the padded series is the 0 before the origin
        act = np.flatnonzero(zs.first[rows, si] <= kmax)
        info[-1]["n_rows_active"] = int(act.size)
        inv_s2 = 1.0 / float(st.model["sigma"]) ** 2
        for a in range(0, act.size, chunk):
            r = act[a:a + chunk]
            X = np.zeros((r.size, kmax + 2))
            X[:, 1:] = zs.series[rows[r], si, :kmax + 1]
            if st.scale_col is not None:
                X *= (st.f_g * np.exp(cat.eps[r, st.scale_col]))[:, None]
            elif st.f_g != 1.0:
                X *= st.f_g
            V = np.zeros((r.size, lk.shape[0]))
            for lag in range(p + 1):
                V += c[lag] * X[:, idx[:, lag]]
            inc = V * (u[None, :] - 0.5 * V)
            D[r[:, None], cols[None, :]] += inv_s2 * np.add.reduceat(inc, starts, axis=1)
    return D, info


# ======================================================================== streams from an event directory

def fit_noise(x: np.ndarray, kind: str, mix: dict | None = None) -> dict:
    """AR(p) by ``realday.fit_ar``; the innovation sd is floored at SIGMA_FLOOR_M[kind] (``sigma_fit`` keeps the
    fitted value). ``mix`` (v2-oracle-0.8, gauges: ``gauge_mix_of``): the AR fitted with scale-mixture innovations
    (``realday.fit_ar_mix`` with the in-sample weights), sigma the core sd; the record's class from the fraction f5 of
    its in-sample innovations beyond MIX_CLASS_Z sigma (``classes_f5``: each class's lower edge), and that class's
    post-origin weights per lead band kept in the model."""
    if mix is None:
        m = R.fit_ar(np.asarray(x, np.float64), AR_ORDER)
    else:
        m = R.fit_ar_mix(np.asarray(x, np.float64), AR_ORDER, mix["lam"], mix["w_pre"])
    sig = float(m["sigma"])
    m["sigma_fit"] = sig if math.isfinite(sig) else None
    m["sigma"] = max(sig, SIGMA_FLOOR_M[kind]) if math.isfinite(sig) else SIGMA_FLOOR_M[kind]
    if mix is not None:
        r = R.innovations(np.asarray(x, np.float64), m)
        r = r[np.isfinite(r)]
        f5 = float(np.mean(np.abs(r) > MIX_CLASS_Z * m["sigma"])) if r.size else 0.0
        c = int(np.clip(np.searchsorted(np.asarray(mix["classes_f5"], np.float64), f5, side="right") - 1, 0,
                        len(mix["classes_f5"]) - 1))
        m["mix"] = {"lam": list(mix["lam"]), "w_post": [list(w) for w in mix["w_post"][c]],
                    "bands_min": list(mix["bands_min"]), "class": c, "f5": f5}
    return m


def gauge_stream(g, origin: float, horizon: float, row: int, scale_col: int | None, f_g: float,
                 mix: dict | None = None) -> Stream | None:
    """A gauge (``tsunamisim_core.data.Gauge``) as a stream: residual raw - tide_agent; AR fitted on the 24 h before
    the origin; samples from origin - p steps to the horizon; a sample is visible from t + latency. ``mix``: the
    gauge's noise mixture (v2-oracle-0.8; ``fit_noise``)."""
    t = g.t
    e = g.raw - g.tide
    fit = (t >= origin - GAUGE_FIT_S) & (t < origin)
    if np.isfinite(e[fit]).sum() < 5 * AR_ORDER + 5:
        return None
    model = fit_noise(e[fit], "gauge", mix)
    use = (t >= origin - AR_ORDER * g.dt - 1e-6) & (t <= horizon)
    return Stream(sid=f"gauge:{g.gauge_id}", kind="gauge", rkind="gauge", row=row, t=t[use], e=e[use],
                  release=(t + g.latency_s)[use], model=model, scale_col=scale_col, f_g=float(f_g))


def dart_tide(d, origin: float, known_at: float):
    """The oracle's DART tide: V1's DART tide fit (``tsunamisim_core.dart.tide_fit``) on the samples before the
    origin that are visible at ``known_at`` (the page), fixed for the episode."""
    from tsunamisim_core import dart as D1

    sel = (d.t < origin) & (d.release <= known_at) & np.isfinite(d.height)
    predict, method = D1.tide_fit(d.t[sel], d.height[sel], d.mode[sel])
    return predict, method


def _grid_series(t0: float, step: float, n: int, ts: np.ndarray, vs: np.ndarray, rel: np.ndarray):
    grid = t0 + step * np.arange(n)
    e = np.full(n, np.nan)
    r = np.full(n, np.inf)
    k = np.rint((ts - t0) / step).astype(np.int64)
    ok = (k >= 0) & (k < n) & (np.abs(ts - (t0 + step * k)) < 1.0)
    e[k[ok]] = vs[ok]
    r[k[ok]] = rel[ok]
    return grid, e, r


def dart_tide_error(grid: np.ndarray, e: np.ndarray, pre: np.ndarray, predict, params: dict) -> dict | None:
    """The tide error's start (v2-oracle-0.6) from the 15-min samples the tide was fitted on (``pre``, finite):
    t_end is one 15-min step after the last of them (as in the gate, whose fit window ends one step before t_end);
    rrms is their residual's rms about its mean; A_D, A_S the tide prediction's band amplitudes over them
    (``realday.tide_band_amplitudes``); p0 and q by ``realday.te_prior``."""
    ok = pre & np.isfinite(e)
    if not ok.any():
        return None
    f = e[ok]
    rrms = float(np.sqrt(np.mean((f - f.mean()) ** 2)))
    tg = grid[ok]
    A_D, A_S = R.tide_band_amplitudes((tg - tg[-1]) / 3600.0, predict(tg))
    p0, q = R.te_prior(params, A_D, A_S, rrms)
    return {"t_end": float(tg[-1]) + 900.0, "p0": [float(x) for x in p0[0]], "q": float(q[0]), "rrms": rrms,
            "A_D": float(A_D), "A_S": float(A_S)}


def fit_noise_bic(x: np.ndarray, kind: str) -> dict:
    """AR(p) by BIC (``realday.fit_ar_bic``, exact with gaps; v2-oracle-0.6 at DART 15-min samples, as the tide-error
    gate used it), the innovation sd floored as in ``fit_noise``."""
    m = dict(R.fit_ar_bic(np.asarray(x, np.float64)))
    m.pop("bic_by_p", None)
    sig = float(m["sigma"])
    m["sigma_fit"] = sig if math.isfinite(sig) else None
    m["sigma"] = max(sig, SIGMA_FLOOR_M[kind]) if math.isfinite(sig) else SIGMA_FLOOR_M[kind]
    return m


def dart_streams(d, origin: float, t_page: float, horizon: float, row: int, noise_model: dict,
                 te: dict | None = None) -> list[Stream]:
    """A DART (``tsunamisim_core.data.Dart``) as two streams: standard 15-min samples and whole-minute event-mode
    samples (the emulator's 15-s values between whole minutes are linear interpolations of the whole-minute noise
    and signal, so they carry no information about the scenario that the whole-minute samples do not). Residuals
    against ``dart_tide``. The 15-min AR model is fitted on the 3 days before the origin; the 1-min one on the
    DART emulator's 1-min background (``dartsim.background_level`` of the visible pre-origin 15-min samples plus
    the station's AR noise, written to 1 mm) over the day before the origin.

    The event-mode residuals are re-levelled: their median over the last DART1_LEVEL_N back-filled samples before
    the origin is set to the AR model's mean. The tide is fitted on the 15-min samples visible at the page, which
    can end hours before the origin (6-h batches), so its extrapolation is off by about 1.4 cm at the origin
    (median over the catconv season; 4 cm at the 90th percentile), against a 1-min innovation sd near 1 mm. The
    back-filled samples are released with the first event-mode samples (trigger + latency) and carry no signal, so
    this is causal. ``model["level_m"]`` records the shift.

    ``te`` (the tide-error parameters, v2-oracle-0.6): the 15-min AR is fitted by BIC, both streams carry the
    station's tide error (``dart_tide_error``), and the event-mode residuals are not re-levelled: their back-filled
    samples before the origin are innovations of the tide error instead."""
    from . import dartsim

    predict, _method = dart_tide(d, origin, t_page)
    out = []
    te_st = None
    fin = np.isfinite(d.height)
    m15 = fin & (d.mode == 15.0)
    if m15.any():
        t0 = math.floor((origin - DART15_FIT_S) / 900.0) * 900.0
        n = math.floor((horizon - t0) / 900.0) + 1
        grid, h, rel = _grid_series(t0, 900.0, n, d.t[m15], d.height[m15], d.release[m15])
        e = h - predict(grid)
        pre = (grid < origin) & (rel <= t_page)
        if np.isfinite(e[pre]).sum() >= 5 * AR_ORDER + 5:
            if te is None:
                model = fit_noise(np.where(pre, e, np.nan), "dart15")
            else:
                model = fit_noise_bic(np.where(pre, e, np.nan), "dart15")
                te_st = dart_tide_error(grid, e, pre, predict, te)
                model["te"] = te_st
            out.append(Stream(sid=f"dart15:{d.station}", kind="dart15", rkind="dart", row=row, t=grid, e=e,
                              release=rel, model=model, uplift=True, te=te_st))
    mev = fin & (d.mode < 15.0) & (np.abs(np.mod(d.t, 60.0)) < 1e-6) & (d.t <= horizon)
    if mev.any():
        bg_sel = m15 & (d.t < origin) & (d.release <= t_page)
        base = dartsim.background_level(list(zip(d.t[bg_sel].tolist(), d.height[bg_sel].tolist(), strict=True)))
        tf = origin - DART1_FIT_S + 60.0 * np.arange(int(DART1_FIT_S / 60.0))
        rng = np.random.Generator(np.random.PCG64(_seed_of("dart1-noise", d.station)))
        x = np.round(base(tf) + R.simulate_ar(tf.size, noise_model, rng), 3) - predict(tf)
        if np.isfinite(x).sum() >= 5 * AR_ORDER + 5:
            model = fit_noise(x, "dart1")
            te = d.t[mev]
            t0 = float(te.min()) - 60.0 * AR_ORDER
            n = round((float(te.max()) - t0) / 60.0) + 1
            grid, h, rel = _grid_series(t0, 60.0, n, te, d.height[mev], d.release[mev])
            e1 = h - predict(grid)
            pre = np.flatnonzero((grid < origin) & np.isfinite(e1))[-DART1_LEVEL_N:]
            level = float(np.median(e1[pre])) - float(model["mean"]) if pre.size >= DART1_LEVEL_N else 0.0
            if te_st is not None:
                level = 0.0
                model["te"] = te_st
            model["level_m"] = level
            out.append(Stream(sid=f"dart1:{d.station}", kind="dart1", rkind="dart", row=row, t=grid,
                              e=e1 - level, release=rel, model=model, uplift=True, te=te_st))
    return out


def _seed_of(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "little")


def receiver_rows(store, receivers: list[dict]) -> dict:
    """Maps for ``streams_from_event``: gauge id -> gauge row, and the receiver list (for the nearest DART cell)."""
    return {"gauge": {gid: k for k, gid in enumerate(store.ids["gauge"])},
            "dart_ids": {rid: k for k, rid in enumerate(store.ids["dart"])}, "receivers": receivers}


MAX_DART_OFFSET_KM = 50.0     # a DART is used only with a receiver within this distance of its real-day position


def dart_receiver(rmap: dict, station: str, lat: float, lon: float) -> int | None:
    """The store row of the receiver of ``station`` nearest to (lat, lon) (``greens.nearest_receiver``), or None if
    the station has none within MAX_DART_OFFSET_KM. The episode generator uses the same rule, so a DART is in an
    episode exactly when the oracle can model it."""
    from . import faults, greens

    rec = greens.nearest_receiver(rmap["receivers"], station, lat, lon)
    if rec is None or float(faults.gc_km(lat, lon, rec["lat"], rec["lon"])) > MAX_DART_OFFSET_KM:
        return None
    return rmap["dart_ids"].get(rec["id"])


def visible_rows(rows: list[dict], withheld=("pt",)) -> list[dict]:
    """The ComCat rows V1's session can ever show (``Session.__init__``: not withheld, not release_suspect, not
    PTWC's own)."""
    return [r for r in rows if not r.get("withheld") and not r.get("release_suspect")
            and r.get("source") not in set(withheld)]


def streams_from_event(ed, origin: float, t_page: float, horizon: float, rmap: dict, site_table: dict | None,
                       gauge_cols: dict[str, int], dart_noise: dict, dart_te: dict | None = None,
                       gauge_mix: dict | None = None) -> list[Stream]:
    """Every station stream of an event directory (``tsunamisim_core.data.EventData``): only agent-visible data and
    published models enter. Stations without a receiver, or without a usable pre-origin noise window, are left out
    (``streams_report`` lists them). ``dart_te``: the DART tide-error parameters (v2-oracle-0.6; ``dart_streams``).
    ``gauge_mix``: the gauge noise mixture (v2-oracle-0.8; ``gauge_mix_params``)."""
    from . import prior

    out = []
    for gid in sorted(ed.gauges):
        row = rmap["gauge"].get(gid)
        if row is None:
            continue
        st = gauge_stream(ed.gauges[gid], origin, horizon, row, gauge_cols.get(gid),
                          prior.site_factor(site_table, gid), gauge_mix_of(gauge_mix, gid))
        if st is not None:
            out.append(st)
    for name in sorted(ed.darts):
        d = ed.darts[name]
        row = dart_receiver(rmap, name, d.lat, d.lon)
        if row is None:
            continue
        nm = dart_noise.get("stations", {}).get(name) or dart_noise["pooled"]
        out.extend(dart_streams(d, origin, t_page, horizon, row, nm, dart_te))
    return out


# ======================================================================== posterior and tables

def posterior(loglik: np.ndarray, inplace: bool = False) -> np.ndarray:
    """Column-wise normalised weights exp(LL - max) / sum (float64); ``inplace`` reuses the array."""
    w = loglik if inplace else loglik.copy()
    w -= w.max(axis=0, keepdims=True)
    np.exp(w, out=w)
    w /= w.sum(axis=0, keepdims=True)
    return w


def tables(cat: Catalogue, W: np.ndarray, t_rel: np.ndarray, horizon_rel: float, chunk: int = CHUNK,
           t_all: np.ndarray | None = None) -> dict:
    """The six tables [Z, 3, T] (float64) from posterior weights W [n, T] at scored minutes t_rel (s after the
    origin; the episode grid), plus ess [T] and, for importance-sampling use, the delta-method standard error of p
    (``p_se``, the self-normalised estimate with the catalogue as the proposal). Rows are taken ``chunk`` at a time
    (memory). ``t_all``: the whole episode grid when t_rel is a part of it (N_post counts its minutes)."""
    t_rel = np.asarray(t_rel, np.float64)
    t_all = t_rel if t_all is None else np.asarray(t_all, np.float64)
    T = t_rel.size
    Z = len(cat.zone_ids)
    out = {k: np.zeros((Z, 3, T)) for k in TABLE_KEYS}
    sr = np.zeros((Z, 3, T))
    w2sum = np.zeros(T)
    for a in range(0, cat.n, chunk):
        w2sum += np.einsum("it,it->t", W[a:a + chunk], W[a:a + chunk])
    out["ess"] = 1.0 / w2sum
    for z in range(Z):
        obs = cat.observed[:, z]
        for k in range(3):
            reached = cat.Y[:, z, k] >= THETA[k]
            scored = obs & (~cat.censored[:, z] | reached)
            idx_sc = np.flatnonzero(scored)
            p_sc = np.zeros(T)
            for a in range(0, idx_sc.size, chunk):
                p_sc += W[idx_sc[a:a + chunk]].sum(axis=0)
            R_ = np.flatnonzero(scored & reached)
            ok_sum = np.zeros(T)
            for a in range(0, R_.size, chunk):
                r = R_[a:a + chunk]
                w = W[r]
                tz = cat.T_z[r, z][:, None]
                te = cat.T_end[r, z, k]
                te = np.where(np.isnan(te), horizon_rel, te)[:, None]
                lead = (tz - t_rel[None, :]) / 60.0
                li = np.rint(lead)
                if np.any(np.abs(lead - li) > 1e-6):
                    raise ValueError(f"zone {cat.zone_ids[z]}: T_z off the minute lattice of the episode grid")
                for key, (lo, hi) in zip(("a1", "a2", "a3"), LEAD_BINS_MIN, strict=True):
                    out[key][z, k] += np.einsum("it,it->t", w, (li >= lo) & (li <= hi))
                post = (t_rel[None, :] >= tz) & (t_rel[None, :] <= te)
                npost = np.maximum(np.searchsorted(t_all, te[:, 0], side="right")
                                   - np.searchsorted(t_all, tz[:, 0], side="left"), 1)
                out["apost"][z, k] += np.einsum("it,it->t", w / npost[:, None], post)
                ok_sum += np.einsum("it,it->t", w, t_rel[None, :] <= te)
                out["p"][z, k] += w.sum(axis=0)
                sr[z, k] += np.einsum("it,it->t", w, w)
            out["b"][z, k] = p_sc - ok_sum
    p = out["p"]
    out["p_se"] = np.sqrt(np.maximum((1.0 - 2.0 * p) * sr + p * p * w2sum[None, None, :], 0.0))
    out["b"] = np.maximum(out["b"], 0.0)
    return out


# ======================================================================== one episode

@dataclass
class OracleResult:
    tables: dict                 # TABLE_KEYS -> [Z, 3, T] float32, plus p_se [Z, 3, T] float32, ess [T] float64
    t_grid: np.ndarray           # scored minutes (epoch s)
    origin: float
    horizon: float
    zone_ids: list[str]
    meta: dict

    def ec(self, w: Weights) -> np.ndarray:
        return expected_cost(self.tables, w)


def episode_grid(origin: float, t_start: float, horizon: float) -> np.ndarray:
    return scoring.minute_grid(t_start, horizon)


STAGES_MIN = (15, 30, 60, 120, 240, 480, 960)     # staged enumeration (``prune_nats`` finite): stage ends, min


def split_streams(cat: Catalogue, streams: list[Stream], zone_rows: bool = True) -> tuple[list[Stream], list[Stream]]:
    """The zone gauge streams of a catalogue whose rows carry their own zone discrepancy (``zonedisc``), and the
    rest. Without one, or with ``zone_rows`` False (a diagnostic: zone gauges read like every other station, their
    discrepancy integrated as if it were not the row's), every stream is in the rest."""
    zd = cat.meta.get("zone_disc")
    if not zd or not zone_rows:
        return [], list(streams)
    zs = {sid for sid in zd["stations"] if not sid.startswith("zone:")}
    zone = [st for st in streams if st.kind == "gauge" and st.sid.split(":", 1)[1] in zs]
    return zone, [st for st in streams if not (st.kind == "gauge" and st.sid.split(":", 1)[1] in zs)]


def episode_loglik(cat: Catalogue, store, zone_st: list[Stream], other: list[Stream], origin: float,
                   times: np.ndarray, comcat_rows: list[dict], ms_params: dict, rows: np.ndarray | None = None,
                   disc: dict | None = None, zs=None, layer: dict | None = None,
                   chunk: int = CHUNK) -> tuple[np.ndarray, list[dict], Catalogue]:
    """L [n_rows, T]: each row's log likelihood (up to a row-free constant) of everything visible at each time, for
    the catalogue rows at positions ``rows`` (all when None), and the catalogue of those rows."""
    sub = cat if rows is None else cat.subset(rows)
    times = np.asarray(times, np.float64)
    D = np.zeros((sub.n, times.size))
    if Dz.params_on(disc):
        _, info = station_loglik_disc(sub, store, other, origin, times, disc, chunk=chunk, out=D)
    else:
        _, info = station_loglik_increments(sub, store, other, origin, times, chunk=chunk, out=D)
    if zone_st:
        if zs is None:
            raise ValueError("the catalogue's rows carry their own zone discrepancy: pass its zone series")
        _, zi = zone_gauge_loglik(sub, zs, np.arange(cat.n) if rows is None else np.asarray(rows, np.int64),
                                  zone_st, origin, times, out=D)
        info = info + zi
    np.cumsum(D, axis=1, out=D)
    D += comcat_loglik(comcat_rows, sub, ms_params, origin, times, layer=layer)
    return D, info, sub


def run_episode_nested(cat: Catalogue, store, ed, rows: list[dict], ms_params: dict, rmap: dict,
                       site_table: dict | None, gauge_cols: dict[str, int], dart_noise: dict, t_start: float,
                       horizon: float, sizes=None, prune_nats: float = math.inf, stages_min=STAGES_MIN,
                       chunk: int = CHUNK, layer: dict | None = None, disc: dict | None = None,
                       zs=None, zone_rows: bool = True) -> tuple[dict[int, OracleResult], list[dict]]:
    """The oracles of one episode over the first N rows of the catalogue for every N in ``sizes`` (all rows when
    None), from one pass: a row's likelihood does not depend on N.

    With ``prune_nats`` = inf (the default) this is exact enumeration over every row at every minute. With a finite
    value it is staged: the likelihood is computed from the origin to the end of each stage (``stages_min``, then the
    horizon) for the rows still in, and a row leaves an oracle at a stage's end once its log posterior is
    ``prune_nats`` below that oracle's best row (its weight then is below exp(-prune_nats) of the best's, and it
    would have to gain as much on the best row to matter again). ``zone_rows``: see ``split_streams``. Returns
    {N: OracleResult} and a log per stage."""
    import time

    origin = float(ed.origin)
    grid = episode_grid(origin, t_start, horizon)
    T = grid.size
    t_rel = grid - origin
    sizes = sorted({int(n) for n in (sizes or [cat.n])})
    if sizes[0] < 1 or sizes[-1] > cat.n:
        raise ValueError(f"sizes {sizes} outside 1..{cat.n}")
    streams = streams_from_event(ed, origin, t_start, horizon, rmap, site_table, gauge_cols, dart_noise)
    zone_st, other = split_streams(cat, streams, zone_rows)
    disc_on = Dz.params_on(disc)
    vis = visible_rows(rows)
    if math.isfinite(prune_nats):
        bounds = sorted({int(np.searchsorted(grid, origin + 60.0 * mn, side="right")) for mn in stages_min} | {T})
        bounds = [b for b in bounds if b > 0]
    else:
        bounds = [T]
    Z = len(cat.zone_ids)
    alive = {n: np.arange(n) for n in sizes}
    acc = {n: {k: np.zeros((Z, 3, T)) for k in (*TABLE_KEYS, "p_se")} for n in sizes}
    ess = {n: np.zeros(T) for n in sizes}
    log, info, c0 = [], [], 0
    for cb in bounds:
        t0 = time.perf_counter()
        U = alive[sizes[0]]
        for n in sizes[1:]:
            U = np.union1d(U, alive[n])
        full = U.size == cat.n
        L, info, sub = episode_loglik(cat, store, zone_st, other, origin, grid[:cb], vis, ms_params,
                                      rows=None if full else U, disc=disc, zs=zs, layer=layer, chunk=chunk)
        t_ll = time.perf_counter() - t0
        for n in sizes:
            r = alive[n]
            whole = r.size == sub.n
            Ln = L if whole else L[np.searchsorted(U, r)]
            single = whole and len(sizes) == 1 and c0 == 0 and cb == T
            W = posterior(Ln, inplace=True) if single else posterior(Ln[:, c0:cb])
            tb = tables(sub if whole else cat.subset(r), W, t_rel[c0:cb], horizon - origin, chunk=chunk, t_all=t_rel)
            for k in acc[n]:
                acc[n][k][:, :, c0:cb] = tb[k]
            ess[n][c0:cb] = tb["ess"]
            if cb < T:
                last = Ln[:, cb - 1]
                alive[n] = r[last >= last.max() - prune_nats]
        log.append({"t_end_min": round(float(t_rel[cb - 1]) / 60.0, 3), "rows": int(U.size),
                    "kept": {str(n): int(alive[n].size) for n in sizes}, "loglik_s": round(t_ll, 3),
                    "s": round(time.perf_counter() - t0, 3)})
        c0 = cb
        del L
    zd = cat.meta.get("zone_disc")
    out = {}
    for n in sizes:
        tb = {k: acc[n][k].astype(np.float32) for k in (*TABLE_KEYS, "p_se")}
        tb["ess"] = ess[n]
        meta = {"oracle_version": ORACLE_VERSION, "catalogue": cat.tag, "catalogue_n": n,
                "catalogue_digest": cat.digest(), "n_streams": len(streams), "streams": [s.to_json() for s in streams],
                "stream_terms": info, "n_comcat_rows": len(rows),
                "final_error_layer": ({k: float(layer[k]) for k in MS.FINAL_KEYS} if MS.layer_on(layer) else None),
                "discrepancy": disc["version"] if disc_on else None,
                "zone_disc": zd["version"] if zd else None,
                "tables": ("catalogue-outcomes" if disc_on and not zd else "exact" if zone_rows or not zd
                           else "diagnostic: zone gauges integrated"),
                "prune_nats": prune_nats if math.isfinite(prune_nats) else None,
                "stages": log if math.isfinite(prune_nats) else None}
        if n < cat.n:
            meta["catalogue_rows"] = f"first {n} of {cat.n}"
        out[n] = OracleResult(tables=tb, t_grid=grid, origin=origin, horizon=horizon, zone_ids=list(cat.zone_ids),
                              meta=meta)
    return out, log


def run_episode(cat: Catalogue, store, ed, rows: list[dict], ms_params: dict, rmap: dict, site_table: dict | None,
                gauge_cols: dict[str, int], dart_noise: dict, t_start: float, horizon: float,
                chunk: int = CHUNK, layer: dict | None = None, disc: dict | None = None, zs=None,
                prune_nats: float = math.inf) -> OracleResult:
    """The oracle of one episode from its event directory (``ed``: V1 ``EventData``) and the visible ComCat rows.
    ``layer``: the final-solution error layer the episode's stream was drawn with (decision 15), or None. ``disc``:
    the station discrepancy (``discrepancy.load_params``) the episode was drawn with, or None. With it, the station
    likelihood integrates the discrepancy exactly. If the catalogue's rows carry their own zone discrepancy
    (``zonedisc``; ``zs`` its zone series), the zone gauges are read with each row's own series and the tables are
    exact; otherwise the tables use outcomes with no zone discrepancy and are diagnostics (meta "tables":
    "catalogue-outcomes"), and ``refine.run_episode`` makes the oracle's tables. ``prune_nats``: see
    ``run_episode_nested``."""
    res, _ = run_episode_nested(cat, store, ed, rows, ms_params, rmap, site_table, gauge_cols, dart_noise, t_start,
                                horizon, sizes=[cat.n], prune_nats=prune_nats, chunk=chunk, layer=layer, disc=disc,
                                zs=zs)
    return res[cat.n]


def write_result(path: str | Path, res: OracleResult) -> Path:
    from .hindcast import _write_npz

    arrays = {k: res.tables[k] for k in (*TABLE_KEYS, "p_se", "ess")}
    arrays["t_grid"] = np.asarray(res.t_grid, np.float64)
    arrays["origin_horizon"] = np.array([res.origin, res.horizon], np.float64)
    arrays["zone_ids"] = np.array(res.zone_ids)
    arrays["meta_json"] = np.frombuffer(json.dumps(res.meta, sort_keys=True, default=_json_default).encode(),
                                        dtype=np.uint8)
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    _write_npz(tmp, arrays)
    tmp.replace(p)
    return p


def read_result(path: str | Path) -> OracleResult:
    from .hindcast import read_npz

    a = read_npz(path)
    tb = {k: a[k] for k in (*TABLE_KEYS, "p_se", "ess")}
    oh = a["origin_horizon"]
    return OracleResult(tables=tb, t_grid=a["t_grid"], origin=float(oh[0]), horizon=float(oh[1]),
                        zone_ids=[str(x) for x in a["zone_ids"]], meta=json.loads(bytes(a["meta_json"]).decode()))


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


# ======================================================================== simulation-based calibration

SBC_CHECK_MIN = (5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 720)
SBC_TOL = 0.03
SBC_MIN_N = 200


def truth_hits(truth: dict | None, zone_ids: list[str], horizon: float) -> np.ndarray:
    """[Z, 3] bool: the zone is scored at the threshold and the truth reached it (V1's ``scoring.truth_arrays``)."""
    ta = scoring.truth_arrays(zone_ids, truth, horizon)
    return ta["scored"] & ta["reached"]


def sbc_pairs(res: OracleResult, hits: np.ndarray, check_min=SBC_CHECK_MIN) -> tuple[np.ndarray, np.ndarray]:
    """(p, y) pairs for the reliability diagram at the check minutes after the origin that the grid holds."""
    t_after = (res.t_grid - res.origin) / 60.0
    cols = [int(np.argmin(np.abs(t_after - m))) for m in check_min if t_after[0] - 1e-9 <= m <= t_after[-1] + 1e-9]
    p = res.tables["p"][:, :, cols].astype(np.float64)
    y = np.broadcast_to(hits[:, :, None], p.shape)
    return p.ravel(), y.ravel().astype(np.float64)


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 10, tol: float = SBC_TOL, min_n: int = SBC_MIN_N) -> dict:
    """Reliability per decile of p: mean p, observed frequency, their gap, n and the binomial standard error. The
    gate: every decile with at least ``min_n`` pairs has |gap| <= tol (pairs from one episode are correlated, so the
    binomial error understates the sampling error)."""
    p = np.asarray(p, np.float64)
    y = np.asarray(y, np.float64)
    b = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    rows = []
    ok = True
    for k in range(n_bins):
        m = b == k
        n = int(m.sum())
        if n == 0:
            rows.append({"bin": [k / n_bins, (k + 1) / n_bins], "n": 0})
            continue
        mp, fy = float(p[m].mean()), float(y[m].mean())
        se = math.sqrt(max(mp * (1 - mp), 1e-12) / n)
        judged = n >= min_n
        within = abs(fy - mp) <= tol
        ok &= within or not judged
        rows.append({"bin": [k / n_bins, (k + 1) / n_bins], "n": n, "mean_p": round(mp, 5), "freq": round(fy, 5),
                     "gap": round(fy - mp, 5), "binomial_se": round(se, 5), "judged": judged, "within_tol": within})
    return {"tol": tol, "min_n": min_n, "n_pairs": int(p.size), "bins": rows, "pass": bool(ok)}
