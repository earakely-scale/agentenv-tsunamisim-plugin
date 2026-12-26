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

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from tsunamisim_core import scoring
from tsunamisim_core.data import iso_to_epoch  # noqa: F401 - re-exported (refine.py uses O.iso_to_epoch)

from . import discrepancy as Dz
from . import magstream as MS
from . import realday as R

ORACLE_VERSION = "v2-oracle-0.8-plain"   # the plain oracle (0.3) with round 2's DART transient rows (Gaussian gauges)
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
    classes_f5 [C], and per gauge (``gauges``, else ``pooled``) w_post [C, B, K]; the file's version and sha256.
    A noise-fix candidate's file (docs/v2/oracle.md, "The gauge noise fix") also carries ``ar`` (the AR order rule,
    ``gauge_ar_order``) and ``te`` (the gauge tide-error parameters, ``gauge_tide_error``); 0.8's has neither."""
    raw = Path(path or GAUGE_MIX_PATH).read_bytes()
    d = json.loads(raw)
    out = {"version": d["version"], "sha256": hashlib.sha256(raw).hexdigest(), "lam": d["lam"], "w_pre": d["w_pre"],
           "bands_min": d["bands_min"], "classes_f5": d["classes_f5"], "pooled": d["pooled"], "gauges": d["gauges"]}
    for k in ("ar", "te"):
        if d.get(k):
            out[k] = d[k]
    return out


def gauge_mix_of(gm: dict | None, gauge_id: str) -> dict | None:
    """One gauge's mixture (its own post-origin weights, else the pooled ones) from ``gauge_mix_params``, with the
    file's AR order rule and tide-error parameters where it has them."""
    if gm is None:
        return None
    g = gm["gauges"].get(gauge_id) or gm["pooled"]
    out = {"lam": gm["lam"], "w_pre": gm["w_pre"], "bands_min": gm["bands_min"], "classes_f5": gm["classes_f5"],
           "w_post": g["w_post"]}
    for k in ("ar", "te"):
        if gm.get(k):
            out[k] = gm[k]
    return out


def gauge_ar_order(x: np.ndarray, ar: dict | None) -> int:
    """The gauge AR order: AR_ORDER (v2-oracle-0.8) without a rule; ``{"order": "bic", "p_max": P}``: the order
    ``realday.fit_ar_bic`` picks on the fit window (BIC on the exact Gaussian likelihood with gaps, orders 1 .. P;
    decision 12's AR(p) test); ``{"order": p}``: p."""
    if not ar:
        return AR_ORDER
    if ar.get("order") == "bic":
        return int(R.fit_ar_bic(np.asarray(x, np.float64), int(ar.get("p_max", R.P_MAX_BIC)))["p"])
    return int(ar["order"])


def gauge_mix_terms(mx: dict | None, lags_k: np.ndarray) -> dict:
    """A gauge stream's mixture terms per innovation for ``disc_sequence`` (v2-oracle-0.8; ``fit_noise``'s
    ``model["mix"]``): the log weights of each innovation's lead band, by its newest sample's minute (lags_k[:, 0]),
    and the scales. {} without the mixture."""
    if mx is None:
        return {}
    wp = np.log(np.maximum(np.asarray(mx["w_post"], np.float64), 1e-300))
    band = np.clip(np.searchsorted(np.asarray(mx["bands_min"], np.float64), lags_k[:, 0], side="right") - 1, 0,
                   wp.shape[0] - 1)
    return {"mix_logw": wp[band], "mix_lam": np.asarray(mx["lam"], np.float64)}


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


# ======================================================================== the magnitude stream

MW_GRID_PER_SD = MS.MW_GRID_PER_SD     # the final-solution layer's quadrature (magstream.mw_grid)
MW_KERNEL_SD = MS.MW_KERNEL_SD
mw_grid = MS.mw_grid


def comcat_loglik(rows: list[dict], cat: Catalogue, params: dict, origin: float, times: np.ndarray,
                  layer: dict | None = None) -> np.ndarray:
    """log P(ComCat rows released by t | scenario i) for every catalogue scenario and every t in ``times``.

    This is ``magstream.loglik``, the emulator's own exact log probability vectorised over the catalogue (since
    magstream-2 the oracle and the generator share one implementation, so the oracle is the generator's density by
    construction; the tests check it against ``magstream.logpdf`` and, with a layer, against quadrature). With no
    final-solution layer it is magstream.logpdf(rows, scenario_i, params, t) for each i. With a layer (decision 15)
    the released solutions scatter around a hidden final solution F = scenario + delta, delta ~ N(0, diag(layer)),
    and this is the exact marginal log E_delta[P(rows | F)]: Mw and the moment tensors' centroid depth by quadrature,
    the horizontal centroid and the mechanism in closed form."""
    return MS.loglik(rows, cat, params, origin, times, layer=layer)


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
    te: dict | None = None       # the tide error (v2-oracle-0.6, DARTs; a noise-fix candidate's gauges):
                                 # {t_end, p0 [6], q, rrms, A_D, A_S}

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
    the samples after the tide fit's data, signal-free before the origin, inform the tide error), one row each: index
    k (its newest sample), the samples it reads (lags [n, L], column 0 = k, then older; a row narrower than L repeats
    its oldest sample with coefficient 0), its coefficients on them (coef [n, L]), its sd (sigma [n]), u_k (the
    filtered residual, sum coef y) and availability (the latest release of the samples it reads). A plain row is the
    AR filter (1, -phi_1, .., -phi_p) on samples k..k-p with sd sigma. A DART's seismic transient
    (``model["transient"]`` with ``exact``, from ``dart_streams``) replaces the rows of its window and the p after it
    by the exact innovations of AR noise plus the transient's white noise (``transient_rows``). ``c`` and ``p`` are
    the plain filter and order."""
    p = int(st.model["p"])
    phi = np.asarray(st.model["phi"], np.float64)
    c = np.concatenate([[1.0], -phi])
    sigma = float(st.model["sigma"])
    y = st.e - float(st.model["mean"])
    n = y.size
    if n <= p:
        return {"k": np.zeros(0, np.int64), "avail": np.zeros(0), "u": np.zeros(0), "c": c, "p": p,
                "lags": np.zeros((0, p + 1), np.int64), "coef": np.zeros((0, p + 1)), "sigma": np.zeros(0)}
    k = np.arange(p, n)
    lags = k[:, None] - np.arange(p + 1)[None, :]
    coef = np.broadcast_to(c, lags.shape).copy()
    sig = np.full(k.size, sigma)
    tr = st.model.get("transient")
    if tr is not None and tr.get("exact"):
        blk = transient_rows(y, phi, sigma, int(tr["a"]), int(tr["b"]), np.asarray(tr["v"], np.float64))
        out_blk = (k >= blk["lo"]) & (k < blk["hi"])
        k = np.concatenate([k[~out_blk], blk["k"]])
        lags, coef = pad_rows([lags[~out_blk], blk["lags"]], [coef[~out_blk], blk["coef"]])
        sig = np.concatenate([sig[~out_blk], blk["sigma"]])
        order = np.argsort(k, kind="stable")
        k, lags, coef, sig = k[order], lags[order], coef[order], sig[order]
    on = coef != 0.0
    yl = y[lags]
    fin = np.all(np.isfinite(yl) | ~on, axis=1)
    u = np.sum(np.where(on, coef * np.where(np.isfinite(yl), yl, 0.0), 0.0), axis=1)
    av = np.max(np.where(on, st.release[lags], -np.inf), axis=1)
    t_from = origin if st.te is None else min(origin, float(st.te["t_end"]))
    keep = fin & (st.t[k] >= t_from) & np.isfinite(av)
    return {"k": k[keep], "avail": av[keep], "u": u[keep], "c": c, "p": p, "lags": lags[keep], "coef": coef[keep],
            "sigma": sig[keep]}


def pad_rows(lags: list[np.ndarray], coef: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack innovation rows of different widths: a narrower row repeats its oldest sample with coefficient 0."""
    L = max(int(q.shape[1]) for q in lags)
    out_l, out_c = [], []
    for lq, cq in zip(lags, coef, strict=True):
        w = int(lq.shape[1])
        if w < L:
            lq = np.concatenate([lq, np.repeat(lq[:, -1:], L - w, axis=1)], axis=1)
            cq = np.concatenate([cq, np.zeros((cq.shape[0], L - w))], axis=1)
        out_l.append(np.asarray(lq, np.int64))
        out_c.append(np.asarray(cq, np.float64))
    return np.concatenate(out_l), np.concatenate(out_c)


def ar_impulse(phi: np.ndarray, n: int) -> np.ndarray:
    """psi [n]: the AR(p) filter's impulse response (psi_0 = 1, psi_j = sum_l phi_l psi_(j-l))."""
    phi = np.asarray(phi, np.float64)
    psi = np.zeros(n)
    if n:
        psi[0] = 1.0
    for j in range(1, n):
        m = min(j, phi.size)
        psi[j] = float(np.dot(phi[:m], psi[j - 1::-1][:m]))
    return psi


def transient_rows(y: np.ndarray, phi: np.ndarray, sigma: float, a: int, b: int, v: np.ndarray) -> dict:
    """The exact innovations of a mean-removed AR(p) series y (NaN = missing) that carries independent white noise of
    known variance v[t - a] at samples a..b-1 on top of the AR noise (dartsim's seismic transient), for its samples
    a..b+p-1 (the samples whose one-step conditional the white noise changes); every other sample keeps its plain AR
    innovation. Samples a-p..a-1 must be finite (``dart_streams`` checks it): given them the block is Gaussian,
    x_Q = D x_(a-p..a-1) + Psi eps_Q, y_Q = x_Q + w_Q, with Cov = sigma^2 Psi Psi' + diag(v) over its finite samples;
    its Cholesky factor L gives, for the i-th finite sample, the innovation L_ii (L^-1)_i (y_Q - D y_(a-p..a-1)), a
    row on samples a-p..t with sd L_ii, independent of every other row given the signal. No stationarity needed.
    Returns {k, lags, coef, sigma, lo, hi} (lo..hi-1: the samples whose plain rows these replace)."""
    phi = np.asarray(phi, np.float64)
    p = phi.size
    n = y.size
    if a - p < 0 or not np.all(np.isfinite(y[a - p:a])):
        raise ValueError("transient_rows: the p samples before the window must be finite")
    hi = min(b + p, n)
    nq = hi - a
    # D [nq, p]: x_t (t = a..hi-1) on x_(a-p..a-1) by the recursion; Psi [nq, nq]: on eps_a..eps_(hi-1)
    hist = [np.eye(p)[j] for j in range(p)]          # x_(a-p+j) = e_j
    D = np.zeros((nq, p))
    for i in range(nq):
        row = np.zeros(p)
        for l in range(1, p + 1):
            row += phi[l - 1] * hist[-l]
        D[i] = row
        hist.append(row)
    psi = ar_impulse(phi, nq)
    Psi = np.zeros((nq, nq))
    for i in range(nq):
        Psi[i, :i + 1] = psi[i::-1]
    vq = np.zeros(nq)
    m = max(0, min(b, hi) - a)
    vq[:m] = np.asarray(v, np.float64)[:m]
    C = sigma * sigma * (Psi @ Psi.T) + np.diag(vq)
    yq = y[a:hi]
    A = np.flatnonzero(np.isfinite(yq))
    if A.size == 0:
        return {"k": np.zeros(0, np.int64), "lags": np.zeros((0, 1), np.int64), "coef": np.zeros((0, 1)),
                "sigma": np.zeros(0), "lo": a, "hi": hi}
    L = np.linalg.cholesky(C[np.ix_(A, A)])
    Linv = np.linalg.solve(L, np.eye(A.size))
    pos_cond = a - p + np.arange(p)
    rows_l, rows_c = [], []
    sd = np.diag(L).copy()
    for i in range(A.size):
        cA = sd[i] * Linv[i, :i + 1]                  # on samples a + A[0..i]
        cC = -cA @ D[A[:i + 1]]                       # on samples a-p..a-1
        pos = np.concatenate([a + A[:i + 1], pos_cond])
        cf = np.concatenate([cA, cC])
        o = np.argsort(-pos, kind="stable")           # newest first
        rows_l.append(pos[o])
        rows_c.append(cf[o])
    W = max(r.size for r in rows_l)
    lags = np.zeros((A.size, W), np.int64)
    coef = np.zeros((A.size, W))
    for i, (lq, cq) in enumerate(zip(rows_l, rows_c, strict=True)):
        lags[i, :lq.size] = lq
        lags[i, lq.size:] = lq[-1]
        coef[i, :cq.size] = cq
    return {"k": (a + A).astype(np.int64), "lags": lags, "coef": coef, "sigma": sd, "lo": a, "hi": hi}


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
        lags, coef = it["lags"], it["coef"]
        U = unit_series(store, st.rkind, st.row, st.t, origin, st.uplift)
        W = np.zeros((U.shape[0], k.size))
        for lag in range(lags.shape[1]):
            W += coef[:, lag][None, :] * U[:, lags[:, lag]]
        m = np.searchsorted(times, it["avail"], side="left")
        active = np.any(W != 0.0, axis=0) & (m < T)
        info.append({"sid": st.sid, "n_innov": int(k.size), "n_active": int(active.sum())})
        if not active.any():
            continue
        order = np.argsort(m[active], kind="stable")
        W, u, m = W[:, active][:, order], it["u"][active][order], m[active][order]
        inv_s2 = 1.0 / it["sigma"][active][order] ** 2
        starts = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
        cols = m[starts]
        for a in range(0, cat.n, chunk):
            b = min(cat.n, a + chunk)
            V = np.asarray(S[a:b] @ W)
            if st.scale_col is not None:
                V *= (st.f_g * np.exp(cat.eps[a:b, st.scale_col]))[:, None]
            inc = V * (u[None, :] - 0.5 * V) * inv_s2[None, :]          # (u V - V^2 / 2) / sigma^2
            D[a:b, cols] += np.add.reduceat(inc, starts, axis=1)
    return D, info


def station_key(st: Stream) -> str:
    """The station a stream belongs to: its two DART streams share one discrepancy."""
    return f"{st.rkind}:{st.sid.split(':', 1)[1]}"


def disc_sequence(sts: list[Stream], origin: float) -> dict | None:
    """One station's innovations for the discrepancy filter, in time order: lattice minutes of each innovation's
    samples (lags_k [n, L]), their coefficients (coef [n, L]; ``innovation_terms``), innovation sd, u, and
    availability (streams of different widths are padded, ``pad_rows``). A DART with event-mode samples uses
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
        lt = st.t[it["lags"]]
        lk = np.rint((lt - origin) / 60.0).astype(np.int64)
        if np.any(np.abs(lt - origin - 60.0 * lk) > 1e-6):
            raise ValueError(f"{st.sid}: samples off the 60-s lattice")
        part = {"lags_k": lk, "coef": it["coef"], "sigma": it["sigma"], "u": it["u"], "avail": it["avail"]}
        part.update(gauge_mix_terms(st.model.get("mix"), lk))
        parts.append(part)
    if not parts:
        return None
    if len({"mix_lam" in q for q in parts}) != 1:
        raise ValueError("streams of one station with and without the noise mixture")
    lam = parts[0].pop("mix_lam", None)
    for q in parts[1:]:
        q.pop("mix_lam", None)
    lags_k, coef = pad_rows([q["lags_k"] for q in parts], [q["coef"] for q in parts])
    seq = {key: np.concatenate([q[key] for q in parts]) for key in parts[0] if key not in ("lags_k", "coef")}
    seq["lags_k"], seq["coef"] = lags_k, coef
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
        # neighbours, the residual's envelope, v2-disc-3's base series) has V = 0 and h = 0 in all of them: its
        # increments are exactly 0
        reach = int(seq["lags_k"][:n_use].max()) - (round(p.mu_tau) - p.tau_cap) + max(1, Dz.ENV_HALF) + \
            Dz.base_half(p) + 1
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
        lt = st.t[it["lags"][use]]
        lk = np.rint((lt - origin) / 60.0).astype(np.int64)
        if np.any(np.abs(lt - origin - 60.0 * lk) > 1e-6):
            raise ValueError(f"{st.sid}: samples off the 60-s lattice")
        u, m, cf, s2 = it["u"][use], m[use], it["coef"][use], it["sigma"][use] ** 2
        order = np.argsort(m, kind="stable")
        lk, u, m, cf, s2 = lk[order], u[order], m[order], cf[order], s2[order]
        starts = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
        cols = m[starts]
        kmax = int(lk.max())
        if kmax >= zs.series_min:
            raise ValueError(f"{st.sid}: samples past the zone series kept ({zs.series_min} min)")
        idx = np.where(lk >= 0, lk + 1, 0)          # column 0 of the padded series is the 0 before the origin
        act = np.flatnonzero(zs.first[rows, si] <= kmax)
        info[-1]["n_rows_active"] = int(act.size)
        for a in range(0, act.size, chunk):
            r = act[a:a + chunk]
            X = np.zeros((r.size, kmax + 2))
            X[:, 1:] = zs.series[rows[r], si, :kmax + 1]
            if st.scale_col is not None:
                X *= (st.f_g * np.exp(cat.eps[r, st.scale_col]))[:, None]
            elif st.f_g != 1.0:
                X *= st.f_g
            V = np.zeros((r.size, lk.shape[0]))
            for lag in range(lk.shape[1]):
                V += cf[:, lag][None, :] * X[:, idx[:, lag]]
            inc = V * (u[None, :] - 0.5 * V) / s2[None, :]
            D[r[:, None], cols[None, :]] += np.add.reduceat(inc, starts, axis=1)
    return D, info


# ======================================================================== streams from an event directory

def fit_noise(x: np.ndarray, kind: str, mix: dict | None = None) -> dict:
    """AR(p) by ``realday.fit_ar``; the innovation sd is floored at SIGMA_FLOOR_M[kind] (``sigma_fit`` keeps the
    fitted value). ``mix`` (v2-oracle-0.8, gauges: ``gauge_mix_of``): the AR fitted with scale-mixture innovations
    (``realday.fit_ar_mix`` with the in-sample weights), sigma the core sd; the record's class from the fraction f5 of
    its in-sample innovations beyond MIX_CLASS_Z sigma (``classes_f5``: each class's lower edge), and that class's
    post-origin weights per lead band kept in the model. The mixture's ``ar`` rule sets the order
    (``gauge_ar_order``; AR_ORDER without one)."""
    if mix is None:
        m = R.fit_ar(np.asarray(x, np.float64), AR_ORDER)
    else:
        m = R.fit_ar_mix(np.asarray(x, np.float64), gauge_ar_order(x, mix.get("ar")), mix["lam"], mix["w_pre"])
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
                 mix: dict | None = None, model: dict | None = None) -> Stream | None:
    """A gauge (``tsunamisim_core.data.Gauge``) as a stream: residual raw - tide_agent; AR fitted on the 24 h before
    the origin; samples from origin - p steps to the horizon; a sample is visible from t + latency. ``mix``: the
    gauge's noise mixture (v2-oracle-0.8; ``fit_noise``), with a candidate's AR order rule and tide error
    (``gauge_tide_error``) where its file has them. ``model``: the fit stored with the episode's hidden data
    (v2-oracle-0.8.1, ``gaugenoise``: the generator's own call of ``fit_noise`` on this file), used in place of the
    refit so that the oracle and the generator use the same floats on every machine."""
    t = g.t
    e = g.raw - g.tide
    fit = (t >= origin - GAUGE_FIT_S) & (t < origin)
    if np.isfinite(e[fit]).sum() < 5 * AR_ORDER + 5:
        if model is not None:
            raise ValueError(f"{g.gauge_id}: a stored noise model for a record without a usable fit window")
        return None
    model = fit_noise(e[fit], "gauge", mix) if model is None else copy.deepcopy(model)
    use = (t >= origin - int(model["p"]) * g.dt - 1e-6) & (t <= horizon)
    te = None
    if mix is not None and mix.get("te"):
        te = gauge_tide_error(t[fit], e[fit], np.asarray(g.tide, np.float64)[fit], origin, mix["te"])
    tu, eu = t[use], np.array(e[use], np.float64)
    lg = model.get("lags")
    if lg is not None:
        # the Gaussian law's start state (v2-oracle-0.8.2, gaugenoise.gauss_model): the generator continued the record
        # from these values at the p samples before the origin (spikes removed), so the first innovations read them
        p = int(model["p"])
        if (len(lg["e"]) != p or int(np.searchsorted(tu, origin)) != p or tu.size <= p
                or np.any(np.abs(np.diff(tu[:p + 1]) - g.dt) > 1e-6)):
            raise ValueError(f"{g.gauge_id}: the stored start state does not fit the record's grid")
        eu[:p] = np.asarray(lg["e"], np.float64)
    return Stream(sid=f"gauge:{g.gauge_id}", kind="gauge", rkind="gauge", row=row, t=tu, e=eu,
                  release=(t + g.latency_s)[use], model=model, scale_col=scale_col, f_g=float(f_g), te=te)


def gauge_tide_error(t: np.ndarray, e: np.ndarray, tide: np.ndarray, origin: float, params: dict) -> dict | None:
    """A gauge's tide error (decision 12C's state, docs/v2/realworld.md; the noise-fix candidates a and c) from its
    fit window (t, residual e, the agent's tide): it starts at t_end = the origin, the end of the data the tide and
    the AR are fitted on, as in decision 12C's gauge windows; rrms is the window's finite residual's rms about its
    mean, A_D and A_S the tide's band amplitudes over the window (``realday.tide_band_amplitudes``); p0 and q by
    ``realday.te_prior`` with the class parameters ``params``."""
    ok = np.isfinite(e)
    if not ok.any():
        return None
    f = e[ok]
    rrms = float(np.sqrt(np.mean((f - f.mean()) ** 2)))
    tk = np.isfinite(tide)
    if tk.sum() < 6:
        return None
    A_D, A_S = R.tide_band_amplitudes((t[tk] - origin) / 3600.0, tide[tk])
    p0, q = R.te_prior(params, A_D, A_S, rrms)
    return {"t_end": float(origin), "p0": [float(v) for v in p0[0]], "q": float(q[0]), "rrms": rrms,
            "A_D": float(A_D), "A_S": float(A_S)}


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
    samples (the emulator's 15-s values between whole minutes are the record's whole minutes plus noise independent
    of the scenario, so they carry no information about the scenario that the whole-minute samples do not). A
    seismic burst's transient enters the likelihood as white noise of known variance on its whole minutes
    (``dart_transient``, ``transient_model``, ``transient_rows``): only the detecting sample is left out. Residuals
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
            tr = dart_transient(d, origin, grid)
            if tr is not None:
                e1 = transient_model(e1, model, tr)
            out.append(Stream(sid=f"dart1:{d.station}", kind="dart1", rkind="dart", row=row, t=grid,
                              e=e1 - level, release=rel, model=model, uplift=True, te=te_st))
    return out


def dart_transient(d, origin: float, grid: np.ndarray) -> dict | None:
    """dartsim's seismic transient as the 1-min stream sees it (docs/v2/oracle.md, "The seismic transient"), or None
    when the DART has no seismic burst: the burst's start t_b, read from the record (``dartsim.seismic_bursts``: an
    off-minute 15-s sample off the line through its whole-minute neighbours, which only a seismic burst has), the grid
    indices of the whole minutes the transient covers (``dartsim.transient_window``: from the detecting sample on, 4
    to 15 minutes; contiguous), the transient's variance on each (v), and the index of the detecting sample when it is
    a whole minute (det; else None). {t_b, k, v, det}."""
    from . import dartsim

    tb = dartsim.seismic_bursts(d.t, d.height, d.mode, origin)
    if not tb:
        return None
    tw, v = dartsim.transient_window(tb[0], origin)
    k = np.rint((tw - grid[0]) / 60.0).astype(np.int64)
    ok = (k >= 0) & (k < grid.size)
    t_det = tb[0] + dartsim.BURST_LEAD_S
    det = int(k[0]) if (k.size and ok[0] and abs(float(tw[0]) - t_det) < 1e-6) else None
    return {"t_b": float(tb[0]), "k": [int(j) for j in k[ok]], "v": [float(x) for x in v[ok]], "det": det}


def transient_model(e1: np.ndarray, model: dict, tr: dict) -> np.ndarray:
    """The 1-min residuals and AR model with a seismic transient (``dart_transient``) in them: the detecting whole
    minute (its value is conditioned on the exceedance) is left out, and the window enters the likelihood exactly as
    AR noise plus white noise of variance v (``model["transient"]`` = {t_b, a, b, v, det, exact: True};
    ``innovation_terms``, ``transient_rows``). When the p samples before the window are not all finite (the exact
    rows condition on them) the whole window is left out instead (exact: False, as dartsim-2's oracle did)."""
    e1 = np.array(e1, np.float64)
    p = int(model["p"])
    if not tr["k"]:
        model["transient"] = {"t_b": tr["t_b"], "exact": False, "n_masked": 0}
        return e1
    a, b = int(tr["k"][0]), int(tr["k"][-1]) + 1
    if tr["det"] is not None:
        e1[int(tr["det"])] = np.nan
    if a - p >= 0 and np.all(np.isfinite(e1[a - p:a])):
        model["transient"] = {"t_b": tr["t_b"], "a": a, "b": b, "v": list(tr["v"]), "det": tr["det"], "exact": True,
                              "n_masked": int(tr["det"] is not None)}
    else:
        e1[a:b] = np.nan
        model["transient"] = {"t_b": tr["t_b"], "exact": False, "n_masked": b - a}
    return e1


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


def stored_gauge_fits(path: str | Path) -> dict:
    """The gauge noise models of an episode's hidden noise file (``gaugenoise``; the generator's
    ``<season>/noise/<episode_id>.json``): {version, gauge_mix_sha256, models: {gauge_id: model}} for the gauges whose
    post-origin noise is the model's."""
    d = json.loads(Path(path).read_text())
    gm = d.get("gauge_mix") or {}
    return {"version": d["version"], "gauge_mix_sha256": gm.get("sha256"),
            "models": {g: r["model"] for g, r in sorted(d["gauges"].items()) if r.get("status") == "model"}}


def check_gauge_fits(gauge_fits: dict | None, gauge_mix: dict | None) -> dict:
    """The stored models of ``gauge_fits`` ({} without), after checking they were fitted with the oracle's own noise
    mixture file (its sha256; None for the Gaussian AR)."""
    if not gauge_fits:
        return {}
    want = gauge_mix["sha256"] if gauge_mix else None
    if gauge_fits.get("gauge_mix_sha256") != want:
        raise ValueError("the stored gauge noise models were fitted with another noise mixture than the oracle's")
    return dict(gauge_fits["models"])


def gauge_fit_deviation(ed, origin: float, rmap: dict, gauge_mix: dict | None, gauge_fits: dict | None) -> dict | None:
    """A diagnostic of the stored models (v2-oracle-0.8.1): each refitted on the file as ``gauge_stream`` would, and
    the largest |delta phi|, relative |delta sigma| and |delta mean| (m), and the records whose mixture class
    differs. None without stored models."""
    models = check_gauge_fits(gauge_fits, gauge_mix)
    if not models:
        return None
    from . import gaugenoise as GN

    dphi = dsig = dmean = dlag = 0.0
    n = n_class = 0
    for gid, m in sorted(models.items()):
        if gid not in ed.gauges or rmap["gauge"].get(gid) is None:
            continue
        g = ed.gauges[gid]
        e = g.raw - g.tide
        fit = (g.t >= origin - GAUGE_FIT_S) & (g.t < origin)
        r = fit_noise(e[fit], "gauge", gauge_mix_of(gauge_mix, gid))
        n += 1
        if len(r["phi"]) != len(m["phi"]):
            dphi = math.inf
        else:
            dphi = max(dphi, float(np.max(np.abs(np.asarray(r["phi"]) - np.asarray(m["phi"])))))
        dsig = max(dsig, abs(float(r["sigma"]) - float(m["sigma"])) / float(m["sigma"]))
        dmean = max(dmean, abs(float(r["mean"]) - float(m["mean"])))
        if (r.get("mix") or {}).get("class") != (m.get("mix") or m.get("pre_mix") or {}).get("class"):
            n_class += 1
        if m.get("lags") is not None:
            rl = GN.gauss_model(r, g.t, e, origin, m["lags"].get("rule", "lag-clean-1"))["lags"]["e"]
            dlag = max(dlag, float(np.max(np.abs(np.asarray(rl) - np.asarray(m["lags"]["e"])))))
    return {"version": gauge_fits.get("version"), "n_stored": len(models), "n_refit": n, "max_dphi": dphi,
            "max_dsigma_rel": dsig, "max_dmean_m": dmean, "n_class_differs": n_class, "max_dlag_m": dlag}


def streams_from_event(ed, origin: float, t_page: float, horizon: float, rmap: dict, site_table: dict | None,
                       gauge_cols: dict[str, int], dart_noise: dict, dart_te: dict | None = None,
                       gauge_mix: dict | None = None, gauge_fits: dict | None = None) -> list[Stream]:
    """Every station stream of an event directory (``tsunamisim_core.data.EventData``): only agent-visible data and
    published models enter. Stations without a receiver, or without a usable pre-origin noise window, are left out
    (``streams_report`` lists them). ``dart_te``: the DART tide-error parameters (v2-oracle-0.6; ``dart_streams``).
    ``gauge_mix``: the gauge noise mixture (v2-oracle-0.8; ``gauge_mix_params``). ``gauge_fits``: the gauge noise
    models stored with the episode's hidden data (``stored_gauge_fits``; v2-oracle-0.8.1): a gauge with one uses it
    in place of the refit, the others are fitted as before."""
    from . import prior

    models = check_gauge_fits(gauge_fits, gauge_mix)
    out = []
    for gid in sorted(ed.gauges):
        row = rmap["gauge"].get(gid)
        if row is None:
            continue
        st = gauge_stream(ed.gauges[gid], origin, horizon, row, gauge_cols.get(gid),
                          prior.site_factor(site_table, gid), gauge_mix_of(gauge_mix, gid), models.get(gid))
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
                       zs=None, zone_rows: bool = True,
                       gauge_fits: dict | None = None) -> tuple[dict[int, OracleResult], list[dict]]:
    """The oracles of one episode over the first N rows of the catalogue for every N in ``sizes`` (all rows when
    None), from one pass: a row's likelihood does not depend on N. ``gauge_fits``: the gauge noise models stored
    with the episode (``streams_from_event``).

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
    streams = streams_from_event(ed, origin, t_start, horizon, rmap, site_table, gauge_cols, dart_noise,
                                 gauge_fits=gauge_fits)
    fit_dev = gauge_fit_deviation(ed, origin, rmap, None, gauge_fits)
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
        if fit_dev is not None:
            meta["gauge_fits"] = fit_dev
        if n < cat.n:
            meta["catalogue_rows"] = f"first {n} of {cat.n}"
        out[n] = OracleResult(tables=tb, t_grid=grid, origin=origin, horizon=horizon, zone_ids=list(cat.zone_ids),
                              meta=meta)
    return out, log


def run_episode(cat: Catalogue, store, ed, rows: list[dict], ms_params: dict, rmap: dict, site_table: dict | None,
                gauge_cols: dict[str, int], dart_noise: dict, t_start: float, horizon: float,
                chunk: int = CHUNK, layer: dict | None = None, disc: dict | None = None, zs=None,
                prune_nats: float = math.inf, gauge_fits: dict | None = None) -> OracleResult:
    """The oracle of one episode from its event directory (``ed``: V1 ``EventData``) and the visible ComCat rows.
    ``layer``: the final-solution error layer the episode's stream was drawn with (decision 15), or None. ``disc``:
    the station discrepancy (``discrepancy.load_params``) the episode was drawn with, or None. With it, the station
    likelihood integrates the discrepancy exactly. If the catalogue's rows carry their own zone discrepancy
    (``zonedisc``; ``zs`` its zone series), the zone gauges are read with each row's own series and the tables are
    exact; otherwise the tables use outcomes with no zone discrepancy and are diagnostics (meta "tables":
    "catalogue-outcomes"), and ``refine.run_episode`` makes the oracle's tables. ``prune_nats``: see
    ``run_episode_nested``. ``gauge_fits``: the gauge noise models stored with the episode (``streams_from_event``)."""
    res, _ = run_episode_nested(cat, store, ed, rows, ms_params, rmap, site_table, gauge_cols, dart_noise, t_start,
                                horizon, sizes=[cat.n], prune_nats=prune_nats, chunk=chunk, layer=layer, disc=disc,
                                zs=zs, gauge_fits=gauge_fits)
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
