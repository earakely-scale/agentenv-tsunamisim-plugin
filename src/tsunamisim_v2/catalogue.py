"""The scenario catalogue of a zone: N draws from the prior (``prior.py``) with a fixed seed and each draw's outcomes at
every V1 zone, in V1's truth conventions (docs/v2/catalogue.md).

A scenario is (source, site terms): the source is ``Prior.scenario(seed, index)``; the site terms eps_g ~ N(0,
sigma_site^2) truncated to +-8 sigma_site (``prior.draw_site_eps``), one per zone gauge, come from their own stream
PCG64([seed, index, SITE_STREAM]) so the source draw does not depend on them. Outcomes per scenario and zone:

  series  x_z(t) = f_g exp(eps_g) sum_j s_j G_j,g(t): the zone gauge's noise-free Tier-1 truth signal (decision 11),
          from the packed Green's functions (``greens.GreensStore``), 60-s samples from the origin, 3 h of zeros
          before it;
  ETA     V1's engine ETA, exactly as scripts/build_truth.py takes it: the travel-time field of
          ``tsunamisim_core.forecast`` for the scenario's epicentre (its hypocentre's surface point) and Mw, read at
          the zone point, else at the zone's gauge, else origin + great-circle distance / 200 m/s;
  truth   ``tsunamisim_core.truth.zone_truth(t0, 60, x, 0, origin, ETA)``: H2, Z, T_z, T_end per threshold, observed,
          censored. Y_zk = H2 for 0.3 m and Z for 1 m and 3 m (decision D1).

Small signals: when max |x| < ``SMALL_M`` (0.07 m) zone_truth's despiker cannot flag a sample (every deviation from
the running median is under its 0.15 m floor), the pre-event mean is exactly 0 (the series is 0 before the origin),
no sample reaches the 0.1 m T_z level and no threshold is reached, so the record reduces to H2 and Z of the window
(``truth._window_stats``) with T_z = ETA and no T_end. :func:`truth_record` takes that path there and calls
zone_truth otherwise; ``tests/test_v2_catalogue.py`` checks the two agree.

Stability (the M2 gate): the Bayes risk of the oracle changes by under 2 % from 10k to 20k scenarios. The oracle comes
later; :func:`bayes_risk_stability` takes it as a function. Until then :func:`exceedance` and
:func:`prior_bayes_risk` (the no-data oracle: the cheapest level per zone-minute under the catalogue, V1 scoring
v1c-1) report how stable the catalogue is.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from tsunamisim_core import forecast, scoring, truth

from . import faults, greens, hindcast, kinematic, prior

CATALOGUE_VERSION = "v2-catalogue-0.2"
# v2-catalogue-0.2 (2026-12-28): the rows' site terms from the truncated prior (prior.draw_site_eps, +-8 sigma). A
# zone-int catalogue stores them as zeros (the world draws them per episode); no row draw of the five zone catalogues
# in use passed 8 sigma (docs/v2/oracle.md, "The site term's truncated prior")
SITE_STREAM = 1
SMALL_M = 0.07
PRE_S = 3 * 3600.0
PROVISIONAL_SPEED_MS = 200.0          # scripts/build_truth.py PROVISIONAL_SPEED
HORIZON_S = 24 * 3600.0               # V1 episodes are scored to origin + 24 h
THRESHOLDS = truth.THRESHOLDS


@dataclass(frozen=True)
class CatalogueConfig:
    zone: str = "kuril_kamchatka"
    n: int = 20000
    seed: int = 20261219
    greens_tag: str = "kuril_kamchatka_pacific_4m_36h"
    site_grid: str = "pacific_4m"
    chunk: int = 250
    basis: str = ""                   # basis file name in data/v2/faults/ (default: the zone's)

    def basis_name(self) -> str:
        return self.basis or self.zone

    def tag(self) -> str:
        return f"{self.greens_tag}_n{self.n}_s{self.seed}"

    def to_json(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ scenarios

SCEN_FIELDS = ("mw", "m0_nm", "length_km", "width_km", "n_col", "n_row", "col0", "row0", "hypo_lat", "hypo_lon",
               "hypo_depth_km", "hypo_unit")
HYPO_FIELDS = ("hypo_unit", "hypo_lat", "hypo_lon", "hypo_depth_km")


def draw_scenarios(pr: prior.Prior, seed: int, start: int, stop: int) -> dict:
    """Scenarios start..stop-1 as arrays: the scalar fields plus the slip in CSR form (indptr, units, slip_m)."""
    cols = {k: [] for k in SCEN_FIELDS}
    indptr, units, slips = [0], [], []
    for i in range(start, stop):
        s = pr.scenario(seed, i)
        for k in SCEN_FIELDS:
            cols[k].append(getattr(s, k))
        units += s.units
        slips += s.slip_m
        indptr.append(len(units))
    out = {k: np.asarray(v, dtype=np.int32 if k in ("n_col", "n_row", "col0", "row0", "hypo_unit") else np.float64)
           for k, v in cols.items()}
    out["index"] = np.arange(start, stop, dtype=np.int64)
    out["indptr"] = np.asarray(indptr, dtype=np.int64)
    out["units"] = np.asarray(units, dtype=np.int32)
    out["slip_m"] = np.asarray(slips, dtype=np.float64)
    return out


def concat_scenarios(parts: list[dict]) -> dict:
    out = {k: np.concatenate([p[k] for p in parts]) for k in (*SCEN_FIELDS, "index", "units", "slip_m")}
    ptr, off = [np.zeros(1, dtype=np.int64)], 0
    for p in parts:
        ptr.append(p["indptr"][1:] + off)
        off += int(p["indptr"][-1])
    out["indptr"] = np.concatenate(ptr)
    return out


def scenario_slip(sc: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = int(sc["indptr"][k]), int(sc["indptr"][k + 1])
    return sc["units"][a:b], sc["slip_m"][a:b]


def site_eps(params: dict, seed: int, index: int, n: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64([int(seed), int(index), SITE_STREAM]))
    return prior.draw_site_eps(rng, n, params)


# ------------------------------------------------------------------ zones

def receiver_ids(receivers: list[dict]) -> dict[str, list[str]]:
    """Receiver ids per kind in the order of a receivers file, which is the order of the packed store's rows."""
    return {k: [r["id"] for r in receivers if r["kind"] == k] for k in greens.KINDS}


def zone_table(ids: dict[str, list[str]], v1_data=hindcast.V1_DATA) -> list[dict]:
    """The V1 zones in zones.json order with their truth gauge, its receiver row (``gauge`` kind, else the zone point
    ``zone`` kind; ``ids`` = ``GreensStore.ids`` or :func:`receiver_ids`), the zone point and the gauge position (for
    the ETA fallback) and the cost coefficients."""
    import json
    from pathlib import Path

    zones = json.loads((Path(v1_data) / "zones.json").read_text())
    gauge_pos = {}
    for gp in sorted((Path(v1_data) / "events").glob("*/gauges/*.json")):
        g = json.loads(gp.read_text())
        if g.get("lat") is not None and g.get("lon") is not None:
            gauge_pos.setdefault(str(g["gauge_id"]), (float(g["lat"]), float(g["lon"])))
    out = []
    for z in zones:
        gid = str(z["gauges"][0]) if z.get("gauges") else None
        if gid is not None and gid in ids["gauge"]:
            kind, row = "gauge", ids["gauge"].index(gid)
        else:
            kind, row = "zone", ids["zone"].index(f"zone:{z['zone_id']}")
        glat, glon = gauge_pos.get(gid, (float(z["lat"]), float(z["lon"])))
        out.append({"zone_id": z["zone_id"], "gauge": gid, "kind": kind, "row": int(row), "lat": float(z["lat"]),
                    "lon": float(z["lon"]), "gauge_lat": glat, "gauge_lon": glon, "M_de": z["M_de"],
                    "A_de_per_hour": z["A_de_per_hour"], "region": z.get("region"), "country": z.get("country")})
    return out


def receiver_ids_check(store_ids: dict[str, list[str]], zones: list[dict]) -> bool:
    """True if every zone's row in the store holds that zone's gauge (or zone point)."""
    for z in zones:
        want = z["gauge"] if z["kind"] == "gauge" else f"zone:{z['zone_id']}"
        ids = store_ids.get(z["kind"], [])
        if z["row"] >= len(ids) or ids[z["row"]] != want:
            return False
    return True


def zone_etas(lat: float, lon: float, mw: float, zones: list[dict], params: dict | None = None) -> np.ndarray:
    """ETA (s after origin) at every zone, as scripts/build_truth.py takes it: zone point, else gauge, else the
    provisional great-circle ETA."""
    p = forecast.resolve_params(params)
    f = forecast.travel_time_field(lat, lon, mw, params=p, use_disk=False)
    out = np.empty(len(zones))
    for k, z in enumerate(zones):
        e = forecast.eta_at(f, z["lat"], z["lon"], params=p)
        if e is None:
            e = forecast.eta_at(f, z["gauge_lat"], z["gauge_lon"], params=p)
        if e is None:
            e = truth.provisional_eta(0.0, lat, lon, z["lat"], z["lon"], PROVISIONAL_SPEED_MS)
        out[k] = e
    return out


def field_key(lat: float, lon: float, mw: float) -> tuple:
    return forecast.field_key(lat, lon, mw)


# ------------------------------------------------------------------ truth

def truth_record(x: np.ndarray, eta_s: float, dt: float = 60.0) -> dict:
    """V1 truth (contract section 4) of a noise-free series x (samples from the origin at ``dt``), origin 0, tide 0,
    3 h of zeros before the origin. Returns H2, Z (m), T_z (s), T_end [3] (s, NaN if never), observed, censored."""
    x = np.asarray(x, dtype=np.float64)
    n_pre = round(PRE_S / dt)
    t_on = max(0.0, float(eta_s) - 1800.0)
    if float(np.max(np.abs(x))) < SMALL_M:
        t = dt * np.arange(x.size)
        w = (t >= t_on) & (t <= t_on + 12 * 3600.0)
        h2, z, _, _, _ = truth._window_stats(t[w], x[w], 0.02)
        return {"H2": round(h2, 3), "Z": round(z, 3), "T_z": float(eta_s), "T_end": [math.nan] * 3,
                "observed": bool(w.any()), "censored": False}
    # keep the window plus the despiker's half-width (5 samples) after it: the flags inside the window are the same
    i_end = min(x.size, math.floor((t_on + 12 * 3600.0) / dt) + 7)
    raw = np.concatenate([np.zeros(n_pre), x[:i_end]])
    rec = truth.zone_truth(-n_pre * dt, dt, raw, np.zeros_like(raw), 0.0, float(eta_s))
    te = [truth._parse_iso(rec["T_end"][f"{th:g}"]) if rec["T_end"][f"{th:g}"] else math.nan for th in THRESHOLDS]
    return {"H2": rec["H2"], "Z": rec["Z"], "T_z": truth._parse_iso(rec["T_z"]), "T_end": te,
            "observed": rec["observed"], "censored": rec["censored"]}


OUT_FIELDS = ("H2", "Z", "T_z", "T_end", "eta", "eps", "observed", "censored", "peak")


def outcomes(store: greens.GreensStore, zones: list[dict], sc: dict, etas: np.ndarray, eps: np.ndarray,
             table: dict | None, basis: faults.Basis | None = None, kins: list | None = None) -> dict:
    """Outcome arrays for the scenarios of ``sc`` (n) at the zones: H2, Z, T_z [n, Z]; T_end [n, Z, 3]; eta, eps,
    observed, censored, peak (max |x|) [n, Z]. The waves come from ``kinematic.station_series``: instantaneous unless
    ``kins`` (one ``kinematic.Kinematics`` or None per scenario, with ``basis``) says otherwise."""
    n, nz = len(sc["mw"]), len(zones)
    out = {"H2": np.zeros((n, nz), np.float32), "Z": np.zeros((n, nz), np.float32),
           "T_z": np.zeros((n, nz), np.float32), "T_end": np.full((n, nz, 3), np.nan, np.float32),
           "eta": np.asarray(etas, np.float32), "eps": np.asarray(eps, np.float32),
           "observed": np.zeros((n, nz), bool), "censored": np.zeros((n, nz), bool),
           "peak": np.zeros((n, nz), np.float32)}
    rows = {k: [z["row"] for z in zones if z["kind"] == k] for k in ("gauge", "zone")}
    pos = {k: [i for i, z in enumerate(zones) if z["kind"] == k] for k in ("gauge", "zone")}
    fg = np.array([prior.site_factor(table, z["gauge"]) if z["gauge"] else 1.0 for z in zones])
    dt = float(store.t_s[1] - store.t_s[0])
    for k in range(n):
        u, s = scenario_slip(sc, k)
        kin = None if kins is None else kins[k]
        scen = {"units": u, "slip_m": s, **({f: sc[f][k] for f in HYPO_FIELDS} if kin is not None else {})}
        X = np.zeros((nz, store.t_s.size))
        for kind in ("gauge", "zone"):
            if rows[kind]:
                X[pos[kind]] = kinematic.station_series(store, basis, scen, kind, rows[kind], kin)
        X *= (fg * np.exp(np.asarray(eps[k], dtype=np.float64)))[:, None]
        for i in range(nz):
            r = truth_record(X[i], float(etas[k, i]), dt)
            out["H2"][k, i], out["Z"][k, i], out["T_z"][k, i] = r["H2"], r["Z"], r["T_z"]
            out["T_end"][k, i] = r["T_end"]
            out["observed"][k, i], out["censored"][k, i] = r["observed"], r["censored"]
            out["peak"][k, i] = float(np.max(np.abs(X[i])))
    return out


def Y(out: dict) -> np.ndarray:
    """Y [n, Z, 3]: H2 for 0.3 m, Z for 1 m and 3 m (decision D1)."""
    return np.stack([out["H2"], out["Z"], out["Z"]], axis=-1)


# ------------------------------------------------------------------ stability

def exceedance(out: dict, weights: np.ndarray | None = None) -> np.ndarray:
    """P(Y_zk >= theta_k) [Z, 3] (self-normalised weights; equal weights for prior draws)."""
    y = Y(out)
    w = np.ones(y.shape[0]) if weights is None else np.asarray(weights, float)
    hit = y >= np.asarray(THRESHOLDS)[None, None, :]
    return np.tensordot(w, hit.astype(float), axes=(0, 0)) / w.sum()


def exceedance_stability(out: dict, n_small: int, min_p: float = 0.01) -> dict:
    """Exceedance probabilities with the first ``n_small`` scenarios vs all of them, per zone and threshold."""
    p_a = exceedance({k: v[:n_small] for k, v in out.items()})
    p_b = exceedance(out)
    n = len(out["H2"])
    se = np.sqrt(np.maximum(p_b * (1 - p_b), 1e-300) / n)
    d = p_a - p_b
    big = p_b >= min_p
    rel = np.where(big, np.abs(d) / np.where(big, p_b, 1.0), 0.0)
    return {"n_small": int(n_small), "n": int(n), "p_small": p_a, "p": p_b, "abs_diff": d, "se": se,
            "max_abs_diff": float(np.max(np.abs(d))), "max_rel_diff_p_ge_min": float(np.max(rel)) if big.any() else 0.0,
            "n_cells_p_ge_min": int(big.sum()), "min_p": min_p}


def truth_dict(zones: list[dict], out: dict, k: int) -> dict:
    """Scenario k's outcomes as a V1 truth.json-like dict (times as epoch seconds, origin 0), for scoring."""
    zt = {}
    for i, z in enumerate(zones):
        te = out["T_end"][k, i]
        zt[z["zone_id"]] = {"observed": bool(out["observed"][k, i]), "censored": bool(out["censored"][k, i]),
                            "H2": float(out["H2"][k, i]), "Z": float(out["Z"][k, i]), "T_z": float(out["T_z"][k, i]),
                            "T_end": {key: (None if math.isnan(float(te[j])) else float(te[j]))
                                      for j, key in enumerate(scoring.TEND_KEYS)}}
    return {"zones": zt}


def expected_level_cost(zones: list[dict], out: dict, idx, horizon_s: float = HORIZON_S) -> np.ndarray:
    """sum over scenarios ``idx`` of V1's zone-minute cost of each level [Z, 4, T] (scoring.zone_minute_cost, v1c-1)
    on the minutes [0, horizon) from the origin; accumulated in index order (deterministic)."""
    ids = [z["zone_id"] for z in zones]
    t_grid = scoring.minute_grid(0.0, horizon_s)
    acc = np.zeros((len(zones), 4, t_grid.size))
    for k in idx:
        acc += scoring.zone_minute_cost(ids, truth_dict(zones, out, int(k)), t_grid, zones, horizon_s)
    return acc


def prior_bayes_risk(cost_sum: np.ndarray, n: int) -> dict:
    """The no-data oracle: at every zone-minute the level with the least expected cost under the catalogue; its
    expected cost per episode (de), total and per zone."""
    e = cost_sum / n
    best = np.min(e + 1e-15 * np.arange(4)[None, :, None], axis=1)
    return {"risk_de": float(best.sum()), "per_zone_de": best.sum(axis=1)}


def bayes_risk_stability(risk_fn, out: dict, sizes=(10000, 20000), tol: float = 0.02) -> dict:
    """The M2 catalogue gate: ``risk_fn(sub)`` (the oracle's Bayes risk with a catalogue made of the first n
    scenarios; ``sub`` the outcome arrays cut to n) at each size; pass if the relative change is under ``tol``."""
    r = {int(n): float(risk_fn({k: v[:n] for k, v in out.items()})) for n in sizes}
    a, b = r[int(sizes[0])], r[int(sizes[-1])]
    rel = abs(a - b) / abs(b) if b else math.inf
    return {"risk": r, "rel_change": rel, "tol": tol, "pass": rel < tol}


def basis_for(cfg: CatalogueConfig) -> faults.Basis:
    return faults.load_basis(cfg.basis_name())
