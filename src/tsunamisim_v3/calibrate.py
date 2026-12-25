"""Calibration of the V3 behaviour model on tuning data only (docs/v3/PLAN.md, "Calibration rules").

Reads data/v3/tuning/*.json and the two calibration scenarios data/v3/scenarios/{sanriku2026,shingu2025}.json. It
never reads the held-out survey (data/v3/heldout/) or the held-out scenario: `read_json` refuses those paths, and
tests/test_v3_behaviour.py checks every file opened during a fit.

    python -m tsunamisim_v3.calibrate          # primary fit and refit variants -> data/v3/behaviour_params.json
    python -m tsunamisim_v3.calibrate --model v3b-1   # M1 + M2 model -> data/v3/behaviour_params_v3b1.json

Steps (each fixed in PLAN before any held-out run):
1. Departure delay: Burr XII fitted to miyagi2025 Q6 under the measurement model (multinomial likelihood; three
   shares, three parameters, so the fit is exact).
2. Participation: in-zone warning-level participation pooled on the logit scale (DerSimonian-Laird) over
   sanriku2026 (121/464) and shingu2025 inside (25/81); the order/no-order split and the receipt shares come from
   sanriku2026; level 3 receipt from chile2010.
3. Distance, mode and road load: one joint likelihood over car share (in-zone: sanriku2026 85/121, shingu2025 11/20),
   sanriku2026 walking and car travel-time bins, and car congestion in both calibration scenarios (sanriku2026
   51% of 85, shingu2025 1 of 31), each statistic simulated in its own scenario.

v3b-1 (docs/v3/behaviour.md) keeps the three steps and changes the model they fit: municipal orders by stratum and
level (rule municipal-1, municipal.py) with the order receipt g_L set so the in-zone order receipt equals the fitted
cover (receipt_given_cover with the survey zone's standard share), the facts of the calibration scenarios
(data/v3/scenarios/v3b1_facts.json: standard shares, Shingu's order time, M2 covariates), and the queue named by
`--queue`. `sampling_gate` is M1's gate: each fitted statistic within its tuning sampling error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import binomtest

from . import municipal as MUN
from .behaviour import (
    BEHAVIOUR_VERSION,
    DATA_DIR,
    PARAMS_PATH,
    PARAMS_V3B1_PATH,
    SCENARIO_DIR,
    Params,
    person_report_probs,
    simulate,
    true_edge,
    zones_from_json,
)

TUNING_DIR = DATA_DIR / "tuning"
TUNING_FILES = ("miyagi2025", "sanriku2026", "shingu2025", "chile2010", "tohoku2011", "honolulu2025")
CAL_SCENARIOS = ("sanriku2026", "shingu2025")
FORBIDDEN = ("heldout", "kamchatka2025", "ho2", "ho3")  # HO-1 and HO-2 frozen material; HO-3 test material
FACTS_V3B1 = SCENARIO_DIR / "v3b1_facts.json"
MODELS = ("v3b-0", "v3b-1")
G1_EQUALS_G2 = True  # [A] advisory-level order receipt (within the order area) equals the warning's
GATE_ALPHA = 0.05
GATE_DRAWS = 20000
GATE_SEED = 20261223
K_ADV = 0.5  # [A] advisory-only cue strength relative to the warning
FIT_SEED = 7
FIT_N = 30000

VARIANTS = {
    "face": {"measurement": "face"},
    "road_sanriku_only": {"road_sources": ("sanriku2026",)},
    "participation_sanriku_only": {"participation": ("sanriku2026",)},
    "participation_shingu_only": {"participation": ("shingu2025",)},
    "car_with_miyagi": {"car_sources": ("sanriku2026", "shingu2025", "miyagi2025")},
    "w0_2": {"w0_min": 2.0},
    "w0_10": {"w0_min": 10.0},
}


def read_json(path: str | Path) -> dict:
    p = Path(path)
    if any(f in part for part in p.resolve().parts for f in FORBIDDEN):
        raise PermissionError(f"calibration may not read held-out material: {p}")
    return json.loads(p.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tuning(tuning_dir: Path = TUNING_DIR) -> dict[str, dict]:
    return {k: read_json(Path(tuning_dir) / f"{k}.json") for k in TUNING_FILES}


def load_cal_scenarios(scen_dir: Path = SCENARIO_DIR) -> dict:
    return {k: zones_from_json(read_json(Path(scen_dir) / f"{k}.json")) for k in CAL_SCENARIOS}


def load_facts(path: Path = FACTS_V3B1) -> dict:
    return read_json(path)


def apply_facts(scen: dict, facts: dict) -> dict:
    """Calibration scenarios with v3b-1's zone facts: standard share, known order times and M2 covariates."""
    out = {}
    for k, zones in scen.items():
        f = facts.get("scenarios", {}).get(k, {})
        kw = {}
        if "w_std" in f:
            kw["w_std"] = float(f["w_std"])
        if f.get("order_times") is not None:
            kw["order_times"] = tuple((float(t), int(lv)) for t, lv in f["order_times"])
        for name in ("car_shift", "dist_shift", "dist_sigma", "t_clear_factor"):
            if f.get(name) is not None:
                kw[name] = float(f[name])
        out[k] = [replace(z, **kw) for z in zones]
    return out


def order_receipt_for(part: dict, w_std_l2: float, w_std_l3: float) -> tuple[float, float, float, float]:
    """g_L under municipal-1 such that in-zone order receipt equals the fitted cover: level 2 from sanriku2026's
    zone mix, level 3 from chile2010's, level 1 equal to level 2 [A]."""
    g2 = MUN.receipt_given_cover(part["cover"][2], w_std_l2, 2)
    g3 = MUN.receipt_given_cover(part["cover"][3], w_std_l3, 3)
    return (0.0, g2 if G1_EQUALS_G2 else 0.0, g2, g3)


def binned(bins: list[dict], measurement: str) -> tuple[list[float], np.ndarray]:
    """True-duration upper edges and shares of reported bins (last edge inf)."""
    edges = []
    for b in bins:
        hi = b.get("hi")
        edges.append(math.inf if hi is None else true_edge(hi, bool(b.get("hi_inclusive", True)), measurement))
    return edges, np.array([b["share"] for b in bins], dtype=float)


# ---------------------------------------------------------------- step 1: departure delay


def burr_cdf(x, c, k, lam):
    x = np.asarray(x, dtype=float)
    return np.where(np.isfinite(x), 1.0 - np.power(1.0 + np.power(np.maximum(x, 0.0) / lam, c), -k), 1.0)


def fit_departure(miyagi: dict, measurement: str) -> dict:
    q6 = miyagi["items"]["Q6_departure_delay"]
    edges, shares = binned(q6["bins"], measurement)
    n = q6["n_derived"]
    counts = n * shares / shares.sum()

    def nll(th):
        c, k, lam = np.exp(th)
        pb = np.diff(np.concatenate([[0.0], burr_cdf(edges, c, k, lam)]))
        return -float((counts * np.log(np.maximum(pb, 1e-12))).sum())

    best = None
    for c0 in (1.0, 2.0, 4.0):
        for k0 in (0.3, 1.0, 3.0):
            r = minimize(nll, x0=[math.log(c0), math.log(k0), math.log(20.0)], method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
            if best is None or r.fun < best.fun:
                best = r
    c, k, lam = (float(x) for x in np.exp(best.x))
    pb = np.diff(np.concatenate([[0.0], burr_cdf(edges, c, k, lam)]))
    return {"dep_c": c, "dep_k": k, "dep_scale_min": lam, "fit": {"target": (shares / shares.sum()).round(4).tolist(),
                                                                   "model": pb.round(4).tolist(), "n": n}}


# ---------------------------------------------------------------- step 2: participation


def pooled_logit(sources: list[tuple[float, float]]) -> dict:
    """DerSimonian-Laird random-effects pooling of proportions (k events of n) on the logit scale."""
    y = np.array([logit(k / n) for k, n in sources])
    v = np.array([1.0 / k + 1.0 / (n - k) for k, n in sources])
    w = 1.0 / v
    y_fe = float((w * y).sum() / w.sum())
    q = float((w * (y - y_fe) ** 2).sum())
    df = len(sources) - 1
    c = float(w.sum() - (w ** 2).sum() / w.sum()) if df > 0 else 1.0
    tau2 = max(0.0, (q - df) / c) if df > 0 else 0.0
    ws = 1.0 / (v + tau2)
    y_re = float((ws * y).sum() / ws.sum())
    se = float(math.sqrt(1.0 / ws.sum()))
    return {"p": float(expit(y_re)), "logit": y_re, "se_logit": se, "tau2": tau2, "Q": q,
            "ci95": [float(expit(y_re - 1.96 * se)), float(expit(y_re + 1.96 * se))]}


def participation_sources(t: dict, which: tuple[str, ...]) -> list[tuple[float, float]]:
    src = []
    if "sanriku2026" in which:
        it = t["sanriku2026"]["items"]["evacuated"]
        src.append((float(it["count"]), float(it["n"])))
    if "shingu2025" in which:
        row = t["shingu2025"]["items"]["evacuated_by_zone"]["rows"]["inside"]
        src.append((round(row["share"] * row["n"]), float(row["n"])))
    return src


def fit_participation(t: dict, which: tuple[str, ...] = ("sanriku2026", "shingu2025")) -> dict:
    s = t["sanriku2026"]["items"]
    n = s["evacuated"]["n"]
    r_w = s["received_warning"]["count"] / n
    rho_w = s["received_order"]["count"] / n
    q_o0 = s["evacuated_given_order"]["share"]
    n_ord = s["received_order"]["count"]
    q_w0 = (s["evacuated"]["count"] - q_o0 * n_ord) / (s["received_warning"]["count"] - n_ord)
    ratio = q_w0 / q_o0
    pool = pooled_logit(participation_sources(t, which))
    q_o = pool["p"] / (rho_w + (r_w - rho_w) * ratio)
    q_w = q_o * ratio
    c = t["chile2010"]["items"]
    r3, rho3 = c["heard_major_warning"]["share"], c["heard_order_or_recommendation"]["share"]
    return {"reach": (0.0, r_w, r_w, r3), "cover": (0.0, 0.0, rho_w, rho3), "q_order": q_o,
            "q_info": (0.0, K_ADV * q_w, q_w, q_w),
            "pool": {**pool, "sources": [list(x) for x in participation_sources(t, which)], "which": list(which)},
            "sanriku_split": {"q_order_raw": q_o0, "q_warning_only_raw": q_w0, "ratio": ratio},
            "check_chile_level3": {"model": rho3 * q_o + (r3 - rho3) * q_w, "target": c["evacuated"]["share"]}}


# ---------------------------------------------------------------- step 3: distance, mode, road load


def _theta_to(th) -> dict:
    return {"dist_mu": th[0], "dist_sigma": math.exp(th[1]), "mode_a": th[2], "mode_b": th[3],
            "t_clear_min": math.exp(th[4]), "sigma_link": 2.0 * float(expit(th[5]))}


def _to_theta(p: Params) -> list[float]:
    return [p.dist_mu, math.log(p.dist_sigma), p.mode_a, p.mode_b, math.log(p.t_clear_min),
            float(logit(min(max(p.sigma_link / 2.0, 1e-6), 1 - 1e-6)))]


def _bin_probs(pr: dict, edges: list[float], car: bool) -> np.ndarray:
    wt = pr["w"] * (pr["p_car"] if car else 1.0 - pr["p_car"])
    c = np.array([(wt * b).sum() for b in pr["below_car" if car else "below_walk"]]) / wt.sum()
    return np.diff(np.concatenate([[0.0], np.minimum(c, 1.0)]))


def _mode_split_below(res, p: Params, edges: list[float]) -> dict:
    from .behaviour import p_report_below
    m = res.evac
    W = res.link_delay_min[m]
    pr = person_report_probs(res, p, [])
    pr["below_walk"] = [p_report_below(res.walk_min[m], e, p.s_report_min) for e in edges]
    pr["below_car"] = [p_report_below(res.car_free_min[m] + W, e, p.s_report_min) for e in edges]
    return pr


def car_share_sources(t: dict, which: tuple[str, ...]) -> list[tuple[str, float, float]]:
    out = []
    if "sanriku2026" in which:
        m = t["sanriku2026"]["items"]["mode"]
        out.append(("sanriku2026", float(m["car_count"]), float(m["n"])))
    if "shingu2025" in which:
        row = t["shingu2025"]["items"]["mode_by_zone"]["rows"]["inside"]
        out.append(("shingu2025", round(row["shares"]["car"] * row["n"]), float(row["n"])))
    if "miyagi2025" in which:
        m = t["miyagi2025"]["items"]["Q10_mode"]
        out.append(("miyagi2025", m["shares"]["car"] * m["n_derived"], float(m["n_derived"])))
    return out


def congestion_sources(t: dict, which: tuple[str, ...]) -> list[tuple[str, float, float]]:
    out = []
    if "sanriku2026" in which:
        c = t["sanriku2026"]["items"]["congestion_car"]
        out.append(("sanriku2026", c["shares"]["yes"] * c["n"], float(c["n"])))
    if "shingu2025" in which:
        c = t["shingu2025"]["items"]["congestion_car"]
        out.append(("shingu2025", float(c["count"]), float(c["n_derived"])))
    return out


def fit_mode_queue(t: dict, scen: dict, base: Params, measurement: str,
                   car_sources=("sanriku2026", "shingu2025"), road_sources=("sanriku2026", "shingu2025"),
                   n: int = FIT_N, seed: int = FIT_SEED, maxiter: int = 1500) -> tuple[Params, dict]:
    s = t["sanriku2026"]["items"]
    walk_edges, walk_sh = binned(s["travel_time_walk"]["bins"], measurement)
    car_edges, car_sh = binned(s["travel_time_car"]["bins"], measurement)
    walk_counts = s["travel_time_walk"]["n"] * walk_sh / walk_sh.sum()
    car_counts = s["travel_time_car"]["n"] * car_sh / car_sh.sum()
    cars = car_share_sources(t, car_sources)
    congs = congestion_sources(t, road_sources)
    # Each source's car share comes from its own scenario (its covariates), when it has one; else sanriku2026's.
    need = sorted({"sanriku2026"} | {c[0] for c in congs} | {c[0] for c in cars if c[0] in scen})

    def run(p: Params) -> dict:
        out = {}
        for k in need:
            res = simulate(scen[k], p, n_per_zone=n, seed=seed)
            out[k] = res
        return out

    def stats(p: Params, sims: dict) -> dict:
        pr = _mode_split_below(sims["sanriku2026"], p, sorted(set(walk_edges) | set(car_edges)))
        all_edges = sorted(set(walk_edges) | set(car_edges))
        idx_w = [all_edges.index(e) for e in walk_edges]
        idx_c = [all_edges.index(e) for e in car_edges]
        prw = dict(pr, below_walk=[pr["below_walk"][i] for i in idx_w])
        prc = dict(pr, below_car=[pr["below_car"][i] for i in idx_c])
        out = {"walk_bins": _bin_probs(prw, walk_edges, car=False), "car_bins": _bin_probs(prc, car_edges, car=True),
               "car_share": float((pr["w"] * pr["p_car"]).sum() / pr["w"].sum()), "car": {}, "cong": {}}
        for k, _, _ in cars:
            q = person_report_probs(sims[k], p, []) if k in sims else pr
            out["car"][k] = float((q["w"] * q["p_car"]).sum() / q["w"].sum())
        for k, _, _ in congs:
            q = person_report_probs(sims[k], p, [])
            out["cong"][k] = float((q["w"] * q["p_car"] * q["p_cong_car"]).sum() / (q["w"] * q["p_car"]).sum())
        return out

    def nll(th) -> float:
        p = replace(base, **_theta_to(th))
        st = stats(p, run(p))
        ll = (walk_counts * np.log(np.maximum(st["walk_bins"], 1e-12))).sum()
        ll += (car_counts * np.log(np.maximum(st["car_bins"], 1e-12))).sum()
        for name, k_, n_ in cars:
            pc = min(max(st["car"][name], 1e-9), 1 - 1e-9)
            ll += k_ * math.log(pc) + (n_ - k_) * math.log(1 - pc)
        for name, k_, n_ in congs:
            c = min(max(st["cong"][name], 1e-9), 1 - 1e-9)
            ll += k_ * math.log(c) + (n_ - k_) * math.log(1 - c)
        return -float(ll)

    th0 = _to_theta(base)
    r = minimize(nll, x0=th0, method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": maxiter, "maxfev": maxiter * 2, "adaptive": True})
    p = replace(base, **_theta_to(r.x))
    st = stats(p, run(p))
    diag = {"nll": float(r.fun), "nfev": int(r.nfev), "converged": bool(r.success),
            "walk_bins": {"target": (walk_sh / walk_sh.sum()).round(4).tolist(),
                          "model": st["walk_bins"].round(4).tolist(),
                          "n": s["travel_time_walk"]["n"]},
            "car_bins": {"target": (car_sh / car_sh.sum()).round(4).tolist(), "model": st["car_bins"].round(4).tolist(),
                         "n": s["travel_time_car"]["n"]},
            "car_share": {"model": round(st["car_share"], 4),
                          "targets": {k: {"share": round(k_ / n_, 4), "n": n_, "model": round(st["car"][k], 4)}
                                      for k, k_, n_ in cars}},
            "congestion_car": {k: {"model": round(st["cong"][k], 4), "target": round(k_ / n_, 4), "n": n_}
                               for k, k_, n_ in congs}}
    return p, diag


# ---------------------------------------------------------------- checks (not fitted)


def checks(t: dict, scen: dict, p: Params, measurement: str) -> dict:
    out = {}
    m = t["miyagi2025"]["items"]
    res = simulate(scen["shingu2025"], p, n_per_zone=FIT_N, seed=FIT_SEED)
    ev = res.evac
    out["miyagi2025_car_share_mixed_zone"] = {"target": m["Q10_mode"]["shares"]["car"],
                                              "model": round(float(res.p_car[ev].mean()), 4)}
    out["shingu2025_departures_after_60_min"] = {"target": "> 0.5",
                                                 "model": round(float((res.t_depart[ev] > 60.0).mean()), 4)}
    pr = person_report_probs(res, p, [true_edge(5, True, measurement), true_edge(60, True, measurement)])
    w = pr["w"]
    out["shingu2025_travel_within_5_min"] = {"target": "modal category", "model": round(float((w * pr["below"][0]).sum()
                                                                                              / w.sum()), 4)}
    out["shingu2025_inside_travel_over_60_min"] = {"target": 0.08, "model": round(float(1 - (w * pr["below"][1]).sum()
                                                                                         / w.sum()), 4)}
    med = float(np.nanmedian(res.t_return[ev]))
    out["shingu2025_inside_median_return_min_after_origin"] = {"target": 359.1, "model": round(med, 1),
                                                               "note": "target read from Fig. 7 (14:24 JST)"}
    out["tohoku2011_car_congestion"] = {"target": 0.34, "model": None,
                                        "note": "not simulated: catastrophic near field, shaking response not modelled"}
    return out


# ---------------------------------------------------------------- M1 gate: within the tuning sampling error


def _binom_p(k: float, n: float, p: float) -> float:
    return float(binomtest(round(k), round(n), min(max(p, 1e-12), 1 - 1e-12)).pvalue)


def _multinomial_p(target_shares: list[float], n: int, model: list[float], draws: int = GATE_DRAWS,
                   seed: int = GATE_SEED) -> float:
    """Monte Carlo p-value of the G statistic of the observed bin counts under the model's bin probabilities."""
    pm = np.maximum(np.array(model, dtype=float), 0.0)
    pm = pm / pm.sum()
    t = np.array(target_shares, dtype=float)
    obs = np.round(n * t / t.sum()).astype(int)
    keep = pm > 0
    if np.any(obs[~keep] > 0):
        return 0.0
    pm, obs = pm[keep], obs[keep]
    n_obs = int(obs.sum())

    def g(c):
        e = n_obs * pm
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2.0 * np.sum(np.where(c > 0, c * np.log(c / e), 0.0), axis=-1)

    sims = np.random.default_rng(seed).multinomial(n_obs, pm, size=draws)
    return float(np.mean(g(sims) >= g(obs) - 1e-9))


def participation_stats(t: dict, scen: dict, p: Params, n: int = FIT_N, seed: int = FIT_SEED) -> dict:
    """Simulated in-zone participation in each calibration scenario against its survey count."""
    out = {}
    for k, (cnt, nn) in zip(("sanriku2026", "shingu2025"), participation_sources(t, ("sanriku2026", "shingu2025")),
                            strict=True):
        res = simulate(scen[k], p, n_per_zone=n, seed=seed)
        out[k] = {"model": round(float(res.evac.mean()), 4), "target": round(cnt / nn, 4), "count": cnt, "n": nn}
    return out


def sampling_gate(report: dict) -> dict:
    """M1's gate: every fitted statistic is within its tuning sampling error (two-sided p >= GATE_ALPHA; binomial
    for shares, Monte Carlo G test for duration bins)."""
    mq = report["mode_queue"]
    rows = {}
    for k, d in report.get("participation_sim", {}).items():
        rows[f"participation_{k}"] = {"model": d["model"], "target": d["target"], "n": d["n"],
                                      "p": _binom_p(d["count"], d["n"], d["model"])}
    for k, d in mq["car_share"]["targets"].items():
        model = d.get("model", mq["car_share"]["model"])  # v3b-0's files: one model share for every source
        rows[f"car_share_{k}"] = {"model": model, "target": d["share"], "n": d["n"],
                                  "p": _binom_p(d["share"] * d["n"], d["n"], model)}
    for k, d in mq["congestion_car"].items():
        rows[f"congestion_car_{k}"] = {"model": d["model"], "target": d["target"], "n": d["n"],
                                       "p": _binom_p(d["target"] * d["n"], d["n"], d["model"])}
    for name in ("walk_bins", "car_bins"):
        d = mq[name]
        rows[f"sanriku2026_{name}"] = {"model": d["model"], "target": d["target"], "n": d["n"],
                                       "p": _multinomial_p(d["target"], int(d["n"]), d["model"])}
    dep = report["departure"]["fit"]
    rows["miyagi2025_departure_bins"] = {"model": dep["model"], "target": dep["target"], "n": dep["n"],
                                         "p": _multinomial_p(dep["target"], round(dep["n"]), dep["model"])}
    for r in rows.values():
        r["p"] = round(r["p"], 4)
        r["within"] = r["p"] >= GATE_ALPHA
    return {"alpha": GATE_ALPHA, "rows": rows, "pass": all(r["within"] for r in rows.values())}


# ---------------------------------------------------------------- driver


def calibrate(measurement: str = "heaping", participation=("sanriku2026", "shingu2025"),
              car_sources=("sanriku2026", "shingu2025"), road_sources=("sanriku2026", "shingu2025"),
              w0_min: float = 5.0, n: int = FIT_N, maxiter: int = 1500, tuning_dir: Path = TUNING_DIR,
              scen_dir: Path = SCENARIO_DIR, start: Params | None = None, model: str = "v3b-0",
              queue: str = "point", facts_path: Path = FACTS_V3B1) -> tuple[Params, dict]:
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    t = load_tuning(tuning_dir)
    scen = load_cal_scenarios(scen_dir)
    facts = None
    if model == "v3b-1":
        facts = load_facts(facts_path)
        scen = apply_facts(scen, facts)
    dep = fit_departure(t["miyagi2025"], measurement)
    part = fit_participation(t, tuple(participation))
    base = start or Params()
    base = replace(base, dep_c=dep["dep_c"], dep_k=dep["dep_k"], dep_scale_min=dep["dep_scale_min"],
                   reach=part["reach"],
                   cover=part["cover"], q_order=part["q_order"], q_info=part["q_info"], w0_min=w0_min)
    if model == "v3b-1":
        w2 = facts["scenarios"]["sanriku2026"]["w_std"]
        w3 = facts.get("chile2010_w_std", w2)
        base = replace(base, order_rule="municipal-1", queue=queue, return_rule="warning-hold",
                       order_receipt=order_receipt_for(part, w2, w3))
    p, diag = fit_mode_queue(t, scen, base, measurement, car_sources=tuple(car_sources),
                             road_sources=tuple(road_sources), n=n, maxiter=maxiter)
    report = {"departure": dep, "participation": part, "mode_queue": diag, "checks": checks(t, scen, p, measurement),
              "participation_sim": participation_stats(t, scen, p, n=n),
              "settings": {"measurement": measurement, "participation": list(participation),
                           "car_sources": list(car_sources), "road_sources": list(road_sources), "w0_min": w0_min,
                           "n_per_zone": n, "seed": FIT_SEED, "model": model, "queue": queue}}
    report["sampling_gate"] = sampling_gate(report)
    return p, report


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(round(float(x), 6))
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-variants", action="store_true")
    ap.add_argument("--maxiter", type=int, default=1500)
    ap.add_argument("--model", default="v3b-0", choices=MODELS)
    ap.add_argument("--queue", default=None, choices=("point", "ctm"))
    ap.add_argument("--facts", type=Path, default=FACTS_V3B1, help="v3b-1 scenario facts (orders, strata, covariates)")
    a = ap.parse_args(argv)
    queue = a.queue or ("ctm" if a.model == "v3b-1" else "point")
    out_path = a.out or str(PARAMS_PATH if a.model == "v3b-0" else PARAMS_V3B1_PATH)
    start = None
    if a.model == "v3b-1":
        # Start the mode and queue search from v3b-0's optimum (its other parameters are refitted anyway).
        start = Params.from_json(read_json(PARAMS_PATH)["params"])
    p, rep = calibrate(maxiter=a.maxiter, model=a.model, queue=queue, start=start, facts_path=a.facts)
    print(f"{a.model}: nll {rep['mode_queue']['nll']:.3f}, sampling gate pass={rep['sampling_gate']['pass']}")
    inputs = {f"data/v3/tuning/{k}.json": sha256(TUNING_DIR / f"{k}.json") for k in TUNING_FILES}
    inputs |= {f"data/v3/scenarios/{k}.json": sha256(SCENARIO_DIR / f"{k}.json") for k in CAL_SCENARIOS}
    if a.model == "v3b-1":
        inputs[f"data/v3/scenarios/{a.facts.name}"] = sha256(a.facts)
    version = BEHAVIOUR_VERSION if a.model == "v3b-0" else "v3b-1"
    out = {"behaviour_version": version, "params": p.to_json(), "calibration": rep, "inputs": inputs,
           "variants": {}}
    if not a.no_variants:
        for name, kw in VARIANTS.items():
            pv, rv = calibrate(maxiter=a.maxiter, start=p, model=a.model, queue=queue, facts_path=a.facts, **kw)
            out["variants"][name] = {"settings": kw, "params": pv.to_json(), "calibration": rv}
            print(f"variant {name}: nll {rv['mode_queue']['nll']:.3f}")
    Path(out_path).write_text(json.dumps(_jsonable(out), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
