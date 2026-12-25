"""v3b-2 candidates and their leave-one-survey-out comparison (docs/v3/behaviour.md, "After HO-2", fixed before any
fit in commit a601a1a9).

Recipe G fits v3b-1's model (and one extra term per candidate) to the tuning surveys of a fold; the fold's left-out
survey is then predicted and scored. Everything reads data/v3/tuning/ and data/v3/scenarios/ through calibrate's
`read_json`, whose path guard refuses held-out and HO-3 material; HO-1's and HO-2's surveys enter only as the labelled
seen copies written by `seen.py`.

    python -m tsunamisim_v3.loso --workers 8                 # all candidates x folds -> data/v3/v3b2_loso.json
    python -m tsunamisim_v3.loso --summarise                 # scores, comparisons and pass probabilities
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import norm

from . import calibrate as C
from .behaviour import (
    DATA_DIR,
    PARAMS_V3B1_PATH,
    SCENARIO_DIR,
    Params,
    Zone,
    load_params,
    simulate,
    true_edge,
    zones_from_json,
)

TUNING_DIR = DATA_DIR / "tuning"
OUT_PATH = DATA_DIR / "v3b2_loso.json"
JOBS_DIR = DATA_DIR.parents[1] / "raw" / "v3" / "loso_jobs"  # per-job results (git-ignored); the summary is committed
SURVEYS = ("sanriku2026", "seen_aomori2025", "seen_kamchatka_cao2025", "shingu2025")
SHORT = {"sanriku2026": "Sanriku", "seen_aomori2025": "Aomori", "seen_kamchatka_cao2025": "Kamchatka",
         "shingu2025": "Shingu"}
CANDIDATES = {
    "C1": {},
    "C2a": {"shake": "floor"},
    "C2b": {"shake": "shift"},
    "C3": {"re": True},
    "C4": {"access": True},
    "C5": {"region": True},
}
EXTRA_PARAMS = {"C0": 0, "C1": 0, "C2a": 1, "C2b": 1, "C3": 1, "C4": 1, "C5": 1}
BARS = {"S1": 7.0, "S2": 10.0, "S3": 10.0, "S4": 10.0}
STATS = ("S1", "S2", "S3", "S4")
GROUPS = {"sanriku2026": "NE", "shingu2025": "other"}  # the seen scenarios carry their own groups
W_STD_REF = 0.318486  # Sanriku's zone mix (v3b1_facts.json), used for g_L as in v3b-1
FIT_N = C.FIT_N
FIT_SEED = C.FIT_SEED
PRED_N = 30000
PRED_SEED = 20261224
S3_EDGE = true_edge(10, True, "heaping")  # 12.5: "0-10 min" and "under 15 min" under heaping
MEASUREMENT = "heaping"
Z_CLEAR = 1.96
PASS_BASES = (150, 332, 1000, 4300)


# ---------------------------------------------------------------- data


@dataclass
class Survey:
    id: str
    zones: list[Zone]
    s1_cells: list[tuple[int | None, float, float]]  # (zone index or None for all, count, n)
    s1: tuple[float, float]
    warn: tuple[float, float] | None
    order: tuple[float, float] | None
    car: tuple[float, float] | None
    bins: list[tuple[str, list[float], np.ndarray]]  # (walk | car | all, true upper edges, counts)
    cong: list[tuple[str, float, float]]  # (car | all | noncar, count, n): fit targets
    s3: tuple[float, float] | None
    s4: tuple[str, float, float] | None  # (all | car, count, n): the scored S4 cell
    shaking: bool = False
    extra: dict = field(default_factory=dict)


def _bins_from_counts(bins: list[dict]) -> tuple[list[float], np.ndarray]:
    edges = []
    for b in bins:
        hi = b.get("hi")
        edges.append(math.inf if hi is None else true_edge(hi, bool(b.get("hi_inclusive", True)), MEASUREMENT))
    return edges, np.array([float(b["count"]) for b in bins])


def load_surveys(tuning_dir: Path = TUNING_DIR, scen_dir: Path = SCENARIO_DIR) -> dict[str, Survey]:
    t = {k: C.read_json(Path(tuning_dir) / f"{k}.json") for k in SURVEYS}
    facts = C.load_facts(Path(scen_dir) / "v3b1_facts.json")
    base = {k: zones_from_json(C.read_json(Path(scen_dir) / f"{k}.json")) for k in ("sanriku2026", "shingu2025")}
    base = C.apply_facts(base, facts)
    out = {}

    s = t["sanriku2026"]["items"]
    zs = [replace(z, group=GROUPS["sanriku2026"]) for z in base["sanriku2026"]]
    walk_e, walk_sh = C.binned(s["travel_time_walk"]["bins"], MEASUREMENT)
    car_e, car_sh = C.binned(s["travel_time_car"]["bins"], MEASUREMENT)
    nw, nc = s["travel_time_walk"]["n"], s["travel_time_car"]["n"]
    i10w, i10c = walk_e.index(S3_EDGE), car_e.index(S3_EDGE)
    s3_count = nw * walk_sh[i10w] / walk_sh.sum() + nc * car_sh[i10c] / car_sh.sum()
    cong = s["congestion_car"]
    out["sanriku2026"] = Survey(
        id="sanriku2026", zones=zs, s1_cells=[(None, s["evacuated"]["count"], s["evacuated"]["n"])],
        s1=(s["evacuated"]["count"], s["evacuated"]["n"]),
        warn=(s["received_warning"]["count"], s["received_warning"]["n"]),
        order=(s["received_order"]["count"], s["received_order"]["n"]),
        car=(float(s["mode"]["car_count"]), float(s["mode"]["n"])),
        bins=[("walk", walk_e, nw * walk_sh / walk_sh.sum()), ("car", car_e, nc * car_sh / car_sh.sum())],
        cong=[("car", cong["shares"]["yes"] * cong["n"], float(cong["n"]))],
        s3=(s3_count, float(nw + nc)), s4=("car", cong["shares"]["yes"] * cong["n"], float(cong["n"])), shaking=True)

    s = t["shingu2025"]["items"]
    zs = [replace(z, group=GROUPS["shingu2025"]) for z in base["shingu2025"]]
    row = s["evacuated_by_zone"]["rows"]["inside"]
    mrow = s["mode_by_zone"]["rows"]["inside"]
    cc = (float(s["congestion_car"]["count"]), float(s["congestion_car"]["n_derived"]))
    out["shingu2025"] = Survey(
        id="shingu2025", zones=zs, s1_cells=[(None, round(row["share"] * row["n"]), float(row["n"]))],
        s1=(round(row["share"] * row["n"]), float(row["n"])), warn=None, order=None,
        car=(round(mrow["shares"]["car"] * mrow["n"]), float(mrow["n"])), bins=[], cong=[("car", *cc)], s3=None,
        s4=("car", *cc), shaking=False)

    for k in ("seen_aomori2025", "seen_kamchatka_cao2025"):
        s = t[k]["items"]
        zs = zones_from_json(C.read_json(Path(scen_dir) / f"{k}.json"))
        e, cnt = _bins_from_counts(s["travel_time"]["bins"])
        i = e.index(S3_EDGE)
        ev = s["evacuated"]
        if "evacuated_by_prefecture" in s:
            names = [z.name for z in zs]
            cells = [(names.index(nm), float(r["count"]), float(r["n"]))
                     for nm, r in s["evacuated_by_prefecture"]["rows"].items()]
        else:
            cells = [(None, ev["count"], ev["n"])]
        ca = s["congestion_all"]
        cong = [("all", ca["count"], ca["n"])]
        if "congestion_car" in s:  # split into car users and the others, two independent cells
            cr = s["congestion_car"]
            cong = [("car", float(cr["count"]), float(cr["n"])),
                    ("noncar", ca["count"] - cr["count"], ca["n"] - cr["n"])]
        out[k] = Survey(
            id=k, zones=zs, s1_cells=cells, s1=(ev["count"], ev["n"]),
            warn=(s["received_warning"]["count"], s["received_warning"]["n"]),
            order=(s["received_order"]["count"], s["received_order"]["n"]),
            car=(s["mode"]["car_count"], s["mode"]["n"]), bins=[("all", e, cnt)], cong=cong,
            s3=(float(cnt[i]), float(cnt.sum())), s4=("all", ca["count"], ca["n"]),
            shaking=bool(t[k]["event"]["shaking"]))
    # Aomori's departure clock (23:20-29, 23:30-39, ... after the 23:15:09 origin): a reported check, not fitted
    dc = t["seen_aomori2025"]["items"]["departure_clock"]["counts"]
    known = [v for kk, v in dc.items() if "覚えてない" not in kk]
    cum = np.cumsum(known) / sum(known)
    out["seen_aomori2025"].extra = {"departure_edges": [14.85, 24.85, 34.85, 44.85, 404.85],
                                    "departure_cdf_observed": [round(float(x), 4) for x in cum[:5]],
                                    "departure_n": float(sum(known))}
    return out


def sanriku_ratio(t_sanriku: dict) -> float:
    """q_warning-only / q_order from sanriku2026's split, as v3b-1 (calibrate.fit_participation)."""
    s = t_sanriku["items"]
    q_o0 = s["evacuated_given_order"]["share"]
    n_ord = s["received_order"]["count"]
    q_w0 = (s["evacuated"]["count"] - q_o0 * n_ord) / (s["received_warning"]["count"] - n_ord)
    return q_w0 / q_o0


# ---------------------------------------------------------------- pooling


def pool(cells: list[tuple[float, float]], random_effects: bool) -> dict:
    """Fixed-effect (inverse variance) or DerSimonian-Laird pooling of proportions on the logit."""
    if len(cells) == 1 or not random_effects:
        y = np.array([logit(k / n) for k, n in cells])
        v = np.array([1.0 / k + 1.0 / (n - k) for k, n in cells])
        w = 1.0 / v
        m = float((w * y).sum() / w.sum())
        return {"p": float(expit(m)), "tau2": 0.0}
    r = C.pooled_logit(cells)
    return {"p": r["p"], "tau2": r["tau2"]}


def dl_tau_points(cells: list[tuple[float, float]]) -> float:
    """Between-survey SD of a proportion in points (DerSimonian-Laird tau on the logit, at the pooled share)."""
    if len(cells) < 2:
        return 0.0
    r = C.pooled_logit(cells)
    p = r["p"]
    return 100.0 * p * (1 - p) * math.sqrt(r["tau2"])


# ---------------------------------------------------------------- model statistics


def _below(res, p: Params, edges: list[float]) -> dict:
    """Per evacuee: weight, car probability, report-below probabilities by mode, congestion probabilities."""
    from .behaviour import p_report_below

    m = res.evac
    pc = res.p_car[m]
    W = res.link_delay_min[m]
    plink = expit((W - p.w0_min) / p.s_w_min) if p.s_w_min > 0 else (W > p.w0_min) * 1.0
    a = p.t_access_min
    walk = [p_report_below(res.walk_min[m] + a, e, p.s_report_min) for e in edges]
    car = [p_report_below(res.car_free_min[m] + W + a, e, p.s_report_min) for e in edges]
    return {"w": res.weight[m], "pc": pc, "plink": plink, "walk": walk, "car": car, "zone": res.zone[m]}


def survey_model(sv: Survey, p: Params, n: int, seed: int, edges: list[float] | None = None) -> dict:
    """Model statistics of a survey's scenario: S1 (pooled and by zone), car share, congestion by kind, the share
    below every edge by kind, the S3 share and the order receipt."""
    res = simulate(sv.zones, p, n_per_zone=n, seed=seed)
    edges = sorted(set([S3_EDGE] + list(edges or [])))
    b = _below(res, p, edges)
    w, pc = b["w"], b["pc"]
    we = w.sum()
    out = {"S1": float((res.weight * res.evac).sum() / res.weight.sum()),
           "S1_zone": [float(res.evac[res.zone == i].mean()) for i in range(len(sv.zones))],
           "order_receipt": float((res.weight * res.order_held).sum() / res.weight.sum())}
    if we <= 0:
        return out
    out["car"] = float((w * pc).sum() / we)
    out["cong"] = {"car": float((w * pc * b["plink"]).sum() / (w * pc).sum()),
                   "noncar": float((w * (1 - pc) * p.v_seen_walk * b["plink"]).sum() / (w * (1 - pc)).sum()),
                   "all": float((w * (pc + (1 - pc) * p.v_seen_walk) * b["plink"]).sum() / we)}
    out["below"] = {}
    for i, e in enumerate(edges):
        out["below"][e] = {"walk": float((w * (1 - pc) * b["walk"][i]).sum() / (w * (1 - pc)).sum()),
                           "car": float((w * pc * b["car"][i]).sum() / (w * pc).sum()),
                           "all": float((w * (pc * b["car"][i] + (1 - pc) * b["walk"][i])).sum() / we)}
    out["S2"] = out["car"]
    out["S3"] = out["below"][S3_EDGE]["all"]
    if sv.s4 is not None:
        out["S4"] = out["cong"][sv.s4[0]]
    if sv.extra.get("departure_edges"):
        t = res.t_depart[res.evac]
        ww = res.weight[res.evac]
        out["departure_cdf"] = [float((ww * (t < x)).sum() / ww.sum()) for x in sv.extra["departure_edges"]]
    return out


def bin_probs(stats: dict, kind: str, edges: list[float]) -> np.ndarray:
    c = np.array([1.0 if not np.isfinite(e) else stats["below"][e][kind] for e in edges])
    return np.diff(np.concatenate([[0.0], np.minimum(c, 1.0)]))


# ---------------------------------------------------------------- recipe G


def _participation_params(base: Params, q_o: float, ratio: float) -> Params:
    q_w = ratio * q_o
    return replace(base, q_order=q_o, q_info=(0.0, C.K_ADV * q_w, q_w, q_w))


def fit_participation(cand: str, train: list[Survey], base: Params, ratio: float, n: int, seed: int) -> tuple[
        Params, dict]:
    spec = CANDIDATES[cand]

    def params_of(th) -> Params:
        p = _participation_params(base, float(expit(th[0])), ratio)
        if spec.get("shake") == "floor":
            p = replace(p, q_shake=float(expit(th[1])))
        elif spec.get("shake") == "shift":
            p = replace(p, beta_shake=float(th[1]))
        elif spec.get("region"):
            p = replace(p, beta_other=float(th[1]))
        return p

    def s1_of(p: Params) -> dict[str, list[float]]:
        return {sv.id: _s1_cells(sv, p, n, seed) for sv in train}

    if spec.get("re"):
        ys = {sv.id: (logit(sv.s1[0] / sv.s1[1]), 1.0 / sv.s1[0] + 1.0 / (sv.s1[1] - sv.s1[0])) for sv in train}

        def nll(th):
            p = params_of(th[:1])
            tau2 = math.exp(2 * th[1])
            ll = 0.0
            for sv in train:
                m = logit(min(max(_s1_pooled(sv, p, n, seed), 1e-6), 1 - 1e-6))
                y, v = ys[sv.id]
                ll += norm.logpdf(y, m, math.sqrt(v + tau2))
            return -ll

        best = None
        for t0 in (-3.0, -1.5, -0.5):
            r = minimize(nll, x0=[logit(base.q_order), t0], method="Nelder-Mead",
                         options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
            if best is None or r.fun < best.fun:
                best = r
        p = params_of(best.x[:1])
        info = {"q_order": p.q_order, "tau_logit": math.exp(best.x[1]), "nll": float(best.fun)}
        return p, info

    def nll(th):
        p = params_of(th)
        ll = 0.0
        for sv in train:
            for (_, k, nn), m in zip(sv.s1_cells, _s1_cells(sv, p, n, seed), strict=True):
                m = min(max(m, 1e-9), 1 - 1e-9)
                ll += k * math.log(m) + (nn - k) * math.log(1 - m)
        return -ll

    if spec.get("shake") or spec.get("region"):
        best = None
        x1 = logit(0.05) if spec.get("shake") == "floor" else 0.0
        for x0 in ([logit(base.q_order), x1], [logit(base.q_order) - 0.5, x1 + 0.5]):
            r = minimize(nll, x0=x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
            if best is None or r.fun < best.fun:
                best = r
        p = params_of(best.x)
        info = {"q_order": p.q_order, "nll": float(best.fun), "q_shake": p.q_shake, "beta_shake": p.beta_shake,
                "beta_other": p.beta_other}
    else:
        r = minimize_scalar(lambda x: nll([x]), bounds=(logit(0.02), logit(0.98)), method="bounded",
                            options={"xatol": 1e-5})
        p = params_of([r.x])
        info = {"q_order": p.q_order, "nll": float(r.fun)}
    info["s1_fit"] = {sv.id: [round(x, 4) for x in s] for sv, s in zip(train, s1_of(p).values(), strict=True)}
    return p, info


def _s1_cells(sv: Survey, p: Params, n: int, seed: int) -> list[float]:
    res = simulate(sv.zones, p, n_per_zone=n, seed=seed)
    out = []
    for zi, _, _ in sv.s1_cells:
        sel = slice(None) if zi is None else (res.zone == zi)
        if zi is None:
            out.append(float((res.weight * res.evac).sum() / res.weight.sum()))
        else:
            out.append(float(res.evac[sel].mean()))
    return out


def _s1_pooled(sv: Survey, p: Params, n: int, seed: int) -> float:
    res = simulate(sv.zones, p, n_per_zone=n, seed=seed)
    return float((res.weight * res.evac).sum() / res.weight.sum())


MQ_NAMES = ("dist_mu", "dist_sigma", "mode_a", "mode_b", "t_clear_min", "sigma_link")


def _theta_to(th, access: bool) -> dict:
    d = C._theta_to(th[:6])
    if access:
        d["t_access_min"] = float(math.exp(th[6]))
    return d


def fit_mode_queue(cand: str, train: list[Survey], base: Params, n: int, seed: int, maxiter: int) -> tuple[
        Params, dict]:
    access = bool(CANDIDATES[cand].get("access"))
    edges = sorted({e for sv in train for _, ee, _ in sv.bins for e in ee if np.isfinite(e)})

    def nll(th) -> float:
        p = replace(base, **_theta_to(th, access))
        ll = 0.0
        for sv in train:
            st = survey_model(sv, p, n, seed, edges)
            if "car" not in st:
                return 1e12
            if sv.car is not None:
                pc = min(max(st["car"], 1e-9), 1 - 1e-9)
                ll += sv.car[0] * math.log(pc) + (sv.car[1] - sv.car[0]) * math.log(1 - pc)
            for kind, ee, cnt in sv.bins:
                pb = bin_probs(st, kind, ee)
                ll += float((cnt * np.log(np.maximum(pb, 1e-12))).sum())
            for kind, k, nn in sv.cong:
                c = min(max(st["cong"][kind], 1e-9), 1 - 1e-9)
                ll += k * math.log(c) + (nn - k) * math.log(1 - c)
        return -ll

    th0 = C._to_theta(base) + ([math.log(2.0)] if access else [])
    r = minimize(nll, x0=th0, method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": maxiter, "maxfev": maxiter * 2, "adaptive": True})
    p = replace(base, **_theta_to(r.x, access))
    return p, {"nll": float(r.fun), "nfev": int(r.nfev), "converged": bool(r.success),
               "theta": {k: getattr(p, k) for k in MQ_NAMES + (("t_access_min",) if access else ())}}


def fit(cand: str, train_ids: list[str], n: int = FIT_N, seed: int = FIT_SEED, maxiter: int = 1500,
        ratio: float | None = None, surveys: dict | None = None) -> tuple[Params, dict]:
    """Recipe G on the training surveys: receipts, participation (with the candidate's term), then distance, mode and
    road load (with C4's offset)."""
    sv_all = surveys or load_surveys()
    train = [sv_all[k] for k in train_ids]
    t = C.load_tuning()
    t_s = C.read_json(TUNING_DIR / "sanriku2026.json")
    ratio = sanriku_ratio(t_s) if ratio is None else ratio
    dep = C.fit_departure(t["miyagi2025"], MEASUREMENT)
    re_ = bool(CANDIDATES[cand].get("re"))
    warn = pool([sv.warn for sv in train if sv.warn], re_)
    order = pool([sv.order for sv in train if sv.order], re_)
    ch = t["chile2010"]["items"]
    r3, rho3 = ch["heard_major_warning"]["share"], ch["heard_order_or_recommendation"]["share"]
    reach = (0.0, warn["p"], warn["p"], r3)
    cover = (0.0, 0.0, order["p"], rho3)
    start = load_params(PARAMS_V3B1_PATH)
    base = replace(start, dep_c=dep["dep_c"], dep_k=dep["dep_k"], dep_scale_min=dep["dep_scale_min"], reach=reach,
                   cover=cover, order_receipt=C.order_receipt_for({"cover": cover}, W_STD_REF, W_STD_REF),
                   q_shake=0.0, beta_shake=0.0, beta_other=0.0, t_access_min=0.0)
    t0 = time.time()
    p, part = fit_participation(cand, train, base, ratio, n, seed)
    t1 = time.time()
    p, mq = fit_mode_queue(cand, train, p, n, seed, maxiter)
    info = {"candidate": cand, "train": train_ids, "ratio": ratio, "receipts": {"warning": warn, "order": order},
            "participation": part, "mode_queue": mq, "seconds": {"participation": round(t1 - t0, 1),
                                                                 "mode_queue": round(time.time() - t1, 1)}}
    return p, info


# ---------------------------------------------------------------- predictions and scores


def observed(sv: Survey) -> dict:
    o = {"S1": sv.s1}
    if sv.car:
        o["S2"] = sv.car
    if sv.s3:
        o["S3"] = sv.s3
    if sv.s4:
        o["S4"] = sv.s4[1:]
    return o


def predict(sv: Survey, p: Params, n: int = PRED_N, seed: int = PRED_SEED) -> dict:
    st = survey_model(sv, p, n, seed)
    pred = {k: st[k] for k in STATS if k in st and k in observed(sv)}
    pred["S1_zone"] = st["S1_zone"]
    pred["order_receipt"] = st["order_receipt"]
    pred["warning_reach"] = p.reach[2]
    if "departure_cdf" in st:
        pred["departure_cdf"] = st["departure_cdf"]
    return pred


def run_job(cand: str, left_out: str, n: int, maxiter: int, ratio: float | None = None, tag: str = "") -> dict:
    sv = load_surveys()
    train = [k for k in SURVEYS if k != left_out]
    p, info = fit(cand, train, n=n, maxiter=maxiter, ratio=ratio, surveys=sv)
    pred = predict(sv[left_out], p)
    out = {"candidate": cand, "left_out": left_out, "tag": tag, "params": p.to_json(), "fit": info,
           "prediction": pred}
    return out


def c0_predictions(surveys: dict) -> dict:
    p = load_params(PARAMS_V3B1_PATH)
    return {k: predict(sv, p) for k, sv in surveys.items()}


def _cells(surveys: dict, preds: dict[str, dict], folds: tuple[str, ...]) -> list[dict]:
    out = []
    for k in folds:
        obs = observed(surveys[k])
        for s in STATS:
            if s not in obs or s not in preds[k]:
                continue
            c, n = obs[s]
            out.append({"survey": k, "stat": s, "pred": 100 * preds[k][s], "obs": 100 * c / n, "n": n,
                        "se": 100 * math.sqrt((c / n) * (1 - c / n) / n), "bar": BARS[s]})
    return out


def score(cells: list[dict]) -> dict:
    for c in cells:
        c["err"] = c["pred"] - c["obs"]
        c["within"] = bool(abs(c["err"]) <= c["bar"])
    return {"S": float(sum((c["err"] / c["bar"]) ** 2 for c in cells)), "within": sum(c["within"] for c in cells),
            "cells": len(cells)}


def taus(surveys: dict) -> dict[str, float]:
    """Each statistic's between-survey SD in points (DerSimonian-Laird over the four surveys' observed values)."""
    out = {}
    for s in STATS:
        cells = [observed(sv)[s] for sv in surveys.values() if s in observed(sv)]
        if s == "S4":  # the scored S4 mixes all evacuees and car users; tau over the same kind
            cells = [sv.s4[1:] for sv in surveys.values() if sv.s4 and sv.s4[0] == "all"]
        out[s] = dl_tau_points(cells)
    return out


def compare(ref_cells: list[dict], cand_cells: list[dict], tau: dict[str, float]) -> dict:
    """Candidate against reference on the same cells: D = S_ref - S_cand and its z under 'the reference is right in
    expectation' (errors N(0, SE^2 + tau^2))."""
    key = {(c["survey"], c["stat"]): c for c in ref_cells}
    d = m = v = 0.0
    for c in cand_cells:
        r = key[(c["survey"], c["stat"])]
        b = c["bar"]
        delta = c["pred"] - r["pred"]
        d += (r["err"] ** 2 - c["err"] ** 2) / b ** 2
        m += delta ** 2 / b ** 2
        v += 4 * delta ** 2 * (r["se"] ** 2 + tau[c["stat"]] ** 2) / b ** 4
    z = (d + m) / math.sqrt(v) if v > 0 else 0.0
    return {"D": d, "z": z, "clear": bool(d > 0 and z > Z_CLEAR)}


def pass_probability(errors: dict[str, list[tuple[float, float]]], s1_share: float, s2_share: float,
                     recall: float = 784 / 1012, bases=PASS_BASES, tau_only: dict[str, float] | None = None,
                     shares: dict[str, float] | None = None) -> dict:
    """P(all four within their bars) on a fresh survey. errors[stat] = [(error, SE of that left-out cell)]. Bias =
    mean error; tau_e^2 = max(0, mean(e^2) - bias^2 - mean(SE^2)). With tau_only, bias 0 and the given tau (ceiling).
    Bases: in-zone n; S2 and S4 on the evacuees (n x S1), S3 on those who recall (x recall)."""
    shares = shares or {}
    out = {}
    for n_in in bases:
        n_ev = n_in * s1_share
        nb = {"S1": n_in, "S2": n_ev, "S3": n_ev * recall, "S4": n_ev}
        rows = {}
        total = 1.0
        for s in STATS:
            p = shares.get(s, 0.5)
            se_new = 100 * math.sqrt(p * (1 - p) / nb[s])
            if tau_only is not None:
                bias, tau2 = 0.0, tau_only[s] ** 2
            else:
                e = errors.get(s, [])
                if not e:
                    continue
                arr = np.array([x for x, _ in e])
                se2 = np.array([y ** 2 for _, y in e])
                bias = float(arr.mean())
                tau2 = max(0.0, float((arr ** 2).mean() - bias ** 2 - se2.mean()))
            sd = math.sqrt(tau2 + se_new ** 2)
            b = BARS[s]
            pp = float(norm.cdf((b - bias) / sd) - norm.cdf((-b - bias) / sd))
            rows[s] = {"bias": round(bias, 2), "tau": round(math.sqrt(tau2), 2), "se_new": round(se_new, 2),
                       "p_within": round(pp, 3)}
            total *= pp
        out[n_in] = {"rows": rows, "p_all": round(total, 3)}
    return out


# ---------------------------------------------------------------- summary


def _n_train(surveys: dict, stat: str, train: list[str]) -> float:
    return float(sum(observed(surveys[k])[stat][1] for k in train if stat in observed(surveys[k])))


def _log_scores(cells: list[dict], surveys: dict, train_of: dict[str, list[str]], tau_of=None) -> float:
    """Mean predictive log density (normal, points): left-out sampling at the model share, plus the training
    sampling of the same statistic, plus tau^2 (C3)."""
    tot = 0.0
    for c in cells:
        p = min(max(c["pred"] / 100, 1e-4), 1 - 1e-4)
        v = 1e4 * p * (1 - p) * (1 / c["n"] + 1 / max(_n_train(surveys, c["stat"], train_of[c["survey"]]), 1.0))
        if tau_of is not None:
            v += tau_of(c) ** 2
        c["pred_sd"] = math.sqrt(v)
        c["log_score"] = float(norm.logpdf(c["err"], 0.0, c["pred_sd"]))
        tot += c["log_score"]
    return tot / max(len(cells), 1)


def summarise(tag: str = "", out_path: Path = OUT_PATH) -> dict:
    surveys = load_surveys()
    folds = SURVEYS
    seen = ("seen_aomori2025", "seen_kamchatka_cao2025")
    tau = taus(surveys)
    jobs = {}
    for cand in CANDIDATES:
        jobs[cand] = {}
        for f in folds:
            path = _job_path(cand, f, tag)
            if path.exists():
                jobs[cand][f] = json.loads(path.read_text())
    c0 = c0_predictions(surveys)
    res = {"tau_points": {k: round(v, 2) for k, v in tau.items()}, "candidates": {}, "comparisons": {},
           "note": "C0 is in sample on sanriku2026 and shingu2025 (v3b-1 was fitted to them)"}
    c0_cells_all = _cells(surveys, c0, folds)
    score(c0_cells_all)
    _log_scores(c0_cells_all, surveys, {k: ["sanriku2026", "shingu2025"] for k in folds})
    c0_cells = [c for c in c0_cells_all if c["survey"] in seen]
    res["candidates"]["C0"] = {"cells": c0_cells_all, "score_seen": score(c0_cells),
                               "log_score_seen": float(np.mean([c["log_score"] for c in c0_cells])),
                               "kamchatka_s1_by_prefecture": [round(100 * x, 2) for x in
                                                              c0["seen_kamchatka_cao2025"]["S1_zone"]],
                               "aomori_departure_cdf": c0["seen_aomori2025"].get("departure_cdf")}
    cells_of = {"C0": c0_cells}
    for cand, jj in jobs.items():
        if len(jj) < len(folds):
            continue
        preds = {f: jj[f]["prediction"] for f in folds}
        cells = _cells(surveys, preds, folds)
        sc = score(cells)
        train_of = {f: [k for k in folds if k != f] for f in folds}
        tau_of = None
        if CANDIDATES[cand].get("re"):
            tl = {f: jj[f]["fit"]["participation"]["tau_logit"] for f in folds}
            fold_tau = {f: taus({k: surveys[k] for k in train_of[f]}) for f in folds}

            def tau_of(c, tl=tl, fold_tau=fold_tau):
                if c["stat"] == "S1":
                    p = c["pred"] / 100
                    return 100 * p * (1 - p) * tl[c["survey"]]
                return fold_tau[c["survey"]][c["stat"]]
        ls = _log_scores(cells, surveys, train_of, tau_of)
        cells_of[cand] = cells
        res["candidates"][cand] = {
            "cells": cells, "score_all": sc, "score_seen": score([c for c in cells if c["survey"] in seen]),
            "log_score_all": ls, "log_score_seen": float(np.mean([c["log_score"] for c in cells
                                                                   if c["survey"] in seen])),
            "kamchatka_s1_by_prefecture": [round(100 * x, 2) for x in preds["seen_kamchatka_cao2025"]["S1_zone"]],
            "aomori_departure_cdf": preds["seen_aomori2025"].get("departure_cdf"),
            "fits": {f: {"participation": jj[f]["fit"]["participation"], "receipts": jj[f]["fit"]["receipts"],
                         "mode_queue": jj[f]["fit"]["mode_queue"], "wall_s": jj[f].get("wall_s")} for f in folds}}
    for cand, cells in cells_of.items():
        if cand == "C0":
            continue
        cs = [c for c in cells if c["survey"] in seen]
        res["comparisons"][f"{cand} vs C0 (Aomori, Kamchatka folds)"] = compare(c0_cells, cs, tau)
        if cand != "C1" and "C1" in cells_of:
            res["comparisons"][f"{cand} vs C1 (all folds)"] = compare(cells_of["C1"], cells, tau)
    winners = []
    for cand in cells_of:
        if cand == "C0":
            continue
        ok = res["comparisons"][f"{cand} vs C0 (Aomori, Kamchatka folds)"]["clear"]
        if cand != "C1":
            ok = ok and res["comparisons"].get(f"{cand} vs C1 (all folds)", {}).get("clear", False)
        if ok:
            winners.append(cand)
    winners.sort(key=lambda k: (EXTRA_PARAMS[k], -res["comparisons"][f"{k} vs C0 (Aomori, Kamchatka folds)"]["D"]))
    res["winners"] = winners
    res["kept"] = winners[0] if winners else "C0"
    # chance of passing a fresh survey with the unchanged bars
    pooled = {s: pool([observed(sv)[s] for sv in surveys.values() if s in observed(sv)], True)["p"] for s in STATS}
    pooled["S4"] = pool([sv.s4[1:] for sv in surveys.values() if sv.s4 and sv.s4[0] == "all"], True)["p"]
    res["pass_probability"] = {"shares_for_new_se": {k: round(v, 4) for k, v in pooled.items()}}
    for cand in [res["kept"]] + (["C1"] if res["kept"] != "C1" and "C1" in cells_of else []):
        cells = cells_of[cand]
        errs = {s: [(c["err"], c["se"]) for c in cells if c["stat"] == s] for s in STATS}
        res["pass_probability"][cand] = pass_probability(errs, pooled["S1"], pooled["S2"], shares=pooled)
        by = {}
        for c in cells:
            by.setdefault(c["survey"], []).append(c["within"])
        res["pass_probability"][cand]["folds_all_within"] = {k: all(v) for k, v in by.items()}
    res["pass_probability"]["ceiling_right_on_average"] = pass_probability({}, pooled["S1"], pooled["S2"],
                                                                         tau_only=tau, shares=pooled)
    # sensitivity: S2's between-survey spread is largely Kanagawa's urban sample, which the census car shift explains
    res["pass_probability"]["ceiling_if_covariates_explain_S2"] = pass_probability(
        {}, pooled["S1"], pooled["S2"], tau_only={**tau, "S2": 0.0}, shares=pooled)
    res["pass_probability"]["sampling_only"] = pass_probability({}, pooled["S1"], pooled["S2"],
                                                                tau_only={s: 0.0 for s in STATS}, shares=pooled)
    out_path.write_text(json.dumps(C._jsonable(res), indent=1, ensure_ascii=False) + "\n")
    return res


def print_summary(res: dict) -> None:
    print("tau (points):", res["tau_points"])
    for cand, d in res["candidates"].items():
        cells = d["cells"]
        row = "  ".join(f"{SHORT[c['survey']][:3]}-{c['stat']} {c['pred']:5.1f}/{c['obs']:5.1f} ({c['err']:+5.1f})"
                        for c in cells)
        sc = d.get("score_all", d.get("score_seen"))
        print(f"{cand}: S={sc['S']:.2f} within {sc['within']}/{sc['cells']}  seen S={d['score_seen']['S']:.2f}")
        print("   " + row)
    for k, v in res["comparisons"].items():
        print(f"{k}: D={v['D']:+.3f} z={v['z']:+.2f} clear={v['clear']}")
    print("winners:", res["winners"], "kept:", res["kept"])
    for k, v in res["pass_probability"].items():
        if k == "shares_for_new_se":
            continue
        print(k, {n: d["p_all"] for n, d in v.items() if isinstance(d, dict) and "p_all" in d},
              v.get("folds_all_within", ""))


# ---------------------------------------------------------------- driver


def _job_path(cand: str, left_out: str, tag: str) -> Path:
    return JOBS_DIR / f"{cand}__{left_out}{('__' + tag) if tag else ''}.json"


def _run_and_save(args) -> str:
    cand, left_out, n, maxiter, ratio, tag = args
    t0 = time.time()
    out = run_job(cand, left_out, n, maxiter, ratio, tag)
    out["wall_s"] = round(time.time() - t0, 1)
    path = _job_path(cand, left_out, tag)
    path.write_text(json.dumps(C._jsonable(out), indent=1) + "\n")
    return str(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    ap.add_argument("--folds", default=",".join(SURVEYS))
    ap.add_argument("--n", type=int, default=FIT_N)
    ap.add_argument("--maxiter", type=int, default=1500)
    ap.add_argument("--ratio", type=float, default=None, help="sensitivity: fixed order/warning-only cue ratio")
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    if a.summarise:
        print_summary(summarise(a.tag, OUT_PATH if not a.tag else OUT_PATH.with_name(f"v3b2_loso_{a.tag}.json")))
        return
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(c, f, a.n, a.maxiter, a.ratio, a.tag) for c in a.candidates.split(",") for f in a.folds.split(",")
            if not _job_path(c, f, a.tag).exists()]
    print(f"{len(jobs)} jobs, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_run_and_save, j): j for j in jobs}
        for f in as_completed(futs):
            print("done", futs[f][:2], f.result(), flush=True)


if __name__ == "__main__":
    main()
