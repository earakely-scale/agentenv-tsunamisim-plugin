#!/usr/bin/env python3
"""Calibrate the station discrepancy (src/tsunamisim_v2/discrepancy.py) from M1a's residuals on cleaned records.

    v2_discrepancy.py fit --residuals runs/v2/m1/residuals_m1a.npz --summary data/v2/m1/residuals_m1a_summary.json

writes data/v2/discrepancy/discrepancy.json. Steps (docs/v2/oracle.md, "Station discrepancy"):

1. Arrival shift at DARTs: tau sd = r_tau x travel time, r_tau the zero-mean Gaussian maximum-likelihood fit of
   M1a's 41 far-field arrival residuals (dt / T).
2. DART amplitude and timing coefficients and the additive residual, jointly: the profiles (c0, c1, e0, e1,
   kappa0, kappa1), the block correlation rho and the residual's correlation time xi_efold by type-II maximum
   likelihood on the 37 held-out DARTs' windows [onset - 10, onset + 120] min (cleaned observed vs M1a model, each
   station's own noise sd), the shift integrated out with step 1's prior, with the oracle's own Kalman filter.
3. Matching on the lead's metric: the first-wave terms (c0, e0, kappa0) are scaled together so the world's
   first-wave peak ratio (peak |x'| over peak |x| in [onset - 5, onset + 35], plus the station's noise) has the
   cleaned M1a held-out spread (sd of ln) on the DARTs with first-wave SNR >= SNR_MIN, and the later terms (c1, e1,
   kappa1, rho, xi_efold) are refitted by type-II likelihood given them. Below that SNR the cleaned metric's spread
   is mostly the record's noise, which the world has on its own (real backgrounds and the emulator's noise), so it
   is reported, not matched.
4. Gauges (1-min gauges of the M1a gauge criterion's pairs, first 4 h after onset): the shift's mean and sd are
   M1a's cross-correlation shifts of the well-correlated pairs (median and MAD-sd; the waveform likelihood alone
   cannot place them, as gauge residuals are mostly not timing); mu_a, the profiles, rho and xi_efold by type-II
   likelihood with the site term exp(eps), eps ~ N(0, 0.38^2), integrated by Gauss-Hermite. M1a's site factors are
   fitted on H2 ratios, so the whole perturbed series is then scaled by one factor that keeps the world's median H2
   against model x f_g at M1a's; the world's H2 spread is reported beside M1a's LOEO gauge pairs (K, kappa).
5. Checks: the world's residual rms over observed rms on M1's windows beside M1a's (0.85 at DARTs, 1.26 at gauges
   in M1's summary), recomputed here on the same records.

All M1a spreads include the published sources' own error, so they bound propagation error from above. The fit uses
them as they are (docs/v2/oracle.md says why); the file records the within/between-event split as a gauge of the
source part.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import truth as TR
from tsunamisim_v2 import discrepancy as Dz

OUT = ROOT / "data" / "v2" / "discrepancy" / "discrepancy.json"
SIGMA_SITE = 0.38
GH_N = 9
DART_TAU_CAP = 12
GAUGE_TAU_CAP = 15
GAUGE_FIT_MIN = 240
T1, T2 = 35.0, 70.0
SEED = 20261219
N_SIM = 400
SNR_MIN = 10.0
GAUGE_XCORR_MIN = 0.7
RESTART_GAIN = 0.1             # nats: Nelder-Mead restarts stop when one gains less (and terminates successfully)
MAX_RESTARTS = 8


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return p.name


# ---------------------------------------------------------------- inputs

def load_m1(npz: Path, summary: Path) -> dict:
    z = np.load(npz)
    S = json.loads(Path(summary).read_text())
    darts, gauges = [], []
    for d in S["darts"]:
        key = f"dart__{d['source']}__{d['station']}"
        if key + "__model" not in z.files:
            continue
        darts.append({**d, "t": z[key + "__t_min"].astype(np.float64), "obs": z[key + "__obs_clean"].astype(np.float64),
                      "model": z[key + "__model"].astype(np.float64)})
    for g in S["gauges"]:
        key = f"gauge__{g['source']}__{g['zone']}"
        if key + "__model" not in z.files:
            continue
        gauges.append({**g, "t": z[key + "__t_min"].astype(np.float64), "obs": z[key + "__obs_clean"].astype(np.float64),
                       "model": z[key + "__model"].astype(np.float64)})
    return {"darts": darts, "gauges": gauges, "arrivals": S["arrivals"], "summary": S}


def lattice(st: dict) -> dict:
    """A station's series on an integer-minute lattice (its own sample times moved by their fractional part)."""
    t = st["t"]
    frac = float(t[0] - math.floor(t[0]))
    k = np.rint(t - frac).astype(np.int64)
    ok = np.isfinite(st["obs"]) & np.isfinite(st["model"])
    K = int(k.max()) + 1
    X = np.zeros(K)
    X[k] = np.where(np.isfinite(st["model"]), st["model"], 0.0)
    return {"k": k, "ok": ok, "X": X, "K": K}


# ---------------------------------------------------------------- step 1

def fit_tau(arrivals: list[dict]) -> dict:
    dt = np.array([a["dt_model_minus_obs_s"] for a in arrivals]) / 60.0
    T = np.array([a["obs_travel_min"] for a in arrivals])
    r = math.sqrt(float(np.mean((dt / T) ** 2)))
    q = dt / T
    mad = 1.4826 * float(np.median(np.abs(q - np.median(q))))
    return {"n": int(dt.size), "r_tau": r, "r_tau_mad": mad, "dt_median_min": float(np.median(dt)),
            "dt_sd_min": float(np.std(dt)), "T_median_min": float(np.median(T))}


# ---------------------------------------------------------------- likelihood of one station

def station_ll(st: dict, p: Dz.ClassParams, scales=None, logw=None, inner: tuple | None = None) -> float:
    """log p(obs | model, discrepancy) for one station (white noise, its own sd); ``scales``: site factors to
    integrate over with log weights ``logw``."""
    L = st["_lat"]
    k, ok = L["k"], L["ok"]
    sel = ok.copy()
    if inner is not None:
        sel &= (k >= inner[0]) & (k <= inner[1])
    kk = k[sel][:, None]
    u = st["obs"][sel]
    sig = max(float(st["noise_sigma_m"]), 1e-3)
    T = Dz.arrival_index(L["X"][None, :])
    if scales is None:
        return float(Dz.station_loglik(L["X"][None, :], T, p, kk, np.array([1.0]), u, sig).sum())
    Xs = np.exp(np.asarray(scales))[:, None] * L["X"][None, :]
    inc = Dz.station_loglik(Xs, np.repeat(T, len(scales)), p, kk, np.array([1.0]), u, sig).sum(axis=1)
    tot = inc + logw
    mx = tot.max()
    return float(mx + math.log(np.exp(tot - mx).sum()))


def _params(theta: np.ndarray, base: dict, names: list[str]) -> Dz.ClassParams:
    kw = dict(base)
    for n, v in zip(names, theta, strict=True):
        if n == "rho":
            kw[n] = float(0.98 * np.tanh(v))
        elif n == "mu_tau":
            kw[n] = float(v)
        elif n == "tau_cap":
            kw[n] = int(v)
        else:
            kw[n] = float(np.exp(v))
    return Dz.ClassParams(**kw)


def fit_ml2(stations: list[dict], base: dict, names: list[str], x0: list[float], inner_fn, scales=None, logw=None,
            maxiter: int = 400) -> tuple[Dz.ClassParams, dict]:
    def nll(th):
        p = _params(th, base, names)
        return -sum(station_ll(st, p, scales, logw, inner_fn(st)) for st in stations)
    t0 = time.time()
    # Nelder-Mead, restarted with a fresh simplex from each result until a restart that terminates successfully gains
    # less than RESTART_GAIN nats (revision 1 of the gauge fit: one run had stopped at maxiter)
    x = np.asarray(x0, float)
    f_prev = nll(x)
    nfev, restarts, res = 1, [], None
    for r in range(MAX_RESTARTS):
        sim = np.vstack([x] + [x + 0.1 * np.eye(x.size)[j] for j in range(x.size)])
        res = optimize.minimize(nll, x, method="Nelder-Mead",
                                options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 0.05, "initial_simplex": sim})
        gain = f_prev - float(res.fun)
        nfev += int(res.nfev)
        restarts.append({"restart": r, "loglik": -float(res.fun), "gain": gain, "nfev": int(res.nfev),
                         "success": bool(res.success)})
        x, f_prev = res.x, float(res.fun)
        if res.success and gain < RESTART_GAIN:
            break
    p = _params(x, base, names)
    p0 = Dz.ClassParams(**{**p.to_json(), "c0": 0.0, "c1": 0.0, "e0": 0.0, "e1": 0.0, "kappa0": 0.0, "kappa1": 0.0})
    null = -sum(station_ll(st, p0, scales, logw, inner_fn(st)) for st in stations)
    return p, {"loglik": float(-f_prev), "loglik_no_modulation": float(-null), "n_eval": nfev,
               "converged": bool(restarts[-1]["success"] and restarts[-1]["gain"] < RESTART_GAIN),
               "restarts": restarts, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- simulation of the world on M1's model series

def world_series(rng, X: np.ndarray, p: Dz.ClassParams) -> np.ndarray:
    return Dz.apply(X, Dz.draw(rng, X, p))


def fw_spread(darts: list[dict], p: Dz.ClassParams, n_sim: int, seed: int) -> dict:
    """sd of ln(peak |x'| / peak |x|) on the first-wave windows, world draws (with each station's noise)."""
    rng = np.random.default_rng(seed)
    lr = []
    for st in darts:
        L = st["_lat"]
        a, b = st["first_wave_window_min"]
        frac = float(st["t"][0] - math.floor(st["t"][0]))
        w = (np.arange(L["K"]) >= round(a - frac)) & (np.arange(L["K"]) <= round(b - frac))
        pm = float(np.max(np.abs(L["X"][w])))
        sig = float(st["noise_sigma_m"])
        for _ in range(n_sim):
            xs = world_series(rng, L["X"], p) + rng.normal(0.0, sig, L["K"])
            lr.append(math.log(float(np.max(np.abs(xs[w]))) / pm))
    lr = np.asarray(lr)
    return {"sd_ln": float(np.std(lr)), "median_ratio": float(np.exp(np.median(lr))),
            "within_20pct": float(np.mean(np.abs(np.exp(lr) - 1.0) <= 0.2))}


def fw_observed(darts: list[dict]) -> dict:
    lr = []
    for st in darts:
        t = st["t"]
        a, b = st["first_wave_window_min"]
        w = (t >= a) & (t <= b) & np.isfinite(st["obs"])
        lr.append(math.log(float(np.max(np.abs(st["obs"][w]))) / float(np.max(np.abs(st["model"][w])))))
    lr = np.asarray(lr)
    return {"n": int(lr.size), "sd_ln": float(np.std(lr)), "median_ratio": float(np.exp(np.median(lr))),
            "within_20pct": float(np.mean(np.abs(np.exp(lr) - 1.0) <= 0.2)), "ln_ratio": lr.tolist()}


def h2(x: np.ndarray) -> float:
    return float(TR._window_stats(np.arange(x.size) * 60.0, x, 0.02)[0])


def gauge_observed(gauges: list[dict]) -> dict:
    lr = np.array([math.log(g["obs_H2_m"] / (g["model_H2_m"] * g["site_factor"])) for g in gauges
                   if g.get("model_H2_m")])
    return {"n": int(lr.size), "sd_ln": float(np.std(lr)), "median_ratio": float(np.exp(np.median(lr))),
            "K": float(np.exp(np.mean(lr)))}


def gauge_spread(gauges: list[dict], p: Dz.ClassParams, n_sim: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lr = []
    for st in gauges:
        X = st["_lat"]["X"]
        k0 = int(st["_lat"]["k"].min())
        h0 = h2(X[k0:])
        if h0 <= 0:
            continue
        for _ in range(n_sim):
            xs = math.exp(rng.normal(0.0, SIGMA_SITE)) * world_series(rng, X, p)
            lr.append(math.log(max(h2(xs[k0:]), 1e-6) / h0))
    lr = np.asarray(lr)
    return {"sd_ln": float(np.std(lr)), "median_ratio": float(np.exp(np.median(lr))), "K": float(np.exp(np.mean(lr)))}


def rms_ratio_observed(sts: list[dict]) -> dict:
    """M1a's residual rms over observed rms on each record's window (pooled over the records' samples)."""
    num = den = 0.0
    per = []
    for st in sts:
        ok = np.isfinite(st["obs"]) & np.isfinite(st["model"])
        r2 = float(np.sum((st["model"][ok] - st["obs"][ok]) ** 2))
        o2 = float(np.sum(st["obs"][ok] ** 2))
        num, den = num + r2, den + o2
        per.append(math.sqrt(r2 / o2) if o2 > 0 else float("nan"))
    return {"pooled": math.sqrt(num / den), "median": float(np.nanmedian(per)), "n": len(sts)}


def rms_ratio_world(sts: list[dict], p: Dz.ClassParams, n_sim: int, seed: int, site: bool = False) -> dict:
    """The same ratio in the world: model x against x' (+ the station's noise; times exp(eps) at gauges)."""
    rng = np.random.default_rng(seed)
    num = den = 0.0
    per = []
    for st in sts:
        L = st["_lat"]
        k = L["k"][L["ok"]]
        X = L["X"]
        sig = float(st.get("noise_sigma_m") or 0.0)
        r2 = o2 = 0.0
        for _ in range(n_sim):
            xs = world_series(rng, X, p)
            if site:
                xs = math.exp(rng.normal(0.0, SIGMA_SITE)) * xs
            obs = xs[k] + rng.normal(0.0, sig, k.size)
            r2 += float(np.sum((X[k] - obs) ** 2))
            o2 += float(np.sum(obs ** 2))
        num, den = num + r2, den + o2
        per.append(math.sqrt(r2 / o2) if o2 > 0 else float("nan"))
    return {"pooled": math.sqrt(num / den), "median": float(np.nanmedian(per)), "n": len(sts)}


def scaled(p: Dz.ClassParams, f: float, keys=("c0", "e0")) -> Dz.ClassParams:
    kw = p.to_json()
    for k in keys:
        kw[k] = kw[k] * f
    return Dz.ClassParams(**kw)


def match(spread_fn, p: Dz.ClassParams, target: float, keys, lo=0.2, hi=4.0) -> tuple[float, Dz.ClassParams, float]:
    """The factor on ``keys`` that gives the target (bisection on log f; spread_fn grows with f)."""
    fl, fh = math.log(lo), math.log(hi)
    for _ in range(12):
        fm = 0.5 * (fl + fh)
        s = spread_fn(scaled(p, math.exp(fm), keys))
        if s < target:
            fl = fm
        else:
            fh = fm
    f = math.exp(0.5 * (fl + fh))
    q = scaled(p, f, keys)
    return f, q, spread_fn(q)


def event_split(lr: np.ndarray, ev: list[str]) -> dict:
    """sd within events (pooled, dof-corrected) and between event means."""
    ev = np.asarray(ev)
    groups = [lr[ev == e] for e in sorted(set(ev))]
    ss = sum(float(((g - g.mean()) ** 2).sum()) for g in groups)
    dof = sum(g.size - 1 for g in groups)
    within = math.sqrt(ss / dof) if dof > 0 else float("nan")
    means = np.array([g.mean() for g in groups])
    return {"n_events": len(groups), "sd_within": within, "sd_between_means": float(np.std(means)),
            "per_event_sd": {e: float(g.std()) for e, g in zip(sorted(set(ev)), groups, strict=True)}}


# ---------------------------------------------------------------- fit

def cmd_fit(a) -> None:
    m1 = load_m1(Path(a.residuals), Path(a.summary))
    darts = [d for d in m1["darts"] if d.get("role", "held-out") == "held-out"]
    gauges = [g for g in m1["gauges"] if abs(float(g["sample_s"]) - 60.0) < 1e-6]
    for st in darts + gauges:
        st["_lat"] = lattice(st)
    tau = fit_tau(m1["arrivals"])
    print("tau", json.dumps(tau))

    # step 2: DARTs
    dbase = {"mu_tau": 0.0, "r_tau": tau["r_tau"], "tau_cap": DART_TAU_CAP, "t1": T1, "t2": T2,
             "c0": 0.0, "c1": 0.0, "e0": 0.0, "e1": 0.0, "rho": 0.0, "kappa0": 0.0, "kappa1": 0.0, "xi_efold": 2.0}
    names = ["c0", "c1", "e0", "e1", "rho", "kappa0", "kappa1", "xi_efold"]
    x0 = [math.log(0.15), math.log(1.0), math.log(0.2), math.log(1.0), 0.1, math.log(0.3), math.log(0.6),
          math.log(2.0)]
    dinner = (lambda st: (int(st["_lat"]["k"].min()), int(st["_lat"]["k"].max()) - DART_TAU_CAP))
    dsub = darts if a.n_dart <= 0 else darts[:a.n_dart]
    pd_ml, dinfo = fit_ml2(dsub, dbase, names, x0, dinner, maxiter=a.maxiter)
    print("dart ml2", pd_ml.to_json(), dinfo, flush=True)

    # step 3: match the first-wave spread
    obs = fw_observed(darts)
    hi = [d for d in darts if float(d["snr_first_wave"]) >= SNR_MIN]
    obs_hi = fw_observed(hi)
    split = event_split(np.asarray(obs["ln_ratio"]), [d["source"] for d in darts])
    split_hi = event_split(np.asarray(obs_hi["ln_ratio"]), [d["source"] for d in hi])
    # The first-wave terms (c0, e0, kappa0) keep the direction the free type-II fit gives them and are scaled so the
    # world's high-SNR peak spread equals the observed one; the later terms are then refitted. Unconstrained, the
    # likelihood puts more waveform error on the first wave than the peaks show.
    spread = lambda q: fw_spread(hi, q, a.n_sim, SEED)["sd_ln"]
    fkeys = ("c0", "e0", "kappa0")
    sd_ml_hi = spread(pd_ml)
    f1, q1, sd1 = match(spread, pd_ml, obs_hi["sd_ln"], fkeys, lo=1e-3, hi=4.0)
    print("first-wave factor", f1, sd_ml_hi, sd1, obs_hi["sd_ln"], flush=True)
    names2 = ["c1", "e1", "rho", "kappa1", "xi_efold"]
    x2 = [math.log(max(q1.c1, 0.02)), math.log(max(q1.e1, 0.02)), float(np.arctanh(min(max(q1.rho, 0.0) / 0.98, 0.95))),
          math.log(max(q1.kappa1, 0.02)), math.log(max(q1.xi_efold, 0.2))]
    pd, dinfo2 = fit_ml2(dsub, q1.to_json(), names2, x2, dinner, maxiter=a.maxiter)
    # the refit can move the first-wave spread a little (kappa1 and xi reach into the window): re-match once
    f2, pd, sd_fit = match(spread, pd, obs_hi["sd_ln"], fkeys, lo=0.25, hi=4.0)
    pd2 = pd
    fdart = {"direction": "free type-II fit", "factor_first": f1, "factor_rematch": f2,
             "world_hi_at_free_fit": sd_ml_hi}
    fw = {"world_ml2_hi": fw_spread(hi, pd_ml, a.n_sim, SEED), "world_final_hi": fw_spread(hi, pd, a.n_sim, SEED),
          "world_final_all": fw_spread(darts, pd, a.n_sim, SEED),
          "noise_only_all": fw_spread(darts, Dz.ClassParams(), a.n_sim, SEED),
          "noise_only_hi": fw_spread(hi, Dz.ClassParams(), a.n_sim, SEED)}
    nsr = max(a.n_sim // 20, 10)
    drms = {"observed": rms_ratio_observed(darts), "world": rms_ratio_world(darts, pd, nsr, SEED + 2),
            "world_without_residual": rms_ratio_world(darts, Dz.ClassParams(**{**pd.to_json(), "kappa0": 0.0,
                                                                                "kappa1": 0.0}), nsr, SEED + 2)}
    print("dart final", pd.to_json(), sd_fit, obs_hi["sd_ln"], json.dumps(fw), json.dumps(drms), flush=True)

    # step 4: gauges
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(GH_N)
    scales = SIGMA_SITE * gh_x
    logw = np.log(gh_w / gh_w.sum())
    shifts = np.array([g["shift_min"] for g in m1["gauges"] if (g.get("shift_xcorr") or 0.0) >= GAUGE_XCORR_MIN])
    g_mu = float(np.median(shifts))
    g_sd = 1.4826 * float(np.median(np.abs(shifts - g_mu)))
    gshift = {"n": int(shifts.size), "xcorr_min": GAUGE_XCORR_MIN, "median_min": g_mu, "mad_sd_min": g_sd,
              "sd_min": float(np.std(shifts))}
    gcap = min(GAUGE_TAU_CAP, math.ceil(2.5 * g_sd))
    gbase = {"mu_tau": g_mu, "s_tau": g_sd, "r_tau": 0.0, "tau_cap": gcap, "mu_a": 1.0, "t1": T1, "t2": T2,
             "c0": 0.0, "c1": 0.0, "e0": 0.0, "e1": 0.0, "rho": 0.0, "kappa0": 0.0, "kappa1": 0.0, "xi_efold": 3.6}
    gnames = ["mu_a", "c0", "c1", "e0", "e1", "rho", "kappa0", "kappa1", "xi_efold"]
    gx0 = [math.log(0.5), math.log(0.6), math.log(0.5), math.log(1.5), math.log(1.4), 0.1, math.log(0.5),
           math.log(0.5), math.log(3.6)]
    ginner = (lambda st: (int(st["_lat"]["k"].min()) + gcap + round(g_mu) + 3,
                          min(int(st["_lat"]["k"].min()) + GAUGE_FIT_MIN, int(st["_lat"]["k"].max()) - gcap)))
    gsub = gauges if a.n_gauge <= 0 else gauges[:a.n_gauge]
    pg_ml, ginfo = fit_ml2(gsub, gbase, gnames, gx0, ginner, scales=scales, logw=logw, maxiter=a.maxiter)
    print("gauge ml2", pg_ml.to_json(), ginfo, flush=True)
    # M1a's site factors are fitted on H2 ratios, so the world keeps their median: the whole perturbed series (mu_a
    # and the coefficients) is scaled by one factor, which is a change of the gauge factor, not of the waveform error
    gobs = gauge_observed(m1["gauges"])
    nsg = max(a.n_sim // 8, 20)
    gmed = lambda q: math.log(gauge_spread(gauges, q, nsg, SEED + 1)["median_ratio"])
    fgauge, pg, _ = match(gmed, pg_ml, math.log(gobs["median_ratio"]),
                          ("mu_a", "c0", "c1", "e0", "e1", "kappa0", "kappa1"), lo=0.2, hi=2.0)
    gworld_ml = gauge_spread(gauges, pg_ml, nsg, SEED + 1)
    gworld = gauge_spread(gauges, pg, nsg, SEED + 1)
    geps = gauge_spread(gauges, Dz.ClassParams(), nsg, SEED + 1)
    grms = {"observed": rms_ratio_observed(gauges), "world": rms_ratio_world(gauges, pg, nsr, SEED + 3, site=True),
            "world_without_residual": rms_ratio_world(gauges, Dz.ClassParams(**{**pg.to_json(), "kappa0": 0.0,
                                                                                 "kappa1": 0.0}), nsr, SEED + 3,
                                                      site=True)}
    print("gauge h2", json.dumps({"observed": gobs, "world_ml2": gworld_ml, "world": gworld, "eps_only": geps,
                                  "factor": fgauge, "rms_ratio": grms}), flush=True)

    doc = {
        "schema": "tsunamisim-v2-discrepancy/2", "version": Dz.VERSION, "block_min": Dz.BLOCK_MIN,
        "ramp_min": Dz.RAMP_MIN, "arrival_frac": Dz.ARRIVAL_FRAC, "env_half": Dz.ENV_HALF,
        "params": {"dart": pd.to_json(), "gauge": pg.to_json()},
        "sources": {"residuals": {"path": "runs/v2/m1/residuals_m1a.npz", "sha256": sha256_file(Path(a.residuals))},
                    "summary": {"path": "data/v2/m1/residuals_m1a_summary.json",
                                "sha256": sha256_file(Path(a.summary)),
                                "branch": "worktree-agent-a40655bb561c92204 (M1)"},
                    "run_tag": m1["summary"].get("run_tag"), "solver_version": m1["summary"].get("solver_version")},
        "fit": {
            "tau": tau,
            "dart_ml2": {"params": pd_ml.to_json(), **dinfo, "n_stations": len(dsub)},
            "dart_constrained": {"params": pd2.to_json(), **dinfo2},
            "dart_first_wave": {"snr_min": SNR_MIN,
                                "observed_all": {k: v for k, v in obs.items() if k != "ln_ratio"},
                                "observed_hi": {k: v for k, v in obs_hi.items() if k != "ln_ratio"},
                                "observed_event_split_all": split, "observed_event_split_hi": split_hi,
                                **fw, "first_wave_constraint": fdart},
            "dart_rms_ratio": drms,
            "gauge_shift": gshift,
            "gauge_ml2": {"params": pg_ml.to_json(), **ginfo, "n_stations": len(gsub),
                          "sigma_site": SIGMA_SITE},
            "gauge_h2": {"observed_loeo": gobs, "world_ml2": gworld_ml, "world": gworld, "eps_only": geps,
                         "scale_all": fgauge},
            "gauge_rms_ratio": grms,
            "settings": {"t1": T1, "t2": T2, "dart_tau_cap": DART_TAU_CAP, "gauge_tau_cap": GAUGE_TAU_CAP,
                         "gauge_fit_min": GAUGE_FIT_MIN, "n_sim": a.n_sim, "seed": SEED, "gh_n": GH_N, "snr_min": SNR_MIN},
        },
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n")
    print("wrote", _rel(out))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--residuals", required=True)
    f.add_argument("--summary", required=True)
    f.add_argument("--out", default=str(OUT))
    f.add_argument("--n-sim", type=int, default=N_SIM)
    f.add_argument("--maxiter", type=int, default=400)
    f.add_argument("--n-dart", type=int, default=0, help="debug: first n DARTs only")
    f.add_argument("--n-gauge", type=int, default=0, help="debug: first n gauges only")
    a = ap.parse_args(argv)
    {"fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
