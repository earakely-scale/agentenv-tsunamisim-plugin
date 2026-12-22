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

    v2_discrepancy.py fit-dart-v3 --residuals ... --summary ... [--base <the v2-disc-2 file>]

refits the DART class for v2-disc-3 (``cmd_fit_dart_v3``: the base series, the late mean and carma21's smooth
residual), keeping the base file's gauge class and shift.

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
V2_VERSION = "v2-disc-2"       # what ``fit`` makes (AR(1) residual, both classes)
V3_VERSION = "v2-disc-3"       # what ``fit-dart-v3`` makes from it (the DART class refitted)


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
    kw = {k: getattr(p, k) for k in Dz.PARAM_KEYS}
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
        "schema": "tsunamisim-v2-discrepancy/2", "version": V2_VERSION, "block_min": Dz.BLOCK_MIN,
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


# ---------------------------------------------------------------- v2-disc-3: the DART refit (fit-dart-v3)
#
# The DART class only; the gauge class, the arrival shift and the first-wave constraint's target are v2-disc-2's
# (read from --base). Two likelihoods, each for what it can see:
# - 5-min means (rows of W = 5 coefficients 1/W, sd sigma / sqrt(W)): the residual's shape and the later terms. The M1a
#   model's minute-scale content does not reach them, so they do not reward it.
# - 1-min samples (the oracle's own rows, as step 2): hf_keep, the share of that content the world keeps (it is
#   uncorrelated with the observed: late regression slope 0.008 on the < 5-min band, against 0.71 above 5 min).
# Then matchings on the lead's metrics, on the high-SNR stations: the first-wave terms on the first-wave spread (as
# step 3), and the late terms on the late wave's rms (world with each station's noise over observed: median 1) and its
# coherence with the model (correlation of the 5-min running means of the world, with noise, and of the model x:
# median as observed). The incoherent late terms (c1, e1, kappa1) are scaled together for the coherence and all four
# late terms for the rms. Under ML-II the incoherent terms take far too much of the late wave (world coherence 0.37
# against 0.79 observed at the 5-min fit): the residual is a ratio to the local model rms, so the low-signal stations,
# where the observed late wave is mostly not in the model, set kappa1 for all.

W_MEAN = 5
V3_LATE_KEYS = ("mu_a1", "c1", "e1", "kappa1")
V3_INCOHERENT = ("c1", "e1", "kappa1")
V3_FIRST_KEYS = ("c0", "e0", "kappa0")
V3_SHAPE = ["rho", "xi_efold"]
V3_LATE_ITER = 3
V3_LATE_TP = 70.0              # the late window: t' >= T2 after the model arrival
V3_ROUNDS = 4
V3_FACTOR_TOL = 0.02


def rows_w(st: dict, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A DART's fit rows (window [k.min, k.max - DART_TAU_CAP]): 1-min samples (W = 1), or non-overlapping W-min means
    of complete runs of samples (the newest minute first, coefficients 1/W, sd sigma / sqrt(W))."""
    L = st["_lat"]
    k, ok = L["k"], L["ok"]
    lo, hi = int(k.min()), int(k.max()) - DART_TAU_CAP
    sel = ok & (k >= lo) & (k <= hi)
    kk, u = k[sel], st["obs"][sel]
    sig = max(float(st["noise_sigma_m"]), 1e-3)
    if W == 1:
        return kk[:, None], np.ones((kk.size, 1)), u, np.full(kk.size, sig)
    have = dict(zip(kk.tolist(), u.tolist(), strict=True))
    lg, uu = [], []
    for b0 in range(lo, hi - W + 2, W):
        ks = list(range(b0 + W - 1, b0 - 1, -1))
        if all(q in have for q in ks):
            lg.append(ks)
            uu.append(float(np.mean([have[q] for q in ks])))
    lg = np.asarray(lg, np.int64).reshape(-1, W)
    return lg, np.full(lg.shape, 1.0 / W), np.asarray(uu), np.full(len(uu), sig / math.sqrt(W))


def loglik_w(darts: list[dict], p: Dz.ClassParams, W: int) -> float:
    s = 0.0
    for st in darts:
        lg, cf, u, sg = st["_rows"][W]
        X = st["_lat"]["X"][None, :]
        s += float(Dz.station_loglik(X, Dz.arrival_index(X), p, lg, cf, u, sg).sum())
    return s


def _fwd(n: str, v: float) -> float:
    if n == "rho":
        return float(0.98 * np.tanh(v))
    if n == "hf_keep":
        return float(1.0 / (1.0 + np.exp(-v)))
    return float(np.exp(v))


def _inv(n: str, v: float) -> float:
    if n == "rho":
        return float(np.arctanh(min(max(v / 0.98, -0.95), 0.95)))
    if n == "hf_keep":
        v = min(max(v, 1e-4), 1.0 - 1e-4)
        return float(np.log(v / (1.0 - v)))
    return float(np.log(max(v, 1e-4)))


def fit_w(darts: list[dict], p: Dz.ClassParams, names: list[str], W: int, maxiter: int) -> tuple[Dz.ClassParams, dict]:
    """ML-II of ``names`` (the rest of p fixed) on the W-min rows; Nelder-Mead restarted as ``fit_ml2``."""
    base = {k: getattr(p, k) for k in Dz.PARAM_KEYS}

    def par(th):
        kw = dict(base)
        for n, v in zip(names, th, strict=True):
            kw[n] = _fwd(n, v)
        return Dz.params_from_json(kw)

    def nll(th):
        return -loglik_w(darts, par(th), W)
    t0 = time.time()
    x = np.array([_inv(n, float(base[n])) for n in names])
    f_prev = nll(x)
    nfev, restarts = 1, []
    for r in range(MAX_RESTARTS):
        sim = np.vstack([x] + [x + 0.15 * np.eye(x.size)[j] for j in range(x.size)])
        res = optimize.minimize(nll, x, method="Nelder-Mead",
                                options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 0.05, "initial_simplex": sim})
        gain = f_prev - float(res.fun)
        nfev += int(res.nfev)
        restarts.append({"restart": r, "loglik": -float(res.fun), "gain": gain, "nfev": int(res.nfev),
                         "success": bool(res.success)})
        x, f_prev = res.x, float(res.fun)
        if res.success and gain < RESTART_GAIN:
            break
    q = par(x)
    return q, {"names": names, "W": W, "loglik": -f_prev, "n_eval": nfev,
               "converged": bool(restarts[-1]["success"] and restarts[-1]["gain"] < RESTART_GAIN),
               "restarts": restarts, "seconds": round(time.time() - t0, 1),
               "params": {n: getattr(q, n) for n in names}}


def _late_minutes(st: dict) -> tuple[np.ndarray, int]:
    L = st["_lat"]
    k = L["k"][L["ok"]]
    T = int(Dz.arrival_index(L["X"][None, :])[0])
    return k[k >= T + V3_LATE_TP], T


def _lowpass(x: np.ndarray) -> np.ndarray:
    return Dz.base_series(x, 0.0, W_MEAN)


def late_stats(darts: list[dict], p: Dz.ClassParams | None, n_sim: int, seed: int, hi_snr: float = 3.0) -> dict:
    """The late wave (t' >= T2) per station: rms over the observed's rms, and coherence with the model (correlation of
    the 5-min running means with the model's), for the world with the station's noise sd (white; median over draws)
    or, with p None, the observed. Medians over the stations whose model late rms is above hi_snr sigma, and over
    all."""
    rng = np.random.default_rng(seed)
    rat, coh, hi = [], [], []
    for st in darts:
        kl, _ = _late_minutes(st)
        if kl.size < 20:
            continue
        L = st["_lat"]
        X = L["X"]
        sig = float(st["noise_sigma_m"])
        obs = np.zeros(L["K"])
        obs[L["k"][L["ok"]]] = st["obs"][L["ok"]]
        ro = math.sqrt(float(np.mean(obs[kl] ** 2)))
        xl = _lowpass(X)[kl]
        if p is None:
            ys = [obs]
        else:
            ys = [world_series(rng, X, p) + rng.normal(0.0, sig, L["K"]) for _ in range(n_sim)]
        rat.append(float(np.median([math.sqrt(float(np.mean(y[kl] ** 2))) for y in ys])) / ro)
        coh.append(float(np.median([np.corrcoef(_lowpass(y)[kl], xl)[0, 1] for y in ys])))
        hi.append(math.sqrt(float(np.mean(X[kl] ** 2))) > hi_snr * sig)
    rat, coh, hi = np.asarray(rat), np.asarray(coh), np.asarray(hi)
    return {"rms_ratio_hi": float(np.median(rat[hi])), "rms_ratio_all": float(np.median(rat)),
            "coherence_hi": float(np.median(coh[hi])), "coherence_all": float(np.median(coh)), "n_hi": int(hi.sum()),
            "n": int(rat.size), "hi_snr": hi_snr}


def _d2rms(x: np.ndarray) -> float:
    d = x[2:] - 2.0 * x[1:-1] + x[:-2]
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d * d))) if d.size >= 5 else float("nan")


def late_roughness(darts: list[dict], p: Dz.ClassParams, n_sim: int, seed: int) -> dict:
    """Late minute-to-minute roughness (rms second difference, t' >= T2): observed, model and world (median over
    draws), per station; the world with the station's own pre-onset roughness added (stations with a pre-onset
    window). Medians over stations (mm) and of the per-station ratios."""
    rng = np.random.default_rng(seed)
    rows = []
    for st in darts:
        L = st["_lat"]
        k, X = L["k"], L["X"]
        T = int(Dz.arrival_index(X[None, :])[0])
        obs = np.full(L["K"], np.nan)
        obs[k[L["ok"]]] = st["obs"][L["ok"]]
        a0 = int(k.min())
        late = np.zeros(L["K"], bool)
        late[T + int(V3_LATE_TP):] = True
        late[:a0] = False
        if int(late[k].sum()) < 20:
            continue
        pre = np.zeros(L["K"], bool)
        pre[a0:max(a0, min(a0 + 10, T))] = True
        seg = lambda x, m: np.where(m, x, np.nan)
        w = float(np.median([_d2rms(seg(world_series(rng, X, p), late)) for _ in range(n_sim)]))
        rows.append((_d2rms(seg(obs, late)), _d2rms(seg(X, late)), w, _d2rms(seg(obs, pre))))
    o, m, w, n = (np.asarray(c) for c in zip(*rows, strict=True))
    hp = np.isfinite(n)
    wn = np.sqrt(w ** 2 + np.where(hp, n, 0.0) ** 2)
    return {"n": int(o.size), "observed_mm": 1e3 * float(np.median(o)), "model_mm": 1e3 * float(np.median(m)),
            "world_mm": 1e3 * float(np.median(w)), "world_over_observed": float(np.median(w / o)),
            "n_pre": int(hp.sum()), "pre_noise_mm": 1e3 * float(np.median(n[hp])),
            "world_plus_noise_over_observed_pre": float(np.median((wn / o)[hp])),
            "model_plus_noise_over_observed_pre": float(np.median((np.sqrt(m ** 2 + n ** 2) / o)[hp]))}


def cmd_fit_dart_v3(a) -> None:
    base_doc = json.loads(Path(a.base).read_text())
    m1 = load_m1(Path(a.residuals), Path(a.summary))
    darts = [d for d in m1["darts"] if d.get("role", "held-out") == "held-out"]
    if a.n_dart > 0:
        darts = darts[:a.n_dart]
    for st in darts:
        st["_lat"] = lattice(st)
        st["_rows"] = {W: rows_w(st, W) for W in (1, W_MEAN)}
    p2 = Dz.params_from_json(base_doc["params"]["dart"])
    hi = [d for d in darts if float(d["snr_first_wave"]) >= SNR_MIN]
    obs_hi = fw_observed(hi)
    spread = lambda q: fw_spread(hi, q, a.n_sim, SEED)["sd_ln"]
    nsl = max(a.n_sim // 10, 20)
    late_obs = late_stats(darts, None, 1, 0)
    late_rms = lambda q: math.log(late_stats(darts, q, nsl, SEED + 4)["rms_ratio_hi"])
    late_inc = lambda q: -late_stats(darts, q, nsl, SEED + 4)["coherence_hi"]
    ll = lambda q: {"W1": loglik_w(darts, q, 1), f"W{W_MEAN}": loglik_w(darts, q, W_MEAN)}

    # v2-disc-2's own fit, reconciled: the recorded constrained log-likelihood is the point before the first-wave
    # re-match (its later terms were fitted there and not refitted after it)
    f2 = float(base_doc["fit"]["dart_first_wave"]["first_wave_constraint"]["factor_rematch"])
    pre = scaled(p2, 1.0 / f2, V3_FIRST_KEYS)
    rec = {"recorded_constrained_loglik": base_doc["fit"]["dart_constrained"]["loglik"],
           "before_rematch": ll(pre), "shipped": ll(p2)}
    if not a.skip_reconcile:
        p2r, info = fit_w(darts, p2, ["c1", "e1", "rho", "kappa1", "xi_efold"], 1, a.maxiter)
        rec["later_terms_refitted"] = {**info, **ll(p2r)}
    print("v2-disc-2 reconciled", json.dumps(rec), flush=True)

    # start: v2-disc-2's first-wave terms; carma21 smooth (xi_rough 0), the late mean free
    p = Dz.params_from_json({**p2.to_json(), "xi_kind": "carma21", "xi_rough": 0.0, "mu_a1": 1.0, "hf_keep": 1.0,
                             "hf_win": a.hf_win, "hf_keep0": a.hf_keep0})
    print("late observed", json.dumps(late_obs), flush=True)
    hist = []
    for rnd in range(V3_ROUNDS):
        names = V3_SHAPE + (list(V3_LATE_KEYS) if rnd == 0 else [])
        p, i5 = fit_w(darts, p, names, W_MEAN, a.maxiter)
        p, i1 = fit_w(darts, p, ["hf_keep"], 1, a.maxiter)
        fls = []
        for _ in range(V3_LATE_ITER):
            fi, p, _ = match(late_inc, p, -late_obs["coherence_hi"], V3_INCOHERENT, lo=0.05, hi=3.0)
            fl, p, _ = match(late_rms, p, 0.0, V3_LATE_KEYS, lo=0.3, hi=3.0)
            fls.append((fi, fl))
        ff, p, sf = match(spread, p, obs_hi["sd_ln"], V3_FIRST_KEYS, lo=0.1, hi=10.0)
        ls = late_stats(darts, p, nsl, SEED + 4)
        hist.append({"round": rnd, "fit_5min": i5, "fit_1min": i1, "factors_late": fls, "late": ls,
                     "factor_first": ff, "first_wave_sd_hi": sf, "params": p.to_json()})
        print("round", rnd, json.dumps(hist[-1]), flush=True)
        done = all(abs(f - 1.0) < V3_FACTOR_TOL for f in (fls[0][0], fls[0][1], ff))
        if rnd > 0 and done:
            break
    # the shipped point is the last round's matched point. --refit-after-rematch refits the ML-II terms after the last
    # re-match (as v2-disc-2's later terms should have been): with the first wave kept it takes hf_keep to 1, where the
    # 1-min likelihood is nearly flat, and undoes the late roughness (docs/v2/oracle.md, "v2-disc-3"), so it is off
    final = None
    if a.refit_after_rematch:
        p, f5 = fit_w(darts, p, V3_SHAPE, W_MEAN, a.maxiter)
        p, f1 = fit_w(darts, p, ["hf_keep"], 1, a.maxiter)
        final = {"fit_5min": f5, "fit_1min": f1, "first_wave_sd_hi": spread(p),
                 "late": late_stats(darts, p, nsl, SEED + 4), "params": p.to_json()}
        print("final refit", json.dumps(final), flush=True)
    pg = Dz.params_from_json(base_doc["params"]["gauge"])
    nsr = max(a.n_sim // 20, 10)
    checks = {
        "loglik": {"v2_disc_3": ll(p), "v2_disc_2": rec["shipped"]},
        "first_wave_hi": fw_spread(hi, p, a.n_sim, SEED), "first_wave_all": fw_spread(darts, p, a.n_sim, SEED),
        "late": {"observed": late_obs, "v2_disc_3": late_stats(darts, p, nsl, SEED + 4),
                 "v2_disc_2": late_stats(darts, p2, nsl, SEED + 4)},
        "late_roughness": {"v2_disc_3": late_roughness(darts, p, nsr * 2, SEED + 5),
                           "v2_disc_2": late_roughness(darts, p2, nsr * 2, SEED + 5)},
        "rms_ratio": {"observed": rms_ratio_observed(darts), "world": rms_ratio_world(darts, p, nsr, SEED + 2)},
    }
    print("checks", json.dumps(checks), flush=True)
    doc = dict(base_doc)
    doc.update(schema="tsunamisim-v2-discrepancy/3", version=V3_VERSION,
               params={"dart": p.to_json(), "gauge": pg.to_json()}, params_revision=0)
    doc["fit"] = {**base_doc["fit"], "dart_v3": {
        "method": "fit-dart-v3: ML-II on 5-min means (the residual's e-fold and rho; the late terms mu_a1, c1, e1, "
                  "kappa1 in round 0), hf_keep (the late share kept, with hf_keep0 through the first wave when "
                  "set) by ML-II on 1-min samples; then on the high-SNR stations the "
                  "incoherent late terms (c1, e1, kappa1) matched on the late coherence with the model and all four "
                  "late terms on the late rms ratio, and the first-wave terms (c0, e0, kappa0) on the first-wave "
                  "spread; repeated until the factors are within 2% of 1. The result is the last round's matched "
                  "point",
        "base_version": base_doc["version"], "v2_disc_2_reconciled": rec, "rounds": hist,
        **({"final_refit": final} if final else {}), "checks": checks,
        "settings": {"w_mean": W_MEAN, "late_tp": V3_LATE_TP, "hf_win": a.hf_win, "hf_keep0": a.hf_keep0,
                     "refit_after_rematch": a.refit_after_rematch,
                     "n_sim": a.n_sim, "seed": SEED,
                     "snr_min": SNR_MIN,
                     "residuals_used": {"path": Path(a.residuals).name, "sha256": sha256_file(Path(a.residuals))}}}}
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
    v = sub.add_parser("fit-dart-v3", help="v2-disc-3: refit the DART class on v2-disc-2's file (--base)")
    v.add_argument("--residuals", required=True)
    v.add_argument("--summary", required=True)
    v.add_argument("--base", default=str(OUT), help="the v2-disc-2 file (gauge class, shift, first-wave target)")
    v.add_argument("--out", default=str(OUT))
    v.add_argument("--n-sim", type=int, default=N_SIM)
    v.add_argument("--maxiter", type=int, default=600)
    v.add_argument("--hf-win", type=int, default=5)
    v.add_argument("--hf-keep0", type=float, default=None,
                   help="the share of the short-period content kept through the first wave (default: hf_keep throughout)")
    v.add_argument("--refit-after-rematch", action="store_true",
                   help="refit the ML-II terms after the last re-match (not used for the shipped fit)")
    v.add_argument("--skip-reconcile", action="store_true", help="skip refitting v2-disc-2's later terms")
    v.add_argument("--n-dart", type=int, default=0, help="debug: first n DARTs only")
    a = ap.parse_args(argv)
    {"fit": cmd_fit, "fit-dart-v3": cmd_fit_dart_v3}[a.cmd](a)


if __name__ == "__main__":
    main()
