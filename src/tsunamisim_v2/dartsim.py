"""DART emulator (docs/v2/realworld.md, section 2): when a DART buoy goes into event mode, what it sends, and when.

Three parts, all deterministic for a seed:

* NOAA's tsunami detection algorithm (TDA; NCTR, "Tsunami detection algorithm", nctr.pmel.noaa.gov/
  tda_documentation.html) run on a 15-s water-column series: the predicted height is a cubic extrapolation of 10-min
  averages taken at hourly spacing over the last 3 h, Hp = sum_i w_i H*(t - i h), with NOAA's published weights; a
  residual |h - Hp| above 30 mm (North Pacific) is an exceedance. A residual above 100 mm is a spike unless the
  sample before it also exceeds the threshold.
* A seismic-trigger model. Most real triggers come from the seismic waves shaking the sensor, not from the tsunami
  (V1: 160 of 249 real triggers fall before the Rayleigh arrival plus 5 min). The emulator does not synthesise
  seafloor pressure from seismic waves; it draws whether the station triggers on them (logistic in Mw and log
  distance) and when (distance over an apparent velocity from a two-component log-normal mixture), fitted on V1.
* Event mode as V1's real records show it, turned into NDBC-style rows (t, T, h) that V1's release model
  (tsunamisim_core.dart.build_samples) then releases exactly as it releases real data: 1-min back-fill from the
  clock hour before the trigger, a burst of 16 15-s samples from two samples before the detecting one, 1-min samples
  until hh:59 of the third
  clock hour after the hour of the last exceedance, 15-min samples throughout (6-hour batches).

The 15-min background is a real record (a real day from realday.py, or a V1 record), the 1-min and 15-s
background is that record's cubic interpolation plus AR(2) noise fitted on the same station's real 1-min data
(decision 4's flagged fallback: no real 1-min window exists on an anchor day), and the tsunami is the solver's 1-min
series interpolated to 15 s.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from tsunamisim_core import dart as D

VERSION = "dartsim-1"

# NOAA TDA (North Pacific settings)
TDA_WEIGHTS = (1.16818457031250, -0.28197558593750, 0.14689746093750, -0.03310644531250)
TDA_NODES_H = (0.0, -1.0, -2.0, -3.0)
TDA_LEAD_H = 0.0875            # 5.25 min: half the 10-min averaging interval plus one 15-s step
THRESHOLD_M = 0.030
SPIKE_M = 0.100
DT15_S = 15.0
AVG_S = 600.0
HISTORY_S = 3 * 3600.0 + AVG_S

# event mode, as measured on V1's 297 burst-triggered episodes (docs/v2/realworld.md, section 2)
BURST_N = 16                   # 15-s samples per trigger burst (267 of 297)
BURST_LEAD_S = 30.0            # the burst's first sample is two samples before the detecting one (the TDA replayed
                               # on V1's own records detects 30 s after the first burst sample for most triggers)
BACKFILL_S = 3600.0            # 1-min back-fill starts at the clock hour before the trigger (270 of 297)
END_AFTER_HOUR_S = 4 * 3600.0 - 60.0   # ends hh:59, three clock hours after the hour of the last exceedance
MAX_EPISODE_S = 24 * 3600.0


def lagrange_weights(nodes_h: Sequence[float] = TDA_NODES_H, s_h: float = TDA_LEAD_H) -> tuple[float, ...]:
    """Weights of the cubic through the nodes evaluated s_h past the newest node (NOAA's TDA weights)."""
    out = []
    for i, xi in enumerate(nodes_h):
        w = 1.0
        for j, xj in enumerate(nodes_h):
            if j != i:
                w *= (s_h - xj) / (xi - xj)
        out.append(w)
    return tuple(out)


# ---------------------------------------------------------------- the detection algorithm

def tda(h15: np.ndarray, threshold: float = THRESHOLD_M, spike: float = SPIKE_M) -> dict[str, np.ndarray]:
    """Run the TDA on a 15-s series (NaN = missing). For sample k the prediction uses the 10-min averages ending at
    sample k - 1 and 1, 2, 3 h before it. Returns {pred, resid, exceed} (exceed is boolean; NaN residuals where the
    3-h-10-min history is incomplete)."""
    h = np.asarray(h15, float)
    n = h.size
    step_h = round(3600.0 / DT15_S)
    m = round(AVG_S / DT15_S)
    ok = np.isfinite(h)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, h, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    # avg[j] = mean of h[j - m + 1 .. j]
    avg = np.full(n, np.nan)
    j = np.arange(m - 1, n)
    cnt = cn[j + 1] - cn[j + 1 - m]
    avg[j] = np.where(cnt >= m // 2, (cs[j + 1] - cs[j + 1 - m]) / np.maximum(cnt, 1), np.nan)
    pred = np.full(n, np.nan)
    k = np.arange(3 * step_h + m, n)
    acc = np.zeros(k.size)
    for i, w in enumerate(TDA_WEIGHTS):
        acc = acc + w * avg[k - 1 - i * step_h]
    pred[k] = acc
    resid = h - pred
    big = np.abs(resid) > threshold
    prev_big = np.concatenate([[False], big[:-1]])
    is_spike = (np.abs(resid) > spike) & ~prev_big
    exceed = big & ~is_spike & np.isfinite(resid)
    return {"pred": pred, "resid": resid, "exceed": exceed}


# ---------------------------------------------------------------- the seismic-trigger model

def _features(mw: float, dist_km: float) -> np.ndarray:
    x = math.log(max(dist_km, 50.0) / 3000.0)
    return np.array([1.0, mw - 7.5, x, x * x])


def fit_seismic(records: Sequence[dict], ridge: float = 1e-2) -> dict:
    """Fit P(seismic trigger | Mw, distance) (logistic, IRLS with a small ridge) and the apparent velocity of the
    trigger (two-component log-normal mixture by EM) on records {mw, dist_km, seismic: bool, t_min (if seismic)}."""
    X = np.array([_features(r["mw"], r["dist_km"]) for r in records])
    y = np.array([1.0 if r["seismic"] else 0.0 for r in records])
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        eta = X @ beta
        p = 1 / (1 + np.exp(-eta))
        w = np.maximum(p * (1 - p), 1e-9)
        hess = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(hess, X.T @ (y - p) - ridge * beta)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    lv = np.array([math.log(r["dist_km"] / (r["t_min"] * 60.0)) for r in records if r["seismic"]])
    comps = _em2(lv) if lv.size >= 10 else [{"w": 1.0, "mu": math.log(3.9), "sigma": 0.15}]
    return {"version": VERSION, "logit_beta": [float(b) for b in beta],
            "features": "1, Mw - 7.5, x, x^2 with x = log(max(D, 50 km) / 3000 km)",
            "velocity_components": comps, "n_records": len(records), "n_seismic": int(y.sum())}


def _em2(x: np.ndarray) -> list[dict]:
    med = float(np.median(x))
    mad = max(0.02, 1.4826 * float(np.median(np.abs(x - med))))
    w, mu, sd = np.array([0.8, 0.2]), np.array([med, med]), np.array([mad, 4 * mad])
    for _ in range(500):
        dens = w * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / sd
        r = dens / np.maximum(dens.sum(axis=1, keepdims=True), 1e-300)
        nk = r.sum(axis=0)
        w = nk / x.size
        mu = (r * x[:, None]).sum(axis=0) / nk
        sd = np.maximum(0.02, np.sqrt((r * (x[:, None] - mu) ** 2).sum(axis=0) / nk))
    order = np.argsort(-w, kind="stable")
    return [{"w": float(w[k]), "mu": float(mu[k]), "sigma": float(sd[k])} for k in order]


def seismic_probability(mw: float, dist_km: float, params: dict) -> float:
    return float(1 / (1 + math.exp(-float(_features(mw, dist_km) @ np.array(params["logit_beta"])))))


def _phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def seismic_time_cdf(t_min: float, dist_km: float, params: dict) -> float:
    """P(trigger time <= t | seismic trigger): t = D / v, so P(v >= D / t)."""
    if t_min <= 0:
        return 0.0
    lv = math.log(dist_km / (t_min * 60.0))
    return sum(c["w"] * (1 - _phi((lv - c["mu"]) / c["sigma"])) for c in params["velocity_components"])


def seismic_time_median(dist_km: float, params: dict) -> float:
    lo, hi = 0.01, 600.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if seismic_time_cdf(mid, dist_km, params) < 0.5 else (lo, mid)
    return math.sqrt(lo * hi)


def seismic_draw(rng: np.random.Generator, mw: float, dist_km: float, params: dict) -> float | None:
    """A seismic trigger time (minutes after origin) or None."""
    u, k, z = rng.random(), rng.random(), rng.standard_normal()
    if u >= seismic_probability(mw, dist_km, params):
        return None
    comps = params["velocity_components"]
    acc = 0.0
    c = comps[-1]
    for cc in comps:
        acc += cc["w"]
        if k < acc:
            c = cc
            break
    v = math.exp(c["mu"] + c["sigma"] * z)
    return dist_km / v / 60.0


def seismic_logpdf(t_min: float | None, mw: float, dist_km: float, params: dict) -> float:
    """log density of the seismic part of a station's trigger (t in minutes, None = no seismic trigger): the piece
    of p(observation | scenario) the oracle needs for a trigger that comes before any tsunami could cause it."""
    p = seismic_probability(mw, dist_km, params)
    if t_min is None:
        return math.log(max(1e-300, 1 - p))
    lv = math.log(dist_km / (t_min * 60.0))
    dens_lv = sum(c["w"] * math.exp(-0.5 * ((lv - c["mu"]) / c["sigma"]) ** 2) / (c["sigma"] * math.sqrt(2 * math.pi))
                  for c in params["velocity_components"])
    return math.log(max(1e-300, p)) + math.log(max(1e-300, dens_lv)) - math.log(t_min)   # |d lv / dt| = 1 / t


# ---------------------------------------------------------------- event mode

def _floor_hour(t: float) -> float:
    return math.floor(t / 3600.0) * 3600.0


def episodes(triggers: Sequence[float], exceedances: Sequence[float]) -> list[dict]:
    """Event-mode episodes from trigger candidates (seismic triggers and TDA exceedances, epoch s): an episode starts
    at the first candidate outside any episode; exceedances inside it push its end to hh:59 three clock hours after
    the hour of the last one. Returns [{trigger, start, end, last_exceedance}]."""
    cands = sorted({round(t, 3) for t in list(triggers) + list(exceedances)})
    exc = sorted(exceedances)
    out: list[dict] = []
    i = 0
    while i < len(cands):
        trig = cands[i]
        last = trig
        end = _floor_hour(last) + END_AFTER_HOUR_S
        while True:
            later = [e for e in exc if last < e <= end]
            if not later or end - trig > MAX_EPISODE_S:
                break
            last = later[-1]
            end = _floor_hour(last) + END_AFTER_HOUR_S
        out.append({"trigger": trig, "start": _floor_hour(trig) - BACKFILL_S, "end": end, "last_exceedance": last})
        while i < len(cands) and cands[i] <= end:
            i += 1
    return out


def ndbc_rows(t15min: np.ndarray, level15: Callable[[np.ndarray], np.ndarray],
              level_fine: Callable[[np.ndarray], np.ndarray], eps: Sequence[dict]) -> list[tuple[float, int, float]]:
    """NDBC-style rows (t, T, h): T=1 at every 15-min time of the background record (h from ``level15``), T=2 every
    minute of each episode and T=3 for the 16 15-s samples from each trigger (h from ``level_fine``)."""
    rows: list[tuple[float, int, float]] = []
    t1 = np.asarray(t15min, float)
    if t1.size:
        rows += [(float(t), 1, float(h)) for t, h in zip(t1, level15(t1), strict=True)]
    for e in eps:
        t2 = np.arange(math.ceil(e["start"] / 60.0) * 60.0, e["end"] + 1.0, 60.0)
        rows += [(float(t), 2, float(h)) for t, h in zip(t2, level_fine(t2), strict=True)]
        t3 = math.ceil(e["trigger"] / DT15_S) * DT15_S + DT15_S * np.arange(BURST_N)
        rows += [(float(t), 3, float(h)) for t, h in zip(t3, level_fine(t3), strict=True)]
    rows = [r for r in rows if math.isfinite(r[2])]
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def background_level(background15: Sequence[tuple[float, float]]) -> Callable[[np.ndarray], np.ndarray]:
    """The 15-min record's cubic (Catmull-Rom) interpolation; NaN across gaps over 1 h."""
    t = np.array([a for a, _ in background15], float)
    h = np.array([b for _, b in background15], float)
    keep = np.isfinite(h)
    t, h = t[keep], h[keep]

    def f(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        out = np.full(x.shape, np.nan)
        if t.size < 4:
            return out
        k = np.clip(np.searchsorted(t, x) - 1, 1, t.size - 3)
        t0, t1, t2, t3 = t[k - 1], t[k], t[k + 1], t[k + 2]
        p0, p1, p2, p3 = h[k - 1], h[k], h[k + 1], h[k + 2]
        u = (x - t1) / np.maximum(t2 - t1, 1e-9)
        m1 = (p2 - p0) / np.maximum(t2 - t0, 1e-9) * (t2 - t1)
        m2 = (p3 - p1) / np.maximum(t3 - t1, 1e-9) * (t2 - t1)
        u2, u3 = u * u, u * u * u
        val = (2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2
        good = (x >= t[0]) & (x <= t[-1]) & (t2 - t1 <= 3600.0 + 1.0)
        out[good] = val[good]
        return out

    return f


def noise_series(t0: float, n15: int, model: dict, rng: np.random.Generator) -> np.ndarray:
    """AR(2) noise at 1 min (``model`` from realday.fit_ar on real 1-min data), linearly interpolated to 15 s."""
    from tsunamisim_v2 import realday as R

    n1 = n15 // 4 + 3
    x1 = R.simulate_ar(n1, model, rng)
    return np.interp(np.arange(n15) * DT15_S, np.arange(n1) * 60.0, x1)


def emulate(origin: float, dist_km: float, mw: float, background15: Sequence[tuple[float, float]],
            signal_t: np.ndarray | None, signal_eta: np.ndarray | None, noise_model: dict, params: dict, seed: int,
            seismic: str = "draw") -> dict[str, Any]:
    """Emulate one DART for one scenario. ``background15`` is the real 15-min record (epoch s, m) spanning at least
    origin - 3 d to origin + 24 h; ``signal_t``/``signal_eta`` the solver's series (epoch s, m; None = no tsunami).
    ``seismic`` is "draw" (seeded), "mode" (trigger at the median time if P >= 0.5) or "off".
    A bottom-pressure sensor rides the seafloor, so it records the sea surface minus the coseismic seafloor
    displacement: when the solver's series starts at the origin, its first value (the initial uplift at the site)
    is subtracted.
    Returns V1's build_samples dict plus {cause ("seismic", "tda" or None), seismic_trigger_utc,
    tda_first_exceedance_utc (the burst start the first exceedance implies: detection - BURST_LEAD_S),
    episodes_model}."""
    rng = np.random.Generator(np.random.PCG64(seed))
    base = background_level(background15)
    a, b = origin - HISTORY_S - 3600.0, origin + D.WINDOW_AFTER_S + 6 * 3600.0
    t15 = np.arange(math.floor(a / DT15_S) * DT15_S, b, DT15_S)
    noise = noise_series(t15[0], t15.size, noise_model, rng)

    if signal_t is not None and signal_eta is not None:
        uplift = float(signal_eta[0]) if signal_t[0] <= origin + 1.0 else 0.0
        eta_p = np.asarray(signal_eta, float) - uplift
    else:
        eta_p = None

    def sig(x: np.ndarray) -> np.ndarray:
        if eta_p is None:
            return np.zeros_like(np.asarray(x, float))
        return np.interp(x, signal_t, eta_p, left=0.0, right=float(eta_p[-1]))

    h15 = base(t15) + noise + sig(t15)
    res = tda(h15)
    exc = t15[res["exceed"] & (t15 >= origin)] - BURST_LEAD_S
    if seismic == "draw":
        ts = seismic_draw(rng, mw, dist_km, params)
    elif seismic == "mode":
        ts = seismic_time_median(dist_km, params) if seismic_probability(mw, dist_km, params) >= 0.5 else None
    else:
        ts = None
    trig = [origin + ts * 60.0] if ts is not None else []
    eps = episodes(trig, list(exc))

    bt = np.array([t for t, h in background15 if math.isfinite(h)], float)
    bh = np.array([h for _, h in background15 if math.isfinite(h)], float)

    def level15(x: np.ndarray) -> np.ndarray:       # the real 15-min record already carries its own noise
        return np.interp(x, bt, bh) + sig(x)

    def level_fine(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return base(x) + sig(x) + np.interp(x, t15, noise)

    rows = ndbc_rows(bt, level15, level_fine, eps)
    out = D.build_samples(rows, origin)
    first_exc = float(exc[0]) if exc.size else None
    out["cause"] = None
    if eps:
        t_first = eps[0]["trigger"]
        out["cause"] = "seismic" if trig and abs(t_first - trig[0]) < 0.01 else "tda"
    out["seismic_trigger_utc"] = D.iso(trig[0]) if trig else None
    out["tda_first_exceedance_utc"] = D.iso(first_exc) if first_exc is not None else None
    out["episodes_model"] = [{k: D.iso(v) for k, v in e.items()} for e in eps]
    return out
