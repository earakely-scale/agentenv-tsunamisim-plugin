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

dartsim-2 (docs/v2/realworld.md, section 2, "dartsim-2"):

* **The seismic transient.** A seismic trigger now comes with the shaking that causes it: from the detecting 15-s
  sample (the burst start + 30 s) on, the record carries a decaying burst of noise, tens of cm at 15 s near the
  source, fitted on V1's 169 real seismic triggers (``TR_*``). It is added on top of the station's AR noise, on the
  whole minutes for 4 to 15 minutes (``transient_span_min``) and on the off-minute 15-s samples, and the detecting
  sample is an exceedance. The oracle reads the burst from the record (one of its off-minute samples is more than
  SEISMIC_CLASS_M off the line through its whole-minute neighbours, which no other burst is: ``seismic_bursts``).
  dartsim-3: the oracle takes the transient's whole minutes as AR noise plus white noise of the known variance
  (``oracle.transient_rows``) and leaves out only a whole-minute detecting sample; the off-minute samples in the
  detecting sample's minute continue the record from the minute before, and the minute before that takes no cubic
  (``seismic_noise``), so no off-minute sample reads a whole minute's transient before the detection.
* **Fine 15-s noise.** Off-minute 15-s samples carry independent noise (FINE_SD_M, real quiet 15-s blocks), so the
  15-s record is no longer a line between minutes and detector exceedances no longer favour the whole minute.
  dartsim-3 adds the Catmull-Rom cubic through the record's whole minutes, capped at CUBIC_CAP_M off the line
  (``cubic_dev``), so a rough signal's peaks no longer sit on whole minutes either.
* **No 15-min samples in event mode** (real DARTs: 0 of 7,578 quarter hours inside V1's episodes), and back-filled
  hours keep their 15-min samples only if their 6-h batch was sent before the trigger (338 of 355 kept, 1,293 of
  1,328 dropped).
* **Every seismic trigger has its own burst,** also inside a running episode (V1 episodes list several bursts).

dartsim-4: the emulator passes its episodes to the release model, so a re-trigger's back-filled minutes are released at
that trigger + latency. Before, back-fill that touched the previous episode was read as one run and released live, up
to 2 hours before the trigger that caused it. An episode whose burst falls in a gap of the record likewise took the
start of its back-fill as its trigger: that trigger was announced, and the back-fill released, before the real one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from tsunamisim_core import dart as D

VERSION = "dartsim-4"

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
BATCH_S = 6 * 3600.0           # standard 15-min samples go out in 6-h batches

# dartsim-2: the seismic transient, fitted on V1's real seismic triggers (169 records: trigger before the slowest
# Rayleigh wave plus 5 min, pre-trigger noise under 4 mm, at least 400 km away; bins up to 10 min before a 200 m/s
# tsunami could arrive). Whole minutes: the second difference's rms / sqrt(6) after removing the pre-trigger level,
# log s = log S0 - BETA log(dt / 10 min) - GAMMA log(tau + 1 min) (tau from the burst start; resid sd 1.06 in log;
# a single exponential decay fits worse, 1.11). Off-minute 15-s samples: the deviation from the line through the
# whole-minute neighbours, burst rms = 43 mm (dt / 10 min)^-0.454 (158 records).
TR_S0_M = 0.04897              # whole-minute sd at dt = 10 min, tau = 0 (exp(3.891) mm)
TR_BETA = 0.685
TR_GAMMA = 0.783
TR_S15_M = 0.0991              # off-minute 15-s sd at dt = 10 min, tau = 0 (burst rms 43 mm at dt = 10 min)
TR_BETA15 = 0.454
TR_SPAN_K = 2.0                # the whole-minute transient lasts TR_SPAN_K dt from the detecting sample ...
TR_SPAN_MIN = 4.0              # ... at least the burst ...
TR_SPAN_MAX = 15.0             # ... at most 15 min (``transient_span_min``), tapered (1 - (tau / L)^2)^2 to its end
TR_DT_CLIP_MIN = (1.0, 45.0)   # trigger delays outside V1's range (1.6 to 43 min) are clipped
TR_DET_M = (0.035, 0.095)      # an off-minute detecting sample deviates by this much: an exceedance, not a spike
TR_BURST_MIN_M = 0.02          # some off-minute burst sample of a seismic burst deviates at least this much
FINE_SD_M = 0.001              # off-minute 15-s noise (real quiet 15-s blocks: robust sd 0.7 to 1.9 mm) ...
FINE_CAP_M = 0.004             # ... truncated here, so no other burst can look seismic
SEISMIC_CLASS_M = 0.010        # an off-minute deviation above this marks a burst as seismic
TR_CONT_SD_M = 0.001           # dartsim-3: drift per minute of the off-minute samples in the detecting sample's minute
                               # (the pooled 1-min AR noise changes by 0.9 mm sd in a minute)
CUBIC_CAP_M = 0.004            # dartsim-3: off-minute samples follow the cubic (Catmull-Rom) through the record's whole
                               # minutes, at most this far off their line, so with the fine noise (FINE_CAP_M) and the
                               # file's mm rounding no burst without a transient reads as seismic (SEISMIC_CLASS_M)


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


def _batch_end(t: float) -> float:
    return (math.floor(t / BATCH_S) + 1) * BATCH_S


def standard_sample_sent(t: float, eps: Sequence[dict]) -> bool:
    """Whether a real DART sends its standard 15-min sample at t: not while in event mode (from an episode's trigger
    to the quarter hour after its end), and in the back-filled hour before a trigger only if its 6-h batch went out
    before the trigger (V1: 0 of 7,578 quarter hours inside episodes have one; in back-fill 338 of 355 sent early are
    kept, 1,293 of 1,328 are not)."""
    for e in eps:
        if e["trigger"] <= t <= e["end"] + 60.0:
            return False
        if e["start"] <= t < e["trigger"] and _batch_end(t) > e["trigger"]:
            return False
    return True


def ndbc_rows(t15min: np.ndarray, level15: Callable[[np.ndarray], np.ndarray],
              level_fine: Callable[[np.ndarray], np.ndarray], eps: Sequence[dict],
              bursts: Sequence[float] = ()) -> list[tuple[float, int, float]]:
    """NDBC-style rows (t, T, h): T=1 at the 15-min times of the background record that a real DART sends
    (``standard_sample_sent``; h from ``level15``), T=2 every minute of each episode and T=3 for the 16 15-s samples
    from each episode's trigger and from each time in ``bursts`` (seismic triggers inside a running episode; h from
    ``level_fine``)."""
    rows: list[tuple[float, int, float]] = []
    t1 = np.asarray(t15min, float)
    if t1.size:
        keep = np.array([standard_sample_sent(float(t), eps) for t in t1], bool)
        rows += [(float(t), 1, float(h)) for t, h in zip(t1[keep], level15(t1[keep]), strict=True)]
    starts = sorted({burst_start(e["trigger"]) for e in eps} | {burst_start(b) for b in bursts})
    for e in eps:
        t2 = np.arange(math.ceil(e["start"] / 60.0) * 60.0, e["end"] + 1.0, 60.0)
        rows += [(float(t), 2, float(h)) for t, h in zip(t2, level_fine(t2), strict=True)]
    for b0 in starts:
        t3 = b0 + DT15_S * np.arange(BURST_N)
        rows += [(float(t), 3, float(h)) for t, h in zip(t3, level_fine(t3), strict=True)]
    rows = [r for r in rows if math.isfinite(r[2])]
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def burst_start(trigger: float) -> float:
    """The first 15-s sample of the burst a trigger at ``trigger`` (epoch s) starts: the next 15-s sample time."""
    return math.ceil(round(trigger, 3) / DT15_S) * DT15_S


# ---------------------------------------------------------------- the seismic transient (dartsim-2)

def transient_span_min(dt_min: float) -> float:
    """How long (minutes from the detecting sample) the whole-minute transient lasts for a trigger dt minutes after
    the origin: TR_SPAN_K dt, between the burst (TR_SPAN_MIN) and TR_SPAN_MAX, so it ends before the tsunami can
    arrive (a seismic wave at 1.6 km/s or faster, the slowest of V1's triggers, against a tsunami at 0.25 km/s or
    slower, leaves at least 5.4 dt)."""
    return min(max(TR_SPAN_K * float(dt_min), TR_SPAN_MIN), TR_SPAN_MAX)


def transient_sd(tau_min: np.ndarray, dt_min: float, fine: bool = False) -> np.ndarray:
    """The transient's sd (m) at tau minutes after the burst start of a trigger dt minutes after the origin: the
    whole-minute profile, or the off-minute 15-s one with ``fine``; tapered to 0 at the span's end."""
    tau = np.asarray(tau_min, np.float64)
    d = min(max(float(dt_min), TR_DT_CLIP_MIN[0]), TR_DT_CLIP_MIN[1]) / 10.0
    s0, beta = (TR_S15_M, TR_BETA15) if fine else (TR_S0_M, TR_BETA)
    L = transient_span_min(dt_min) + BURST_LEAD_S / 60.0
    taper = np.where(tau < L, (1.0 - np.minimum(tau / L, 1.0) ** 2) ** 2, 0.0)
    return s0 * d ** (-beta) * np.power(np.maximum(tau, 0.0) + 1.0, -TR_GAMMA) * taper


def transient_window(t_b: float, origin: float) -> tuple[np.ndarray, np.ndarray]:
    """The whole minutes the transient of a seismic burst starting at t_b (epoch s) covers, and its variance there:
    minutes from the detecting sample (t_b + BURST_LEAD_S) on, for ``transient_span_min``. The oracle reads t_b from
    the record (``seismic_bursts``) and takes these minutes as AR noise plus white noise of this variance
    (``oracle.transient_rows``)."""
    t_det = t_b + BURST_LEAD_S
    dt_min = (t_b - origin) / 60.0
    span = transient_span_min(dt_min)
    t = math.ceil(t_det / 60.0 - 1e-9) * 60.0 + 60.0 * np.arange(int(span) + 1)
    t = t[t < t_det + 60.0 * span]
    return t, transient_sd((t - t_b) / 60.0, dt_min) ** 2


def _off_minute(t: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(t, np.float64) / 60.0 - np.rint(np.asarray(t, np.float64) / 60.0)) > 1e-9


def seismic_bursts(t: np.ndarray, h: np.ndarray, mode: np.ndarray, origin: float) -> list[float]:
    """Starts (epoch s) of the 15-s bursts at or after the origin that carry a seismic transient: one of their
    off-minute samples lies more than SEISMIC_CLASS_M off the line through the event-mode samples at the whole
    minutes either side. Read from the record alone (agent-visible), so the generator and the oracle agree: without a
    transient an off-minute sample is that line plus at most FINE_CAP_M and rounding."""
    t = np.asarray(t, np.float64)
    h = np.asarray(h, np.float64)
    mode = np.asarray(mode, np.float64)
    ev = (mode < 15.0) & np.isfinite(h) & ~_off_minute(t)
    whole = dict(zip(np.rint(t[ev]).astype(np.int64).tolist(), h[ev].tolist(), strict=True))
    q = np.flatnonzero((mode == 0.25) & np.isfinite(h))
    out: list[float] = []
    i = 0
    while i < q.size:
        j = i
        while j + 1 < q.size and t[q[j + 1]] - t[q[j]] <= DT15_S + 1e-6:
            j += 1
        grp = q[i:j + 1]
        i = j + 1
        if t[grp[0]] < origin:
            continue
        for g in grp:
            if not _off_minute(t[g:g + 1])[0]:
                continue
            a = int(math.floor(t[g] / 60.0) * 60)
            if a in whole and a + 60 in whole:
                lin = whole[a] + (whole[a + 60] - whole[a]) * (t[g] - a) / 60.0
                if abs(h[g] - lin) > SEISMIC_CLASS_M:
                    out.append(float(t[grp[0]]))
                    break
    return out


def cubic_dev(t: np.ndarray, t1: np.ndarray, y1: np.ndarray, cap: float = CUBIC_CAP_M) -> np.ndarray:
    """At off-minute times t: the Catmull-Rom cubic through y1 (the record less its background at the whole minutes
    t1, a 60-s grid) less the line through it, clipped to +-cap (0 where a neighbour is missing). A function of the
    whole minutes alone, so the off-minute samples still carry nothing about the scenario beyond them; it moves a
    rough signal's 15-s peaks off the whole minute (a line between minutes puts every peak on one)."""
    t = np.asarray(t, np.float64)
    y1 = np.asarray(y1, np.float64)
    j = np.floor((t - t1[0]) / 60.0 + 1e-9).astype(np.int64)
    w = (t - t1[0]) / 60.0 - j
    ok = (j >= 1) & (j + 2 < y1.size)
    out = np.zeros(t.size)
    jj, ww = j[ok], w[ok]
    p0, p1, p2, p3 = y1[jj - 1], y1[jj], y1[jj + 1], y1[jj + 2]
    cr = p1 + 0.5 * ww * (p2 - p0) + ww ** 2 * (p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3) + \
        ww ** 3 * (-0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3)
    out[ok] = np.clip(cr - (p1 + ww * (p2 - p1)), -cap, cap)
    out[~np.isfinite(out)] = 0.0
    return out


def _truncnorm(rng: np.random.Generator, n: int, sd: float, cap: float) -> np.ndarray:
    z = rng.standard_normal(n) * sd
    bad = np.abs(z) > cap
    while bad.any():
        z[bad] = rng.standard_normal(int(bad.sum())) * sd
        bad = np.abs(z) > cap
    return z


def seismic_noise(t15: np.ndarray, t1: np.ndarray, x1: np.ndarray, t_b: float | None, origin: float,
                  rng: np.random.Generator, s1: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The noise on the 15-s grid t15 from the whole-minute AR noise x1 (at t1; s1 the signal there, zeros if None):
    whole minutes carry the record's noise xo, off-minute samples the line through it, the capped cubic of the record
    (``cubic_dev``) and dartsim-2's fine 15-s noise, so given the whole minutes they carry nothing about the scenario. For a seismic burst starting at t_b, the
    whole minutes in ``transient_window`` add the transient (independent, variance v_k, drawn once: x1 runs on
    underneath, and the oracle takes the window as AR noise plus white noise of variance v, ``oracle.transient_rows``)
    and off-minute samples from the detecting one on add the 15-s transient. The detecting sample deviates by TR_DET_M
    (an exceedance, not a spike; the oracle leaves it out when it is a whole minute). In the minute that holds the
    detecting sample, the off-minute samples continue the record from the whole minute before it (its noise and
    signal) with a scenario-free drift (TR_CONT_SD_M per minute), not the line to the next whole minute, whose
    transient would otherwise cross the threshold before the detecting sample, and in the minute before that they
    take no cubic (its stencil reaches the transient's first minute); some off-minute burst sample deviates
    at least TR_BURST_MIN_M from the line through its whole minutes (redrawing only the off-minute transient, which
    depends on nothing but the record and scenario-free draws). Returns (noise on t15, the whole-minute noise as
    written)."""
    x1 = np.asarray(x1, np.float64)
    s1 = np.zeros_like(x1) if s1 is None else np.asarray(s1, np.float64)
    off = _off_minute(t15)
    fine = np.zeros(t15.size)
    fine[off] = _truncnorm(rng, int(off.sum()), FINE_SD_M, FINE_CAP_M)
    xo = x1.copy()
    if t_b is None:
        out = np.interp(t15, t1, xo) + fine
        out[off] += cubic_dev(t15[off], t1, xo + s1)
        return out, xo
    t_det = t_b + BURST_LEAD_S
    dt_min = (t_b - origin) / 60.0
    tw, v = transient_window(t_b, origin)
    k = np.rint((tw - t1[0]) / 60.0).astype(np.int64)
    ok = (k >= 0) & (k < x1.size)
    xo[k[ok]] += np.sqrt(v[ok]) * rng.standard_normal(int(ok.sum()))
    if k.size and ok[0] and abs(tw[0] - t_det) < 1e-6:          # the detecting sample is this whole minute
        xo[k[0]] = x1[k[0]] + rng.choice((-1.0, 1.0)) * rng.uniform(*TR_DET_M)
    # the minute (m0, m0 + 60] that holds the detecting sample: the record at m0 carried on (noise x1(m0) + signal
    # s1(m0), less the signal's line the caller adds) plus a drift, so nothing in it reads the next whole minute
    m0 = math.ceil(t_det / 60.0 - 1e-9) * 60.0 - 60.0
    j0 = round((m0 - t1[0]) / 60.0)
    out = np.interp(t15, t1, xo) + fine
    cub = cubic_dev(t15[off], t1, xo + s1)
    cub[(t15[off] > m0 - 60.0) & (t15[off] < m0)] = 0.0         # its cubic would read the transient's first minute
    out[off] += cub
    cont = off & (t15 > m0) & (t15 < m0 + 60.0)
    if 0 <= j0 < x1.size - 1:
        w = (t15[cont] - m0) / 60.0
        drift = TR_CONT_SD_M * rng.standard_normal()
        out[cont] = xo[j0] + w * (s1[j0] - s1[j0 + 1] + drift) + fine[cont]
    span = transient_span_min(dt_min)
    idx = np.flatnonzero(off & (t15 >= t_det - 1e-6) & (t15 < t_det + 60.0 * span))
    sd = transient_sd((t15[idx] - t_b) / 60.0, dt_min, fine=True)
    x = sd * rng.standard_normal(idx.size)
    det = np.flatnonzero(np.abs(t15[idx] - t_det) < 1e-6)
    if det.size:
        x[det[0]] = rng.choice((-1.0, 1.0)) * rng.uniform(*TR_DET_M)
    line = np.interp(t15[idx], t1, xo)              # the line the record shows through the whole minutes
    burst = np.flatnonzero(t15[idx] < t_b + DT15_S * BURST_N - 1e-6)
    while burst.size and np.max(np.abs(out[idx[burst]] + x[burst] - line[burst])) < TR_BURST_MIN_M:
        free = burst if not det.size else burst[burst != det[0]]
        x[free] = sd[free] * rng.standard_normal(free.size)
    out[idx] += x
    return out, xo


# ---------------------------------------------------------------- the background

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
            seismic: str = "draw", transient: bool = True) -> dict[str, Any]:
    """Emulate one DART for one scenario. ``background15`` is the real 15-min record (epoch s, m) spanning at least
    origin - 3 d to origin + 24 h; ``signal_t``/``signal_eta`` the solver's series (epoch s, m; None = no tsunami).
    ``seismic`` is "draw" (seeded), "mode" (trigger at the median time if P >= 0.5) or "off".
    A bottom-pressure sensor rides the seafloor, so it records the sea surface minus the coseismic seafloor
    displacement: when the solver's series starts at the origin, its first value (the initial uplift at the site)
    is subtracted.
    dartsim-2: a seismic trigger brings its transient (``seismic_noise``; ``transient=False`` leaves it out), and the
    record is checked to read back as seismic exactly when it has one (``seismic_bursts``: its first seismic burst is
    this one); in the rare case it would not (a gap in the 15-min record at the trigger, or a burst that runs into
    another), the transient is left out. The signal on the 15-s grid is linear between whole UTC minutes, and
    dartsim-3's capped cubic of the whole-minute record (signal and noise together, ``cubic_dev``) is added to the
    off-minute samples.
    Returns V1's build_samples dict plus {cause ("seismic", "tda" or None), seismic_trigger_utc,
    tda_first_exceedance_utc (the burst start the first exceedance implies: detection - BURST_LEAD_S),
    episodes_model, transient (the seismic burst start, or None)}."""
    rng = np.random.Generator(np.random.PCG64(seed))
    base = background_level(background15)
    a, b = origin - HISTORY_S - 3600.0, origin + D.WINDOW_AFTER_S + 6 * 3600.0
    t15 = np.arange(math.floor(a / DT15_S) * DT15_S, b, DT15_S)
    from tsunamisim_v2 import realday as R

    t1 = math.floor(t15[0] / 60.0) * 60.0 + 60.0 * np.arange(math.ceil((t15[-1] - t15[0]) / 60.0) + 3)
    x1 = R.simulate_ar(t1.size, noise_model, rng)

    if signal_t is not None and signal_eta is not None:
        uplift = float(signal_eta[0]) if signal_t[0] <= origin + 1.0 else 0.0
        eta_p = np.asarray(signal_eta, float) - uplift
    else:
        eta_p = None

    def sig(x: np.ndarray) -> np.ndarray:
        if eta_p is None:
            return np.zeros_like(np.asarray(x, float))
        return np.interp(x, signal_t, eta_p, left=0.0, right=float(eta_p[-1]))

    def sig_lin(x: np.ndarray) -> np.ndarray:       # on the 15-s grid: linear between whole UTC minutes, so the
        x = np.asarray(x, float)                     # off-minute samples carry nothing the whole minutes do not
        a = np.floor(x / 60.0) * 60.0
        w = (x - a) / 60.0
        return (1.0 - w) * sig(a) + w * sig(a + 60.0)

    if seismic == "draw":
        ts = seismic_draw(rng, mw, dist_km, params)
    elif seismic == "mode":
        ts = seismic_time_median(dist_km, params) if seismic_probability(mw, dist_km, params) >= 0.5 else None
    else:
        ts = None
    trig = [origin + ts * 60.0] if ts is not None else []
    t_b = burst_start(trig[0]) if trig else None
    bt = np.array([t for t, h in background15 if math.isfinite(h)], float)
    bh = np.array([h for _, h in background15 if math.isfinite(h)], float)

    def level15(x: np.ndarray) -> np.ndarray:       # the real 15-min record already carries its own noise
        return np.interp(x, bt, bh) + sig(x)

    def build(with_transient: bool):
        rng2 = np.random.Generator(np.random.PCG64([seed, 2]))
        noise, _ = seismic_noise(t15, t1, x1, t_b if with_transient else None, origin, rng2, sig(t1))
        h15 = base(t15) + noise + sig_lin(t15)
        res = tda(h15)
        exc = t15[res["exceed"] & (t15 >= origin)] - BURST_LEAD_S
        eps = episodes(trig, list(exc))

        def level_fine(x: np.ndarray) -> np.ndarray:
            x = np.asarray(x, float)
            return base(x) + sig_lin(x) + np.interp(x, t15, noise)

        rows = ndbc_rows(bt, level15, level_fine, eps, bursts=trig)
        known = [{"start": e["start"], "trigger": burst_start(e["trigger"]), "end": e["end"]} for e in eps]
        return D.build_samples(rows, origin, known_episodes=known), exc, eps

    def classified(o: dict) -> list[float]:
        S = o["samples"]
        return seismic_bursts(np.array([D.epoch(r[0]) for r in S]),
                              np.array([np.nan if r[1] is None else r[1] for r in S], float),
                              np.array([r[2] for r in S], float), origin)

    out, exc, eps = build(transient and t_b is not None)
    used = t_b if (transient and t_b is not None) else None
    if used is not None and classified(out)[:1] != [used]:
        out, exc, eps = build(False)       # the record would not read back as this burst's: leave the transient out
        used = None
    if used is None and classified(out):
        raise RuntimeError("dartsim: a burst without a transient reads back as seismic")   # impossible by construction
    first_exc = float(exc[0]) if exc.size else None
    out["cause"] = None
    if eps:
        t_first = eps[0]["trigger"]
        out["cause"] = "seismic" if trig and abs(t_first - trig[0]) < 0.01 else "tda"
    out["seismic_trigger_utc"] = D.iso(trig[0]) if trig else None
    out["tda_first_exceedance_utc"] = D.iso(first_exc) if first_exc is not None else None
    out["episodes_model"] = [{k: D.iso(v) for k, v in e.items()} for e in eps]
    out["transient"] = D.iso(used) if used is not None else None
    return out
