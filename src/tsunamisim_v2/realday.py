"""Real-day pool for the Kuril-Kamchatka Tier-1 slice (docs/v2/realworld.md, section 1).

A synthetic episode is recorded on a real day: the real tide-gauge and DART records of that day, with their real
noise and real outages, plus the synthetic signal (docs/v2/PLAN.md, episode recipe, and decision 4). This module
holds the pure parts: the zone's station set, the deterministic choice of days, outage masks, and the noise model
(AR(2) per station-day, the fallback of decision 4 and the oracle's likelihood). The downloads and the V1-format
records are built by ``scripts/v2_fetch_realdays.py`` with V1's own fetch code (``scripts/fetch_dart.py``,
``scripts/fetch_sealevel.py``).

numpy and the standard library only. Every function is deterministic.
"""
from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np

DAY_S = 86400.0

# ---------------------------------------------------------------- zone and stations

ZONE_ID = "kuril-kamchatka"
# Points along the trench from Hokkaido (Tokachi) to the Commander Islands (lat, lon); docs/v2/PLAN.md, M2 table.
ZONE_POINTS = ((41.8, 143.9), (43.6, 147.6), (46.4, 152.9), (49.8, 157.4), (52.5, 160.3), (55.2, 165.0))
DART_RADIUS_KM = 9000.0   # V1's rule (tsunamisim_core.dart.RADIUS_KM), applied to the nearest zone point

# ---------------------------------------------------------------- the pool of days

POOL_FIRST_YEAR, POOL_LAST_YEAR = 2016, 2025
BLOCK_DAYS = 5            # anchor days per block (consecutive)
N_BLOCKS = 73             # 73 x 5 = 365 anchor days
MIN_BLOCK_GAP_DAYS = 15   # block starts at least this far apart: the blocks' data spans never overlap
EXCLUDE_MW = 7.0          # no ComCat M >= 7 earthquake (any depth, anywhere) inside a block's data span
POOL_SEED = 20160101
# Data spans relative to a block's first anchor day S (00:00 UTC), in days. An origin can fall anywhere in
# [S, S + BLOCK_DAYS). V1's gauge files need origin - 24 h .. origin + 36 h, the IOC agent tide fit origin - 7 d
# .. origin - 1 h (V1 fetches IOC from origin - 7 d to origin + 2 d), V1's DART files origin - 3 d .. origin + 24 h.
SPAN_IOC = (-7.0, BLOCK_DAYS + 2.0)
SPAN_COOPS = (-1.0, BLOCK_DAYS + 2.0)
SPAN_COOPS_PRED = (-2.0, BLOCK_DAYS + 2.0)
SPAN_DART = (-3.0, BLOCK_DAYS + 1.0)
SPAN_ALL = (min(SPAN_IOC[0], SPAN_DART[0]), max(SPAN_IOC[1], SPAN_DART[1]))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def zone_distance_km(lat: float, lon: float) -> float:
    """Distance from (lat, lon) to the nearest zone point."""
    return min(haversine_km(a, b, lat, lon) for a, b in ZONE_POINTS)


def day_epoch(y: int, m: int, d: int) -> float:
    return datetime(y, m, d, tzinfo=UTC).timestamp()


def iso_day(t: float) -> str:
    return datetime.fromtimestamp(round(t), tz=UTC).strftime("%Y-%m-%d")


def select_blocks(quake_times: list[float], seed: int = POOL_SEED, n_blocks: int = N_BLOCKS) -> list[dict]:
    """The pool's blocks of consecutive anchor days, a deterministic function of the seed and the M >= 7 times.

    Rule: n_blocks // 10 blocks in each year 2016-2025 and the remainder in years drawn by the seed. Within a year,
    block starts are drawn uniformly (numpy PCG64 with ``seed``) from the days whose block lies inside the year and
    whose data span SPAN_ALL holds no M >= EXCLUDE_MW earthquake, rejecting a start closer than MIN_BLOCK_GAP_DAYS
    to one already drawn. Blocks are returned sorted by start, with ids ``rd-YYYYMMDD``.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    years = list(range(POOL_FIRST_YEAR, POOL_LAST_YEAR + 1))
    per_year = {y: n_blocks // len(years) for y in years}
    extra = rng.choice(len(years), size=n_blocks - sum(per_year.values()), replace=False)
    for i in sorted(int(k) for k in extra):
        per_year[years[i]] += 1
    qt = np.sort(np.asarray(quake_times, float))
    chosen: list[float] = []
    for y in years:
        first, last = day_epoch(y, 1, 1), day_epoch(y + 1, 1, 1) - BLOCK_DAYS * DAY_S
        starts = np.arange(first, last + 1.0, DAY_S)
        ok = []
        for s in starts:
            lo, hi = s + SPAN_ALL[0] * DAY_S, s + SPAN_ALL[1] * DAY_S
            k = np.searchsorted(qt, lo)
            if k < qt.size and qt[k] < hi:
                continue
            ok.append(s)
        ok = np.array(ok)
        got = 0
        order = rng.permutation(ok.size)
        for j in order:
            s = float(ok[j])
            if all(abs(s - c) >= MIN_BLOCK_GAP_DAYS * DAY_S for c in chosen):
                chosen.append(s)
                got += 1
                if got == per_year[y]:
                    break
        if got < per_year[y]:
            raise ValueError(f"year {y}: only {got} eligible blocks")
    chosen.sort()
    out = []
    for s in chosen:
        out.append({"block_id": "rd-" + datetime.fromtimestamp(s, tz=UTC).strftime("%Y%m%d"),
                    "start_utc": datetime.fromtimestamp(s, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "days": [iso_day(s + k * DAY_S) for k in range(BLOCK_DAYS)]})
    return out


# ---------------------------------------------------------------- outage masks

def runs_of_false(ok: np.ndarray) -> list[tuple[int, int]]:
    """[(start, stop)) index runs where ``ok`` is False (the outages of a sample grid)."""
    ok = np.asarray(ok, bool)
    if ok.size == 0:
        return []
    d = np.diff(np.concatenate([[1], ok.astype(np.int8), [1]]))
    return list(zip(np.flatnonzero(d == -1).tolist(), np.flatnonzero(d == 1).tolist(), strict=True))


def mask_from_runs(n: int, runs: list[tuple[int, int]]) -> np.ndarray:
    ok = np.ones(n, bool)
    for a, b in runs:
        ok[a:b] = False
    return ok


# ---------------------------------------------------------------- native quantum (finding 3)

QUANTA_M = (0.01, 0.001)    # candidate native quanta of a gauge record, coarsest first
QUANTUM_SHARE = 0.99        # share of the finite pre-origin samples that must lie on the lattice
QUANTUM_MIN_N = 50


def native_quantum(x) -> float | None:
    """A record's native quantum: the coarsest of QUANTA_M on whose lattice at least QUANTUM_SHARE of the finite
    samples lie (IOC's cm radars and floats, against mm elsewhere), else None. The generator reads it from the real
    record before the origin and dithers the record by it (``dither``)."""
    v = np.asarray(x, np.float64)
    v = v[np.isfinite(v)]
    if v.size < QUANTUM_MIN_N:
        return None
    for q in QUANTA_M:
        if float(np.mean(np.abs(v / q - np.rint(v / q)) < 1e-6)) >= QUANTUM_SHARE:
            return q
    return None


def dither(q: float | None, n: int, seed: int) -> np.ndarray:
    """Finding 3, option B: a uniform dither of one quantum, U(-q/2, q/2), that de-quantises a record stored on a q
    lattice (zeros when q is None). The generator adds it to the whole real record before the signal, so the record
    shows no lattice before or after the origin and the signal enters unrounded: the oracle's linear filter holds, and
    what is left is the file's mm rounding, which the noise fit before the origin already includes. It depends only
    on the seed, never on the scenario."""
    if q is None:
        return np.zeros(int(n))
    return np.random.default_rng(int(seed)).uniform(-0.5 * q, 0.5 * q, int(n))


# ---------------------------------------------------------------- AR(2) noise model

def _lag_matrix(x: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([x[p - k - 1:x.size - k - 1] for k in range(p)])
    return X, x[p:]


def fit_ar(x: np.ndarray, p: int = 2) -> dict:
    """Conditional least-squares AR(p) on a series with gaps (NaN): every run of p + 1 finite consecutive samples is
    one equation. The mean is removed first. Returns {p, phi, sigma, mean, n}; ``phi`` is shrunk toward 0 until the
    process is stationary (all roots of 1 - sum phi_k z^k outside the unit circle)."""
    x = np.asarray(x, float)
    mean = float(np.nanmean(x)) if np.isfinite(x).any() else 0.0
    y = x - mean
    X, t = _lag_matrix(y, p)
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(t)
    if ok.sum() < 5 * p + 5:
        return {"p": p, "phi": [0.0] * p, "sigma": float(np.nanstd(y)) if np.isfinite(y).any() else float("nan"),
                "mean": mean, "n": int(ok.sum())}
    phi, *_ = np.linalg.lstsq(X[ok], t[ok], rcond=None)
    for _ in range(50):
        if is_stationary(phi):
            break
        phi = phi * 0.98
    e = t[ok] - X[ok] @ phi
    return {"p": p, "phi": [float(v) for v in phi], "sigma": float(np.sqrt(np.mean(e * e))), "mean": mean,
            "n": int(ok.sum())}


def mix_logpdf(r: np.ndarray, sigma, lam: np.ndarray, logw: np.ndarray) -> np.ndarray:
    """log density of r under the Gaussian scale mixture sum_c w_c N(0, (lam_c sigma)^2) (sigma scalar or the shape
    of r; lam, logw [K])."""
    r = np.asarray(r, np.float64)
    s = np.asarray(sigma, np.float64)
    a = (logw - np.log(lam) - 0.5 * math.log(2.0 * math.pi))[(None,) * r.ndim] - np.log(s)[..., None] \
        - 0.5 * (r[..., None] / (np.asarray(lam)[(None,) * r.ndim] * s[..., None])) ** 2
    mx = a.max(axis=-1)
    return mx + np.log(np.exp(a - mx[..., None]).sum(axis=-1))


def mix_resp(r: np.ndarray, sigma, lam: np.ndarray, logw: np.ndarray) -> np.ndarray:
    """[..., K] the component responsibilities of r under ``mix_logpdf``'s mixture."""
    r = np.asarray(r, np.float64)
    s = np.asarray(sigma, np.float64)
    a = (logw - np.log(lam))[(None,) * r.ndim] - 0.5 * (r[..., None] / (np.asarray(lam)[(None,) * r.ndim]
                                                                       * s[..., None])) ** 2
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def fit_ar_mix(x: np.ndarray, p: int, lam, w, iters: int = 30) -> dict:
    """AR(p) whose innovations are a Gaussian scale mixture (sd lam_c sigma with probability w_c; lam_0 = 1 is the
    core) with lam and w given, by EM on a series with gaps (every run of p + 1 finite consecutive samples is one
    equation, as ``fit_ar``): the E step takes each equation's component responsibilities, the M step weighted
    least squares for phi (weights E[1 / lam^2]) and sigma^2 = mean of E[r^2 / lam^2]. Starts from ``fit_ar`` with a
    robust sigma (1.4826 MAD); the mean is removed first and phi kept stationary, as ``fit_ar``. Returns ``fit_ar``'s
    keys with sigma the core sd."""
    lam = np.asarray(lam, np.float64)
    logw = np.log(np.maximum(np.asarray(w, np.float64), 1e-300))
    m0 = fit_ar(x, p)
    x = np.asarray(x, float)
    y = x - float(m0["mean"])
    X, t = _lag_matrix(y, p)
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(t)
    if ok.sum() < 5 * p + 5:
        return m0
    X, t = X[ok], t[ok]
    phi = np.asarray(m0["phi"], float)
    r = t - X @ phi
    sig = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    if not sig > 0.0:
        sig = float(np.sqrt(np.mean(r * r)))
    if not sig > 0.0:
        return m0
    for _ in range(iters):
        rho = mix_resp(r, sig, lam, logw)
        q = rho @ (1.0 / lam ** 2)
        sq = np.sqrt(q)
        phi_new, *_ = np.linalg.lstsq(X * sq[:, None], t * sq, rcond=None)
        for _ in range(50):
            if is_stationary(phi_new):
                break
            phi_new = phi_new * 0.98
        r = t - X @ phi_new
        sig_new = float(np.sqrt(np.sum(q * r * r) / r.size))
        done = abs(sig_new - sig) <= 1e-6 * sig and np.allclose(phi_new, phi, atol=1e-7)
        phi, sig = phi_new, sig_new
        if done or not sig > 0.0:
            break
    return {"p": p, "phi": [float(v) for v in phi], "sigma": sig, "mean": float(m0["mean"]), "n": int(ok.sum())}


def simulate_ar_mix(n: int, model: dict, rng: np.random.Generator, scale=None, burn: int = 200) -> np.ndarray:
    """A sample path of length n of the AR model with scale-mixture innovations (``model``: p, phi, sigma, lam, w):
    innovation k is lam_c sigma scale_k N(0, 1) with c drawn with probability w_c (``scale`` [n]: the innovation sd's
    multiplier per sample, 1 in the burn-in)."""
    p, phi, sig = model["p"], np.asarray(model["phi"], float), float(model["sigma"])
    lam, w = np.asarray(model["lam"], float), np.asarray(model["w"], float)
    c = rng.choice(lam.size, size=n + burn, p=w / w.sum())
    s = np.ones(n + burn) if scale is None else np.concatenate([np.ones(burn), np.asarray(scale, float)])
    z = rng.standard_normal(n + burn) * sig * lam[c] * s
    x = np.zeros(n + burn)
    for i in range(p, n + burn):
        x[i] = z[i] + float(np.dot(phi, x[i - p:i][::-1]))
    return x[burn:]


def is_stationary(phi) -> bool:
    phi = np.asarray(phi, float)
    if phi.size == 0:
        return True
    roots = np.roots(np.concatenate([-phi[::-1], [1.0]]))
    return bool(np.all(np.abs(roots) > 1.0 + 1e-9))


def innovations(x: np.ndarray, model: dict) -> np.ndarray:
    """One-step prediction errors of ``x`` under ``model`` where the p previous samples are finite (others NaN)."""
    p = model["p"]
    y = np.asarray(x, float) - model["mean"]
    out = np.full(y.size, np.nan)
    if y.size <= p:
        return out
    X, t = _lag_matrix(y, p)
    out[p:] = t - X @ np.asarray(model["phi"], float)
    return out


def ar_loglik(x: np.ndarray, model: dict) -> float:
    """Gaussian log-likelihood of ``x`` (NaN = missing) under the AR model, conditional on the first p samples of
    every finite run. This is the oracle's per-station likelihood of a residual series (obs - signal)."""
    e = innovations(x, model)
    e = e[np.isfinite(e)]
    s2 = model["sigma"] ** 2
    return float(-0.5 * (e.size * math.log(2 * math.pi * s2) + np.sum(e * e) / s2))


# ---------------------------------------------------------------- AR(p) by BIC, exact likelihood with gaps
# (docs/v2/realworld.md, "Decision 12, follow-up": it failed its gate alone; it is the noise part of option C's
# tide-error likelihood below)

P_MAX_BIC = 16          # orders tried: 1 .. P_MAX_BIC
COND_SPAN_MAX = 32      # a one-step predictive conditions on at most this many samples back (see ar_conditioners)


def ar_autocov(phi, sigma: float, nlag: int) -> np.ndarray:
    """gamma(0 .. nlag) of the stationary AR(p) with coefficients phi and innovation sd sigma."""
    phi = np.asarray(phi, float)
    p = phi.size
    g = np.zeros(max(nlag, p) + 1)
    if p == 0:
        g[0] = sigma * sigma
        return g[:nlag + 1]
    A = np.eye(p + 1)
    for h in range(p + 1):
        for lag in range(1, p + 1):
            A[h, abs(h - lag)] -= phi[lag - 1]
    b = np.zeros(p + 1)
    b[0] = sigma * sigma
    g[:p + 1] = np.linalg.solve(A, b)
    for h in range(p + 1, g.size):
        g[h] = float(np.dot(phi, g[h - p:h][::-1]))
    return g[:nlag + 1]


def ar_conditioners(fin: np.ndarray, phi, sigma: float, span_max: int = COND_SPAN_MAX) -> dict:
    """The one-step predictive of every finite sample of a zero-mean stationary AR(p) series with finiteness mask
    ``fin``, given every finite sample before it: what the Kalman filter gives, by Gaussian conditioning.

    By the Markov property the predictive of y_k needs only the finite samples from the start of the last run of p
    finite samples before k. When that run is the p samples just before k, it is the plain AR innovation
    (coefficients phi, variance sigma^2). Otherwise it is Gaussian conditioning on the AR's autocovariances. The span
    is capped at ``span_max`` samples: where no run of p finite samples ends inside it (and finite samples exist
    before it), the predictive conditions on the finite samples inside the cap ("approx", not exact).

    Returns, over the finite samples in order: k [m], idx [m, W] (the conditioning samples, newest first, padded
    with the oldest one), a [m, W] (prediction = sum a * y[idx]; 0 on padding), var [m], approx [m] (bool)."""
    fin = np.asarray(fin, bool)
    phi = np.asarray(phi, float)
    p = phi.size
    n = fin.size
    ks = np.flatnonzero(fin)
    m = ks.size
    run = np.zeros(n, np.int64)                       # finite samples in a row ending at each index
    c = 0
    for i in range(n):
        c = c + 1 if fin[i] else 0
        run[i] = c
    s2 = float(sigma) ** 2
    W = max(p, 1)
    regular = (ks >= p) & (run[np.maximum(ks - 1, 0)] >= p) if p > 0 else np.ones(m, bool)
    irr = np.flatnonzero(~regular)
    rows_idx: dict[int, np.ndarray] = {}
    rows_a: dict[int, np.ndarray] = {}
    var = np.full(m, s2)
    approx = np.zeros(m, bool)
    if irr.size:
        g = ar_autocov(phi, sigma, span_max + p + 1)
        full = np.flatnonzero(run >= p) if p > 0 else np.arange(n)      # ends of runs of p finite samples
        for q in irr:
            k = int(ks[q])
            j = np.searchsorted(full, k, side="left") - 1                  # the last run end before k
            if p > 0 and j >= 0 and int(full[j]) - p + 1 >= k - span_max:
                start = int(full[j]) - p + 1
            else:
                start = max(0, k - span_max)
                approx[q] = bool(start > 0 and fin[:start].any())
            J = np.flatnonzero(fin[start:k])[::-1] + start                 # newest first
            if J.size == 0:
                var[q] = g[0]
                rows_idx[q], rows_a[q] = np.zeros(0, np.int64), np.zeros(0)
                continue
            S = g[np.abs(J[:, None] - J[None, :])]
            r = g[k - J]
            a = np.linalg.solve(S, r)
            v = g[0] - float(r @ a)
            var[q] = max(v, s2) if np.isfinite(v) else s2
            rows_idx[q], rows_a[q] = J, a
            W = max(W, J.size)
    idx = np.zeros((m, W), np.int64)
    A = np.zeros((m, W))
    if p > 0:
        reg = np.flatnonzero(regular)
        lagi = ks[reg][:, None] - np.arange(1, p + 1)[None, :]
        idx[reg, :p] = lagi
        idx[reg, p:] = lagi[:, -1:]
        A[reg, :p] = phi[None, :]
    for q in irr:
        J = rows_idx[q]
        if J.size:
            idx[q, :J.size] = J
            idx[q, J.size:] = J[-1]
            A[q, :J.size] = rows_a[q]
        else:
            idx[q, :] = ks[q]                    # no conditioning samples: all-zero coefficients
    return {"k": ks, "idx": idx, "a": A, "var": var, "approx": approx}


def ar_predict(x: np.ndarray, model: dict, span_max: int = COND_SPAN_MAX) -> dict:
    """One-step predictive of every finite sample of x (NaN = missing) under ``model`` ({p, phi, sigma, mean}),
    given every finite sample before it (``ar_conditioners``): k, e (the prediction error), sd, approx."""
    y = np.asarray(x, float) - float(model["mean"])
    fin = np.isfinite(y)
    cnd = ar_conditioners(fin, model["phi"], float(model["sigma"]), span_max)
    yz = np.where(fin, y, 0.0)
    e = yz[cnd["k"]] - np.einsum("mw,mw->m", cnd["a"], yz[cnd["idx"]])
    return {"k": cnd["k"], "e": e, "sd": np.sqrt(cnd["var"]), "approx": cnd["approx"]}


def ar_exact_loglik(x: np.ndarray, model: dict, span_max: int = COND_SPAN_MAX) -> float:
    """Exact Gaussian log-likelihood of the finite samples of x (stationary start, gaps missing; ``ar_predict``)."""
    pr = ar_predict(x, model, span_max)
    v = pr["sd"] ** 2
    return float(-0.5 * np.sum(np.log(2.0 * math.pi * v) + pr["e"] ** 2 / v))


def _shrink_stationary(phi: np.ndarray) -> np.ndarray:
    for _ in range(2000):
        if is_stationary(phi):
            return phi
        phi = phi * 0.98
    return phi * 0.0


def fit_ar_bic(x: np.ndarray, p_max: int = P_MAX_BIC, span_max: int = COND_SPAN_MAX) -> dict:
    """AR(p) on a series with gaps (NaN), p = 1 .. p_max by BIC on the exact likelihood (docs/v2/realworld.md,
    "Decision 12, follow-up"). For each p: the mean removed, phi by conditional least squares on every run of
    p + 1 finite samples, shrunk to stationarity, sigma the residual rms; BIC = -2 l + (p + 2) ln n with l the exact
    log-likelihood of the n finite samples (``ar_exact_loglik``). Returns the chosen {p, phi, sigma, mean, n, bic,
    kind: "ar_bic", bic_by_p}; an AR(1)-or-less fallback (``fit_ar``) when too few samples for any order."""
    x = np.asarray(x, float)
    mean = float(np.nanmean(x)) if np.isfinite(x).any() else 0.0
    y = x - mean
    nfin = int(np.isfinite(y).sum())
    best, table = None, {}
    for p in range(1, p_max + 1):
        if y.size <= p:
            break
        X, t = _lag_matrix(y, p)
        ok = np.all(np.isfinite(X), axis=1) & np.isfinite(t)
        if ok.sum() < 5 * p + 5:
            break
        phi, *_ = np.linalg.lstsq(X[ok], t[ok], rcond=None)
        phi = _shrink_stationary(np.asarray(phi, float))
        e = t[ok] - X[ok] @ phi
        sig = float(np.sqrt(np.mean(e * e)))
        if not (sig > 0.0):
            continue
        mdl = {"p": p, "phi": [float(v) for v in phi], "sigma": sig, "mean": mean, "n": nfin}
        ll = ar_exact_loglik(x, mdl, span_max)
        bic = -2.0 * ll + (p + 2) * math.log(max(nfin, 2))
        table[p] = round(bic, 3)
        if best is None or bic < best["bic"]:
            best = dict(mdl, bic=bic)
    if best is None:
        m = fit_ar(x, 1)
        return dict(m, kind="ar_bic", bic=None, bic_by_p={})
    return dict(best, kind="ar_bic", bic_by_p=table)


# ---------------------------------------------------------------- tide-error state (decision 12, option C)
#
# docs/v2/realworld.md, "Decision 12, option C". After t_end (the end of the data the tide and the AR are fitted on)
# the residual is r = s + n: n the window's AR(p), s the tide error
#   s(t) = l(t) + d tau / 24 + a_D cos(w_D tau) + b_D sin(w_D tau) + a_S cos(w_S tau) + b_S sin(w_S tau),
# tau in hours since t_end, x = (l, d, a_D, b_D, a_S, b_S) ~ N(0, diag(p0)) at t_end, l a random walk (variance
# q per hour), the rest fixed.

TE_OMEGA_D = math.radians(0.5 * (15.0410686 + 13.9430356))   # rad/h: the mean of K1 and O1
TE_OMEGA_S = math.radians(28.9841042)                         # rad/h: M2
TE_NX = 6


def te_basis(tau_h) -> np.ndarray:
    """[n, 6]: the tide error's observation row at hours tau since t_end (zeros before t_end)."""
    tau = np.asarray(tau_h, float)
    on = (tau >= 0.0).astype(float)
    return on[:, None] * np.column_stack([np.ones_like(tau), tau / 24.0, np.cos(TE_OMEGA_D * tau),
                                          np.sin(TE_OMEGA_D * tau), np.cos(TE_OMEGA_S * tau),
                                          np.sin(TE_OMEGA_S * tau)])


def tide_band_amplitudes(tau_h, tide) -> tuple[float, float]:
    """(A_D, A_S): amplitudes of a tide prediction in the diurnal and semidiurnal bands, by least squares over the
    fit window on 1, tau, and cos/sin at TE_OMEGA_D and TE_OMEGA_S (tau in hours, any origin)."""
    tau = np.asarray(tau_h, float)
    y = np.asarray(tide, float)
    ok = np.isfinite(y)
    X = np.column_stack([np.ones_like(tau), tau / 24.0, np.cos(TE_OMEGA_D * tau), np.sin(TE_OMEGA_D * tau),
                         np.cos(TE_OMEGA_S * tau), np.sin(TE_OMEGA_S * tau)])[ok]
    c, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    return float(math.hypot(c[2], c[3])), float(math.hypot(c[4], c[5]))


def te_prior(params: dict, A_D, A_S, rrms) -> tuple[np.ndarray, np.ndarray]:
    """(p0 [W, 6], q [W]): the tide error's start variances and the level's random-walk variance per hour, from the
    class parameters {form: "absolute" | "relative", sigma_l, sqrt_q, sigma_d, kappa_D, kappa_S} and each window's
    band amplitudes and in-sample residual rms (the relative form scales sigma_l, sqrt_q, sigma_d by it)."""
    A_D = np.atleast_1d(np.asarray(A_D, float))
    A_S = np.atleast_1d(np.asarray(A_S, float))
    sc = np.atleast_1d(np.asarray(rrms, float)) if params["form"] == "relative" else np.ones_like(A_D)
    p0 = np.column_stack([(params["sigma_l"] * sc) ** 2, (params["sigma_d"] * sc) ** 2,
                          (params["kappa_D"] * A_D) ** 2, (params["kappa_D"] * A_D) ** 2,
                          (params["kappa_S"] * A_S) ** 2, (params["kappa_S"] * A_S) ** 2])
    return p0, (params["sqrt_q"] * sc) ** 2


def _ar_shift(m: np.ndarray, P: np.ndarray, phi: np.ndarray, off: int) -> tuple[np.ndarray, np.ndarray]:
    """F m, F P F' for the AR block at [off, off + p) (newest first): n_new = phi . lags, the lags shift by one."""
    lag_m = m[:, off:]
    m2 = np.concatenate([m[:, :off], np.einsum("wp,wp->w", phi, lag_m)[:, None], lag_m[:, :-1]], axis=1)
    rows = P[:, off:, :]
    P1 = np.concatenate([P[:, :off, :], np.einsum("wp,wps->ws", phi, rows)[:, None, :], rows[:, :-1, :]], axis=1)
    cols = P1[:, :, off:]
    P2 = np.concatenate([P1[:, :, :off], np.einsum("wp,wsp->ws", phi, cols)[:, :, None], cols[:, :, :-1]], axis=2)
    return m2, P2


def ar_lag_state(Y: np.ndarray, phi: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kalman filter of a batch of zero-mean AR(p) windows (all the same p) over their samples Y [W, n] (NaN =
    missing), stationary start: mean [W, p] and covariance [W, p, p] of (n(k-1), .., n(k-p)) after the last sample,
    given every finite sample (exact)."""
    Y = np.asarray(Y, float)
    phi = np.asarray(phi, float)
    W, p = phi.shape
    sig2 = np.asarray(sigma, float) ** 2
    m = np.zeros((W, p))
    P = np.zeros((W, p, p))
    for w in range(W):
        g = ar_autocov(phi[w], float(np.sqrt(sig2[w])), p)
        P[w] = g[np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])]
    for k in range(Y.shape[1]):
        m, P = _ar_shift(m, P, phi, 0)
        P[:, 0, 0] += sig2
        y = Y[:, k]
        ok = np.isfinite(y)
        if ok.any():
            v = P[ok, 0, 0]
            g = P[ok, :, 0] / v[:, None]
            e = y[ok] - m[ok, 0]
            m[ok] += g * e[:, None]
            P[ok] -= g[:, :, None] * P[ok, 0, :][:, None, :]
    return m, P


def te_filter(Y: np.ndarray, m_ar: np.ndarray, P_ar: np.ndarray, phi: np.ndarray, sigma: np.ndarray,
              tau_h: np.ndarray, p0: np.ndarray, q: np.ndarray) -> dict:
    """The one-step predictives of a batch of windows after t_end under AR(p) + tide error (all the same p).

    Y [W, n]: the zero-mean residual at the samples after t_end (NaN = missing); m_ar, P_ar: ``ar_lag_state`` over the
    samples before them; tau_h [n]: hours since t_end of each sample (shared by the batch); p0 [W, 6], q [W]
    (``te_prior``; zeros give the plain AR predictive). Returns e, v [W, n] (prediction error and variance; NaN where
    Y is missing) and loglik [W] (the sum of the one-step log densities)."""
    Y = np.asarray(Y, float)
    W, n = Y.shape
    p = phi.shape[1]
    S = TE_NX + p
    m = np.concatenate([np.zeros((W, TE_NX)), m_ar], axis=1)
    P = np.zeros((W, S, S))
    P[:, :TE_NX, :TE_NX] = p0[:, :, None] * np.eye(TE_NX)[None]
    P[:, TE_NX:, TE_NX:] = P_ar
    sig2 = np.asarray(sigma, float) ** 2
    Hb = te_basis(tau_h)
    E = np.full((W, n), np.nan)
    V = np.full((W, n), np.nan)
    ll = np.zeros(W)
    for j in range(n):
        m, P = _ar_shift(m, P, phi, TE_NX)
        P[:, TE_NX, TE_NX] += sig2
        if j > 0:
            P[:, 0, 0] += q * (float(tau_h[j]) - float(tau_h[j - 1]))
        h = np.concatenate([Hb[j], [1.0], np.zeros(p - 1)])
        Ph = P @ h
        v = Ph @ h
        mu = m @ h
        y = Y[:, j]
        ok = np.isfinite(y)
        if ok.any():
            e = y[ok] - mu[ok]
            vv = v[ok]
            E[ok, j], V[ok, j] = e, vv
            ll[ok] += -0.5 * (np.log(2.0 * math.pi * vv) + e * e / vv)
            g = Ph[ok] / vv[:, None]
            m[ok] += g * e[:, None]
            P[ok] -= g[:, :, None] * Ph[ok][:, None, :]
    return {"e": E, "v": V, "loglik": ll}


def simulate_ar(n: int, model: dict, rng: np.random.Generator, burn: int = 200) -> np.ndarray:
    """A stationary AR sample path of length n (the decision-4 fallback noise where no real window exists)."""
    p, phi, sig = model["p"], np.asarray(model["phi"], float), float(model["sigma"])
    z = rng.standard_normal(n + burn) * sig
    x = np.zeros(n + burn)
    for i in range(p, n + burn):
        x[i] = z[i] + float(np.dot(phi, x[i - p:i][::-1]))
    return x[burn:]


# ---------------------------------------------------------------- Ljung-Box (numpy-only chi-square tail)

def _gammq(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) (Numerical Recipes: series below a + 1, continued fraction above)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    b = x + 1.0 - a
    c, d = 1.0 / 1e-300, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(q: float, k: int) -> float:
    return _gammq(0.5 * k, 0.5 * q)


def ljung_box(e: np.ndarray, lags: int = 20, fitdf: int = 2) -> tuple[float, float]:
    """Ljung-Box Q over ``lags`` autocorrelations of the finite values of ``e`` (gaps are skipped pairwise), and its
    p-value against chi-square with lags - fitdf degrees of freedom."""
    e = np.asarray(e, float)
    ok = np.isfinite(e)
    n = int(ok.sum())
    if n <= lags + 1:
        return float("nan"), float("nan")
    z = np.where(ok, e - e[ok].mean(), 0.0)
    d = float(np.sum(z * z))
    r = np.array([np.sum(z[k:] * z[:-k]) / d for k in range(1, lags + 1)])
    q = float(n * (n + 2) * np.sum(r * r / (n - np.arange(1, lags + 1))))
    return q, chi2_sf(q, lags - fitdf)
