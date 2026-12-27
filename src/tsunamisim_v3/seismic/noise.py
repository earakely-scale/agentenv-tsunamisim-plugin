"""The seismic noise model per channel-day, its exact Gaussian innovations and the generator's draw from it
(docs/v3/seismic_likelihood.md, "The noise: what the generator injects and what the oracle assumes").

**The model.** A channel's noise is an AR(p) process with mean ``mean``, coefficients ``phi`` and innovation sd
``sigma``, fitted by ``fit_ar`` on the record before the switch: the channel's real samples in [switch - FIT_S,
switch), which the agent sees. The switch is a hidden time 10-60 minutes before the origin (decision 2a B,
``config.SWITCH_S``; before it the origin itself): the record is real before it and the model's after it, so its
character does not change at the origin. Below, "the origin" in k0 is that switch. The fit is Burg's (reflection coefficients from the forward and backward prediction
errors, each of modulus below 1, so the model is always stationary) on the window's longest run of finite samples,
with the order chosen by BIC up to ``p_max``. It is a fixed function of those samples, so the generator and the
oracle compute the same model from the same visible data.

Why Burg and not Yule-Walker (``method="yw"``, version seis-noise-ar-1): real broadband noise spans some 60-100 dB
between 1 mHz and the microseisms, and the biased autocovariance of Yule-Walker leaks across that range. On 80 real
hours before the calibration events (Z and N), a continuation drawn from the Yule-Walker model had 0.54-0.65 times
the hour's own rms at 1-10 mHz and 17-42 times it at 10-50 mHz (medians); from Burg's model 0.97-1.25 and 1.0-1.4.

**The generator's noise** (``simulate``) after the origin is a draw from that model, in runs: the samples the
channel has after the origin (its real outage mask) split into runs of consecutive samples. The run that continues
the record across the origin (the sample before the origin and at least ``p`` before it are present) continues the
AR recursion from the last p real samples; every other run starts from the AR's stationary distribution, independent
of the runs before it. The signal is added to it, and the real samples before the origin stay as they are.

**The oracle's likelihood** of the samples after the origin given those before it is then exactly the product of the
innovation densities of ``innovations``: a continuing run's samples have the AR one-step innovations (row k reads
samples k, k-1, ..., k-p with coefficients 1, -phi_1, ..., -phi_p and sd sigma), and a run that starts fresh has, for
its first m = min(p, run length) samples, the exact innovations of the stationary Gaussian N(0, Gamma_m) (Gamma the
AR's autocovariance; Cholesky Gamma_m = L L': row i reads samples a..a+i with coefficients L_ii (L^-1)_i and sd
L_ii), then the AR rows. L is not computed from Gamma: ``startup_rows`` gets its rows from Levinson's recursion on
the model's reflection coefficients (sample i's best prediction from the i before it and that prediction's error
variance), which is the same factor without forming Gamma, and stays exact when the AR's roots are close to the unit
circle (version 3: on real 5 sps records the Cholesky of Gamma failed for 2 of 5,055 fitted models). ``tests/test_v3_seismic.py`` checks the sum of innovation log densities against the dense
multivariate normal on small cases, with gaps.

numpy and scipy only; deterministic."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter, lfiltic

NOISE_VERSION = "seis-noise-ar-3"           # 3: start-up rows by Levinson (2: Burg; 1: Yule-Walker)
FIT_S = 3600.0                      # the fit window before the origin (s)
P_MAX = 32                          # the largest AR order BIC may choose
SIGMA_FLOOR = 1e-30


# ============================================================================ fit


def longest_run(x: np.ndarray) -> tuple[int, int]:
    """(start, stop) of the longest run of finite samples of x (the first, at a tie); (0, 0) if none."""
    f = np.isfinite(np.asarray(x, np.float64))
    if not f.any():
        return 0, 0
    d = np.diff(np.r_[0, f.astype(np.int8), 0])
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    i = int(np.argmax(stops - starts))
    return int(starts[i]), int(stops[i])


def autocov(x: np.ndarray, nlag: int) -> np.ndarray:
    """Biased autocovariance gamma_0..gamma_nlag of a finite series (mean removed)."""
    x = np.asarray(x, np.float64) - float(np.mean(x))
    n = x.size
    m = 1 << math.ceil(math.log2(max(2, 2 * n)))
    f = np.fft.rfft(x, m)
    r = np.fft.irfft(f * np.conj(f), m)[:nlag + 1] / n
    return r


def levinson(r: np.ndarray, p: int) -> list[tuple[np.ndarray, float]]:
    """Levinson-Durbin on autocovariances r[0..p]: [(phi of order k, innovation variance)] for k = 0..p."""
    out = [(np.zeros(0), float(r[0]))]
    phi = np.zeros(0)
    v = float(r[0])
    for k in range(1, p + 1):
        if v <= 0:
            break
        acc = r[k] - float(np.dot(phi, r[k - 1:0:-1])) if k > 1 else r[1]
        kap = acc / v
        phi = np.concatenate([phi - kap * phi[::-1], [kap]])
        v = v * (1.0 - kap * kap)
        out.append((phi.copy(), float(v)))
    return out


def burg(x: np.ndarray, p: int) -> list[tuple[np.ndarray, float]]:
    """Burg's recursion on a finite series (mean removed): [(phi of order k, innovation variance)] for k = 0..p.
    Each reflection coefficient is -2 sum f b / sum (f^2 + b^2), of modulus at most 1 (Cauchy-Schwarz)."""
    x = np.asarray(x, np.float64) - float(np.mean(x))
    n = x.size
    f, b = x.copy(), x.copy()
    a = np.ones(1)
    v = float(x @ x) / n
    out = [(np.zeros(0), v)]
    for m in range(1, p + 1):
        ff, bb = f[m:], b[m - 1:n - 1]
        den = float(ff @ ff) + float(bb @ bb)
        if den <= 0.0 or v <= 0.0:
            break
        k = -2.0 * float(ff @ bb) / den
        a = np.r_[a, 0.0]
        a = a + k * a[::-1]
        f[m:], b[m:] = ff + k * bb, bb + k * ff
        v *= 1.0 - k * k
        out.append((-a[1:].copy(), v))
    return out


def fit_ar(x: np.ndarray, p_max: int = P_MAX, sigma_floor: float = SIGMA_FLOOR, method: str = "burg") -> dict:
    """The AR noise model of a channel from its samples before the origin (NaN = missing): Burg's (or, with
    ``method="yw"``, Yule-Walker's) on the longest finite run, order by BIC (n log v_k + k log n), k = 0..p_max."""
    a, b = longest_run(x)
    seg = np.asarray(x, np.float64)[a:b]
    n = seg.size
    if n < 4 * max(1, p_max) + 8:
        raise ValueError(f"fit_ar: {n} finite samples in a row are too few for p_max {p_max}")
    if method == "burg":
        fits = burg(seg, p_max)
    elif method == "yw":
        fits = levinson(autocov(seg, p_max), p_max)
    else:
        raise ValueError(f"fit_ar: unknown method {method}")
    bic = [n * math.log(max(v, 1e-300)) + k * math.log(n) for k, (_, v) in enumerate(fits)]
    k = int(np.argmin(bic))
    phi, v = fits[k]
    return {"version": NOISE_VERSION if method == "burg" else "seis-noise-ar-1", "p": int(k),
            "phi": [float(q) for q in phi], "sigma": max(float(math.sqrt(max(v, 0.0))), sigma_floor),
            "mean": float(np.mean(seg)), "n_fit": int(n), "p_max": int(p_max), "method": method}


def fit_at_origin(y: np.ndarray, release: np.ndarray, k0: int, dt: float, p_max: int = P_MAX,
                  method: str = "burg") -> dict:
    """The channel's noise model as both the generator and the oracle compute it: ``fit_ar`` on the samples in
    [origin - FIT_S, origin) released by the origin time (release <= 0; a sample released later is taken as missing,
    so the model is a function of what the agent sees at the origin and the oracle's likelihood at every later time
    conditions on nothing the agent lacks)."""
    return fit_ar(fit_window(y, release, k0, dt), p_max, method=method)


def fit_window(y: np.ndarray, release: np.ndarray, k0: int, dt: float) -> np.ndarray:
    """The samples ``fit_at_origin`` fits: [origin - FIT_S, origin) of ``y`` (k0 the origin's index; here the switch),
    a sample released after the origin time (release > 0) or missing as NaN."""
    n = round(FIT_S / dt)
    seg = np.asarray(y[max(0, k0 - n):k0], np.float64).copy()
    seg[~(np.asarray(release[max(0, k0 - n):k0], np.float64) <= 0.0)] = np.nan
    return seg


def quiet_reason(model: dict, y: np.ndarray, release: np.ndarray, k0: int, dt: float, sd_min: float) -> str | None:
    """Option B's rule: why a channel is left out of the files and the likelihood, or None to keep it. "flat": its
    finite samples in the fit window (``fit_window``) are all one value; "sd": its noise model's innovation sd is
    below ``sd_min`` counts (whole counts add 1/12 count^2 of rounding, which the likelihood does not model). It reads
    only the record before the switch (k0) and the model fitted on it, never a sample after the switch, the signal
    or the source, so the generator and the oracle reach the same answer from what each holds."""
    seg = fit_window(y, release, k0, dt)
    fin = seg[np.isfinite(seg)]
    if fin.size and float(fin.max()) == float(fin.min()):
        return "flat"
    if not float(model["sigma"]) >= float(sd_min):
        return "sd"
    return None


def marginal_sd(model: dict) -> float:
    """The AR's stationary sd (its marginal sd: what a run that starts fresh is drawn with)."""
    return float(math.sqrt(stationary_autocov(np.asarray(model["phi"], np.float64), float(model["sigma"]), 1)[0]))


def loud_reason(model: dict, y: np.ndarray, release: np.ndarray, k0: int, dt: float, fs: float, margin: float,
                k_sd: float) -> str | None:
    """World 6's rule against noise near full scale: why a channel is left out of the files and the likelihood, or
    None to keep it. A clipped sample is published at full scale ``fs`` and an unclipped one is mean + signal +
    noise with |mean + signal| <= fs - ``margin``, so the noise must stay under the margin. "offset": |mean| >=
    fs - margin; "record": a real sample before the switch at or past fs - margin (so no published sample before
    the switch is near full scale either); "noise": k_sd stationary sds (``marginal_sd``) plus twice the largest
    deviation from the mean in the fit window (``fit_window``, where the run that continues the record starts) plus
    1 reach the margin. Like ``quiet_reason`` it reads only the record before the switch (k0) and the model fitted
    on it, nothing after the switch, the signal or the source. The generator holds more of the record before the
    switch than the files show (the oracle's ``y``); the fit window is in both, so a channel the generator keeps
    passes the rule on the files too."""
    mu = float(model["mean"])
    lev = float(fs) - float(margin)
    if not abs(mu) < lev:
        return "offset"
    pre = np.asarray(y[:k0], np.float64)
    pre = pre[np.isfinite(pre)]
    if pre.size and not float(np.max(np.abs(pre))) < lev:
        return "record"
    seg = fit_window(y, release, k0, dt)
    fin = seg[np.isfinite(seg)]
    dev = float(np.max(np.abs(fin - mu))) if fin.size else 0.0
    if not float(k_sd) * marginal_sd(model) + 2.0 * dev + 1.0 < float(margin):
        return "noise"
    return None


# ============================================================================ stationary covariance


def stationary_autocov(phi: np.ndarray, sigma: float, n: int) -> np.ndarray:
    """gamma_0..gamma_{n-1} of a causal AR(p) with innovation sd sigma: the Yule-Walker system for gamma_0..p,
    then the recursion."""
    phi = np.asarray(phi, np.float64)
    p = phi.size
    if p == 0:
        g = np.zeros(max(n, 1))
        g[0] = sigma * sigma
        return g[:n]
    # gamma_k - sum_l phi_l gamma_|k-l| = sigma^2 [k == 0], k = 0..p
    A = np.zeros((p + 1, p + 1))
    for k in range(p + 1):
        A[k, k] += 1.0
        for l in range(1, p + 1):
            A[k, abs(k - l)] -= phi[l - 1]
    rhs = np.zeros(p + 1)
    rhs[0] = sigma * sigma
    g = list(np.linalg.solve(A, rhs))
    for k in range(p + 1, n):
        g.append(float(np.dot(phi, np.asarray(g[k - p:k])[::-1])))
    return np.asarray(g[:n], np.float64)


def reflection(phi: np.ndarray) -> np.ndarray:
    """The reflection coefficients k_1..k_p of AR coefficients phi (the step-down recursion, Levinson's run
    backwards: k_j = phi_j's last, phi_{j-1} = (phi_j[:-1] + k_j phi_j[:-1] reversed) / (1 - k_j^2)). The AR is
    stationary if and only if every |k_j| < 1; ValueError otherwise."""
    a = np.asarray(phi, np.float64).copy()
    k = np.zeros(a.size)
    for j in range(a.size, 0, -1):
        kj = float(a[-1])
        if not abs(kj) < 1.0:
            raise ValueError(f"reflection: |k_{j}| = {abs(kj)} >= 1, the AR is not stationary")
        k[j - 1] = kj
        a = (a[:-1] + kj * a[:-1][::-1]) / (1.0 - kj * kj)
    return k


def startup_rows(model: dict, m: int) -> tuple[list[np.ndarray], np.ndarray]:
    """The exact innovations of the first m (<= p) samples of a run that starts from the AR's stationary
    distribution: ([phi_0, ..., phi_{m-1}], sd [m]), sample i's best linear prediction from samples i-1, ..., 0
    (phi_i, newest first; phi_0 empty) and the sd of its error, sqrt(v_i): Levinson's recursion on the reflection
    coefficients, v_0 = gamma_0 = sigma^2 / prod_j (1 - k_j^2), v_i = v_{i-1} (1 - k_i^2), phi_i = (phi_{i-1} -
    k_i phi_{i-1} reversed, k_i). This is the Cholesky factor of Gamma_m (L_ii = sqrt(v_i), row i of L^-1 =
    (-phi_i reversed, 1) / sqrt(v_i)) without forming Gamma_m."""
    phi = np.asarray(model["phi"], np.float64)
    p = phi.size
    if m > p:
        raise ValueError(f"startup_rows: m {m} > p {p}")
    k = reflection(phi)
    sig = float(model["sigma"])
    v = sig * sig / float(np.prod(1.0 - k * k))
    preds, sds = [], []
    a = np.zeros(0)
    for i in range(m):
        if i:
            a = np.concatenate([a - k[i - 1] * a[::-1], [k[i - 1]]])
            v *= 1.0 - k[i - 1] * k[i - 1]
        preds.append(a.copy())
        sds.append(math.sqrt(v))
    return preds, np.asarray(sds, np.float64)


def startup_factor(model: dict, m: int) -> np.ndarray:
    """L [m, m]: the Cholesky factor of the stationary covariance of m consecutive samples, from ``startup_rows``."""
    preds, sds = startup_rows(model, m)
    Li = np.zeros((m, m))
    for i, a in enumerate(preds):
        Li[i, i] = 1.0
        Li[i, :i] = -a[::-1]
        Li[i] /= sds[i]
    return np.linalg.inv(Li)


# ============================================================================ runs and innovations


def runs(f: np.ndarray) -> list[tuple[int, int]]:
    """Runs (start, stop) of True in a boolean array."""
    d = np.diff(np.r_[0, np.asarray(f, np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def post_runs(finite: np.ndarray, k0: int, p: int) -> list[tuple[int, int, bool]]:
    """The runs of samples at or after k0 (the origin), as (start, stop, continues): ``continues`` when the run
    holds k0 and the record has samples k0 - p .. k0 - 1 (the generator continues the AR across the origin)."""
    out = []
    for a, b in runs(finite):
        if b <= k0:
            continue
        a2 = max(a, k0)
        cont = a <= k0 - p and a2 == k0
        out.append((a2, b, cont))
    return out


def innovations(y: np.ndarray, model: dict, k0: int, release: np.ndarray | None = None) -> dict:
    """The exact innovations of a channel's samples at or after k0 (the origin's sample) given everything before,
    under the generator's noise (module docstring). Rows: k (the newest sample), lags [n, L] (column 0 = k, then
    older; padded with the oldest sample at coefficient 0), coef [n, L], sigma [n], u [n] = sum coef (y - mean),
    avail [n] (the latest release among the samples read; inf if never), regular [n] (an AR row: lags k..k-p with
    coefficients 1, -phi)."""
    y = np.asarray(y, np.float64)
    n = y.size
    phi = np.asarray(model["phi"], np.float64)
    p = phi.size
    sig = float(model["sigma"])
    yc = y - float(model["mean"])
    rel = np.zeros(n) if release is None else np.asarray(release, np.float64)
    c = np.concatenate([[1.0], -phi])
    L = p + 1
    ks, lags, coefs, sds, reg = [], [], [], [], []          # blocks of rows
    for a, b, cont in post_runs(np.isfinite(y), k0, p):
        start_reg = a if cont else min(b, a + p)
        if not cont:                                            # fresh stationary run: exact start-up rows
            m = min(p, b - a)
            if m > 0:
                preds, sdm = startup_rows(model, m)
                for i in range(m):
                    row_l = np.full(L, a, np.int64)
                    row_c = np.zeros(L)
                    pos = a + np.arange(i + 1)[::-1]             # newest first
                    row_l[:i + 1] = pos
                    row_c[0] = 1.0
                    row_c[1:i + 1] = -preds[i]
                    if i + 1 < L:
                        row_l[i + 1:] = pos[-1]
                    ks.append(np.array([a + i], np.int64))
                    lags.append(row_l[None, :])
                    coefs.append(row_c[None, :])
                    sds.append(np.array([float(sdm[i])]))
                    reg.append(np.zeros(1, bool))
            if p == 0 and b > a:
                start_reg = a
        if b > start_reg:
            kk = np.arange(start_reg, b, dtype=np.int64)
            ks.append(kk)
            lags.append(kk[:, None] - np.arange(L)[None, :])
            coefs.append(np.broadcast_to(c, (kk.size, L)))
            sds.append(np.full(kk.size, sig))
            reg.append(np.ones(kk.size, bool))
    if not ks:
        z = np.zeros(0)
        return {"k": np.zeros(0, np.int64), "lags": np.zeros((0, L), np.int64), "coef": np.zeros((0, L)),
                "sigma": z, "u": z, "avail": z, "regular": np.zeros(0, bool), "p": p, "c": c}
    k = np.concatenate(ks)
    lg = np.concatenate(lags).astype(np.int64, copy=False)
    cf = np.concatenate(coefs).astype(np.float64, copy=False)
    sds = np.concatenate(sds)
    reg = np.concatenate(reg)
    on = cf != 0.0
    u = np.sum(np.where(on, cf * np.where(np.isfinite(yc[lg]), yc[lg], 0.0), 0.0), axis=1)
    av = np.max(np.where(on, rel[lg], -np.inf), axis=1)
    order = np.argsort(k, kind="stable")
    return {"k": k[order], "lags": lg[order], "coef": cf[order], "sigma": sds[order], "u": u[order],
            "avail": av[order], "regular": reg[order], "p": p, "c": c}


def loglik_dense_terms(inn: dict, signal: np.ndarray) -> float:
    """sum over rows of log N(u - V; 0, sigma^2), V = sum coef * signal[lags] (a check of ``innovations``)."""
    V = np.sum(inn["coef"] * signal[inn["lags"]], axis=1)
    e = inn["u"] - V
    s = inn["sigma"]
    return float(np.sum(-0.5 * (e / s) ** 2 - np.log(s) - 0.5 * math.log(2 * math.pi)))


# ============================================================================ the generator's draw


def simulate(model: dict, y_pre: np.ndarray, present: np.ndarray, rng: np.random.Generator,
             keyed: bool = False) -> np.ndarray:
    """The generator's noise after the origin: ``y_pre`` the channel's samples before the origin (real; NaN =
    missing), ``present`` [n] which samples after it the channel has. Returns [n] noise including the mean (NaN where
    absent), drawn in runs as the module docstring says. ``keyed``: one standard normal per sample after the origin
    is drawn first (n of them, present or not) and sample k's run uses the k-th, so the stream's use does not depend
    on ``present`` (the clipped samples, world 6: the draws of every later channel are then the same whatever
    clips)."""
    phi = np.asarray(model["phi"], np.float64)
    p = phi.size
    sig = float(model["sigma"])
    mu = float(model["mean"])
    y_pre = np.asarray(y_pre, np.float64)
    full = np.concatenate([np.isfinite(y_pre), np.asarray(present, bool)])
    k0 = y_pre.size
    x = np.full(full.size, np.nan)
    x[:k0] = y_pre - mu
    ar = np.concatenate([[1.0], -phi])
    zk = rng.standard_normal(full.size - k0) if keyed else None
    draw = (lambda a_, b_: zk[a_ - k0:b_ - k0]) if keyed else (lambda a_, b_: rng.standard_normal(b_ - a_))
    for a, b, cont in post_runs(full, k0, p):
        if cont:
            i0 = a
        else:
            m = min(p, b - a)
            if m:
                preds, sdm = startup_rows(model, m)
                z = draw(a, a + m)
                for i in range(m):
                    x[a + i] = float(np.dot(preds[i], x[a:a + i][::-1])) + sdm[i] * z[i]
            i0 = a + m
        if b <= i0:
            continue
        e = sig * draw(i0, b)
        if p:
            zi = lfiltic([1.0], ar, x[i0 - p:i0][::-1])
            x[i0:b] = lfilter([1.0], ar, e, zi=zi)[0]
        else:
            x[i0:b] = e
    out = x[k0:] + mu
    out[~np.asarray(present, bool)] = np.nan
    return out
