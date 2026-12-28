"""The zone residual integrated by the oracle (v2-oracle-0.4, docs/v2/oracle.md, "Amendment 1").

In the corrected world (v2-season-5) a zone's outcome is V1's truth of f_g exp(eps) x'(t), where x' is the zone
gauge's unperturbed series with the gauge discrepancy (``discrepancy.py``) and eps the gauge's site term, both drawn
per episode, independently of the catalogue row. The oracle integrates them: for every row it needs the predictive
distribution of each zone's outcome given that zone gauge's data. This module holds the pieces:

- ``truth_batch``: V1's truth (``catalogue.truth_record``) of many noise-free series at once, exact (tested equal);
- ``prior_series``: draws of f_g exp(eps) x' from the world's own model (the predictive before any data);
- ``ConditionalSampler``: draws of (eps, shift, latent) from their exact posterior given the gauge's data, the latent
  (block coefficients and the additive residual) from its Gaussian conditional by a banded-precision factorisation;
- ``eps_grid``: the uniform eps quadrature the likelihood uses (trapezoid rule against the prior density).

numpy and scipy only.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import linalg as sla
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import lfilter

from . import catalogue as C
from . import discrepancy as Dz
from . import prior as PR

ONSET_LEAD_S = 1800.0
WINDOW_S = 12 * 3600.0
OBS_WINDOW_S = 6 * 3600.0
ZIGZAG_M = 0.02
TZ_M = 0.1
END_PAD_S = 3600.0
DESPIKE_HALF = 5
DESPIKE_FLOOR_M = 0.15
DESPIKE_K = 6.0
THRESHOLDS = C.THRESHOLDS


# ============================================================================ V1 truth, vectorised

def window_bounds(eta_s: np.ndarray, dt: float = 60.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For ETAs [B] (s): t_on, the first and last lattice index in [t_on, t_on + 12 h] and the last index in the
    6-hour observation window [t_on, t_on + 6 h), as V1's ``zone_truth`` selects them (origin at index 0)."""
    eta = np.asarray(eta_s, np.float64)
    t_on = np.maximum(0.0, eta - ONSET_LEAD_S)
    k_lo = np.ceil(t_on / dt).astype(np.int64)
    k_lo -= (dt * (k_lo - 1) >= t_on).astype(np.int64)
    k_lo += (dt * k_lo < t_on).astype(np.int64)
    t_w1 = t_on + WINDOW_S
    k_hi = np.floor(t_w1 / dt).astype(np.int64)
    k_hi += (dt * (k_hi + 1) <= t_w1).astype(np.int64)
    k_hi -= (dt * k_hi > t_w1).astype(np.int64)
    t_ow = t_on + OBS_WINDOW_S
    k_ow = np.floor(t_ow / dt).astype(np.int64)
    k_ow -= (dt * k_ow >= t_ow).astype(np.int64)
    k_ow += (dt * (k_ow + 1) < t_ow).astype(np.int64)
    return t_on, k_lo, k_hi, k_ow


def _round3(v: np.ndarray) -> np.ndarray:
    """Python's round(v, 3) elementwise (np.round differs only at near-ties, which are redone in Python)."""
    out = np.round(v, 3)
    s = v * 1000.0
    tie = np.abs(s - np.floor(s) - 0.5) < 1e-6
    for i in np.flatnonzero(tie):
        out.flat[i] = round(float(v.flat[i]), 3)
    return out


LITE_MAX_M = 0.2995           # lite mode: a window whose max |x| is below this cannot round to H2 or Z >= 0.3 m


def truth_batch(X: np.ndarray, eta_s: np.ndarray, dt: float = 60.0, k0: np.ndarray | None = None,
                lite: bool = False, K_full: int | None = None) -> dict:
    """``catalogue.truth_record`` of each row of X [B, n] with its ETA [B]: H2, Z (m, rounded to 1 mm), T_z (s),
    T_end [B, 3] (s, NaN = never), observed, censored, and ``n_exact``, the rows handed to ``truth_record`` itself (a
    record the despiker cuts below 90% in its first 6 h, or whose window runs past the series).

    Column j of row b is lattice minute k0[b] + j after the origin (k0 = 0: whole series from the origin). A row needs
    the minutes of its 12-h window plus 5 on either side (``window_bounds``); minutes before the origin are 0.
    ``K_full``: the length of the whole series the windows were cut from (the store's), for the despiker's end; None
    = k0 + n. ``lite``: rows whose window stays below LITE_MAX_M and has no despike candidate, or whose despiked
    window's range is below 2 LITE_MAX_M, skip the zigzag; their H2 is NaN (below 0.3 m, which is all a threshold
    needs) and their T_z is not rounded as V1 rounds a no-hit ETA.

    Equal to ``truth_record`` row by row: the de-mean on the 3 h of zeros before the origin removes exactly 0 (no zero
    there can be flagged: its 11-sample window holds at least six zeros, so its median is 0); a sample's despike
    flag depends only on the raw samples within 5 of it, and a flag needs a deviation above 0.15 m, which the 11-sample
    range bounds, so medians are computed only where the range exceeds 0.15 m; the zigzag runs over all rows at
    once, sample by sample, skipping flagged samples as V1 does."""
    X = np.asarray(X, np.float64)
    B, n = X.shape
    k0 = np.zeros(B, np.int64) if k0 is None else np.asarray(k0, np.int64).reshape(B)
    Kf = (k0 + n) if K_full is None else np.full(B, int(K_full))
    eta = np.asarray(eta_s, np.float64).reshape(B)
    out = {"H2": np.zeros(B), "Z": np.zeros(B), "T_z": eta.copy(), "T_end": np.full((B, 3), np.nan),
           "observed": np.ones(B, bool), "censored": np.zeros(B, bool), "n_exact": 0}
    if B == 0:
        return out
    t_on, k_lo, k_hi, k_ow = window_bounds(eta, dt)
    H = DESPIKE_HALF
    i_end = np.minimum(Kf, np.floor((t_on + WINDOW_S) / dt).astype(np.int64) + 7)
    exact = (i_end - 1) < (k_hi + H)
    if np.any(~exact & ((np.maximum(k_lo - H, 0) < k0) | (k_hi + H > k0 + n - 1))):
        raise ValueError("a window (plus the despiker's 5 minutes) is not inside its row's columns")
    nwin = k_hi - k_lo + 1
    L = int(nwin.max())
    cols = k_lo[:, None] - H + np.arange(L + 2 * H)[None, :]
    E = np.where(cols < 0, 0.0, np.take_along_axis(X, np.clip(cols - k0[:, None], 0, n - 1), axis=1))
    pos = np.arange(L)[None, :]
    inwin = pos < nwin[:, None]
    # despike (V1 truth.despike: window 11, floor 0.15 m, 6 MAD) on the window samples
    rng_ = maximum_filter1d(E, 2 * H + 1, axis=1) - minimum_filter1d(E, 2 * H + 1, axis=1)
    cand = (rng_[:, H:H + L] > DESPIKE_FLOOR_M) & inwin
    R = E[:, H:H + L].copy()
    bi, ji = np.nonzero(cand)
    if bi.size:
        win = np.lib.stride_tricks.sliding_window_view(E, 2 * H + 1, axis=1)[bi, ji]     # [n, 11]
        med = np.median(win, axis=1)
        mad = np.median(np.abs(win - med[:, None]), axis=1)
        thr = np.maximum(DESPIKE_FLOOR_M, DESPIKE_K * mad)
        flag = np.abs(E[bi, ji + H] - med) > thr
        R[bi[flag], ji[flag]] = np.nan
    R[~inwin] = np.nan
    fin = np.isfinite(R)
    # observed: completeness of [t_on, t_on + 6 h) at least 0.9
    n_ow = k_ow - k_lo + 1
    ow = pos < n_ow[:, None]
    comp = (fin & ow).sum(axis=1) / np.maximum(n_ow, 1)
    exact |= ~((comp >= 0.9) & (n_ow > 0))
    tk = dt * (k_lo[:, None] + pos)                                            # sample times (s)
    # Z, T_z, T_end at 1 m and 3 m
    Rz = np.where(fin, R, -np.inf)
    out["Z"] = _round3(np.maximum(0.0, Rz.max(axis=1)))
    hit = fin & (np.abs(np.where(fin, R, 0.0)) >= TZ_M)
    has = hit.any(axis=1)
    first = np.argmax(hit, axis=1)
    # no hit: the ETA, which V1's record carries as an ISO time (whole seconds) except on the small-signal path
    if lite:
        noh = eta
    else:
        small = np.abs(X).max(axis=1) < C.SMALL_M
        if K_full is not None or np.any(k0 != 0):
            raise ValueError("full mode needs whole series from the origin")
        noh = np.where(small, eta, np.round(eta))
    out["T_z"] = np.where(has, tk[np.arange(B), first], noh)
    for k, th in enumerate(THRESHOLDS):
        if k == 0:
            continue
        ge = fin & (Rz >= th)
        anyg = ge.any(axis=1)
        last = L - 1 - np.argmax(ge[:, ::-1], axis=1)
        out["T_end"][:, k] = np.where(anyg, tk[np.arange(B), last] + END_PAD_S, np.nan)
    # zigzag extrema (V1 truth.zigzag_extrema, hysteresis 0.02 m), all rows at once
    if lite:
        amax = np.where(inwin, np.abs(E[:, H:H + L]), 0.0).max(axis=1)
        # a half-swing between zigzag extrema (window samples) is at most half the window's range: below
        # 2 LITE_MAX_M, H2 rounds below 0.3 m and no half-swing reaches it (T_end at 0.3 m stays NaN)
        rmax = np.where(fin, R, -np.inf).max(axis=1)
        rmin = np.where(fin, R, np.inf).min(axis=1)
        narrow = (rmax - rmin) < 2.0 * LITE_MAX_M
        zz = ~(((amax < LITE_MAX_M) & ~cand.any(axis=1)) | narrow) & ~exact
        out["H2"][:] = np.nan
    else:
        zz = ~exact
    if zz.any():
        h2, tend = _zigzag_h2(R[zz], tk[zz], THRESHOLDS[0])
        out["H2"][zz] = _round3(h2)
        out["T_end"][zz, 0] = np.where(np.isfinite(tend), tend + END_PAD_S, np.nan)
    for b in np.flatnonzero(exact):
        if k0[b] == 0 and n == Kf[b]:
            xb = X[b]
        else:
            # zeros outside the columns given: V1's record of the window depends on nothing else
            xb = np.zeros(int(Kf[b]))
            a0, a1 = max(0, int(k0[b])), min(int(Kf[b]), int(k0[b]) + n)
            xb[a0:a1] = X[b, a0 - int(k0[b]):a1 - int(k0[b])]
        r = C.truth_record(xb, float(eta[b]), dt)
        out["H2"][b], out["Z"][b], out["T_z"][b] = r["H2"], r["Z"], r["T_z"]
        out["T_end"][b] = r["T_end"]
        out["observed"][b], out["censored"][b] = r["observed"], r["censored"]
    out["n_exact"] = int(exact.sum())
    return out


def _zigzag_h2(R: np.ndarray, tk: np.ndarray, th: float) -> tuple[np.ndarray, np.ndarray]:
    """Max half-swing between consecutive zigzag extrema of each row of R [B, L] (NaN skipped), and the time of the
    later extremum of the last pair whose half-swing is >= th (NaN if none)."""
    B, L = R.shape
    d = ZIGZAG_M
    cnt = np.zeros(B, np.int64)
    direc = np.zeros(B, np.int8)
    hi_v = np.zeros(B)
    hi_t = np.zeros(B)
    lo_v = np.zeros(B)
    lo_t = np.zeros(B)
    ex_v = np.zeros(B)
    ex_t = np.zeros(B)
    last = np.zeros(B)
    has_last = np.zeros(B, bool)
    h2 = np.zeros(B)
    tend = np.full(B, np.nan)

    def push(m, v, t):
        if not m.any():
            return
        hl = m & has_last
        half = np.abs(v - last) / 2.0
        np.maximum(h2, np.where(hl, half, 0.0), out=h2)
        big = hl & (half >= th)
        tend[big] = t[big]
        last[m] = v[m]
        has_last[m] = True

    for j in range(L):
        v = R[:, j]
        t = tk[:, j]
        fin = np.isfinite(v)
        if not fin.any():
            continue
        init = fin & (cnt == 0)
        if init.any():
            hi_v[init] = lo_v[init] = ex_v[init] = v[init]
            hi_t[init] = lo_t[init] = ex_t[init] = t[init]
        upd = fin & (cnt > 0)
        dir0 = direc.copy()
        m0 = upd & (dir0 == 0)
        if m0.any():
            nh = m0 & (v > hi_v)
            hi_v[nh], hi_t[nh] = v[nh], t[nh]
            nl = m0 & (v < lo_v)
            lo_v[nl], lo_t[nl] = v[nl], t[nl]
            trig = m0 & (hi_v - lo_v >= d)
            if trig.any():
                up = trig & (hi_t > lo_t)
                dn = trig & ~up
                push(up, lo_v, lo_t)
                push(dn, hi_v, hi_t)
                direc[up] = 1
                ex_v[up], ex_t[up] = hi_v[up], hi_t[up]
                direc[dn] = -1
                ex_v[dn], ex_t[dn] = lo_v[dn], lo_t[dn]
        m1 = upd & (dir0 == 1)
        if m1.any():
            ge = m1 & (v >= ex_v)
            rev = m1 & ~ge & (ex_v - v >= d)
            push(rev, ex_v, ex_t)
            nw = ge | rev
            ex_v[nw], ex_t[nw] = v[nw], t[nw]
            direc[rev] = -1
        mm = upd & (dir0 == -1)
        if mm.any():
            le = mm & (v <= ex_v)
            rev = mm & ~le & (v - ex_v >= d)
            push(rev, ex_v, ex_t)
            nw = le | rev
            ex_v[nw], ex_t[nw] = v[nw], t[nw]
            direc[rev] = 1
        cnt += fin
    push(direc != 0, ex_v, ex_t)
    return h2, tend


# ============================================================================ prior draws of the zone residual

def check_params(p: Dz.ClassParams) -> None:
    """The zone residual is integrated for the gauge class's model as v2-disc-2 has it (AR(1) xi, x itself, one mean
    amplitude, a residual proportional to env); v2-disc-3's DART-only additions are not implemented here."""
    if p.xi_kind != "ar1" or p.base_on or p.mu_varies:
        raise NotImplementedError("zone gauges: carma21, hf_keep < 1 and mu_a1 are DART-only (v2-disc-3)")


def prior_series(rng, x: np.ndarray, p: Dz.ClassParams, M: int, scale: float, sigma_eps: float,
                 k_range: tuple[int, int] | None = None) -> tuple[np.ndarray, dict]:
    """M draws of scale exp(eps) x' for one zone gauge (x [K] its unperturbed series on the store lattice, scale its
    site factor f_g), from the world's own model: eps ~ N(0, sigma_eps^2) truncated to +-8 sigma_eps (a draw beyond is
    redrawn from a fifth child stream, so the others never move; ``prior.SITE_TRUNC_SD``), the shift, both AR(1) block
    chains and the
    additive residual as ``discrepancy.draw`` and ``apply`` make them (vectorised; the same distribution, not the same
    random numbers). Returns ([M, n], {eps, tau}) on the lattice minutes ``k_range`` = (lo, hi) inclusive (default
    the whole series): the chains are stationary, so a stretch of them is drawn directly.

    ``rng``: a ``numpy.random.SeedSequence`` (or a Generator, whose own stream then feeds four children). The draws
    are prefix-consistent in ``hi``: the same seed with a larger ``hi`` gives the same values on the common minutes
    (the shift and eps, each chain and the residual come from their own child streams, their normals laid out minute
    by minute), so a draw can be extended past the minutes it was first made on."""
    check_params(p)
    x = np.asarray(x, np.float64)
    K = x.size
    ka, kb = (0, K - 1) if k_range is None else (int(k_range[0]), int(k_range[1]))
    k = np.arange(ka, kb + 1)
    ss = rng if isinstance(rng, np.random.SeedSequence) else np.random.SeedSequence(rng.integers(0, 2 ** 63, 4))
    g_et, g_z, g_w, g_x = (np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        ss.entropy, spawn_key=tuple(ss.spawn_key) + (i,)))) for i in range(4))     # fixed children: no spawn state
    if M == 0:
        return np.zeros((0, k.size)), {"eps": np.zeros(0), "tau": np.zeros(0, np.int64)}
    z_e = g_et.standard_normal(M)
    bad = np.abs(z_e) > PR.SITE_TRUNC_SD
    if bad.any():                       # the truncated prior (v2-oracle-0.9.3), redrawn from a fifth child stream
        g_r = np.random.Generator(np.random.PCG64(np.random.SeedSequence(ss.entropy,
                                                                         spawn_key=tuple(ss.spawn_key) + (4,))))
        while bad.any():
            z_e[bad] = g_r.standard_normal(int(bad.sum()))
            bad = np.abs(z_e) > PR.SITE_TRUNC_SD
    eps = sigma_eps * z_e
    if not p.on():
        return (scale * np.exp(eps))[:, None] * Dz.extended(x, k)[None, :], {"eps": eps, "tau": np.zeros(M, np.int64)}
    T = int(Dz.arrival_index(x))
    taus = Dz.tau_support(p, T)
    pm = np.exp(Dz.tau_logpmf(p, np.array([T]), taus)[0])
    cdf = np.cumsum(pm)
    tau = taus[np.minimum(np.searchsorted(cdf, g_et.random(M), side="right"), taus.size - 1)]
    j, w = Dz.block_of(k)
    j0 = int(j[0]) - 1
    nb = int(j[-1]) - j0 + 1
    blocks = np.arange(j0, j0 + nb)
    zc = _ar1(g_z, nb, M, p.rho)
    ze = _ar1(g_w, nb, M, p.rho)
    sc, se = Dz.block_sigmas(p, np.full(M, T), tau, blocks)
    c = sc * zc
    e = se * ze
    i1 = j - j0
    cc = w[None, :] * c[:, i1] + (1.0 - w[None, :]) * c[:, i1 - 1]
    ee = w[None, :] * e[:, i1] + (1.0 - w[None, :]) * e[:, i1 - 1]
    kk = k[None, :] - tau[:, None]                                              # [M, n]
    a = Dz.extended(x, kk)
    xd = 0.5 * (Dz.extended(x, kk + 1) - Dz.extended(x, kk - 1))
    xp = p.mu_a * a + cc * a + ee * xd
    if p.residual_on():
        lo = int(kk.min())
        env_all = Dz.envelope_at(x, np.arange(lo, int(kk.max()) + 1))
        env = env_all[kk - lo]
        kap = Dz.profile(k[None, :] - (T + tau[:, None]).astype(np.float64), p.kappa0, p.kappa1, p.t1, p.t2)
        xi = _ar1(g_x, k.size, M, p.xi_phi)
        xp = xp + np.where(k[None, :] >= 0, kap * env * xi, 0.0)
    return (scale * np.exp(eps))[:, None] * xp, {"eps": eps, "tau": tau}


def _ar1(g: np.random.Generator, n: int, M: int, phi: float) -> np.ndarray:
    """M stationary unit-variance AR(1) chains of length n [M, n]; the normals are drawn minute-major ([n, M]), so a
    longer chain from the same stream starts with the same values."""
    e = g.standard_normal((n, M))
    if n == 0:
        return e.T
    e[1:] *= math.sqrt(max(1.0 - phi * phi, 0.0))
    return lfilter([1.0], [1.0, -phi], e, axis=0).T


def prior_start(x: np.ndarray, p: Dz.ClassParams, k0: int) -> int:
    """The first lattice minute a zone's prior draws are made on: the window's start k0, or earlier if the series can
    reach the gauge's data before it (the earliest shift, the derivative's neighbour and the residual's envelope),
    so that the same draws serve the outcome and the importance weights of the data."""
    check_params(p)
    nz = np.flatnonzero(np.asarray(x) != 0.0)
    if nz.size == 0 or not p.on():
        return k0
    T = int(Dz.arrival_index(x))
    tmin = int(Dz.tau_support(p, T).min())
    return max(0, min(k0, int(nz[0]) + tmin - max(1, Dz.ENV_HALF) - 1))


# ============================================================================ eps quadrature

def eps_grid(center: np.ndarray, sd: np.ndarray, sigma_eps: float, h_max: float, n_sd: float = 8.0,
             span_sd: float = PR.SITE_TRUNC_SD) -> tuple[np.ndarray, np.ndarray]:
    """(Not used by the oracle or the generator.) Per row a uniform eps grid for the
    trapezoid rule against the truncated prior N(0, sigma_eps^2) on +-8 sigma_eps (v2-oracle-0.9.3): spacing
    min(h_max, sd / 1.5), covering center +- n_sd sd within +- span_sd sigma_eps. All rows get the same number of nodes
    (the most any row needs; a row with fewer gets a finer spacing over its range). Returns nodes [R, Q] and log
    weights [R, Q] (log of spacing x prior density)."""
    center = np.asarray(center, np.float64)
    sd = np.asarray(sd, np.float64)
    lim = span_sd * sigma_eps
    lo = np.clip(center - n_sd * sd, -lim, lim)
    hi = np.clip(center + n_sd * sd, -lim, lim)
    lo = np.minimum(lo, hi - 1e-3)
    h = np.minimum(h_max, sd / 1.5)
    Q = int(np.max(np.ceil((hi - lo) / h))) + 1
    Q += 1 - Q % 2                                                            # odd: the nested rule (every other node)
    step = (hi - lo) / (Q - 1)
    nodes = lo[:, None] + step[:, None] * np.arange(Q)[None, :]
    logw = (np.log(step)[:, None] - 0.5 * (nodes / sigma_eps) ** 2 - math.log(sigma_eps * math.sqrt(2.0 * math.pi))
            - PR.SITE_LOG_MASS)
    return nodes, logw


# ============================================================================ packed zone outcomes

F_OBSERVED = 8
F_CENSORED = 16
NO_TIME = -1                  # T_end never reached / T_z of a draw that reaches nothing
TRIVIAL_SD = 8.0              # the prior draw bound: every standard normal of a draw within 8 sd


def pack(res: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``truth_batch`` output -> (flags uint8: bit k reached threshold k, F_OBSERVED, F_CENSORED; T_z int16 minutes,
    NO_TIME when nothing is reached; T_end [.., 3] int16 minutes, NO_TIME = never)."""
    y = np.stack([res["H2"], res["Z"], res["Z"]], axis=-1)
    with np.errstate(invalid="ignore"):
        reached = y >= np.asarray(THRESHOLDS)
    fl = (reached * np.array([1, 2, 4])).sum(axis=-1).astype(np.uint8)
    fl |= np.where(res["observed"], F_OBSERVED, 0).astype(np.uint8)
    fl |= np.where(res["censored"], F_CENSORED, 0).astype(np.uint8)
    tz = np.where(reached.any(axis=-1), np.rint(res["T_z"] / 60.0), NO_TIME).astype(np.int16)
    te = np.where(np.isfinite(res["T_end"]), np.rint(np.nan_to_num(res["T_end"]) / 60.0), NO_TIME).astype(np.int16)
    return fl, tz, te


def draw_bound(x: np.ndarray, p: Dz.ClassParams, scale: float, sigma_eps: float, nsd: float = TRIVIAL_SD) -> float:
    """An upper bound on max |scale exp(eps) x'| over a draw whose standard normals (eps / sigma, the block chains'
    innovations' sums, xi) all lie within nsd: the chains are unit-variance, so |z|, |w|, |xi| <= nsd bound them
    too (the probability that any of a draw's ~3,000 normals exceeds 8 sd is below 1e-11)."""
    x = np.asarray(x, np.float64)
    ax = float(np.max(np.abs(x)))
    if ax == 0.0:
        return 0.0
    axd = float(np.max(np.abs(np.diff(x)))) if x.size > 1 else 0.0
    cmax, emax, kmax = max(p.c0, p.c1), max(p.e0, p.e1), max(p.kappa0, p.kappa1)
    return scale * math.exp(nsd * sigma_eps) * ((abs(p.mu_a) + nsd * cmax) * ax + nsd * emax * axd + nsd * kmax * ax)


def zone_window(eta_s: float, dt: float = 60.0) -> tuple[int, int]:
    """The lattice minutes [k0, k1] a zone's V1 truth reads: its 12-h window plus the despiker's 5 on either side."""
    _, k_lo, k_hi, _ = window_bounds(np.array([eta_s]), dt)
    return max(int(k_lo[0]) - DESPIKE_HALF, 0), int(k_hi[0]) + DESPIKE_HALF


def prior_outcomes(X: np.ndarray, etas: np.ndarray, fg: np.ndarray, p: Dz.ClassParams, sigma_eps: float, M: int,
                   rngs, dt: float = 60.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Packed outcomes [Z, M] of M prior draws of each zone of one row (X [Z, K] the zone gauges' unperturbed series,
    etas [Z] s, fg [Z] site factors, rngs[z] each zone's seed; the draws are made from ``prior_start``). A zone whose draws cannot reach 0.075 m within
    TRIVIAL_SD (``draw_bound``) is observed and reaches nothing in every draw (no despike flag is possible below
    0.075 m). Returns (flags, T_z, T_end, n_series computed)."""
    Z, K = X.shape
    fl = np.full((Z, M), F_OBSERVED, np.uint8)
    tz = np.full((Z, M), NO_TIME, np.int16)
    te = np.full((Z, M, 3), NO_TIME, np.int16)
    S, E, K0, idx = [], [], [], []
    for z in range(Z):
        if draw_bound(X[z], p, float(fg[z]), sigma_eps) < 0.075:
            continue
        k0, k1 = zone_window(float(etas[z]), dt)
        ka = prior_start(X[z], p, k0)
        xs, _ = prior_series(rngs[z], X[z], p, M, float(fg[z]), sigma_eps, k_range=(ka, k1))
        S.append(xs)
        E.append(np.full(M, float(etas[z])))
        K0.append(np.full(M, ka))
        idx.append(z)
    if not S:
        return fl, tz, te, 0
    n = max(s.shape[1] for s in S)
    Sa = np.zeros((len(S) * M, n))
    for i, s in enumerate(S):
        Sa[i * M:(i + 1) * M, :s.shape[1]] = s
    res = truth_batch(Sa, np.concatenate(E), dt, k0=np.concatenate(K0), lite=True, K_full=K)
    f, t, e = pack(res)
    for i, z in enumerate(idx):
        fl[z], tz[z], te[z] = f[i * M:(i + 1) * M], t[i * M:(i + 1) * M], e[i * M:(i + 1) * M]
    return fl, tz, te, len(S) * M


# ============================================================================ the catalogue's prior outcomes

M0 = 32                       # prior draws per (row, zone), computed once with the catalogue
PRIOR_SEED_TAG = 20261219_4   # entropy tag of the prior draws' generators (with the catalogue seed, row id, zone)


def prior_rng(cat_seed: int, row_id: int, zone: int, extra: int = 0) -> np.random.SeedSequence:
    """The seed of the prior draws of catalogue row ``row_id`` at zone ``zone`` (``prior_series``): the same in every
    episode and every catalogue size (``extra`` > 0: an episode's top-up draws use their own streams)."""
    return np.random.SeedSequence([PRIOR_SEED_TAG, int(cat_seed), int(row_id), int(zone), int(extra)])


class ZonePrior:
    """The packed prior outcomes of a catalogue (``build_prior``): flags [N, Z, M0] (uint8), T_z [N, Z, M0] and
    T_end [N, Z, M0, 3] (int16 minutes), the ETAs [N, Z] (s); memory-mapped."""

    FILES = ("flags", "tz", "te", "etas", "index")

    def __init__(self, path):
        import json
        from pathlib import Path

        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        for f in self.FILES:
            setattr(self, f, np.load(self.path / f"{f}.npy", mmap_mode="r"))
        self.M = int(self.flags.shape[2])


def _prior_chunk(args):
    (store_path, rows, units, slips, ptr, etas, fg, pj, sigma, M, seed) = args
    from . import greens

    store = _STORE_CACHE.get(store_path)
    if store is None:
        store = greens.GreensStore(store_path, kinds=("gauge", "zone"))
        _STORE_CACHE.clear()
        _STORE_CACHE[store_path] = store
    zk = [z for z in pj["zones"]]
    p = Dz.params_from_json(pj["params"])
    n = len(rows)
    Z = len(zk)
    fl = np.zeros((n, Z, M), np.uint8)
    tz = np.zeros((n, Z, M), np.int16)
    te = np.zeros((n, Z, M, 3), np.int16)
    ns = 0
    for i, rid in enumerate(rows):
        u, s = units[ptr[i]:ptr[i + 1]], slips[ptr[i]:ptr[i + 1]]
        X = zone_series_all(store, zk, u, s)
        rngs = [prior_rng(seed, rid, z) for z in range(Z)]
        fl[i], tz[i], te[i], k = prior_outcomes(X, etas[i], fg, p, sigma, M, rngs)
        ns += k
    return fl, tz, te, ns


_STORE_CACHE: dict = {}


def zone_series_all(store, zones: list[dict], units: np.ndarray, slip: np.ndarray) -> np.ndarray:
    """[Z, K] the zone gauges' (or zone points') unperturbed series of one source (float64)."""
    out = np.zeros((len(zones), store.t_s.size))
    for kind in ("gauge", "zone"):
        idx = [i for i, z in enumerate(zones) if z["kind"] == kind]
        if idx:
            out[idx] = store.series_sparse(units, slip, kind, [zones[i]["row"] for i in idx]).astype(np.float64)
    return out


def build_prior(cat, store_path, etas: np.ndarray, zones: list[dict], fg: np.ndarray, p: Dz.ClassParams,
                sigma_eps: float, out_dir, cat_seed: int, M: int = M0, workers: int = 1, chunk: int = 200,
                log=print, meta: dict | None = None) -> dict:
    """The catalogue's prior outcomes: M draws per (row, zone) of the zone residual (eps and the gauge
    discrepancy) from ``prior_series``, V1's truth of each (``truth_batch``), packed (``pack``) into out_dir as
    memory-mappable .npy files."""
    import json
    import multiprocessing as mp
    import time
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    N, Z = cat.n, len(zones)
    fl = np.lib.format.open_memmap(out_dir / "flags.npy", "w+", np.uint8, (N, Z, M))
    tz = np.lib.format.open_memmap(out_dir / "tz.npy", "w+", np.int16, (N, Z, M))
    te = np.lib.format.open_memmap(out_dir / "te.npy", "w+", np.int16, (N, Z, M, 3))
    np.save(out_dir / "etas.npy", np.asarray(etas, np.float64))
    np.save(out_dir / "index.npy", np.asarray(cat.index, np.int64))
    pj = {"zones": [{"kind": z["kind"], "row": z["row"]} for z in zones], "params": p.to_json()}
    jobs = []
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        lo, hi = int(cat.indptr[a]), int(cat.indptr[b])
        jobs.append((str(store_path), [int(x) for x in cat.index[a:b]], cat.units[lo:hi], cat.slip[lo:hi],
                     cat.indptr[a:b + 1] - lo, np.asarray(etas[a:b]), np.asarray(fg), pj, float(sigma_eps), M,
                     int(cat_seed)))
    t0 = time.time()
    ns = 0
    if workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for k, res in enumerate(pool.imap(_prior_chunk, jobs)):
                a = k * chunk
                b = a + res[0].shape[0]
                fl[a:b], tz[a:b], te[a:b] = res[0], res[1], res[2]
                ns += res[3]
                if k % 20 == 0:
                    log(f"zone prior: {b}/{N} rows, {time.time() - t0:.0f} s")
    else:
        for k, job in enumerate(jobs):
            res = _prior_chunk(job)
            a = k * chunk
            b = a + res[0].shape[0]
            fl[a:b], tz[a:b], te[a:b] = res[0], res[1], res[2]
            ns += res[3]
    fl.flush()
    tz.flush()
    te.flush()
    info = {"schema": "tsunamisim-v2-zone-prior/1", "n": int(N), "zones": int(Z), "M": int(M),
            "cat_seed": int(cat_seed), "seed_tag": PRIOR_SEED_TAG, "sigma_eps": float(sigma_eps),
            "discrepancy_gauge": p.to_json(), "series_computed": int(ns), "seconds": round(time.time() - t0, 1),
            **(meta or {})}
    (out_dir / "meta.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


# ============================================================================ the exact conditional of the latent

class GaugeLatent:
    """The zone gauge's discrepancy latent given its shift tau: the block coefficients (z_j, w_j, standardized
    AR(1) chains) and the additive residual xi_k (unit AR(1) over minutes), a Gaussian vector theta with

        x'(k) = m(k) + g(k)^T theta,     u_i = a (V_i + h_i^T theta) + noise_i,  noise_i ~ N(0, sigma_i^2),

    for the innovations i of the gauge's whitened data (``discrepancy.station_loglik``'s model and data: lags_k,
    coef, u, sigma) and a = f_g exp(eps). Given (eps, tau) the posterior of theta is Gaussian with a banded precision
    when the variables are ordered by time (blocks between the minutes they act on); it is factorised by LAPACK's
    banded Cholesky (``cholesky_banded``) and sampled with a banded triangular solve. Variables before the first
    minute the series can touch (x_tau, its derivative or the residual's envelope non-zero) act on nothing and are
    left out (the chains are stationary, so their marginal over the rest is unchanged).

    ``k_out`` (lo, hi): the lattice minutes on which ``draw`` returns x'."""

    def __init__(self, x: np.ndarray, p: Dz.ClassParams, tau: int, lags_k: np.ndarray, coef: np.ndarray,
                 u: np.ndarray, sigma, k_out: tuple[int, int]):
        import scipy.sparse as sp

        check_params(p)
        x = np.asarray(x, np.float64)
        self.p, self.tau = p, int(tau)
        T = int(Dz.arrival_index(x))
        self.T = T
        lags_k = np.asarray(lags_k, np.int64)
        if lags_k.ndim == 1:
            lags_k = lags_k[:, None]
        n_in = lags_k.shape[0]
        coef = np.broadcast_to(np.asarray(coef, np.float64), lags_k.shape)
        s2 = np.broadcast_to(np.asarray(sigma, np.float64) ** 2, (n_in,))
        u = np.asarray(u, np.float64)
        nzx = np.flatnonzero(x != 0.0)
        res_on = p.residual_on()
        lo_k = min(int(k_out[0]), int(lags_k.min()) if n_in else int(k_out[0]))
        hi_k = max(int(k_out[1]), int(lags_k.max()) if n_in else int(k_out[1]))
        if nzx.size == 0:
            k_first = hi_k + 1
        else:
            # first minute with x_tau, xd_tau or the envelope (k >= 0 for the residual) possibly non-zero
            k_first = int(nzx[0]) + self.tau - 1
            if res_on:
                k_first = min(k_first, max(0, int(nzx[0]) + self.tau - Dz.ENV_HALF))
        k_first = max(k_first, lo_k)
        self.k_first, self.k_last = k_first, hi_k
        km = np.arange(k_first, hi_k + 1)
        nm = km.size
        self.k_out = (int(k_out[0]), int(k_out[1]))
        if nm == 0:
            self.n = 0
            self._empty = True
            self.n_in = n_in
            self._u, self._s2 = u, s2
            return
        self._empty = False
        A = Dz.extended(x, km - self.tau)
        Dd = 0.5 * (Dz.extended(x, km + 1 - self.tau) - Dz.extended(x, km - 1 - self.tau))
        j, w = Dz.block_of(km)
        jlo, jhi = int(j.min()) - 1, int(j.max())
        blocks = np.arange(jlo, jhi + 1)
        nb = blocks.size
        sc, se = Dz.block_sigmas(p, np.array(T), np.array(self.tau), blocks)
        ib = j - jlo
        # variables: z_jlo..z_jhi, w_jlo..w_jhi, xi_k (k in km, k >= 0, only with the residual)
        if res_on:
            kx = km[km >= 0]
            env = Dz.envelope_at(x, kx - self.tau)
            kap = Dz.profile(kx - (T + self.tau), p.kappa0, p.kappa1, p.t1, p.t2)
            rco = kap * env
        else:
            kx = km[:0]
            rco = np.zeros(0)
        nx = kx.size
        nv = 2 * nb + nx
        # time keys for a banded order: block j between its own minutes, xi_k at k
        key = np.concatenate([Dz.BLOCK_MIN * blocks + 7.25, Dz.BLOCK_MIN * blocks + 7.5, kx.astype(np.float64)])
        order = np.argsort(key, kind="stable")
        perm = np.empty(nv, np.int64)
        perm[order] = np.arange(nv)                       # variable -> position in the banded order
        self.perm, self.nv = perm, nv
        # G [nm, nv]: x'(k) = m(k) + G theta
        rows, cols, vals = [], [], []
        mi = np.arange(nm)
        for wt, off in ((w, 0), (1.0 - w, -1)):
            ok = wt > 0.0
            rows += [mi[ok], mi[ok]]
            cols += [perm[ib[ok] + off], perm[nb + ib[ok] + off]]
            vals += [wt[ok] * sc[ib[ok] + off] * A[ok], wt[ok] * se[ib[ok] + off] * Dd[ok]]
        if nx:
            mx = np.flatnonzero(km >= 0)
            rows.append(mx)
            cols.append(perm[2 * nb + np.arange(nx)])
            vals.append(rco)
        G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nm, nv))
        self.G = G
        self.m = p.mu_a * A
        # data: h_i = sum_l coef_il g(k_il), V_i = sum_l coef_il m(k_il); lags before k_first carry nothing
        ii = np.repeat(np.arange(n_in), lags_k.shape[1])
        kk = lags_k.ravel()
        cc = coef.ravel()
        use = (kk >= k_first) & (kk <= hi_k) & (cc != 0.0)
        Cl = sp.csr_matrix((cc[use], (ii[use], kk[use] - k_first)), shape=(n_in, nm))
        Hd = (Cl @ G).tocsr()
        V = Cl @ self.m
        self.n_in = n_in
        self.Hd = Hd
        Wd = sp.diags(1.0 / s2)
        self.Dm = (Hd.T @ Wd @ Hd).tocsr()                # data precision for a = 1
        self.hu = Hd.T @ (u / s2)
        self.hV = Hd.T @ (V / s2)
        self._uu = u
        self._V = V
        self._s2 = s2
        # prior precision of the chains (stationary unit AR(1)) in the banded order
        prs, pcs, pvs = [], [], []
        logdet0 = 0.0
        for start, n_c, rho in ((0, nb, p.rho), (nb, nb, p.rho), (2 * nb, nx, p.xi_phi)):
            if n_c == 0:
                continue
            f = 1.0 / (1.0 - rho * rho)
            d = np.full(n_c, (1.0 + rho * rho) * f)
            d[0] = d[-1] = f
            if n_c == 1:
                d[0] = 1.0
            idx = perm[start + np.arange(n_c)]
            prs.append(idx)
            pcs.append(idx)
            pvs.append(d)
            if n_c > 1:
                prs += [idx[1:], idx[:-1]]
                pcs += [idx[:-1], idx[1:]]
                pvs += [np.full(n_c - 1, -rho * f)] * 2
                logdet0 += (n_c - 1) * math.log(f)
        self.P0 = sp.csr_matrix((np.concatenate(pvs), (np.concatenate(prs), np.concatenate(pcs))), shape=(nv, nv))
        self.logdet0 = logdet0
        both = (self.P0 + self.Dm).tocoo()
        self.bw = int(np.max(np.abs(both.row - both.col))) if both.nnz else 0
        self._ab0 = self._banded(self.P0)
        self._abD = self._banded(self.Dm)
        self.n = nv

    def _banded(self, M) -> np.ndarray:
        ab = np.zeros((self.bw + 1, self.nv))
        for d in range(self.bw + 1):
            dg = M.diagonal(-d)
            ab[d, :dg.size] = dg
        return ab

    def reweight(self, sigma) -> None:
        """The same latent with new innovation sds (v2-oracle-0.8: the scale-mixture proposal, ``integrated``): the
        data precision and the data terms are rebuilt from the stored data map; everything else is kept. From the
        third call on (a Gibbs chain's sweeps; the EM proposal stops at two) the banded data precision comes from a
        linear map of the precisions 1 / sigma^2 built once (``_band_map``), the same sums in another order."""
        import scipy.sparse as sp

        s2 = np.broadcast_to(np.asarray(sigma, np.float64) ** 2, (self.n_in,)).copy()
        self._s2 = s2
        if self._empty:
            return
        self._n_rw = getattr(self, "_n_rw", 0) + 1
        if self._n_rw >= 3:
            if getattr(self, "_Q", None) is None:
                self._Q = self._band_map()
            self._abD = (self._Q @ (1.0 / s2)).reshape(self.bw + 1, self.nv)
            self.Dm = None                                # (only the banded form is used after construction)
        else:
            Wd = sp.diags(1.0 / s2)
            self.Dm = (self.Hd.T @ Wd @ self.Hd).tocsr()
            self._abD = self._banded(self.Dm)
        self.hu = self.Hd.T @ (self._uu / s2)
        self.hV = self.Hd.T @ (self._V / s2)

    def _band_map(self):
        """Q [(bw + 1) nv, n_in] with the lower banded data precision ab[d, j] = sum_i w_i h_ij h_i(j+d) equal to
        (Q @ w).reshape(bw + 1, nv) for innovation precisions w: each data row's pairs of variables."""
        import scipy.sparse as sp

        H = self.Hd.tocsr()
        H.sum_duplicates()
        H.sort_indices()
        cnt = np.diff(H.indptr)
        kmax = int(cnt.max()) if cnt.size else 0
        cols = np.full((self.n_in, kmax), -1, np.int64)
        vals = np.zeros((self.n_in, kmax))
        pos = np.arange(H.indices.size) - np.repeat(H.indptr[:-1], cnt)
        rows = np.repeat(np.arange(self.n_in), cnt)
        cols[rows, pos] = H.indices
        vals[rows, pos] = H.data
        qr, qc, qv = [], [], []
        for a in range(kmax):
            for b in range(a, kmax):
                ca, cb = cols[:, a], cols[:, b]
                ok = (ca >= 0) & (cb >= 0)
                lo, hi = np.minimum(ca[ok], cb[ok]), np.maximum(ca[ok], cb[ok])
                d = hi - lo
                if d.size and int(d.max()) > self.bw:
                    raise RuntimeError("data precision outside the band")
                qr.append(d * self.nv + lo)
                qc.append(np.flatnonzero(ok))
                qv.append(vals[ok, a] * vals[ok, b])
        if not qr:
            return sp.csr_matrix(((self.bw + 1) * self.nv, self.n_in))
        return sp.csr_matrix((np.concatenate(qv), (np.concatenate(qr), np.concatenate(qc))),
                             shape=((self.bw + 1) * self.nv, self.n_in))

    def residuals(self, fac: dict, a: float) -> np.ndarray:
        """[n_in] the data's residuals u - a (V + h^T mu) at the posterior mean of ``fac``."""
        if self._empty:
            return np.asarray(self._u, np.float64).copy()
        return self._uu - a * (self._V + self.Hd @ fac["mu"])

    def factor(self, a: float) -> dict:
        """The posterior of theta for signal scale a: banded Cholesky factor, mean, and the log marginal likelihood
        of the data relative to the scenario-free term (sum -u^2 / 2 sigma^2), as ``station_loglik``'s increments
        sum for this (scale, tau)."""
        if self._empty:
            return {"empty": True, "loglik": 0.0}
        ab = self._ab0 + (a * a) * self._abD
        L = sla.cholesky_banded(ab, lower=True)
        b = a * self.hu - (a * a) * self.hV
        mu = sla.cho_solve_banded((L, True), b)
        logdet = 2.0 * float(np.sum(np.log(L[0])))
        r = self._uu - a * self._V
        ll = -0.5 * float(np.sum((r * r - self._uu * self._uu) / self._s2)) + 0.5 * float(b @ mu) \
            - 0.5 * (logdet - self.logdet0)
        return {"empty": False, "L": L, "mu": mu, "loglik": ll}

    def draw(self, rng: np.random.Generator, fac: dict, M: int, a: float | None = None):
        """M draws of x' [M, n_out] on the minutes k_out from the posterior ``fac`` (``factor``). With ``a`` (the
        signal scale of ``fac``), also each draw's data residuals u - a (V + h^T theta) [M, n_in] (v2-oracle-0.8's
        importance weights)."""
        lo, hi = self.k_out
        out = np.zeros((M, hi - lo + 1))
        if M == 0 or self._empty:
            if a is None:
                return out
            return out, np.broadcast_to(np.asarray(self._u, np.float64), (M, self.n_in)).copy()
        from scipy.linalg import lapack

        z = rng.standard_normal((self.nv, M))
        y, info = lapack.dtbtrs(fac["L"], z, uplo="L", trans="T")
        if info != 0:
            raise RuntimeError(f"dtbtrs failed ({info})")
        th = fac["mu"][:, None] + y                                 # [nv, M]
        a0, a1 = max(lo, self.k_first), min(hi, self.k_last)
        if a1 >= a0:
            Gs = self.G[a0 - self.k_first:a1 - self.k_first + 1]
            xs = (Gs @ th).T + self.m[a0 - self.k_first:a1 - self.k_first + 1][None, :]
            out[:, a0 - lo:a1 - lo + 1] = xs
        if a is None:
            return out
        return out, self._uu[None, :] - a * (self._V[None, :] + (self.Hd @ th).T)
