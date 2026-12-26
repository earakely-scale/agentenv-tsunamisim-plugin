"""Post-origin gauge noise drawn from the oracle's own model (docs/v2/oracle.md, "Option A: post-origin gauge noise
drawn from the oracle's own model", v2-gnoise-1).

The generator keeps a gauge's real record before the origin and continues it from the origin to the file's end with
draws of the noise model the oracle fits to that record (``oracle.fit_noise`` on the 24 h before the origin, as the
file stores the record), plus the wave. The file stores the record to the mm, so the draw is made on the file's
lattice: the residual R3(tide + y) - R3(tide) takes the value j * DELTA_M with probability proportional to the
oracle's innovation density at j * DELTA_M - mu (mu the conditional mean given the residuals the file holds, wave
included). The generator's probability of the file then equals the oracle's density times DELTA_M up to a factor Z
with |log Z| <= 2 exp(-2 pi^2) per innovation (``lattice_z``), because the innovation sd is at least DELTA_M.

At a sample the file does not hold (the real record's gaps, and samples whose agent tide is missing) a latent value
is drawn from the continuous model and feeds the recursion; the file gets null there, and the oracle drops every
innovation that reads it, as it does on real records.

numpy and the standard library only. Deterministic given the generator.
"""
from __future__ import annotations

import math

import numpy as np

from . import oracle as O

VERSION = "v2-gnoise-3"                          # 3: the start state by lag-clean-2
DELTA_M = 1e-3                                    # the gauge files' rounding (eventdir._r3): 1 mm
# the post-origin laws (docs/v2/oracle.md, "The Gaussian law"): "model" draws the oracle's fit as it stands (v2-oracle-0.8's
# AR with the scale-mixture innovations, from the real pre-origin samples; the v08-law pilot); "gauss" draws the same
# AR with Gaussian innovations of the fit's core sd, from a start state whose pre-origin spikes are removed
LAWS = ("model", "gauss")
GAUSS_LAW = "gauss-core-1"
LAG_RULE = "lag-clean-2"                          # 2 (2026-12-26): a spike is replaced only toward the 24-h median
LAG_RULES = ("lag-clean-1", "lag-clean-2")        # 1 (v2-gnoise-2) is kept so its seasons can still be audited
LAG_CLEAN_Z = 5.0                                 # a pre-origin innovation beyond this many core sd is a spike
LAG_CLEAN_W = 10                                  # the samples before the origin examined for spikes
LAG_CLEAN_RUN = 3                                 # this many consecutive spikes are a level change: kept as recorded
MIN_FIT_FINITE = 5 * O.AR_ORDER + 5               # the oracle's own condition for a usable fit window (gauge_stream)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_TWO_PI2 = 2.0 * math.pi ** 2


# ------------------------------------------------------------------------------------- the lattice normal

def lattice_z(mu_u: float, s: float) -> float:
    """sum_j phi((j - mu_u) / s) / s over the integers j: the normal N(mu_u, s^2) summed on the unit lattice
    (Poisson summation, 1 + 2 sum_n cos(2 pi n mu_u) exp(-2 pi^2 n^2 s^2); terms n >= 2 are below 1e-34 for s >= 1
    and are included up to n = 3 for smaller s)."""
    out = 1.0
    for n in (1, 2, 3):
        a = math.exp(-_TWO_PI2 * n * n * s * s)
        if a == 0.0:
            break
        out += 2.0 * math.cos(2.0 * math.pi * n * mu_u) * a
    return out


def _cell(a: float, b: float) -> float:
    """Phi(b) - Phi(a) for a < b, accurate in either tail."""
    if a >= 0.0:
        return 0.5 * (math.erfc(a / _SQRT2) - math.erfc(b / _SQRT2))
    if b <= 0.0:
        return 0.5 * (math.erfc(-b / _SQRT2) - math.erfc(-a / _SQRT2))
    return 1.0 - 0.5 * math.erfc(-a / _SQRT2) - 0.5 * math.erfc(b / _SQRT2)


def reject_bound(s: float) -> float:
    """M(s) = (phi(0) / s) / (2 Phi(1 / (2 s)) - 1): the largest ratio of the normal density at an integer j to the
    probability that round(N(mu, s^2)) = j, over every j and mu (the cell integral is at least the density at its
    centre times the integral of exp(-z^2 / 2 s^2) over the cell, since cosh >= 1)."""
    return (_INV_SQRT2PI / s) / (1.0 - math.erfc(0.5 / s / _SQRT2))


class Buf:
    """Uniforms and standard normals from one numpy Generator in blocks, consumed in a fixed order (deterministic)."""

    def __init__(self, rng: np.random.Generator, block: int = 4096):
        self.rng = rng
        self.block = int(block)
        self._u = rng.random(self.block)
        self._z = rng.standard_normal(self.block)
        self._iu = 0
        self._iz = 0

    def uniform(self) -> float:
        if self._iu == self.block:
            self._u = self.rng.random(self.block)
            self._iu = 0
        v = float(self._u[self._iu])
        self._iu += 1
        return v

    def normal(self) -> float:
        if self._iz == self.block:
            self._z = self.rng.standard_normal(self.block)
            self._iz = 0
        v = float(self._z[self._iz])
        self._iz += 1
        return v


def draw_lattice(mu_u: float, s: float, buf: Buf, M: float | None = None) -> int:
    """One exact draw of j with probability proportional to phi((j - mu_u) / s) over the integers (s > 0): propose
    y ~ N(mu_u, s^2), j = floor(y + 1/2), accept with probability (phi(d / s) / s) / (M q(j)), d = j - mu_u, q(j) the
    proposal's cell probability and M = ``reject_bound(s)`` >= the ratio for every j."""
    if M is None:
        M = reject_bound(s)
    while True:
        j = math.floor(mu_u + s * buf.normal() + 0.5)
        d = j - mu_u
        q = _cell((d - 0.5) / s, (d + 0.5) / s)
        g = _INV_SQRT2PI * math.exp(-0.5 * (d / s) ** 2) / s
        if buf.uniform() * M * q <= g:
            return int(j)


# ------------------------------------------------------------------------------------- the model

def fit_window(t: np.ndarray, origin: float) -> np.ndarray:
    """The oracle's fit window: the 24 h before the origin (``oracle.gauge_stream``)."""
    t = np.asarray(t, np.float64)
    return (t >= origin - O.GAUGE_FIT_S) & (t < origin)


def fit_model(t: np.ndarray, e: np.ndarray, origin: float, gauge_id: str, gmix: dict | None,
              law: str = "model") -> dict | None:
    """The oracle's noise model of a gauge record (residual e = R3(raw) - R3(tide_agent) as the file holds it):
    ``oracle.fit_noise`` on the fit window with the gauge's mixture (``oracle.gauge_mix_of``; Gaussian AR without
    one); None where the window has fewer than MIN_FIT_FINITE finite residuals (the oracle leaves the gauge out).
    ``law`` "gauss": that fit made Gaussian (``gauss_model``)."""
    if law not in LAWS:
        raise ValueError(f"unknown post-origin law {law!r}")
    fit = fit_window(t, origin)
    x = np.asarray(e, np.float64)[fit]
    if np.isfinite(x).sum() < MIN_FIT_FINITE:
        return None
    m = O.fit_noise(x, "gauge", O.gauge_mix_of(gmix, gauge_id))
    return gauss_model(m, t, e, origin) if law == "gauss" else m


def _filled_deviation(e: np.ndarray, k0: int, mean: float) -> np.ndarray:
    """y = e - mean over the samples before the origin, a missing one taking the last finite value before it (the
    mean before the first): the recursion's lags, as ``continue_record`` has always filled them."""
    y = np.asarray(e[:k0], np.float64) - mean
    last = 0.0
    for k in range(k0):
        if math.isfinite(y[k]):
            last = y[k]
        else:
            y[k] = last
    return y


def start_state(y: np.ndarray, phi, sigma: float, med: float | None = None,
                rule: str = LAG_RULE) -> tuple[np.ndarray, int]:
    """The continuation's start state: y [k0] the filled pre-origin deviations. Each of the last LAG_CLEAN_W
    samples, in time order, whose innovation (from the samples before it, as cleaned) is beyond LAG_CLEAN_Z core sd
    is a spike candidate. A run of LAG_CLEAN_RUN or more consecutive replaced samples is a level change and keeps
    its recorded values (the pass is made again with that run left as it is).
    - lag-clean-1 (v2-gnoise-2): every candidate is replaced by its one-step prediction.
    - lag-clean-2 (v2-gnoise-3): a candidate is replaced only if its prediction lies nearer ``med`` (the record's
      24-h median before the origin, as a deviation) than its recorded value does; otherwise it keeps its value. So
      cleaning never moves a sample away from the median: a return to the usual level after a kept level change (a
      two-level record) is not mistaken for a spike.
    Returns the cleaned copy and the number of samples replaced. The file keeps every recorded sample."""
    if rule not in LAG_RULES:
        raise ValueError(f"unknown start-state rule {rule!r}")
    if rule == "lag-clean-2" and (med is None or not math.isfinite(med)):
        raise ValueError("lag-clean-2 needs the record's median")
    phi = [float(v) for v in phi]
    p = len(phi)
    raw = np.asarray(y, np.float64)
    k0 = raw.size
    lo = max(p, k0 - LAG_CLEAN_W)
    keep: set[int] = set()
    while True:
        out = raw.copy()
        spikes = []
        for k in range(lo, k0):
            pred = 0.0
            for q in range(p):
                pred += phi[q] * out[k - 1 - q]
            if k not in keep and abs(raw[k] - pred) > LAG_CLEAN_Z * sigma and (
                    rule == "lag-clean-1" or abs(pred - med) < abs(raw[k] - med)):
                out[k] = pred
                spikes.append(k)
        runs, cur = [], []
        for k in spikes:
            if cur and k != cur[-1] + 1:
                runs.append(cur)
                cur = []
            cur.append(k)
        if cur:
            runs.append(cur)
        long = [k for r in runs if len(r) >= LAG_CLEAN_RUN for k in r]
        if not long:
            return out, len(spikes)
        keep.update(long)


def gauss_model(m: dict, t: np.ndarray, e: np.ndarray, origin: float, rule: str = LAG_RULE) -> dict:
    """The Gaussian law of a fit (docs/v2/oracle.md, "The Gaussian law"): the same AR order, phi, mean and sigma --
    sigma the core sd of the scale-mixture fit (``realday.fit_ar_mix``: the sd of the unit component, the pre-origin
    spikes taken by the wide ones), floored at 1 mm -- with Gaussian innovations of sd sigma after the origin (no
    "mix": the oracle's innovation law is then N(0, sigma^2)); the record's pre-origin class kept as "pre_mix"; and
    "lags": the residual values the recursion starts from at the p samples before the origin (``start_state``),
    which the oracle reads in place of the file's values there. ``rule``: the start-state rule (``start_state``);
    the median it needs is that of the finite residuals in the fit window."""
    out = {k: v for k, v in m.items() if k != "mix"}
    mx = m.get("mix")
    if mx is not None:
        out["pre_mix"] = {"class": mx["class"], "f5": mx["f5"]}
    out["law"] = GAUSS_LAW
    t = np.asarray(t, np.float64)
    k0 = int(np.searchsorted(t, origin))
    p = int(m["p"])
    mean = float(m["mean"])
    e = np.asarray(e, np.float64)
    w = e[fit_window(t, origin)]
    med = float(np.median(w[np.isfinite(w)])) - mean if np.isfinite(w).any() else None
    y, n = start_state(_filled_deviation(e, k0, mean), m["phi"], float(m["sigma"]), med, rule)
    out["lags"] = {"rule": rule, "e": [float(y[k0 - p + q] + mean) for q in range(p)], "n_cleaned": int(n)}
    return out


def _components(model: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lam [K], weights per lead band [B, K] normalised, bands_min [B]) of the model's innovation law; one unit
    component without the mixture."""
    mx = model.get("mix")
    if mx is None:
        return np.ones(1), np.ones((1, 1)), np.zeros(1)
    lam = np.asarray(mx["lam"], np.float64)
    w = np.asarray(mx["w_post"], np.float64)
    w = w / w.sum(axis=1, keepdims=True)
    return lam, w, np.asarray(mx["bands_min"], np.float64)


def band_of(minute: np.ndarray, bands_min: np.ndarray) -> np.ndarray:
    """The lead band of each sample by its minute after the origin, as ``oracle.gauge_mix_terms`` takes it."""
    return np.clip(np.searchsorted(bands_min, minute, side="right") - 1, 0, bands_min.size - 1)


def ar_roots_min(phi) -> float:
    """The smallest modulus of the roots of 1 - sum phi_k z^k (> 1 for a stationary AR; inf for phi = 0)."""
    phi = np.asarray(phi, np.float64)
    if phi.size == 0 or not np.any(phi != 0.0):
        return math.inf
    r = np.roots(np.concatenate([-phi[::-1], [1.0]]))
    return float(np.min(np.abs(r))) if r.size else math.inf


# ------------------------------------------------------------------------------------- the continuation

def continue_record(t: np.ndarray, e: np.ndarray, tide3: np.ndarray, origin: float, model: dict,
                    signal: np.ndarray, observed: np.ndarray, rng: np.random.Generator,
                    diag: bool = False) -> dict:
    """The record continued from the origin with draws of ``model`` plus the wave.

    t [n]: the file's grid; e [n]: the residual as the file holds it before the origin (R3(raw) - R3(tide_agent),
    NaN where missing; values from the origin on are ignored); tide3 [n]: R3(tide_agent); model: ``fit_model``'s;
    signal [n]: the wave at each sample (0 before the origin); observed [n]: the post-origin samples the file holds
    (the real record's samples with a finite agent tide); rng: the gauge's own stream.

    Returns raw [n] (R3 values from the origin on where observed, NaN elsewhere after it; NaN before the origin:
    the caller keeps its own), e [n] (the residual the oracle will compute from the file at observed samples, the
    latent value at the others, the input before the origin), and counts. With ``diag``: per post-origin sample the
    conditional mean mu (of e), the drawn lattice index j (observed) and log Z (the generator's log probability of
    the file's residual is log f(e - mu) + log DELTA_M - log Z, f the oracle's innovation density)."""
    t = np.asarray(t, np.float64)
    n = t.size
    p = int(model["p"])
    phi = [float(v) for v in model["phi"]]
    sigma = float(model["sigma"])
    mean = float(model["mean"])
    lam, W, bands = _components(model)
    post = t >= origin
    k0 = int(np.flatnonzero(post)[0]) if post.any() else n
    obs = np.asarray(observed, bool) & post
    sig = np.asarray(signal, np.float64)
    tide3 = np.asarray(tide3, np.float64)
    y = np.asarray(e, np.float64) - sig - mean          # noise deviation from the mean (the oracle's y at the truth)
    y[post] = np.nan
    last = 0.0
    for k in range(k0):                                 # a missing lag before the origin: last finite, else the mean
        if math.isfinite(y[k]):
            last = y[k]
        else:
            y[k] = last
    lg = model.get("lags")
    if lg is not None:                                  # the Gaussian law's start state (the oracle reads the same)
        if len(lg["e"]) != p or k0 < p:
            raise ValueError("the stored start state does not fit the record")
        for q in range(p):
            y[k0 - p + q] = float(lg["e"][q]) - mean
    e_out = np.asarray(e, np.float64).copy()
    raw = np.full(n, np.nan)
    minute = np.rint((t[k0:] - origin) / 60.0)
    band = band_of(minute, bands)
    comp = []                                           # per band: [(w_c, lam_c)] with w_c > 0
    for b in range(W.shape[0]):
        comp.append([(float(W[b, c]), float(lam[c])) for c in range(lam.size) if W[b, c] > 0.0])
    s_u = {lc: lc * sigma / DELTA_M for _, lc in comp[0]}
    for b in range(1, len(comp)):
        for _, lc in comp[b]:
            s_u.setdefault(lc, lc * sigma / DELTA_M)
    if min(s_u.values()) < 1.0 - 1e-12:
        raise ValueError("an innovation sd below the file's 1 mm lattice: the lattice draw is not exact")
    bound = {lc: reject_bound(s) for lc, s in s_u.items()}
    fade = {lc: math.exp(-_TWO_PI2 * s * s) for lc, s in s_u.items()}
    buf = Buf(rng)
    out_mu = np.full(n, np.nan) if diag else None
    out_j = np.full(n, np.nan) if diag else None
    out_lz = np.full(n, np.nan) if diag else None
    n_latent = 0
    for i, k in enumerate(range(k0, n)):
        m = 0.0
        for q in range(p):
            if k - 1 - q >= 0:
                m += phi[q] * y[k - 1 - q]
        mu = sig[k] + mean + m                          # conditional mean of the file's residual at k
        cs = comp[int(band[i])]
        if obs[k]:
            mu_u = mu / DELTA_M
            cmu = math.cos(2.0 * math.pi * mu_u)
            zc = [w * (1.0 + 2.0 * cmu * fade[lc]) for w, lc in cs]
            ztot = sum(zc)
            u = buf.uniform() * ztot
            acc = 0.0
            ci = len(cs) - 1
            for c, z in enumerate(zc):
                acc += z
                if u < acc:
                    ci = c
                    break
            lc = cs[ci][1]
            j = draw_lattice(mu_u, s_u[lc], buf, bound[lc])
            r = round(float(tide3[k]) + j * DELTA_M, 3)
            raw[k] = r
            ek = r - float(tide3[k])                    # what the oracle computes from the file
            e_out[k] = ek
            y[k] = ek - sig[k] - mean
            if diag:
                out_mu[k], out_j[k] = mu, j
                out_lz[k] = math.log(sum(w * lattice_z(mu_u, s_u[lc_]) for w, lc_ in cs))
        else:
            n_latent += 1
            u = buf.uniform()
            acc = 0.0
            lc = cs[-1][1]
            for w, lc_ in cs:
                acc += w
                if u < acc:
                    lc = lc_
                    break
            y[k] = m + lc * sigma * buf.normal()
            e_out[k] = y[k] + sig[k] + mean
            if diag:
                out_mu[k] = mu
    res = {"raw": raw, "e": e_out, "n_post": n - k0, "n_observed": int(obs.sum()), "n_latent": n_latent}
    if diag:
        res.update(mu=out_mu, j=out_j, log_z=out_lz)
    return res


def record_diag(t: np.ndarray, e: np.ndarray, origin: float, model: dict, observed: np.ndarray) -> dict:
    """A continued record's summary for the hidden noise file (the near-unit-root census and the excursion of the
    draw): phi_1 + .. + phi_p, the smallest AR root modulus, the fit window's residual rms about its mean and range,
    and the largest |e - mean| over the observed post-origin samples (m)."""
    t = np.asarray(t, np.float64)
    e = np.asarray(e, np.float64)
    pre = e[fit_window(t, origin)]
    pre = pre[np.isfinite(pre)]
    post = e[np.asarray(observed, bool) & (t >= origin)]
    mean = float(model["mean"])
    rm = ar_roots_min(model["phi"])
    return {"phi_sum": float(np.sum(model["phi"])), "root_min": rm if math.isfinite(rm) else None,
            "pre_rms_m": float(np.sqrt(np.mean((pre - pre.mean()) ** 2))) if pre.size else None,
            "pre_range_m": float(pre.max() - pre.min()) if pre.size else None,
            "post_max_dev_m": float(np.max(np.abs(post - mean))) if post.size else None}
