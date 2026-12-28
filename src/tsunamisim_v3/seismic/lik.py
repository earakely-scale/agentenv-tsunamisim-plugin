"""The oracle's seismic likelihood (docs/v3/seismic_likelihood.md, "The likelihood").

For catalogue row r, a station's channels (W-phase Z, N, E at 1 s; the P window's vertical at 0.2 s) carry

    y_ch[k] = mean + A x_r,ch[k - tau] + noise_ch[k]

with x_r the row's synthetic (``synth.rows_from``), A > 0 the station's amplitude error, N(1, sigma_a^2) truncated
to A > 0, and tau its timing error, a whole number of seconds with P(tau) proportional to exp(-tau^2 /
(2 sigma_tau^2)) on |tau| <= tau_max, both drawn once per station and episode by the generator and shared by the
station's channels. The noise is the AR model of ``noise.py`` (fitted on the channel's record before the origin,
drawn from that model after it), so the log density of the channel's samples after the origin given those before is
a sum of innovation terms. With V_i(tau) = sum_l coef_il x[lag_il - tau] the signal's part of innovation i:

    log p = sum_i log N(u_i - A V_i(tau); 0, sigma_i^2) = A b(tau) - A^2 c(tau) / 2 + (terms free of r),
    b(tau) = sum_i u_i V_i(tau) / sigma_i^2,   c(tau) = sum_i V_i(tau)^2 / sigma_i^2,

summed over the station's channels and the innovations released by the time (an innovation counts from the time the
last of its samples is released, as in V2). The amplitude integral is closed:

    log int_0^inf N(A; 1, s^2) / Phi(1/s) exp(A b - A^2 c / 2) dA
      = q^2 / (2P) - 1 / (2 s^2) - log(P s^2) / 2 + log Phi(q / sqrt(P)) - log Phi(1 / s),   P = c + 1/s^2,
                                                                                            q = b + 1/s^2

(b - c/2 at s = 0), and tau is summed over its lattice. Stations are independent given the row, so a row's seismic
log likelihood at time t is the sum over stations of log sum_tau P(tau) Z(b_t(tau), c_t(tau)), b_t and c_t summing
every innovation released by t. Nothing here is approximate: no quadrature, no reduction of the data; every released
sample of every channel enters. One thing is not modelled: the records are whole counts, and the rounding's
(1/12)(1 + sum phi^2) of innovation variance (median 0.44 %, max 26 % on world 6) is left out (docs/v3/
seismic_likelihood.md, "Whole counts: the corrected share").

The AR rows' V_i(tau) = FR[k_i - tau], FR = (1, -phi) * x the whitened synthetic. Whitening is linear and
time-invariant, so FR is the synthesis applied to the whitened responses (``synth.rows_from``): one filter per
patch and channel, not per row. The start-up rows of runs that start fresh after a gap read the raw synthetic.

``SeismicTerm.loglik`` returns the log likelihood at the oracle's minutes, ready to add to V2's ComCat and station
terms (``integrated.run_episode``'s ``L_cc``).

**Waveform-shape error (decision L9 C, prototype).** With ``ModelError.shape_sigma`` g > 0 and delays l_1..l_K
(``shape_lags_s``, whole seconds > 0), the generator adds a random causal filter to the signal:

    y = mean + A x[k - tau] + sum_k g_k x[k - tau - l_k] + noise,   g_k ~ N(0, g^2) per station and band.

Marginally over g the station's samples are Gaussian with covariance C_n + g^2 B B' (B: the delayed copies), so the
term stays closed: with the whitened products of the main copy and the delays, b_k = sum_i u_i V_i(tau + l_k) /
sigma_i^2 and G_jk = sum_i V_i(tau + l_j) V_i(tau + l_k) / sigma_i^2 (index 0 the main copy), and M = I / g^2 +
G_bb (K x K), Woodbury gives

    b' = b_0 - G_0b M^-1 b_b,   c' = G_00 - G_0b M^-1 G_b0,
    log term = log int p(A) exp(A b' - A^2 c' / 2) dA + b_b' M^-1 b_b / 2 - log det(I + g^2 G_bb) / 2,

the log Bayes factor against no signal again (zero signal: every product 0, the term 0). One K x K solve per row,
station, tau and time group. Delays only, so the signal stays zero before the origin as long as tau does.

numpy and scipy only; deterministic."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter
from scipy.special import erf, log_ndtr

from . import noise as N
from . import synth as Y

LIK_VERSION = "seis-lik-7"  # 2: (station, band) groups (L4 B); 3: shape; 4: C1 B, C5 B; 5: tau_step_s, event on (C7 B);
                            # 6: full scale, clipped samples and the amplitude interval (option B, b2); 7: a group
                            # whose clip bounds bound nothing is skipped as before clipping (speed; values as 6's)
SHAPE_ROW_BLOCK = 2000            # rows per block when the shape term is on (its products are (K+1)(K+4)/2 per tau)
CHUNK_BYTES = 64 << 20            # rows per chunk so that one [rows, samples] float64 block stays under this
EVENT_EXACT_BELOW = 1e-250        # event error: below this the sum over tau is redone by log-sum-exp
CLIP_MARGIN_DIV = 16              # option B (b2): the clip level is full scale less full scale / 16 (clip_level)


# ============================================================================ model error


@dataclass(frozen=True)
class ModelError:
    """The model-error term the generator draws per station and band (decision L4 B): amplitude
    A ~ N(1, sigma_a^2) truncated to A > 0 (sigma_a = 0: A = 1), or with ``amp_mix`` ((w_j, sigma_j), ...) the scale
    mixture sum_j w_j TN(1, sigma_j^2) of truncated normals (decision C1 B; each component truncated to A > 0 and
    normalised on its own), and timing tau on a lattice of ``tau_step_s`` (whole seconds by default; 0.2 s for the
    P band) with P(tau) ~ exp(-tau^2 / (2 sigma_tau_s^2)), |tau| <= tau_max_s (sigma_tau_s = 0 or tau_max_s = 0:
    tau = 0)."""
    sigma_a: float = 0.0
    sigma_tau_s: float = 0.0
    tau_max_s: float = 0
    shape_sigma: float = 0.0          # g: the shape filter's taps' sd (decision L9 C prototype; 0: off)
    shape_lags_s: tuple = ()          # the taps' delays, whole seconds > 0
    amp_mix: tuple = ()               # ((w_j, sigma_j), ...): the amplitude law as a mixture (C1 B); sigma_a then 0
    tau_step_s: float = 1.0           # the timing lattice's step (s); tau_max_s a whole number of steps

    def __post_init__(self):
        if self.tau_step_s <= 0.0:
            raise ValueError("ModelError: tau_step_s must be > 0")
        m = float(self.tau_max_s) / float(self.tau_step_s)
        if abs(m - round(m)) > 1e-9:
            raise ValueError("ModelError: tau_max_s must be a whole number of tau_step_s")
        if self.amp_mix:
            w = np.array([float(a) for a, _ in self.amp_mix])
            sg = np.array([float(b) for _, b in self.amp_mix])
            if self.sigma_a != 0.0:
                raise ValueError("ModelError: give sigma_a or amp_mix, not both")
            if np.any(w <= 0.0) or abs(float(w.sum()) - 1.0) > 1e-9 or np.any(sg <= 0.0):
                raise ValueError("ModelError: amp_mix weights must be > 0 and sum to 1, sigmas > 0")

    @property
    def shape_on(self) -> bool:
        return self.shape_sigma > 0.0 and len(self.shape_lags_s) > 0

    def amp_components(self) -> list[tuple[float, float]]:
        """[(log w_j, sigma_j)]: the amplitude law's components (one, of weight 1, without a mixture)."""
        if self.amp_mix:
            return [(math.log(float(a)), float(b)) for a, b in self.amp_mix]
        return [(0.0, float(self.sigma_a))]

    def amp_integral(self, b: np.ndarray, c: np.ndarray, lo=None, hi=None) -> np.ndarray:
        """log int p(A) exp(A b - A^2 c / 2) dA under this law (``log_amp_integral`` per component, then their
        weighted log-sum-exp); with ``lo`` and ``hi`` (arrays like b) over lo < A <= hi only
        (``log_amp_integral_interval``: the clipped samples, option B)."""
        comps = self.amp_components()
        f = ((lambda sg: log_amp_integral(b, c, sg)) if lo is None and hi is None else
             (lambda sg: log_amp_integral_interval(b, c, sg, lo, hi)))
        if len(comps) == 1:
            return f(comps[0][1])
        z = np.stack([lw + f(sg) for lw, sg in comps])
        return np.logaddexp.reduce(z, axis=0)

    def draw_amp(self, rng: np.random.Generator) -> float:
        """A for one station and band: a component (mixture), then A ~ N(1, sigma^2) given A > 0 by rejection."""
        comps = self.amp_components()
        sg = comps[0][1]
        if len(comps) > 1:
            sg = comps[int(rng.choice(len(comps), p=np.exp([lw for lw, _ in comps])))][1]
        if sg <= 0.0:
            return 1.0
        while True:
            a = 1.0 + sg * float(rng.standard_normal())
            if a > 0.0:
                return a

    def draw_shape(self, rng: np.random.Generator) -> list[tuple[float, int]]:
        """[(g_k, delay_k in seconds)] for one station and band ([] when the shape term is off; no draw then)."""
        if not self.shape_on:
            return []
        g = self.shape_sigma * rng.standard_normal(len(self.shape_lags_s))
        return [(float(a), int(lag)) for a, lag in zip(g, self.shape_lags_s)]

    def taus(self) -> tuple[np.ndarray, np.ndarray]:
        """(tau in seconds [n] (int64 on the 1 s lattice, else float64), log P(tau) [n])."""
        if self.sigma_tau_s <= 0.0 or self.tau_max_s <= 0:
            return np.zeros(1, np.int64), np.zeros(1)
        m = round(float(self.tau_max_s) / float(self.tau_step_s))
        k = np.arange(-m, m + 1)
        t = k.astype(np.int64) if self.tau_step_s == 1.0 else np.round(k * float(self.tau_step_s), 9)
        lw = -0.5 * (np.asarray(t, np.float64) / self.sigma_tau_s) ** 2
        return t, lw - np.logaddexp.reduce(lw)

    def draw(self, rng: np.random.Generator) -> tuple[float, float]:
        """(A, tau in seconds) for one station and band (tau an int on the 1 s lattice)."""
        a = self.draw_amp(rng)
        t, lp = self.taus()
        tau = t[int(rng.choice(t.size, p=np.exp(lp)))] if t.size > 1 else t[0]
        return a, (int(tau) if t.dtype == np.int64 else float(tau))

    def to_json(self) -> dict:
        out = {"sigma_a": self.sigma_a, "sigma_tau_s": self.sigma_tau_s, "tau_max_s": self.tau_max_s}
        if self.tau_step_s != 1.0:
            out["tau_step_s"] = self.tau_step_s
        if self.amp_mix:
            out["amp_mix"] = [[float(a), float(b)] for a, b in self.amp_mix]
        if self.shape_on:
            out.update(shape_sigma=self.shape_sigma, shape_lags_s=list(self.shape_lags_s))
        return out


# The W band's calibrated law (docs/v3/seismic_likelihood.md, decisions C1 B and C2 C): the three-component scale
# mixture fitted on the whole two-hour window (22 events, 4,291 records), sigma_tau 8.9 s on |tau| <= 27 s (the
# pre-P lead, 2 s since C9 B, keeps the signal zero for over 60 s after the origin at the nearest store distance).
W_BAND_ERROR = ModelError(sigma_tau_s=8.9, tau_max_s=27,
                          amp_mix=((0.664779, 0.120257), (0.334592, 0.828017), (0.000629, 506.118)))
# The P band's (amendment 3, 2026-12-25): the main P band (10 mHz-1 Hz), window all (t_P - 10 s to t_P + 240 s), finite
# fault, the 12 fitting events with event terms removed; timing on the 0.2 s lattice (sigma_tau 2.372 s = 1.4826 MAD,
# tau_max 7.2 s = ceil(3 sigma / 0.2) x 0.2), the amplitude as C1 B's three-component mixture. Held out (10 events):
# A inside 50 % / 90 %: 0.635 (se 0.068) / 0.952 (se 0.014: misses the 0.05 bar by 0.002); tau: 0.709 (se 0.061: fails,
# the held-out events' shifts are tighter than the fitting events') / 0.918. The last weight rounded up by 1e-6 to sum to 1.
P_BAND_ERROR = ModelError(sigma_tau_s=2.372, tau_max_s=7.2, tau_step_s=0.2,
                          amp_mix=((0.204161, 0.194769), (0.764141, 0.474443), (0.031698, 4.078648)))


@dataclass(frozen=True)
class EventError:
    """The error all stations and bands of an episode share (decision C5 B): one amplitude factor exp(a) and one time
    shift tau_e (whole seconds), drawn once per episode by the generator from discrete normals on fixed grids,

        P(a_i) ~ exp(-a_i^2 / (2 sigma_log_a^2)) on ``log_a`` (a grid of log amplitudes),
        P(tau_e) ~ exp(-tau_e^2 / (2 sigma_tau_s^2)) on ``taus_s``,

    independent of each other and of the station errors; the generator's signal is then exp(a) A x[k - tau_e - tau]
    at every station. The oracle enumerates both grids exactly (``SeismicTerm.loglik``)."""
    log_a: tuple = (0.0,)
    sigma_log_a: float = 0.0
    taus_s: tuple = (0,)
    sigma_tau_s: float = 0.0

    def __post_init__(self):
        if any(float(t) != int(t) for t in self.taus_s):
            raise ValueError("EventError: time shifts must be whole seconds")
        if len(set(self.log_a)) != len(self.log_a) or len(set(self.taus_s)) != len(self.taus_s):
            raise ValueError("EventError: grid points must be distinct")

    @property
    def on(self) -> bool:
        return len(self.log_a) > 1 or len(self.taus_s) > 1 or self.log_a[0] != 0.0 or self.taus_s[0] != 0

    @staticmethod
    def _logw(x: np.ndarray, sd: float) -> np.ndarray:
        if x.size == 1:
            return np.zeros(1)
        if sd <= 0.0:
            raise ValueError("EventError: a grid of several points needs a positive sd")
        lw = -0.5 * (x / sd) ** 2
        return lw - np.logaddexp.reduce(lw)

    def grids(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(log a [nA], log P(a) [nA], tau_e in seconds [nT] (int), log P(tau_e) [nT])."""
        a = np.asarray(self.log_a, np.float64)
        t = np.asarray(self.taus_s, np.int64)
        return a, self._logw(a, self.sigma_log_a), t, self._logw(t.astype(np.float64), self.sigma_tau_s)

    def draw(self, rng: np.random.Generator) -> tuple[float, int]:
        """(log a, tau_e in seconds) for one episode."""
        a, la, t, lt = self.grids()
        i = int(rng.choice(a.size, p=np.exp(la))) if a.size > 1 else 0
        j = int(rng.choice(t.size, p=np.exp(lt))) if t.size > 1 else 0
        return float(a[i]), int(t[j])

    def max_shift_s(self) -> int:
        return int(np.max(np.abs(np.asarray(self.taus_s, np.int64))))

    def to_json(self) -> dict:
        return {"log_a": [float(x) for x in self.log_a], "sigma_log_a": self.sigma_log_a,
                "taus_s": [int(x) for x in self.taus_s], "sigma_tau_s": self.sigma_tau_s}

    @classmethod
    def regular(cls, sigma_log_a: float, a_step: float, a_max: float, sigma_tau_s: float, tau_max_s: int) -> EventError:
        """Grids -a_max..a_max every a_step and -tau_max..tau_max every second."""
        na = round(a_max / a_step) if a_step > 0 else 0
        return cls(log_a=tuple(round(i * a_step, 12) for i in range(-na, na + 1)), sigma_log_a=sigma_log_a,
                   taus_s=tuple(range(-int(tau_max_s), int(tau_max_s) + 1)), sigma_tau_s=sigma_tau_s)


# The C5 B proposal (docs/v3/seismic_likelihood.md, "C5 B: the shared error"): the finite-fault event terms of the
# 22 calibration events, log A sd 0.19 (W window) and tau sd 4.1 s (whole window), on +-0.5 every 0.05 and +-12 s.
EVENT_ERROR_C5 = EventError.regular(0.19, 0.05, 0.5, 4.1, 12)


def log_amp_integral(b: np.ndarray, c: np.ndarray, sigma_a: float) -> np.ndarray:
    """log int_0^inf N(A; 1, sigma_a^2) / Phi(1/sigma_a) exp(A b - A^2 c / 2) dA (b - c/2 when sigma_a = 0)."""
    b = np.asarray(b, np.float64)
    c = np.asarray(c, np.float64)
    if sigma_a <= 0.0:
        return b - 0.5 * c
    s2 = sigma_a * sigma_a
    u = 1.0 / s2
    P = c + u
    q = b + u
    # q^2 / (2P) - u / 2 written without cancellation: (b^2 + u (2b - c)) / (2P)
    return (0.5 * (b * b + u * (2.0 * b - c)) / P - 0.5 * np.log1p(c * s2) + log_ndtr(q / np.sqrt(P))
            - float(log_ndtr(1.0 / sigma_a)))


def log_phi_diff(al: np.ndarray, be: np.ndarray) -> np.ndarray:
    """log(Phi(be) - Phi(al)) for al <= be (elementwise; be may be +inf, al -inf), without cancellation: both in the
    upper tail (al >= 0) by the complements' logs, both in the lower (be <= 0) by the logs, and across 0 by erf (a sum
    of two positive terms). -inf where al >= be."""
    al = np.asarray(al, np.float64)
    be = np.asarray(be, np.float64)
    al, be = np.broadcast_arrays(al, be)
    out = np.full(al.shape, -np.inf)
    ok = al < be
    up = ok & (al >= 0.0)
    dn = ok & (be <= 0.0) & ~up
    mid = ok & ~up & ~dn
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if up.any():
            la, lb = log_ndtr(-al[up]), log_ndtr(-be[up])
            out[up] = la + np.log1p(-np.exp(lb - la))
        if dn.any():
            la, lb = log_ndtr(al[dn]), log_ndtr(be[dn])
            out[dn] = lb + np.log1p(-np.exp(la - lb))
        if mid.any():
            r2 = math.sqrt(0.5)
            out[mid] = np.log(0.5 * (erf(be[mid] * r2) - erf(al[mid] * r2)))
    return out


def log_amp_integral_interval(b: np.ndarray, c: np.ndarray, sigma_a: float, lo, hi) -> np.ndarray:
    """log int_lo^hi N(A; 1, sigma_a^2) / Phi(1/sigma_a) exp(A b - A^2 c / 2) dA over lo < A <= hi (0 <= lo, hi up
    to +inf), the clipped samples' interval (option B): with P = c + 1/s^2 and q = b + 1/s^2 the integrand is a
    normal in A of mean q/P and sd 1/sqrt(P), so the integral is ``log_amp_integral``'s with log Phi(q / sqrt(P))
    replaced by log(Phi((hi - q/P) sqrt(P)) - Phi((lo - q/P) sqrt(P))) (``log_phi_diff``). Where lo = 0 and hi = inf
    it is ``log_amp_integral`` itself, to the bit. sigma_a = 0 (A = 1): b - c/2 if lo < 1 <= hi, else -inf."""
    b = np.asarray(b, np.float64)
    c = np.asarray(c, np.float64)
    lo = np.broadcast_to(np.asarray(lo, np.float64), b.shape)
    hi = np.broadcast_to(np.asarray(hi, np.float64), b.shape)
    if sigma_a <= 0.0:
        return np.where((lo < 1.0) & (1.0 <= hi), b - 0.5 * c, -np.inf)
    s2 = sigma_a * sigma_a
    u = 1.0 / s2
    P = c + u
    q = b + u
    free = (lo == 0.0) & np.isposinf(hi)
    out = log_amp_integral(b, c, sigma_a)
    cons = ~free
    if cons.any():
        Pc, qc = P[cons], q[cons]
        mean = qc / Pc
        rP = np.sqrt(Pc)
        with np.errstate(invalid="ignore"):
            be = np.where(np.isposinf(hi[cons]), np.inf, (hi[cons] - mean) * rP)
        al = (lo[cons] - mean) * rP
        bc, cc = b[cons], c[cons]
        out[cons] = (0.5 * (bc * bc + u * (2.0 * bc - cc)) / Pc - 0.5 * np.log1p(cc * s2) + log_phi_diff(al, be)
                     - float(log_ndtr(1.0 / sigma_a)))
    return out


# ============================================================================ clipping (option B, b2)


def clip_margin(fs: float) -> float:
    """The clip margin m of a channel of full scale ``fs`` (counts): fs / CLIP_MARGIN_DIV, a fixed fraction of the
    published full scale and nothing else (no hidden value)."""
    return float(fs) / CLIP_MARGIN_DIV


@dataclass(frozen=True)
class Clip:
    """One channel's clip rule (option B, b2). Full scale ``fs`` (counts, published), the level L = fs - m
    (``clip_margin``) and the noise model's mean ``mu`` (the channel's offset, which the oracle's innovations use
    already). Sample k is clipped when the noise-free record is past the level, |mu + exp(a) A x_k| > L with x_k
    the row's unit-amplitude synthetic at the sample (x(k - tau - tau_e)); since A > 0 that is A > thr_k
    (``clip_thresholds``). A clipped sample is published as +fs or -fs with x_k's sign; an unclipped one as
    mu + exp(a) A x_k + noise, the noise in runs split at the clipped samples."""
    fs: float
    mu: float

    @property
    def level(self) -> float:
        return float(self.fs) - clip_margin(self.fs)

    @property
    def num_pos(self) -> float:
        """L - mu: the numerator of a sample with x_k > 0."""
        return self.level - float(self.mu)

    @property
    def num_neg(self) -> float:
        """L + mu: the numerator of a sample with x_k < 0."""
        return self.level + float(self.mu)


def clip_thresholds(x: np.ndarray, clip: Clip, log_a: float) -> np.ndarray:
    """thr_k = ((L - mu sign x_k) / |x_k|) exp(-log_a): the station amplitude A above which sample k is clipped at
    the event amplitude exp(log_a) (inf where x_k = 0: never). The generator clips where A > thr_k; the oracle takes
    the same numbers (the extreme |x| over the clipped and the unclipped samples, then the same two operations, both
    monotone in |x| under IEEE rounding), so the truth's A lies in the oracle's interval to the bit."""
    x = np.asarray(x, np.float64)
    num = np.where(x > 0.0, clip.num_pos, clip.num_neg)
    with np.errstate(divide="ignore"):
        t = num / np.abs(x)
    return t * math.exp(-float(log_a))


def _nontrivial(cb: tuple | None) -> tuple | None:
    """The clip bounds (lo, hi, bad) of a station group, or None where they bound nothing: lo = 0, hi = inf and
    no sample impossible for any row, time or shift. The amplitude integral over (0, inf] is then the plain one
    (``log_amp_integral_interval`` equals ``log_amp_integral`` to the bit), and a group without signal adds
    nothing, as before clipping: such a group (a station the waves have not reached) is skipped."""
    if cb is None:
        return None
    lo, hi, bad = cb
    if (lo > 0.0).any() or np.isfinite(hi).any() or bad.any():
        return cb
    return None


def _sparse_tables(X: np.ndarray, fn) -> list[np.ndarray]:
    """Range-extreme tables of X [n, W] along its last axis (fn: np.maximum or np.minimum): level l holds fn over
    windows of 2^l samples starting at each column."""
    out = [X]
    w = 1
    while 2 * w <= X.shape[1]:
        prev = out[-1]
        out.append(fn(prev[:, :prev.shape[1] - w], prev[:, w:]))
        w *= 2
    return out


def _range_query(tab: list[np.ndarray], a: np.ndarray, length: np.ndarray, fn) -> np.ndarray:
    """fn of X[:, a_i .. a_i + length_i - 1] for every i (a, length int arrays of one shape S; length >= 1):
    [n, *S]."""
    lv = np.floor(np.log2(length)).astype(np.int64)
    out = np.empty((tab[0].shape[0],) + a.shape)
    for l in np.unique(lv):
        sel = lv == l
        T = tab[int(l)]
        a1, a2 = a[sel], a[sel] + length[sel] - (1 << int(l))
        out[:, sel] = fn(T[:, a1], T[:, a2])
    return out


def _shape_integral(Bv: np.ndarray, Cv: np.ndarray, amp, sigma_g: float) -> np.ndarray:
    """The station's log term with the shape filter (module docstring): Bv [m, K+1] the products with the data
    (main copy first), Cv [m, (K+1)(K+2)/2] the Gram matrix's upper triangle by rows, ``amp(b, c)`` the amplitude
    integral (``ModelError.amp_integral``). Woodbury through the Cholesky factor of M = I / g^2 + G_bb, so that c'
    is the Schur complement."""
    m, K1 = Bv.shape
    K = K1 - 1
    G = np.empty((m, K1, K1))
    q = 0
    for j in range(K1):
        for k in range(j, K1):
            G[:, j, k] = Cv[:, q]
            G[:, k, j] = Cv[:, q]
            q += 1
    M = G[:, 1:, 1:] + np.eye(K)[None] / (sigma_g * sigma_g)
    Lc = np.linalg.cholesky(M)
    wx = np.linalg.solve(Lc, G[:, 1:, 0][..., None])[..., 0]          # L^-1 G_b0
    wy = np.linalg.solve(Lc, Bv[:, 1:][..., None])[..., 0]           # L^-1 b_b
    b1 = Bv[:, 0] - np.einsum("mk,mk->m", wx, wy)
    c1 = G[:, 0, 0] - np.einsum("mk,mk->m", wx, wx)
    logdet = 2.0 * np.log(np.diagonal(Lc, axis1=1, axis2=2)).sum(axis=1) + 2.0 * K * math.log(sigma_g)
    return amp(b1, c1) + 0.5 * np.einsum("mk,mk->m", wy, wy) - 0.5 * logdet


# ============================================================================ channels


@dataclass
class Channel:
    """One channel's record as the agent sees it.

    Sample i is at t0 + i dt seconds from the origin (t0 <= 0 a whole number of samples: the record starts before
    the origin); ``y`` NaN where the channel has no sample; ``release`` the time (s from the origin) sample i is
    released to the agent (inf: never); ``model`` the AR noise model (``noise.fit_ar`` on the real samples before
    the switch). ``sid`` is the station; its channels on one ``store`` (one band) share A and tau, the model-error
    group (decision L4 B); ``store`` the key of its ``synth.Responses`` in the term, ``s`` and ``c`` the station's
    and component's index there. ``k_switch``: the sample index from which the record is the model's (2a B: the
    real record before it, the AR continued from it); None = the origin's. ``fs``: the channel's full scale (option
    B, b2; ``Clip``): its samples after the switch at exactly +-fs are clipped, gaps in the noise whose place bounds
    A (``SeismicTerm``); None: no full scale (the records before world 6)."""
    sid: str
    comp: str
    store: str
    s: int
    c: int
    t0: float
    dt: float
    y: np.ndarray
    release: np.ndarray
    model: dict
    k_switch: int | None = None
    fs: float | None = None       # full scale (counts, published; option B): samples at +-fs after the switch are clipped

    @property
    def k0(self) -> int:
        """The origin's sample index."""
        return round(-self.t0 / self.dt)

    @property
    def k_noise(self) -> int:
        """The first sample the noise model draws (the switch; at or before the origin)."""
        k = self.k0 if self.k_switch is None else int(self.k_switch)
        if k > self.k0:
            raise ValueError(f"{self.sid}.{self.comp}: the switch is after the origin")
        return k


def record(x: np.ndarray, A: float, tau_samples: int, model: dict, y_pre: np.ndarray, present: np.ndarray,
           rng: np.random.Generator, shape: list | tuple = (), k_shift: int = 0, zero_after: bool = False
           ) -> np.ndarray:
    """The generator's record of one channel: the real samples before the switch (``y_pre``) as they are, then for
    sample j >= 0 from the switch noise (``noise.simulate``; NaN where ``present`` is False) plus A x[k - tau] at
    k = j - k_shift samples from the origin (``k_shift``: the switch's samples before the origin; 0 = the switch
    at the origin), x the row's synthetic on the store's lattice from the origin (x[k] at k dt; zero before 0),
    plus the shape filter's sum_k g_k x[k - tau - l_k] (``shape``: [(g_k, l_k in samples)],
    ``ModelError.draw_shape``). ``zero_after``: x is exactly zero after its last sample (the caller computed it to
    where every contribution has ended); otherwise a sample past it is an error."""
    present = np.asarray(present, bool)
    n = present.size
    if k_shift < 0:
        raise ValueError("record: the switch is after the origin")
    if not zero_after and np.any((np.arange(n) - int(k_shift) - int(tau_samples))[present] >= x.size):
        raise ValueError("record: samples past the synthetic's end")

    def delayed(q: int) -> np.ndarray:
        out = np.zeros(n)
        k = np.arange(n) - int(q)
        ok = (k >= 0) & (k < x.size)
        out[ok] = x[k[ok]]
        return out

    sig = A * delayed(int(k_shift) + int(tau_samples))
    for g, lag in shape:
        if int(lag) <= 0:
            raise ValueError("record: shape delays must be positive")
        sig += g * delayed(int(k_shift) + int(tau_samples) + int(lag))
    post = N.simulate(model, y_pre, present, rng) + sig
    return np.concatenate([np.asarray(y_pre, np.float64), post])


def record_clipped(x: np.ndarray, A: float, log_a: float, tau_samples: int, model: dict, y_pre: np.ndarray,
                   present: np.ndarray, rng: np.random.Generator, clip: Clip | None, k_shift: int = 0,
                   zero_after: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """World 6's record of one channel (option B, b2): ``record`` without the shape term, the event amplitude
    exp(log_a) given apart from the station's A, the noise drawn with one standard normal per sample (``noise.simulate``
    keyed) and, with ``clip``, the clipped samples: C = present samples with A > thr_k (``clip_thresholds`` of the
    unit-amplitude synthetic at the sample, x(k - tau)), the noise drawn in runs split at C (present and not C),
    the signal exp(log_a) A x added, and the samples of C published as +-fs with x's sign. Returns (record, C after
    the switch). Raises if an unclipped sample would round to full scale or past it (noise past the margin: the
    loud rule, ``noise.loud_reason``, leaves such channels out, so this never happens)."""
    present = np.asarray(present, bool)
    n = present.size
    if k_shift < 0:
        raise ValueError("record: the switch is after the origin")
    q = int(k_shift) + int(tau_samples)
    if not zero_after and np.any((np.arange(n) - q)[present] >= x.size):
        raise ValueError("record: samples past the synthetic's end")
    xu = np.zeros(n)
    k = np.arange(n) - q
    ok = (k >= 0) & (k < x.size)
    xu[ok] = x[k[ok]]
    C = np.zeros(n, bool)
    if clip is not None:
        C = present & (float(A) > clip_thresholds(xu, clip, log_a))
    post = N.simulate(model, y_pre, present & ~C, rng, keyed=True) + (float(A) * float(np.exp(log_a))) * xu
    if clip is not None:
        un = present & ~C
        if un.any() and not float(np.max(np.abs(np.rint(post[un])))) < clip.fs:
            raise ValueError("record: an unclipped sample at or past full scale (noise past the clip margin)")
        post[C] = np.where(xu[C] > 0.0, clip.fs, -clip.fs)
    return np.concatenate([np.asarray(y_pre, np.float64), post]), C


# ============================================================================ the term


@dataclass
class _ChanPrep:
    ch: Channel
    reg_k: np.ndarray             # AR rows: store-lattice index of the newest sample read
    reg_w: np.ndarray             # u / sigma^2
    reg_v: np.ndarray             # 1 / sigma^2
    reg_avail: np.ndarray
    sp_lags: np.ndarray           # start-up rows: store-lattice indices read [n, L]
    sp_coef: np.ndarray
    sp_w: np.ndarray
    sp_v: np.ndarray
    sp_avail: np.ndarray
    c: np.ndarray                 # the AR filter (1, -phi)
    p: int
    clip: Clip | None = None      # option B: the channel's clip rule, and its samples after the switch:
    cl_k: np.ndarray | None = None        # clipped: store-lattice index, release, published sign (+)
    cl_avail: np.ndarray | None = None
    cl_pos: np.ndarray | None = None
    un_k: np.ndarray | None = None        # present and not clipped: store-lattice index, release
    un_avail: np.ndarray | None = None


def _zero_tail(U: np.ndarray, p: int, kb: int, R: Y.Responses, ch: Channel) -> None:
    """Rows read the synthetic past the responses' end (R.hi), where it is taken as zero: exact only if every
    response's last p + 1 samples are zero (the whitened responses' tail then ends inside them, and a row's
    synthetic past R.hi is its units' responses delayed by their onsets, which the zero padding gives exactly)."""
    if U.shape[-1] < p + 1 or np.any(np.asarray(U[:, U.shape[-1] - (p + 1):]) != 0.0):
        raise ValueError(f"{ch.sid}.{ch.comp}: samples up to {kb} past the responses' end {R.hi}, whose last "
                         f"{p + 1} samples are not zero")


def _row_chunks(starts: np.ndarray, per_pair: int, per_row: int) -> list[tuple[int, int]]:
    """Consecutive row ranges whose work arrays (per_pair float64 values per pair, per_row per row) stay under
    CHUNK_BYTES (one row at least)."""
    n = starts.size - 1
    cost = (np.diff(starts) * float(per_pair) + float(per_row)) * 8.0
    cum = np.r_[0.0, np.cumsum(cost)]
    out, r0 = [], 0
    while r0 < n:
        r1 = int(np.searchsorted(cum, cum[r0] + CHUNK_BYTES, side="right")) - 1
        r1 = min(n, max(r1, r0 + 1))
        out.append((r0, r1))
        r0 = r1
    return out


@dataclass
class SeismicTerm:
    """The seismic log likelihood of catalogue rows (``cat``: anything with CSR ``indptr``, ``units``, ``slip``,
    as V2's ``oracle.Catalogue``) with their rupture timing (``synth.RowTiming``, parallel to the CSR), from the
    unit-slip responses per store (``responses``: key -> ``synth.Responses``, lattice t = k dt from the origin) and
    the episode's channels."""
    cat: object
    timing: Y.RowTiming
    responses: dict
    channels: list
    merr: object = field(default_factory=ModelError)      # a ModelError, or {store key: ModelError} (one law per band)
    stats: dict = field(default_factory=dict)
    event: EventError | None = EVENT_ERROR_C5             # shared by every station and band (C5 B; on in V3, C7 B)

    def __post_init__(self):
        for key, R in self.responses.items():
            if abs(R.t0) > 1e-9 or not Y.lattice_step_ok(R.dt):
                raise ValueError(f"store {key}: the lattice must start at the origin with a step dividing 1 s")
        self._prep = [self._prepare(ch, self.responses[ch.store]) for ch in self.channels]
        self._stations: dict[tuple[str, str], list[int]] = {}      # model-error groups: (station, band)
        for i, ch in enumerate(self.channels):
            self._stations.setdefault((ch.sid, ch.store), []).append(i)
        m = self.merr
        self._merr = {k: (m[k] if isinstance(m, dict) else m) for k in self.responses}
        self._tau = {k: me.taus() for k, me in self._merr.items()}
        self._lags = {}                                       # per store: [0, l_1, ..., l_K] in samples
        for k, me in self._merr.items():
            ls = [0]
            if me.shape_on:
                dt = self.responses[k].dt
                q = np.asarray(me.shape_lags_s, np.float64) / dt
                if np.any(np.abs(q - np.rint(q)) > 1e-9) or np.any(np.rint(q) <= 0):
                    raise ValueError("shape delays must be positive whole samples of every channel's lattice")
                ls += [int(v) for v in np.rint(q)]
            self._lags[k] = np.asarray(ls, np.int64)
        if self.event is not None and self.event.on:
            if any(me.shape_on for me in self._merr.values()):
                raise ValueError("the event error and the shape term are not built together (decision C3 B)")
            for k, R in self.responses.items():
                q = np.asarray(self.event.taus_s, np.float64) / R.dt
                if np.any(np.abs(q - np.rint(q)) > 1e-9):
                    raise ValueError("event time shifts must be whole samples of every channel's lattice")

    @staticmethod
    def _prepare(ch: Channel, R: Y.Responses) -> _ChanPrep:
        if abs(ch.dt - R.dt) > 1e-12 or abs(ch.t0 / ch.dt - round(ch.t0 / ch.dt)) > 1e-9:
            raise ValueError(f"{ch.sid}.{ch.comp}: not on store {ch.store}'s lattice")
        y = np.asarray(ch.y, np.float64)
        fin = np.isfinite(y)
        rel = np.asarray(ch.release, np.float64)
        if np.any(np.diff(rel[fin]) < 0):
            raise ValueError(f"{ch.sid}.{ch.comp}: samples must be released in time order")
        off = -ch.k0                                          # store-lattice index = channel index + off
        extra = {}
        if ch.fs is not None:
            # option B: the samples after the switch at full scale are clipped; they are gaps in the noise (its runs
            # restart after them, as the generator draws it) and bound A (``_clip_bounds``)
            clip = Clip(float(ch.fs), float(ch.model["mean"]))
            if not (clip.num_pos > 0.0 and clip.num_neg > 0.0):
                raise ValueError(f"{ch.sid}.{ch.comp}: the noise model's mean is past the clip level")
            idx = np.arange(y.size)
            post = (idx >= ch.k_noise) & fin
            cl = post & (np.abs(y) == clip.fs)
            un = post & ~cl
            extra = {"clip": clip, "cl_k": idx[cl] + off, "cl_avail": rel[cl], "cl_pos": y[cl] > 0.0,
                     "un_k": idx[un] + off, "un_avail": rel[un]}
            if cl.any():
                y = y.copy()
                y[cl] = np.nan
        inn = N.innovations(y, ch.model, ch.k_noise, ch.release)
        reg = inn["regular"]
        s2 = inn["sigma"] ** 2
        return _ChanPrep(ch=ch, reg_k=inn["k"][reg] + off, reg_w=inn["u"][reg] / s2[reg], reg_v=1.0 / s2[reg],
                         reg_avail=inn["avail"][reg], sp_lags=inn["lags"][~reg] + off, sp_coef=inn["coef"][~reg],
                         sp_w=inn["u"][~reg] / s2[~reg], sp_v=1.0 / s2[~reg], sp_avail=inn["avail"][~reg],
                         c=inn["c"], p=int(inn["p"]), **extra)

    # ---------------------------------------------------------------- rows

    def _pairs(self, rows: np.ndarray, R: Y.Responses) -> tuple:
        """(row, patch position in R, onset lag in samples, slip) per (row, patch), rows in order; rise kernels;
        the pairs' start per row."""
        ip = np.asarray(self.cat.indptr, np.int64)
        a, b = ip[rows], ip[rows + 1]
        cnt = b - a
        tot = int(cnt.sum())
        pr = np.repeat(np.arange(rows.size), cnt)
        ent = np.repeat(a - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(tot)
        units = np.asarray(self.cat.units, np.int64)[ent]
        pos = np.full(max(int(R.patches.max()), int(units.max()) if tot else 0) + 1, -1, np.int64)
        pos[R.patches] = np.arange(R.patches.size)
        pu = pos[units]
        if np.any(pu < 0):
            raise ValueError("a row's patch has no response in store " + R.store)
        pl = Y.onset_lags(np.asarray(self.timing.onset_s, np.float64)[ent], R.dt)
        ps = np.asarray(self.cat.slip, np.float64)[ent]
        ker = Y.kernels_of(np.asarray(self.timing.rise_s, np.float64)[rows], R.dt)
        starts = np.searchsorted(pr, np.arange(rows.size + 1))
        return pr, pu, pl, ps, ker, starts

    # ---------------------------------------------------------------- one channel

    def _taus(self, store: str, dt: float) -> np.ndarray:
        tq = self._tau[store][0].astype(np.float64) / dt
        if np.any(np.abs(tq - np.rint(tq)) > 1e-9):
            raise ValueError("timing errors must be whole samples of every channel's lattice")
        return np.rint(tq).astype(np.int64)

    def _channel_bc(self, cp: _ChanPrep, R: Y.Responses, pairs: tuple, n: int, times: np.ndarray, c0: int,
                    groups: np.ndarray, B: np.ndarray, C: np.ndarray, tm: dict, tq: np.ndarray | None = None) -> bool:
        """Add one channel's products by time group (``groups``: the station's sorted time indices, the first
        holding everything counted before c0) into B [n, n_tau, n_groups, K+1] (b of the main copy and of each
        shape delay) and C [n, n_tau, n_groups, (K+1)(K+2)/2] (their Gram matrix, upper triangle by rows; K = 0
        without the shape term: b and c), tau over ``tq`` (samples; default the station law's lattice). False if
        nothing added."""
        T = times.size
        ch = cp.ch
        if tq is None:
            tq = self._taus(ch.store, ch.dt)
        tmax = int(np.abs(tq).max())
        L0 = self._lags[ch.store]
        lmax = int(L0.max())
        prs = [(j, k) for j in range(L0.size) for k in range(j, L0.size)]
        lo_s = int(R.lo[ch.s])
        if lo_s < tmax:
            raise ValueError(f"{ch.sid}.{ch.comp}: signal within tau_max of the origin")
        pr, pu, pl, ps, ker, starts = pairs
        nb = ker.shape[1]
        U = R.data[ch.s][:, ch.c, :]
        added = False

        # the rows' synthetics end before x_end (each unit's response delayed by its onset, through the rise kernel):
        # a row reading only samples at or after it has no signal (records may run past the responses, 2b A)
        x_end = R.hi + int(pl.max(initial=0)) + nb

        # ---- AR rows: V_i(tau) = FR[k_i - tau]
        m_reg = np.maximum(np.searchsorted(times, cp.reg_avail, side="left"), c0 - 1)
        use = (m_reg < T) & (cp.reg_k + tmax >= lo_s) & (cp.reg_k - tmax - lmax - cp.p < x_end)
        if use.any():
            k_r = cp.reg_k[use]
            ka, kb = int(k_r.min()) - tmax - lmax, int(k_r.max()) + tmax + 1
            if kb > R.hi:
                _zero_tail(U, cp.p, kb, R, ch)
            t1 = time.perf_counter()
            used = np.unique(pu)
            pu_c = np.searchsorted(used, pu)
            by_row = n < used.size                     # few rows: whiten their synthetics, not the responses
            p = cp.p
            lag_lo, lag_hi = int(pl.min(initial=0)), int(pl.max(initial=0))
            Uu = U[used, :max(0, kb - lo_s)]
            if by_row:
                sh = Y.Shifter(Uu, lo_s, kb - ka + p + nb - 1, kb, ka - p - (nb - 1), lag_lo, lag_hi)
            else:
                c_ar = cp.c
                sh = Y.Shifter(Uu, lo_s, kb - ka + nb - 1, kb, ka - (nb - 1), lag_lo, lag_hi,
                               transform=lambda a, c_ar=c_ar: lfilter(c_ar, [1.0], a, axis=1))
            del Uu
            tm["filter"] += time.perf_counter() - t1
            gi = np.searchsorted(groups, m_reg[use])
            order = np.argsort(gi, kind="stable")
            gs = gi[order]
            st = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
            ks = k_r[order]
            w_o, v_o = cp.reg_w[use][order], cp.reg_v[use][order]
            segs = []
            if L0.size == 1:
                # b and c of each time group as matrix products: b[:, t] = FR[:, cols] @ Mw[:, t], Mw holding the
                # group's weights u_i / sigma_i^2 at column k_i - tau_t (c: FR^2 and 1 / sigma_i^2)
                bounds = np.r_[st, ks.size]
                tid = np.arange(tq.size)[None, :]
                for q in range(st.size):
                    cols = ks[bounds[q]:bounds[q + 1], None] - tq[None, :] - ka
                    c_lo, c_hi = int(cols.min()), int(cols.max()) + 1
                    Mw = np.zeros((c_hi - c_lo, tq.size))
                    Mv = np.zeros((c_hi - c_lo, tq.size))
                    np.add.at(Mw, (cols - c_lo, tid), w_o[bounds[q]:bounds[q + 1], None])
                    np.add.at(Mv, (cols - c_lo, tid), v_o[bounds[q]:bounds[q + 1], None])
                    segs.append((c_lo, c_hi, Mw, Mv, int(gs[st[q]])))
            for r0, r1 in _row_chunks(starts, kb - ka + nb, kb - ka + 3 * ks.size):
                a, b = starts[r0], starts[r1]
                t1 = time.perf_counter()
                if by_row:
                    X = Y.rows_shifted(sh, pr[a:b] - r0, pu_c[a:b], pl[a:b], ps[a:b], r1 - r0, ka - p, ker[r0:r1])
                    FR = cp.c[0] * X[:, p:]
                    for lag in range(1, p + 1):
                        FR += cp.c[lag] * X[:, p - lag:X.shape[1] - lag]
                else:
                    FR = Y.rows_shifted(sh, pr[a:b] - r0, pu_c[a:b], pl[a:b], ps[a:b], r1 - r0, ka, ker[r0:r1])
                t2 = time.perf_counter()
                for c_lo, c_hi, Mw, Mv, g in segs:
                    F = FR[:, c_lo:c_hi]
                    B[r0:r1, :, g, 0] += F @ Mw
                    C[r0:r1, :, g, 0] += (F * F) @ Mv
                if not segs:
                    for t, tau in enumerate(tq):
                        Vs = [FR[:, ks - tau - lag - ka] for lag in L0]
                        for j, V in enumerate(Vs):
                            B[r0:r1, t, gs[st], j] += np.add.reduceat(V * w_o, st, axis=1)
                        for q, (j, k) in enumerate(prs):
                            C[r0:r1, t, gs[st], q] += np.add.reduceat(Vs[j] * Vs[k] * v_o, st, axis=1)
                tm["synth"] += t2 - t1
                tm["bc"] += time.perf_counter() - t2
            added = True

        # ---- start-up rows of fresh runs: V_i(tau) = sum_l coef_il x[lag_il - tau], x the raw synthetic
        m_sp = np.maximum(np.searchsorted(times, cp.sp_avail, side="left"), c0 - 1)
        use = ((m_sp < T) & (cp.sp_lags.max(axis=1) + tmax >= lo_s) & (cp.sp_lags.min(axis=1) - tmax - lmax < x_end)
               if cp.sp_lags.size else np.zeros(0, bool))
        if use.any():
            lg, cf = cp.sp_lags[use], cp.sp_coef[use]
            w_s, v_s = cp.sp_w[use], cp.sp_v[use]
            gi = np.searchsorted(groups, m_sp[use])
            ka, kb = int(lg.min()) - tmax - lmax, int(lg.max()) + tmax + 1
            if kb > R.hi:
                _zero_tail(U, cp.p, kb, R, ch)
            used = np.unique(pu)
            pu_c = np.searchsorted(used, pu)
            sh = Y.Shifter(U[used, :max(0, kb - lo_s)], lo_s, kb - ka + nb - 1, kb, ka - (nb - 1),
                           int(pl.min(initial=0)), int(pl.max(initial=0)))
            for r0, r1 in _row_chunks(starts, kb - ka + nb, (kb - ka) + 3 * lg.size):
                a, b = starts[r0], starts[r1]
                t1 = time.perf_counter()
                X = Y.rows_shifted(sh, pr[a:b] - r0, pu_c[a:b], pl[a:b], ps[a:b], r1 - r0, ka, ker[r0:r1])
                tm["synth"] += time.perf_counter() - t1
                for t, tau in enumerate(tq):
                    Vs = [np.einsum("nil,il->ni", X[:, lg - tau - lag - ka], cf) for lag in L0]
                    for j, V in enumerate(Vs):
                        np.add.at(B[r0:r1, t, :, j].T, gi, (V * w_s).T)
                    for q, (j, k) in enumerate(prs):
                        np.add.at(C[r0:r1, t, :, q].T, gi, (Vs[j] * Vs[k] * v_s).T)
            added = True
        return added

    def _clip_bounds(self, cps: list, pairs: dict, n: int, times: np.ndarray, c0: int, groups: np.ndarray,
                     tq: np.ndarray, tm: dict) -> tuple | None:
        """Option B (b2): the interval of A that reproduces the station group's clipped samples, per row, shift and
        time group: (lo, hi, bad) [n, len(tq), len(groups)], cumulative over the groups like b and c, in units of
        the event amplitude (A's interval at event-grid amplitude exp(a) is (lo, hi] times exp(-a), as
        ``clip_thresholds``). Over the samples released by each group, with x the row's raw synthetic at the
        sample less the shift (``synth.rows_shifted``, the generator's own sums):
        lo = max over the clipped samples of num / |x| (num = L - mu for a positive sample, L + mu for a negative),
        hi = min over the unclipped ones (the samples that stayed on scale bound A from above: every channel with a
        full scale counts, clipped or not), and bad where a clipped sample's x is 0 or of the other sign (the row
        cannot clip it). Across the group's channels lo is the largest, hi the smallest. None when no channel of
        the group has a full scale. The unclipped samples' extremes come from range-extreme tables of x over runs of
        consecutive samples in one time group, so the cost is that of the synthetic times log of its length, not
        times the number of shifts."""
        cps = [cp for cp in cps if cp.clip is not None]
        if not cps:
            return None
        t1 = time.perf_counter()
        T, G, nt = times.size, groups.size, tq.size
        lo = np.zeros((n, nt, G))
        hi = np.full((n, nt, G), np.inf)
        bad = np.zeros((n, nt, G), bool)
        tmin, tmax = int(tq.min()), int(tq.max())
        for cp in cps:
            ch, cl = cp.ch, cp.clip
            R = self.responses[ch.store]
            pr, pu, pl, ps, ker, starts = pairs[ch.store]
            nb = ker.shape[1]
            lo_s = int(R.lo[ch.s])
            x_end = R.hi + int(pl.max(initial=0)) + nb
            mu_ = np.maximum(np.searchsorted(times, cp.un_avail, side="left"), c0 - 1)
            ku = (mu_ < T) & (cp.un_k >= lo_s + tmin) & (cp.un_k < x_end + tmax)
            uk, ug = cp.un_k[ku], np.searchsorted(groups, mu_[ku])
            mc = np.maximum(np.searchsorted(times, cp.cl_avail, side="left"), c0 - 1)
            kc = mc < T
            ck, cg, cpos = cp.cl_k[kc], np.searchsorted(groups, mc[kc]), cp.cl_pos[kc]
            if uk.size == 0 and ck.size == 0:
                continue
            kall = np.concatenate([uk, ck])
            ka, kb = int(kall.min()) - tmax, int(kall.max()) - tmin + 1
            U = R.data[ch.s][:, ch.c, :]
            if kb > R.hi:
                _zero_tail(U, cp.p, kb, R, ch)
            used = np.unique(pu)
            pu_c = np.searchsorted(used, pu)
            sh = Y.Shifter(U[used, :max(0, kb - lo_s)], lo_s, kb - ka + nb - 1, kb, ka - (nb - 1),
                           int(pl.min(initial=0)), int(pl.max(initial=0)))
            # the unclipped samples as runs of consecutive indices in one time group
            if uk.size:
                brk = np.flatnonzero((np.diff(uk) != 1) | (np.diff(ug) != 0)) + 1
                p0 = np.r_[0, brk]
                plen = np.diff(np.r_[p0, uk.size])
                pa = uk[p0][:, None] - tq[None, :] - ka                   # [P, nt] window starts in X
                pln = np.broadcast_to(plen[:, None], pa.shape)
                pg = ug[p0]
                gst = np.flatnonzero(np.r_[True, pg[1:] != pg[:-1]])     # pieces' group boundaries (pg sorted)
                gid = pg[gst]
            W = kb - ka
            nlev = max(1, math.floor(math.log2(max(W, 1))) + 1)
            per_row = W * (2 * nlev + 4) + (4 * pa.size if uk.size else 0) + 4 * nt * G + 3 * ck.size * nt
            for r0, r1 in _row_chunks(starts, kb - ka + nb, per_row):
                a, b = starts[r0], starts[r1]
                t2 = time.perf_counter()
                X = Y.rows_shifted(sh, pr[a:b] - r0, pu_c[a:b], pl[a:b], ps[a:b], r1 - r0, ka, ker[r0:r1])
                tm["synth"] += time.perf_counter() - t2
                if uk.size:
                    tmx = _sparse_tables(X, np.maximum)
                    mx = _range_query(tmx, pa, pln, np.maximum)            # [rows, P, nt]
                    del tmx
                    tmn = _sparse_tables(X, np.minimum)
                    mn = _range_query(tmn, pa, pln, np.minimum)
                    del tmn
                    gp = np.zeros((r1 - r0, nt, G))
                    gn = np.zeros((r1 - r0, nt, G))
                    gp[:, :, gid] = np.maximum.reduceat(np.maximum(mx, 0.0), gst, axis=1).transpose(0, 2, 1)
                    gn[:, :, gid] = np.maximum.reduceat(np.maximum(-mn, 0.0), gst, axis=1).transpose(0, 2, 1)
                    np.maximum.accumulate(gp, axis=2, out=gp)
                    np.maximum.accumulate(gn, axis=2, out=gn)
                    with np.errstate(divide="ignore"):
                        h = np.minimum(cl.num_pos / gp, cl.num_neg / gn)  # inf where nothing of that sign
                    np.minimum(hi[r0:r1], h, out=hi[r0:r1])
                if ck.size:
                    V = X[:, ck[:, None] - tq[None, :] - ka]                # [rows, nc, nt]
                    val = np.where(cpos[None, :, None], V, -V)
                    bk = ~(val > 0.0)
                    num = np.where(cpos, cl.num_pos, cl.num_neg)[None, :, None]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lk = np.where(bk, 0.0, num / np.where(bk, 1.0, val))
                    o = np.argsort(cg, kind="stable")
                    cgo = cg[o]
                    cst = np.flatnonzero(np.r_[True, cgo[1:] != cgo[:-1]])
                    gl = np.zeros((r1 - r0, nt, G))
                    gb = np.zeros((r1 - r0, nt, G), bool)
                    gl[:, :, cgo[cst]] = np.maximum.reduceat(lk[:, o], cst, axis=1).transpose(0, 2, 1)
                    gb[:, :, cgo[cst]] = np.logical_or.reduceat(bk[:, o], cst, axis=1).transpose(0, 2, 1)
                    np.maximum.accumulate(gl, axis=2, out=gl)
                    np.logical_or.accumulate(gb, axis=2, out=gb)
                    np.maximum(lo[r0:r1], gl, out=lo[r0:r1])
                    bad[r0:r1] |= gb
        tm["clip"] = tm.get("clip", 0.0) + time.perf_counter() - t1
        return lo, hi, bad

    def _group_ms(self, cps: list, times: np.ndarray, c0: int) -> np.ndarray:
        """The time indices at which the group's terms change: its innovations' and (option B) its clipped and
        unclipped samples' release, each the first of ``times`` at or after it (c0 - 1 for anything before c0)."""
        T = times.size
        ms = []
        for cp in cps:
            avs = [cp.reg_avail, cp.sp_avail]
            if cp.clip is not None:
                avs += [cp.cl_avail, cp.un_avail]
            for av in avs:
                m = np.searchsorted(times, av, side="left")
                ms.append(np.maximum(m[m < T], c0 - 1))
        return np.concatenate(ms) if ms else np.zeros(0, np.int64)

    # ---------------------------------------------------------------- rows x times

    def loglik(self, rows, times, c0: int = 0, grid: bool = False):
        """L [len(rows), len(times) - c0]: each row's seismic log likelihood (up to a row-free constant) of every
        sample released by times[c0], ..., times[-1] (s from the origin; increasing). ``rows``: positions in the
        catalogue. With the event error on (``event``): the log likelihood summed over its grids with their prior
        weights, exactly; ``grid=True`` then also returns Lg [rows, times, n_a, n_tau_e], the log likelihood at
        every grid point (unweighted)."""
        if self.event is not None and self.event.on:
            return self._loglik_event(rows, times, c0, grid)
        if grid:
            raise ValueError("loglik(grid=True) needs the event error")
        t_start = time.perf_counter()
        rows = np.asarray(rows, np.int64)
        times = np.asarray(times, np.float64)
        T = times.size
        n = rows.size
        if n > SHAPE_ROW_BLOCK and any(me.shape_on for me in self._merr.values()):
            parts, st_all = [], []
            for i in range(0, n, SHAPE_ROW_BLOCK):            # rows are independent: bound the products' memory
                parts.append(self.loglik(rows[i:i + SHAPE_ROW_BLOCK], times, c0))
                st_all.append(self.stats)
            self.stats = {"rows": int(n), "times": int(T - c0),
                          "stations_with_signal": max(x["stations_with_signal"] for x in st_all),
                          "s": round(time.perf_counter() - t_start, 3),
                          **{k: round(sum(x[k] for x in st_all), 3) for k in ("filter", "synth", "bc", "logz")}}
            return np.concatenate(parts)
        out = np.zeros((n, T - c0))
        tm = {"filter": 0.0, "synth": 0.0, "bc": 0.0, "logz": 0.0}
        if n == 0:
            self.stats = {"rows": 0, "times": int(T - c0), "stations_with_signal": 0, "s": 0.0, **tm}
            return out
        pairs = {key: self._pairs(rows, R) for key, R in self.responses.items()}
        nst = 0
        for grp in sorted(self._stations):
            cps = [self._prep[i] for i in self._stations[grp]]
            taus_s, lp = self._tau[grp[1]]
            ms = self._group_ms(cps, times, c0)
            if ms.size == 0:
                continue
            groups = np.unique(ms)
            K1 = int(self._lags[grp[1]].size)
            B = np.zeros((n, taus_s.size, groups.size, K1))
            C = np.zeros((n, taus_s.size, groups.size, K1 * (K1 + 1) // 2))
            any_sig = False
            for cp in cps:
                R = self.responses[cp.ch.store]
                any_sig |= self._channel_bc(cp, R, pairs[cp.ch.store], n, times, c0, groups, B, C, tm)
            cb = _nontrivial(self._clip_bounds(cps, pairs, n, times, c0, groups,
                                               self._taus(grp[1], self.responses[grp[1]].dt), tm))
            if not any_sig and cb is None:
                continue
            nst += 1
            t1 = time.perf_counter()
            np.cumsum(B, axis=2, out=B)
            np.cumsum(C, axis=2, out=C)
            Z = np.zeros(B.shape[:3])
            on = C[..., 0] > 0.0
            me = self._merr[grp[1]]
            if cb is not None:
                if K1 != 1:
                    raise ValueError("clipped records and the shape term are not built together")
                lo, hi, bad = cb
                on |= (lo > 0.0) | np.isfinite(hi) | bad
                Z[on] = me.amp_integral(B[..., 0][on], C[..., 0][on], lo[on], hi[on])   # exp(-0) = 1: no event error
                Z[bad] = -np.inf
            elif K1 == 1:
                Z[on] = me.amp_integral(B[..., 0][on], C[..., 0][on])
            else:
                Z[on] = _shape_integral(B[on], C[on], me.amp_integral, me.shape_sigma)
            Ls = np.logaddexp.reduce(Z + lp[None, :, None], axis=1) if lp.size > 1 else Z[:, 0, :]
            gi = np.searchsorted(groups, np.arange(c0, T), side="right") - 1    # last group at or before each time
            has = gi >= 0
            out[:, has] += Ls[:, gi[has]]
            tm["logz"] += time.perf_counter() - t1
        self.stats = {"rows": int(n), "times": int(T - c0), "stations_with_signal": nst,
                      "s": round(time.perf_counter() - t_start, 3), **{k: round(v, 3) for k, v in tm.items()}}
        return out

    def clip_intervals(self, rows, times, c0: int = 0) -> dict:
        """Option B (b2), for checks: {(station, store): (shifts, lo, hi, bad)} for every station group with a full
        scale. ``shifts``: the lattice of the shift in samples (tau's, or tau + tau_e's with the event error, as
        ``loglik`` sums them); lo, hi [len(rows), len(shifts), len(times) - c0]: A's interval (lo, hi] from the
        samples released by each time, in units of the event amplitude (at exp(a) it is (lo, hi] times exp(-a), as
        ``clip_thresholds``); bad where the row cannot clip a sample that was clipped. The numbers ``loglik``
        integrates over (``_clip_bounds``)."""
        rows = np.asarray(rows, np.int64)
        times = np.asarray(times, np.float64)
        T, n = times.size, rows.size
        pairs = {key: self._pairs(rows, R) for key, R in self.responses.items()}
        ev = self.event is not None and self.event.on
        out = {}
        for grp in sorted(self._stations):
            cps = [self._prep[i] for i in self._stations[grp]]
            if all(cp.clip is None for cp in cps):
                continue
            R = self.responses[grp[1]]
            ts = self._taus(grp[1], R.dt)
            if ev:
                te = self.event.grids()[2]
                ts = np.unique((ts[:, None] + np.rint(te / R.dt).astype(np.int64)[None, :]).ravel())
            lo = np.zeros((n, ts.size, T - c0))
            hi = np.full((n, ts.size, T - c0), np.inf)
            bad = np.zeros((n, ts.size, T - c0), bool)
            ms = self._group_ms(cps, times, c0)
            if n and ms.size:
                groups = np.unique(ms)
                cb = self._clip_bounds(cps, pairs, n, times, c0, groups, ts, {"synth": 0.0})
                gi = np.searchsorted(groups, np.arange(c0, T), side="right") - 1
                has = np.flatnonzero(gi >= 0)
                if cb is not None and has.size:
                    lo[:, :, has], hi[:, :, has], bad[:, :, has] = (v[:, :, gi[has]] for v in cb)
            out[grp] = (ts, lo, hi, bad)
        return out

    def _loglik_event(self, rows, times, c0: int, grid: bool):
        """``loglik`` with the event error (C5 B). For one station group, b and c are computed once over the lattice
        of the sums tau + tau_e (samples); for each grid amplitude exp(a) the station's integral is that of
        (exp(a) b, exp(2a) c), and for each tau_e the station's term is log sum_tau P(tau) Z(tau + tau_e): exp of Z
        less its maximum over the lattice times the matrix W[k, j] = P(tau = lattice_k - tau_e_j), its log plus the
        maximum, and where that sum falls below EVENT_EXACT_BELOW (underflow) the same sum by log-sum-exp. The
        station terms add per grid point; the grid sums last."""
        t_start = time.perf_counter()
        rows = np.asarray(rows, np.int64)
        times = np.asarray(times, np.float64)
        T = times.size
        n = rows.size
        ae, lae, te, lte = self.event.grids()
        Lg = np.zeros((n, T - c0, ae.size, te.size))
        tm = {"filter": 0.0, "synth": 0.0, "bc": 0.0, "logz": 0.0}
        nst = 0
        if n:
            pairs = {key: self._pairs(rows, R) for key, R in self.responses.items()}
            lat = {}
            for key, R in self.responses.items():
                ts = self._taus(key, R.dt)
                tes = np.rint(te / R.dt).astype(np.int64)
                ext = np.unique((ts[:, None] + tes[None, :]).ravel())
                W = np.zeros((ext.size, tes.size))
                lp = self._tau[key][1]
                for j, e in enumerate(tes):
                    W[np.searchsorted(ext, ts + e), j] = np.exp(lp)
                with np.errstate(divide="ignore"):
                    lat[key] = (ext, W, np.log(W))
            for grp in sorted(self._stations):
                cps = [self._prep[i] for i in self._stations[grp]]
                ms = self._group_ms(cps, times, c0)
                if ms.size == 0:
                    continue
                groups = np.unique(ms)
                ext, W, lW = lat[grp[1]]
                B = np.zeros((n, ext.size, groups.size, 1))
                C = np.zeros((n, ext.size, groups.size, 1))
                any_sig = False
                for cp in cps:
                    R = self.responses[cp.ch.store]
                    any_sig |= self._channel_bc(cp, R, pairs[cp.ch.store], n, times, c0, groups, B, C, tm, tq=ext)
                cb = _nontrivial(self._clip_bounds(cps, pairs, n, times, c0, groups, ext, tm))
                if not any_sig and cb is None:
                    continue
                nst += 1
                t1 = time.perf_counter()
                b = np.cumsum(B[..., 0], axis=2)
                c = np.cumsum(C[..., 0], axis=2)
                del B, C
                on = c > 0.0
                if cb is not None:
                    clo, chi, cbad = cb
                    on |= (clo > 0.0) | np.isfinite(chi) | cbad
                    clo, chi = clo[on], chi[on]
                bo, co = b[on], c[on]
                me = self._merr[grp[1]]
                gi = np.searchsorted(groups, np.arange(c0, T), side="right") - 1
                has = gi >= 0
                G = groups.size
                for ia, a in enumerate(ae):
                    Z = np.zeros(b.shape)
                    if cb is None:
                        Z[on] = me.amp_integral(math.exp(a) * bo, math.exp(2.0 * a) * co)
                    else:
                        ea = math.exp(-float(a))                 # A's interval at this amplitude (clip_thresholds)
                        Z[on] = me.amp_integral(math.exp(a) * bo, math.exp(2.0 * a) * co, clo * ea, chi * ea)
                        Z[cbad] = -np.inf
                    mx = Z.max(axis=1)                                           # [n, G]
                    mx[np.isneginf(mx)] = 0.0                    # every shift impossible: the sum below is 0
                    P = np.exp(Z - mx[:, None, :]).transpose(0, 2, 1).reshape(n * G, ext.size)
                    S = (P @ W).reshape(n, G, te.size)
                    with np.errstate(divide="ignore"):
                        Ls = np.log(S)
                    bad = ~(S >= EVENT_EXACT_BELOW)
                    if bad.any():
                        nn, gg, jj = np.nonzero(bad)
                        Ls[nn, gg, jj] = np.logaddexp.reduce(Z[nn, :, gg] - mx[nn, gg][:, None] + lW[:, jj].T,
                                                             axis=1)
                    Ls += mx[:, :, None]
                    Lg[:, has, ia, :] += Ls[:, gi[has], :]
                tm["logz"] += time.perf_counter() - t1
        L = np.logaddexp.reduce((Lg + lae[None, None, :, None] + lte[None, None, None, :]).reshape(n, T - c0, -1),
                                axis=2) if n else np.zeros((0, T - c0))
        self.stats = {"rows": int(n), "times": int(T - c0), "stations_with_signal": nst,
                      "s": round(time.perf_counter() - t_start, 3), **{k: round(v, 3) for k, v in tm.items()}}
        return (L, Lg) if grid else L


def version_info(term: SeismicTerm) -> dict:
    return {"lik": LIK_VERSION, "synth": Y.SYNTH_VERSION, "noise": N.NOISE_VERSION,
            "model_error": {k: me.to_json() for k, me in term._merr.items()},
            "event_error": term.event.to_json() if term.event is not None and term.event.on else None,
            "n_channels": len(term.channels), "n_stations": len({c.sid for c in term.channels}),
            "n_groups": len({(c.sid, c.store) for c in term.channels}),
            "clip": {"margin_div": CLIP_MARGIN_DIV, "n_channels_fs": sum(c.fs is not None for c in term.channels)},
            "stores": {k: {"dt": R.dt, "hi": R.hi, "n_patch": int(R.patches.size)} for k, R in term.responses.items()}}
