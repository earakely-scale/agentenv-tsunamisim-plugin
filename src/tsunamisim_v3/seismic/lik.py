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
sample of every channel enters.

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
from scipy.special import log_ndtr

from . import noise as N
from . import synth as Y

LIK_VERSION = "seis-lik-3"           # 2: the model-error group is (station, band) (decision L4 B); 3: shape term
SHAPE_ROW_BLOCK = 2000            # rows per block when the shape term is on (its products are (K+1)(K+4)/2 per tau)
CHUNK_BYTES = 64 << 20            # rows per chunk so that one [rows, samples] float64 block stays under this


# ============================================================================ model error


@dataclass(frozen=True)
class ModelError:
    """The model-error term the generator draws per station and band (decision L4 B): amplitude
    A ~ N(1, sigma_a^2) truncated to A > 0 (sigma_a = 0: A = 1) and timing tau in whole seconds with
    P(tau) ~ exp(-tau^2 / (2 sigma_tau_s^2)), |tau| <= tau_max_s (sigma_tau_s = 0 or tau_max_s = 0: tau = 0)."""
    sigma_a: float = 0.0
    sigma_tau_s: float = 0.0
    tau_max_s: int = 0
    shape_sigma: float = 0.0          # g: the shape filter's taps' sd (decision L9 C prototype; 0: off)
    shape_lags_s: tuple = ()          # the taps' delays, whole seconds > 0

    @property
    def shape_on(self) -> bool:
        return self.shape_sigma > 0.0 and len(self.shape_lags_s) > 0

    def draw_shape(self, rng: np.random.Generator) -> list[tuple[float, int]]:
        """[(g_k, delay_k in seconds)] for one station and band ([] when the shape term is off; no draw then)."""
        if not self.shape_on:
            return []
        g = self.shape_sigma * rng.standard_normal(len(self.shape_lags_s))
        return [(float(a), int(lag)) for a, lag in zip(g, self.shape_lags_s)]

    def taus(self) -> tuple[np.ndarray, np.ndarray]:
        """(tau in seconds [n], log P(tau) [n])."""
        if self.sigma_tau_s <= 0.0 or self.tau_max_s <= 0:
            return np.zeros(1, np.int64), np.zeros(1)
        t = np.arange(-int(self.tau_max_s), int(self.tau_max_s) + 1)
        lw = -0.5 * (t / self.sigma_tau_s) ** 2
        return t.astype(np.int64), lw - np.logaddexp.reduce(lw)

    def draw(self, rng: np.random.Generator) -> tuple[float, int]:
        """(A, tau in seconds) for one station and band."""
        a = 1.0
        if self.sigma_a > 0.0:
            while True:
                a = 1.0 + self.sigma_a * float(rng.standard_normal())
                if a > 0.0:
                    break
        t, lp = self.taus()
        tau = int(t[int(rng.choice(t.size, p=np.exp(lp)))]) if t.size > 1 else 0
        return a, tau

    def to_json(self) -> dict:
        out = {"sigma_a": self.sigma_a, "sigma_tau_s": self.sigma_tau_s, "tau_max_s": self.tau_max_s}
        if self.shape_on:
            out.update(shape_sigma=self.shape_sigma, shape_lags_s=list(self.shape_lags_s))
        return out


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


def _shape_integral(Bv: np.ndarray, Cv: np.ndarray, sigma_a: float, sigma_g: float) -> np.ndarray:
    """The station's log term with the shape filter (module docstring): Bv [m, K+1] the products with the data
    (main copy first), Cv [m, (K+1)(K+2)/2] the Gram matrix's upper triangle by rows. Woodbury through the
    Cholesky factor of M = I / g^2 + G_bb, so that c' is the Schur complement."""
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
    return log_amp_integral(b1, c1, sigma_a) + 0.5 * np.einsum("mk,mk->m", wy, wy) - 0.5 * logdet


# ============================================================================ channels


@dataclass
class Channel:
    """One channel's record as the agent sees it.

    Sample i is at t0 + i dt seconds from the origin (t0 <= 0 a whole number of samples: the record starts before
    the origin); ``y`` NaN where the channel has no sample; ``release`` the time (s from the origin) sample i is
    released to the agent (inf: never); ``model`` the AR noise model (``noise.fit_ar`` on the samples before the
    origin). ``sid`` is the station; its channels on one ``store`` (one band) share A and tau, the model-error group
    (decision L4 B); ``store`` the key of its ``synth.Responses`` in the term, ``s`` and ``c`` the station's and
    component's index there."""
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

    @property
    def k0(self) -> int:
        """The origin's sample index."""
        return round(-self.t0 / self.dt)


def record(x: np.ndarray, A: float, tau_samples: int, model: dict, y_pre: np.ndarray, present: np.ndarray,
           rng: np.random.Generator, shape: list | tuple = ()) -> np.ndarray:
    """The generator's record of one channel: the real samples before the origin (``y_pre``) as they are, then for
    sample k >= 0 after it noise (``noise.simulate``; NaN where ``present`` is False) plus A x[k - tau], x the
    row's synthetic on the store's lattice from the origin (x[k] at k dt; zero before 0), plus the shape filter's
    sum_k g_k x[k - tau - l_k] (``shape``: [(g_k, l_k in samples)], ``ModelError.draw_shape``)."""
    present = np.asarray(present, bool)
    n = present.size
    if np.any((np.arange(n) - int(tau_samples))[present] >= x.size):
        raise ValueError("record: samples past the synthetic's end")

    def delayed(q: int) -> np.ndarray:
        out = np.zeros(n)
        k = np.arange(n) - int(q)
        ok = (k >= 0) & (k < x.size)
        out[ok] = x[k[ok]]
        return out

    sig = A * delayed(tau_samples)
    for g, lag in shape:
        if int(lag) <= 0:
            raise ValueError("record: shape delays must be positive")
        sig += g * delayed(int(tau_samples) + int(lag))
    post = N.simulate(model, y_pre, present, rng) + sig
    return np.concatenate([np.asarray(y_pre, np.float64), post])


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

    @staticmethod
    def _prepare(ch: Channel, R: Y.Responses) -> _ChanPrep:
        if abs(ch.dt - R.dt) > 1e-12 or abs(ch.t0 / ch.dt - round(ch.t0 / ch.dt)) > 1e-9:
            raise ValueError(f"{ch.sid}.{ch.comp}: not on store {ch.store}'s lattice")
        fin = np.isfinite(np.asarray(ch.y, np.float64))
        if np.any(np.diff(np.asarray(ch.release, np.float64)[fin]) < 0):
            raise ValueError(f"{ch.sid}.{ch.comp}: samples must be released in time order")
        inn = N.innovations(ch.y, ch.model, ch.k0, ch.release)
        off = -ch.k0                                          # store-lattice index = channel index + off
        reg = inn["regular"]
        s2 = inn["sigma"] ** 2
        return _ChanPrep(ch=ch, reg_k=inn["k"][reg] + off, reg_w=inn["u"][reg] / s2[reg], reg_v=1.0 / s2[reg],
                         reg_avail=inn["avail"][reg], sp_lags=inn["lags"][~reg] + off, sp_coef=inn["coef"][~reg],
                         sp_w=inn["u"][~reg] / s2[~reg], sp_v=1.0 / s2[~reg], sp_avail=inn["avail"][~reg],
                         c=inn["c"], p=int(inn["p"]))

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
                    groups: np.ndarray, B: np.ndarray, C: np.ndarray, tm: dict) -> bool:
        """Add one channel's products by time group (``groups``: the station's sorted time indices, the first
        holding everything counted before c0) into B [n, n_tau, n_groups, K+1] (b of the main copy and of each
        shape delay) and C [n, n_tau, n_groups, (K+1)(K+2)/2] (their Gram matrix, upper triangle by rows; K = 0
        without the shape term: b and c). False if nothing added."""
        T = times.size
        ch = cp.ch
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

        # ---- AR rows: V_i(tau) = FR[k_i - tau]
        m_reg = np.maximum(np.searchsorted(times, cp.reg_avail, side="left"), c0 - 1)
        use = (m_reg < T) & (cp.reg_k + tmax >= lo_s)
        if use.any():
            k_r = cp.reg_k[use]
            ka, kb = int(k_r.min()) - tmax - lmax, int(k_r.max()) + tmax + 1
            if kb > R.hi:
                raise ValueError(f"{ch.sid}.{ch.comp}: samples up to {kb} past the responses' end {R.hi}")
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
        use = (m_sp < T) & (cp.sp_lags.max(axis=1) + tmax >= lo_s) if cp.sp_lags.size else np.zeros(0, bool)
        if use.any():
            lg, cf = cp.sp_lags[use], cp.sp_coef[use]
            w_s, v_s = cp.sp_w[use], cp.sp_v[use]
            gi = np.searchsorted(groups, m_sp[use])
            ka, kb = int(lg.min()) - tmax - lmax, int(lg.max()) + tmax + 1
            if kb > R.hi:
                raise ValueError(f"{ch.sid}.{ch.comp}: samples up to {kb} past the responses' end {R.hi}")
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

    # ---------------------------------------------------------------- rows x times

    def loglik(self, rows, times, c0: int = 0) -> np.ndarray:
        """L [len(rows), len(times) - c0]: each row's seismic log likelihood (up to a row-free constant) of every
        sample released by times[c0], ..., times[-1] (s from the origin; increasing). ``rows``: positions in the
        catalogue."""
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
            ms = []
            for cp in cps:
                for av in (cp.reg_avail, cp.sp_avail):
                    m = np.searchsorted(times, av, side="left")
                    ms.append(np.maximum(m[m < T], c0 - 1))
            ms = np.concatenate(ms)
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
            if not any_sig:
                continue
            nst += 1
            t1 = time.perf_counter()
            np.cumsum(B, axis=2, out=B)
            np.cumsum(C, axis=2, out=C)
            Z = np.zeros(B.shape[:3])
            on = C[..., 0] > 0.0
            me = self._merr[grp[1]]
            if K1 == 1:
                Z[on] = log_amp_integral(B[..., 0][on], C[..., 0][on], me.sigma_a)
            else:
                Z[on] = _shape_integral(B[on], C[on], me.sigma_a, me.shape_sigma)
            Ls = np.logaddexp.reduce(Z + lp[None, :, None], axis=1) if lp.size > 1 else Z[:, 0, :]
            gi = np.searchsorted(groups, np.arange(c0, T), side="right") - 1    # last group at or before each time
            has = gi >= 0
            out[:, has] += Ls[:, gi[has]]
            tm["logz"] += time.perf_counter() - t1
        self.stats = {"rows": int(n), "times": int(T - c0), "stations_with_signal": nst,
                      "s": round(time.perf_counter() - t_start, 3), **{k: round(v, 3) for k, v in tm.items()}}
        return out


def version_info(term: SeismicTerm) -> dict:
    return {"lik": LIK_VERSION, "synth": Y.SYNTH_VERSION, "noise": N.NOISE_VERSION, "model_error": {k: me.to_json() for k, me in term._merr.items()},
            "n_channels": len(term.channels), "n_stations": len({c.sid for c in term.channels}),
            "n_groups": len({(c.sid, c.store) for c in term.channels}),
            "stores": {k: {"dt": R.dt, "hi": R.hi, "n_patch": int(R.patches.size)} for k, R in term.responses.items()}}
