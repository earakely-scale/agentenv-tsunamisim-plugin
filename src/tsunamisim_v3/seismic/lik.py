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

numpy and scipy only; deterministic."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter
from scipy.special import log_ndtr

from . import noise as N
from . import synth as Y

LIK_VERSION = "seis-lik-2"           # 2: the model-error group is (station, band) (decision L4 B)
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
        return {"sigma_a": self.sigma_a, "sigma_tau_s": self.sigma_tau_s, "tau_max_s": self.tau_max_s}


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
           rng: np.random.Generator) -> np.ndarray:
    """The generator's record of one channel: the real samples before the origin (``y_pre``) as they are, then for
    sample k >= 0 after it noise (``noise.simulate``; NaN where ``present`` is False) plus A x[k - tau], x the
    row's synthetic on the store's lattice from the origin (x[k] at k dt; zero before 0)."""
    present = np.asarray(present, bool)
    n = present.size
    sig = np.zeros(n)
    k = np.arange(n) - int(tau_samples)
    ok = (k >= 0) & (k < x.size)
    if np.any(k[present] >= x.size):
        raise ValueError("record: samples past the synthetic's end")
    sig[ok] = x[k[ok]]
    post = N.simulate(model, y_pre, present, rng) + A * sig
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
        """Add one channel's b and c increments [n, n_tau, n_groups] into B and C by time group (``groups``: the
        station's sorted time indices, the first holding everything counted before c0). False if nothing added."""
        T = times.size
        ch = cp.ch
        tq = self._taus(ch.store, ch.dt)
        tmax = int(np.abs(tq).max())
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
            ka, kb = int(k_r.min()) - tmax, int(k_r.max()) + tmax + 1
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
                    V = FR[:, ks - tau - ka]
                    B[r0:r1, t, gs[st]] += np.add.reduceat(V * w_o, st, axis=1)
                    C[r0:r1, t, gs[st]] += np.add.reduceat(V * V * v_o, st, axis=1)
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
            ka, kb = int(lg.min()) - tmax, int(lg.max()) + tmax + 1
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
                    V = np.einsum("nil,il->ni", X[:, lg - tau - ka], cf)
                    np.add.at(B[r0:r1, t, :].T, gi, (V * w_s).T)
                    np.add.at(C[r0:r1, t, :].T, gi, (V * V * v_s).T)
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
            B = np.zeros((n, taus_s.size, groups.size))
            C = np.zeros_like(B)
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
            Z = np.zeros_like(B)
            on = C > 0.0
            Z[on] = log_amp_integral(B[on], C[on], self._merr[grp[1]].sigma_a)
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
