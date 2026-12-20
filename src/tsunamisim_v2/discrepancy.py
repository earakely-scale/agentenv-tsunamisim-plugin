"""Station discrepancy of the synthetic world (decision 15, continued; docs/v2/oracle.md, "Station discrepancy").

The synthetic stations are made with the oracle's own forward model. Without a discrepancy, once waves arrive the
waveforms pin the slip (the inverse crime): real forecasts with good sources still miss DART first-wave peaks by
about 20% (M1a, cleaned records). This module adds a propagation/model error at every station (DARTs, gauges and
zone points). The generator draws it; the oracle integrates it exactly.

The model, per station, given its unperturbed series x(k) on the store's 1-min lattice (k = minutes after the origin;
x(k) = 0 before the origin and x(K-1) past the end):

- an arrival-time shift tau (whole minutes): a Gaussian on the integers, mean mu_tau, sd hypot(s_tau, r_tau T),
  cut at +-min(tau_cap, ceil(3 sd)) around round(mu_tau), where T (min) is x's arrival (first |x| >= ARRIVAL_FRAC
  max|x|);
- a slowly varying amplitude and timing error over blocks of BLOCK_MIN minutes (absolute, from the origin): block j
  has an amplitude coefficient c_j and a timing coefficient e_j (minutes); a sample k in block j with
  p = k - BLOCK_MIN j < RAMP_MIN mixes blocks j-1 and j linearly (weights 1 - p / RAMP_MIN and p / RAMP_MIN),
  otherwise it takes block j alone;
- the perturbed series is x'(k) = mu_a x_tau(k) + c(k) x_tau(k) + e(k) xd_tau(k), with x_tau(k) = x(k - tau),
  xd the central difference (x_tau(k + 1) - x_tau(k - 1)) / 2, and c(k), e(k) the block mixtures above. To first
  order this is (mu_a + c) x(k - tau - e): an amplitude error and a time warp that drift over the wave train
  (mu_a = 1 at DARTs; at gauges it keeps the world's mean energy where M1a's site factors put it);
- c_j = sig_c(t'_j) z_j and e_j = sig_e(t'_j) w_j, with z and w independent stationary AR(1) chains over the blocks
  (lag-1 correlation rho, unit variance) and t'_j = (j + 1/2) BLOCK_MIN - (T + tau) the block centre's time after
  the shifted arrival; sig(t') is c0 (e0) up to T1, c1 (e1) from T2, linear between;
- plus an additive waveform residual (v2-disc-2) a(k) = kappa(k - T - tau) env(k - tau) xi(k) for k >= 0: env is
  the local rms of x (centred, 2 ENV_HALF + 1 minutes), xi a stationary unit AR(1) process over the lattice minutes
  with e-fold xi_efold (lag-1 correlation exp(-1 / xi_efold)), and kappa(t') the same profile as sig (kappa0 up to
  T1, kappa1 from T2). It carries the waveform-shape error the two block terms cannot: M1a's residual is mostly
  shape, with a correlation time of a few minutes, so a station carries a few independent pieces of information
  per wave.

The discrepancy is linear-Gaussian in (c, e, xi) given tau, so the oracle integrates it exactly: a Kalman filter over
the station's whitened innovations, with the coefficients of the open blocks and xi at the minutes the coming
innovations need as the state, for every (scenario, tau), then a sum over tau (``station_loglik``). Gauges add the
discrepancy before the site factor f_g exp(eps).

numpy only. Parameters: data/v2/discrepancy/discrepancy.json (scripts/v2_discrepancy.py, from the M1a residuals).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERSION = "v2-disc-2"
BLOCK_MIN = 15
RAMP_MIN = 5
ARRIVAL_FRAC = 0.05
ENV_HALF = 7                  # the residual's envelope: rms of x over k - ENV_HALF .. k + ENV_HALF
CLASSES = ("dart", "gauge")
PARAMS_PATH = Path(__file__).resolve().parents[2] / "data" / "v2" / "discrepancy" / "discrepancy.json"
PARAM_KEYS = ("mu_tau", "s_tau", "r_tau", "tau_cap", "mu_a", "c0", "c1", "e0", "e1", "t1", "t2", "rho", "kappa0",
              "kappa1", "xi_efold")


@dataclass(frozen=True)
class ClassParams:
    mu_tau: float = 0.0       # mean shift (min)
    s_tau: float = 0.0        # shift sd, constant part (min)
    r_tau: float = 0.0        # shift sd per minute of travel time
    tau_cap: int = 12         # |tau - round(mu_tau)| <= tau_cap
    mu_a: float = 1.0         # mean amplitude factor
    c0: float = 0.0           # amplitude-coefficient sd on the first wave
    c1: float = 0.0           # ... from t2 after the arrival
    e0: float = 0.0           # timing-coefficient sd (min) on the first wave
    e1: float = 0.0
    t1: float = 35.0          # profile ramp (min after the shifted arrival)
    t2: float = 70.0
    rho: float = 0.0          # block-to-block correlation
    kappa0: float = 0.0       # additive residual: sd relative to the local rms on the first wave
    kappa1: float = 0.0       # ... from t2 after the arrival
    xi_efold: float = 2.0     # the residual's correlation time (min)

    def on(self) -> bool:
        return max(self.r_tau, self.s_tau, abs(self.mu_tau), abs(self.mu_a - 1.0), self.c0, self.c1, self.e0,
                   self.e1, self.kappa0, self.kappa1) > 0.0

    def residual_on(self) -> bool:
        return max(self.kappa0, self.kappa1) > 0.0

    @property
    def xi_phi(self) -> float:
        return math.exp(-1.0 / self.xi_efold) if self.xi_efold > 0.0 else 0.0

    def to_json(self) -> dict:
        return {k: getattr(self, k) for k in PARAM_KEYS}


OFF = ClassParams()


def load_params(path: str | Path | None = None) -> dict:
    """{"version", "dart": ClassParams, "gauge": ClassParams, "doc": the file} from the calibration file."""
    doc = json.loads(Path(path or PARAMS_PATH).read_text())
    if doc["block_min"] != BLOCK_MIN or doc["ramp_min"] != RAMP_MIN or doc["arrival_frac"] != ARRIVAL_FRAC:
        raise ValueError("discrepancy file was made for another block layout")
    if doc.get("env_half", ENV_HALF) != ENV_HALF:
        raise ValueError("discrepancy file was made for another residual envelope")
    out = {"version": doc["version"], "doc": doc}
    for c in CLASSES:
        out[c] = ClassParams(**{k: (int(v) if k == "tau_cap" else float(v)) for k, v in doc["params"][c].items()})
    return out


def off_params() -> dict:
    return {"version": VERSION, "dart": OFF, "gauge": OFF, "doc": None}


def params_on(dp: dict | None) -> bool:
    return bool(dp) and any(dp[c].on() for c in CLASSES)


# ---------------------------------------------------------------- the model's pieces

def arrival_index(x: np.ndarray) -> np.ndarray:
    """T per row of x [..., K] (minutes after the origin): the first k with |x| >= ARRIVAL_FRAC max|x|; K for an
    all-zero row."""
    a = np.abs(np.asarray(x, np.float64))
    mx = a.max(axis=-1, keepdims=True)
    hit = (a >= ARRIVAL_FRAC * mx) & (mx > 0.0)
    k = np.argmax(hit, axis=-1)
    return np.where(hit.any(axis=-1), k, a.shape[-1]).astype(np.int64)


def tau_support(p: ClassParams, T_max: float) -> np.ndarray:
    """The integer shifts any row with arrival <= T_max can take."""
    sd = math.hypot(p.s_tau, p.r_tau * max(float(T_max), 0.0))
    n = min(p.tau_cap, math.ceil(3.0 * sd)) if sd > 0.0 else 0
    m = round(p.mu_tau)
    return np.arange(m - n, m + n + 1, dtype=np.int64)


def tau_logpmf(p: ClassParams, T: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """log P(tau | T) [n_rows, n_taus] (-inf off a row's support)."""
    T = np.asarray(T, np.float64)[:, None]
    taus = np.asarray(taus, np.int64)[None, :]
    sd = np.hypot(p.s_tau, p.r_tau * T)
    n = np.minimum(p.tau_cap, np.ceil(3.0 * sd))
    m = round(p.mu_tau)
    ok = np.abs(taus - m) <= n
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(sd > 0.0, -0.5 * ((taus - p.mu_tau) / np.where(sd > 0.0, sd, 1.0)) ** 2,
                      np.where(taus == m, 0.0, -np.inf))
    lg = np.where(ok, lg, -np.inf)
    mx = lg.max(axis=1, keepdims=True)
    return lg - (mx + np.log(np.exp(lg - mx).sum(axis=1, keepdims=True)))


def profile(t_rel: np.ndarray, a0: float, a1: float, t1: float, t2: float) -> np.ndarray:
    f = np.clip((np.asarray(t_rel, np.float64) - t1) / max(t2 - t1, 1e-9), 0.0, 1.0)
    return a0 + (a1 - a0) * f


def block_sigmas(p: ClassParams, T: np.ndarray, tau: np.ndarray, blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sig_c, sig_e [..., n_blocks] for arrivals T and shifts tau broadcast together ([...])."""
    tr = (np.asarray(blocks, np.float64) + 0.5) * BLOCK_MIN - (np.asarray(T, np.float64) + tau)[..., None]
    return profile(tr, p.c0, p.c1, p.t1, p.t2), profile(tr, p.e0, p.e1, p.t1, p.t2)


def block_of(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For lattice minutes k: the block j and the weight on j (the rest, 1 - w, is on j - 1)."""
    k = np.asarray(k, np.int64)
    j = np.floor_divide(k, BLOCK_MIN)
    p = k - j * BLOCK_MIN
    return j, np.where(p < RAMP_MIN, p / RAMP_MIN, 1.0)


def extended(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """x [..., K] at integer minutes k (any shape): 0 before 0, x[K-1] past the end."""
    K = x.shape[-1]
    kc = np.clip(k, 0, K - 1)
    v = np.take(x, kc, axis=-1)
    return np.where(np.asarray(k) < 0, 0.0, v)


def shifted(x: np.ndarray, k: np.ndarray, tau: int) -> tuple[np.ndarray, np.ndarray]:
    """x_tau and xd_tau at minutes k."""
    k = np.asarray(k, np.int64)
    a = extended(x, k - tau)
    d = 0.5 * (extended(x, k + 1 - tau) - extended(x, k - 1 - tau))
    return a, d


def ar1_chain(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    z = np.empty(n)
    if n == 0:
        return z
    xi = rng.standard_normal(n)
    z[0] = xi[0]
    s = math.sqrt(max(1.0 - rho * rho, 0.0))
    for i in range(1, n):
        z[i] = rho * z[i - 1] + s * xi[i]
    return z


def draw(rng: np.random.Generator, x: np.ndarray, p: ClassParams) -> dict:
    """One station's discrepancy for its unperturbed series x [K]: {T, tau, j0, c, e} (c, e per block from j0)."""
    x = np.asarray(x, np.float64)
    K = x.size
    T = int(arrival_index(x))
    taus = tau_support(p, T)
    lp = tau_logpmf(p, np.array([T]), taus)[0]
    u = rng.random()
    tau = int(taus[min(int(np.searchsorted(np.cumsum(np.exp(lp)), u, side="right")), taus.size - 1)])
    j0 = -1
    nb = (K + 1) // BLOCK_MIN + 2 - j0
    blocks = np.arange(j0, j0 + nb)
    zc = ar1_chain(rng, nb, p.rho)
    ze = ar1_chain(rng, nb, p.rho)
    sc, se = block_sigmas(p, np.array(T), np.array(tau), blocks)
    d = {"T": T, "tau": tau, "j0": j0, "mu_a": p.mu_a, "c": (sc * zc).tolist(), "e": (se * ze).tolist()}
    if p.residual_on():
        d["residual"] = {"kappa0": p.kappa0, "kappa1": p.kappa1, "t1": p.t1, "t2": p.t2, "xi_efold": p.xi_efold,
                         "seed": int(rng.integers(0, 2 ** 62))}
    return d


def envelope_at(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """The residual's envelope: rms of x [..., K] (extended) over k - ENV_HALF .. k + ENV_HALF, at minutes k [n]."""
    k = np.asarray(k, np.int64)
    lo, hi = int(k.min()) - ENV_HALF, int(k.max()) + ENV_HALF
    xs = extended(x, np.arange(lo, hi + 1)) ** 2
    cs = np.concatenate([np.zeros(xs.shape[:-1] + (1,)), np.cumsum(xs, axis=-1)], axis=-1)
    j = k - lo - ENV_HALF                      # window k - ENV_HALF .. k + ENV_HALF = xs[j .. j + 2 ENV_HALF]
    return np.sqrt(np.maximum(np.take(cs, j + 2 * ENV_HALF + 1, axis=-1) - np.take(cs, j, axis=-1), 0.0)
                   / (2 * ENV_HALF + 1))


def xi_series(seed: int, n: int, phi: float) -> np.ndarray:
    """A stationary unit AR(1) series of length n (lag-1 correlation phi) from its seed."""
    from scipy.signal import lfilter

    e = np.random.Generator(np.random.PCG64(seed)).standard_normal(n)
    s = math.sqrt(max(1.0 - phi * phi, 0.0))
    if n == 0:
        return e
    e[1:] *= s
    return lfilter([1.0], [1.0, -phi], e)


def residual_series(x: np.ndarray, d: dict) -> np.ndarray:
    """a(k) = kappa(k - T - tau) env(k - tau) xi(k) on the lattice minutes 0..K-1 (zeros without a residual)."""
    x = np.asarray(x, np.float64)
    r = d.get("residual") if d else None
    if not r:
        return np.zeros(x.size)
    k = np.arange(x.size)
    tau = int(d["tau"])
    kap = profile(k - (float(d["T"]) + tau), r["kappa0"], r["kappa1"], r["t1"], r["t2"])
    phi = math.exp(-1.0 / r["xi_efold"]) if r["xi_efold"] > 0 else 0.0
    return kap * envelope_at(x, k - tau) * xi_series(int(r["seed"]), x.size, phi)


def apply(x: np.ndarray, d: dict | None) -> np.ndarray:
    """x' = x_tau + c x_tau + e xd_tau on the lattice minutes 0..K-1 (x itself when d is None)."""
    x = np.asarray(x, np.float64)
    if d is None:
        return x.copy()
    k = np.arange(x.size)
    a, xd = shifted(x, k, int(d["tau"]))
    j, w = block_of(k)
    c = np.asarray(d["c"], np.float64)
    e = np.asarray(d["e"], np.float64)
    i1 = j - int(d["j0"])
    cc = w * c[i1] + (1.0 - w) * c[i1 - 1]
    ee = w * e[i1] + (1.0 - w) * e[i1 - 1]
    return p_mu(d) * a + cc * a + ee * xd + residual_series(x, d)


def p_mu(d: dict) -> float:
    return float(d.get("mu_a", 1.0))


def apply_at(x: np.ndarray, d: dict | None, t: np.ndarray, origin: float, dt: float = 60.0) -> np.ndarray:
    """The perturbed series at times t (epoch s on the lattice; 0 before the origin)."""
    xp = apply(x, d)
    k = np.rint((np.asarray(t, np.float64) - origin) / dt).astype(np.int64)
    return extended(xp, k)


# ---------------------------------------------------------------- the exact likelihood (Kalman filter)

def window_size(lags_k: np.ndarray) -> int:
    """Blocks the state must hold for innovations whose samples sit at minutes lags_k [n, p+1] (column 0 the newest):
    the newest sample's block back to the oldest sample's earlier block (its ramp), plus nothing for the chain (a
    Markov chain needs only the newest block, which is always held)."""
    jn = np.floor_divide(lags_k[:, 0], BLOCK_MIN)
    jo = np.floor_divide(lags_k[:, -1] - RAMP_MIN, BLOCK_MIN)
    return int(np.max(jn - jo)) + 1 if lags_k.size else 1


def _transition(m, P, rho, nw):
    """Advance the standardized state one block: drop the oldest of the nw blocks of each chain, append the next one
    (z_new = rho z_newest + sqrt(1 - rho^2) xi). Layout [z_(J-nw+1) .. z_J, w_(J-nw+1) .. w_J]."""
    n = 2 * nw
    src = np.array([i for i in range(n) if i % nw != 0], dtype=np.int64)
    dst = np.array([i for i in range(n) if i % nw != nw - 1], dtype=np.int64)
    new = np.array([nw - 1, 2 * nw - 1], dtype=np.int64)       # the newest slot of each chain (old and new layout)
    m2 = np.empty_like(m)
    P2 = np.empty_like(P)
    m2[..., dst] = m[..., src]
    P2[..., dst[:, None], dst[None, :]] = P[..., src[:, None], src[None, :]]
    m2[..., new] = rho * m[..., new]
    cross = rho * P[..., new[:, None], src[None, :]]          # [..., 2, n-2]
    P2[..., new[:, None], dst[None, :]] = cross
    P2[..., dst[:, None], new[None, :]] = np.swapaxes(cross, -1, -2)
    P2[..., new[:, None], new[None, :]] = rho * rho * P[..., new[:, None], new[None, :]] + (1.0 - rho * rho) * np.eye(2)
    return m2, P2


def _transition_full(m, P, rho, nw):
    """``_transition`` on a state with extra (residual) components after the 2 nw block slots, which it keeps."""
    ns = m.shape[-1]
    n = 2 * nw
    F = np.zeros((ns, ns))
    for i in range(n):
        if i % nw != nw - 1:
            F[i, i + 1] = 1.0
    for i in (nw - 1, n - 1):
        F[i, i] = rho
    F[n:, n:] = np.eye(ns - n)
    Q = np.zeros((ns, ns))
    Q[nw - 1, nw - 1] = Q[n - 1, n - 1] = 1.0 - rho * rho
    return m @ F.T, np.matmul(np.matmul(F, P), F.T) + Q


def _xi_add(m, P, held: list, k: int, phi: float, off: int):
    """Append xi(k) to the state from its AR(1) conditional on the nearest held minutes on either side (Markov: given
    them it is independent of everything else held or dropped, so of the data so far)."""
    a = b = None
    for h in held:
        if h < k:
            if a is None or h > a:
                a = h
        elif h > k and (b is None or h < b):
            b = h
    if a is not None and b is not None:
        ca, cb, cab = phi ** (k - a), phi ** (b - k), phi ** (b - a)
        det = 1.0 - cab * cab                                   # [[1, cab], [cab, 1]] A = (ca, cb)
        A = np.array([(ca - cab * cb) / det, (cb - cab * ca) / det])
        idx = [off + held.index(a), off + held.index(b)]
        v = 1.0 - (ca * A[0] + cb * A[1])
    elif a is not None:
        A, idx, v = np.array([phi ** (k - a)]), [off + held.index(a)], 1.0 - phi ** (2 * (k - a))
    elif b is not None:
        A, idx, v = np.array([phi ** (b - k)]), [off + held.index(b)], 1.0 - phi ** (2 * (b - k))
    else:
        A, idx, v = np.zeros(0), [], 1.0
    M, ns = m.shape
    m2 = np.empty((M, ns + 1))
    m2[:, :ns] = m
    P2 = np.empty((M, ns + 1, ns + 1))
    P2[:, :ns, :ns] = P
    if idx:
        m2[:, ns] = m[:, idx] @ A
        row = A[0] * P[:, idx[0], :] if len(idx) == 1 else A[0] * P[:, idx[0], :] + A[1] * P[:, idx[1], :]
        P2[:, ns, :ns] = row
        P2[:, :ns, ns] = row
        P2[:, ns, ns] = row[:, idx] @ A + v
    else:
        m2[:, ns] = 0.0
        P2[:, ns, :ns] = 0.0
        P2[:, :ns, ns] = 0.0
        P2[:, ns, ns] = v
    held.append(k)
    return m2, P2


def _prior_window(nw: int, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Stationary joint prior of nw consecutive blocks of both standardized chains."""
    d = np.arange(nw)
    R = rho ** np.abs(d[:, None] - d[None, :]).astype(np.float64)
    P = np.zeros((2 * nw, 2 * nw))
    P[:nw, :nw] = R
    P[nw:, nw:] = R
    return np.zeros(2 * nw), P


def padded(X: np.ndarray, kmin: int, kmax: int) -> np.ndarray:
    """X [R, K] on the minutes kmin..kmax (extended: 0 before 0, X[:, K-1] past the end)."""
    return extended(X, np.arange(kmin, kmax + 1))


PRUNE_NATS = float("inf")   # no pruning by default (exact); a finite value drops pairs this far below their scenario
PRUNE_EVERY = 8


def station_loglik(X: np.ndarray, T: np.ndarray, p: ClassParams, lags_k: np.ndarray, coef: np.ndarray, u: np.ndarray,
                   sigma, taus: np.ndarray | None = None, logp_tau: np.ndarray | None = None,
                   prune_nats: float = PRUNE_NATS, pairs_out: dict | None = None,
                   record: list | None = None, snap_at: dict | None = None, resume: dict | None = None,
                   save: dict | None = None) -> np.ndarray:
    """Per-innovation log-likelihood increments [R, n] of one station, the discrepancy and the shift integrated out,
    relative to the scenario-free term -u^2 / (2 sigma^2) (so a zero signal gives 0, as the oracle's plain terms).

    X [R, K]: each scenario's (scaled) unperturbed series on the lattice; T [R]: arrivals of the unscaled series;
    lags_k [n, p+1]: lattice minute of sample k - l of innovation i (column l); coef [p+1] or [n, p+1]: the AR
    filter (1, -phi_1, ..); u [n]: the filtered residuals; sigma (scalar or [n]): the innovation sd. Innovations
    must be in time order (several streams of one station may be interleaved; each row of coef is its stream's).

    A scenario's increments summed over the first i innovations are log sum_tau P(tau) p(first i | scenario, tau)
    up to a scenario-free constant. Shifts whose running log-likelihood falls ``prune_nats`` below their scenario's
    best are dropped (checked every PRUNE_EVERY innovations; ``prune_nats`` = inf keeps all).

    ``pairs_out`` (a dict, filled in): the (row, shift) pairs and each pair's total log P(tau) + log-likelihood, for
    sampling the shift. ``record`` (a list, appended to): the filtered window (block J, pair rows, mean, covariance)
    before every block transition and at the end, for backward sampling (``ffbs_draws``). ``snap_at`` (a dict keyed
    by innovation index, filled in): the pairs and their totals as ``pairs_out`` has them, once innovation i is in
    (an index before the first innovation that can see the signal gets the prior pairs).

    ``save`` (a dict, filled in) keeps the filter's state after the last innovation; ``resume`` (such a state, for
    the same rows of X and the same shifts, with the innovations of that call as a prefix of these) continues from
    it, so a station's data can be taken in pieces (the increments before the resumed point are 0 here)."""
    X = np.asarray(X, np.float64)
    R = X.shape[0]
    n = lags_k.shape[0]
    out = np.zeros((R, n))
    if n == 0 or R == 0:
        return out
    T = np.asarray(T, np.int64)
    if taus is None:
        taus = tau_support(p, float(T.max()))
        logp_tau = tau_logpmf(p, T, taus)
    taus = np.asarray(taus, np.int64)
    coef = np.broadcast_to(np.asarray(coef, np.float64), (n, lags_k.shape[1]))
    s2_all = np.broadcast_to(np.asarray(sigma, np.float64) ** 2, (n,))
    nw = window_size(lags_k)
    if pairs_out is not None:
        rr0, ss0 = np.nonzero(np.isfinite(np.asarray(logp_tau, np.float64)))
        pairs_out.update(rr=rr0, ss=ss0, tot=np.asarray(logp_tau, np.float64)[rr0, ss0], taus=taus)
    if snap_at is not None:
        rr0, ss0 = np.nonzero(np.isfinite(np.asarray(logp_tau, np.float64)))
        prior_snap = {"rr": rr0, "ss": ss0, "tot": np.asarray(logp_tau, np.float64)[rr0, ss0]}
        for key in snap_at:
            snap_at[key] = prior_snap
    nz = np.flatnonzero(np.any(X != 0.0, axis=0))
    if nz.size == 0:
        return out
    k_nz = int(nz[0])
    res_on = p.residual_on()
    if res_on and int(lags_k.max()) >= X.shape[1]:
        raise ValueError("the residual needs every innovation's samples inside the series' lattice")
    # an innovation whose newest sample (plus the derivative's look-ahead, or the envelope's half-window) is before
    # the earliest non-zero shifted sample has V = 0 and h = 0 for every scenario and shift: its increment is 0
    look = max(1, ENV_HALF) if res_on else 1
    first = int(np.searchsorted(lags_k[:, 0] + look, k_nz + int(taus.min()), side="left"))
    if resume is not None and not resume.get("started"):
        resume = None
    if first >= n:
        if save is not None:
            save.clear()
            save["started"] = False
        return out
    kmin = int(lags_k[first:].min()) - int(taus.max()) - 1
    if resume is not None:
        if resume["nw"] != nw or kmin < resume["kmin"]:
            raise ValueError("cannot resume: the innovations changed before the resumed point")
        kmin = int(resume["kmin"])
    kmax = int(lags_k[first:].max()) - int(taus.min()) + 1
    Xp = padded(X, kmin, kmax)                                  # [R, kmax - kmin + 1]
    if res_on:
        # envelope of each row on the same minutes, and the residual states each innovation needs; a held minute is
        # dropped once every later innovation needs only later minutes (keeping the latest one below them while the
        # earliest of those is not yet held: it is the left neighbour of what comes)
        xw = padded(X, kmin - ENV_HALF, kmax + ENV_HALF) ** 2
        cs = np.concatenate([np.zeros((R, 1)), np.cumsum(xw, axis=1)], axis=1)
        jj = np.arange(kmax - kmin + 1)
        Ep = np.sqrt(np.maximum(cs[:, jj + 2 * ENV_HALF + 1] - cs[:, jj], 0.0) / (2 * ENV_HALF + 1))
        need = [np.unique(lags_k[i][(coef[i] != 0.0) & (lags_k[i] >= 0)]) for i in range(n)]
        big = np.iinfo(np.int64).max
        mins = np.array([q.min() if q.size else big for q in need], np.int64)
        thr = np.minimum.accumulate(mins[::-1])[::-1]
        thr_next = np.r_[thr[1:], big]
        phi = p.xi_phi
        held: list[int] = []
        max_dropped = -big
    jn_all = np.floor_divide(lags_k[:, 0], BLOCK_MIN)
    jb, wb = block_of(lags_k)
    # flat (scenario, shift) pairs, sorted by scenario; pairs with zero prior mass are never made
    lp_full = np.asarray(logp_tau, np.float64)
    rr, ss = np.nonzero(np.isfinite(lp_full))
    lp = lp_full[rr, ss]
    M = rr.size
    m0, P0 = _prior_window(nw, p.rho)
    m = np.broadcast_to(m0, (M, 2 * nw)).copy()
    P = np.broadcast_to(P0, (M, 2 * nw, 2 * nw)).copy()
    Lp = np.zeros(M)
    Jcur = int(jn_all[first])
    prev = np.zeros(R)
    i0 = first
    if resume is not None:
        rr, ss, lp, Lp = resume["rr"].copy(), resume["ss"].copy(), resume["lp"].copy(), resume["Lp"].copy()
        m, P = resume["m"].copy(), resume["P"].copy()
        M = rr.size
        Jcur = int(resume["Jcur"])
        prev = resume["prev"].copy()
        if res_on:
            held = list(resume["held"])
            max_dropped = int(resume["max_dropped"])
        i0 = max(first, int(resume["i"]))
    Tf = T.astype(np.float64)
    tau_f = taus.astype(np.float64)
    off = 2 * nw
    sig_key = None
    for i in range(i0, n):
        s2 = float(s2_all[i])
        J = int(jn_all[i])
        while Jcur < J:
            if record is not None:
                record.append((Jcur, rr.copy(), m.copy(), P.copy()))
            m, P = _transition(m, P, p.rho, nw) if m.shape[1] == off else _transition_full(m, P, p.rho, nw)
            Jcur += 1
        if res_on:
            for kq in need[i]:
                if int(kq) not in held:
                    if int(kq) <= max_dropped:
                        raise RuntimeError("residual state needed after it was dropped")
                    m, P = _xi_add(m, P, held, int(kq), phi, off)
        if sig_key != (J, M):                       # per block and pair set (M only falls, by pruning)
            sc, se = block_sigmas(p, Tf[rr], tau_f[ss], np.arange(J - nw + 1, J + 1))   # [M, nw]
            sig_key = (J, M)
        V = np.zeros(M)
        h = np.zeros((M, m.shape[1]))
        for l in range(lags_k.shape[1]):
            c = float(coef[i, l])
            if c == 0.0:
                continue
            base = int(lags_k[i, l]) - taus[ss] - kmin
            a = Xp[rr, base]
            d = 0.5 * (Xp[rr, base + 1] - Xp[rr, base - 1])
            V += (c * p.mu_a) * a
            pos = int(jb[i, l]) - (J - nw + 1)
            w = float(wb[i, l])
            if w > 0.0:
                h[:, pos] += (c * w) * sc[:, pos] * a
                h[:, nw + pos] += (c * w) * se[:, pos] * d
            if w < 1.0:
                h[:, pos - 1] += (c * (1.0 - w)) * sc[:, pos - 1] * a
                h[:, nw + pos - 1] += (c * (1.0 - w)) * se[:, pos - 1] * d
            if res_on and int(lags_k[i, l]) >= 0:
                kl = int(lags_k[i, l])
                kap = profile(kl - (Tf[rr] + tau_f[ss]), p.kappa0, p.kappa1, p.t1, p.t2)
                h[:, off + held.index(kl)] += c * kap * Ep[rr, base]
        Ph = np.matmul(P, h[:, :, None])[:, :, 0]
        sv = s2 + np.einsum("mi,mi->m", h, Ph)
        v = u[i] - V - np.einsum("mi,mi->m", h, m)
        Lp += (u[i] * u[i] - v * v * (s2 / sv)) / (2.0 * s2) - 0.5 * np.log(sv / s2)
        g = Ph / sv[:, None]
        m += g * v[:, None]
        P -= g[:, :, None] * Ph[:, None, :]
        tot = Lp + lp
        starts = np.flatnonzero(np.r_[True, rr[1:] != rr[:-1]])
        mx = np.maximum.reduceat(tot, starts)
        cur = mx + np.log(np.add.reduceat(np.exp(tot - np.repeat(mx, np.diff(np.r_[starts, M]))), starts))
        rows = rr[starts]
        out[rows, i] = cur - prev[rows]
        prev[rows] = cur
        if snap_at is not None and i in snap_at:
            snap_at[i] = {"rr": rr.copy(), "ss": ss.copy(), "tot": tot.copy()}
        if res_on and not (save is not None and i == n - 1):    # a saved state keeps what later data may need
            tn = int(thr_next[i])
            below = [hk for hk in held if hk < tn]
            if below:
                keep_k = max(below) if tn not in held else None
                drop = [hk for hk in below if hk != keep_k]
                if drop:
                    kc = np.ones(m.shape[1], bool)
                    kc[[off + held.index(hk) for hk in drop]] = False
                    kc = np.flatnonzero(kc)
                    m = m[:, kc]
                    P = P[:, kc[:, None], kc[None, :]]
                    max_dropped = max(max_dropped, max(drop))
                    held = [hk for hk in held if hk not in drop]
        if np.isfinite(prune_nats) and (i - first) % PRUNE_EVERY == PRUNE_EVERY - 1:
            keep = tot >= np.repeat(mx, np.diff(np.r_[starts, M])) - prune_nats
            if not keep.all():
                rr, ss, lp, Lp, m, P = rr[keep], ss[keep], lp[keep], Lp[keep], m[keep], P[keep]
                M = rr.size
    if record is not None:
        record.append((Jcur, rr.copy(), m.copy(), P.copy()))
    if pairs_out is not None:
        pairs_out.update(rr=rr, ss=ss, tot=Lp + lp, taus=taus)
    if save is not None:
        save.clear()
        save.update(started=True, first=first, nw=nw, kmin=kmin, i=n, rr=rr, ss=ss, lp=lp, Lp=Lp, m=m, P=P,
                    Jcur=Jcur, prev=prev, held=list(held) if res_on else [],
                    max_dropped=max_dropped if res_on else 0)
    return out


_STATE_KEYS = ("rr", "ss", "lp", "Lp", "m", "P", "prev")


def merge_states(states: list[dict], sizes: list[int], consume: bool = False) -> dict:
    """One saved filter state for the stacked rows of several calls on the same station data (``states`` from
    ``station_loglik``'s ``save``, all at the same innovation; ``sizes`` their numbers of rows of X, stacked in
    that order). The residual minutes each state holds are put in one order; the sets must agree.

    The result is filled in place, state by state; with ``consume`` each input's arrays are released once copied
    (memory: the merged state plus one input at a time, instead of all of them twice)."""
    st = [s for s in states if s.get("started")]
    if len(st) != len(states):
        raise ValueError("cannot merge a filter that has not started")
    if len({int(s["i"]) for s in st}) != 1 or len({int(s["nw"]) for s in st}) != 1 or \
            len({int(s["Jcur"]) for s in st}) != 1:
        raise ValueError("cannot merge filters at different points")
    # the residual minutes all of them hold (a minute only some hold is marginalised out of those: it is older
    # than every minute a later innovation needs, which every started filter holds after its last innovation)
    hs = sorted(set.intersection(*[set(s["held"]) for s in st]))
    off = 2 * int(st[0]["nw"])
    meta = {"started": True, "first": min(int(s["first"]) for s in st), "nw": int(st[0]["nw"]),
            "kmin": min(int(s["kmin"]) for s in st), "i": int(st[0]["i"]), "Jcur": int(st[0]["Jcur"]),
            "held": list(hs), "max_dropped": max(int(s["max_dropped"]) for s in st)}
    ns = off + len(hs)
    npair = sum(int(s["rr"].size) for s in st)
    nrow = sum(int(s["prev"].size) for s in st)
    out = {k: np.empty((nrow if k == "prev" else npair,) + ((ns,) if k == "m" else (ns, ns) if k == "P" else ()),
                       np.result_type(*[s[k] for s in st]))
           for k in _STATE_KEYS}
    base = a = ap = 0
    for s, n in zip(st, sizes, strict=True):
        k = int(s["rr"].size)
        perm = np.r_[np.arange(off), off + np.array([s["held"].index(h) for h in hs], np.int64)].astype(np.int64)
        same = perm.size == s["m"].shape[1] and bool(np.all(perm == np.arange(perm.size)))
        out["rr"][a:a + k] = s["rr"] + base
        for key in ("ss", "lp", "Lp"):
            out[key][a:a + k] = s[key]
        out["m"][a:a + k] = s["m"] if same else s["m"][:, perm]
        out["P"][a:a + k] = s["P"] if same else s["P"][:, perm[:, None], perm[None, :]]
        out["prev"][ap:ap + s["prev"].size] = s["prev"]
        ap += int(s["prev"].size)
        a += k
        base += int(n)
        if consume:
            for key in _STATE_KEYS:
                s[key] = None
    out.update(meta)
    return out


def resume_slice(state: dict, a: int, b: int) -> dict | None:
    """``resume_subset(state, arange(a, b))`` as views, without a copy, when the state's pairs are in row order (as
    ``station_loglik``, ``merge_states`` and ``resume_subset`` leave them); None otherwise."""
    if not state.get("started"):
        return dict(state)
    rr = state["rr"]
    if rr.size > 1 and not bool(np.all(rr[1:] >= rr[:-1])):
        return None
    lo, hi = int(np.searchsorted(rr, a, side="left")), int(np.searchsorted(rr, b, side="left"))
    out = dict(state)
    out.update(rr=rr[lo:hi] - a, ss=state["ss"][lo:hi], lp=state["lp"][lo:hi], Lp=state["Lp"][lo:hi],
               m=state["m"][lo:hi], P=state["P"][lo:hi], prev=state["prev"][a:b])
    return out


def resume_subset(state: dict, keep: np.ndarray) -> dict:
    """A saved filter state (``station_loglik``'s ``save``) for the rows ``keep`` of its X only (in that order)."""
    if not state.get("started"):
        return dict(state)
    keep = np.asarray(keep, np.int64)
    pos = np.full(int(state["prev"].size), -1, np.int64)
    pos[keep] = np.arange(keep.size)
    sel = pos[state["rr"]] >= 0
    out = dict(state)
    out.update(rr=pos[state["rr"][sel]], ss=state["ss"][sel], lp=state["lp"][sel], Lp=state["Lp"][sel],
               m=state["m"][sel], P=state["P"][sel], prev=state["prev"][keep])
    order = np.argsort(out["rr"], kind="stable")
    for k in ("rr", "ss", "lp", "Lp", "m", "P"):
        out[k] = out[k][order]
    return out


def _sample_cond(rng, m, P, known_idx, known_val, free_idx):
    """Rows of N(m, P) [R, n] conditioned on x[known_idx] = known_val [R, k]: a draw of x[free_idx] [R, f]."""
    mf = m[:, free_idx]
    if known_idx.size:
        Pkk = P[:, known_idx[:, None], known_idx[None, :]] + 1e-12 * np.eye(known_idx.size)
        Pfk = P[:, free_idx[:, None], known_idx[None, :]]
        sol = np.linalg.solve(Pkk, np.swapaxes(Pfk, 1, 2))                 # [R, k, f]
        mf = mf + np.einsum("rkf,rk->rf", sol, known_val - m[:, known_idx])
        Pff = P[:, free_idx[:, None], free_idx[None, :]] - np.einsum("rfk,rkg->rfg", Pfk, sol)
    else:
        Pff = P[:, free_idx[:, None], free_idx[None, :]]
    Pff = 0.5 * (Pff + np.swapaxes(Pff, 1, 2))
    w, V = np.linalg.eigh(Pff)
    z = rng.standard_normal(mf.shape) * np.sqrt(np.maximum(w, 0.0))
    return mf + np.einsum("rij,rj->ri", V, z)


def ffbs_draws(X: np.ndarray, T: np.ndarray, p: ClassParams, lags_k: np.ndarray, coef: np.ndarray, u: np.ndarray,
               sigma, rng: np.random.Generator) -> list[dict]:
    """One draw per row of X of the station's discrepancy from its exact conditional given the station's data
    (the same model and data as ``station_loglik``): the shift from its posterior, then the block coefficients by
    forward filtering, backward sampling; blocks with no data from the chain. Each draw is a ``draw`` dict (blocks
    -1 .. as ``draw``), so ``apply`` gives the perturbed series."""
    if p.residual_on():
        raise NotImplementedError("backward sampling of the additive residual is not implemented (the refinement, "
                                  "its only user, is on hold: docs/v2/oracle.md)")
    X = np.asarray(X, np.float64)
    R, K = X.shape
    T = np.asarray(T, np.int64)
    taus = tau_support(p, float(T.max()))
    lpt = tau_logpmf(p, T, taus)
    pd: dict = {}
    if lags_k.shape[0]:
        station_loglik(X, T, p, lags_k, coef, u, sigma, taus, lpt, pairs_out=pd)
    else:
        rr0, ss0 = np.nonzero(np.isfinite(lpt))
        pd.update(rr=rr0, ss=ss0, tot=lpt[rr0, ss0])
    rr, ss, tot = pd["rr"], pd["ss"], pd["tot"]
    pick = np.zeros(R, np.int64)
    starts = np.flatnonzero(np.r_[True, rr[1:] != rr[:-1]])
    ends = np.r_[starts[1:], rr.size]
    for a, b in zip(starts, ends, strict=True):
        w = np.exp(tot[a:b] - tot[a:b].max())
        pick[rr[a]] = ss[a + min(int(np.searchsorted(np.cumsum(w) / w.sum(), rng.random(), side="right")), b - a - 1)]
    tau = taus[pick]
    lp1 = np.full((R, taus.size), -np.inf)
    lp1[np.arange(R), pick] = 0.0
    rec: list = []
    nw = window_size(lags_k) if lags_k.size else 1
    if lags_k.shape[0]:
        station_loglik(X, T, p, lags_k, coef, u, sigma, taus, lp1, record=rec)
    j0 = -1
    nb = (K + 1) // BLOCK_MIN + 2 - j0
    Z = np.full((R, nb), np.nan)
    Wc = np.full((R, nb), np.nan)
    s1 = math.sqrt(max(1.0 - p.rho * p.rho, 0.0))
    if rec:
        Jl, rows, m, P = rec[-1]
        x = _sample_cond(rng, m, P, np.zeros(0, np.int64), np.zeros((rows.size, 0)), np.arange(2 * nw))
        for q in range(nw):
            jj = Jl - nw + 1 + q - j0
            if 0 <= jj < nb:
                Z[rows, jj] = x[:, q]
                Wc[rows, jj] = x[:, nw + q]
        free = np.array([0, nw], np.int64)
        known = np.array([i for i in range(2 * nw) if i % nw != 0], np.int64)
        for J, rows, m, P in reversed(rec[:-1]):
            jj = np.array([J - nw + 1 + q - j0 for q in range(nw)])
            kv = np.empty((rows.size, known.size))
            for c, i in enumerate(known):
                q = i % nw
                src = Z if i < nw else Wc
                kv[:, c] = src[rows, jj[q]] if 0 <= jj[q] < nb else 0.0
            x = _sample_cond(rng, m, P, known, kv, free)
            if 0 <= jj[0] < nb:
                Z[rows, jj[0]] = x[:, 0]
                Wc[rows, jj[0]] = x[:, 1]
    # blocks the filter never held: the stationary chain, backward from the earliest held block and forward from
    # the latest (all of them for rows without data)
    for A in (Z, Wc):
        for r in range(R):
            have = np.flatnonzero(np.isfinite(A[r]))
            if have.size == 0:
                A[r] = ar1_chain(rng, nb, p.rho)
                continue
            for jj in range(have[0] - 1, -1, -1):
                A[r, jj] = p.rho * A[r, jj + 1] + s1 * rng.standard_normal()
            for jj in range(have[-1] + 1, nb):
                A[r, jj] = p.rho * A[r, jj - 1] + s1 * rng.standard_normal()
    blocks = np.arange(j0, j0 + nb)
    sc, se = block_sigmas(p, T, tau, blocks)
    return [{"T": int(T[r]), "tau": int(tau[r]), "j0": j0, "mu_a": p.mu_a, "c": (sc[r] * Z[r]).tolist(),
             "e": (se[r] * Wc[r]).tolist()} for r in range(R)]
