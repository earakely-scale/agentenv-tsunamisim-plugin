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
  the shifted arrival; sig(t') is c0 (e0) up to T1, c1 (e1) from T2, linear between.

The discrepancy is linear-Gaussian in (c, e) given tau, so the oracle integrates it exactly: a Kalman filter over the
station's whitened innovations, with the coefficients of the open blocks as the state, for every (scenario, tau),
then a sum over tau (``station_loglik``). Gauges add the discrepancy before the site factor f_g exp(eps).

numpy only. Parameters: data/v2/discrepancy/discrepancy.json (scripts/v2_discrepancy.py, from the M1a residuals).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERSION = "v2-disc-1"
BLOCK_MIN = 15
RAMP_MIN = 5
ARRIVAL_FRAC = 0.05
CLASSES = ("dart", "gauge")
PARAMS_PATH = Path(__file__).resolve().parents[2] / "data" / "v2" / "discrepancy" / "discrepancy.json"
PARAM_KEYS = ("mu_tau", "s_tau", "r_tau", "tau_cap", "mu_a", "c0", "c1", "e0", "e1", "t1", "t2", "rho")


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

    def on(self) -> bool:
        return max(self.r_tau, self.s_tau, abs(self.mu_tau), abs(self.mu_a - 1.0), self.c0, self.c1, self.e0,
                   self.e1) > 0.0

    def to_json(self) -> dict:
        return {k: getattr(self, k) for k in PARAM_KEYS}


OFF = ClassParams()


def load_params(path: str | Path | None = None) -> dict:
    """{"version", "dart": ClassParams, "gauge": ClassParams, "doc": the file} from the calibration file."""
    doc = json.loads(Path(path or PARAMS_PATH).read_text())
    if doc["block_min"] != BLOCK_MIN or doc["ramp_min"] != RAMP_MIN or doc["arrival_frac"] != ARRIVAL_FRAC:
        raise ValueError("discrepancy file was made for another block layout")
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
    return {"T": T, "tau": tau, "j0": j0, "mu_a": p.mu_a, "c": (sc * zc).tolist(), "e": (se * ze).tolist()}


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
    return p_mu(d) * a + cc * a + ee * xd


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
                   record: list | None = None) -> np.ndarray:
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
    before every block transition and at the end, for backward sampling (``ffbs_draws``)."""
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
    nz = np.flatnonzero(np.any(X != 0.0, axis=0))
    if nz.size == 0:
        return out
    k_nz = int(nz[0])
    # an innovation whose newest sample (plus the derivative's look-ahead) is before the earliest non-zero shifted
    # sample has V = 0 and h = 0 for every scenario and shift: its increment is exactly 0
    first = int(np.searchsorted(lags_k[:, 0] + 1, k_nz + int(taus.min()), side="left"))
    if first >= n:
        return out
    kmin = int(lags_k[first:].min()) - int(taus.max()) - 1
    kmax = int(lags_k[first:].max()) - int(taus.min()) + 1
    Xp = padded(X, kmin, kmax)                                  # [R, kmax - kmin + 1]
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
    Tf = T.astype(np.float64)
    tau_f = taus.astype(np.float64)
    for i in range(first, n):
        s2 = float(s2_all[i])
        J = int(jn_all[i])
        while Jcur < J:
            if record is not None:
                record.append((Jcur, rr.copy(), m.copy(), P.copy()))
            m, P = _transition(m, P, p.rho, nw)
            Jcur += 1
        blocks = np.arange(J - nw + 1, J + 1)
        sc, se = block_sigmas(p, Tf[rr], tau_f[ss], blocks)                    # [M, nw]
        V = np.zeros(M)
        h = np.zeros((M, 2 * nw))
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
        if np.isfinite(prune_nats) and (i - first) % PRUNE_EVERY == PRUNE_EVERY - 1:
            keep = tot >= np.repeat(mx, np.diff(np.r_[starts, M])) - prune_nats
            if not keep.all():
                rr, ss, lp, Lp, m, P = rr[keep], ss[keep], lp[keep], Lp[keep], m[keep], P[keep]
                M = rr.size
    if record is not None:
        record.append((Jcur, rr.copy(), m.copy(), P.copy()))
    if pairs_out is not None:
        pairs_out.update(rr=rr, ss=ss, tot=Lp + lp, taus=taus)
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
