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

v2-disc-3 (docs/v2/oracle.md, "v2-disc-3") adds three options, all deterministic or linear-Gaussian, so the oracle
stays exact. DARTs use them; gauges keep v2-disc-2's class (the zone integration, zoneint.py, is built for it):

- ``hf_keep`` < 1: the series the discrepancy acts on is x~ = hf_keep x + (1 - hf_keep) L x, L the centred
  ``hf_win``-minute running mean on the lattice minutes 0..K-1 (x extended as above). M1a's model has short-period
  content (periods under about 5 min) uncorrelated with the observed records and several times their size; x~ keeps
  only part of it. Everything below (shift, blocks, envelope) then reads x~ in place of x. With ``hf_keep0`` set,
  the share kept follows the profile hf_keep0 (first wave) to hf_keep (from T2) in t = m - T, m the minute of x and
  T its arrival (as sig, at the shifted minute k = m + tau): still a fixed linear map of x for each scenario.
- ``mu_a1``: the mean amplitude follows the profile mu_a (first wave) to mu_a1 (from T2), as sig does, so the late
  wave's share that is coherent with the model is set apart from the incoherent terms (c, e, the residual).
- ``xi_kind`` = "carma21": xi is a smooth process with an adjustable rough part, xi = (s0 + xi_rough s1 / lam) /
  sqrt(1 + xi_rough^2), (s0, s1) the state of a unit Matern-3/2 process (critically damped, length 1 / lam =
  xi_efold minutes; s1 its derivative). With xi_rough = 0 it is the Matern-3/2 process, whose 1-min second
  differences are small; xi_rough adds rough (OU-like) short-period content. The filter holds the 2-d state at the
  minutes the innovations need.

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

VERSION = "v2-disc-3"
BLOCK_MIN = 15
RAMP_MIN = 5
ARRIVAL_FRAC = 0.05
ENV_HALF = 7                  # the residual's envelope: rms of x over k - ENV_HALF .. k + ENV_HALF
CLASSES = ("dart", "gauge")
PARAMS_PATH = Path(__file__).resolve().parents[2] / "data" / "v2" / "discrepancy" / "discrepancy.json"
PARAM_KEYS = ("mu_tau", "s_tau", "r_tau", "tau_cap", "mu_a", "c0", "c1", "e0", "e1", "t1", "t2", "rho", "kappa0",
              "kappa1", "xi_efold", "mu_a1", "xi_kind", "xi_rough", "hf_keep", "hf_win", "hf_keep0")
V3_KEYS = PARAM_KEYS[15:]     # v2-disc-3's additions: written only when not at their defaults (so a v2-disc-2 class,
#                               the gauges', has the same parameter dict, and the catalogues keyed on it stay valid)
XI_KINDS = ("ar1", "carma21")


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
    xi_efold: float = 2.0     # the residual's correlation time (min): AR(1) e-fold, or the Matern length (carma21)
    mu_a1: float | None = None   # v2-disc-3: mean amplitude from t2 after the arrival (None: mu_a throughout)
    xi_kind: str = "ar1"      # v2-disc-3: "ar1" or "carma21" (module docstring)
    xi_rough: float = 0.0     # carma21: weight of the rough part (s1 / lam)
    hf_keep: float = 1.0      # v2-disc-3: share of the series' short-period content kept (1: x itself)
    hf_win: int = 5           # the running mean (min, odd) that defines the short-period content
    hf_keep0: float | None = None   # the share kept through the first wave (None: hf_keep throughout)

    def __post_init__(self):
        if self.xi_kind not in XI_KINDS:
            raise ValueError(f"xi_kind must be one of {XI_KINDS}")
        if self.hf_win < 1 or self.hf_win % 2 == 0:
            raise ValueError("hf_win must be odd and positive")
        if not 0.0 <= self.hf_keep <= 1.0 or not 0.0 <= self.keep_early <= 1.0:
            raise ValueError("hf_keep and hf_keep0 must be in [0, 1]")
        if self.xi_rough < 0.0:
            raise ValueError("xi_rough must be >= 0")

    def on(self) -> bool:
        return max(self.r_tau, self.s_tau, abs(self.mu_tau), abs(self.mu_a - 1.0), abs(self.mu_late - 1.0), self.c0,
                   self.c1, self.e0, self.e1, self.kappa0, self.kappa1, 1.0 - min(self.hf_keep, self.keep_early)) > 0.0

    def residual_on(self) -> bool:
        return max(self.kappa0, self.kappa1) > 0.0

    @property
    def keep_early(self) -> float:
        return self.hf_keep if self.hf_keep0 is None else float(self.hf_keep0)

    @property
    def base_on(self) -> bool:
        """Whether the discrepancy acts on a base series other than x itself (v2-disc-3's hf_keep, hf_keep0)."""
        return min(self.hf_keep, self.keep_early) < 1.0 and self.hf_win > 1

    @property
    def base_varies(self) -> bool:
        return self.keep_early != self.hf_keep

    @property
    def mu_late(self) -> float:
        return self.mu_a if self.mu_a1 is None else float(self.mu_a1)

    @property
    def mu_varies(self) -> bool:
        return self.mu_a1 is not None and float(self.mu_a1) != self.mu_a

    @property
    def xi_phi(self) -> float:
        return math.exp(-1.0 / self.xi_efold) if self.xi_efold > 0.0 else 0.0

    @property
    def xi_dim(self) -> int:
        """Filter components per held residual minute: 1 (AR(1)) or 2 (carma21's state)."""
        return 2 if self.xi_kind == "carma21" else 1

    def to_json(self) -> dict:
        return {k: getattr(self, k) for k in PARAM_KEYS
                if k not in V3_KEYS or getattr(self, k) != OFF_V3[k]}


OFF_V3 = {"mu_a1": None, "xi_kind": "ar1", "xi_rough": 0.0, "hf_keep": 1.0, "hf_win": 5, "hf_keep0": None}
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
        out[c] = params_from_json(doc["params"][c])
    return out


def params_from_json(d: dict) -> ClassParams:
    """ClassParams from a parameter dict (as ``to_json`` writes it; keys a file lacks take their defaults)."""
    kw = {}
    for k, v in d.items():
        if k in ("tau_cap", "hf_win"):
            kw[k] = int(v)
        elif k == "xi_kind":
            kw[k] = str(v)
        elif k in ("mu_a1", "hf_keep0"):
            kw[k] = None if v is None else float(v)
        else:
            kw[k] = float(v)
    return ClassParams(**kw)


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


def mu_profile(p: ClassParams, t_rel: np.ndarray) -> np.ndarray:
    """The mean amplitude at times t_rel after the shifted arrival (v2-disc-3: mu_a to mu_a1, as sig)."""
    return profile(t_rel, p.mu_a, p.mu_late, p.t1, p.t2)


def base_series(X: np.ndarray, hf_keep: float = 1.0, hf_win: int = 5, T=None, hf_keep0: float | None = None,
                t1: float = 35.0, t2: float = 70.0) -> np.ndarray:
    """The series the discrepancy acts on (v2-disc-3): b X + (1 - b) (centred hf_win-minute running mean of X,
    extended as ``extended``: 0 before minute 0, X[..., K-1] past the end), on the lattice minutes 0..K-1, b =
    hf_keep, or with hf_keep0 set the profile hf_keep0 to hf_keep (t1, t2) in m - T (m the minute, T [...] each
    row's arrival); X itself (not a copy) when b == 1 throughout. A fixed linear map of X (given T), the same in
    the generator and the oracle."""
    X = np.asarray(X, np.float64)
    k0 = hf_keep if hf_keep0 is None else float(hf_keep0)
    if min(hf_keep, k0) >= 1.0 or hf_win <= 1:
        return X
    h = hf_win // 2
    K = X.shape[-1]
    Xe = extended(X, np.arange(-h, K + h))
    cs = np.concatenate([np.zeros(Xe.shape[:-1] + (1,)), np.cumsum(Xe, axis=-1)], axis=-1)
    L = (cs[..., hf_win:] - cs[..., :-hf_win]) / hf_win
    if k0 == hf_keep:
        b = hf_keep
    else:
        b = profile(np.arange(K) - np.asarray(T, np.float64)[..., None], k0, hf_keep, t1, t2)
    return b * X + (1.0 - b) * L


def base_of(X: np.ndarray, T, p: ClassParams) -> np.ndarray:
    """``base_series`` of X [..., K] with class p's settings, T [...] the rows' arrivals."""
    return base_series(X, p.hf_keep, p.hf_win, T, p.hf_keep0, p.t1, p.t2)


def base_meta(p: ClassParams) -> dict | None:
    """The base series' settings as a draw carries them ("base"; None for x itself)."""
    if not p.base_on:
        return None
    b = {"hf_keep": p.hf_keep, "hf_win": p.hf_win}
    if p.base_varies:
        b.update(hf_keep0=p.keep_early, t1=p.t1, t2=p.t2)
    return b


def base_half(p: ClassParams) -> int:
    """How many minutes earlier than x the base series can be non-zero (the running mean's half-width)."""
    return p.hf_win // 2 if p.base_on else 0


# ---------------------------------------------------------------- carma21's residual (v2-disc-3)
#
# (s0, s1): a unit-variance Matern-3/2 process and its derivative, ds = F s dt + dW-noise, F = [[0, 1], [-lam^2,
# -2 lam]], stationary covariance Sig = diag(1, lam^2), transition over d minutes Phi(d) = exp(F d) =
# exp(-lam d) [[1 + lam d, d], [-lam^2 d, 1 - lam d]], Cov(s(t + d), s(t)) = Phi(d) Sig (d >= 0). xi = w . s with
# w = (1, rough / lam) / sqrt(1 + rough^2), so Var xi = 1.

def carma_lam(p: ClassParams) -> float:
    return 1.0 / max(float(p.xi_efold), 1e-9)


def carma_w(p: ClassParams) -> np.ndarray:
    lam = carma_lam(p)
    g = float(p.xi_rough)
    return np.array([1.0, g / lam]) / math.sqrt(1.0 + g * g)


def _m32_phi(lam: float, d: float) -> np.ndarray:
    e = math.exp(-lam * d)
    return e * np.array([[1.0 + lam * d, d], [-lam * lam * d, 1.0 - lam * d]])


def _m32_sig(lam: float) -> np.ndarray:
    return np.diag([1.0, lam * lam])


def _m32_cov(lam: float, d: float) -> np.ndarray:
    """Cov(s(t + d), s(t)) for any real d."""
    if d >= 0:
        return _m32_phi(lam, d) @ _m32_sig(lam)
    return (_m32_phi(lam, -d) @ _m32_sig(lam)).T


def xi_corr(p: ClassParams, lags) -> np.ndarray:
    """Corr(xi(k + lag), xi(k)) at integer lags (minutes), for either kind."""
    lags = np.asarray(lags, np.float64)
    if p.xi_kind == "ar1":
        return p.xi_phi ** np.abs(lags)
    lam, w = carma_lam(p), carma_w(p)
    flat = [float(w @ _m32_cov(lam, float(d)) @ w) for d in lags.ravel()]
    return np.asarray(flat).reshape(lags.shape)


def _carma_cond(held: list, k: int, lam: float) -> tuple[np.ndarray, list, np.ndarray]:
    """s(k)'s conditional on the states at the nearest held minutes on either side (Markov, so they screen off the
    rest): (A [2, 2 n], those minutes (n of them, the left one first), covariance [2, 2]); the state at minute h is
    (s0(h), s1(h)), in that order."""
    a = b = None
    for h in held:
        if h < k:
            if a is None or h > a:
                a = h
        elif h > k and (b is None or h < b):
            b = h
    Sg = _m32_sig(lam)
    nb = [h for h in (a, b) if h is not None]
    if not nb:
        return np.zeros((2, 0)), [], Sg
    cross = np.hstack([_m32_cov(lam, float(k - h)) for h in nb])               # Cov(s_k, s_nb)
    Cy = np.block([[_m32_cov(lam, float(h1 - h2)) for h2 in nb] for h1 in nb])  # Cov(s_nb)
    A = np.linalg.solve(Cy, cross.T).T
    V = Sg - A @ cross.T
    return A, nb, 0.5 * (V + V.T)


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
    if p.mu_varies:
        d["mu_profile"] = {"mu_a1": p.mu_late, "t1": p.t1, "t2": p.t2}
    if p.base_on:
        d["base"] = base_meta(p)
    if p.residual_on():
        d["residual"] = {"kappa0": p.kappa0, "kappa1": p.kappa1, "t1": p.t1, "t2": p.t2, "xi_efold": p.xi_efold,
                         "seed": int(rng.integers(0, 2 ** 62))}
        if p.xi_kind != "ar1":
            d["residual"].update(xi_kind=p.xi_kind, xi_rough=p.xi_rough)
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


def xi_series_carma(seed: int, n: int, efold: float, rough: float) -> np.ndarray:
    """carma21's xi (unit variance) on n consecutive minutes from its seed: the Matern-3/2 state stepped exactly."""
    p = ClassParams(xi_kind="carma21", xi_efold=efold, xi_rough=rough)
    lam = carma_lam(p)
    g = np.random.Generator(np.random.PCG64(seed))
    e = g.standard_normal((n, 2))
    if n == 0:
        return np.zeros(0)
    Sg = _m32_sig(lam)
    Ph = _m32_phi(lam, 1.0)
    Lq = np.linalg.cholesky(Sg - Ph @ Sg @ Ph.T + 1e-300 * np.eye(2))
    s = np.empty((n, 2))
    s[0] = np.linalg.cholesky(Sg) @ e[0]
    for i in range(1, n):
        s[i] = Ph @ s[i - 1] + Lq @ e[i]
    return s @ carma_w(p)


def residual_series(x: np.ndarray, d: dict) -> np.ndarray:
    """a(k) = kappa(k - T - tau) env(k - tau) xi(k) on the lattice minutes 0..K-1 (zeros without a residual); x the
    series the discrepancy acts on (``base_series``)."""
    x = np.asarray(x, np.float64)
    r = d.get("residual") if d else None
    if not r:
        return np.zeros(x.size)
    k = np.arange(x.size)
    tau = int(d["tau"])
    kap = profile(k - (float(d["T"]) + tau), r["kappa0"], r["kappa1"], r["t1"], r["t2"])
    if r.get("xi_kind", "ar1") == "carma21":
        xi = xi_series_carma(int(r["seed"]), x.size, float(r["xi_efold"]), float(r.get("xi_rough", 0.0)))
    else:
        phi = math.exp(-1.0 / r["xi_efold"]) if r["xi_efold"] > 0 else 0.0
        xi = xi_series(int(r["seed"]), x.size, phi)
    return kap * envelope_at(x, k - tau) * xi


def apply(x: np.ndarray, d: dict | None) -> np.ndarray:
    """x' = mu x~_tau + c x~_tau + e xd~_tau (+ the residual) on the lattice minutes 0..K-1, x~ the base series
    (``base_series``; x itself unless the draw has v2-disc-3's "base"); x itself when d is None."""
    x = np.asarray(x, np.float64)
    if d is None:
        return x.copy()
    b = d.get("base")
    if b:
        k0 = b.get("hf_keep0")
        x = base_series(x, float(b["hf_keep"]), int(b["hf_win"]), float(d["T"]), None if k0 is None else float(k0),
                        float(b.get("t1", 35.0)), float(b.get("t2", 70.0)))
    k = np.arange(x.size)
    tau = int(d["tau"])
    a, xd = shifted(x, k, tau)
    j, w = block_of(k)
    c = np.asarray(d["c"], np.float64)
    e = np.asarray(d["e"], np.float64)
    i1 = j - int(d["j0"])
    cc = w * c[i1] + (1.0 - w) * c[i1 - 1]
    ee = w * e[i1] + (1.0 - w) * e[i1 - 1]
    mp = d.get("mu_profile")
    mu = p_mu(d) if not mp else profile(k - (float(d["T"]) + tau), p_mu(d), float(mp["mu_a1"]), float(mp["t1"]),
                                        float(mp["t2"]))
    return mu * a + cc * a + ee * xd + residual_series(x, d)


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


def _xi_cond(held: list, k: int, phi: float) -> tuple[np.ndarray, list, float]:
    """xi(k)'s AR(1) conditional on the nearest held minutes on either side: (coefficients, those minutes, variance)."""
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
        return A, [a, b], 1.0 - (ca * A[0] + cb * A[1])
    if a is not None:
        return np.array([phi ** (k - a)]), [a], 1.0 - phi ** (2 * (k - a))
    if b is not None:
        return np.array([phi ** (b - k)]), [b], 1.0 - phi ** (2 * (b - k))
    return np.zeros(0), [], 1.0


def _append_block(m, P, idx: list, A: np.ndarray, V: np.ndarray):
    """The state with d more components x = A state[idx] + N(0, V) (independent noise) appended last; A [d, |idx|],
    V [d, d]."""
    M, ns = m.shape
    d = V.shape[0]
    m2 = np.empty((M, ns + d))
    m2[:, :ns] = m
    P2 = np.empty((M, ns + d, ns + d))
    P2[:, :ns, :ns] = P
    if idx:
        ix = np.asarray(idx, np.int64)
        m2[:, ns:] = m[:, ix] @ A.T
        rows = np.einsum("dj,mjs->mds", A, P[:, ix, :])                 # Cov(new, state) [M, d, ns]
        P2[:, ns:, :ns] = rows
        P2[:, :ns, ns:] = np.swapaxes(rows, 1, 2)
        P2[:, ns:, ns:] = np.einsum("mdj,ej->mde", rows[:, :, ix], A) + V
    else:
        m2[:, ns:] = 0.0
        P2[:, ns:, :ns] = 0.0
        P2[:, :ns, ns:] = 0.0
        P2[:, ns:, ns:] = V
    return m2, P2


def _append(m, P, idx: list, A: np.ndarray, v: float):
    """The state with one more component x = A . state[idx] + N(0, v) (independent noise) appended last."""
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
    return m2, P2


def _mean_transition(m, rho, nw):
    """``_transition``'s and ``_transition_full``'s map of the mean alone (v2-oracle-0.9.3, the whitening pass's
    second mean; the map is linear and homogeneous)."""
    n = 2 * nw
    src = np.array([i for i in range(n) if i % nw != 0], dtype=np.int64)
    dst = np.array([i for i in range(n) if i % nw != nw - 1], dtype=np.int64)
    new = np.array([nw - 1, 2 * nw - 1], dtype=np.int64)
    m2 = m.copy()
    m2[..., dst] = m[..., src]
    m2[..., new] = rho * m[..., new]
    return m2


def _mean_append(m, idx: list, A: np.ndarray, d: int = 1):
    """``_append``'s (d = 1, A [|idx|]) and ``_append_block``'s (A [d, |idx|]) map of the mean alone."""
    M, ns = m.shape
    m2 = np.zeros((M, ns + d))
    m2[:, :ns] = m
    if idx:
        ix = np.asarray(idx, np.int64)
        m2[:, ns:] = (m[:, ix] @ A)[:, None] if d == 1 and np.ndim(A) == 1 else m[:, ix] @ np.atleast_2d(A).T
    return m2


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


# ------------------------------------------------------------------ the tide error (v2-oracle-0.6, DARTs)
#
# A DART's residual is r = s + n after t_end (docs/v2/realworld.md, "Decision 12, option C"): s the tide error,
# s(t) = l(t) + d tau / 24 + a_D cos(w_D tau) + b_D sin(w_D tau) + a_S cos(w_S tau) + b_S sin(w_S tau) for tau >= 0
# (hours since t_end; 0 before), the five coefficients static with prior N(0, diag(p0[1:])), the level l a random
# walk from N(0, p0[0]) at t_end with variance q per hour. In the filter the static five are extra states and l is
# held at the minutes the coming innovations need, as xi is. A station's increments are then relative to the tide
# error alone (``te_reference``), so a scenario-free row still gets 0.

TE_STATIC = 5


def te_static_rows(lags_k: np.ndarray, coef: np.ndarray, k_end: int) -> np.ndarray:
    """[n, 5]: each innovation's coefficients on (d, a_D, b_D, a_S, b_S): ``realday.te_basis``'s columns 1-5 at its
    samples (minute k is tau = (k - k_end) / 60 h; on from k_end), times the filter row."""
    from . import realday as R

    lags_k = np.asarray(lags_k, np.int64)
    coef = np.broadcast_to(np.asarray(coef, np.float64), lags_k.shape)
    B = R.te_basis(((lags_k - k_end) / 60.0).ravel()).reshape(lags_k.shape + (6,))[..., 1:]
    return np.einsum("il,ilj->ij", coef, B)


def te_level_needs(lags_k: np.ndarray, coef: np.ndarray, k_end: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per innovation: the minutes (>= k_end) at which it reads the level, and its coefficient on each."""
    lags_k = np.asarray(lags_k, np.int64)
    coef = np.broadcast_to(np.asarray(coef, np.float64), lags_k.shape)
    out = []
    for i in range(lags_k.shape[0]):
        on = (lags_k[i] >= k_end) & (coef[i] != 0.0)
        ks, inv = np.unique(lags_k[i][on], return_inverse=True)
        out.append((ks, np.bincount(inv, weights=coef[i][on], minlength=ks.size) if ks.size else np.zeros(0)))
    return out


def _l_cond(held: list, k: int, k_end: int, var0: float, q: float) -> tuple[np.ndarray, list, float]:
    """l(k)'s conditional on the nearest held level minutes on either side (a random walk from N(0, var0) at k_end,
    variance q per hour: Markov, so they screen off everything else): (coefficients, those minutes, variance)."""
    a = b = None
    for h in held:
        if h < k:
            if a is None or h > a:
                a = h
        elif h > k and (b is None or h < b):
            b = h
    qm = q / 60.0
    if a is not None and b is not None:                     # the bridge
        return np.array([(b - k) / (b - a), (k - a) / (b - a)]), [a, b], qm * (k - a) * (b - k) / (b - a)
    if a is not None:
        return np.array([1.0]), [a], qm * (k - a)
    vk = var0 + qm * (k - k_end)
    if b is not None:
        vb = var0 + qm * (b - k_end)
        return np.array([vk / vb]), [b], vk - vk * vk / vb
    return np.zeros(0), [], vk


def _drop_thresholds(mins: np.ndarray) -> np.ndarray:
    """thr_next[i]: the earliest minute any innovation after i needs (a held minute below it is dropped after i,
    keeping the latest one below it while that minute is not yet held)."""
    big = np.iinfo(np.int64).max
    thr = np.minimum.accumulate(np.asarray(mins, np.int64)[::-1])[::-1] if len(mins) else np.zeros(0, np.int64)
    return np.r_[thr[1:], big].astype(np.int64) if len(mins) else np.zeros(0, np.int64)


def te_reference(lags_k: np.ndarray, coef: np.ndarray, u: np.ndarray, sigma, k_end: int, p0, q: float,
                 mix: tuple | None = None) -> dict:
    """The tide error alone through one station's innovations (no signal, no discrepancy): an exact Kalman filter on
    (the five static coefficients, the level at the held minutes). Returns, per innovation i, the predictive mean and
    variance of u_i given u_0..u_(i-1) (mu0, v0) and the filter before it (snaps[i]: mean, covariance, held level
    minutes, the latest minute dropped), plus the static rows and level needs the station filter uses. Innovations in
    time order, as ``station_loglik`` takes them.

    ``mix`` (lam [K], logw [n, K]; the gauge noise mixture, noise-fix candidates a and c): the innovation noise is the
    scale mixture, and the filter is ``station_loglik``'s assumed-density step (each innovation's predictive is the
    mixture of the components' Gaussian predictives; the state is then collapsed to its posterior mean and
    covariance). ``lref0[i]`` is the predictive's log density without the -log(2 pi) / 2 term (what ``station_loglik``
    takes its increments against); v0 is then the core component's predictive variance."""
    lags_k = np.asarray(lags_k, np.int64)
    n = lags_k.shape[0]
    coef = np.broadcast_to(np.asarray(coef, np.float64), lags_k.shape)
    s2 = np.broadcast_to(np.asarray(sigma, np.float64) ** 2, (n,))
    p0 = np.asarray(p0, np.float64)
    H5 = te_static_rows(lags_k, coef, k_end)
    need = te_level_needs(lags_k, coef, k_end)
    big = np.iinfo(np.int64).max
    thr_next = _drop_thresholds(np.array([q_[0].min() if q_[0].size else big for q_ in need], np.int64))
    m = np.zeros((1, TE_STATIC))
    P = np.diag(p0[1:])[None].copy()
    held: list[int] = []
    max_dropped = -big
    mu0, v0, lref0 = np.zeros(n), np.zeros(n), np.zeros(n)
    if mix is not None:
        mix_l2 = np.asarray(mix[0], np.float64) ** 2
        mix_lw = np.broadcast_to(np.asarray(mix[1], np.float64), (n, mix_l2.size))
    snaps = []
    for i in range(n):
        snaps.append((m[0].copy(), P[0].copy(), list(held), max_dropped))
        ks, cs = need[i]
        for k in ks.tolist():
            if k not in held:
                if k <= max_dropped:
                    raise RuntimeError("tide-error level needed after it was dropped")
                A, nb, v = _l_cond(held, k, k_end, float(p0[0]), float(q))
                m, P = _append(m, P, [TE_STATIC + held.index(h) for h in nb], A, v)
                held.append(k)
        h = np.zeros(m.shape[1])
        h[:TE_STATIC] = H5[i]
        for k, c in zip(ks.tolist(), cs.tolist(), strict=True):
            h[TE_STATIC + held.index(k)] += c
        Ph = P[0] @ h
        hPh = float(h @ Ph)
        v0[i] = s2[i] + hPh
        mu0[i] = h @ m[0]
        e_i = float(u[i] - mu0[i])
        if mix is None:
            lref0[i] = -0.5 * (math.log(v0[i]) + e_i * e_i / v0[i])
            g = Ph / v0[i]
            m = m + g[None] * e_i
            P = P - (g[:, None] * Ph[None, :])[None]
        else:
            svc = hPh + s2[i] * mix_l2
            lc = mix_lw[i] - 0.5 * np.log(svc) - 0.5 * e_i * e_i / svc
            lmx = float(lc.max())
            lmix = lmx + math.log(float(np.exp(lc - lmx).sum()))
            lref0[i] = lmix
            rho = np.exp(lc - lmix)
            kap = float((rho / svc).sum())
            gam = kap - e_i * e_i * float((rho * (1.0 / svc - kap) ** 2).sum())
            m = m + (kap * e_i) * Ph[None]
            P = P - (gam * (Ph[:, None] * Ph[None, :]))[None]
        tn = int(thr_next[i])
        below = [hk for hk in held if hk < tn]
        drop = [hk for hk in below if hk != max(below)] if (below and tn not in held) else below
        if drop:
            kc = np.flatnonzero(~np.isin(np.arange(m.shape[1]), [TE_STATIC + held.index(hk) for hk in drop]))
            m, P = m[:, kc], P[:, kc[:, None], kc[None, :]]
            max_dropped = max(max_dropped, max(drop))
            held = [hk for hk in held if hk not in drop]
    return {"k_end": int(k_end), "var0": float(p0[0]), "q": float(q), "H5": H5, "need": need, "mu0": mu0, "v0": v0,
            "lref0": lref0, "mix": mix is not None, "snaps": snaps,
            "loglik": float(np.sum(lref0) - 0.5 * n * math.log(2.0 * math.pi)) if n else 0.0}


PRUNE_NATS = float("inf")   # no pruning by default (exact); a finite value drops pairs this far below their scenario
PRUNE_EVERY = 8


def station_loglik(X: np.ndarray, T: np.ndarray, p: ClassParams, lags_k: np.ndarray, coef: np.ndarray, u: np.ndarray,
                   sigma, taus: np.ndarray | None = None, logp_tau: np.ndarray | None = None,
                   prune_nats: float = PRUNE_NATS, pairs_out: dict | None = None,
                   record: list | None = None, snap_at: dict | None = None, resume: dict | None = None,
                   save: dict | None = None, te: dict | None = None, mix: tuple | None = None,
                   prune_group: np.ndarray | None = None, vbound: bool = False, whiten: bool = False,
                   pairs_at: dict | None = None) -> np.ndarray:
    """Per-innovation log-likelihood increments [R, n] of one station, the discrepancy and the shift integrated out,
    relative to the scenario-free term -u^2 / (2 sigma^2) (so a zero signal gives 0, as the oracle's plain terms).

    X [R, K]: each scenario's (scaled) unperturbed series on the lattice; T [R]: arrivals of the unscaled series;
    lags_k [n, p+1]: lattice minute of sample k - l of innovation i (column l); coef [p+1] or [n, p+1]: the AR
    filter (1, -phi_1, ..); u [n]: the filtered residuals; sigma (scalar or [n]): the innovation sd. Innovations
    must be in time order (several streams of one station may be interleaved; each row of coef is its stream's).

    A scenario's increments summed over the first i innovations are log sum_tau P(tau) p(first i | scenario, tau)
    up to a scenario-free constant. Shifts whose running log-likelihood falls ``prune_nats`` below their scenario's
    best are dropped (checked after every PRUNE_EVERY-th innovation of the station's sequence, by its own index, and
    for a scenario only from the first innovation that can see its signal, so a row's checkpoints do not depend on
    the other rows of the call (v2-oracle-0.8.1; up to 0.8 they were counted from the first innovation any row of the
    call could see, and a row whose signal came later could be pruned on its prior alone); ``prune_nats`` = inf
    keeps all). ``prune_group`` [R] (v2-oracle-0.9): scenarios of one group share one set of shifts. A shift is
    dropped for every scenario of its group at once, and only when it is ``prune_nats`` behind in every one of them
    (the integrated oracle's eps nodes of one catalogue row: their log L(eps) then sums over the same shifts at every
    eps, a smooth function of eps, where a shift dropped at some nodes and kept at others made it jump).

    ``pairs_out`` (a dict, filled in): the (row, shift) pairs and each pair's total log P(tau) + log-likelihood, for
    sampling the shift. ``record`` (a list, appended to): the filtered window (block J, pair rows, mean, covariance)
    before every block transition and at the end, for backward sampling (``ffbs_draws``). ``snap_at`` (a dict keyed
    by innovation index, filled in): the pairs and their totals as ``pairs_out`` has them, once innovation i is in
    (an index before the first innovation that can see the signal gets the prior pairs).

    ``save`` (a dict, filled in) keeps the filter's state after the last innovation; ``resume`` (such a state, for
    the same rows of X and the same shifts, with the innovations of that call as a prefix of these) continues from
    it, so a station's data can be taken in pieces (the increments before the resumed point are 0 here).

    ``te`` (``te_reference`` of this station's whole innovation sequence, these innovations a prefix of it): the tide
    error (v2-oracle-0.6, DARTs) as extra states, started from the reference's filter at the first innovation that
    can see the signal; the increments are then relative to the reference's predictive instead of N(0, sigma^2).

    ``mix`` (lam [K], logw [n, K]; v2-oracle-0.8, gauges): the innovation noise is the Gaussian scale mixture
    sum_c w_ic N(0, (lam_c sigma_i)^2) instead of N(0, sigma_i^2). Each innovation's increment is then the mixture's
    one-step predictive density (each component's predictive is Gaussian given the filtered state) relative to the
    scenario-free mixture density of u_i, and the filtered state is collapsed to the predictive mixture's posterior
    mean and covariance (assumed-density filtering: exact for one innovation, a Gaussian approximation after it).
    With ``te`` (its reference computed with the same mixture) the increments are against the reference's predictive
    (``te_reference``'s lref0). Not with ``record``.

    ``vbound`` (v2-oracle-0.9.3; docs/v2/oracle.md, "The variance-floor bound"): instead of the log-likelihood, an
    upper bound on it that holds for this X scaled by any factor >= 1 (in the oracle: every eps at or above the eps
    that scaled X). Every shift is kept (no pruning) and each innovation's predictive density is bounded by its peak,
    sum_c w_ic (2 pi (V_i + lam_c^2 sigma_i^2))^-1/2 (one component without ``mix``), with V_i the predictive variance
    of the signal and tide-error part from the Gaussian filter whose noise is the narrowest component's,
    N(0, (lam_min sigma_i)^2). That V_i is at most the assumed-density filter's (its collapsed covariance is at least
    that filter's update of the same covariance, and every step is monotone in the covariance) and does not fall as
    X is scaled up (the scaled signal's covariance grows, and a conditional variance grows with the joint covariance),
    so the bound holds at every scale >= 1, for the pruned and the unpruned likelihood alike (it ignores how well the
    predictive mean fits, so it is loose where it does). Not with ``record``, ``resume``, ``save`` or ``snap_at``.

    ``whiten`` (v2-oracle-0.9.3; docs/v2/oracle.md, "The box bound"; Gaussian innovations only, no ``mix``): the
    filter at this X also runs, with the same gains, on the signal's mean V (the mean of this X) as data, from a zero
    mean: per pair the whitened sums Quu = sum v^2 / S, Quv = sum v v_V / S and Qvv = sum v_V^2 / S over the
    innovations from the pair's row's first that can see its signal (v the data's innovation at this X, v_V the
    mean track's, S the innovation variance at this X). The filter is linear in the data, so for the same X scaled by
    a in (0, 1] the data's whitened misfit under this X's covariance is Quu + 2 (1 - a) Quv + (1 - a)^2 Qvv. Every
    shift is kept. Not with ``record``, ``resume``, ``save``, ``snap_at`` or ``mix``; the increments returned are the
    plain ones.

    ``pairs_at`` (a dict with "at": innovation indices, ascending; with ``vbound`` or ``whiten``, where every pair is
    kept): filled with the pairs (rr, ss, lp) and, per pair and index, the running sum of the pair's increments Lp
    (log-likelihood or bound, relative to the reference) after that innovation, and with ``whiten`` the running
    Quu, Quv, Qvv [M, len(at)] (0 at an index before the first innovation that can see any signal)."""
    if vbound or whiten:
        if record is not None or resume is not None or save is not None or snap_at is not None:
            raise ValueError("the variance-floor bound and the whitening pass are plain forward passes")
        if vbound and whiten:
            raise ValueError("vbound and whiten are separate passes")
        if whiten and mix is not None:
            raise ValueError("the whitening pass needs Gaussian innovations (no mix)")
        prune_nats = np.inf
    if pairs_at is not None and not (vbound or whiten):
        raise ValueError("pairs_at needs a pass that keeps every pair (vbound or whiten)")
    X = base_of(np.asarray(X, np.float64), np.asarray(T, np.float64), p)   # (v2-disc-3; X itself by default)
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
    if te is not None and bool(te.get("mix")) != (mix is not None):
        raise ValueError("the tide-error reference and the station filter disagree on the noise mixture")
    if mix is not None:
        if record is not None:
            raise ValueError("the scale-mixture noise is not implemented with backward sampling")
        mix_l2 = np.asarray(mix[0], np.float64) ** 2                            # [K]
        mix_lw = np.broadcast_to(np.asarray(mix[1], np.float64), (n, mix_l2.size))
    nw = window_size(lags_k)
    if pairs_out is not None:
        rr0, ss0 = np.nonzero(np.isfinite(np.asarray(logp_tau, np.float64)))
        pairs_out.update(rr=rr0, ss=ss0, tot=np.asarray(logp_tau, np.float64)[rr0, ss0], taus=taus)
    if snap_at is not None:
        rr0, ss0 = np.nonzero(np.isfinite(np.asarray(logp_tau, np.float64)))
        prior_snap = {"rr": rr0, "ss": ss0, "tot": np.asarray(logp_tau, np.float64)[rr0, ss0]}
        for key in snap_at:
            snap_at[key] = prior_snap
    at_idx = None
    if pairs_at is not None:
        at_idx = np.asarray(pairs_at["at"], np.int64)
        if at_idx.size and (np.any(np.diff(at_idx) < 0) or at_idx[-1] >= n):
            raise ValueError("pairs_at['at'] must be ascending innovation indices below n")
        rr0, ss0 = np.nonzero(np.isfinite(np.asarray(logp_tau, np.float64)))
        z0 = np.zeros((rr0.size, at_idx.size))
        pairs_at.update(rr=rr0, ss=ss0, lp=np.asarray(logp_tau, np.float64)[rr0, ss0], Lp=z0.copy())
        if whiten:
            pairs_at.update(quu=z0.copy(), quv=z0.copy(), qvv=z0.copy())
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
    # each row's own first such innovation: its pairs are checked against the bound only from there, at the station's
    # own checkpoints (v2-oracle-0.8.1), so that a row's pruned value does not depend on the other rows of the call
    nz_any = np.any(X != 0.0, axis=1)
    k_nz_r = np.where(nz_any, np.argmax(X != 0.0, axis=1), np.iinfo(np.int64).max // 4)
    row_first = np.searchsorted(lags_k[:, 0] + look, k_nz_r + int(taus.min()), side="left")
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
        carma = p.xi_kind == "carma21"
        if carma:
            lam_c, w_c = carma_lam(p), carma_w(p)
        held: list[int] = []
        max_dropped = -big
    te_on = te is not None
    if te_on:
        if record is not None:
            raise ValueError("backward sampling with the tide error is not implemented")
        big = np.iinfo(np.int64).max
        H5, need_l, mu0, v0 = te["H5"], te["need"], te["mu0"], te["v0"]
        if len(need_l) < n:
            raise ValueError("the tide-error reference is shorter than the innovations")
        thr_l = _drop_thresholds(np.array([q_[0].min() if q_[0].size else big for q_ in need_l[:n]], np.int64))
    jn_all = np.floor_divide(lags_k[:, 0], BLOCK_MIN)
    jb, wb = block_of(lags_k)
    # flat (scenario, shift) pairs, sorted by scenario; pairs with zero prior mass are never made
    lp_full = np.asarray(logp_tau, np.float64)
    rr, ss = np.nonzero(np.isfinite(lp_full))
    lp = lp_full[rr, ss]
    M = rr.size
    m0, P0 = _prior_window(nw, p.rho)
    slots: list[tuple[str, int]] = []           # the components after the 2 nw block slots, in state order
    if te_on:                                   # the reference's tide error before the first innovation (shared)
        mt, Pt, held_l, max_dropped_l = te["snaps"][first]
        held_l = list(held_l)
        nt = mt.size
        m = np.zeros((M, 2 * nw + nt))
        P = np.zeros((M, 2 * nw + nt, 2 * nw + nt))
        m[:, :2 * nw] = m0
        m[:, 2 * nw:] = mt
        P[:, :2 * nw, :2 * nw] = P0
        P[:, 2 * nw:, 2 * nw:] = Pt
        slots = [("s", j) for j in range(TE_STATIC)] + [("l", k) for k in held_l]
    else:
        m = np.broadcast_to(m0, (M, 2 * nw)).copy()
        P = np.broadcast_to(P0, (M, 2 * nw, 2 * nw)).copy()
    Lp = np.zeros(M)
    if whiten:                                  # the signal mean's track (from zero) and the whitened sums
        m2 = np.zeros_like(m)
        quu, quv, qvv = np.zeros(M), np.zeros(M), np.zeros(M)
    if at_idx is not None:
        at_pos = {}
        for j, ia in enumerate(at_idx.tolist()):
            at_pos.setdefault(ia, []).append(j)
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
        slots = list(resume.get("slots") or [("x", k) for k in resume["held"]])
        if te_on:
            if not any(t == "s" for t, _ in slots):
                raise ValueError("cannot resume a filter without the tide error with it")
            held_l = list(resume["held_l"])
            max_dropped_l = int(resume["max_dropped_l"])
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
            if whiten:
                m2 = _mean_transition(m2, p.rho, nw)
            Jcur += 1
        if res_on:
            for kq in need[i]:
                if int(kq) not in held:
                    if int(kq) <= max_dropped:
                        raise RuntimeError("residual state needed after it was dropped")
                    if carma:
                        A_x, nb_x, V_x = _carma_cond(held, int(kq), lam_c)
                        ix = [off + slots.index((t_, hh)) for hh in nb_x for t_ in ("x", "v")]
                        m, P = _append_block(m, P, ix, A_x, V_x)
                        if whiten:
                            m2 = _mean_append(m2, ix, A_x, d=int(V_x.shape[0]))
                        slots += [("x", int(kq)), ("v", int(kq))]
                    else:
                        A_x, nb_x, var_x = _xi_cond(held, int(kq), phi)
                        ix = [off + slots.index(("x", hh)) for hh in nb_x]
                        m, P = _append(m, P, ix, A_x, var_x)
                        if whiten:
                            m2 = _mean_append(m2, ix, A_x)
                        slots.append(("x", int(kq)))
                    held.append(int(kq))
        if te_on:
            ks_l, cs_l = need_l[i]
            for kq in ks_l.tolist():
                if kq not in held_l:
                    if kq <= max_dropped_l:
                        raise RuntimeError("tide-error level needed after it was dropped")
                    A_l, nb_l, var_l = _l_cond(held_l, kq, int(te["k_end"]), float(te["var0"]), float(te["q"]))
                    ix = [off + slots.index(("l", hh)) for hh in nb_l]
                    m, P = _append(m, P, ix, A_l, var_l)
                    if whiten:
                        m2 = _mean_append(m2, ix, A_l)
                    held_l.append(kq)
                    slots.append(("l", kq))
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
            if p.mu_varies:
                V += c * mu_profile(p, int(lags_k[i, l]) - (Tf[rr] + tau_f[ss])) * a
            else:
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
                if carma:
                    hx = c * kap * Ep[rr, base]
                    h[:, off + slots.index(("x", kl))] += w_c[0] * hx
                    h[:, off + slots.index(("v", kl))] += w_c[1] * hx
                else:
                    h[:, off + slots.index(("x", kl))] += c * kap * Ep[rr, base]
        if te_on:
            j0 = off + slots.index(("s", 0))
            h[:, j0:j0 + TE_STATIC] += H5[i]
            for kq, cq in zip(ks_l.tolist(), cs_l.tolist(), strict=True):
                h[:, off + slots.index(("l", kq))] += cq
        Ph = np.matmul(P, h[:, :, None])[:, :, 0]
        sv = s2 + np.einsum("mi,mi->m", h, Ph)
        v = u[i] - V - np.einsum("mi,mi->m", h, m)
        if vbound:
            hPh = sv - s2
            if mix is not None:
                lb = mix_lw[i][None, :] - 0.5 * np.log(hPh[:, None] + s2 * mix_l2[None, :])
                bmx = lb.max(axis=1)
                bt = bmx + np.log(np.exp(lb - bmx[:, None]).sum(axis=1))
                if te_on:
                    bt = bt - float(te["lref0"][i])
                else:
                    l0 = mix_lw[i] - 0.5 * np.log(s2 * mix_l2) - 0.5 * u[i] * u[i] / (s2 * mix_l2)
                    l0m = float(l0.max())
                    bt = bt - (l0m + math.log(float(np.exp(l0 - l0m).sum())))
                svm = hPh + s2 * float(mix_l2.min())
            else:
                if te_on:
                    e0 = u[i] - mu0[i]
                    bt = 0.5 * e0 * e0 / v0[i] - 0.5 * np.log(sv / v0[i])
                else:
                    bt = u[i] * u[i] / (2.0 * s2) - 0.5 * np.log(sv / s2)
                svm = sv
            # before a row's own first innovation that can see its signal its predictive is the reference's: the
            # increment is 0 exactly there (the filter's covariance stays at most the assumed-density filter's)
            Lp += np.where(row_first[rr] > i, 0.0, bt)
            P -= (Ph[:, :, None] * Ph[:, None, :]) / svm[:, None, None]
        elif mix is not None:
            hPh = sv - s2
            svc = hPh[:, None] + s2 * mix_l2[None, :]                          # [M, K]
            lc = mix_lw[i][None, :] - 0.5 * np.log(svc) - 0.5 * (v * v)[:, None] / svc
            lmx = lc.max(axis=1)
            lmix = lmx + np.log(np.exp(lc - lmx[:, None]).sum(axis=1))
            if te_on:                                                           # (the reference's predictive)
                Lp += lmix - float(te["lref0"][i])
            else:
                l0 = mix_lw[i] - 0.5 * np.log(s2 * mix_l2) - 0.5 * u[i] * u[i] / (s2 * mix_l2)
                l0m = float(l0.max())
                Lp += lmix - (l0m + math.log(float(np.exp(l0 - l0m).sum())))
            rho = np.exp(lc - lmix[:, None])
            kap = (rho / svc).sum(axis=1)
            gam = kap - v * v * (rho * (1.0 / svc - kap[:, None]) ** 2).sum(axis=1)
            m += (kap * v)[:, None] * Ph
            P -= gam[:, None, None] * (Ph[:, :, None] * Ph[:, None, :])
        else:
            if te_on:
                e0 = u[i] - mu0[i]
                Lp += 0.5 * (e0 * e0 / v0[i] - v * v / sv) - 0.5 * np.log(sv / v0[i])
            else:
                Lp += (u[i] * u[i] - v * v * (s2 / sv)) / (2.0 * s2) - 0.5 * np.log(sv / s2)
            g = Ph / sv[:, None]
            if whiten:
                v2 = V - np.einsum("mi,mi->m", h, m2)
                act = row_first[rr] <= i
                quu += np.where(act, v * v / sv, 0.0)
                quv += np.where(act, v * v2 / sv, 0.0)
                qvv += np.where(act, v2 * v2 / sv, 0.0)
                m2 += g * v2[:, None]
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
        if at_idx is not None and i in at_pos:
            for j in at_pos[i]:
                pairs_at["Lp"][:, j] = Lp
                if whiten:
                    pairs_at["quu"][:, j], pairs_at["quv"][:, j], pairs_at["qvv"][:, j] = quu, quv, qvv
        if (res_on or te_on) and not (save is not None and i == n - 1):  # a saved state keeps what later data needs
            gone: list[tuple[str, int]] = []
            if res_on:
                tn = int(thr_next[i])
                below = [hk for hk in held if hk < tn]
                if below:
                    keep_k = max(below) if tn not in held else None
                    drop = [hk for hk in below if hk != keep_k]
                    if drop:
                        gone += [("x", hk) for hk in drop] + ([("v", hk) for hk in drop] if carma else [])
                        max_dropped = max(max_dropped, max(drop))
                        held = [hk for hk in held if hk not in drop]
            if te_on:
                tn = int(thr_l[i])
                below = [hk for hk in held_l if hk < tn]
                if below:
                    keep_k = max(below) if tn not in held_l else None
                    drop = [hk for hk in below if hk != keep_k]
                    if drop:
                        gone += [("l", hk) for hk in drop]
                        max_dropped_l = max(max_dropped_l, max(drop))
                        held_l = [hk for hk in held_l if hk not in drop]
            if gone:
                kc = np.ones(m.shape[1], bool)
                kc[[off + slots.index(g_) for g_ in gone]] = False
                kc = np.flatnonzero(kc)
                m = m[:, kc]
                if whiten:
                    m2 = m2[:, kc]
                P = P[:, kc[:, None], kc[None, :]]
                slots = [g_ for g_ in slots if g_ not in gone]
        if np.isfinite(prune_nats) and i % PRUNE_EVERY == PRUNE_EVERY - 1:
            keep = (tot >= np.repeat(mx, np.diff(np.r_[starts, M])) - prune_nats) | (row_first[rr] > i)
            if prune_group is not None and not keep.all():
                _, gk = np.unique(np.asarray(prune_group, np.int64)[rr] * lp_full.shape[1] + ss, return_inverse=True)
                keep = np.bincount(gk, weights=keep.astype(np.float64))[gk] > 0.0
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
                    max_dropped=max_dropped if res_on else 0, slots=list(slots))
        if te_on:
            save.update(held_l=list(held_l), max_dropped_l=max_dropped_l)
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
    # the residual (and tide-error level) minutes all of them hold (a minute only some hold is marginalised out of
    # those: it is older than every minute a later innovation needs, which every started filter holds after its last
    # innovation); the tide error's static components, when there, are in all of them
    sl = [list(s.get("slots") or [("x", h) for h in s["held"]]) for s in st]
    common = sorted(set.intersection(*[set(x) for x in sl]))
    hs = [k for t, k in common if t == "x"]
    off = 2 * int(st[0]["nw"])
    meta = {"started": True, "first": min(int(s["first"]) for s in st), "nw": int(st[0]["nw"]),
            "kmin": min(int(s["kmin"]) for s in st), "i": int(st[0]["i"]), "Jcur": int(st[0]["Jcur"]),
            "held": list(hs), "max_dropped": max(int(s["max_dropped"]) for s in st), "slots": list(common)}
    if any(t == "s" for t, _ in common):
        meta.update(held_l=[k for t, k in common if t == "l"],
                    max_dropped_l=max(int(s["max_dropped_l"]) for s in st))
    ns = off + len(common)
    npair = sum(int(s["rr"].size) for s in st)
    nrow = sum(int(s["prev"].size) for s in st)
    out = {k: np.empty((nrow if k == "prev" else npair,) + ((ns,) if k == "m" else (ns, ns) if k == "P" else ()),
                       np.result_type(*[s[k] for s in st]))
           for k in _STATE_KEYS}
    base = a = ap = 0
    for s, sls, n in zip(st, sl, sizes, strict=True):
        k = int(s["rr"].size)
        perm = np.r_[np.arange(off), off + np.array([sls.index(c) for c in common], np.int64)].astype(np.int64)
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
    extra = {}
    if p.mu_varies:
        extra["mu_profile"] = {"mu_a1": p.mu_late, "t1": p.t1, "t2": p.t2}
    if p.base_on:
        extra["base"] = base_meta(p)
    return [{"T": int(T[r]), "tau": int(tau[r]), "j0": j0, "mu_a": p.mu_a, "c": (sc[r] * Z[r]).tolist(),
             "e": (se[r] * Wc[r]).tolist(), **extra} for r in range(R)]
