"""The gauge noise-fix candidates (docs/v2/oracle.md, "The gauge noise fix"): the AR order rule, the gauge tide error
with the scale mixture (the reference filter and the station filter's assumed-density step against the Gaussian
filter, the exact first innovation and zero-signal rows), and a candidate file's keys through the stream builder.
Synthetic series only."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import test_v2_discrepancy as TD

from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R

LAM = np.array([1.0, 5.0, 40.0])
W = np.array([0.95, 0.04, 0.01])


def _case(coef, n_s=120, k0=-30, seed=1):
    rng = np.random.default_rng(seed)
    X = TD.series()
    T = Dz.arrival_index(X)
    ks = k0 + np.arange(n_s)
    p_ = len(coef) - 1
    lags = np.stack([ks[p_:] - lag for lag in range(p_ + 1)], axis=1)
    u = rng.normal(0, 0.01, lags.shape[0])
    return X, T, lags, np.asarray(coef, float), u


@pytest.mark.parametrize("params", ["plain", "residual"])
def test_tide_error_with_a_one_component_mixture_is_the_gaussian_tide_error_filter(params):
    pp = {"plain": TD.P, "residual": TD.PR}[params]
    X, T, lags, coef, u = _case([1.0, -0.5, 0.2])
    n = lags.shape[0]
    sig = 0.004
    g = Dz.te_reference(lags, coef, u, sig, 0, TD.TE_P0, TD.TE_Q)
    for mx in ((np.array([1.0]), np.zeros((n, 1))), (np.array([1.0, 1.0]), np.log(np.full((n, 2), 0.5)))):
        t1 = Dz.te_reference(lags, coef, u, sig, 0, TD.TE_P0, TD.TE_Q, mix=mx)
        assert np.isclose(t1["loglik"], g["loglik"], atol=1e-8)
        assert np.allclose(t1["mu0"], g["mu0"], atol=1e-12) and np.allclose(t1["v0"], g["v0"], atol=1e-14)
        a = Dz.station_loglik(X, T, pp, lags, coef, u, sig, prune_nats=np.inf, te=g)
        b = Dz.station_loglik(X, T, pp, lags, coef, u, sig, prune_nats=np.inf, te=t1, mix=mx)
        assert np.allclose(a, b, atol=1e-8)


def test_tide_error_reference_with_the_mixture_is_exact_for_the_first_innovation():
    _X, _T, lags, coef, u = _case([1.0, -0.4, 0.1], k0=-1)
    n = lags.shape[0]
    sig = 0.004
    u[0] = 0.2
    t1 = Dz.te_reference(lags, coef, u, sig, 0, TD.TE_P0, TD.TE_Q, mix=(LAM, np.tile(np.log(W), (n, 1))))
    v_te = float(TD.dense_te_cov(lags, coef, 0, TD.TE_P0, TD.TE_Q, 1)[0, 0])
    want = math.log(sum(w * math.exp(-0.5 * u[0] ** 2 / (v_te + (sig * lm) ** 2))
                        / math.sqrt(2 * math.pi * (v_te + (sig * lm) ** 2)) for lm, w in zip(LAM, W, strict=True)))
    assert np.isclose(t1["lref0"][0] - 0.5 * math.log(2 * math.pi), want, atol=1e-10)


@pytest.mark.parametrize("params", ["plain", "residual"])
def test_tide_error_with_the_mixture_gives_zero_signal_rows_zero(params):
    """A scenario whose series is 0 everywhere is the reference itself: its increments are 0; a mixture reference
    with a station filter without it (or the reverse) is refused."""
    pp = {"plain": TD.P, "residual": TD.PR}[params]
    X, T, lags, coef, u = _case([1.0, -0.5, 0.2], seed=3)
    n = lags.shape[0]
    X = np.vstack([X, np.zeros((1, X.shape[1]))])
    X[-1, 5] = 1e-9                                     # (a row the filter starts on, with a negligible series)
    T = Dz.arrival_index(X)
    mx = (LAM, np.tile(np.log(W), (n, 1)))
    u[40] += 0.5
    t1 = Dz.te_reference(lags, coef, u, 0.004, 0, TD.TE_P0, TD.TE_Q, mix=mx)
    inc = Dz.station_loglik(X, T, pp, lags, coef, u, 0.004, prune_nats=np.inf, te=t1, mix=mx)
    assert np.all(np.isfinite(inc)) and np.abs(inc[-1]).max() < 1e-6
    with pytest.raises(ValueError):
        Dz.station_loglik(X, T, pp, lags, coef, u, 0.004, prune_nats=np.inf, te=t1)
    with pytest.raises(ValueError):
        Dz.station_loglik(X, T, pp, lags, coef, u, 0.004, prune_nats=np.inf,
                          te=Dz.te_reference(lags, coef, u, 0.004, 0, TD.TE_P0, TD.TE_Q), mix=mx)


def test_ar_order_rule():
    rng = np.random.default_rng(11)
    x = R.simulate_ar(1440, {"p": 4, "phi": [0.9, -0.3, 0.25, -0.2], "sigma": 0.003}, rng)
    assert O.gauge_ar_order(x, None) == O.AR_ORDER
    assert O.gauge_ar_order(x, {"order": 5}) == 5
    assert O.gauge_ar_order(x, {"order": "bic", "p_max": 16}) == R.fit_ar_bic(x, 16)["p"] >= 4
    mix = {"lam": [1.0, 25.0], "w_pre": [0.97, 0.03], "bands_min": [0], "classes_f5": [0.0, 1e-9, 0.002, 0.01],
           "w_post": [[[0.99, 0.01]]] * 4, "ar": {"order": "bic", "p_max": 16}}
    m = O.fit_noise(x, "gauge", mix)
    assert m["p"] == len(m["phi"]) == R.fit_ar_bic(x, 16)["p"]


def test_candidate_gauge_stream_carries_the_order_and_the_tide_error():
    rng = np.random.default_rng(12)
    origin = 1.0e9
    t = origin + 60.0 * np.arange(-1440, 1440)
    tide = 0.5 * np.cos(2 * math.pi * (t - origin) / (12.42 * 3600)) + 0.2 * np.sin(2 * math.pi * (t - origin) / 86164)
    x = R.simulate_ar(t.size, {"p": 3, "phi": [0.9, -0.3, 0.2], "sigma": 0.003}, rng)
    g = SimpleNamespace(t=t, raw=tide + x, tide=tide, dt=60.0, latency_s=0.0, gauge_id="x")
    te = {"form": "relative", "sigma_l": 1.0, "sqrt_q": 0.5, "sigma_d": 1.0, "kappa_D": 0.01, "kappa_S": 0.01}
    base = {"lam": [1.0, 25.0], "w_pre": [0.97, 0.03], "bands_min": [0], "classes_f5": [0.0],
            "w_post": [[[0.99, 0.01]]]}
    st0 = O.gauge_stream(g, origin, origin + 86400.0, 0, None, 1.0, base)
    st = O.gauge_stream(g, origin, origin + 86400.0, 0, None, 1.0, {**base, "ar": {"order": "bic"}, "te": te})
    assert st0.model["p"] == 2 and st0.te is None and st0.t[0] == origin - 120.0
    p = st.model["p"]
    assert p >= 3 and st.t[0] == origin - 60.0 * p
    assert st.te["t_end"] == origin and st.te["A_S"] == pytest.approx(0.5, rel=0.02)
    assert st.te["A_D"] == pytest.approx(0.2, rel=0.1)              # (K1 against the band's mean frequency)
    rr = (g.raw - tide)[(t >= origin - 86400.0) & (t < origin)]
    assert st.te["rrms"] == pytest.approx(float(np.std(rr)))
    p0, q = R.te_prior(te, st.te["A_D"], st.te["A_S"], st.te["rrms"])
    assert np.allclose(st.te["p0"], p0[0]) and st.te["q"] == pytest.approx(float(q[0]))
    seq = O.disc_sequence([st], origin)
    assert seq["te"]["k_end"] == 0 and seq["lags_k"].shape[1] == p + 1 and "mix_lam" in seq
