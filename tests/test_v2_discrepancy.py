"""V2 station discrepancy (decision 15, continued): the world's draw, and the oracle's Kalman filter against the exact
dense Gaussian marginal likelihood, on SYNTHETIC series."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import oracle as O

P = Dz.ClassParams(mu_tau=0.3, s_tau=0.4, r_tau=0.02, tau_cap=3, mu_a=0.8, c0=0.3, c1=0.9, e0=0.5, e1=1.2, t1=20,
                   t2=60, rho=0.6)


def series(R=4, K=240, seed=0):
    t = np.arange(K)
    X = np.zeros((R, K))
    for r in range(R):
        t0 = 40 + 7 * r
        X[r] = np.where(t >= t0, np.sin((t - t0) / 6.0) * np.exp(-(t - t0) / 80.0) * (0.1 + 0.05 * r), 0.0)
    return X


def dense_te_cov(lags, coef, k_end, p0, q, m_):
    """The tide error's covariance of the first m_ innovations (v2-oracle-0.6), built from its definition: the static
    five through ``realday.te_basis`` and the level as a random walk from k_end (cov var0 + q min(s, t) / 60 h)."""
    from tsunamisim_v2 import realday as R

    coef = np.broadcast_to(np.asarray(coef, float), lags.shape)[:m_]
    lags = lags[:m_]
    B = R.te_basis(((lags - k_end) / 60.0).ravel()).reshape(lags.shape + (6,))
    H5 = np.einsum("il,ilj->ij", coef, B[..., 1:])
    ks = np.unique(lags[lags >= k_end])
    Hl = np.zeros((m_, ks.size))
    for lag in range(lags.shape[1]):
        on = lags[:, lag] >= k_end
        Hl[np.flatnonzero(on), np.searchsorted(ks, lags[on, lag])] += coef[on, lag]
    mn = np.minimum.outer(ks, ks) - k_end
    Sl = p0[0] + q * mn / 60.0
    return H5 @ np.diag(p0[1:]) @ H5.T + Hl @ Sl @ Hl.T


def dense_base(x, T, p):
    """v2-disc-3's base series written out minute by minute: b x(m) + (1 - b) (mean of x over m - h .. m + h, 0 before
    minute 0, x[K-1] past the end), b the profile hf_keep0 to hf_keep in m - T (x itself by default)."""
    if not p.base_on:
        return x
    h = p.hf_win // 2
    out = np.empty(x.size)
    for m in range(x.size):
        win = [x[i] if 0 <= i < x.size else (0.0 if i < 0 else x[-1]) for i in range(m - h, m + h + 1)]
        b = float(Dz.profile(m - T, p.keep_early, p.hf_keep, p.t1, p.t2))
        out[m] = b * x[m] + (1.0 - b) * float(np.mean(win))
    return out


def dense_loglik(X, T, p, lags, coef, u, sigma, m_, te_cov=None):
    """log sum_tau P(tau) N(u[:m]; V_tau, sigma^2 I + H_tau Lam_tau H_tau^T), relative to N(u[:m]; 0, sigma^2 I)
    (``te_cov``: plus the tide error's covariance in both). coef [p+1] or per row [n, L]; sigma scalar, [n] or one sd
    per used innovation [m]."""
    coef = np.broadcast_to(np.asarray(coef, np.float64), lags.shape)
    sg = np.asarray(sigma, np.float64)
    s2 = (sg ** 2 if sg.ndim and sg.size == m_ else np.broadcast_to(sg ** 2, (lags.shape[0],)))[:m_]
    taus = Dz.tau_support(p, float(T.max()))
    lpt = Dz.tau_logpmf(p, T, taus)
    jmin = (lags.min() - Dz.RAMP_MIN) // Dz.BLOCK_MIN - 1
    jmax = lags.max() // Dz.BLOCK_MIN + 1
    blocks = np.arange(jmin, jmax + 1)
    nb = blocks.size
    Rm = p.rho ** np.abs(np.subtract.outer(np.arange(nb), np.arange(nb)))
    out = []
    for r in range(X.shape[0]):
        xb = dense_base(X[r], float(T[r]), p)               # v2-disc-3's base series (X[r] itself by default)
        ll = []
        for tau in taus:
            sc, se = Dz.block_sigmas(p, np.array(float(T[r])), np.array(float(tau)), blocks)
            Lam = np.zeros((2 * nb, 2 * nb))
            Lam[:nb, :nb] = np.outer(sc, sc) * Rm
            Lam[nb:, nb:] = np.outer(se, se) * Rm
            V = np.zeros(m_)
            H = np.zeros((m_, 2 * nb))
            for lag in range(lags.shape[1]):
                k = lags[:m_, lag]
                a, d = Dz.shifted(xb, k, int(tau))
                j, w = Dz.block_of(k)
                V += coef[:m_, lag] * Dz.mu_profile(p, k - (T[r] + tau)) * a
                for i in range(m_):
                    b = j[i] - jmin
                    H[i, b] += coef[i, lag] * w[i] * a[i]
                    H[i, nb + b] += coef[i, lag] * w[i] * d[i]
                    H[i, b - 1] += coef[i, lag] * (1 - w[i]) * a[i]
                    H[i, nb + b - 1] += coef[i, lag] * (1 - w[i]) * d[i]
            C = np.diag(s2) + H @ Lam @ H.T
            if p.residual_on():
                # the additive residual: xi over every sample minute >= 0, stationary (AR(1) or carma21)
                ks = np.unique(lags[:m_][lags[:m_] >= 0])
                Sx = Dz.xi_corr(p, np.subtract.outer(ks, ks))
                Hx = np.zeros((m_, ks.size))
                for lag in range(lags.shape[1]):
                    k = lags[:m_, lag]
                    env = Dz.envelope_at(xb, k - int(tau))
                    kap = Dz.profile(k - (T[r] + tau), p.kappa0, p.kappa1, p.t1, p.t2)
                    for i in range(m_):
                        if k[i] >= 0:
                            Hx[i, np.searchsorted(ks, k[i])] += coef[i, lag] * kap[i] * env[i]
                C = C + Hx @ Sx @ Hx.T
            res = u[:m_] - V
            if te_cov is not None:
                C = C + te_cov
                C0 = np.diag(s2) + te_cov
                _, ld = np.linalg.slogdet(C)
                _, ld0 = np.linalg.slogdet(C0)
                ll.append(-0.5 * (res @ np.linalg.solve(C, res) + ld) + 0.5 * (u[:m_] @ np.linalg.solve(C0, u[:m_])
                                                                                + ld0))
                continue
            _, ld = np.linalg.slogdet(C)
            ll.append(-0.5 * (res @ np.linalg.solve(C, res) + ld) + 0.5 * (np.sum(u[:m_] ** 2 / s2)
                                                                            + np.sum(np.log(s2))))
        tot = np.array(ll) + lpt[r]
        fin = np.isfinite(tot)
        out.append(float(np.log(np.exp(tot[fin] - tot[fin].max()).sum()) + tot[fin].max()))
    return np.array(out)


@pytest.mark.parametrize("step,coef,n_s,k0", [(1, [1.0, -0.5, 0.2], 200, -5), (1, [1.0], 160, 0),
                                              (5, [1.0, -0.3, 0.1], 45, -10), (15, [1.0, -0.4, 0.1], 15, -30)])
def test_filter_equals_the_dense_marginal_likelihood(step, coef, n_s, k0):
    rng = np.random.default_rng(step)
    X = series()
    T = Dz.arrival_index(X)
    ks = k0 + step * np.arange(n_s)
    p_ = len(coef) - 1
    lags = np.stack([ks[p_:] - step * lag for lag in range(p_ + 1)], axis=1)
    u = rng.normal(0, 0.01, lags.shape[0])
    inc = Dz.station_loglik(X, T, P, lags, np.asarray(coef), u, 0.004, prune_nats=np.inf)
    for m_ in (lags.shape[0] // 3, lags.shape[0]):
        ref = dense_loglik(X, T, P, lags, np.asarray(coef), u, 0.004, m_)
        assert np.allclose(inc[:, :m_].sum(axis=1), ref, atol=1e-8, rtol=1e-10)


PR = Dz.ClassParams(**{**P.to_json(), "kappa0": 0.4, "kappa1": 0.8, "xi_efold": 2.5})


@pytest.mark.parametrize("step,coef,n_s,k0", [(1, [1.0, -0.5, 0.2], 200, -5), (1, [1.0], 160, 0),
                                              (5, [1.0, -0.3, 0.1], 45, -10), (15, [1.0, -0.4, 0.1], 15, -30)])
def test_filter_with_the_residual_equals_the_dense_marginal_likelihood(step, coef, n_s, k0):
    """The additive residual (v2-disc-2) in the filter: its xi states added from their AR(1) conditionals and dropped
    when no later innovation needs them, against the dense Gaussian marginal."""
    rng = np.random.default_rng(10 + step)
    X = series()
    T = Dz.arrival_index(X)
    ks = k0 + step * np.arange(n_s)
    p_ = len(coef) - 1
    lags = np.stack([ks[p_:] - step * lag for lag in range(p_ + 1)], axis=1)
    u = rng.normal(0, 0.01, lags.shape[0])
    inc = Dz.station_loglik(X, T, PR, lags, np.asarray(coef), u, 0.004, prune_nats=np.inf)
    for m_ in (lags.shape[0] // 3, lags.shape[0]):
        ref = dense_loglik(X, T, PR, lags, np.asarray(coef), u, 0.004, m_)
        assert np.allclose(inc[:, :m_].sum(axis=1), ref, atol=1e-8, rtol=1e-10)


def test_filter_with_the_residual_on_interleaved_streams():
    """Two streams of one station (1-min and 6-min samples, interleaved in time): residual minutes are added between
    held ones (the AR(1) bridge), still the dense marginal."""
    rng = np.random.default_rng(21)
    X = series(R=3)
    T = Dz.arrival_index(X)
    a = np.arange(30, 120)
    la = np.stack([a[2:] - lag for lag in range(3)], axis=1)
    b = np.arange(0, 240, 6)
    lb = np.stack([b[2:] - 6 * lag for lag in range(3)], axis=1)
    lags = np.concatenate([la, lb])
    order = np.argsort(lags[:, 0], kind="stable")
    lags = lags[order]
    coef = np.array([1.0, -0.3, 0.1])
    u = rng.normal(0, 0.01, lags.shape[0])
    inc = Dz.station_loglik(X, T, PR, lags, coef, u, 0.004, prune_nats=np.inf)
    ref = dense_loglik(X, T, PR, lags, coef, u, 0.004, lags.shape[0])
    assert np.allclose(inc.sum(axis=1), ref, atol=1e-8, rtol=1e-10)


# v2-disc-3: the base series (part of x's minute-to-minute content replaced by its 5-min running mean), a late mean
# amplitude, and the carma21 residual (Matern-3/2 plus an OU-like part, rough; or the smooth Matern-3/2 alone)
P3 = Dz.ClassParams(**{**PR.to_json(), "mu_a1": 0.55, "xi_kind": "carma21", "xi_rough": 0.6, "xi_efold": 3.0,
                       "hf_keep": 0.3, "hf_win": 5})
P3S = Dz.ClassParams(**{**P3.to_json(), "xi_rough": 0.0, "hf_keep": 0.0, "hf_win": 3})
P3V = Dz.ClassParams(**{**P3S.to_json(), "hf_keep": 0.2, "hf_win": 5, "hf_keep0": 1.0})    # the first wave kept
P3_ALL = {"rough": P3, "smooth": P3S, "first-wave-kept": P3V}


@pytest.mark.parametrize("step,coef,n_s,k0", [(1, [1.0, -0.5, 0.2], 200, -5), (1, [1.0], 160, 0),
                                              (5, [1.0, -0.3, 0.1], 45, -10), (15, [1.0, -0.4, 0.1], 15, -30)])
@pytest.mark.parametrize("params", list(P3_ALL))
def test_v2_disc_3_filter_equals_the_dense_marginal_likelihood(step, coef, n_s, k0, params):
    """v2-disc-3 in the filter: the base series (its share kept fixed, or on the first-wave-to-late profile), the
    late mean amplitude, and carma21's two states per held minute (added from their Matern-3/2 conditionals, dropped
    together), against the dense Gaussian marginal."""
    pp = P3_ALL[params]
    rng = np.random.default_rng(40 + step)
    X = series()
    T = Dz.arrival_index(X)
    ks = k0 + step * np.arange(n_s)
    p_ = len(coef) - 1
    lags = np.stack([ks[p_:] - step * lag for lag in range(p_ + 1)], axis=1)
    u = rng.normal(0, 0.01, lags.shape[0])
    inc = Dz.station_loglik(X, T, pp, lags, np.asarray(coef), u, 0.004, prune_nats=np.inf)
    for m_ in (lags.shape[0] // 3, lags.shape[0]):
        ref = dense_loglik(X, T, pp, lags, np.asarray(coef), u, 0.004, m_)
        assert np.allclose(inc[:, :m_].sum(axis=1), ref, atol=1e-8, rtol=1e-10)


@pytest.mark.parametrize("params", list(P3_ALL))
def test_v2_disc_3_filter_on_interleaved_streams(params):
    """carma21's bridge: residual minutes added between held ones condition on both neighbours' two states."""
    pp = P3_ALL[params]
    rng = np.random.default_rng(22)
    X = series(R=3)
    T = Dz.arrival_index(X)
    a = np.arange(30, 120)
    la = np.stack([a[2:] - lag for lag in range(3)], axis=1)
    b = np.arange(0, 240, 6)
    lb = np.stack([b[2:] - 6 * lag for lag in range(3)], axis=1)
    lags = np.concatenate([la, lb])
    lags = lags[np.argsort(lags[:, 0], kind="stable")]
    coef = np.array([1.0, -0.3, 0.1])
    u = rng.normal(0, 0.01, lags.shape[0])
    inc = Dz.station_loglik(X, T, pp, lags, coef, u, 0.004, prune_nats=np.inf)
    ref = dense_loglik(X, T, pp, lags, coef, u, 0.004, lags.shape[0])
    assert np.allclose(inc.sum(axis=1), ref, atol=1e-8, rtol=1e-10)


def test_v2_disc_3_filter_resumes_and_merges():
    """v2-disc-3 with the tide error: chunks filtered over a prefix, merged and resumed, give the one-pass increments
    (carma21's ("x", k) and ("v", k) slots carried through ``merge_states``)."""
    rng = np.random.default_rng(8)
    X = series(R=6)
    T = Dz.arrival_index(X)
    ks = -30 + np.arange(180)
    coef = np.array([1.0, -0.5, 0.2])
    lags = np.stack([ks[2:] - lag for lag in range(3)], axis=1)
    u = rng.normal(0, 0.01, lags.shape[0])
    te = Dz.te_reference(lags, coef, u, 0.004, -12, TE_P0, TE_Q)
    full = Dz.station_loglik(X, T, P3, lags, coef, u, 0.004, prune_nats=np.inf, te=te)
    h = 120
    s1, s2 = {}, {}
    a1 = Dz.station_loglik(X[:3], T[:3], P3, lags[:h], coef, u[:h], 0.004, prune_nats=np.inf, save=s1, te=te)
    a2 = Dz.station_loglik(X[3:], T[3:], P3, lags[:h], coef, u[:h], 0.004, prune_nats=np.inf, save=s2, te=te)
    assert any(t == "v" for t, _ in s1["slots"])
    mg = Dz.merge_states([s1, s2], [3, 3])
    b = Dz.station_loglik(X, T, P3, lags, coef, u, 0.004, prune_nats=np.inf, resume=mg, te=te)
    got = np.concatenate([a1, a2])[:, :h].sum(axis=1) + b.sum(axis=1)
    assert np.allclose(got, full.sum(axis=1), atol=1e-9, rtol=1e-10)


def test_v2_disc_3_draws_follow_the_model():
    """apply under v2-disc-3: the mean is the late-profiled mu times the shifted base series; the residual has sd
    kappa env(base series) and carma21's lag correlations (Monte Carlo over seeds)."""
    X = series()[0]
    p = Dz.ClassParams(kappa0=0.5, kappa1=0.5, xi_efold=3.0, xi_kind="carma21", xi_rough=0.6, mu_a=0.9, mu_a1=0.6,
                       t1=20, t2=60, hf_keep=0.3, hf_win=5)
    d0 = Dz.draw(np.random.default_rng(0), X, p)
    xb = Dz.base_series(X, 0.3, 5)
    k = np.arange(X.size)
    a, _ = Dz.shifted(xb, k, d0["tau"])
    mu = Dz.mu_profile(p, k - (d0["T"] + d0["tau"]))
    ys = np.array([Dz.apply(X, Dz.draw(np.random.default_rng(s), X, p)) - mu * a for s in range(3000)])
    env = Dz.envelope_at(xb, k)
    assert np.allclose(ys.mean(axis=0), 0.0, atol=4 * 0.5 * env.max() / math.sqrt(3000))
    sd = ys.std(axis=0)
    big = env > 0.3 * env.max()
    assert np.allclose(sd[big], 0.5 * env[big], rtol=0.08)
    for lag in (1, 2, 5):
        r = np.mean(ys[:, 100:150] * ys[:, 100 + lag:150 + lag]) / np.mean(ys[:, 100:150] ** 2)
        assert abs(r - float(Dz.xi_corr(p, lag))) < 0.05
    # the smooth part: carma21's xi has far smaller second differences than an AR(1) of the same e-fold
    xc = np.concatenate([Dz.xi_series_carma(s, 400, 3.0, 0.0) for s in range(50)])
    xa = np.concatenate([Dz.xi_series(s, 400, math.exp(-1 / 3.0)) for s in range(50)])
    assert np.std(np.diff(xc, 2)) < 0.35 * np.std(np.diff(xa, 2))


def test_v2_disc_3_first_wave_kept_in_apply():
    """apply with the base share on its profile: with no block terms and no residual, the perturbed series is the
    profiled mu times the shifted base series, the base kept whole (x itself) through the first wave."""
    X = series()[1]
    p = Dz.ClassParams(mu_tau=0.3, s_tau=1.5, tau_cap=3, mu_a=0.9, mu_a1=0.6, t1=20, t2=60, hf_keep=0.1, hf_win=5,
                       hf_keep0=1.0)
    k = np.arange(X.size)
    for s in range(6):
        d = Dz.draw(np.random.default_rng(s), X, p)
        assert d["base"]["hf_keep0"] == 1.0
        xb = dense_base(X, float(d["T"]), p)
        assert np.allclose(xb[: d["T"] + 20], X[: d["T"] + 20]) and not np.allclose(xb, X)
        a, _ = Dz.shifted(xb, k, d["tau"])
        want = Dz.mu_profile(p, k - (d["T"] + d["tau"])) * a
        assert np.allclose(Dz.apply(X, json.loads(json.dumps(d))), want, atol=1e-14)


def test_v2_disc_3_parameters_round_trip_and_validate():
    d = json.loads(json.dumps(P3.to_json()))
    assert Dz.params_from_json(d) == P3
    assert Dz.params_from_json(json.loads(json.dumps(P3V.to_json()))) == P3V
    assert P3V.base_on and P3V.base_varies and not P3.base_varies and Dz.base_half(P3V) == 2
    assert Dz.ClassParams(hf_keep0=0.5).base_on and Dz.ClassParams(hf_keep0=0.5).on()
    assert P3.xi_dim == 2 and PR.xi_dim == 1 and P3.mu_varies and not PR.mu_varies
    assert Dz.base_half(P3) == 2 and Dz.base_half(PR) == 0
    assert Dz.base_series(series(), 1.0, 5) is not None
    with pytest.raises(ValueError):
        Dz.ClassParams(xi_kind="nope")
    with pytest.raises(ValueError):
        Dz.ClassParams(hf_keep=1.5)
    with pytest.raises(ValueError):
        Dz.ClassParams(hf_keep0=-0.1)
    assert Dz.ClassParams().to_json() == {k: getattr(Dz.OFF, k) for k in Dz.PARAM_KEYS[:15]}


TE_P0 = np.array([0.02, 0.03, 0.006, 0.005, 0.007, 0.004]) ** 2      # (level, d, a_D, b_D, a_S, b_S) variances
TE_Q = 0.004                                                          # the level's random-walk variance per hour


@pytest.mark.parametrize("step,coef,n_s,k0,k_end", [(1, [1.0, -0.5, 0.2], 200, -40, -25), (1, [1.0], 160, -10, 0),
                                                    (15, [1.0, -0.4, 0.1], 30, -300, -200),
                                                    (15, [1.0, -0.4, 0.1, 0.05, -0.02], 30, -300, -120)])
@pytest.mark.parametrize("params", ["plain", "residual", "disc3"])
def test_filter_with_the_tide_error_equals_the_dense_marginal_likelihood(step, coef, n_s, k0, k_end, params):
    """v2-oracle-0.6: the tide error (static five and the random-walk level, from k_end) in the filter, started from
    the reference's state where the signal begins, against the dense Gaussian marginal; increments are relative to
    the tide error alone, whose own log-likelihood is the dense one too."""
    pp = {"plain": P, "residual": PR, "disc3": P3}[params]
    rng = np.random.default_rng(100 + step + len(coef))
    X = series()
    T = Dz.arrival_index(X)
    ks = k0 + step * np.arange(n_s)
    p_ = len(coef) - 1
    lags = np.stack([ks[p_:] - step * lag for lag in range(p_ + 1)], axis=1)
    u = rng.normal(0, 0.01, lags.shape[0])
    sig = 0.004
    te = Dz.te_reference(lags, np.asarray(coef), u, sig, k_end, TE_P0, TE_Q)
    n = lags.shape[0]
    C0 = sig ** 2 * np.eye(n) + dense_te_cov(lags, coef, k_end, TE_P0, TE_Q, n)
    _, ld0 = np.linalg.slogdet(C0)
    assert np.isclose(te["loglik"], -0.5 * (u @ np.linalg.solve(C0, u) + ld0 + n * math.log(2 * math.pi)),
                      atol=1e-8, rtol=1e-10)
    inc = Dz.station_loglik(X, T, pp, lags, np.asarray(coef), u, sig, prune_nats=np.inf, te=te)
    for m_ in (n // 3, n):
        ref = dense_loglik(X, T, pp, lags, np.asarray(coef), u, sig, m_,
                           te_cov=dense_te_cov(lags, coef, k_end, TE_P0, TE_Q, m_))
        assert np.allclose(inc[:, :m_].sum(axis=1), ref, atol=1e-8, rtol=1e-10)


@pytest.mark.parametrize("te_on", [False, True])
@pytest.mark.parametrize("params", ["plain", "residual", "disc3"])
def test_filter_with_transient_rows_equals_the_dense_marginal_likelihood(params, te_on):
    """dartsim-3: a 1-min stream whose seismic-transient window carries the exact rows of ``oracle.transient_rows``
    (wide rows with their own coefficients and sd, the detecting minute left out), between plain rows, through the
    station filter (discrepancy, residual, tide error) against the dense Gaussian marginal."""
    from tsunamisim_v2 import oracle as O

    pp = {"plain": P, "residual": PR, "disc3": P3}[params]
    rng = np.random.default_rng(31)
    X = series()
    T = Dz.arrival_index(X)
    k0, n_s, a, b = -20, 150, 62, 74                  # the window: minutes 42..53, over the signal's start
    y = rng.normal(0, 0.01, n_s)
    y[a] = np.nan                                      # the detecting whole minute
    v = (0.03 * (1.0 + np.arange(b - a)) ** -0.8) ** 2
    t = 60.0 * (k0 + np.arange(n_s))
    st = O.Stream(sid="dart1:X", kind="dart1", rkind="dart", row=0, t=t, e=y, release=t + 60.0,
                  model={"p": 2, "phi": [0.5, 0.2], "sigma": 0.004, "mean": 0.0,
                         "transient": {"a": a, "b": b, "v": v.tolist(), "exact": True}})
    it = O.innovation_terms(st, -1e12)
    lags, coef, u, sig = k0 + it["lags"], it["coef"], it["u"], it["sigma"]
    assert lags.shape[1] > 3 and np.ptp(sig) > 0.0 and a not in it["k"]
    n = lags.shape[0]
    k_end = -12
    te = Dz.te_reference(lags, coef, u, sig, k_end, TE_P0, TE_Q) if te_on else None
    inc = Dz.station_loglik(X, T, pp, lags, coef, u, sig, prune_nats=np.inf, te=te)
    for m_ in (n // 2, n):
        tc = dense_te_cov(lags, coef, k_end, TE_P0, TE_Q, m_) if te_on else None
        ref = dense_loglik(X, T, pp, lags, coef, u, sig, m_, te_cov=tc)
        assert np.allclose(inc[:, :m_].sum(axis=1), ref, atol=1e-8, rtol=1e-10)


def test_tide_error_filter_resumes_and_merges():
    """With the tide error: two chunks of rows filtered over a prefix, merged and resumed over the rest, give the
    one-pass increments (the oracle's stage-to-stage path); a scenario-free row gets 0 (up to rounding)."""
    rng = np.random.default_rng(7)
    X = series(R=6)
    X[2] = 0.0
    T = Dz.arrival_index(X)
    ks = -30 + np.arange(180)
    coef = np.array([1.0, -0.5, 0.2])
    lags = np.stack([ks[2:] - lag for lag in range(3)], axis=1)
    u = rng.normal(0, 0.01, lags.shape[0])
    te = Dz.te_reference(lags, coef, u, 0.004, -12, TE_P0, TE_Q)
    full = Dz.station_loglik(X, T, PR, lags, coef, u, 0.004, prune_nats=np.inf, te=te)
    assert np.allclose(full[2], 0.0, atol=1e-12)     # (in a chunk with signal: 0 up to the two filters' rounding)
    h = 120
    s1, s2 = {}, {}
    a1 = Dz.station_loglik(X[:3], T[:3], PR, lags[:h], coef, u[:h], 0.004, prune_nats=np.inf, save=s1, te=te)
    a2 = Dz.station_loglik(X[3:], T[3:], PR, lags[:h], coef, u[:h], 0.004, prune_nats=np.inf, save=s2, te=te)
    mg = Dz.merge_states([s1, s2], [3, 3])
    b = Dz.station_loglik(X, T, PR, lags, coef, u, 0.004, prune_nats=np.inf, resume=mg, te=te)
    got = np.concatenate([a1, a2])[:, :h].sum(axis=1) + b.sum(axis=1)
    assert np.allclose(got, full.sum(axis=1), atol=1e-9, rtol=1e-10)


def test_residual_draws_have_the_model_variance():
    """apply's residual: zero mean and sd kappa(t') env(k - tau) at each minute (Monte Carlo over seeds)."""
    X = series()[0]
    p = Dz.ClassParams(kappa0=0.5, kappa1=0.5, xi_efold=2.0)
    ys = np.array([Dz.apply(X, Dz.draw(np.random.default_rng(s), X, p)) - X for s in range(3000)])
    env = Dz.envelope_at(X, np.arange(X.size))
    assert np.allclose(ys.mean(axis=0), 0.0, atol=4 * 0.5 * env.max() / math.sqrt(3000))
    sd = ys.std(axis=0)
    big = env > 0.3 * env.max()
    assert np.allclose(sd[big], 0.5 * env[big], rtol=0.08)
    r1 = np.mean(ys[:, 100:150] * ys[:, 101:151]) / np.mean(ys[:, 100:150] ** 2)
    assert abs(r1 - math.exp(-0.5)) < 0.05


def test_pruning_drops_only_negligible_shifts():
    rng = np.random.default_rng(3)
    X = series(R=6)
    T = Dz.arrival_index(X)
    ks = np.arange(-2, 230)
    lags = np.stack([ks[2:] - lag for lag in range(3)], axis=1)
    # data from scenario 2 with its own discrepancy, so shifts separate
    d = Dz.draw(rng, X[2], P)
    y = Dz.apply(X[2], d)
    coef = np.array([1.0, -0.5, 0.2])
    e = np.concatenate([np.zeros(2), y[:230]]) + rng.normal(0, 0.002, 232)
    u = coef[0] * e[2:] + coef[1] * e[1:-1] + coef[2] * e[:-2]
    a = Dz.station_loglik(X, T, P, lags, coef, u, 0.002, prune_nats=np.inf)
    b = Dz.station_loglik(X, T, P, lags, coef, u, 0.002, prune_nats=60.0)
    assert np.allclose(a.sum(axis=1), b.sum(axis=1), atol=1e-4)


def test_zero_discrepancy_gives_the_plain_innovation_terms():
    rng = np.random.default_rng(5)
    X = series()
    T = Dz.arrival_index(X)
    ks = np.arange(-2, 200)
    lags = np.stack([ks[2:] - lag for lag in range(3)], axis=1)
    coef = np.array([1.0, -0.4, 0.1])
    u = rng.normal(0, 0.01, lags.shape[0])
    inc = Dz.station_loglik(X, T, Dz.ClassParams(), lags, coef, u, 0.01)
    V = sum(coef[lag] * Dz.extended(X, lags[:, lag]) for lag in range(3))
    plain = V * (u[None, :] - 0.5 * V) / 0.01 ** 2
    assert np.allclose(inc, plain, atol=1e-9)


def test_draw_is_seeded_and_apply_mixes_blocks():
    X = series()[1]
    d1 = Dz.draw(np.random.default_rng(11), X, P)
    d2 = Dz.draw(np.random.default_rng(11), X, P)
    assert d1 == d2
    assert np.array_equal(Dz.apply(X, None), X)
    k = np.arange(X.size)
    _j, w = Dz.block_of(k)
    assert np.all((w >= 0) & (w <= 1)) and np.all(w[(k % Dz.BLOCK_MIN) >= Dz.RAMP_MIN] == 1.0)
    # with zero coefficients the world is the shifted, mu_a-scaled series
    d0 = {**d1, "c": [0.0] * len(d1["c"]), "e": [0.0] * len(d1["e"])}
    a, _ = Dz.shifted(X, k, d1["tau"])
    assert np.allclose(Dz.apply(X, d0), P.mu_a * a)
    # apply_at reads the lattice at epoch times and is 0 before the origin
    t = 1000.0 + 60.0 * np.arange(-3, 20)
    v = Dz.apply_at(X, d1, t, 1000.0)
    assert np.all(v[:3] == 0.0) and np.allclose(v[3:], Dz.apply(X, d1)[:20])


def test_tau_pmf_is_normalised_on_its_support():
    T = np.array([0, 50, 400, 2000])
    taus = Dz.tau_support(P, float(T.max()))
    lp = Dz.tau_logpmf(P, T, taus)
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0)
    assert np.all(np.abs(taus - round(P.mu_tau)) <= P.tau_cap)
    off = Dz.ClassParams()
    assert np.array_equal(Dz.tau_support(off, 500.0), [0])


def test_committed_parameters_load_and_are_on():
    dp = Dz.load_params()
    assert dp["version"] == Dz.VERSION and Dz.params_on(dp)
    doc = dp["doc"]
    assert doc["sources"]["residuals"]["sha256"] and doc["sources"]["summary"]["sha256"]
    assert "/Users/" not in json.dumps(doc)
    for c in Dz.CLASSES:
        p = dp[c]
        assert p.c0 >= 0 and p.e0 >= 0 and -1 < p.rho < 1 and p.tau_cap >= 0


def test_oracle_station_filter_reduces_to_the_plain_terms(tmp_path):
    from fixtures import v2_season_toy as TY

    from tsunamisim_v2 import greens

    store_path, _ = TY.make_store(tmp_path / "greens.npz")
    cat = TY.make_catalogue(store_path, tmp_path / "cat.npz")
    store = greens.GreensStore(store_path, kinds=("dart", "gauge", "zone"))
    origin = 1.7e9
    rng = np.random.default_rng(2)
    t = origin + 60.0 * np.arange(-2, 300)
    st = O.Stream(sid="gauge:toy", kind="gauge", rkind="gauge", row=0, t=t, e=rng.normal(0, 0.01, t.size),
                  release=t + 60.0, model={"p": 2, "phi": [0.5, -0.2], "sigma": 0.01, "mean": 0.0}, scale_col=0,
                  f_g=1.3)
    grid = O.episode_grid(origin, origin + 180.0, origin + 86400.0)
    a, _ = O.station_loglik_increments(cat, store, [st], origin, grid)
    zero = {"version": Dz.VERSION, "dart": Dz.ClassParams(), "gauge": Dz.ClassParams()}
    b, _ = O.station_loglik_disc(cat, store, [st], origin, grid, zero)
    assert np.allclose(np.cumsum(a, axis=1), np.cumsum(b, axis=1), atol=1e-7)


def test_oracle_station_filter_reduces_to_the_plain_terms_with_a_transient(tmp_path):
    """dartsim-3: a DART 1-min stream with an exact seismic-transient window (wide rows, ``oracle.transient_rows``),
    padded in ``disc_sequence`` to the width of its widest row: with zero discrepancy the station filter gives the
    plain terms, which differ from the same stream's with the window left out."""
    from fixtures import v2_season_toy as TY

    from tsunamisim_v2 import greens

    store_path, _ = TY.make_store(tmp_path / "greens.npz")
    cat = TY.make_catalogue(store_path, tmp_path / "cat.npz")
    store = greens.GreensStore(store_path, kinds=("dart", "gauge", "zone"))
    origin = 1.7e9
    rng = np.random.default_rng(3)
    t = origin + 60.0 * np.arange(-2, 400)
    e = rng.normal(0, 0.002, t.size)
    a, b = 40, 52
    e[a] = np.nan
    v = (0.05 * (1.0 + np.arange(b - a)) ** -0.8) ** 2
    e[a + 1:b] += np.sqrt(v[1:]) * rng.standard_normal(b - a - 1)
    model = {"p": 2, "phi": [0.5, 0.2], "sigma": 0.002, "mean": 0.0,
             "transient": {"a": a, "b": b, "v": v.tolist(), "exact": True}}
    st = O.Stream(sid="dart1:toy", kind="dart1", rkind="dart", row=0, t=t, e=e, release=t + 60.0, model=model,
                  uplift=True)
    seq = O.disc_sequence([st], origin)
    assert seq["lags_k"].shape[1] > 3 and np.all(seq["coef"][seq["coef"].shape[0] // 2:, 3:] == 0.0)
    grid = O.episode_grid(origin, origin + 180.0, origin + 86400.0)
    a1, _ = O.station_loglik_increments(cat, store, [st], origin, grid)
    zero = {"version": Dz.VERSION, "dart": Dz.ClassParams(), "gauge": Dz.ClassParams()}
    b1, _ = O.station_loglik_disc(cat, store, [st], origin, grid, zero)
    assert np.abs(a1).max() > 1.0
    assert np.allclose(np.cumsum(a1, axis=1), np.cumsum(b1, axis=1), atol=1e-7)
    masked = dataclasses.replace(st, e=np.where((np.arange(t.size) >= a) & (np.arange(t.size) < b), np.nan, e),
                                 model={k: v_ for k, v_ in model.items() if k != "transient"})
    c1, _ = O.station_loglik_increments(cat, store, [masked], origin, grid)
    assert not np.allclose(a1.sum(axis=1), c1.sum(axis=1))


def test_ffbs_draws_follow_the_exact_conditional():
    """With one shift, the block coefficients given the data are Gaussian: the FFBS draws' mean and covariance match
    the dense posterior (Monte Carlo tolerance), and blocks with no data keep the chain's prior."""
    p = Dz.ClassParams(mu_tau=0.0, s_tau=0.0, r_tau=0.0, tau_cap=0, mu_a=0.9, c0=0.3, c1=0.9, e0=0.5, e1=1.2,
                       t1=20, t2=60, rho=0.5)
    rng = np.random.default_rng(7)
    x = series(R=1)[0]
    K = x.size
    coef = np.array([1.0, -0.5, 0.2])
    ks = np.arange(0, 150)
    lags = np.stack([ks[2:] - lag for lag in range(3)], axis=1)
    d_true = Dz.draw(np.random.default_rng(3), x, p)
    y = Dz.apply(x, d_true) + rng.normal(0, 0.004, K)
    yk = Dz.extended(y, lags)
    u = yk @ coef
    sigma = 0.004
    n = 6000
    X = np.repeat(x[None], n, axis=0)
    T = Dz.arrival_index(X)
    draws = Dz.ffbs_draws(X, T, p, lags, coef, u, sigma, np.random.default_rng(11))
    jj = np.arange(-1, K // Dz.BLOCK_MIN + 2)
    sc, _se = Dz.block_sigmas(p, np.array(float(T[0])), np.array(0.0), jj)
    Zs = np.array([np.asarray(d["c"])[:jj.size] for d in draws]) / sc
    # dense posterior of the standardized blocks given all innovations (exact Gaussian conditioning)
    nb = jj.size
    Rm = p.rho ** np.abs(np.subtract.outer(np.arange(nb), np.arange(nb)))
    Lam = np.zeros((2 * nb, 2 * nb))
    Lam[:nb, :nb] = Rm
    Lam[nb:, nb:] = Rm
    V = np.zeros(lags.shape[0])
    H = np.zeros((lags.shape[0], 2 * nb))
    for lag in range(3):
        k = lags[:, lag]
        a, dd = Dz.shifted(x, k, 0)
        j, w = Dz.block_of(k)
        V += coef[lag] * p.mu_a * a
        b = j - jj[0]
        sci, sei = Dz.block_sigmas(p, np.array(float(T[0])), np.array(0.0), j)
        scm, sem = Dz.block_sigmas(p, np.array(float(T[0])), np.array(0.0), j - 1)
        np.add.at(H, (np.arange(k.size), b), coef[lag] * w * a * sci)
        np.add.at(H, (np.arange(k.size), nb + b), coef[lag] * w * dd * sei)
        np.add.at(H, (np.arange(k.size), b - 1), coef[lag] * (1 - w) * a * scm)
        np.add.at(H, (np.arange(k.size), nb + b - 1), coef[lag] * (1 - w) * dd * sem)
    C = sigma ** 2 * np.eye(V.size) + H @ Lam @ H.T
    G = Lam @ H.T @ np.linalg.inv(C)
    mpost = G @ (u - V)
    Ppost = Lam - G @ H @ Lam
    held = np.arange(1, 8)                       # blocks 0..6: the data's blocks (minutes 0..149 after the ramp)
    se_mc = np.sqrt(np.diag(Ppost)[held] / n)
    assert np.all(np.abs(Zs[:, held].mean(axis=0) - mpost[held]) <= 5 * se_mc + 1e-3)
    assert np.allclose(np.cov(Zs[:, held].T), Ppost[np.ix_(held, held)], atol=0.06)
    late = np.arange(12, nb)                     # blocks well past the data: the stationary prior
    assert np.all(np.abs(Zs[:, late].std(axis=0) - 1.0) < 0.06)


def _piece_bound(X, a, b, T, pp, lags, coef, u, sig, te):
    """(v2-oracle-0.9.3 audit) The proven bound of log L over eps in [a, b] per row and innovation: per pair, the
    variance floor at a (vbound) plus the smallest whitened misfit over the scale factors in [e^(a-b), 1] of X e^b
    (whiten); a log-sum-exp over the pairs."""
    n = lags.shape[0]
    pv, pw = {"at": np.arange(n)}, {"at": np.arange(n)}
    Dz.station_loglik(X * np.exp(a), T, pp, lags, coef, u, np.full(n, sig), te=te, vbound=True, pairs_at=pv)
    Dz.station_loglik(X * np.exp(b), T, pp, lags, coef, u, np.full(n, sig), te=te, whiten=True, pairs_at=pw)
    assert np.array_equal(pv["rr"], pw["rr"]) and np.array_equal(pv["ss"], pw["ss"])
    quu, quv, qvv = pw["quu"], pw["quv"], pw["qvv"]
    beta = np.clip(np.where(qvv > 0, -quv / np.maximum(qvv, 1e-300), 0.0), 0.0, 1.0 - math.exp(a - b))
    tot = pv["lp"][:, None] + pv["Lp"] - 0.5 * (quu + 2 * beta * quv + beta * beta * qvv)
    out = np.full((X.shape[0], n), -np.inf)
    for r in range(X.shape[0]):
        k = pv["rr"] == r
        if k.any():
            mx = tot[k].max(axis=0)
            out[r] = mx + np.log(np.exp(tot[k] - mx).sum(axis=0))
    return out


@pytest.mark.parametrize("seed", [0, 3])
def test_piece_bound_is_above_the_likelihood_over_the_piece(seed):
    """(v2-oracle-0.9.3) The offline audit's bound of the cumulative log L over a piece of eps (variance floor at its
    low end, smallest whitened misfit over the piece's scales): never below the exact (unpruned or pruned) value at 41
    points of the piece, with and without the residual and the tide error, on narrow and wide pieces, a strong wave
    in the data or not."""
    rng = np.random.default_rng(seed)
    X = series(R=5, seed=seed)
    T = Dz.arrival_index(X)
    coef = np.array([1.0, -0.5, 0.2])
    ks = -5 + np.arange(140)
    lags = np.stack([ks[2:] - lag for lag in range(3)], axis=1)
    n = lags.shape[0]
    sig = 0.004
    u = rng.normal(0, sig, n)
    kk = np.clip(lags[:, 0], 0, X.shape[1] - 1)
    u += rng.uniform(0.2, 5.0) * X[rng.integers(0, X.shape[0]), kk] * (lags[:, 0] >= 0) * 0.7
    for pp in (P, PR):
        for te in (None, Dz.te_reference(lags, coef, u, sig, 0, TE_P0, TE_Q)):
            for a, b in ((-3.0, -2.9), (-1.0, 1.0), (0.0, 0.05), (-3.04, 3.04)):
                B = _piece_bound(X, a, b, T, pp, lags, coef, u, sig, te)
                for e in np.linspace(a, b, 41):
                    for pr in (np.inf, 50.0):
                        v = np.cumsum(Dz.station_loglik(X * np.exp(e), T, pp, lags, coef, u, np.full(n, sig), te=te,
                                                        prune_nats=pr), axis=1)
                        assert np.all(v <= B + 1e-9 * np.maximum(1.0, np.abs(B))), (a, b, e)
