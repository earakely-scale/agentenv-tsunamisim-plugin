"""V2 M2 real days: the pool rule, outage masks, the AR(2) noise model and the Ljung-Box whiteness test."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from tsunamisim_v2 import realday as R

ROOT = Path(__file__).resolve().parents[1]


def test_chi2_sf_matches_scipy():
    for k in (1, 2, 8, 18, 40):
        for q in (0.01, 0.5, 3.0, 17.3, 60.0, 200.0):
            assert R.chi2_sf(q, k) == pytest.approx(stats.chi2.sf(q, k), rel=1e-7, abs=1e-14)


def test_ljung_box_matches_the_formula():
    e = np.random.Generator(np.random.PCG64(1)).standard_normal(500)
    q, p = R.ljung_box(e, 20, 2)
    z = e - e.mean()
    n = z.size
    r = np.array([np.sum(z[k:] * z[:-k]) for k in range(1, 21)]) / np.sum(z * z)
    assert q == pytest.approx(n * (n + 2) * np.sum(r * r / (n - np.arange(1, 21))))
    assert p == pytest.approx(stats.chi2.sf(q, 18))
    assert p > 0.01


def test_fit_ar_recovers_an_ar2_with_gaps():
    model = {"p": 2, "phi": [0.6, -0.25], "sigma": 0.002, "mean": 0.0}
    x = R.simulate_ar(20000, model, np.random.Generator(np.random.PCG64(2)))
    x[::97] = np.nan
    fit = R.fit_ar(x, 2)
    assert fit["phi"] == pytest.approx([0.6, -0.25], abs=0.03)
    assert fit["sigma"] == pytest.approx(0.002, rel=0.03)
    e = R.innovations(x, fit)
    assert R.ljung_box(e, 20, 2)[1] > 0.001
    assert math.isfinite(R.ar_loglik(x, fit))


def test_fit_ar_is_stationary():
    x = np.cumsum(np.random.Generator(np.random.PCG64(3)).standard_normal(3000))    # a random walk
    assert R.is_stationary(R.fit_ar(x, 2)["phi"])


def test_outage_runs_round_trip():
    ok = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0], bool)
    runs = R.runs_of_false(ok)
    assert runs == [(2, 4), (5, 6), (8, 9)]
    assert np.array_equal(R.mask_from_runs(ok.size, runs), ok)


def test_select_blocks_follows_its_rule():
    quakes = [R.day_epoch(2018, 6, 1) + 3600.0, R.day_epoch(2021, 2, 10)]
    a = R.select_blocks(quakes, seed=7)
    assert a == R.select_blocks(quakes, seed=7)
    assert len(a) == R.N_BLOCKS
    starts = sorted(R.day_epoch(*map(int, (b["days"][0][:4], b["days"][0][5:7], b["days"][0][8:10]))) for b in a)
    assert min(np.diff(starts)) >= R.MIN_BLOCK_GAP_DAYS * R.DAY_S
    for s in starts:
        for q in quakes:
            assert not (s + R.SPAN_ALL[0] * R.DAY_S <= q < s + R.SPAN_ALL[1] * R.DAY_S)
    years = [b["days"][0][:4] for b in a]
    assert all(years.count(str(y)) in (7, 8) for y in range(2016, 2026))


def test_pinned_pool_matches_the_rule():
    pool = json.loads((ROOT / "data" / "v2" / "realdays" / "pool.json").read_text())
    quakes = [R.day_epoch(*map(int, (q[:4], q[5:7], q[8:10]))) + int(q[11:13]) * 3600 + int(q[14:16]) * 60
              + int(q[17:19]) for q in pool["exclusion"]["quake_times_utc"]]
    blocks = R.select_blocks(quakes, seed=pool["seed"])
    assert [b["block_id"] for b in blocks] == [b["block_id"] for b in pool["blocks"]]
    assert sum(len(b["days"]) for b in pool["blocks"]) == 365


def _dense_predictive(y: np.ndarray, phi, sigma: float):
    """Brute force: every finite sample's mean and variance given every finite sample before it, from the dense
    stationary covariance."""
    n = y.size
    g = R.ar_autocov(phi, sigma, n)
    fin = np.flatnonzero(np.isfinite(y))
    out = []
    for q, k in enumerate(fin):
        J = fin[:q]
        if J.size == 0:
            out.append((k, 0.0, g[0]))
            continue
        S = g[np.abs(J[:, None] - J[None, :])]
        r = g[k - J]
        a = np.linalg.solve(S, r)
        out.append((k, float(a @ y[J]), float(g[0] - r @ a)))
    return out


def test_ar_autocov_matches_the_yule_walker_recursion():
    phi, sigma = [0.5, -0.3, 0.1], 0.7
    g = R.ar_autocov(phi, sigma, 30)
    x = R.simulate_ar(400000, {"p": 3, "phi": phi, "sigma": sigma, "mean": 0.0}, np.random.Generator(np.random.PCG64(5)))
    emp = np.array([np.mean(x[h:] * x[:x.size - h]) for h in range(6)])
    assert emp == pytest.approx(g[:6], abs=0.01)
    for h in range(4, 31):
        assert g[h] == pytest.approx(phi[0] * g[h - 1] + phi[1] * g[h - 2] + phi[2] * g[h - 3], abs=1e-12)


@pytest.mark.parametrize("phi", [[0.7], [0.6, -0.25], [0.4, 0.1, -0.2, 0.15, 0.1]])
def test_ar_predict_is_the_exact_gaussian_predictive_with_gaps(phi):
    model = {"p": len(phi), "phi": phi, "sigma": 0.3, "mean": 0.05}
    rng = np.random.Generator(np.random.PCG64(7))
    x = R.simulate_ar(160, model, rng)
    x[[3, 4, 10, 25, 26, 27, 28, 29, 30, 31, 60, 62, 64, 66, 100]] = np.nan
    x[110:125] = np.nan
    pr = R.ar_predict(x, model, span_max=400)
    dense = _dense_predictive(x - model["mean"], phi, 0.3)
    assert not pr["approx"].any()
    assert [k for k, _, _ in dense] == list(pr["k"])
    for q, (k, mu, v) in enumerate(dense):
        assert pr["e"][q] == pytest.approx((x[k] - model["mean"]) - mu, abs=1e-9)
        assert pr["sd"][q] ** 2 == pytest.approx(v, rel=1e-9)
    ll = -0.5 * sum(math.log(2 * math.pi * v) + ((x[k] - model["mean"]) - mu) ** 2 / v for k, mu, v in dense)
    assert R.ar_exact_loglik(x, model, span_max=400) == pytest.approx(ll, rel=1e-12)
    # the default cap: exact except on samples flagged approx, which stay close
    pc = R.ar_predict(x, model)
    ok = ~pc["approx"]
    assert pc["e"][ok] == pytest.approx(pr["e"][ok], abs=1e-9)
    assert pc["e"] == pytest.approx(pr["e"], abs=1e-3)


def test_fit_ar_bic_recovers_the_order():
    rng = np.random.Generator(np.random.PCG64(11))
    for phi in ([0.6, -0.25], [0.5, 0.0, 0.0, 0.0, 0.3]):
        model = {"p": len(phi), "phi": phi, "sigma": 0.01, "mean": 0.3}
        x = R.simulate_ar(6000, model, rng)
        x[::113] = np.nan
        x[2000:2040] = np.nan
        fit = R.fit_ar_bic(x)
        assert fit["p"] == len(phi)
        assert fit["phi"] == pytest.approx(phi, abs=0.05)
        assert fit["sigma"] == pytest.approx(0.01, rel=0.05)
        assert R.is_stationary(fit["phi"])
        assert min(fit["bic_by_p"], key=fit["bic_by_p"].get) == fit["p"]


def test_te_filter_is_the_exact_gaussian_predictive():
    """AR(p) + tide-error state: the batched filter's one-step predictives after t_end equal dense Gaussian
    conditioning on every earlier finite sample (AR stationary over the whole window, tide error after t_end)."""
    rng = np.random.Generator(np.random.PCG64(21))
    phi = np.array([[0.5, 0.2, -0.1], [0.3, -0.2, 0.25]])
    sigma = np.array([0.002, 0.003])
    n_pre, n_post, dt_h = 40, 30, 0.25
    tau = dt_h * np.arange(n_post)
    p0 = np.array([[4e-5, 1e-5, 9e-6, 9e-6, 2e-5, 2e-5], [1e-5, 4e-5, 1e-6, 1e-6, 5e-6, 5e-6]])
    q = np.array([3e-6, 1e-6])
    Y = rng.standard_normal((2, n_pre + n_post)) * 0.01
    Y[:, [5, 6, 20, n_pre - 1, n_pre + 3, n_pre + 4, n_pre + 17]] = np.nan
    m_ar, P_ar = R.ar_lag_state(Y[:, :n_pre], phi, sigma)
    out = R.te_filter(Y[:, n_pre:], m_ar, P_ar, phi, sigma, tau, p0, q)
    B = R.te_basis(tau)
    for w in range(2):
        g = R.ar_autocov(phi[w], float(sigma[w]), n_pre + n_post)
        idx = np.arange(n_pre + n_post)
        C = g[np.abs(idx[:, None] - idx[None, :])]
        Cs = B @ np.diag(p0[w]) @ B.T + q[w] * np.minimum(tau[:, None], tau[None, :])
        C[n_pre:, n_pre:] += Cs
        fin = np.flatnonzero(np.isfinite(Y[w]))
        ll = 0.0
        for k in fin[fin >= n_pre]:
            J = fin[fin < k]
            a = np.linalg.solve(C[np.ix_(J, J)], C[J, k])
            mu, v = float(a @ Y[w, J]), float(C[k, k] - C[J, k] @ a)
            j = k - n_pre
            assert out["e"][w, j] == pytest.approx(Y[w, k] - mu, abs=1e-12)
            assert out["v"][w, j] == pytest.approx(v, rel=1e-8)
            ll += -0.5 * (math.log(2 * math.pi * v) + (Y[w, k] - mu) ** 2 / v)
        assert out["loglik"][w] == pytest.approx(ll, rel=1e-9)
    assert np.isnan(out["e"][:, 3]).all()
    # no tide error: the plain AR predictive (ar_predict) after t_end
    plain = R.te_filter(Y[:, n_pre:], m_ar, P_ar, phi, sigma, tau, np.zeros((2, 6)), np.zeros(2))
    pr = R.ar_predict(Y[0], {"p": 3, "phi": phi[0].tolist(), "sigma": float(sigma[0]), "mean": 0.0}, span_max=400)
    sel = pr["k"] >= n_pre
    assert plain["e"][0][pr["k"][sel] - n_pre] == pytest.approx(pr["e"][sel], abs=1e-12)
    assert np.sqrt(plain["v"][0][pr["k"][sel] - n_pre]) == pytest.approx(pr["sd"][sel], rel=1e-9)


def test_tide_band_amplitudes():
    tau = np.arange(0, 72, 0.25)
    tide = 0.3 + 0.01 * tau + 0.4 * np.cos(R.TE_OMEGA_D * tau + 0.3) + 0.9 * np.sin(R.TE_OMEGA_S * tau - 1.0)
    a_d, a_s = R.tide_band_amplitudes(tau, tide)
    assert a_d == pytest.approx(0.4, abs=1e-9)
    assert a_s == pytest.approx(0.9, abs=1e-9)
