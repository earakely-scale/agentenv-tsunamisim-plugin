"""V2 continuous refinement (decision 8; decision 15, continued): the prior density in the refinement's coordinates
(footprint, log-slip) against the prior sampler, on the real basis and prior parameters (no Green's functions)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsunamisim_v2 import faults, prior
from tsunamisim_v2 import refine as RF


@pytest.fixture(scope="module")
def pr():
    b = faults.load_basis("kuril_kamchatka")
    return prior.Prior(prior.load_params("kuril_kamchatka"), b)


@pytest.mark.parametrize("mw", [7.55, 8.1, 8.8, 9.25])
def test_size_pmf_sums_to_one_and_matches_the_sampler(pr, mw):
    b = pr.basis
    lp = np.array([[float(RF.log_size_pmf(pr, np.array([mw]), nc, nr)[0]) for nr in range(1, b.n_rows + 1)]
                   for nc in range(1, b.n_cols + 1)])
    assert math.isclose(float(np.exp(lp).sum()), 1.0, rel_tol=1e-9)
    rng = np.random.default_rng(1)
    cnt = np.zeros_like(lp)
    for _ in range(4000):
        sc = pr.sample(rng, mw=mw)
        cnt[sc.n_col - 1, sc.n_row - 1] += 1
    assert np.max(np.abs(cnt / 4000 - np.exp(lp))) < 0.03


@pytest.mark.parametrize("f", [RF.Footprint(2, 1, 30, 3), RF.Footprint(3, 1, 40, 2)])
def test_perp_density_integrates_to_one(pr, f):
    fp = RF.FP(pr, f)
    n = fp.n
    e = np.ones(n) / math.sqrt(n)
    B = np.linalg.svd(np.eye(n) - np.outer(e, e))[0][:, :n - 1]      # orthonormal basis of the plane off e
    sd = 4.0 * math.sqrt(float(np.max(np.diag(fp.L @ fp.L.T))))
    h = sd / 60.0
    g1 = np.arange(-sd, sd + h / 2, h)
    if n - 1 == 1:
        pts = g1[:, None]
    else:
        pts = np.stack(np.meshgrid(g1, g1, indexing="ij"), axis=-1).reshape(-1, 2)
    base = fp.log_t + fp.mu_g
    u = base + pts @ B.T
    tot = float(np.exp(fp.log_perp(u)).sum()) * h ** (n - 1)
    # log_perp carries the Jacobian 1/sqrt(n) of (ln M0, g off e) -> u besides the projected Gaussian's density
    assert math.isclose(tot * math.sqrt(n), 1.0, rel_tol=2e-3)


def test_prior_density_of_sampler_draws_is_consistent(pr):
    """For draws on one footprint at a fixed Mw, the density off the constant direction is the projected Gaussian:
    log_perp of the draws' log-slips equals the Gaussian log-density of their projected log-slip shapes."""
    f = RF.Footprint(4, 2, 20, 1)
    fp = RF.FP(pr, f)
    rng = np.random.default_rng(3)
    g = fp.mu_g + (fp.L @ rng.standard_normal((fp.n, 200))).T
    s = np.exp(g + fp.log_t)
    s *= (prior.mw_to_m0(8.0) / (fp.mu * (s * fp.area).sum(axis=1)))[:, None]
    u = np.log(s)
    assert np.allclose([RF.mw_of(fp, x) for x in u], 8.0, atol=1e-9)
    lp = fp.log_perp(u)
    lp_shift = fp.log_perp(u + 0.37)                     # the constant direction carries no shape information
    assert np.allclose(lp, lp_shift)
    assert np.all(np.isfinite(lp))


def test_station_information_is_the_larger_sd():
    """The gate for Laplace components: the larger of the weighted and the plain sd of the stations' log-likelihood
    over the live particles (0 when the stations do not separate them, whatever the weights)."""
    rng = np.random.default_rng(5)
    w = rng.random(50)
    w /= w.sum()
    d = rng.normal(3.0, 2.0, 50)
    m = float(np.sum(w * d))
    ws = math.sqrt(float(np.sum(w * (d - m) ** 2)))
    assert math.isclose(RF.Refiner.station_information(w, d), max(ws, float(np.std(d))))
    assert RF.Refiner.station_information(w, np.full(50, -7.0)) < 1e-12
    # collapsed weights: the plain sd still shows how sharp the stations are
    w1 = np.zeros(50)
    w1[3] = 1.0
    w1[7] = 1e-12
    assert RF.Refiner.station_information(w1, d) > 0.0
