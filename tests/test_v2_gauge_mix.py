"""v2-oracle-0.8: the gauge innovations a Gaussian scale mixture (docs/v2/oracle.md, "v2-oracle-0.8"). The AR fit
with mixture innovations, the assumed-density filter against the Gaussian filter and the exact one-innovation
mixture, the zone latent reweighted, the draw sets' mixture likelihood, the per-innovation band weights, and the
season's flag. Synthetic series only. (The conditional draws' importance weights against brute force are in
test_v2_integrated.py.)"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import test_v2_discrepancy as TD

from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import integrated as INT
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R
from tsunamisim_v2 import zoneint as ZI

LAM = np.array([1.0, 5.0, 40.0])
W = np.array([0.95, 0.04, 0.01])


def _lags(step, coef, n_s, k0):
    ks = k0 + step * np.arange(n_s)
    p_ = len(coef) - 1
    return np.stack([ks[p_:] - step * lag for lag in range(p_ + 1)], axis=1)


@pytest.mark.parametrize("params", [TD.P, TD.PR])
def test_one_component_mixture_is_the_gaussian_filter(params):
    rng = np.random.default_rng(3)
    X = TD.series()
    T = Dz.arrival_index(X)
    coef = np.array([1.0, -0.5, 0.2])
    lags = _lags(1, coef, 200, -5)
    u = rng.normal(0, 0.01, lags.shape[0])
    sig = np.full(lags.shape[0], 0.004)
    g = Dz.station_loglik(X, T, params, lags, coef, u, sig, prune_nats=np.inf)
    one = Dz.station_loglik(X, T, params, lags, coef, u, sig, prune_nats=np.inf,
                            mix=(np.array([1.0]), np.zeros((lags.shape[0], 1))))
    two = Dz.station_loglik(X, T, params, lags, coef, u, sig, prune_nats=np.inf,
                            mix=(np.array([1.0, 1.0]), np.log(np.full((lags.shape[0], 2), 0.5))))
    assert np.allclose(one, g, atol=1e-9) and np.allclose(two, g, atol=1e-9)


@pytest.mark.parametrize("params", [TD.P, TD.PR])
def test_mixture_filter_is_exact_for_the_first_innovation(params):
    """The assumed-density filter is exact for one innovation: the mixture of the dense Gaussian marginals, one per
    component, relative to the scenario-free mixture density."""
    rng = np.random.default_rng(4)
    X = TD.series()
    T = Dz.arrival_index(X)
    coef = np.array([1.0, -0.4, 0.1])
    lags = _lags(1, coef, 30, 70)                      # every row's signal is on
    u = rng.normal(0, 0.01, lags.shape[0])
    u[0] = 0.3                                          # an outlier
    sig = 0.004
    inc = Dz.station_loglik(X, T, params, lags, coef, u, np.full(lags.shape[0], sig), prune_nats=np.inf,
                            mix=(LAM, np.tile(np.log(W), (lags.shape[0], 1))))
    A = []
    ref = []
    for lam, w in zip(LAM, W, strict=True):
        s = sig * lam
        n0 = -0.5 * (u[0] / s) ** 2 - math.log(s)
        A.append(math.log(w) + TD.dense_loglik(X, T, params, lags, coef, u, s, 1) + n0)
        ref.append(math.log(w) + n0)
    A = np.array(A)
    want = np.log(np.exp(A - A.max(axis=0)).sum(axis=0)) + A.max(axis=0)
    ref = np.array(ref)
    want -= np.log(np.exp(ref - ref.max()).sum()) + ref.max()
    assert np.allclose(inc[:, 0], want, atol=1e-9)


@pytest.mark.parametrize("seed,outlier", [(6, 0.0), (8, 0.05)])
def test_mixture_filter_against_exact_enumeration(seed, outlier):
    """The assumed-density filter is an approximation after the first innovation: against the exact likelihood (the
    sum over every indicator sequence of 6 innovations of the dense Gaussian marginals) with the season's gauge
    discrepancy parameters, mixture noise (and a 12-sigma outlier), its error in the rows' relative
    log-likelihoods (what moves the row posterior) is below 0.1 nat without the outlier and 0.5 with it
    (docs/v2/oracle.md, "v2-oracle-0.8": measured 0.02-0.09 and 0.45)."""
    import itertools
    import json

    g = json.loads((ROOT / "data" / "v2" / "discrepancy" / "discrepancy.json").read_text())["params"]["gauge"]
    params = Dz.ClassParams(**{k: v for k, v in g.items() if k in Dz.ClassParams.__dataclass_fields__})
    lam, w = np.array([1.0, 2.25, 30.0]), np.array([0.8, 0.18, 0.02])
    rng = np.random.default_rng(seed)
    X = TD.series()
    T = Dz.arrival_index(X)
    coef, m, sig = np.array([1.0, -0.4, 0.1]), 6, 0.004
    lags = _lags(1, coef, m + 2, 70)
    c0 = (rng.random(lags.shape[0])[:, None] > np.cumsum(w)[None, :-1]).sum(axis=1)
    u = rng.normal(0, 1.0, lags.shape[0]) * sig * lam[c0]
    u[2] += outlier
    adf = Dz.station_loglik(X, T, params, lags[:m], coef, u[:m], np.full(m, sig), prune_nats=np.inf,
                            mix=(lam, np.tile(np.log(w), (m, 1)))).sum(axis=1)
    A = []
    for cs in itertools.product(range(lam.size), repeat=m):
        s = sig * lam[list(cs)]
        n0 = float(np.sum(-0.5 * (u[:m] / s) ** 2 - np.log(s)))
        A.append(float(np.sum(np.log(w[list(cs)]))) + np.asarray(TD.dense_loglik(X, T, params, lags, coef, u, s, m)) + n0)
    A = np.array(A)
    exact = np.log(np.exp(A - A.max(axis=0)).sum(axis=0)) + A.max(axis=0)
    ref = sum(math.log(sum(wl * math.exp(-0.5 * (u[i] / (sig * lm)) ** 2) / lm for lm, wl in zip(lam, w, strict=True)))
              for i in range(m)) - m * math.log(sig)
    d = adf - (exact - ref)
    assert float(d.max() - d.min()) < (0.5 if outlier else 0.1)
    assert float(np.abs(d).max()) < (0.5 if outlier else 0.1)


def test_mixture_filter_bounds_an_outlier():
    """A 500-sigma innovation inside the wave moves the rows' Gaussian log-likelihoods apart by hundreds of nats; under
    the mixture by a small fraction of a nat."""
    rng = np.random.default_rng(5)
    X = TD.series(R=6)
    T = Dz.arrival_index(X)
    coef = np.array([1.0, -0.5, 0.2])
    lags = _lags(1, coef, 200, -5)
    u = rng.normal(0, 0.004, lags.shape[0])
    sig = np.full(lags.shape[0], 0.004)
    mix = (LAM, np.tile(np.log(W), (lags.shape[0], 1)))
    out = u.copy()
    out[90] += 2.0
    spread = {}
    for name, mx in (("gauss", None), ("mix", mix)):
        a = Dz.station_loglik(X, T, TD.P, lags, coef, u, sig, prune_nats=np.inf, mix=mx).sum(axis=1)
        b = Dz.station_loglik(X, T, TD.P, lags, coef, out, sig, prune_nats=np.inf, mix=mx).sum(axis=1)
        d = b - a
        spread[name] = float(d.max() - d.min())
    assert spread["gauss"] > 300.0 and spread["mix"] < 0.1


def test_fit_ar_mix_recovers_the_core_and_phi():
    rng = np.random.default_rng(6)
    model = {"p": 2, "phi": [1.2, -0.3], "sigma": 0.005, "lam": [1.0, 30.0], "w": [0.98, 0.02]}
    x = R.simulate_ar_mix(1440, model, rng)
    x[rng.choice(1440, 40, replace=False)] = np.nan
    ls = R.fit_ar(x, 2)
    mx = R.fit_ar_mix(x, 2, [1.0, 30.0], [0.98, 0.02])
    assert ls["sigma"] > 2.0 * 0.005                       # least squares: the outliers inflate sigma
    assert abs(mx["sigma"] / 0.005 - 1.0) < 0.1
    assert np.allclose(mx["phi"], model["phi"], atol=0.05)
    z = R.simulate_ar_mix(200_000, {**model, "phi": [0.0, 0.0]}, rng) / 0.005
    assert abs(np.mean(np.abs(z) > 10.0) - 0.02 * math.erfc(10 / 30 / math.sqrt(2))) < 0.002


def test_gauge_latent_reweighted_equals_built_with_the_new_sds():
    rng = np.random.default_rng(7)
    K = 400
    t = np.arange(K, dtype=float)
    x = np.where(t >= 60, 0.5 * np.sin(2 * np.pi * (t - 60) / 20.0), 0.0)
    P = Dz.load_params(ROOT / "data" / "v2" / "discrepancy" / "discrepancy.json")["gauge"]
    ks = np.arange(0, 120)
    lags = np.stack([ks, ks - 1], axis=1)
    coef = np.tile([1.0, -0.3], (ks.size, 1))
    u = rng.normal(0, 0.05, ks.size)
    s0 = np.full(ks.size, 0.05)
    s1 = s0 * np.where(rng.random(ks.size) < 0.1, 6.0, 1.0)
    a = ZI.GaugeLatent(x, P, 1, lags, coef, u, s0, (0, 200))
    a.reweight(s1)
    b = ZI.GaugeLatent(x, P, 1, lags, coef, u, s1, (0, 200))
    fa, fb = a.factor(1.3), b.factor(1.3)
    assert abs(fa["loglik"] - fb["loglik"]) < 1e-8 and np.allclose(fa["mu"], fb["mu"], atol=1e-10)
    xa, ra = a.draw(np.random.default_rng(1), fa, 5, a=1.3)
    xb = b.draw(np.random.default_rng(1), fb, 5)
    assert np.allclose(xa, xb, atol=1e-10)
    # the residuals are the data's against each draw's latent (every lag here is inside k_out)
    i = ks >= 1
    want = u[None, i] - 1.3 * (coef[i, 0][None, :] * xa[:, ks[i]] + coef[i, 1][None, :] * xa[:, ks[i] - 1])
    assert np.allclose(ra[:, i], want, atol=1e-10)
    # from the third reweight on (a Gibbs chain) the banded precision comes from the band map: the same latent
    a.reweight(s0)
    a.reweight(s1)
    assert a._Q is not None
    fc = a.factor(1.3)
    assert np.abs(a._abD - b._abD).max() <= 1e-12 * np.abs(b._abD).max()
    assert abs(fc["loglik"] - fb["loglik"]) < 1e-8 and np.allclose(fc["mu"], fb["mu"], atol=1e-10)


def test_draw_set_mixture_likelihood():
    """One component: the Gaussian log-likelihood up to a draw-free constant; with tails, a large residual costs far
    less than under the Gaussian."""
    rng = np.random.default_rng(8)
    n, M, K = 50, 16, 80
    k = np.sort(rng.choice(np.arange(5, K), size=n, replace=False))
    seq = {"lags_k": np.stack([k, k - 1], axis=1), "coef": np.tile([1.0, -0.4], (n, 1)), "u": rng.normal(0, 0.2, n),
           "sigma": np.full(n, 0.05)}
    S = rng.normal(0, 0.2, (M, K))
    z0 = np.zeros(M, np.int64)
    ds = INT.DrawSet("prior", -1, z0.astype(np.uint8), z0, np.zeros((M, 3), np.int64), S, 0, 0, 200)
    g = ds.loglik(seq, 0, n)
    one = ds.loglik({**seq, "mix_lam": np.array([1.0]), "mix_logw": np.zeros((n, 1))}, 0, n)
    d = one - g
    assert np.allclose(d, d[:1], atol=1e-9)
    m = ds.loglik({**seq, "mix_lam": LAM, "mix_logw": np.tile(np.log(W), (n, 1))}, 0, n)
    assert m.shape == g.shape and np.all(m >= g + math.log(W[0]) - 1e-9)
    worst = np.unravel_index(np.argmin(g), g.shape)
    assert g[worst] < -50.0 and m[worst] > g[worst] + 40.0


def test_disc_sequence_attaches_band_weights():
    origin = 1.0e9
    t = origin + 60.0 * np.arange(-2, 1500)
    e = np.random.default_rng(9).normal(0, 0.01, t.size)
    bands = [0, 360, 720, 1080]
    wp = [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]]
    model = {"p": 2, "phi": [0.5, 0.1], "sigma": 0.01, "mean": 0.0,
             "mix": {"lam": [1.0, 10.0], "w_post": wp, "bands_min": bands}}
    st = O.Stream(sid="gauge:x", kind="gauge", rkind="gauge", row=0, t=t, e=e, release=t, model=model)
    seq = O.disc_sequence([st], origin)
    lead = seq["lags_k"][:, 0]
    assert np.array_equal(seq["mix_lam"], [1.0, 10.0])
    for b, lo in enumerate(bands):
        hi = bands[b + 1] if b + 1 < len(bands) else np.inf
        s = (lead >= lo) & (lead < hi)
        assert s.any() and np.allclose(seq["mix_logw"][s], np.log(wp[b]))
    plain = O.disc_sequence([O.Stream(sid="gauge:x", kind="gauge", rkind="gauge", row=0, t=t, e=e, release=t,
                                      model={k: v for k, v in model.items() if k != "mix"})], origin)
    assert "mix_lam" not in plain and "mix_logw" not in plain


def test_fit_noise_with_the_mixture_keeps_it():
    rng = np.random.default_rng(10)
    x = R.simulate_ar_mix(1440, {"p": 2, "phi": [1.1, -0.2], "sigma": 0.004, "lam": [1.0, 25.0],
                                 "w": [0.97, 0.03]}, rng)
    mix = {"lam": [1.0, 25.0], "w_pre": [0.97, 0.03], "bands_min": [0], "classes_f5": [0.0, 1e-9, 0.002, 0.01],
           "w_post": [[[0.99, 0.01]], [[0.95, 0.05]], [[0.9, 0.1]], [[0.8, 0.2]]]}
    m = O.fit_noise(x, "gauge", mix)
    f5 = m["mix"]["f5"]
    assert 0.01 < f5 < 0.05                                 # 3 % of the innovations at 25 sd: mostly beyond 5 sd
    assert m["mix"] == {"lam": [1.0, 25.0], "w_post": [[0.8, 0.2]], "bands_min": [0], "class": 3, "f5": f5}
    assert abs(m["sigma"] / 0.004 - 1.0) < 0.15
    clean = R.simulate_ar_mix(1440, {"p": 2, "phi": [1.1, -0.2], "sigma": 0.004, "lam": [1.0], "w": [1.0]}, rng)
    assert O.fit_noise(clean, "gauge", mix)["mix"]["class"] == 0
    assert "mix" not in O.fit_noise(x, "gauge")


def test_committed_mixture_file_is_versioned_and_hashed():
    """The committed weights (gauge-mix-2, fitted on dithered records) carry their version, and the loader returns the
    file's sha256 (recorded in each result's meta, so a labelling step can check it)."""
    import hashlib

    gm = O.gauge_mix_params()
    assert gm["version"] == "gauge-mix-2"
    assert gm["sha256"] == hashlib.sha256(O.GAUGE_MIX_PATH.read_bytes()).hexdigest()
    assert len(gm["lam"]) == 15 and len(gm["gauges"]) == 62
