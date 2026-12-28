"""V3 seismic desk: the store, the generator's synthesis, the noise model and the oracle's seismic likelihood
(docs/v3/seismic_likelihood.md). Small synthetic stores and catalogues; the likelihood is checked against a dense
brute force that shares no code with it (dense Gaussian conditionals, numerical amplitude integral). The instrument
responses (phase 5) are checked against their analog definition and in the time domain."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
from scipy import integrate, linalg, signal, stats

from tsunamisim_v3.seismic import instrument as I
from tsunamisim_v3.seismic import lik as LK
from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y

# ============================================================================ fixtures


@dataclass
class Src:
    lat: float
    lon: float
    depth_km: float
    strike: float
    dip: float
    rake: float
    length_km: float = 25.0
    width_km: float = 25.0


@dataclass
class Basis:
    sources: list

    @property
    def n(self) -> int:
        return len(self.sources)


@dataclass
class Cat:
    indptr: np.ndarray
    units: np.ndarray
    slip: np.ndarray


def smooth(rng, n, width):
    k = np.hanning(width)
    return np.convolve(rng.standard_normal(n), k / k.sum(), mode="same")


def make_store(name, dt, n_t, seed, window=True):
    """Depths 10/20/30 km, distances 10..14 deg; traces smooth noise with an onset at the node's 'P' time."""
    rng = np.random.default_rng(seed)
    depths, n_dist = [10.0, 20.0, 30.0], 5
    tp = np.array([[40.0 + 4 * ix + 0.5 * iz for ix in range(n_dist)] for iz in range(3)])
    arrs = []
    t = np.arange(n_t) * dt
    for iz in range(3):
        a = np.zeros((n_dist, 10, n_t), np.float32)
        for ix in range(n_dist):
            env = np.clip((t - tp[iz, ix] + 5) / 10, 0, 1) * np.exp(-np.maximum(t - tp[iz, ix], 0) / 400)
            for g in range(10):
                a[ix, g] = (1e-16 * (env * smooth(rng, n_t, max(3, round(8 / dt))) + 2e-19 * rng.standard_normal(n_t))
                            ).astype(np.float32)
        arrs.append(a)
    win = S.PWindow(tp_s=tp, pre_s=15.0, taper_s=5.0, base_s=5.0) if window else None
    return S.GFStore.from_arrays(name, depths, 10.0, 1.0, dt, arrs, window=win)


BASIS = Basis([Src(0.0, 0.0, 12.0 + 3 * j, 30.0 + 10 * j, 15.0 + 2 * j, 90.0 - 5 * j) for j in range(6)])
STATIONS = [Y.Station("XX.A", 0.0, 0.0), Y.Station("XX.B", 0.0, 0.0), Y.Station("XX.C", 0.0, 0.0)]


def geom(unit, st):
    s = [x.sid for x in STATIONS].index(st.sid)
    return 10.3 + 0.55 * unit + 0.4 * s, 20.0 + 37.0 * s + 3.0 * unit, 200.0 - 41.0 * s + 2.0 * unit


@pytest.fixture(scope="module")
def stores():
    lh = make_store("lh", 1.0, 420, 1)
    pw = make_store("pw", 0.2, 2000, 2)
    R_lh = Y.build_responses(lh, BASIS, STATIONS, 4e10, geom=geom)
    R_pw = Y.build_responses(pw, BASIS, STATIONS, 4e10, geom=geom, comps=("Z",))
    return lh, pw, R_lh, R_pw


def catalogue():
    rows = [([0, 1], [1.0, 2.0], [0, 3], 0.0),
            ([1, 2, 3], [0.5, 1.5, 1.0], [0, 2, 7], 2.5),
            ([2, 3, 4, 5], [2.0, 1.0, 0.7, 0.3], [0, 4, 9, 13], 4.0),
            ([0, 5], [0.8, 0.8], [0, 6], 1.3),
            ([3, 4], [1.2, 2.2], [0, 1], 0.0),
            ([2, 3, 4], [1.9, 1.1, 0.8], [0, 4, 8], 3.7)]
    indptr = np.r_[0, np.cumsum([len(r[0]) for r in rows])]
    cat = Cat(indptr, np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]).astype(float))
    timing = Y.RowTiming(onset_s=np.concatenate([r[2] for r in rows]).astype(float),
                         rise_s=np.array([r[3] for r in rows]))
    return cat, timing, rows


# ============================================================================ store and geometry


def test_weights_match_index_formula():
    rng = np.random.default_rng(0)
    for _ in range(20):
        m6 = rng.standard_normal(6)
        az, baz = rng.uniform(0, 360, 2)
        mnn, mee, mdd, mne, mnd, med = m6
        a = math.radians(az)
        f0 = mnn * math.cos(a) ** 2 + mee * math.sin(a) ** 2 + mne * math.sin(2 * a)
        f1 = mnd * math.cos(a) + med * math.sin(a)
        f2 = mdd
        f3 = 0.5 * (mee - mnn) * math.sin(2 * a) + mne * math.cos(2 * a)
        f4 = med * math.cos(a) - mnd * math.sin(a)
        f5 = mnn * math.sin(a) ** 2 + mee * math.cos(a) ** 2 - mne * math.sin(2 * a)
        G = rng.standard_normal((10, 7))
        ur = f0 * G[0] + f1 * G[1] + f2 * G[2] + f5 * G[8]
        ut = f3 * G[3] + f4 * G[4]
        ud = f0 * G[5] + f1 * G[6] + f2 * G[7] + f5 * G[9]
        g = math.radians(baz + 180)
        want = np.stack([-ud, math.cos(g) * ur - math.sin(g) * ut, math.sin(g) * ur + math.cos(g) * ut])
        np.testing.assert_allclose(S.g10_to_zne(m6, az, baz) @ G, want, rtol=1e-12, atol=1e-12)


def test_fault_m6_double_couple():
    m = S.fault_m6(0.0, 90.0, 0.0, 2.0)                      # vertical strike-slip on a N-S plane: mne = m0
    np.testing.assert_allclose(m, [0, 0, 0, 2.0, 0, 0], atol=1e-12)
    m = S.fault_m6(0.0, 45.0, 90.0, 1.0)                     # 45-degree thrust striking north
    np.testing.assert_allclose(m, [0.0, -1.0, 1.0, 0.0, 0.0, 0.0], atol=1e-12)
    rng = np.random.default_rng(1)
    for _ in range(10):
        st, dp, rk = rng.uniform(0, 360), rng.uniform(5, 85), rng.uniform(-180, 180)
        m6 = S.fault_m6(st, dp, rk, 3.0)
        M = np.array([[m6[0], m6[3], m6[4]], [m6[3], m6[1], m6[5]], [m6[4], m6[5], m6[2]]])
        ev = np.linalg.eigvalsh(M)
        np.testing.assert_allclose(ev, [-3.0, 0.0, 3.0], atol=1e-9)


def test_geometry_sphere():
    d, az, baz = S.geometry(0.0, 0.0, 0.0, 30.0)
    assert d == pytest.approx(30.0) and az == pytest.approx(90.0) and baz == pytest.approx(270.0)
    # geocentric latitudes (decision L6 B): 40 deg geographic is 39.8106 deg geocentric; poles and equator unchanged
    d, az, baz = S.geometry(0.0, 0.0, 40.0, 0.0)
    assert d == pytest.approx(39.81061, abs=1e-5) and az == pytest.approx(0.0) and baz == pytest.approx(180.0)
    assert S.geocentric_lat(90.0) == pytest.approx(90.0) and S.geocentric_lat(-90.0) == pytest.approx(-90.0)
    assert float(S.geocentric_lat(45.0)) == pytest.approx(45.0 - 0.19242, abs=1e-4)


def test_depth_nodes_not_across_interfaces():
    arrs = [np.zeros((3, 10, 4)) for _ in range(5)]
    g = S.GFStore.from_arrays("t", [8.0, 9.0, 10.0, 11.0, 12.0], 5.0, 1.0, 1.0, arrs, interfaces_km=(10.0,))
    near = lambda z: [iz for iz, _, _ in g.nodes(z, 6.0)]
    assert near(9.4) == [1] and near(9.7) == [1] and near(10.0) == [2] and near(10.3) == [2] and near(10.6) == [3]
    assert [(iz, round(w, 6)) for iz, _, w in g.nodes(9.7, 6.0, "bilinear")] == [(1, 1.0)]
    assert [(iz, round(w, 6)) for iz, _, w in g.nodes(10.25, 6.0, "bilinear")] == [(2, 0.75), (3, 0.25)]
    plain = S.GFStore.from_arrays("t", [8.0, 9.0, 10.0, 11.0, 12.0], 5.0, 1.0, 1.0, arrs)
    assert [iz for iz, _, _ in plain.nodes(9.7, 6.0)] == [2]


def test_store_nodes_and_window(stores):
    lh, _, _, _ = stores
    assert lh.nodes(19.0, 12.4) == [(1, 2, 1.0)]
    w = lh.nodes(15.0, 12.25, "bilinear")
    assert sum(x[2] for x in w) == pytest.approx(1.0) and len(w) == 4
    a, g = lh.g10(20.0, 12.0)
    ts = lh.window.tp_s[1, 2] - lh.window.pre_s
    assert a == math.floor(ts) + 1 and np.all(np.isfinite(g)) and np.abs(g[:, 0]).max() < np.abs(g).max() * 1e-2


# ============================================================================ synthesis


def test_patch_response_matches_store(stores):
    lh, _, R, _ = stores
    for s, st in enumerate(STATIONS):
        for j in range(BASIS.n):
            dist, az, baz = geom(j, st)
            a, g = lh.g10(BASIS.sources[j].depth_km, dist)
            m6 = Y.patch_m6(BASIS, 4e10, [j])[0]
            want = np.zeros((3, R.hi))
            want[:, a:] = (S.g10_to_zne(m6, az, baz) @ g)[:, :R.hi - a]
            got = Y.patch_synthetic(R, s, j, 0.0, (0, R.hi))
            np.testing.assert_allclose(got, want, rtol=2e-7, atol=1e-7 * np.abs(want).max())


def test_onsets_are_exact_shifts(stores):
    _, _, R, Rp = stores
    for RR, q in ((R, 1), (Rp, 5)):
        assert np.array_equal(Y.onset_lags(np.array([0.0, 1.0, 3.0, 2.4, 2.6]), RR.dt), np.array([0, 1, 3, 2, 3]) * q)
        base = Y.patch_synthetic(RR, 1, 2, 0.0, (0, RR.hi))
        sh = Y.patch_synthetic(RR, 1, 2, 3.0, (0, RR.hi))
        assert np.array_equal(sh, Y.shift_samples(base, 3 * q))


def test_rise_kernel():
    for rise in (0.0, 0.4, 1.0, 2.5, 7.3):
        for dt in (1.0, 0.2):
            k = Y.rise_kernel(rise, dt)
            assert k.sum() == pytest.approx(1.0) and np.all(k >= 0)


def test_superposition(stores):
    """A row's synthesis equals the sum of its patches' syntheses (shifted by their onsets), convolved with the
    row's rise kernel."""
    _, _, R, Rp = stores
    _, _, rows = catalogue()
    for RR in (R, Rp):
        for units, slip, on, rise in rows:
            row = Y.row_synthetic(RR, units, slip, on, rise)
            for s in range(len(STATIONS)):
                tot = sum(w * Y.patch_synthetic(RR, s, u, o, (0, RR.hi)) for u, w, o in zip(units, slip, on))
                ker = Y.rise_kernel(rise, RR.dt)
                want = np.stack([np.convolve(tot[c], ker)[:RR.hi] for c in range(tot.shape[0])])
                np.testing.assert_allclose(row[s], want, rtol=1e-12, atol=1e-12 * np.abs(want).max())


def test_batched_rows_equal_single_rows(stores):
    _, _, R, _ = stores
    _, _, rows = catalogue()
    pr, pu, pl, ps = Y.pairs_of([np.array(r[0]) for r in rows], [np.array(r[1]) for r in rows],
                                [np.array(r[2], float) for r in rows], R)
    ker = Y.kernels_of(np.array([r[3] for r in rows]), R.dt)
    for s in range(3):
        for c in range(3):
            X = Y.rows_channel(R, s, c, pr, pu, pl, ps, len(rows), (30, 300), ker)
            for i, r in enumerate(rows):
                one = Y.row_synthetic(R, r[0], r[1], r[2], r[3], (30, 300))[s, c]
                np.testing.assert_allclose(X[i], one, rtol=1e-13, atol=1e-13 * np.abs(one).max())


# ============================================================================ noise


def ar_series(rng, phi, sigma, n, burn=2000):
    e = sigma * rng.standard_normal(n + burn)
    return signal.lfilter([1.0], np.r_[1.0, -np.asarray(phi)], e)[burn:]


def test_fit_ar_recovers_and_is_deterministic():
    rng = np.random.default_rng(3)
    x = ar_series(rng, [1.2, -0.5], 2.0, 20000) + 5.0
    m1, m2 = N.fit_ar(x, 12), N.fit_ar(x.copy(), 12)
    assert m1 == m2
    assert m1["p"] >= 2 and m1["phi"][0] == pytest.approx(1.2, abs=0.05) and m1["phi"][1] == pytest.approx(-0.5, abs=0.05)
    assert m1["sigma"] == pytest.approx(2.0, rel=0.03) and m1["mean"] == pytest.approx(5.0, abs=0.2)


def stationary_cov_ma(phi, sigma, m):
    """Independent of noise.py: the AR's autocovariance from its MA(infinity) weights."""
    imp = np.zeros(20000)
    imp[0] = 1.0
    psi = signal.lfilter([1.0], np.r_[1.0, -np.asarray(phi)], imp)
    g = np.array([sigma ** 2 * np.dot(psi[:psi.size - h], psi[h:]) for h in range(m)])
    return g[np.abs(np.arange(m)[:, None] - np.arange(m)[None, :])]


def dense_conditional(model, y_pre, present):
    """(mean [n], cov [n, n]) of the noise after the origin given the record before it, under the generator's
    model (runs independent; the run across the origin continues the AR), on present samples (others NaN/0)."""
    phi = np.asarray(model["phi"])
    p, sig, mu = phi.size, model["sigma"], model["mean"]
    n = present.size
    mean, cov = np.full(n, np.nan), np.zeros((n, n))
    full = np.r_[np.isfinite(y_pre), present]
    k0 = y_pre.size
    for a, b, cont in N.post_runs(full, k0, p):
        A, Bk = a - k0, b - k0
        m = Bk - A
        if cont:
            M = np.eye(m)
            for lag in range(1, p + 1):
                M -= phi[lag - 1] * np.eye(m, k=-lag)
            h = np.zeros(m)
            xp = y_pre - mu
            for i in range(min(p, m)):
                h[i] = sum(phi[lag - 1] * xp[k0 + i - lag] for lag in range(i + 1, p + 1))
            Mi = np.linalg.inv(M)
            mean[A:Bk] = Mi @ h
            cov[A:Bk, A:Bk] = sig ** 2 * Mi @ Mi.T
        else:
            mean[A:Bk] = 0.0
            cov[A:Bk, A:Bk] = stationary_cov_ma(phi, sig, m)
    return mean + mu, cov


@pytest.mark.parametrize("case", ["continue", "fresh", "gaps"])
def test_innovations_equal_dense_gaussian(case):
    rng = np.random.default_rng({"continue": 4, "fresh": 5, "gaps": 6}[case])
    model = {"phi": [0.9, -0.35, 0.1], "sigma": 1.3, "mean": 0.7}
    y_pre = ar_series(rng, model["phi"], model["sigma"], 50) + 0.7
    present = np.ones(60, bool)
    if case == "fresh":
        present[:2] = False
    if case == "gaps":
        y_pre[-2] = np.nan
        present[10:13] = False
        present[30] = False
        present[40:42] = False
    y_post = np.where(present, rng.standard_normal(60) * 2 + 0.7, np.nan)
    y = np.r_[y_pre, y_post]
    inn = N.innovations(y, model, y_pre.size)
    got = N.loglik_dense_terms(inn, np.zeros(y.size))
    mean, cov = dense_conditional(model, y_pre, present)
    idx = np.flatnonzero(present)
    want = stats.multivariate_normal(mean[idx], cov[np.ix_(idx, idx)]).logpdf(y_post[idx])
    assert got == pytest.approx(want, abs=1e-8)


def test_simulate_draws_from_the_model():
    rng = np.random.default_rng(7)
    model = {"phi": [1.1, -0.45], "sigma": 0.8, "mean": -2.0, "p": 2}
    y_pre = ar_series(rng, model["phi"], model["sigma"], 400) - 2.0
    present = np.ones(40000, bool)
    present[5000:5010] = False
    present[20000:20500] = False
    post = N.simulate(model, y_pre, present, rng)
    assert np.all(np.isnan(post[~present])) and np.all(np.isfinite(post[present]))
    inn = N.innovations(np.r_[y_pre, post], model, y_pre.size)
    z = (inn["u"] / inn["sigma"])
    assert abs(z.mean()) < 4 / math.sqrt(z.size) and z.var() == pytest.approx(1.0, abs=0.03)
    assert abs(np.corrcoef(z[1:], z[:-1])[0, 1]) < 0.03


def test_startup_rows_near_the_unit_circle():
    """Fresh runs' start-up by Levinson on the reflection coefficients (seis-noise-ar-3): a model whose first
    reflection coefficient is 1 - 2e-5 (as real 5 sps P-band hours give; there the covariance's Cholesky failed)."""
    k = np.array([0.99998, -0.62, 0.35, -0.2, 0.11, -0.05, 0.03, -0.01])
    want_a, want_v = [np.zeros(0)], [1.0]
    for kj in k:                                   # Levinson forward, independently of noise.py (gamma_0 = 1)
        a = want_a[-1]
        want_a.append(np.concatenate([a - kj * a[::-1], [kj]]))
        want_v.append(want_v[-1] * (1.0 - kj * kj))
    sigma = 2.0e-9
    model = {"phi": list(want_a[-1]), "sigma": sigma, "mean": 0.0}
    assert np.allclose(N.reflection(model["phi"]), k, rtol=0, atol=1e-9)
    preds, sds = N.startup_rows(model, k.size)
    scale = sigma ** 2 / want_v[-1]                 # gamma_0
    for i in range(k.size):
        assert np.allclose(preds[i], want_a[i], rtol=0, atol=1e-9)
        assert sds[i] ** 2 == pytest.approx(scale * want_v[i], rel=1e-9)
    rng = np.random.default_rng(11)
    present = np.tile(np.r_[np.ones(k.size, bool), np.zeros(3, bool)], 4000)
    post = N.simulate(model, np.full(50, np.nan), present, rng)
    inn = N.innovations(np.r_[np.full(50, np.nan), post], model, 50)
    assert np.all(~inn["regular"])                 # every sample is a start-up row
    z = inn["u"] / inn["sigma"]
    assert abs(z.mean()) < 4 / math.sqrt(z.size) and z.var() == pytest.approx(1.0, abs=0.03)
    with pytest.raises(ValueError):
        N.reflection([1.2, 0.1])


# ============================================================================ the likelihood: brute force


def amp_integral_numeric(al, be, s):
    """log int_0^inf TN(A; 1, s^2) exp(al A - be A^2 / 2) dA by adaptive quadrature over the integrand's support."""
    if s == 0.0:
        return al - 0.5 * be
    P = be + 1.0 / s ** 2
    mode, sd = max(0.0, (al + 1.0 / s ** 2) / P), 1.0 / math.sqrt(P)

    def g(A):
        return -0.5 * ((A - 1.0) / s) ** 2 + al * A - 0.5 * be * A * A
    ref = g(mode)
    val, _ = integrate.quad(lambda A: math.exp(g(A) - ref), max(0.0, mode - 40 * sd), mode + 40 * sd,
                            epsabs=0.0, epsrel=1e-12, limit=500)
    return ref + math.log(val) - 0.5 * math.log(2 * math.pi * s * s) - float(stats.norm.logcdf(1.0 / s))


def test_amp_integral_closed_form():
    rng = np.random.default_rng(8)
    for _ in range(30):
        c = float(rng.uniform(0.01, 400))
        b = float(rng.normal(c, 3 * math.sqrt(c) + 1))
        for s in (0.05, 0.3, 1.0):
            got = float(LK.log_amp_integral(np.array([b]), np.array([c]), s)[0])
            assert got == pytest.approx(amp_integral_numeric(b, c, s), abs=1e-7)
    assert float(LK.log_amp_integral(np.array([3.0]), np.array([2.0]), 1e-9)[0]) == pytest.approx(2.0, abs=1e-6)
    assert float(LK.log_amp_integral(np.array([0.0]), np.array([0.0]), 0.4)[0]) == pytest.approx(0.0, abs=1e-12)


def make_episode(stores, truth=2, merr=None, seed=11, latency=(7.0, 4.0, 12.0), noise=0.02, event=None):
    """Channels of three stations (XX.A: LH Z/N/E; XX.B: LH Z + P-window Z; XX.C: LH Z/E with gaps), written by
    the generator for catalogue row ``truth`` (with ``event``, an ``EventError``, one shared amplitude and shift)."""
    _, _, R, Rp = stores
    cat, timing, rows = catalogue()
    merr = merr or LK.ModelError(sigma_a=0.3, sigma_tau_s=1.5, tau_max_s=3)
    rng = np.random.default_rng(seed)
    ea, et = event.draw(rng) if event is not None else (0.0, 0)
    units, slip, on, rise = rows[truth]
    xs = {"lh": Y.row_synthetic(R, units, slip, on, rise), "pw": Y.row_synthetic(Rp, units, slip, on, rise)}
    layout = [("XX.A", 0, [("lh", "Z"), ("lh", "N"), ("lh", "E")]),
              ("XX.B", 1, [("lh", "Z"), ("pw", "Z")]),
              ("XX.C", 2, [("lh", "Z"), ("lh", "E")])]
    phis = {"Z": [0.9, -0.3], "N": [1.3, -0.6, 0.15], "E": [0.5]}
    channels, truth_ae, truth_g = [], {}, {}
    for (sid, s, chans), lat in zip(layout, latency):
        for key in dict.fromkeys(k for k, _ in chans):            # one (A, tau) per station and band (decision L4 B)
            me = merr[key] if isinstance(merr, dict) else merr
            truth_ae[sid, key] = me.draw(rng)
            truth_g[sid, key] = me.draw_shape(rng)                # no draw when the shape term is off
        for key, comp in chans:
            A, tau = truth_ae[sid, key]
            RR = {"lh": R, "pw": Rp}[key]
            dt = RR.dt
            shape = [(g, round(lag / dt)) for g, lag in truth_g[sid, key]]
            npre, npost = round(600 / dt), round(380 / dt)
            scale = noise * np.abs(xs[key][s]).max()
            y_pre = ar_series(rng, phis[comp], scale, npre) + 0.1 * scale
            rel_pre = (np.arange(-npre, 0) * dt) + lat
            if sid == "XX.C":
                y_pre[100:120] = np.nan
            model = N.fit_at_origin(y_pre, rel_pre, npre, dt, p_max=6)
            present = np.ones(npost, bool)
            if sid == "XX.C":
                present[round(90 / dt):round(97 / dt)] = False
                present[round(200 / dt)] = False
            if sid == "XX.B" and key == "pw":
                present[:round(2 / dt)] = False
            y = LK.record(xs[key][s, RR.comps.index(comp)], A * math.exp(ea), round((tau + et) / dt), model, y_pre,
                          present, rng, shape)
            release = np.r_[rel_pre, np.arange(npost) * dt + lat]
            channels.append(LK.Channel(sid=sid, comp=comp, store=key, s=s, c=RR.comps.index(comp), t0=-npre * dt,
                                       dt=dt, y=y, release=release, model=model))
    return cat, timing, rows, channels, merr, truth_ae


def amp_numeric(me, al, be):
    """The amplitude integral under ModelError ``me``'s law by quadrature (a mixture: the weighted sum of the
    components' integrals)."""
    if me.amp_mix:
        return float(np.logaddexp.reduce([math.log(w) + amp_integral_numeric(al, be, sg) for w, sg in me.amp_mix]))
    return amp_integral_numeric(al, be, me.sigma_a)


def brute_loglik(stores, rows, channels, merr, times, scale=1.0, shift_s=0):
    """[n_rows, T]: for every row and time, sum over stations of log sum_tau P(tau) int p(A) prod_channels
    N(released post-origin samples | pre-origin samples, A, tau) dA, with dense Gaussian conditionals; the signal
    times ``scale`` and delayed by a further ``shift_s`` (an event-error grid point)."""
    _, _, R, Rp = stores
    Rs = {"lh": R, "pw": Rp}
    out = np.zeros((len(rows), len(times)))
    by_sid = {}
    for ch in channels:
        by_sid.setdefault((ch.sid, ch.store), []).append(ch)
    fac = {}
    for ch in channels:
        kn = ch.k_noise                       # the switch (2a B): the model's samples given the real ones before it
        y_post = ch.y[kn:]
        present = np.isfinite(y_post)
        mean, cov = dense_conditional(ch.model, ch.y[:kn], present)
        for j, t in enumerate(times):
            idx = np.flatnonzero(present & (ch.release[kn:] <= t))
            if idx.size:
                Lc = np.linalg.cholesky(cov[np.ix_(idx, idx)])
                fac[id(ch), j] = (idx, Lc, linalg.solve_triangular(Lc, y_post[idx] - mean[idx], lower=True))
    for i, (units, slip, on, rise) in enumerate(rows):
        # each row's synthetic to where it is exactly zero (its units' responses, zero after R.hi, delayed by their
        # onsets), so records past the responses (2b A) read it as the oracle and the generator do
        xs = {k: Y.row_synthetic(RR, units, slip, on, rise, k_range=(0, RR.hi + 200)) for k, RR in Rs.items()}
        for j in range(len(times)):
            tot = 0.0
            for (_, band), chs in by_sid.items():
                me = merr[band] if isinstance(merr, dict) else merr
                terms = []
                for tau, lp in zip(*me.taus()):
                    al = be = 0.0
                    for ch in chs:
                        if (id(ch), j) not in fac:
                            continue
                        idx, Lc, a = fac[id(ch), j]
                        x = scale * xs[ch.store][ch.s, ch.c]
                        q = round((tau + shift_s) / ch.dt)
                        k = np.arange(ch.y.size - ch.k_noise) - (ch.k0 - ch.k_noise) - q
                        ok = (k >= 0) & (k < x.size)
                        sg = np.zeros(k.size)
                        sg[ok] = x[k[ok]]
                        d = linalg.solve_triangular(Lc, sg[idx], lower=True)
                        al += float(a @ d)
                        be += float(d @ d)
                    terms.append(lp + amp_numeric(me, al, be))
                tot += float(np.logaddexp.reduce(terms))
            out[i, j] = tot
    return out


TIMES = np.array([0.0, 45.0, 60.0, 75.0, 100.0, 140.0, 210.0, 300.0, 400.0])


MIX = LK.ModelError(sigma_tau_s=1.5, tau_max_s=3, amp_mix=((0.6, 0.12), (0.39, 0.83), (0.01, 50.0)))


@pytest.mark.parametrize("merr,noise", [(LK.ModelError(), 0.02), (LK.ModelError(0.3, 1.5, 3), 0.02),
                                         ({"lh": LK.ModelError(0.3, 1.5, 3), "pw": LK.ModelError(0.1, 1.0, 2)}, 0.02),
                                         (LK.ModelError(0.15, 0.0, 0), 0.02), (LK.ModelError(0.3, 1.5, 3), 0.5),
                                         (MIX, 0.02), ({"lh": MIX, "pw": LK.ModelError(0.1, 1.0, 2)}, 0.5)])
def test_seismic_term_equals_dense_brute_force(stores, merr, noise):
    """Full data vs the oracle's form: the dense Gaussian of every released sample (A integrated numerically,
    tau summed) against SeismicTerm's innovations, whitened responses and closed-form amplitude integral."""
    _, _, R, Rp = stores
    cat, timing, rows, channels, merr, _ = make_episode(stores, merr=merr, noise=noise)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    got = term.loglik(np.arange(len(rows)), TIMES)
    want = brute_loglik(stores, rows, channels, merr, TIMES)
    assert np.abs(want[:, -1] - want[2, -1]).max() > 5.0                        # the data discriminate
    np.testing.assert_allclose(got - got[2], want - want[2], atol=2e-6)
    post_got = got - np.logaddexp.reduce(got, axis=0)
    post_want = want - np.logaddexp.reduce(want, axis=0)
    np.testing.assert_allclose(post_got, post_want, atol=2e-6)


def brute_loglik_shape(stores, rows, channels, merr, times):
    """As brute_loglik, with the shape filter: per (station, band) the dense covariance of all its channels'
    released samples, blockdiag(noise) + g^2 sum_k b_k b_k' (b_k the main synthetic delayed by tau + l_k, stacked
    over the channels), factored whole (no Woodbury); A by quadrature, tau summed; the Bayes factor against the
    noise alone."""
    _, _, R, Rp = stores
    Rs = {"lh": R, "pw": Rp}
    out = np.zeros((len(rows), len(times)))
    by_sid = {}
    for ch in channels:
        by_sid.setdefault((ch.sid, ch.store), []).append(ch)
    dens = {id(ch): dense_conditional(ch.model, ch.y[:ch.k0], np.isfinite(ch.y[ch.k0:])) for ch in channels}

    def shifted(x, ch, q):
        k = np.arange(ch.y.size - ch.k0) - q
        ok = (k >= 0) & (k < x.size)
        sg = np.zeros(k.size)
        sg[ok] = x[k[ok]]
        return sg

    for i, (units, slip, on, rise) in enumerate(rows):
        xs = {k: Y.row_synthetic(RR, units, slip, on, rise) for k, RR in Rs.items()}
        for j, t in enumerate(times):
            tot = 0.0
            for (_, band), chs in by_sid.items():
                me = merr[band] if isinstance(merr, dict) else merr
                parts = []
                for ch in chs:
                    present = np.isfinite(ch.y[ch.k0:])
                    idx = np.flatnonzero(present & (ch.release[ch.k0:] <= t))
                    if idx.size:
                        parts.append((ch, idx))
                if not parts:
                    continue
                r = np.concatenate([ch.y[ch.k0:][idx] - dens[id(ch)][0][idx] for ch, idx in parts])
                Cn = linalg.block_diag(*[dens[id(ch)][1][np.ix_(idx, idx)] for ch, idx in parts])
                Ln = np.linalg.cholesky(Cn)
                zn = linalg.solve_triangular(Ln, r, lower=True)
                base = -0.5 * zn @ zn - np.log(np.diag(Ln)).sum()
                terms = []
                for tau, lp in zip(*me.taus()):
                    def stack(q, parts=parts, xs=xs):
                        return np.concatenate([shifted(xs[ch.store][ch.s, ch.c], ch, q)[idx] for ch, idx in parts])
                    dtq = parts[0][0].dt
                    s0 = stack(round(tau / dtq))
                    Cf = Cn.copy()
                    for lag in (me.shape_lags_s if me.shape_on else ()):
                        bk = stack(round((tau + lag) / dtq))
                        Cf += me.shape_sigma ** 2 * np.outer(bk, bk)
                    Lf = np.linalg.cholesky(Cf)
                    zr = linalg.solve_triangular(Lf, r, lower=True)
                    zs = linalg.solve_triangular(Lf, s0, lower=True)
                    lg = -0.5 * zr @ zr - np.log(np.diag(Lf)).sum() - base
                    terms.append(lp + lg + amp_numeric(me, float(zr @ zs), float(zs @ zs)))
                tot += float(np.logaddexp.reduce(terms))
            out[i, j] = tot
    return out


SHAPE_TIMES = np.array([0.0, 60.0, 140.0, 300.0])


@pytest.mark.parametrize("merr", [LK.ModelError(0.3, 1.5, 3, shape_sigma=0.3, shape_lags_s=(4, 9)),
                                  {"lh": LK.ModelError(0.2, 1.0, 2, shape_sigma=0.15, shape_lags_s=(3, 6, 12)),
                                   "pw": LK.ModelError(0.1, 1.0, 2)}])
def test_shape_term_equals_dense_brute_force(stores, merr):
    """The shape filter (L9 C prototype): SeismicTerm's Woodbury form against the whole dense covariance with the
    delayed copies' outer products, and the generator's record carries them."""
    _, _, R, Rp = stores
    cat, timing, rows, channels, merr, _ = make_episode(stores, merr=merr)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    got = term.loglik(np.arange(len(rows)), SHAPE_TIMES)
    want = brute_loglik_shape(stores, rows, channels, merr, SHAPE_TIMES)
    assert np.abs(want[:, -1] - want[2, -1]).max() > 5.0
    np.testing.assert_allclose(got - got[2], want - want[2], atol=2e-6)
    np.testing.assert_allclose(got[2], want[2], atol=2e-6)              # the Bayes factor itself, not only ratios


def test_shape_term_blocks_and_stages(stores, monkeypatch):
    """With the shape term, row blocks, row subsets, stages (c0 > 0) and chunks give the same numbers."""
    _, _, R, Rp = stores
    me = LK.ModelError(0.3, 1.5, 3, shape_sigma=0.3, shape_lags_s=(4, 9))
    cat, timing, rows, channels, merr, _ = make_episode(stores, merr=me)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    full = term.loglik(np.arange(len(rows)), TIMES)
    np.testing.assert_allclose(term.loglik(np.arange(len(rows)), TIMES, c0=4), full[:, 4:], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(term.loglik(np.array([4, 1]), TIMES), full[[4, 1]], rtol=1e-12, atol=1e-9)
    monkeypatch.setattr(LK, "SHAPE_ROW_BLOCK", 2)
    monkeypatch.setattr(LK, "CHUNK_BYTES", 3000)
    np.testing.assert_allclose(term.loglik(np.arange(len(rows)), TIMES), full, rtol=1e-12, atol=1e-9)
    assert int(np.argmax(full[:, -1])) == 2


def test_shape_brute_force_reduces_to_plain(stores):
    """Without the shape term the whole-covariance brute force agrees with the per-channel one (checks the check)."""
    _, _, rows, channels, merr, _ = make_episode(stores)
    a = brute_loglik(stores, rows, channels, merr, SHAPE_TIMES)
    b = brute_loglik_shape(stores, rows, channels, merr, SHAPE_TIMES)
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_record_adds_the_shape_copies():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(200)
    model = {"phi": [0.5], "sigma": 1e-12, "mean": 0.0, "p": 1}
    y_pre = np.zeros(20)
    present = np.ones(150, bool)
    y = LK.record(x, 1.3, 2, model, y_pre, present, np.random.default_rng(0), [(0.4, 5), (-0.2, 11)])[20:]
    k = np.arange(150)
    want = sum(c * np.where(k - q >= 0, x[np.maximum(k - q, 0)], 0.0) for c, q in ((1.3, 2), (0.4, 7), (-0.2, 13)))
    np.testing.assert_allclose(y, want, atol=1e-9)
    with pytest.raises(ValueError):
        LK.record(x, 1.0, 0, model, y_pre, present, rng, [(0.1, 0)])


def test_seismic_term_stages_and_chunks(stores, monkeypatch):
    """Calling for a later stage (c0 > 0) or a subset of rows, or in small chunks, gives the same numbers."""
    _, _, R, Rp = stores
    cat, timing, rows, channels, merr, _ = make_episode(stores)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    full = term.loglik(np.arange(len(rows)), TIMES)
    np.testing.assert_allclose(term.loglik(np.arange(len(rows)), TIMES, c0=4), full[:, 4:], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(term.loglik(np.array([4, 1]), TIMES), full[[4, 1]], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(term.loglik(np.array([2]), TIMES), full[[2]], rtol=1e-12, atol=1e-9)
    monkeypatch.setattr(LK, "CHUNK_BYTES", 3000)
    np.testing.assert_allclose(term.loglik(np.arange(len(rows)), TIMES), full, rtol=1e-12, atol=1e-9)


def test_information_feasibility(stores):
    """L(t) depends on no sample released after t, and on the samples released by t."""
    _, _, R, Rp = stores
    cat, timing, rows, channels, merr, _ = make_episode(stores)
    Rs = {"lh": R, "pw": Rp}
    base = LK.SeismicTerm(cat, timing, Rs, channels, merr, event=None).loglik(np.arange(len(rows)), TIMES)
    rng = np.random.default_rng(12)
    for j in (2, 4, 6):
        t = TIMES[j]
        pert = []
        for ch in channels:
            y = ch.y.copy()
            late = np.isfinite(y) & (ch.release > t)
            y[late] += rng.standard_normal(int(late.sum())) * 1e3 * np.nanstd(ch.y)
            pert.append(LK.Channel(**{**ch.__dict__, "y": y}))
        L = LK.SeismicTerm(cat, timing, Rs, pert, merr, event=None).loglik(np.arange(len(rows)), TIMES)
        np.testing.assert_array_equal(L[:, :j + 1], base[:, :j + 1])
        assert np.abs(L[:, j + 1:] - base[:, j + 1:]).max() > 1.0
    with pytest.raises(ValueError):
        bad = [LK.Channel(**{**channels[0].__dict__, "release": channels[0].release[::-1].copy()})]
        LK.SeismicTerm(cat, timing, Rs, bad, merr, event=None)


def test_truth_row_is_favoured(stores):
    _, _, R, Rp = stores
    for truth in (0, 2, 5):
        cat, timing, rows, channels, merr, _ = make_episode(stores, truth=truth, seed=20 + truth)
        L = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None).loglik(np.arange(len(rows)),
                                                                                                TIMES)
        assert int(np.argmax(L[:, -1])) == truth


# ============================================================================ C1 B: the amplitude mixture


def test_amp_mixture_closed_form_and_checks():
    me = LK.ModelError(amp_mix=((0.664779, 0.120257), (0.334592, 0.828017), (0.000629, 506.118)))
    rng = np.random.default_rng(31)
    for _ in range(25):
        c = float(rng.uniform(0.01, 300))
        b = float(rng.normal(c, 3 * math.sqrt(c) + 1))
        assert float(me.amp_integral(np.array([b]), np.array([c]))[0]) == pytest.approx(amp_numeric(me, b, c),
                                                                                         abs=1e-7)
    assert float(me.amp_integral(np.array([0.0]), np.array([0.0]))[0]) == pytest.approx(0.0, abs=1e-12)
    one = LK.ModelError(sigma_a=0.3)
    np.testing.assert_array_equal(one.amp_integral(np.array([2.0]), np.array([3.0])),
                                  LK.log_amp_integral(np.array([2.0]), np.array([3.0]), 0.3))
    with pytest.raises(ValueError):
        LK.ModelError(sigma_a=0.2, amp_mix=((1.0, 0.1),))
    with pytest.raises(ValueError):
        LK.ModelError(amp_mix=((0.5, 0.1), (0.4, 0.2)))
    assert LK.W_BAND_ERROR.to_json()["amp_mix"][2] == [0.000629, 506.118]


def test_amp_mixture_draws_follow_the_law():
    me = LK.ModelError(amp_mix=((0.6, 0.12), (0.39, 0.83), (0.01, 5.0)))
    rng = np.random.default_rng(5)
    a = np.array([me.draw_amp(rng) for _ in range(60000)])
    assert a.min() > 0.0

    def cdf(x):
        return sum(w * (stats.norm.cdf((x - 1.0) / sg) - stats.norm.cdf(-1.0 / sg)) / stats.norm.cdf(1.0 / sg)
                   for w, sg in me.amp_mix)
    for x in (0.3, 0.8, 0.95, 1.0, 1.1, 1.5, 3.0):
        assert (a <= x).mean() == pytest.approx(cdf(x), abs=0.006)


# ============================================================================ C5 B: the event error


EV = LK.EventError(log_a=(-0.2, 0.0, 0.25), sigma_log_a=0.2, taus_s=(-2, 0, 1, 3), sigma_tau_s=2.0)


def brute_event(stores, rows, channels, merr, times, ev):
    """(marginal [n, T], per grid point [n, T, nA, nT]) by the brute force at every grid point."""
    a, la, t, lt = ev.grids()
    g = np.stack([np.stack([brute_loglik(stores, rows, channels, merr, times, math.exp(x), int(y)) for y in t],
                           axis=-1) for x in a], axis=-2)
    return np.logaddexp.reduce((g + la[:, None] + lt[None, :]).reshape(*g.shape[:2], -1), axis=-1), g


@pytest.mark.parametrize("merr", [LK.ModelError(0.3, 1.5, 3), {"lh": MIX, "pw": LK.ModelError(0.1, 1.0, 2)}])
def test_event_error_equals_dense_brute_force(stores, merr):
    """C5 B: the oracle's enumeration of the shared amplitude and shift (one lattice of tau + tau_e, the matrix
    reduction) against the dense brute force at every grid point, then the weighted sum."""
    _, _, R, Rp = stores
    cat, timing, rows, channels, merr, _ = make_episode(stores, merr=merr, event=EV, seed=17)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=EV)
    got, got_g = term.loglik(np.arange(len(rows)), SHAPE_TIMES, grid=True)
    want, want_g = brute_event(stores, rows, channels, merr, SHAPE_TIMES, EV)
    assert np.abs(want[:, -1] - want[2, -1]).max() > 5.0
    np.testing.assert_allclose(got_g, want_g, atol=2e-6)
    np.testing.assert_allclose(got, want, atol=2e-6)
    np.testing.assert_allclose(term.loglik(np.arange(len(rows)), SHAPE_TIMES), got, rtol=0, atol=0)


def test_event_error_paths_agree(stores, monkeypatch):
    """The exact log-sum-exp path equals the matrix one; stages and row subsets agree; the grid point (0, 0) is the
    term without the event error; an event error of one point at 0 is no event error."""
    _, _, R, Rp = stores
    Rs = {"lh": R, "pw": Rp}
    cat, timing, rows, channels, merr, _ = make_episode(stores, event=EV, seed=19)
    term = LK.SeismicTerm(cat, timing, Rs, channels, merr, event=EV)
    full, g = term.loglik(np.arange(len(rows)), TIMES, grid=True)
    plain = LK.SeismicTerm(cat, timing, Rs, channels, merr, event=None).loglik(np.arange(len(rows)), TIMES)
    np.testing.assert_allclose(g[:, :, 1, 1], plain, atol=1e-9)
    np.testing.assert_allclose(term.loglik(np.arange(len(rows)), TIMES, c0=4), full[:, 4:], atol=1e-9)
    np.testing.assert_allclose(term.loglik(np.array([4, 1]), TIMES), full[[4, 1]], atol=1e-9)
    monkeypatch.setattr(LK, "EVENT_EXACT_BELOW", 2.0)                   # every sum by log-sum-exp
    np.testing.assert_allclose(term.loglik(np.arange(len(rows)), TIMES), full, atol=1e-9)
    off = LK.SeismicTerm(cat, timing, Rs, channels, merr, event=LK.EventError())
    np.testing.assert_array_equal(off.loglik(np.arange(len(rows)), TIMES), plain)
    with pytest.raises(ValueError):
        LK.SeismicTerm(cat, timing, Rs, channels, LK.ModelError(0.3, 1.5, 3, shape_sigma=0.2, shape_lags_s=(4,)),
                       event=EV)


def test_event_error_draws_and_grids():
    ev = LK.EventError.regular(0.19, 0.05, 0.5, 4.1, 12)
    a, la, t, lt = ev.grids()
    assert a.size == 21 and t.size == 25 and a[10] == 0.0 and t[12] == 0
    assert float(np.exp(la).sum()) == pytest.approx(1.0) and float(np.exp(lt).sum()) == pytest.approx(1.0)
    rng = np.random.default_rng(2)
    d = np.array([ev.draw(rng) for _ in range(40000)])
    assert np.mean(d[:, 0] == 0.0) == pytest.approx(float(np.exp(la[10])), abs=0.006)
    assert np.mean(d[:, 1] == 0) == pytest.approx(float(np.exp(lt[12])), abs=0.006)
    assert np.std(d[:, 0]) == pytest.approx(0.19, rel=0.03) and np.std(d[:, 1]) == pytest.approx(4.1, rel=0.03)
    assert LK.EVENT_ERROR_C5 == ev and ev.on and not LK.EventError().on
    with pytest.raises(ValueError):
        LK.EventError(taus_s=(0.5,))


# ============================================================================ C2 C, C4, the noise fit


def test_window_leaves_room_for_the_timing_errors():
    """C9 B: lead 2 s, taper 2 s; on store v1.1's first-P table the window starts late enough after the origin
    for the station and event shifts together (the signal must be zero for that long after the origin)."""
    import json
    from pathlib import Path
    w = S.PWindow(tp_s=np.zeros((1, 1)))
    assert (w.pre_s, w.taper_s) == (2.0, 2.0)
    pt = json.loads((Path(__file__).resolve().parents[1] / "data/v3/seismic/wstore_v1_1_ptimes.json").read_text())
    start = float(np.min(pt["tp_s"])) - w.pre_s
    assert start >= LK.W_BAND_ERROR.tau_max_s + LK.EVENT_ERROR_C5.max_shift_s() + 10


def test_p_window_leaves_room_for_the_timing_errors():
    """The same for the P band, whose store (outside the repository) windows each node from its own first P
    (config.p_store). The stations the stores model are at least world.ZONE_DEG[0] from every unit source
    (world.zone_stations), so no P reaches them sooner than the shortest straight line from any source depth to the
    station, R sin(distance), at the fastest P speed in the Earth (under 14 km/s; PREM's largest is 13.72). That,
    less the window's lead, must leave the P band's station and event shifts together (lik's runtime guard: 7.2 +
    12 s), with the W test's 10 s to spare. The store itself starts at 5 degrees and its first P at 5 degrees is
    later still."""
    from tsunamisim_v3.seismic import config as C
    from tsunamisim_v3.seismic import world as SW

    need = LK.P_BAND_ERROR.tau_max_s + LK.EVENT_ERROR_C5.max_shift_s()
    assert need == pytest.approx(19.2)
    earliest_p = 6371.0 * math.sin(math.radians(SW.ZONE_DEG[0])) / 14.0
    assert earliest_p - C.WINDOW_PRE_S >= need + 10


def test_lowpass_responses_give_the_lowpassed_synthetic(stores):
    """C4: responses low-passed once give every row's synthetic low-passed (linear, time-invariant), zero before
    the first sample."""
    lh = stores[0]
    R0 = Y.build_responses(lh, BASIS, STATIONS, 4e10, geom=geom)
    R1 = Y.build_responses(lh, BASIS, STATIONS, 4e10, geom=geom, lowpass_hz=0.05)
    assert R1.meta["lowpass_hz"] == 0.05 and np.array_equal(R0.lo, R1.lo)
    for units, slip, on, rise in catalogue()[2]:
        x0 = Y.row_synthetic(R0, units, slip, on, rise)
        x1 = Y.row_synthetic(R1, units, slip, on, rise)
        want = Y.lowpass(x0, lh.dt, 0.05)
        assert np.abs(x1 - want).max() <= 1e-5 * np.abs(want).max()
        assert np.all(x1[..., :int(R1.lo.min())] == 0.0)


def test_burg_follows_a_steep_spectrum():
    """The noise fit (Burg): on a series like a real displacement record (a resonance under a drift 1,000 times
    larger, a double pole near 1) the continuation keeps the hour's level in every band; Yule-Walker's collapses to
    a low order and is many times too loud above 20 mHz (the reason for Burg)."""
    rng = np.random.default_rng(9)
    res = signal.lfilter([1.0], [1.0, -1.6, 0.9], rng.standard_normal(30000))
    drift = signal.lfilter([1.0], [1.0, -1.998, 0.998001], rng.standard_normal(30000))
    x = (res + 1e3 * drift / drift.std())[-4000:]
    pre = x[-3600:]
    bands = [signal.butter(4, v, btype="band", fs=1.0, output="sos") for v in ((0.002, 0.02), (0.02, 0.05),
                                                                                (0.05, 0.2))]

    def ratio(method):
        m = N.fit_ar(pre, method=method)
        out = []
        for k in range(8):
            post = N.simulate(m, pre, np.ones(3600, bool), np.random.default_rng(k))
            out.append([np.std(signal.sosfilt(b, post)[600:]) / np.std(signal.sosfilt(b, pre)[600:])
                        for b in bands])
        return np.median(out, axis=0), m
    rb, mb = ratio("burg")
    ry, _ = ratio("yw")
    assert np.all(np.abs(np.log(rb)) < np.log(2.0)), rb
    assert np.max(np.abs(np.log(ry))) > np.log(4.0), ry
    assert np.all(np.abs(np.roots(np.r_[1.0, -np.asarray(mb["phi"])])) < 1.0)
    assert mb["method"] == "burg" and N.fit_ar(pre) == N.fit_ar(pre.copy())


# ============================================================================ phase 4: C6 C, C7 B, the P store


def window_by_hand(g, tp, pre, taper, base, i0, dt):
    """The P window written out (no code shared with store.PWindow): mean over [tp - pre - base, tp - pre) removed,
    then 0 before tp - pre and a raised cosine to 1 at tp - pre + taper; (first non-zero sample, trace from there)."""
    t = dt * (i0 + np.arange(g.shape[-1]))
    ts = tp - pre
    m = (t >= ts - base) & (t < ts)
    g = g - g[:, m].mean(axis=1, keepdims=True)
    w = np.where(t < ts, 0.0, np.where(t >= ts + taper, 1.0, 0.5 - 0.5 * np.cos(np.pi * (t - ts) / taper)))
    k = int(np.flatnonzero(w > 0)[0])
    return i0 + k, (g * w)[:, k:]


def test_zero_phase_lowpass_before_the_window(stores):
    """C6 C: each node trace is low-passed forward and back (zero phase) before the window, so the response is
    exactly 0 before tP - pre; the filter does not delay (a symmetric pulse keeps its centre, the causal filter
    moves it)."""
    lh = stores[0]
    lp = S.GFStore.from_arrays("lp", lh.depths_km, lh.dist0_deg, lh.ddist_deg, lh.dt,
                               [lh.tables(iz) for iz in range(lh.n_depth)], window=lh.window, lowpass_hz=0.05)
    sos = signal.butter(4, 0.05, fs=1.0, output="sos")
    for iz, ix in ((0, 0), (1, 3), (2, 4)):
        raw = np.asarray(lh.tables(iz)[ix], np.float64)
        filt = signal.sosfiltfilt(sos, np.concatenate([np.zeros((10, 600)), raw], axis=1), axis=1,
                                  padtype=None)[:, 600:]
        w = lh.window
        a_want, g_want = window_by_hand(filt, float(w.tp_s[iz, ix]), w.pre_s, w.taper_s, w.base_s, 0, 1.0)
        a_got, g_got = lp.node_trace(iz, ix)
        assert a_got == a_want and a_got * lp.dt >= w.tp_s[iz, ix] - w.pre_s
        np.testing.assert_allclose(g_got, g_want, rtol=0, atol=1e-12 * np.abs(g_want).max())
    x = np.exp(-0.5 * ((np.arange(800) - 400.0) / 30.0) ** 2)[None, :]
    zp = S.zero_phase_lowpass(x, 1.0, 0.01)[0]
    causal = Y.lowpass(x, 1.0, 0.01)[0]
    assert int(np.argmax(zp)) == 400 and np.abs(zp[400 - 50] - zp[400 + 50]) < 1e-3 * zp.max()
    assert int(np.argmax(causal)) > 430
    assert lp.describe()["lowpass"] == {"version": S.LOWPASS_VERSION, "f_hz": 0.05, "pad": S.ZERO_PHASE_PAD}


@pytest.fixture(scope="module")
def stores_lp(stores):
    """The fixture's stores with the W band low-passed with zero phase (C6 C) and the P band timing on 0.2 s."""
    lh, pw, _, Rp = stores
    lp = S.GFStore.from_arrays("lp", lh.depths_km, lh.dist0_deg, lh.ddist_deg, lh.dt,
                               [lh.tables(iz) for iz in range(lh.n_depth)], window=lh.window, lowpass_hz=0.08)
    return lp, pw, Y.build_responses(lp, BASIS, STATIONS, 4e10, geom=geom), Rp


P_STEP = {"lh": LK.ModelError(0.3, 1.5, 3), "pw": LK.ModelError(0.2, 0.6, 1.4, tau_step_s=0.2)}


def test_lowpassed_store_and_p_lattice_equal_dense_brute_force(stores_lp):
    """The oracle on the C6 C store with the P band's timing on a 0.2 s lattice and the event error on (C7 B), against
    the dense brute force at every grid point."""
    _, _, R, Rp = stores_lp
    cat, timing, rows, channels, merr, _ = make_episode(stores_lp, merr=P_STEP, event=EV, seed=23)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=EV)
    got, got_g = term.loglik(np.arange(len(rows)), SHAPE_TIMES, grid=True)
    want, want_g = brute_event(stores_lp, rows, channels, merr, SHAPE_TIMES, EV)
    assert np.abs(want[:, -1] - want[2, -1]).max() > 5.0
    np.testing.assert_allclose(got_g, want_g, atol=2e-6)
    np.testing.assert_allclose(got, want, atol=2e-6)


def test_p_timing_lattice_and_default_event():
    me = LK.ModelError(0.2, 0.6, 1.4, tau_step_s=0.2)
    t, lp = me.taus()
    assert t.dtype == np.float64 and t.size == 15 and t[0] == pytest.approx(-1.4) and t[7] == 0.0
    assert float(np.exp(lp).sum()) == pytest.approx(1.0)
    rng = np.random.default_rng(4)
    d = np.array([me.draw(rng)[1] for _ in range(20000)])
    assert set(np.round(d / 0.2, 9)) <= set(np.arange(-7, 8).astype(float))
    assert np.std(d) == pytest.approx(0.6, rel=0.05)
    assert LK.ModelError(0.3, 1.5, 3).taus()[0].dtype == np.int64
    with pytest.raises(ValueError):
        LK.ModelError(0.2, 0.6, 1.3, tau_step_s=0.2 * 1.5)
    assert me.to_json()["tau_step_s"] == 0.2
    import dataclasses
    assert {f.name: f.default for f in dataclasses.fields(LK.SeismicTerm)}["event"] == LK.EVENT_ERROR_C5


def write_pstore(root, depths, segs, n, dt, seed):
    """A small store in the P store v1 layout (docs/v3/pstore.md): index.json (grid with distance segments, the
    0.2 s time layout, per-node start times) and pz_d{depth_m:05d}m.npy [n_dist, 4, n]."""
    import json
    rng = np.random.default_rng(seed)
    dists = np.concatenate(segs)
    t0s = np.round((50.0 + 8.0 * (dists[None, :] - dists[0]) + 0.3 * np.arange(len(depths))[:, None]) / dt) * dt
    files = []
    for k, z in enumerate(depths):
        f = f"pz_d{round(z * 1000):05d}m.npy"
        np.save(root / f, (1e-16 * rng.standard_normal((dists.size, 4, n))).astype(np.float32))
        files.append({"file": f, "depth_km": z, "sha256": "x", "t0_s": t0s[k].tolist(),
                      "p_begin_s": (t0s[k] + 60.0 + 0.07).tolist()})
    idx = {"version": "pstore_test", "grid": {"source_depths_km": list(depths),
                                              "segments": [{"distances_deg": [float(v) for v in sg]} for sg in segs]},
           "layout": {"shape": [int(dists.size), 4, n], "time": {"deltat_s": dt, "nsamples": n}},
           "files": files[::-1]}
    (root / "index.json").write_text(json.dumps(idx))
    return dists, t0s


def test_pstore_reader_axes_and_slots(tmp_path):
    """The P store reader: the joined irregular distance axis, the irregular depth axis read within a layer (9.99
    and 17.99 km), each node's start on the 0.2 s lattice, the four vertical traces in their elastic10 slots (Z
    only), and the window from the node's start."""
    depths = [4.0, 5.0, 9.0, 9.99, 10.0, 11.0, 17.0, 17.99, 18.0, 19.0]
    segs = [np.round(np.arange(5.0, 5.35, 0.1), 6), np.round(np.arange(5.5, 6.0, 0.2), 6)]
    dists, t0s = write_pstore(tmp_path, depths, segs, 300, 0.2, 3)
    gp = S.GFStore.from_pstore(tmp_path, lead_s=60.0)
    assert gp.n_dist == dists.size and gp.interfaces_km == S.AK135F_NO_OCEAN_INTERFACES_KM
    near = lambda z, d: gp.nodes(z, d)[0][:2]
    assert near(9.5, 5.0) == (3, 0) and near(9.996, 5.0) == (3, 0) and near(10.4, 5.0) == (4, 0)
    assert near(17.995, 5.0) == (7, 0) and near(18.2, 5.0) == (8, 0)
    assert near(6.0, 5.24) == (1, 2) and near(6.0, 5.36) == (1, 3) and near(6.0, 5.42) == (1, 4)
    assert [(ix, round(w, 6)) for _, ix, w in gp.nodes(5.0, 5.4, "bilinear")] == [(3, 0.5), (4, 0.5)]
    assert [(iz, round(w, 6)) for iz, _, w in gp.nodes(9.995, 5.0, "bilinear")] == [(3, 1.0)]
    with pytest.raises(ValueError):
        gp.nodes(6.0, 5.95)
    iz, ix = 2, 5
    raw = np.load(tmp_path / "pz_d09000m.npy")[ix]
    a, g = S.GFStore(**{**gp.__dict__, "window": None}).node_trace(iz, ix)
    assert a == round(t0s[iz, ix] / 0.2) and np.array_equal(g[[5, 6, 7, 9]], raw.astype(np.float64))
    assert not g[[0, 1, 2, 3, 4, 8]].any()
    m6 = S.fault_m6(20.0, 15.0, 90.0)
    u = S.g10_to_zne(m6, 40.0, 200.0) @ g
    f = S.mt_weights(m6, 40.0)
    np.testing.assert_allclose(u[0], -(f[0] * raw[0] + f[1] * raw[1] + f[2] * raw[2] + f[5] * raw[3]), rtol=1e-12)
    assert not u[1:].any()
    a_w, _ = gp.node_trace(iz, ix)
    assert abs(a_w * 0.2 - (t0s[iz, ix] + 60.0 - gp.window.pre_s)) <= 0.2 + 1e-9


def test_v3_config(tmp_path):
    """seismic.config: the P store's window from each node's start plus 60 s, the W band's zero-phase low-pass,
    the event error on, the P band's law only once calibrated."""
    from tsunamisim_v3.seismic import config as CF
    _, t0s = write_pstore(tmp_path, [4.0, 5.0, 6.0], [np.round(np.arange(5.0, 5.35, 0.1), 6)], 300, 0.2, 5)
    gp = CF.p_store(tmp_path)
    np.testing.assert_allclose(gp.window.tp_s, t0s + 60.07, atol=1e-9)
    assert (gp.window.pre_s, gp.window.taper_s, gp.window.base_s) == (2.0, 2.0, 20.0)
    assert CF.W_LOWPASS_HZ == 0.01 and CF.EVENT_ERROR is LK.EVENT_ERROR_C5
    me = CF.model_error()
    assert me["lh"] is LK.W_BAND_ERROR and (("pw" in me) == (CF.P_BAND_ERROR is not None))
    assert CF.describe()["version"] == CF.CONFIG_VERSION


# ============================================================================ phase 5: instrument responses

# An STS-2-like first stage (velocity input, rad/s), as a book epoch states it.
STS2 = {"poles": [[-0.037004, 0.037016], [-0.037004, -0.037016], [-251.33, 0.0], [-131.04, -467.29],
                  [-131.04, 467.29]], "zeros": [[0.0, 0.0], [0.0, 0.0]], "sensitivity": 6.0e9, "sensitivity_freq": 0.02,
        "input_units": "M/S", "transfer": "LAPLACE (RADIANS/SECOND)", "dip": -90.0}


def _resp(**kw):
    return I.Response.from_epoch({**STS2, **kw})


def test_instrument_gain_units_and_polarity():
    """The analog response is counts per m of displacement: its modulus over (2 pi f)^n at the sensitivity frequency
    is the sensitivity (n = 1 for velocity input, 2 for acceleration); dip +90 flips the sign."""
    r = _resp()
    f = STS2["sensitivity_freq"]
    h = I.analog_response(r, 1.0, [f])[0]
    assert abs(abs(h) / (2 * math.pi * f) - 6.0e9) <= 1e-6
    acc = _resp(input_units="m/s**2", zeros=[[0.0, 0.0]], sensitivity=1.2e6, sensitivity_freq=1.0)
    ha = I.analog_response(acc, 5.0, [1.0])[0]
    assert abs(abs(ha) / (2 * math.pi) ** 2 - 1.2e6) <= 1e-6
    hd = I.analog_response(_resp(dip=90.0), 1.0, [0.01, 0.05])
    np.testing.assert_allclose(hd, -I.analog_response(r, 1.0, [0.01, 0.05]), rtol=1e-14)
    with pytest.raises(ValueError):
        _resp(input_units="COUNTS")
    with pytest.raises(ValueError):
        _resp(dip=0.0)


def test_instrument_hertz_roots_equal_radian_roots():
    """The same response stated in Hz (LAPLACE (HERTZ)) gives the same analog and digital filter."""
    hz = _resp(transfer="LAPLACE (HERTZ)", poles=[[a / (2 * math.pi), b / (2 * math.pi)] for a, b in STS2["poles"]])
    z0, p0, k0 = I.analog_zpk(_resp(), 1.0)
    z1, p1, k1 = I.analog_zpk(hz, 1.0)
    np.testing.assert_allclose(p1, p0, rtol=1e-12)
    np.testing.assert_allclose(z1, z0, atol=0)
    assert abs(k1 / k0 - 1.0) <= 1e-12
    np.testing.assert_allclose(I.digital_sos(hz, 5.0), I.digital_sos(_resp(), 5.0), rtol=1e-9, atol=1e-12)


def test_instrument_digital_is_the_warped_analog():
    """The digital filter's response at f is the analog response at (fs / pi) tan(pi f / fs) (the bilinear
    transform), so it equals the analog to 1e-3 at 10 mHz and 1 sample/s (near the corner); flat-velocity sensors read 15.6 % strong
    at 1 Hz and 5 samples/s (the warp of the displacement-to-velocity factor)."""
    r = _resp()
    for fs, f in ((1.0, np.array([0.001, 0.003, 0.01, 0.05])), (5.0, np.array([0.01, 0.1, 0.5, 1.0]))):
        sos = I.digital_sos(r, fs)
        fa = fs / math.pi * np.tan(math.pi * f / fs)
        np.testing.assert_allclose(I.digital_response(sos, fs, f), I.analog_response(r, fs, fa), rtol=1e-8)
    sos1 = I.digital_sos(r, 1.0)
    assert np.max(np.abs(I.digital_response(sos1, 1.0, [0.01]) / I.analog_response(r, 1.0, [0.01]) - 1)) < 1e-3
    g = abs(I.digital_response(I.digital_sos(r, 5.0), 5.0, [1.0])[0] / I.analog_response(r, 5.0, [1.0])[0])
    assert abs(g - 1.156) < 0.01


def test_instrument_filter_in_the_time_domain():
    """Brute force: a long sinusoid through the filter comes out, once the start-up has died away, with the
    digital response's amplitude and phase (least squares on the last 2,000 samples)."""
    r = _resp()
    for fs, f in ((1.0, 0.004), (5.0, 0.7)):
        sos = I.digital_sos(r, fs)
        t = np.arange(40000) / fs
        y = I.apply(sos, np.sin(2 * math.pi * f * t))
        tt = t[-2000:]
        X = np.stack([np.sin(2 * math.pi * f * tt), np.cos(2 * math.pi * f * tt)], axis=1)
        a, b = np.linalg.lstsq(X, y[-2000:], rcond=None)[0]
        h = I.digital_response(sos, fs, [f])[0]
        assert abs(complex(a, b) / h - 1.0) < 1e-6


def test_instrument_causal_shift_invariant_and_linear():
    """Zero before the first non-zero input stays exactly zero; a shift of the input shifts the output bit for bit;
    the filter is linear."""
    sos = I.digital_sos(_resp(), 1.0)
    rng = np.random.default_rng(3)
    x = np.zeros(3000)
    x[700:] = rng.standard_normal(2300)
    y = I.apply(sos, x)
    assert np.all(y[:700] == 0.0) and np.any(y[700:] != 0.0)
    ys = I.apply(sos, Y.shift_samples(x, 37))
    assert np.array_equal(ys, Y.shift_samples(y, 37))
    x2 = rng.standard_normal(3000)
    np.testing.assert_allclose(I.apply(sos, 2.5 * x - 0.5 * x2), 2.5 * y - 0.5 * I.apply(sos, x2), rtol=1e-9,
                               atol=1e-9 * np.abs(y).max())
    X = np.stack([x, x2])
    np.testing.assert_array_equal(I.apply(sos, X, axis=-1)[0], y)


def test_instrument_improper_first_stage():
    """A first stage with more zeros than poles (after the displacement zero) gets poles far above the band: the
    filter exists and its response in the band is the stated one (modulus to 1e-4, phase to 0.02 rad)."""
    zs = [[0.0, 0.0], [0.0, 0.0], [-400.0, 0.0], [-600.0, 0.0], [-800.0, 0.0]]
    pl = [STS2["poles"][i] for i in (0, 1, 3, 4)]
    r = _resp(zeros=zs, poles=pl)
    z, p, _ = I.analog_zpk(r, 5.0)
    assert z.size == p.size == 6 and np.allclose(p[4:], -2 * math.pi * I.AUX_POLE_X * 5.0)
    sos = I.digital_sos(r, 5.0)
    assert np.all(np.isfinite(sos))
    f = np.array([0.02, 0.1, 0.3])
    s = 1j * 2 * math.pi * f[:, None]
    zz = np.array([complex(a, b) for a, b in zs] + [0j])
    pp = np.array([complex(a, b) for a, b in pl])
    stated = np.prod(s - zz, axis=1) / np.prod(s - pp, axis=1)
    ratio = I.analog_response(r, 5.0, f) / stated
    assert np.max(np.abs(np.abs(ratio / ratio[0]) - 1.0)) < 1e-4       # modulus
    assert np.max(np.abs(ratio / ratio[0] - 1.0)) < 2e-2                # and phase (11 mrad, 6 ms, at 0.3 Hz)


def test_instrument_key_and_epochs():
    """The key is a fixed function of the response and the rate (not of the epoch's other fields or key order);
    the epoch lookup takes the epoch open at the time."""
    k = I.key(_resp(), 1.0)
    assert I.key(I.Response.from_epoch(dict(reversed(list({**STS2, "sta": "X"}.items())))), 1.0) == k
    assert I.key(_resp(), 5.0) != k and I.key(_resp(sensitivity=6.0e9 + 1.0), 1.0) != k
    assert I.key(_resp(input_units="m/s"), 1.0) == k and I.key(_resp(dip=90.0), 1.0) != k
    assert I.Response.from_json({"fs": 1.0, **_resp().to_json()}) == _resp()
    eps = [{**STS2, "net": "IU", "sta": "ABC", "loc": "00", "cha": "LHZ", "start": 0.0, "end": 100.0},
           {**STS2, "net": "IU", "sta": "ABC", "loc": "00", "cha": "LHZ", "start": 100.0, "end": None,
            "sensitivity": 7.0e9}]
    idx = I.book_index(eps)
    assert I.channel_epoch(idx, "IU.ABC", "00", "LHZ", 50.0)["sensitivity"] == 6.0e9
    assert I.channel_epoch(idx, "IU.ABC", "00", "LHZ", 100.0)["sensitivity"] == 7.0e9
    with pytest.raises(KeyError):
        I.channel_epoch(idx, "IU.ABC", "10", "LHZ", 50.0)


def test_instrument_filtered_responses_give_the_filtered_synthetic(stores):
    """Each unit source's response filtered once gives every row's synthetic filtered (the synthesis's shifts, sums
    and rise-time filter commute with the instrument), zero before the first sample."""
    import dataclasses
    lh = stores[0]
    R0 = Y.build_responses(lh, BASIS, STATIONS, 4e10, geom=geom)
    sos = I.digital_sos(_resp(), 1.0 / lh.dt)
    R1 = dataclasses.replace(R0, data=[I.apply(sos, d).astype(np.float32) for d in R0.data])
    for units, slip, on, rise in catalogue()[2]:
        x0 = Y.row_synthetic(R0, units, slip, on, rise)
        x1 = Y.row_synthetic(R1, units, slip, on, rise)
        want = I.apply(sos, x0)
        assert np.abs(x1 - want).max() <= 1e-5 * np.abs(want).max()
        assert np.all(x1[..., :int(R1.lo.min())] == 0.0)


# ============================================================================ the switch and the continuous P band


def tapered_stores(stores):
    """The test stores' responses with their last samples tapered to exactly zero (world.end_taper, 2b A)."""
    import dataclasses

    from tsunamisim_v3.seismic import world as SW

    lh, pw, R, Rp = stores

    def tapered(RR, n_taper, n_zero):
        w = SW.end_taper(n_taper, n_zero)
        data = []
        for d in RR.data:
            d = np.array(d, np.float64)
            d[..., d.shape[-1] - w.size:] *= w
            data.append(d)
        return dataclasses.replace(RR, data=data)
    return lh, pw, tapered(R, 40, 8), tapered(Rp, 200, 40)


def make_episode_switch(stores, sw_s=37.0, post_s=470.0, truth=2, merr=None, seed=23, event=None):
    """Channels as world-3 writes them: the real record before a switch ``sw_s`` before the origin, the noise
    model's continuation from the switch, the signal from the origin, records ``post_s`` long after the origin
    (past both stores' responses: lh 420 s, pw 400 s), the synthetic computed to where it is exactly zero; XX.C
    with gaps before the switch, across the origin and after it."""
    from tsunamisim_v3.seismic import world as SW

    _, _, R, Rp = stores
    cat, timing, rows = catalogue()
    merr = merr or LK.ModelError(sigma_a=0.3, sigma_tau_s=1.5, tau_max_s=3)
    rng = np.random.default_rng(seed)
    ea, et = event.draw(rng) if event is not None else (0.0, 0)
    units, slip, on, rise = rows[truth]
    Rs = {"lh": R, "pw": Rp}
    xs = {k: Y.row_synthetic(RR, units, slip, on, rise, k_range=(0, SW.synth_end(RR, on, rise)))
          for k, RR in Rs.items()}
    layout = [("XX.A", 0, [("lh", "Z"), ("lh", "N")]), ("XX.B", 1, [("lh", "Z"), ("pw", "Z")]),
              ("XX.C", 2, [("lh", "Z"), ("pw", "Z")])]
    phis = {"Z": [0.9, -0.3], "N": [1.3, -0.6, 0.15]}
    channels = []
    for (sid, s, chans), lat in zip(layout, (7.0, 4.0, 12.0)):
        ae = {key: (merr[key] if isinstance(merr, dict) else merr).draw(rng) for key in dict.fromkeys(k for k, _ in chans)}
        for key, comp in chans:
            A, tau = ae[key]
            RR = Rs[key]
            dt = RR.dt
            npre, k_sh, npost = round(600 / dt), round(sw_s / dt), round(post_s / dt)
            scale = 0.02 * np.abs(xs[key][s]).max()
            y_pre = ar_series(rng, phis[comp], scale, npre) + 0.1 * scale
            rel_pre = np.arange(-npre - k_sh, -k_sh) * dt + lat
            present = np.ones(k_sh + npost, bool)
            if sid == "XX.C":
                y_pre[100:120] = np.nan
                present[k_sh - round(5 / dt):k_sh + round(3 / dt)] = False       # a gap across the origin
                present[k_sh + round(90 / dt):k_sh + round(97 / dt)] = False
            model = N.fit_at_origin(y_pre, rel_pre, npre, dt, p_max=6)
            y = LK.record(xs[key][s, RR.comps.index(comp)], A * math.exp(ea), round((tau + et) / dt), model, y_pre,
                          present, rng, k_shift=k_sh, zero_after=True)
            assert np.array_equal(y[:npre], y_pre, equal_nan=True)               # real before the switch
            release = np.r_[rel_pre, np.arange(-k_sh, npost) * dt + lat]
            channels.append(LK.Channel(sid=sid, comp=comp, store=key, s=s, c=RR.comps.index(comp),
                                       t0=-(npre + k_sh) * dt, dt=dt, y=y, release=release, model=model,
                                       k_switch=npre))
    return cat, timing, rows, channels, merr


LONG_TIMES = np.array([0.0, 60.0, 100.0, 210.0, 400.0, 470.0])


@pytest.mark.parametrize("merr", [LK.ModelError(0.3, 1.5, 3), {"lh": MIX, "pw": LK.ModelError(0.1, 1.0, 2)}])
def test_switch_and_records_past_the_responses_equal_dense_brute_force(stores, merr):
    """2a B and 2b A: the noise model drawn from a switch before the origin (the oracle conditions on the real record
    before it, and on the model's samples between it and the origin), and records running past the responses,
    whose last samples are zero: SeismicTerm equals the dense Gaussian brute force, which reads the synthetic as zero
    past where every unit's delayed response ends."""
    st = tapered_stores(stores)
    _, _, R, Rp = st
    cat, timing, rows, channels, merr = make_episode_switch(st, merr=merr)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    got = term.loglik(np.arange(len(rows)), LONG_TIMES)
    want = brute_loglik(st, rows, channels, merr, LONG_TIMES)
    assert np.abs(want[:, -1] - want[2, -1]).max() > 5.0
    np.testing.assert_allclose(got - got[2], want - want[2], atol=2e-6)


def test_switch_with_the_event_error_equals_dense_brute_force(stores):
    st = tapered_stores(stores)
    _, _, R, Rp = st
    merr = LK.ModelError(0.3, 1.5, 3)
    cat, timing, rows, channels, merr = make_episode_switch(st, merr=merr, event=EV, seed=29)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=EV)
    got = term.loglik(np.arange(len(rows)), SHAPE_TIMES)
    want, _ = brute_event(st, rows, channels, merr, SHAPE_TIMES, EV)
    np.testing.assert_allclose(got, want, atol=2e-6)


def test_records_past_responses_without_a_zero_tail_are_refused(stores):
    """Past the responses the synthetic is taken as zero only if their last samples are: otherwise an error."""
    _, _, R, Rp = stores
    cat, timing, rows, channels, merr = make_episode_switch(tapered_stores(stores))
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    with pytest.raises(ValueError, match="past the responses"):
        term.loglik(np.arange(len(rows)), LONG_TIMES)


def test_record_keeps_the_real_samples_and_shifts_the_signal_by_the_switch():
    """record(k_shift): the real samples before the switch unchanged; the noise from the switch is simulate's draw;
    the signal starts at the origin, k_shift samples after the switch."""
    rng = np.random.default_rng(4)
    model = {"phi": [0.6], "sigma": 1.0, "mean": 3.0}
    y_pre = rng.normal(3.0, 1.2, 50)
    x = np.r_[np.zeros(5), np.arange(1.0, 11.0)]
    present = np.ones(40, bool)
    y = LK.record(x, 2.0, 1, model, y_pre, present, np.random.default_rng(9), k_shift=12, zero_after=True)
    noise = N.simulate(model, y_pre, present, np.random.default_rng(9))
    sig = np.zeros(40)
    k = np.arange(40) - 12 - 1
    ok = (k >= 0) & (k < x.size)
    sig[ok] = 2.0 * x[k[ok]]
    np.testing.assert_array_equal(y[:50], y_pre)
    np.testing.assert_allclose(y[50:], noise + sig, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        LK.record(x, 2.0, 1, model, y_pre, present, rng, k_shift=12)              # past x's end, not zero_after


def test_p_window_end_taper():
    """The P store's end taper: the trace falls to exactly zero at its last sample, unchanged before the taper."""
    tp = np.array([[20.0]])
    g = np.ones((10, 400))
    w0 = S.PWindow(tp_s=tp, pre_s=2.0, taper_s=2.0, base_s=0.0)
    w1 = S.PWindow(tp_s=tp, pre_s=2.0, taper_s=2.0, base_s=0.0, end_taper_s=10.0)
    k0, a = w0.apply(0, 0, g, 0, 0.2)
    k1, b = w1.apply(0, 0, g, 0, 0.2)
    assert k0 == k1 and b[:, -1].max() == 0.0
    np.testing.assert_array_equal(a[:, :-50], b[:, :-50])
    assert np.all(np.diff(b[0, -51:]) <= 0)


def test_records_past_the_responses_whiten_rows_or_responses_alike(stores):
    """Past the responses' end the two whitening paths (the responses whitened once, for many rows; each row's
    synthetic whitened, for few) give the same numbers, because the responses' last samples are zero."""
    st = tapered_stores(stores)
    _, _, R, Rp = st
    cat, timing, rows, channels, merr = make_episode_switch(st)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    full = term.loglik(np.arange(len(rows)), LONG_TIMES)                       # 6 rows: the responses whitened
    for r in range(len(rows)):                                                  # 1 row: its synthetic whitened
        np.testing.assert_allclose(term.loglik(np.array([r]), LONG_TIMES), full[[r]], rtol=1e-12, atol=1e-8)


@pytest.mark.parametrize("extra", [0, 777])
def test_cached_responses_past_the_store_end_are_padded_not_shifted(tmp_path, monkeypatch, stores, extra):
    """world.responses_cached with hi beyond the store's lattice (the P band's P_RESP_S, 2b A): each file ends at
    hi with zeros after the store's end, so every response keeps its lattice times (pz2 read files that ended at
    the store's end as ending at hi, every response 620.8 s late)."""
    from tsunamisim_v3.seismic import world as SW

    _, pw, _, Rp = stores
    monkeypatch.setattr(SW.Y, "build_responses",
                        lambda gf, basis, sts, mu, hi=None, comps=("Z",), _f=Y.build_responses:
                        _f(gf, basis, sts, 4e10, hi=hi, comps=comps, geom=geom))
    hi = pw.n_t + extra
    R = SW.responses_cached("t_pw", pw, BASIS, STATIONS, hi, ("Z",), tmp_path, workers=1, build=True)
    assert R.hi == hi
    for s in range(len(STATIONS)):
        assert R.lo[s] == Rp.lo[s]
        d = np.asarray(R.data[s])
        np.testing.assert_array_equal(d[..., :Rp.hi - Rp.lo[s]], Rp.data[s])
        assert not np.any(d[..., Rp.hi - Rp.lo[s]:])


# ============================================================================ option B (b2): clipping


def amp_interval_numeric(al, be, s, lo, hi):
    """log int_lo^hi TN(A; 1, s^2) exp(al A - be A^2 / 2) dA over lo < A <= hi by quadrature around the integrand's
    peak inside the interval; -inf for an empty interval."""
    lo = max(float(lo), 0.0)
    if not lo < hi:
        return -math.inf
    if s == 0.0:
        return al - 0.5 * be if lo < 1.0 <= hi else -math.inf
    P = be + 1.0 / s ** 2
    mode, sd = (al + 1.0 / s ** 2) / P, 1.0 / math.sqrt(P)
    m = min(max(mode, lo), hi)

    def g(A):
        return -0.5 * ((A - 1.0) / s) ** 2 + al * A - 0.5 * be * A * A
    ref = g(m)
    a_, b_ = max(lo, m - 40 * sd), min(hi, m + 40 * sd)
    pts = [m] if a_ < m < b_ else None
    val, _ = integrate.quad(lambda A: math.exp(g(A) - ref), a_, b_, points=pts, epsabs=0.0, epsrel=1e-12, limit=500)
    return ref + math.log(val) - 0.5 * math.log(2 * math.pi * s * s) - float(stats.norm.logcdf(1.0 / s))


def amp_interval_law(me, al, be, lo, hi):
    if me.amp_mix:
        return float(np.logaddexp.reduce([math.log(w) + amp_interval_numeric(al, be, sg, lo, hi)
                                          for w, sg in me.amp_mix]))
    return amp_interval_numeric(al, be, me.sigma_a, lo, hi)


def test_interval_integral_closed_form():
    """The interval's closed form (log_amp_integral_interval) against quadrature: intervals around the peak, cutting
    either side, narrow ones and ones in either tail; the whole half-line is log_amp_integral to the bit; the
    mixture is the weighted sum of its components'; A = 1 exactly when sigma_a = 0."""
    rng = np.random.default_rng(31)
    n = 0
    for _ in range(25):
        c = float(rng.uniform(0.01, 400))
        b = float(rng.normal(c, 3 * math.sqrt(c) + 1))
        for s in (0.05, 0.3, 1.0, 50.0):
            P = c + 1.0 / s ** 2
            m, sd = (b + 1.0 / s ** 2) / P, 1.0 / math.sqrt(P)
            cases = [(0.0, math.inf), (m - sd, math.inf), (0.0, m + 0.5 * sd), (m - 2 * sd, m + 0.3 * sd),
                     (m + 3 * sd, m + 9 * sd), (m - 9 * sd, m - 3 * sd), (m + 0.1 * sd, m + 0.1001 * sd),
                     (m + 12 * sd, math.inf), (0.0, m - 12 * sd), (1.0, 1.0)]
            for lo, hi in cases:
                lo, hi = max(lo, 0.0), max(hi, 0.0)
                got = float(LK.log_amp_integral_interval(np.array([b]), np.array([c]), s, np.array([lo]),
                                                         np.array([hi]))[0])
                want = amp_interval_numeric(b, c, s, lo, hi)
                if math.isinf(want):
                    assert got == want
                else:
                    assert got == pytest.approx(want, abs=1e-7, rel=1e-9), (b, c, s, lo, hi)
                    n += 1
            free = LK.log_amp_integral_interval(np.array([b]), np.array([c]), s, 0.0, np.inf)
            assert free[0] == LK.log_amp_integral(np.array([b]), np.array([c]), s)[0]
    assert n > 600
    me = LK.ModelError(sigma_tau_s=1.5, tau_max_s=3, amp_mix=((0.6, 0.12), (0.39, 0.83), (0.01, 50.0)))
    for b, c, lo, hi in ((40.0, 35.0, 0.9, 1.4), (3.0, 2.0, 0.0, 0.5), (300.0, 280.0, 1.2, np.inf), (5.0, 1.0, 7.0, 9.0)):
        got = float(me.amp_integral(np.array([b]), np.array([c]), np.array([lo]), np.array([hi]))[0])
        assert got == pytest.approx(amp_interval_law(me, b, c, lo, hi), abs=1e-7)
    z = LK.log_amp_integral_interval(np.array([3.0, 3.0, 3.0]), np.array([2.0, 2.0, 2.0]), 0.0,
                                     np.array([0.0, 1.0, 0.5]), np.array([1.0, 2.0, 0.9]))
    assert z[0] == 2.0 and np.isneginf(z[1:]).all()


def test_rows_shifted_equal_each_rows_own_synthesis_bit_for_bit(stores):
    """The clip thresholds need the oracle's synthetic to be the generator's to the bit: a row's samples from a batch
    of rows (other rows, longer rise kernels, other orders) on any window equal its own row_synthetic's."""
    _, _, R, Rp = tapered_stores(stores)
    _, _, rows = catalogue()
    for RR in (R, Rp):
        own = [Y.row_synthetic(RR, u, s_, o, r, k_range=(-40, RR.hi + 300)) for u, s_, o, r in rows]
        for order in ([0, 1, 2, 3, 4, 5], [5, 2, 0], [3], [4, 1, 5, 2]):
            sel = [rows[i] for i in order]
            pr, pu, pl, ps = Y.pairs_of([np.asarray(r[0]) for r in sel], [np.asarray(r[1]) for r in sel],
                                        [np.asarray(r[2], float) for r in sel], RR)
            ker = Y.kernels_of(np.array([r[3] for r in sel]), RR.dt)
            for ka, kb in ((-40, RR.hi + 300), (7, 90), (RR.hi - 33, RR.hi + 120), (150, 151)):
                for s in range(len(RR.stations)):
                    for c in range(len(RR.comps)):
                        X = Y.rows_channel(RR, s, c, pr, pu, pl, ps, len(sel), (ka, kb), ker)
                        for j, i in enumerate(order):
                            assert np.array_equal(X[j], own[i][s, c, ka + 40:kb + 40])


def test_clip_rule_thresholds_and_record():
    """clip_thresholds is the rule |mu + exp(a) A x| > L = fs - fs/16 (away from the boundary); record_clipped
    clips exactly the present samples with A > thr, publishes them at +-fs with x's sign, leaves every other sample
    on scale and the record before the switch as it was."""
    rng = np.random.default_rng(41)
    x = rng.normal(0.0, 1.0, 400) * np.r_[np.zeros(30), np.ones(370)]
    for mu, la in ((0.0, 0.0), (90.0, 0.2), (-130.0, -0.35)):
        cl = LK.Clip(1600.0, mu)
        assert cl.level == 1500.0 == 1600.0 - LK.clip_margin(1600.0)
        thr = LK.clip_thresholds(x, cl, la)
        assert np.isposinf(thr[:30]).all()
        for A in (300.0, 700.0, 1500.0):
            direct = np.abs(mu + math.exp(la) * A * x) > cl.level
            away = np.abs(np.abs(mu + math.exp(la) * A * x) - cl.level) > 1e-9 * cl.level
            assert np.array_equal((A > thr)[away], direct[away])
    model = {"phi": [0.7, -0.2], "sigma": 2.0, "mean": 40.0}
    y_pre = 40.0 + ar_series(rng, model["phi"], 2.0, 80)
    present = np.ones(450, bool)
    present[200:210] = False
    clip = LK.Clip(1600.0, 40.0)
    y, C = LK.record_clipped(x, 1300.0, 0.1, 3, model, y_pre, present, np.random.default_rng(5), clip, k_shift=40,
                             zero_after=True)
    xu = np.zeros(450)
    xu[43:443] = x[:400]
    assert np.array_equal(C, present & (1300.0 > LK.clip_thresholds(xu, clip, 0.1)))
    assert C.sum() > 10 and (C & (xu > 0)).any() and (C & (xu < 0)).any()
    post = y[80:]
    assert np.array_equal(post[C], np.where(xu[C] > 0, 1600.0, -1600.0))
    assert np.all(np.abs(post[present & ~C]) < 1600.0)
    assert np.isnan(post[~present]).all() and np.array_equal(y[:80], y_pre)
    with pytest.raises(ValueError, match="past full scale"):           # noise past the margin stops the record
        LK.record_clipped(x, 1300.0, 0.1, 3, {**model, "sigma": 400.0}, y_pre, present, np.random.default_rng(5),
                          clip, k_shift=40, zero_after=True)


def test_clipped_noise_says_nothing_beyond_the_mask():
    """The noise on the samples left on scale depends on the clip mask only: two hidden worlds (other A, event
    amplitude, shift and synthetic) that clip the same samples give the same noise to the bit; and the stream's
    use is the same whatever clips (one standard normal per sample), so later channels' draws do not depend on it."""
    rng = np.random.default_rng(43)
    model = {"phi": [0.8, -0.3], "sigma": 3.0, "mean": -25.0}
    y_pre = -25.0 + ar_series(rng, model["phi"], 3.0, 60)
    present = np.ones(300, bool)
    present[120:125] = False
    x1 = rng.normal(0.0, 1.0, 290)
    clip = LK.Clip(2000.0, -25.0)
    y1, C1 = LK.record_clipped(x1, 1500.0, 0.0, 0, model, y_pre, present, np.random.default_rng(8), clip,
                               zero_after=True)
    # another world: the same signal (so the same clipped samples) made of another A, event amplitude and shift
    x2 = np.r_[np.zeros(2), x1] * (1500.0 / (900.0 * math.exp(0.3)))
    y2, C2 = LK.record_clipped(x2, 900.0, 0.3, -2, model, y_pre, present, np.random.default_rng(8), clip,
                               zero_after=True)
    assert np.array_equal(C1, C2) and C1.sum() > 5
    un = present & ~C1
    sig1 = np.zeros(300)
    sig1[:290] = 1500.0 * x1
    n1 = N.simulate(model, y_pre, un, np.random.default_rng(8), keyed=True)
    np.testing.assert_allclose(y1[60:][un] - sig1[un], n1[un], rtol=0, atol=1e-9)
    sig2 = np.zeros(300)
    sig2[:290] = (900.0 * math.exp(0.3)) * x2[2:]
    np.testing.assert_allclose(y2[60:][un] - sig2[un], n1[un], rtol=0, atol=1e-9)
    states = []
    for A in (10.0, 1500.0, 3000.0):                                  # nothing, some, many samples clipped
        r = np.random.default_rng(8)
        _, C = LK.record_clipped(x1, A, 0.0, 0, model, y_pre, present, r, clip, zero_after=True)
        states.append((int(C.sum()), r.standard_normal(4).tolist()))
    assert len({s[0] for s in states}) == 3 and all(s[1] == states[0][1] for s in states)


CLIP_PLAN = {("XX.A", "lh", "Z"): ("clips", 0.0), ("XX.A", "lh", "N"): ("could", 0.3),
             ("XX.B", "lh", "Z"): ("could", -0.2), ("XX.B", "pw", "Z"): ("clips", 0.25),
             ("XX.C", "lh", "Z"): ("clips", -0.3), ("XX.C", "pw", "Z"): ("tight", 0.0)}


def make_episode_clip(stores, merr, event=None, seed=51, truth=2, noise=0.005, q_clip=0.93, plan=None, quiet=None):
    """Channels as world 6 writes them (``make_episode_switch`` with full scales): per channel a full scale set from
    its noise-free record mu + exp(a) A x so that "clips" channels clip their largest 1 - q_clip of samples (both
    signs) and "could" channels stay on scale with a level only 3% above their peak ("tight": 0.05%; larger rows or
    amplitudes would clip them); the offset mu is the given fraction of the level. XX.B clips in the P band only; XX.C has
    gaps. ``quiet``: the noise's innovation sd at most the level / quiet (as the loud rule keeps channels whose
    noise stays well under the margin, level / 15). Returns (cat, timing, rows, channels, merr, truth draws
    {(sid, key): (A, tau)}, (log a, tau_e))."""
    from tsunamisim_v3.seismic import world as SW

    plan = plan or CLIP_PLAN
    _, _, R, Rp = stores
    cat, timing, rows = catalogue()
    rng = np.random.default_rng(seed)
    ea, et = event.draw(rng) if event is not None else (0.0, 0)
    units, slip, on, rise = rows[truth]
    Rs = {"lh": R, "pw": Rp}
    xs = {k: Y.row_synthetic(RR, units, slip, on, rise, k_range=(0, SW.synth_end(RR, on, rise)))
          for k, RR in Rs.items()}
    layout = [("XX.A", 0, [("lh", "Z"), ("lh", "N")]), ("XX.B", 1, [("lh", "Z"), ("pw", "Z")]),
              ("XX.C", 2, [("lh", "Z"), ("pw", "Z")])]
    phis = {"Z": [0.9, -0.3], "N": [1.3, -0.6, 0.15]}
    sw_s, post_s = 37.0, 470.0
    channels, draws = [], {}
    for (sid, s, chans), lat in zip(layout, (7.0, 4.0, 12.0)):
        for key in dict.fromkeys(k for k, _ in chans):
            draws[sid, key] = (merr[key] if isinstance(merr, dict) else merr).draw(rng)
        for key, comp in chans:
            A, tau = draws[sid, key]
            RR = Rs[key]
            dt = RR.dt
            c = RR.comps.index(comp)
            npre, k_sh, npost = round(600 / dt), round(sw_s / dt), round(post_s / dt)
            q = k_sh + round((tau + et) / dt)
            xu = np.zeros(k_sh + npost)
            k = np.arange(xu.size) - q
            ok = (k >= 0) & (k < xs[key].shape[-1])
            xu[ok] = xs[key][s, c, k[ok]]
            peak = A * math.exp(ea) * np.abs(xu)
            kind, off = plan[sid, key, comp]
            if kind == "clips":
                lev = float(np.quantile(peak[peak > 0], q_clip))
            else:
                lev = (1.03 if kind == "could" else 1.0005) * float(peak.max()) / (1.0 - abs(off))
            mu = off * lev
            fs = float(round(lev * 16.0 / 15.0))
            scale = noise * float(np.abs(xs[key][s]).max())
            if quiet is not None:
                scale = min(scale, lev / quiet)
            y_pre = ar_series(rng, phis[comp], scale, npre) + mu
            rel_pre = np.arange(-npre - k_sh, -k_sh) * dt + lat
            present = np.ones(k_sh + npost, bool)
            if sid == "XX.C":
                y_pre[100:120] = np.nan
                present[k_sh - round(5 / dt):k_sh + round(3 / dt)] = False
                present[k_sh + round(90 / dt):k_sh + round(97 / dt)] = False
            model = N.fit_at_origin(y_pre, rel_pre, npre, dt, p_max=6)
            y, _C = LK.record_clipped(xs[key][s, c], A, ea, round((tau + et) / dt), model, y_pre, present, rng,
                                      LK.Clip(fs, float(model["mean"])), k_shift=k_sh, zero_after=True)
            release = np.r_[rel_pre, np.arange(-k_sh, npost) * dt + lat]
            channels.append(LK.Channel(sid=sid, comp=comp, store=key, s=s, c=c, t0=-(npre + k_sh) * dt, dt=dt,
                                       y=y, release=release, model=model, k_switch=npre, fs=fs))
    return cat, timing, rows, channels, merr, draws, (ea, et)


def bisect_flip(pred, n, lo=1e-12, hi=1e12, iters=160):
    """A* [n]: per sample where a monotone predicate of A (False below, True above) flips, by bisection on A itself
    (0 if True everywhere, inf if never)."""
    a, b = np.full(n, lo), np.full(n, hi)
    always, never = pred(a), ~pred(b)
    for _ in range(iters):
        m = np.sqrt(a * b)
        p = pred(m)
        b, a = np.where(p, m, b), np.where(p, a, m)
    out = b.copy()
    out[always] = 0.0
    out[never] = np.inf
    return out


def feasible_interval(cons):
    """(lo, hi): the A > 0 that reproduce a group's clip pattern, found from the rule itself (a clipped sample has
    |mu + A x| > L with the published sign; one on scale |mu + A x| <= L) by bisection per sample, then checked
    inside and just outside; (1, 1) (empty) when none."""
    lo, hi = 0.0, math.inf
    for xc, sgn, xu, mu, L in cons:
        if xc.size:
            t = bisect_flip(lambda A, xc=xc, sgn=sgn, mu=mu, L=L: (np.abs(mu + A * xc) > L)
                            & (np.sign(mu + A * xc) == sgn), xc.size)
            lo = max(lo, float(t.max()))
        if xu.size:
            t = bisect_flip(lambda A, xu=xu, mu=mu, L=L: np.abs(mu + A * xu) > L, xu.size)
            hi = min(hi, float(t.min()))

    def ok(A):
        return all(np.all((np.abs(mu + A * xc) > L) & (np.sign(mu + A * xc) == sgn))
                   and np.all(np.abs(mu + A * xu) <= L) for xc, sgn, xu, mu, L in cons)
    if not lo < hi:
        return 1.0, 1.0
    mid = 0.5 * (lo + hi) if math.isfinite(hi) else 2.0 * lo + 1.0
    assert ok(mid)
    assert lo == 0.0 or not ok(lo * (1 - 1e-9))
    assert math.isinf(hi) or not ok(hi * (1 + 1e-9))
    return lo, hi


def brute_clip(stores, rows, channels, merr, times, scale=1.0, shift_s=0):
    """``brute_loglik`` with clipping: per station group, log sum_tau P(tau) int over the A that reproduce the group's
    clipped and on-scale released samples (``feasible_interval``, from the rule) of p(A) prod_channels N(on-scale
    released samples | the record before the switch, A, tau) dA; the noise's runs split at the clipped samples."""
    _, _, R, Rp = stores
    Rs = {"lh": R, "pw": Rp}
    out = np.zeros((len(rows), len(times)))
    by_sid = {}
    for ch in channels:
        by_sid.setdefault((ch.sid, ch.store), []).append(ch)
    prep = {}
    for ch in channels:
        kn = ch.k_noise
        yp = ch.y[kn:]
        clipped = np.isfinite(yp) & (np.abs(yp) == ch.fs)
        unc = np.isfinite(yp) & ~clipped
        mean, cov = dense_conditional(ch.model, ch.y[:kn], unc)
        rel = ch.release[kn:]
        for j, t in enumerate(times):
            idx = np.flatnonzero(unc & (rel <= t))
            cl = np.flatnonzero(clipped & (rel <= t))
            fac = None
            if idx.size:
                Lc = np.linalg.cholesky(cov[np.ix_(idx, idx)])
                fac = (Lc, linalg.solve_triangular(Lc, yp[idx] - mean[idx], lower=True))
            prep[id(ch), j] = (fac, idx, cl, np.sign(yp[cl]))
    for i, (units, slip, on, rise) in enumerate(rows):
        xs = {k: Y.row_synthetic(RR, units, slip, on, rise, k_range=(0, RR.hi + 200)) for k, RR in Rs.items()}
        for j in range(len(times)):
            tot = 0.0
            for (_, band), chs in by_sid.items():
                me = merr[band] if isinstance(merr, dict) else merr
                terms = []
                for tau, lp in zip(*me.taus()):
                    al = be = 0.0
                    cons = []
                    for ch in chs:
                        fac, idx, cl, sgn = prep[id(ch), j]
                        x = scale * xs[ch.store][ch.s, ch.c]
                        q = round((tau + shift_s) / ch.dt)
                        k = np.arange(ch.y.size - ch.k_noise) - (ch.k0 - ch.k_noise) - q
                        ok = (k >= 0) & (k < x.size)
                        sg = np.zeros(k.size)
                        sg[ok] = x[k[ok]]
                        if fac is not None:
                            Lc, a = fac
                            d = linalg.solve_triangular(Lc, sg[idx], lower=True)
                            al += float(a @ d)
                            be += float(d @ d)
                        cons.append((sg[cl], sgn, sg[idx], float(ch.model["mean"]), ch.fs - ch.fs / 16.0))
                    lo, hi = feasible_interval(cons)
                    terms.append(lp + amp_interval_law(me, al, be, lo, hi))
                tot += float(np.logaddexp.reduce(terms))
            out[i, j] = tot
    return out


def clip_times(channels):
    """The checking times: before any signal, just after each clipping channel's first clipped sample is released
    (where A is still loosely known, so the interval cuts its law), and later."""
    t = [0.0, 150.0, 300.0, 470.0]
    for ch in channels:
        yp = ch.y[ch.k_noise:]
        cl = np.flatnonzero(np.isfinite(yp) & (np.abs(yp) == ch.fs))
        if cl.size:
            t += [float(ch.release[ch.k_noise + cl[0]]) + 0.1, float(ch.release[ch.k_noise + cl[0]]) + 2.5]
    return np.unique(np.round(t, 6))


def clip_counts(channels):
    out = {}
    for ch in channels:
        yp = ch.y[ch.k_noise:]
        out[ch.sid, ch.store, ch.comp] = (int(np.sum(yp == ch.fs)), int(np.sum(yp == -ch.fs)))
    return out


CLIP_MERR = [LK.ModelError(0.3, 1.5, 3), {"lh": MIX, "pw": LK.ModelError(0.1, 1.0, 2)}]


@pytest.mark.parametrize("merr", CLIP_MERR)
def test_clipped_records_equal_dense_brute_force(stores, merr):
    """Option B (b2): the oracle's interval (the extremes of the thresholds over the clipped and the on-scale
    samples, every channel of the group with a full scale counting) and its closed-form integral, against the
    dense brute force that finds the feasible A from the clip rule itself and integrates numerically. The episode
    clips several samples of both signs in one record (XX.A Z, XX.C Z), clips in one band only (XX.B: P, not W),
    and has channels that never clip but would for larger amplitudes (XX.A N, XX.B Z, XX.C P), whose on-scale
    samples bound A from above: a group with no clipped sample has a finite upper bound, and where it cuts A's law
    (XX.C P, on scale by 0.05%) the oracle differs when that full scale is dropped."""
    import dataclasses

    st = tapered_stores(stores)
    _, _, R, Rp = st
    cat, timing, rows, channels, merr, _, _ = make_episode_clip(st, merr)
    n = clip_counts(channels)
    assert n["XX.A", "lh", "Z"][0] >= 2 and n["XX.A", "lh", "Z"][1] >= 2 and sum(n["XX.C", "lh", "Z"]) >= 3
    assert sum(n["XX.B", "pw", "Z"]) > 0 and sum(n["XX.B", "lh", "Z"]) == 0
    assert sum(n["XX.A", "lh", "N"]) == 0 and sum(n["XX.C", "pw", "Z"]) == 0
    times = clip_times(channels)
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=None)
    got = term.loglik(np.arange(len(rows)), times)
    want = brute_clip(st, rows, channels, merr, times)
    assert np.isfinite(want[2]).all() and np.isfinite(got[2]).all()                 # the truth is always possible
    assert np.isneginf(want).any() and np.isfinite(want[[0, 1, 3, 4, 5]]).any()
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
    fin = np.isfinite(want)
    np.testing.assert_allclose((got - got[2])[fin], (want - want[2])[fin], atol=2e-6, rtol=1e-10)
    iv = term.clip_intervals(np.array([2]), times)
    for grp in (("XX.B", "lh"), ("XX.C", "pw")):              # groups that never clipped still bound A
        assert not any(sum(v) for k, v in n.items() if k[:2] == grp)
        assert np.isfinite(iv[grp][2][0, :, -1]).all() and (iv[grp][1] == 0.0).all()
    i = next(i for i, ch in enumerate(channels) if (ch.sid, ch.store) == ("XX.C", "pw"))
    alt = list(channels)
    alt[i] = dataclasses.replace(channels[i], fs=None)
    g2 = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, alt, merr, event=None).loglik(np.arange(len(rows)), times)
    assert np.abs(g2[2] - got[2]).max() > 1e-3


EV_CLIP = LK.EventError(log_a=(-0.2, 0.25), sigma_log_a=0.2, taus_s=(-1, 2), sigma_tau_s=2.0)


def test_clipped_records_with_the_event_error_equal_dense_brute_force(stores):
    """The same with the shared event amplitude and shift: A's interval at grid amplitude exp(a) is the one at 1
    times exp(-a), across every channel of the group; the 3-component mixture in the W band."""
    st = tapered_stores(stores)
    _, _, R, Rp = st
    merr = {"lh": MIX, "pw": LK.ModelError(0.1, 1.0, 2)}
    cat, timing, rows, channels, merr, _, _ = make_episode_clip(st, merr, event=EV_CLIP, seed=53)
    assert sum(n[0] > 0 and n[1] > 0 for n in clip_counts(channels).values()) >= 2
    times = clip_times(channels)[::2]
    term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr, event=EV_CLIP)
    got, got_g = term.loglik(np.arange(len(rows)), times, grid=True)
    a, la, t, lt = EV_CLIP.grids()
    want_g = np.stack([np.stack([brute_clip(st, rows, channels, merr, times, math.exp(x), int(y)) for y in t], axis=-1)
                       for x in a], axis=-2)
    want = np.logaddexp.reduce((want_g + la[:, None] + lt[None, :]).reshape(*want_g.shape[:2], -1), axis=-1)
    assert np.isfinite(want[2]).all()
    np.testing.assert_array_equal(np.isneginf(got_g), np.isneginf(want_g))
    fin = np.isfinite(want_g)
    np.testing.assert_allclose(got_g[fin], want_g[fin], atol=2e-6, rtol=1e-10)
    fin = np.isfinite(want)
    np.testing.assert_allclose(got[fin], want[fin], atol=2e-6, rtol=1e-10)


def test_clipped_term_stages_and_chunks(stores, monkeypatch):
    """The clipped path, like the plain one (test_seismic_term_stages_and_chunks): a later stage (c0 > 0), a subset
    of rows, one row, and small chunks (CHUNK_BYTES 3000, so every chunk is one row) give the same numbers, and the
    same impossible rows, with and without the event error."""
    import sys

    st = tapered_stores(stores)
    _, _, R, Rp = st
    merr = {"lh": MIX, "pw": LK.ModelError(0.1, 1.0, 2)}
    real_chunks = LK._row_chunks
    n_chunks = []

    def spy(*a, **k):                                   # the chunk counts of the clipped path's loop
        out = real_chunks(*a, **k)
        if sys._getframe(1).f_code.co_name == "_clip_bounds":
            n_chunks.append(len(out))
        return out

    monkeypatch.setattr(LK, "_row_chunks", spy)
    for ev, seed in ((None, 51), (EV_CLIP, 53)):
        cat, timing, rows, channels, merr_, _, _ = make_episode_clip(st, merr, event=ev, seed=seed)
        assert sum(sum(v) for v in clip_counts(channels).values()) > 0
        times = clip_times(channels)
        c0 = times.size // 2
        allr = np.arange(len(rows))

        def same(got, want):
            np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
            fin = np.isfinite(want)
            assert np.isfinite(got[fin]).all()
            np.testing.assert_allclose(got[fin], want[fin], rtol=1e-12, atol=1e-9)

        monkeypatch.setattr(LK, "CHUNK_BYTES", 64 << 20)
        n_chunks.clear()
        term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr_, event=ev)
        full = term.loglik(allr, times)
        assert np.isneginf(full).any() and np.isfinite(full[2]).all()
        same(term.loglik(allr, times, c0=c0), full[:, c0:])
        same(term.loglik(np.array([4, 1]), times), full[[4, 1]])
        same(term.loglik(np.array([2]), times), full[[2]])
        assert n_chunks and max(n_chunks) == 1
        n_chunks.clear()
        monkeypatch.setattr(LK, "CHUNK_BYTES", 3000)
        same(term.loglik(allr, times), full)
        assert max(n_chunks) == len(rows)


def test_the_truth_is_always_inside_the_clip_interval(stores):
    """Over many episodes (rows, amplitudes, shifts, event errors, full scales and offsets drawn), the oracle's
    interval at the true shift holds the true A to the bit at every time, lo exp(-a) < A <= hi exp(-a), and the
    truth is never 'bad' (the generator's and the oracle's thresholds are the same numbers)."""
    st = tapered_stores(stores)
    _, _, R, Rp = st
    merr = {"lh": LK.ModelError(0.3, 1.5, 3), "pw": LK.ModelError(0.2, 1.0, 2)}
    ev = LK.EventError(log_a=(-0.3, -0.05, 0.0, 0.15, 0.4), sigma_log_a=0.2, taus_s=(-2, 0, 1, 3), sigma_tau_s=2.0)
    rng = np.random.default_rng(57)
    n_clip = n_cut = 0
    for it in range(200):
        truth = int(rng.integers(0, 6))
        plan = {k: (str(rng.choice(["clips", "could"])), float(rng.uniform(-0.4, 0.4))) for k in CLIP_PLAN}
        evi = ev if it % 2 else None
        cat, timing, _rows, channels, merr_, draws, (ea, et) = make_episode_clip(
            st, merr, event=evi, seed=1000 + it, truth=truth, q_clip=float(rng.uniform(0.8, 0.995)), plan=plan,
            quiet=400.0)
        n_clip += sum(sum(v) for v in clip_counts(channels).values())
        term = LK.SeismicTerm(cat, timing, {"lh": R, "pw": Rp}, channels, merr_, event=evi)
        times = clip_times(channels)
        iv = term.clip_intervals(np.array([truth]), times)
        assert sorted(iv) == sorted({(c.sid, c.store) for c in channels})
        E = math.exp(-float(ea))
        for (sid, key), (shifts, lo, hi, bad) in iv.items():
            A, tau = draws[sid, key]
            dt = {"lh": R, "pw": Rp}[key].dt
            j = int(np.flatnonzero(shifts == round((tau + et) / dt))[0])
            assert not bad[0, j].any()
            assert np.all(lo[0, j] * E < A) and np.all(hi[0, j] * E >= A), (it, sid, key)
            n_cut += int(np.sum((lo[0, j] > 0) | np.isfinite(hi[0, j])))
    assert n_clip > 1000 and n_cut > 500
