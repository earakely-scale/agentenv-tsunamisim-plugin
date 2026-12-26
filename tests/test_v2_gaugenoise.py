"""V2 option A (docs/v2/oracle.md, "Option A: post-origin gauge noise drawn from the oracle's own model"): the lattice
draw against brute force, the continuation read back through the oracle's own stream (its innovations are the drawn
ones, its density the generator's up to the lattice factor), the stored fits, and the pruning's path independence.
SYNTHETIC records."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.stats import chi2, norm

from tsunamisim_core import data as D
from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import gaugenoise as GN
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R

LZ_MAX = 5.4e-9          # |log Z| per innovation: 2 exp(-2 pi^2) = 5.35e-9 for s >= 1, plus float rounding


# ------------------------------------------------------------------------------------- the lattice normal

@pytest.mark.parametrize("s", [1.0, 1.2, 1.7, 3.0, 7.5, 40.0])
def test_lattice_z_equals_the_explicit_sum(s):
    for mu in [0.0, 0.13, 0.5, 0.77, -3.31, 1234.62]:
        j = np.arange(math.floor(mu - 40 * s) - 2, math.ceil(mu + 40 * s) + 3)
        brute = float(np.sum(norm.pdf((j - mu) / s) / s))
        assert abs(GN.lattice_z(mu, s) - brute) <= 1e-13
        if s >= 1.0:
            assert abs(math.log(GN.lattice_z(mu, s))) <= LZ_MAX


@pytest.mark.parametrize("s", [1.0, 1.3, 2.5, 50.0, 2000.0])
def test_reject_bound_bounds_the_ratio_everywhere(s):
    M = GN.reject_bound(s)
    for mu in np.linspace(-0.5, 0.5, 21):
        j = np.arange(math.floor(mu - 9 * s) - 1, math.ceil(mu + 9 * s) + 2)
        d = j - mu
        a, b = (d - 0.5) / s, (d + 0.5) / s
        q = np.where(a >= 0, norm.sf(a) - norm.sf(b), norm.cdf(b) - norm.cdf(a))     # accurate in either tail
        ok = q > 1e-280
        ratio = (norm.pdf(d[ok] / s) / s) / q[ok]
        assert ratio.max() <= M * (1 + 1e-9)
        # the cell probability in the tails, against scipy
        qa = np.array([GN._cell((x - 0.5) / s, (x + 0.5) / s) for x in d[ok]])
        assert np.allclose(qa, q[ok], rtol=1e-9, atol=0)


@pytest.mark.parametrize("mu,s", [(0.3, 1.0), (-5.45, 1.7), (12.9, 1.0), (0.5, 4.0)])
def test_draw_lattice_follows_the_pmf(mu, s):
    buf = GN.Buf(np.random.default_rng([20261225, int(100 * s), int(10 * abs(mu))]))
    n = 100_000
    j = np.array([GN.draw_lattice(mu, s, buf) for _ in range(n)])
    lo, hi = j.min(), j.max()
    k = np.arange(lo, hi + 1)
    pmf = norm.pdf((k - mu) / s)
    pmf = pmf / pmf.sum()
    obs = np.bincount(j - lo, minlength=k.size)
    exp = n * pmf
    keep = exp >= 5                                   # pool the sparse tails into one cell
    stat_obs = np.r_[obs[keep], obs[~keep].sum()]
    stat_exp = np.r_[exp[keep], exp[~keep].sum()]
    if stat_exp[-1] < 5:
        stat_obs, stat_exp = stat_obs[:-1], stat_exp[:-1]
        stat_exp = stat_exp * stat_obs.sum() / stat_exp.sum()
    x2 = float(np.sum((stat_obs - stat_exp) ** 2 / stat_exp))
    assert chi2.sf(x2, stat_obs.size - 1) > 1e-4


def test_draw_lattice_wide_component_moments():
    buf = GN.Buf(np.random.default_rng(5))
    j = np.array([GN.draw_lattice(17.3, 2000.0, buf) for _ in range(20_000)])
    assert abs(j.mean() - 17.3) < 4 * 2000 / math.sqrt(j.size)
    assert abs(j.std() / 2000.0 - 1.0) < 0.03


# ------------------------------------------------------------------------------------- a record continued

GID = "ioc:petr"


def toy_record(seed: int = 1, gaps: bool = True):
    """A 1-min record from origin - 24 h to origin + 36 h: tide + AR noise with outliers, gaps before and after the
    origin, and two post-origin samples with a missing agent tide."""
    rng = np.random.default_rng(seed)
    origin = 1.6e9
    t = origin - 86400.0 + 60.0 * np.arange(60 * 60 + 1)
    tide = 0.5 * np.sin(2 * np.pi * t / 44712.0) + 0.2 * np.sin(2 * np.pi * t / 86164.0)
    z = rng.normal(0, 0.004, t.size)
    z[rng.random(t.size) < 0.003] *= 12.0
    x = np.zeros(t.size)
    for k in range(2, t.size):
        x[k] = 1.3 * x[k - 1] - 0.4 * x[k - 2] + z[k]
    raw = 2.0 + tide + x
    tide_agent = 2.0 + tide + 0.01 * np.sin(2 * np.pi * t / 12000.0)
    if gaps:
        raw[300:340] = np.nan                         # before the origin
        raw[1438] = np.nan                            # the last sample before the origin
        post = np.flatnonzero(t >= origin)
        raw[post[100:160]] = np.nan                   # after it
        raw[post[700]] = np.nan
        tide_agent[post[[400, 401]]] = np.nan         # a finite raw with no agent tide
    rec = {"gauge_id": GID, "name": "toy", "lat": 53.0, "lon": 158.6, "source": "ioc", "sensor": "1-min",
           "t0_utc": D.epoch_to_iso(t[0]), "dt_s": 60.0, "raw": raw, "tide_agent": tide_agent, "latency_s": 300.0,
           "licence": "toy", "nc": False, "_grid": t}
    return rec, origin


def wave(t, origin):
    s = np.where(t >= origin + 3600.0, 0.3 * np.sin(2 * np.pi * (t - origin - 3600.0) / 1500.0)
                 * np.exp(-(t - origin - 3600.0) / 20000.0), 0.0)
    return s


def continued(tmp_path, gmix, seed=1, with_wave=True, gaps=True, law="model", spike=None):
    rec, origin = toy_record(seed, gaps)
    t = rec["_grid"]
    if spike is not None:                             # {sample index before the origin (1 = the last): metres}
        k0 = int(np.searchsorted(t, origin))
        for back, size in spike.items():
            rec["raw"][k0 - back] += size
    tide3 = np.asarray(E._r3(rec["tide_agent"]), np.float64)
    e = np.asarray(E._r3(rec["raw"]), np.float64) - tide3
    model = GN.fit_model(t, e, origin, GID, gmix, law)
    sig = wave(t, origin) if with_wave else np.zeros(t.size)
    post = t >= origin
    observed = post & np.isfinite(rec["raw"]) & np.isfinite(tide3)
    res = GN.continue_record(t, e, tide3, origin, model, sig, observed, np.random.default_rng([7, seed]), diag=True)
    raw = np.where(post, res["raw"], rec["raw"])
    path = tmp_path / f"g{seed}.json"
    path.write_bytes(E.dumps(E.gauge_doc(rec, raw)))
    g = D.load_gauge_file(path)
    stored = json.loads(E.dumps(model))               # the hidden file's round trip
    return {"rec": rec, "origin": origin, "t": t, "e": e, "model": model, "stored": stored, "sig": sig,
            "observed": observed, "res": res, "g": g, "raw": raw}


@pytest.fixture(scope="module")
def gmix():
    return O.gauge_mix_params()


@pytest.mark.parametrize("mixture,with_wave", [(True, True), (True, False), (False, True)])
def test_the_oracle_reads_back_the_drawn_innovations(tmp_path, gmix, mixture, with_wave):
    gm = gmix if mixture else None
    c = continued(tmp_path, gm, seed=3, with_wave=with_wave)
    g, origin, t = c["g"], c["origin"], c["t"]
    st = O.gauge_stream(g, origin, origin + 86400.0, 0, None, 1.0, O.gauge_mix_of(gm, GID), c["stored"])
    assert st.model == c["stored"]
    it = O.innovation_terms(st, origin)
    assert it["k"].size > 1000
    # the oracle's innovation at the true wave = the file's residual minus the generator's conditional mean
    gi = np.searchsorted(t, st.t)                                    # stream sample -> record sample
    sig_s = c["sig"][gi]
    fsig = np.sum(it["coef"] * sig_s[it["lags"]], axis=1)
    r_oracle = it["u"] - fsig
    k_rec = gi[it["k"]]
    r_gen = c["res"]["e"][k_rec] - c["res"]["mu"][k_rec]
    assert np.max(np.abs(r_oracle - r_gen)) <= 1e-12
    # every kept innovation reads observed samples (or pre-origin ones): none reads a latent value
    lag_rec = gi[it["lags"]]
    pre = t[lag_rec] < origin
    assert np.all(c["observed"][lag_rec] | pre)
    # the generator's log probability of the file = the oracle's log density + log DELTA - log Z, |log Z| tiny
    lz = c["res"]["log_z"][k_rec]
    assert np.all(np.isfinite(lz)) and np.max(np.abs(lz)) <= LZ_MAX
    if mixture:
        lk = np.rint((st.t[it["lags"]] - origin) / 60.0).astype(np.int64)
        mt = O.gauge_mix_terms(st.model["mix"], lk)
        sd = mt["mix_lam"][None, :] * float(st.model["sigma"])
        a = mt["mix_logw"] - np.log(sd) - 0.5 * math.log(2 * math.pi) - 0.5 * (r_oracle[:, None] / sd) ** 2
        lo = np.logaddexp.reduce(a, axis=1)             # the oracle's mixture density, each row its band's weights
        assert abs(lo[0] - R.mix_logpdf(r_oracle[:1], st.model["sigma"], mt["mix_lam"], mt["mix_logw"][0])[0]) < 1e-12
    else:
        lo = norm.logpdf(r_oracle, scale=st.model["sigma"])
    # brute force on a sample of innovations: the lattice pmf summed explicitly
    lam, W, bands = GN._components(st.model)
    sig_ = float(st.model["sigma"])
    for i in np.linspace(0, k_rec.size - 1, 25).astype(int):
        k = k_rec[i]
        mu = c["res"]["mu"][k]
        w = W[GN.band_of(np.array([np.rint((t[k] - origin) / 60.0)]), bands)[0]]
        j0 = int(c["res"]["j"][k])
        assert abs(c["res"]["e"][k] / GN.DELTA_M - j0) < 1e-9
        s_c = lam * sig_ / GN.DELTA_M
        on = w > 0
        span = int(40 * min(s_c[on].max(), 50.0)) + 5
        jj = np.arange(int(mu / GN.DELTA_M) - span, int(mu / GN.DELTA_M) + span + 1)
        dens = np.sum(w[on, None] * norm.pdf((jj[None, :] - mu / GN.DELTA_M) / s_c[on, None]) / s_c[on, None], axis=0)
        z_c = np.array([GN.lattice_z(mu / GN.DELTA_M, s) for s in s_c[on]])
        logp = math.log(dens[jj == j0][0]) - math.log(float(np.sum(w[on] * z_c)))
        assert abs(logp - (lo[i] + math.log(GN.DELTA_M) - lz[i])) <= 1e-9


def test_gaps_and_the_file(tmp_path, gmix):
    c = continued(tmp_path, gmix, seed=4)
    t, origin, g, rec = c["t"], c["origin"], c["g"], c["rec"]
    post = t >= origin
    # before the origin the file is the record as before; after it, null exactly where unobserved
    assert np.array_equal(np.isfinite(g.raw[~post]), np.isfinite(rec["raw"][~post]))
    ok = np.isfinite(rec["raw"][~post])
    assert np.max(np.abs(g.raw[~post][ok] - np.asarray(E._r3(rec["raw"][~post][ok])))) == 0.0
    assert np.array_equal(np.isfinite(g.raw[post]), c["observed"][post])
    assert c["res"]["n_latent"] == int(post.sum() - c["observed"][post].sum()) == 60 + 1 + 2
    # the drawn residual sits on the file's mm lattice
    e = g.raw - g.tide
    k = c["observed"]
    assert np.max(np.abs(e[k] * 1000.0 - np.rint(e[k] * 1000.0))) < 1e-9
    # the stored fit is the oracle's own refit on the file
    fit = (t >= origin - O.GAUGE_FIT_S) & (t < origin)
    refit = O.fit_noise((g.raw - g.tide)[fit], "gauge", O.gauge_mix_of(gmix, GID))
    assert json.loads(E.dumps(refit)) == c["stored"]


def test_continuation_is_deterministic_and_draws_the_model(tmp_path, gmix):
    a = continued(tmp_path, gmix, seed=5)
    b = continued(tmp_path, gmix, seed=5)
    assert np.array_equal(a["raw"], b["raw"], equal_nan=True)
    # the drawn innovations (oracle's view) have the model's law: their core sd, by a robust scale
    st = O.gauge_stream(a["g"], a["origin"], a["origin"] + 86400.0, 0, None, 1.0, O.gauge_mix_of(gmix, GID),
                        a["stored"])
    it = O.innovation_terms(st, a["origin"])
    gi = np.searchsorted(a["t"], st.t)
    r = it["u"] - np.sum(it["coef"] * a["sig"][gi][it["lags"]], axis=1)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    sd = float(st.model["sigma"])
    assert 0.8 * sd < mad < 1.6 * sd


def test_stored_fits_must_come_from_the_oracles_mixture(tmp_path, gmix):
    c = continued(tmp_path, gmix, seed=6)
    fits = {"version": GN.VERSION, "gauge_mix_sha256": gmix["sha256"], "models": {GID: c["stored"]}}
    assert O.check_gauge_fits(fits, gmix) == {GID: c["stored"]}
    with pytest.raises(ValueError, match="another noise mixture"):
        O.check_gauge_fits(dict(fits, gauge_mix_sha256="0" * 64), gmix)
    with pytest.raises(ValueError, match="another noise mixture"):
        O.check_gauge_fits(fits, None)
    assert O.check_gauge_fits(None, gmix) == {}


def test_a_stored_model_for_an_unfit_record_is_refused(tmp_path, gmix):
    c = continued(tmp_path, gmix, seed=7)
    g = c["g"]
    g.raw[(g.t >= c["origin"] - O.GAUGE_FIT_S) & (g.t < c["origin"])] = np.nan
    assert O.gauge_stream(g, c["origin"], c["origin"] + 86400.0, 0, None, 1.0, O.gauge_mix_of(gmix, GID)) is None
    with pytest.raises(ValueError, match="without a usable fit window"):
        O.gauge_stream(g, c["origin"], c["origin"] + 86400.0, 0, None, 1.0, O.gauge_mix_of(gmix, GID), c["stored"])


def test_fit_model_follows_the_oracles_window_rule(gmix):
    rec, origin = toy_record(8)
    t = rec["_grid"]
    e = np.asarray(E._r3(rec["raw"]), np.float64) - np.asarray(E._r3(rec["tide_agent"]), np.float64)
    fit = GN.fit_window(t, origin)
    e2 = e.copy()
    keep = np.flatnonzero(fit)[:GN.MIN_FIT_FINITE - 1]
    e2[fit] = np.nan
    e2[keep] = 0.001
    assert GN.fit_model(t, e2, origin, GID, gmix) is None
    e2[np.flatnonzero(fit)[GN.MIN_FIT_FINITE]] = 0.002
    assert GN.fit_model(t, e2, origin, GID, gmix) is not None


def test_record_diag_census():
    m = {"p": 2, "phi": [1.98, -0.9801], "sigma": 0.001, "mean": 0.0}
    t = np.arange(10.0) * 60.0
    e = np.r_[np.zeros(5), [0.0, 0.5, -0.2, 0.1, 0.0]]
    d = GN.record_diag(t, e, 300.0, m, t >= 300.0)
    assert abs(d["phi_sum"] - (1.98 - 0.9801)) < 1e-15
    assert abs(d["root_min"] - 1.0 / 0.99) < 1e-6
    assert d["post_max_dev_m"] == 0.5
    assert GN.record_diag(t, e, 300.0, {"p": 2, "phi": [0.0, 0.0], "sigma": 0.001, "mean": 0.0},
                          t >= 300.0)["root_min"] is None


def test_continue_refuses_a_sub_lattice_sd():
    rec, origin = toy_record(9, gaps=False)
    t = rec["_grid"]
    tide3 = np.asarray(E._r3(rec["tide_agent"]), np.float64)
    e = np.asarray(E._r3(rec["raw"]), np.float64) - tide3
    m = {"p": 2, "phi": [0.5, 0.1], "sigma": 0.0004, "mean": 0.0, "sigma_fit": 0.0004}
    with pytest.raises(ValueError, match="below the file's 1 mm lattice"):
        GN.continue_record(t, e, tide3, origin, m, np.zeros(t.size), t >= origin, np.random.default_rng(0))


# ------------------------------------------------------------------------------------- the pruning

P = Dz.ClassParams(mu_tau=0.3, s_tau=0.4, r_tau=0.02, tau_cap=3, mu_a=0.8, c0=0.3, c1=0.9, e0=0.5, e1=1.2, t1=20,
                   t2=60, rho=0.6)


def _series(R_=6, K=240):
    t = np.arange(K)
    X = np.zeros((R_, K))
    for r in range(R_):
        t0 = 40 + 7 * r
        X[r] = np.where(t >= t0, np.sin((t - t0) / 6.0) * np.exp(-(t - t0) / 80.0) * (0.1 + 0.05 * r), 0.0)
    return X


@pytest.mark.parametrize("prune", [2.0, 6.0])
def test_a_rows_pruned_value_does_not_depend_on_its_call(prune):
    """v2-oracle-0.8.1: the checkpoints are the innovation's own index, so row 5 filtered alone and in one call with
    rows 0 and 2 (which see the signal earlier, so the call's first innovation moves) gets the same increments."""
    rng = np.random.default_rng(11)
    X = _series()
    T = Dz.arrival_index(X)
    ks = np.arange(-2, 230)
    lags = np.stack([ks[2:] - lag for lag in range(3)], axis=1)
    y = Dz.apply(X[5], Dz.draw(rng, X[5], P))
    coef = np.array([1.0, -0.5, 0.2])
    e = np.concatenate([np.zeros(2), y[:230]]) + rng.normal(0, 0.002, 232)
    u = coef[0] * e[2:] + coef[1] * e[1:-1] + coef[2] * e[:-2]
    taus = Dz.tau_support(P, float(T.max()))
    lpt = Dz.tau_logpmf(P, T, taus)
    rows = [0, 2, 5]
    pf, pa, pe = {}, {}, {}
    full = Dz.station_loglik(X[rows], T[rows], P, lags, coef, u, 0.002, taus, lpt[rows], prune_nats=prune,
                             pairs_out=pf)
    alone = Dz.station_loglik(X[[5]], T[[5]], P, lags, coef, u, 0.002, taus, lpt[[5]], prune_nats=prune,
                              pairs_out=pa)
    exact = Dz.station_loglik(X[[5]], T[[5]], P, lags, coef, u, 0.002, taus, lpt[[5]], prune_nats=np.inf,
                              pairs_out=pe)
    assert np.max(np.abs(np.cumsum(full[2]) - np.cumsum(alone[0]))) <= 1e-9
    # the same shift pairs survive for row 5 in either call, and the pruning acts (some are dropped)
    on = pf["rr"] == 2
    assert np.array_equal(pf["ss"][on], pa["ss"]) and np.allclose(pf["tot"][on], pa["tot"], rtol=0, atol=1e-9)
    assert pa["ss"].size < pe["ss"].size
    # with pruning off the schedule is never read: the exact values are the call-independent ones
    ex_full = Dz.station_loglik(X[rows], T[rows], P, lags, coef, u, 0.002, taus, lpt[rows], prune_nats=np.inf)
    assert np.max(np.abs(np.cumsum(ex_full[2]) - np.cumsum(exact[0]))) <= 1e-9


# ------------------------------------------------------------------------------------- the Gaussian law (v2-gnoise-2/3)

def _ar_series(n, phi, sd, seed):
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for k in range(2, n):
        y[k] = phi[0] * y[k - 1] + phi[1] * y[k - 2] + rng.normal(0, sd)
    return y


@pytest.mark.parametrize("rule", GN.LAG_RULES)
def test_start_state_removes_spikes_and_keeps_level_changes(rule):
    phi, sd = [1.3, -0.4], 0.004
    y = _ar_series(600, phi, sd, 11)
    med = float(np.median(y))
    quiet, n = GN.start_state(y, phi, sd, med, rule)
    assert n == 0 and np.array_equal(quiet, y)
    for backs in ([1], [4], [2, 1], [7, 3]):          # isolated one- and two-sample spikes
        z = y.copy()
        for b in backs:
            z[-b] += 0.5
        c, n = GN.start_state(z, phi, sd, med, rule)
        assert n == len(backs)
        for b in backs:                               # each spike becomes its one-step prediction
            k = z.size - b
            assert c[k] == pytest.approx(phi[0] * c[k - 1] + phi[1] * c[k - 2], abs=1e-15)
            assert abs(c[k] - y[k]) < 6 * sd
        assert np.array_equal(c[:-GN.LAG_CLEAN_W], z[:-GN.LAG_CLEAN_W])
    z = y.copy()
    z[-6:] += 0.5                                     # a level change 6 samples before the origin: kept
    c, n = GN.start_state(z, phi, sd, med, rule)
    assert n == 0 and np.array_equal(c, z)
    z = y.copy()
    z[-20] += 0.5                                     # outside the examined samples: kept
    assert GN.start_state(z, phi, sd, med, rule)[1] == 0


def test_lag_clean_2_never_moves_the_start_away_from_the_median():
    """ioc:tumc2's pattern (the Gaussian pilot, 2026-12-26): a two-level record whose last samples are a run of 3 at
    the upper level and one back at the usual level. lag-clean-1 keeps the run (a level change) and replaces the
    return as a spike, so the draw would start 1.75 m from the median; lag-clean-2 keeps the record as it is."""
    phi, sd = [1.3, -0.4], 0.004
    y = _ar_series(600, phi, sd, 12)                  # deviations from the fit's mean: the usual level near 0
    med = float(np.median(y))
    z = y.copy()
    z[-4:-1] += 1.75                                  # 3 samples 1.75 m up (+1.4 m), the last back (-0.35 m)
    c1, n1 = GN.start_state(z, phi, sd, med, "lag-clean-1")
    c2, n2 = GN.start_state(z, phi, sd, med, "lag-clean-2")
    assert n1 == 1 and abs(c1[-1] - med) > 1.5      # the return replaced: the start moved away from the median
    assert n2 == 0 and np.array_equal(c2, z)
    rng = np.random.default_rng(5)                    # spikes and level changes at random: every replacement under
    for _ in range(300):                              # lag-clean-2 moves its sample toward the median
        z = _ar_series(200, phi, sd, int(rng.integers(1 << 30)))
        m = float(np.median(z))
        for k in rng.choice(np.arange(185, 200), size=int(rng.integers(1, 6)), replace=False):
            z[k] += rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 2.0)
        if rng.uniform() < 0.3:
            z[-int(rng.integers(3, 9)):] += rng.uniform(-1.0, 1.0)
        c, _ = GN.start_state(z, phi, sd, m, "lag-clean-2")
        moved = c != z
        assert np.all(np.abs(c[moved] - m) < np.abs(z[moved] - m))
    with pytest.raises(ValueError, match="median"):
        GN.start_state(z, phi, sd, None, "lag-clean-2")
    with pytest.raises(ValueError, match="rule"):
        GN.start_state(z, phi, sd, m, "lag-clean-9")


def test_gauss_model_is_the_fit_with_gaussian_innovations(gmix):
    rec, origin = toy_record(2)
    t = rec["_grid"]
    tide3 = np.asarray(E._r3(rec["tide_agent"]), np.float64)
    e = np.asarray(E._r3(rec["raw"]), np.float64) - tide3
    m = GN.fit_model(t, e, origin, GID, gmix)
    g = GN.fit_model(t, e, origin, GID, gmix, "gauss")
    assert "mix" in m and "mix" not in g and g["law"] == GN.GAUSS_LAW
    for k in ("p", "phi", "sigma", "sigma_fit", "mean"):
        assert g[k] == m[k]                           # sigma: the mixture fit's core sd, floored
    assert g["pre_mix"] == {"class": m["mix"]["class"], "f5": m["mix"]["f5"]}
    assert len(g["lags"]["e"]) == g["p"] and g["lags"]["rule"] == GN.LAG_RULE == "lag-clean-2"
    g1 = GN.gauss_model(m, t, e, origin, "lag-clean-1")          # the earlier rule, for auditing v2-gnoise-2 seasons
    assert g1["lags"]["rule"] == "lag-clean-1" and len(g1["lags"]["e"]) == g["p"]
    with pytest.raises(ValueError, match="unknown post-origin law"):
        GN.fit_model(t, e, origin, GID, gmix, "cap25")


@pytest.mark.parametrize("spike", [None, {1: 0.8}, {3: -0.6}])
def test_gauss_the_oracle_reads_back_the_drawn_innovations(tmp_path, gmix, spike):
    c = continued(tmp_path, gmix, seed=8, law="gauss", spike=spike)
    g, origin, t = c["g"], c["origin"], c["t"]
    st = O.gauge_stream(g, origin, origin + 86400.0, 0, None, 1.0, O.gauge_mix_of(gmix, GID), c["stored"])
    assert st.model == c["stored"] and "mix" not in st.model
    k0 = int(np.searchsorted(st.t, origin))
    assert np.array_equal(st.e[:k0], np.asarray(c["stored"]["lags"]["e"]))    # the stored start state
    if spike is not None:          # {3: ...}: the toy's sample 2 before the origin is missing and takes the spike's
        assert c["stored"]["lags"]["n_cleaned"] == (1 if 1 in spike else 2)     # value, so both are cleaned
    it = O.innovation_terms(st, origin)
    gi = np.searchsorted(t, st.t)
    r_oracle = it["u"] - np.sum(it["coef"] * c["sig"][gi][it["lags"]], axis=1)
    k_rec = gi[it["k"]]
    r_gen = c["res"]["e"][k_rec] - c["res"]["mu"][k_rec]
    assert np.max(np.abs(r_oracle - r_gen)) <= 1e-12
    assert it["k"][0] == k0                           # the first innovation is the origin's, from the start state
    lz = c["res"]["log_z"][k_rec]
    assert np.max(np.abs(lz)) <= LZ_MAX
    sd = float(st.model["sigma"])
    for i in np.linspace(0, k_rec.size - 1, 25).astype(int):   # the lattice pmf, one Gaussian component
        k = k_rec[i]
        mu_u, s_u, j0 = c["res"]["mu"][k] / GN.DELTA_M, sd / GN.DELTA_M, int(c["res"]["j"][k])
        jj = np.arange(int(mu_u) - 60 * int(s_u) - 5, int(mu_u) + 60 * int(s_u) + 6)
        pm = norm.pdf((jj - mu_u) / s_u) / s_u
        logp = math.log(pm[jj == j0][0]) - math.log(GN.lattice_z(mu_u, s_u))
        assert abs(logp - (norm.logpdf(r_oracle[i], scale=sd) + math.log(GN.DELTA_M) - lz[i])) <= 1e-9
    # Gaussian draws: the core sd, and nothing near the old mixture's wide components
    assert abs(np.std(r_oracle) / sd - 1.0) < 0.05 and np.max(np.abs(r_oracle)) < 6.5 * sd


def test_gauss_start_state_ignores_a_spike_the_model_law_carries(tmp_path, gmix):
    """A spike on the last pre-origin sample: the v08 law continues from it, the Gaussian law from its prediction."""
    base = continued(tmp_path, gmix, seed=9, law="gauss", with_wave=False)
    sp = continued(tmp_path, gmix, seed=9, law="gauss", with_wave=False, spike={1: 1.5})
    v08 = continued(tmp_path, gmix, seed=9, law="model", with_wave=False, spike={1: 1.5})
    post = base["t"] >= base["origin"]
    first = np.flatnonzero(post & base["observed"])[:30]
    assert np.max(np.abs(sp["res"]["e"][first] - base["res"]["e"][first])) < 0.05
    assert np.min(np.abs(v08["res"]["e"][first[:5]] - base["res"]["e"][first[:5]])) > 1.0


def test_a_stored_start_state_must_fit_the_grid(tmp_path, gmix):
    c = continued(tmp_path, gmix, seed=10, law="gauss")
    bad = json.loads(json.dumps(c["stored"]))
    bad["lags"]["e"] = bad["lags"]["e"][:1]
    with pytest.raises(ValueError, match="start state"):
        O.gauge_stream(c["g"], c["origin"], c["origin"] + 86400.0, 0, None, 1.0, O.gauge_mix_of(gmix, GID), bad)
