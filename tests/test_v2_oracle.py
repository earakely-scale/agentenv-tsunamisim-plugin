"""V2 Tier-1 oracle: the vectorised magnitude-stream density equals magstream.logpdf, the station likelihood equals
realday.ar_loglik, the tables reproduce V1's zone-minute cost exactly, and the result file round-trips."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_core import scoring
from tsunamisim_v2 import catalogue as C
from tsunamisim_v2 import magstream as MS
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import prior
from tsunamisim_v2 import realday as R

ROOT = Path(__file__).resolve().parents[1]
MS_PARAMS = json.loads((ROOT / "data" / "v2" / "magstream" / "params.json").read_text())
ORIGIN = 1_700_000_040.0          # minute-aligned
assert ORIGIN % 60 == 0
ZONE_IDS = ["ZA", "ZB", "ZC", "ZD"]


def zones():
    rng = np.random.default_rng(5)
    return [{"zone_id": z, "M_de": [float(x) for x in rng.uniform(0.01, 20, 3)],
             "A_de_per_hour": [float(x) for x in rng.uniform(0.001, 0.1, 3)]} for z in ZONE_IDS]


def toy_catalogue(n=12, seed=0, n_src=6, n_gauge=2) -> O.Catalogue:
    """Hand-made outcomes: T_z on the minute lattice; some rows unobserved, censored, never-ending or below every
    threshold."""
    rng = np.random.default_rng(seed)
    Z = len(ZONE_IDS)
    Y1 = rng.choice([0.05, 0.4, 0.9, 1.5, 3.4], size=(n, Z))
    Y = np.stack([Y1, Y1 * rng.uniform(0.8, 1.3, (n, Z)), Y1 * rng.uniform(0.8, 1.3, (n, Z))], axis=-1)
    Y[:, :, 2] = Y[:, :, 1]
    T_z = 60.0 * rng.integers(5, 300, size=(n, Z))
    T_end = np.full((n, Z, 3), np.nan)
    for k in range(3):
        hit = Y[:, :, k] >= scoring.THETA[k]
        dur = 60.0 * rng.integers(0, 400, size=(n, Z)) + rng.choice([0.0, 17.0], size=(n, Z))
        T_end[:, :, k] = np.where(hit, T_z + dur, np.nan)
    T_end[0, 0, 0] = np.nan if Y[0, 0, 0] < 0.3 else T_end[0, 0, 0]
    T_end[1, 1, :] = np.where(Y[1, 1] >= scoring.THETA, np.nan, T_end[1, 1, :])   # reached, never ends (horizon)
    observed = rng.uniform(size=(n, Z)) > 0.15
    censored = observed & (rng.uniform(size=(n, Z)) > 0.8)
    nnz = rng.integers(1, n_src + 1, size=n)
    units, slips, ptr = [], [], [0]
    for i in range(n):
        u = np.sort(rng.choice(n_src, size=nnz[i], replace=False))
        units.append(u)
        slips.append(rng.uniform(0.5, 8.0, u.size))
        ptr.append(ptr[-1] + u.size)
    return O.Catalogue(tag="toy", index=np.arange(n), mw=rng.uniform(7.5, 9.2, n),
                       hypo=np.column_stack([rng.uniform(42, 55, n), rng.uniform(145, 165, n), rng.uniform(10, 40, n)]),
                       centroid=np.column_stack([rng.uniform(42, 55, n), rng.uniform(145, 165, n),
                                                 rng.uniform(10, 40, n)]),
                       mech=np.column_stack([rng.uniform(190, 240, n), rng.uniform(10, 25, n), rng.uniform(80, 100, n)]),
                       indptr=np.asarray(ptr), units=np.concatenate(units), slip=np.concatenate(slips), n_src=n_src,
                       zone_ids=list(ZONE_IDS), observed=observed, Y=Y, T_z=T_z, T_end=T_end,
                       gauge_ids=[f"g{j}" for j in range(n_gauge)], eps=rng.normal(0, 0.38, (n, n_gauge)),
                       censored=censored)


def scen(cat, i):
    geom = {"centroid": tuple(cat.centroid[i]), "strike": cat.mech[i, 0], "dip": cat.mech[i, 1], "rake": cat.mech[i, 2]}
    return O.magstream_scenario(cat.mw[i], cat.hypo[i], geom, ORIGIN)


# ---------------------------------------------------------------- magnitude stream

@pytest.mark.parametrize("seed", [3, 11, 29])
def test_comcat_loglik_equals_magstream_logpdf(seed):
    cat = toy_catalogue(n=8, seed=seed)
    rows = MS.sample(scen(cat, seed % cat.n), MS_PARAMS, seed)
    assert rows
    times = ORIGIN + 60.0 * np.array([1, 3, 5, 9, 14, 20, 33, 47, 61, 95, 180, 400, 1200, 1439])
    got = O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, times)
    for i in range(cat.n):
        sc = scen(cat, i)
        for j, t in enumerate(times):
            want = MS.logpdf(rows, sc, MS_PARAMS, float(t))
            assert got[i, j] == pytest.approx(want, rel=1e-10, abs=1e-8), (i, j)


# ---------------------------------------------------------------- the final-solution layer (decision 15)

LAYER = {"sd_horizontal_km": 15.0, "sd_depth_km": 8.0, "sd_strike": 7.0, "sd_dip": 4.0, "sd_rake": 9.0, "sd_mw": 0.08}
ZERO = dict.fromkeys(MS.FINAL_KEYS, 0.0)
LAYER_TIMES = ORIGIN + 60.0 * np.array([4, 15, 31, 90, 600, 1439])


def _layer_rows(seed=7):
    """A stream drawn around a moved final solution, with moment tensors in it."""
    cat = toy_catalogue(n=8, seed=seed)
    f, _ = MS.final_solution(scen(cat, 2), LAYER, np.random.default_rng(seed))
    for s in range(seed, seed + 200):
        rows = MS.sample(f, MS_PARAMS, s)
        if sum(r["product"] == "moment-tensor" for r in rows) >= 2:
            return cat, rows
    raise AssertionError("no stream with moment tensors")


def _fake(cat, i, k, **cols):
    """k copies of catalogue row i (only what the ComCat likelihood reads), with some columns replaced."""
    from types import SimpleNamespace

    d = {"mw": np.full(k, cat.mw[i]), "hypo": np.tile(cat.hypo[i], (k, 1)),
         "centroid": np.tile(cat.centroid[i], (k, 1)), "mech": np.tile(cat.mech[i], (k, 1))}
    d.update(cols)
    return SimpleNamespace(n=k, **d)


def _log_trapz(ll, logw, h):
    a = ll + logw[:, None]
    m = a.max(axis=0)
    return m + np.log(np.trapezoid(np.exp(a - m), dx=h, axis=0))


def _norm_logw(x, s):
    return -0.5 * (x / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))


def test_final_solution_draw():
    cat = toy_catalogue(n=4, seed=1)
    sc = scen(cat, 0)
    assert MS.final_solution(sc, None, np.random.default_rng(0)) == (sc, {})
    assert MS.final_solution(sc, ZERO, np.random.default_rng(0)) == (sc, {})
    f1, d1 = MS.final_solution(sc, LAYER, np.random.default_rng(3))
    f2, d2 = MS.final_solution(sc, LAYER, np.random.default_rng(3))
    assert f1 == f2 and d1 == d2
    assert (f1.lat, f1.lon, f1.depth_km) == (sc.lat, sc.lon, sc.depth_km)        # the hypocentre stays
    assert f1.mw == pytest.approx(sc.mw + d1["dmw"])
    assert f1.centroid[2] == pytest.approx(sc.centroid[2] + d1["dz_km"])
    dn, de = MS.offsets_km(sc.centroid[0], sc.centroid[1], f1.centroid[0], f1.centroid[1])
    assert (dn, de) == (pytest.approx(d1["dn_km"], abs=1e-6), pytest.approx(d1["de_km"], abs=0.01))
    z = np.array([[v for v in MS.final_solution(sc, LAYER, np.random.default_rng(s))[1].values()]
                  for s in range(4000)])
    want = [LAYER["sd_horizontal_km"], LAYER["sd_horizontal_km"], LAYER["sd_depth_km"], LAYER["sd_strike"],
            LAYER["sd_dip"], LAYER["sd_rake"], LAYER["sd_mw"]]
    assert np.allclose(z.std(axis=0), want, rtol=0.05)
    assert np.allclose(z.mean(axis=0), 0.0, atol=0.1 * np.array(want))


def test_layer_with_zero_spreads_is_the_plain_density():
    cat, rows = _layer_rows()
    tiny = dict(ZERO, sd_horizontal_km=1e-9, sd_depth_km=1e-9, sd_strike=1e-9, sd_dip=1e-9, sd_rake=1e-9)
    got = O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES, layer=tiny)
    want = O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES)
    assert np.allclose(got, want, rtol=1e-10, atol=1e-7)


@pytest.mark.parametrize("key", ["sd_mw", "sd_depth_km", "sd_strike", "sd_dip", "sd_rake"])
def test_layer_marginal_matches_quadrature_1d(key):
    """One component of the layer at a time: the oracle's marginal against a fine trapezoid over F's coordinate,
    each grid point scored by the plain (layer-off) density."""
    cat, rows = _layer_rows()
    lay = dict(ZERO, **{key: LAYER[key]})
    got = O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES, layer=lay)
    s = LAYER[key]
    for i in (2, 5):
        if key == "sd_mw":
            h = s / 400
            x = np.arange(-8 * s, 8 * s + h / 2, h)
            fake = _fake(cat, i, x.size, mw=cat.mw[i] + x)
        else:
            # the likelihood in this coordinate is a narrow peak: integrate over a fine grid around it
            col = {"sd_depth_km": ("centroid", 2), "sd_strike": ("mech", 0), "sd_dip": ("mech", 1),
                   "sd_rake": ("mech", 2)}[key]
            h = s / 2000
            x = np.arange(-8 * s, 8 * s + h / 2, h)
            arr = np.tile(getattr(cat, col[0])[i], (x.size, 1))
            arr[:, col[1]] += x
            fake = _fake(cat, i, x.size, **{col[0]: arr})
        ll = O.comcat_loglik(rows, fake, MS_PARAMS, ORIGIN, LAYER_TIMES)
        want = _log_trapz(ll, _norm_logw(x, s), h)
        assert np.allclose(got[i], want, atol=2e-3), (key, i, got[i] - want)


def test_layer_marginal_matches_quadrature_horizontal():
    """The horizontal centroid shift (2-D): F's centroid moved by (dn, de) km, as the generator moves it."""
    cat, rows = _layer_rows()
    lay = dict(ZERO, sd_horizontal_km=LAYER["sd_horizontal_km"])
    got = O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES, layer=lay)
    s = LAYER["sd_horizontal_km"]
    i = 2
    # a trapezoid sum is spectrally accurate on these Gaussian peaks once the step is below their width (>= 0.4 km)
    h = 0.4
    g = np.arange(-8 * s, 8 * s + h / 2, h)
    dn, de = np.meshgrid(g, g, indexing="ij")
    dn, de = dn.ravel(), de.ravel()
    lat0, lon0 = cat.centroid[i, 0], cat.centroid[i, 1]
    lat = lat0 + np.degrees(dn / 6371.0)                  # magstream.move_km, vectorised
    lon = lon0 + np.degrees(de / (6371.0 * np.cos(np.radians(0.5 * (lat + lat0)))))
    cen = np.column_stack([lat, lon, np.full(dn.size, cat.centroid[i, 2])])
    ll = O.comcat_loglik(rows, _fake(cat, i, dn.size, centroid=cen), MS_PARAMS, ORIGIN, LAYER_TIMES)
    a = ll + (_norm_logw(dn, s) + _norm_logw(de, s))[:, None]
    m = a.max(axis=0)
    want = m + np.log(np.exp(a - m).sum(axis=0) * h * h)
    assert np.allclose(got[i], want, atol=5e-3), got[i] - want


def test_layer_components_add():
    """The components are independent, so the marginal with every component on is the sum of the one-component
    gains (each checked against quadrature above)."""
    cat, rows = _layer_rows()
    none = O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES)
    full = O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES, layer=LAYER)
    gain = np.zeros_like(none)
    for k in ("sd_mw", "sd_depth_km", "sd_strike", "sd_dip", "sd_rake"):
        gain += O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES, layer=dict(ZERO, **{k: LAYER[k]})) - none
    h2 = dict(ZERO, sd_horizontal_km=LAYER["sd_horizontal_km"])
    gain += O.comcat_loglik(rows, cat, MS_PARAMS, ORIGIN, LAYER_TIMES, layer=h2) - none
    assert np.allclose(full, none + gain, atol=1e-8)


def test_visible_rows_drops_what_the_session_hides():
    rows = [{"source": "us"}, {"source": "pt"}, {"source": "us", "withheld": True}, {"source": "at",
                                                                                      "release_suspect": True}]
    assert O.visible_rows(rows) == [{"source": "us"}]


# ---------------------------------------------------------------- station likelihood

N_T = 36 * 60 + 1


class ToyStore:
    def __init__(self, n_src, seed=0):
        rng = np.random.default_rng(seed)
        t = 60.0 * np.arange(N_T)
        base = np.where(t > 1200, np.sin(2 * np.pi * (t - 1200) / 1500.0) * np.exp(-(t - 1200) / 20000.0), 0.0)
        self.t_s = t
        self.G = {"gauge": (rng.uniform(0.0, 0.05, (n_src, 2, 1)) * np.roll(base, 3)[None, None, :]).astype(np.float32),
                  "dart": (rng.uniform(0.0, 0.01, (n_src, 1, 1)) * base[None, None, :]
                           + rng.uniform(-0.2, 0.2, (n_src, 1, 1))).astype(np.float32)}
        self.ids = {"gauge": ["g0", "g1"], "dart": ["21401"]}


def test_station_increments_equal_ar_loglik_differences():
    cat = toy_catalogue(n=9, seed=4)
    store = ToyStore(cat.n_src)
    rng = np.random.default_rng(1)
    model = {"p": 2, "phi": [0.6, -0.2], "sigma": 0.01, "mean": 0.002}
    true_i = 3
    S = cat.slip_matrix().toarray()
    streams = []
    # a gauge at 60 s with latency 240 s and gaps
    tg = ORIGIN - 2 * 60.0 + 60.0 * np.arange(500)
    ug = O.unit_series(store, "gauge", 1, tg, ORIGIN, False)
    sig = 1.3 * math.exp(cat.eps[true_i, 1]) * (S[true_i] @ ug)
    eg = sig + R.simulate_ar(tg.size, model, rng) + model["mean"]
    eg[[40, 41, 200]] = np.nan
    streams.append(O.Stream(sid="gauge:g1", kind="gauge", rkind="gauge", row=1, t=tg, e=eg, release=tg + 240.0,
                            model=model, scale_col=1, f_g=1.3))
    # a DART at 60 s, uplift removed, released in two batches
    td = ORIGIN - 2 * 60.0 + 60.0 * np.arange(300)
    ud = O.unit_series(store, "dart", 0, td, ORIGIN, True)
    ed = S[true_i] @ ud + R.simulate_ar(td.size, model, rng) + model["mean"]
    rel = np.where(td < ORIGIN + 3000, ORIGIN + 3100.0, td + 180.0)
    streams.append(O.Stream(sid="dart1:21401", kind="dart1", rkind="dart", row=0, t=td, e=ed, release=rel,
                            model=model, uplift=True))
    grid = scoring.minute_grid(ORIGIN + 180.0, ORIGIN + 86400.0)
    D, info = O.station_loglik_increments(cat, store, streams, ORIGIN, grid, chunk=4)
    LL = np.cumsum(D, axis=1)
    assert all(x["n_active"] > 0 for x in info)
    for j in (0, 30, 60, 120, 400, 1000, grid.size - 1):
        t = grid[j]
        direct = np.zeros(cat.n)
        for i in range(cat.n):
            for st, u, scale in ((streams[0], ug, 1.3 * math.exp(cat.eps[i, 1])), (streams[1], ud, 1.0)):
                x = st.e - scale * (S[i] @ u)
                x = np.where(st.release <= t, x, np.nan)
                direct[i] += R.ar_loglik(x, model)
        assert np.allclose(LL[:, j] - LL[0, j], direct - direct[0], rtol=1e-9, atol=1e-6), j


def test_station_increments_chunking_is_exact():
    cat = toy_catalogue(n=9, seed=4)
    store = ToyStore(cat.n_src)
    model = {"p": 2, "phi": [0.5, 0.1], "sigma": 0.02, "mean": 0.0}
    tg = ORIGIN - 120.0 + 60.0 * np.arange(400)
    e = np.random.default_rng(0).normal(0, 0.02, tg.size)
    st = O.Stream(sid="gauge:g0", kind="gauge", rkind="gauge", row=0, t=tg, e=e, release=tg + 60.0, model=model,
                  scale_col=0, f_g=0.8)
    grid = scoring.minute_grid(ORIGIN + 180.0, ORIGIN + 7200.0)
    a, _ = O.station_loglik_increments(cat, store, [st], ORIGIN, grid, chunk=2)
    b, _ = O.station_loglik_increments(cat, store, [st], ORIGIN, grid, chunk=1000)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------- tables against V1's scorer

def truth_of(cat, i):
    return O.catalogue_truth(cat, i, ORIGIN, "ev")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tables_reproduce_zone_minute_cost_exactly(seed):
    cat = toy_catalogue(n=10, seed=seed)
    zs = zones()
    horizon = ORIGIN + 86400.0
    grid = scoring.minute_grid(ORIGIN + 180.0, horizon)
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.full(cat.n, 0.4), size=grid.size).T     # [n, T], a different posterior every minute
    tb = O.tables(cat, W, grid - ORIGIN, horizon - ORIGIN)
    ec = O.expected_cost(tb, O.Weights.from_zones(zs, ZONE_IDS))
    want = np.zeros_like(ec)
    for i in range(cat.n):
        want += W[i][None, None, :] * scoring.zone_minute_cost(ZONE_IDS, truth_of(cat, i), grid, zs, horizon)
    assert np.allclose(ec, want, rtol=1e-10, atol=1e-13)
    # p is the posterior probability that the threshold is scored and reached
    ta = [scoring.truth_arrays(ZONE_IDS, truth_of(cat, i), horizon) for i in range(cat.n)]
    hit = np.array([a["scored"] & a["reached"] for a in ta], float)   # [n, Z, 3]
    assert np.allclose(tb["p"], np.einsum("nzk,nt->zkt", hit, W))


def test_point_mass_posterior_is_the_clairvoyant():
    cat = toy_catalogue(n=6, seed=7)
    zs = zones()
    horizon = ORIGIN + 86400.0
    grid = scoring.minute_grid(ORIGIN + 180.0, horizon)
    for i in range(cat.n):
        W = np.zeros((cat.n, grid.size))
        W[i] = 1.0
        ec = O.expected_cost(O.tables(cat, W, grid - ORIGIN, horizon - ORIGIN), O.Weights.from_zones(zs, ZONE_IDS))
        lv = O.bayes_levels(ec)
        tr = truth_of(cat, i)
        assert np.array_equal(lv, scoring.clairvoyant_levels(ZONE_IDS, tr, grid, zs, horizon))
        # its realised cost is the least any level matrix can have for this truth
        best = scoring.zone_minute_cost(ZONE_IDS, tr, grid, zs, horizon).min(axis=1).sum()
        assert scoring.score_levels(ZONE_IDS, tr, grid, lv, zs, horizon)["C"] == pytest.approx(best, abs=1e-8)


def test_reweighting_changes_only_the_weights():
    cat = toy_catalogue(n=6, seed=8)
    zs = zones()
    horizon = ORIGIN + 86400.0
    grid = scoring.minute_grid(ORIGIN + 180.0, horizon)
    W = np.random.default_rng(0).dirichlet(np.ones(cat.n), size=grid.size).T
    tb = O.tables(cat, W, grid - ORIGIN, horizon - ORIGIN)
    w = O.Weights.from_zones(zs, ZONE_IDS)
    w2 = O.Weights(M=2.0 * w.M, A=0.5 * w.A, beta=0.3)
    want = sum(W[i][None, None, :] * scoring.zone_minute_cost(ZONE_IDS, truth_of(cat, i), grid,
                                                              [{**z, "M_de": [2 * x for x in z["M_de"]],
                                                                "A_de_per_hour": [0.5 * x for x in z["A_de_per_hour"]]}
                                                               for z in zs], horizon, beta=0.3)
               for i in range(cat.n))
    assert np.allclose(O.expected_cost(tb, w2), want, rtol=1e-10, atol=1e-13)


def test_tables_refuse_off_lattice_arrivals():
    cat = toy_catalogue(n=4, seed=1)
    cat.T_z[:, :] += 30.0
    cat.Y[:, :, :] = 5.0
    cat.T_end[:, :, :] = cat.T_z[:, :, None] + 600.0
    grid = scoring.minute_grid(ORIGIN + 180.0, ORIGIN + 3600.0)
    with pytest.raises(ValueError, match="lattice"):
        O.tables(cat, np.full((4, grid.size), 0.25), grid - ORIGIN, 3600.0)


def test_importance_sampling_error_of_p():
    cat = toy_catalogue(n=10, seed=2)
    grid = scoring.minute_grid(ORIGIN + 180.0, ORIGIN + 600.0)
    W = np.full((cat.n, grid.size), 1.0 / cat.n)
    tb = O.tables(cat, W, grid - ORIGIN, 600.0)
    assert np.allclose(tb["ess"], cat.n)
    p = tb["p"]
    assert np.allclose(tb["p_se"], np.sqrt(p * (1 - p) / cat.n))


# ---------------------------------------------------------------- posterior, result file, reliability

def test_posterior_is_stable_for_large_log_likelihoods():
    LL = np.array([[-1e6, 0.0], [-1e6 + 2.0, -800.0]])
    W = O.posterior(LL)
    assert np.allclose(W.sum(axis=0), 1.0)
    assert W[1, 0] == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert W[0, 1] == pytest.approx(1.0)


def test_result_roundtrip_is_byte_deterministic(tmp_path):
    cat = toy_catalogue(n=5, seed=3)
    grid = scoring.minute_grid(ORIGIN + 180.0, ORIGIN + 3600.0)
    tb = O.tables(cat, np.full((5, grid.size), 0.2), grid - ORIGIN, 3600.0)
    res = O.OracleResult(tables={**{k: tb[k].astype(np.float32) for k in (*O.TABLE_KEYS, "p_se")}, "ess": tb["ess"]},
                         t_grid=grid, origin=ORIGIN, horizon=ORIGIN + 3600.0, zone_ids=list(ZONE_IDS),
                         meta={"x": np.int64(3), "catalogue_digest": cat.digest()})
    a = O.write_result(tmp_path / "a.npz", res)
    b = O.write_result(tmp_path / "b.npz", res)
    assert a.read_bytes() == b.read_bytes()
    back = O.read_result(a)
    assert back.zone_ids == ZONE_IDS and back.meta["x"] == 3 and back.origin == ORIGIN
    for k in O.TABLE_KEYS:
        assert np.array_equal(back.tables[k], res.tables[k])


def test_reliability_hand_case():
    p = np.r_[np.full(300, 0.05), np.full(300, 0.55)]
    y = np.r_[np.zeros(285), np.ones(15), np.zeros(130), np.ones(170)]
    r = O.reliability(p, y)
    b0, b5 = r["bins"][0], r["bins"][5]
    assert (b0["n"], b0["freq"], b0["gap"]) == (300, 0.05, 0.0)
    assert b5["freq"] == pytest.approx(170 / 300, abs=1e-5) and b5["within_tol"]
    assert r["pass"]
    y2 = y.copy()
    y2[:30] = 1.0      # bin 0 now 0.15 observed against 0.05
    assert not O.reliability(p, y2)["pass"]
    assert O.reliability(p[:100], y2[:100])["pass"]      # too few pairs to judge


def test_sbc_pairs_pick_the_check_minutes():
    cat = toy_catalogue(n=3, seed=0)
    grid = scoring.minute_grid(ORIGIN + 180.0, ORIGIN + 86400.0)
    W = np.zeros((3, grid.size))
    W[1] = 1.0
    tb = O.tables(cat, W, grid - ORIGIN, 86400.0)
    res = O.OracleResult(tables=tb, t_grid=grid, origin=ORIGIN, horizon=ORIGIN + 86400.0, zone_ids=list(ZONE_IDS),
                         meta={})
    hits = O.truth_hits(truth_of(cat, 1), ZONE_IDS, ORIGIN + 86400.0)
    p, y = O.sbc_pairs(res, hits)
    assert p.size == len(ZONE_IDS) * 3 * len(O.SBC_CHECK_MIN)
    assert np.array_equal(p, y)       # a point mass on the truth is perfectly reliable


# ---------------------------------------------------------------- catalogue plumbing

def test_site_eps_stream_extends_without_changing_the_zone_gauges():
    params = prior.load_params("kuril_kamchatka")
    a = C.site_eps(params, 20261219, 17, 46)
    b = C.site_eps(params, 20261219, 17, 62)
    assert np.array_equal(a, b[:46])


def test_catalogue_from_physics_arrays(tmp_path):
    from tsunamisim_v2 import faults

    basis = faults.load_basis("kuril_kamchatka")
    pr = prior.Prior(prior.load_params("kuril_kamchatka"), basis)
    sc = C.draw_scenarios(pr, 5, 0, 4)
    n, Z = 4, len(ZONE_IDS)
    out = {"H2": np.full((n, Z), 0.5, np.float32), "Z": np.full((n, Z), 1.2, np.float32),
           "T_z": np.full((n, Z), 600.0, np.float32), "T_end": np.full((n, Z, 3), 1200.0, np.float32),
           "observed": np.ones((n, Z), bool), "censored": np.zeros((n, Z), bool)}
    cat = O.catalogue_from_arrays("t", sc, out, basis, ZONE_IDS, ["g"], np.zeros((n, 1)))
    assert cat.n == 4 and cat.Y.shape == (4, Z, 3) and np.all(cat.Y[:, :, 2] == cat.Y[:, :, 1])
    for i in range(n):
        u, s = cat.scenario_slip(i)
        g = O.source_geometry(basis, u, s)
        assert tuple(cat.centroid[i]) == g["centroid"]
        assert 0.0 <= g["strike"] < 360.0 and 0.0 < g["dip"] < 90.0
    sub = cat.subset([2, 0])
    assert sub.n == 2 and np.array_equal(sub.scenario_slip(0)[0], cat.scenario_slip(2)[0])
    assert sub.digest() != cat.digest() and cat.digest() == cat.subset(range(4)).digest()
