"""V2 kinematic rupture timing: time-shifted superposition of unit Green's functions (off by default)."""

import math

import numpy as np
import pytest

from tsunamisim_v2 import faults, greens, hindcast, kinematic, prior

DT = 60.0


@pytest.fixture(scope="module")
def basis():
    return faults.load_basis("kuril_kamchatka")


def _store(tmp_path, n_src=6, n_rec=3, n_t=200, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n_src, n_rec, n_t)).astype(np.float32)
    path = tmp_path / "g.npz"
    hindcast._write_npz(path, {"t_s": np.arange(n_t) * DT, "G_dart": G,
                               "ids_dart": np.array([f"dart:{i}" for i in range(n_rec)])})
    return greens.GreensStore(path, kinds=("dart",)), G


def _scenario(basis, units, slip, hypo_unit):
    u = basis.sources[hypo_unit]
    return {"units": units, "slip_m": slip, "hypo_unit": hypo_unit, "hypo_lat": u.lat, "hypo_lon": u.lon,
            "hypo_depth_km": u.depth_km}


def test_infinite_rupture_speed_is_the_instantaneous_source_exactly(tmp_path, basis):
    store, _ = _store(tmp_path)
    sc = _scenario(basis, [0, 1, 4, 5], [1.5, 0.25, 3.0, 0.7], 4)
    inst = store.series_sparse(sc["units"], sc["slip_m"], "dart")
    for kin in (None, kinematic.INSTANTANEOUS, kinematic.Kinematics(math.inf, math.inf, 0.0, 10.0)):
        assert np.array_equal(kinematic.station_series(store, basis, sc, "dart", None, kin), inst)
    G = store.G["dart"][sc["units"]]
    assert np.array_equal(kinematic.shifted_superposition(G, np.array(sc["slip_m"]), np.zeros(4), 0.0, DT), inst)


def test_a_shifted_unit_is_exactly_the_shifted_greens_function(tmp_path):
    _, G = _store(tmp_path, n_src=1)
    for m in (0, 1, 7, 33):
        x = kinematic.shifted_superposition(G, np.array([2.0]), np.array([m * DT]), 0.0, DT)
        want = np.zeros_like(x)
        want[:, m:] = 2.0 * G[0][:, :G.shape[-1] - m].astype(np.float64)
        assert np.array_equal(x, want)
    # a fractional delay is the linear interpolant
    x = kinematic.shifted_superposition(G, np.array([1.0]), np.array([2.25 * DT]), 0.0, DT)
    g = G[0].astype(np.float64)
    assert np.allclose(x[:, 3:], 0.75 * g[:, 1:-2] + 0.25 * g[:, :-3], atol=1e-12, rtol=0)


def test_lag_weights_delay_and_boxcar():
    for onset, rise in ((0.0, 0.0), (90.0, 0.0), (130.0, 15.0), (0.0, 200.0), (47.0, 61.0)):
        j, w = kinematic.lag_weights(onset, rise, DT)
        assert abs(w.sum() - 1.0) < 1e-12 and (w > 0).all()
        # the interpolant preserves straight lines, so the kernel's mean lag is the boxcar's mean delay
        assert abs(float(np.dot(j, w)) - (onset + rise / 2) / DT) < 1e-12


def test_onsets_follow_the_rupture_front(basis):
    kin = kinematic.Kinematics(2.0, 1.2, 0.0, 15.0)
    r = basis.n_rows
    deep = [r * c + 4 for c in range(40, 46)]          # row 4: deeper than 15 km all along
    t = kinematic.unit_onsets_s(basis, _scenario(basis, deep, [1.0] * 6, deep[0]), kin)
    assert t[0] < 1e-6 and np.all(np.diff(t) > 0)
    d = basis.sources[deep[1]].along_km - basis.sources[deep[0]].along_km
    assert abs(t[1] - abs(d) / 2.0) < 0.05 * abs(d) / 2.0
    # the shallow row ruptures more slowly than a deep one the same distance away
    s0, s1 = r * 40, r * 41                          # row 0 (centres above 15 km)
    assert basis.sources[s0].depth_km < 15 and basis.sources[deep[0]].depth_km > 15
    ts = kinematic.unit_onsets_s(basis, _scenario(basis, [s0, s1], [1.0, 1.0], s0), kin)
    ds = abs(basis.sources[s1].along_km - basis.sources[s0].along_km)
    assert abs(ts[1] - ds / 1.2) < 0.05 * ds / 1.2


def test_station_series_matches_the_array_form(tmp_path, basis):
    store, _ = _store(tmp_path, n_src=basis.n, n_rec=2, n_t=120, seed=3)
    units = [basis.index(rw, c) for c in range(30, 36) for rw in range(2, 5)]
    rng = np.random.default_rng(1)
    sc = _scenario(basis, units, list(rng.uniform(0.5, 4.0, len(units))), units[4])
    kin = kinematic.Kinematics(1.8, 1.1, 25.0, 15.0)
    x = kinematic.station_series(store, basis, sc, "dart", [0, 1], kin)
    on = kinematic.unit_onsets_s(basis, sc, kin)
    y = kinematic.shifted_superposition(store.G["dart"][units], np.array(sc["slip_m"]), on, 25.0, DT)
    assert np.allclose(x, y, atol=1e-12, rtol=0)
    # the kernels have unit area: with series that end in zeros, the time sum is the instantaneous source's
    inst = store.series_sparse(units, sc["slip_m"], "dart")
    late = math.ceil((on.max() + 25.0) / DT) + 2
    Gz = store.G["dart"][units].astype(np.float64)
    Gz[..., -late:] = 0.0
    z = kinematic.shifted_superposition(Gz, np.array(sc["slip_m"]), on, 25.0, DT)
    assert np.allclose(z.sum(axis=-1), np.tensordot(np.array(sc["slip_m"]), Gz, axes=(0, 0)).sum(axis=-1),
                       atol=1e-9, rtol=0)
    assert not np.allclose(x, inst)


def test_draws_are_off_by_default_and_reproducible():
    base = prior.load_params("kuril_kamchatka")
    var = prior.load_params("kuril_kamchatka_kinematic")
    assert "kinematic" not in base and kinematic.draw(base, 1, 2, 1e22) is None
    assert {k: v for k, v in var.items() if k not in ("kinematic", "prior_version", "notes")} == \
        {k: v for k, v in base.items() if k not in ("prior_version", "notes")}
    m0 = prior.mw_to_m0(8.6)
    a = kinematic.draw(var, 20261219, 17, m0)
    assert a == kinematic.draw(var, 20261219, 17, m0) and a != kinematic.draw(var, 20261219, 18, m0)
    ks = [kinematic.draw(var, 5, i, m0) for i in range(400)]
    v = np.array([k.v_r_km_s for k in ks])
    assert 1.5 <= v.min() and v.max() <= 2.5 and all(k.v_shallow_km_s <= k.v_r_km_s for k in ks)
    med = np.median([k.rise_s for k in ks])
    assert abs(med / kinematic.rise_time_s(m0, 2.03e-9) - 1.0) < 0.1
    # Somerville et al. (1999): about 15 s at Mw 9
    assert 14 < kinematic.rise_time_s(prior.mw_to_m0(9.0), 2.03e-9) < 16


def test_dynamic_series_and_sub_store_rows(tmp_path, basis):
    """``dynamic`` removes each unit's offset before the shift; ``unit_rows`` reads a sub-store that holds the
    scenario's units under other row numbers, with the onsets still from the basis indices."""
    n = len(basis.sources)
    store, G = _store(tmp_path, n_src=n, n_rec=2, n_t=120, seed=3)
    pr = prior.Prior(prior.load_params("kuril_kamchatka"), basis)
    var = prior.load_params("kuril_kamchatka_kinematic")
    sc = next(s for s in (pr.scenario(4242, i) for i in range(50)) if len(s.units) >= 4)
    kin = kinematic.draw(var, 4242, 0, sc.m0_nm)
    inst = kinematic.station_series(store, basis, sc, "dart")
    assert np.array_equal(kinematic.station_series(store, basis, sc, "dart", dynamic=True), inst - inst[:, :1])
    dyn = kinematic.station_series(store, basis, sc, "dart", None, kin, dynamic=True)
    Gu = G[list(sc.units)].astype(np.float64)
    want = kinematic.shifted_superposition(Gu - Gu[..., :1], np.array(sc.slip_m), kinematic.unit_onsets_s(basis, sc, kin),
                                           kin.rise_s, DT)
    assert np.allclose(dyn, want, atol=1e-9, rtol=0) and np.all(dyn[:, 0] == 0.0)
    # a sub-store: the scenario's units at rows 0..k-1 in reverse order, plus a filler unit
    sub_units = [*reversed([int(u) for u in sc.units]), min(set(range(n)) - {int(u) for u in sc.units})]
    path = tmp_path / "sub.npz"
    hindcast._write_npz(path, {"t_s": np.arange(120) * DT, "G_dart": G[sub_units], "units": np.array(sub_units),
                               "ids_dart": np.array(["dart:0", "dart:1"])})
    sub = greens.GreensStore(path, kinds=("dart",))
    rows = {u: j for j, u in enumerate(sub_units)}
    for k in (None, kin):
        for d in (False, True):
            a = kinematic.station_series(store, basis, sc, "dart", None, k, dynamic=d)
            b = kinematic.station_series(sub, basis, sc, "dart", None, k, dynamic=d, unit_rows=rows)
            assert np.array_equal(a, b)


def test_generator_times_the_truth_only_from_a_variant(tmp_path, basis):
    """The season generator draws a rupture timing only when its prior params switch it on; the source, site terms
    and everything else are the default's, and its station signals go through kinematic.station_series."""
    from types import SimpleNamespace

    from fixtures import v2_season_toy as T

    gen = T.load_script("v2_generate_season")
    pr = prior.Prior(prior.load_params("kuril_kamchatka"), basis)
    cfg = SimpleNamespace(mode="continuous", season="t", seed=777)
    ph0 = SimpleNamespace(prior=pr, basis=basis, unit_rows=None, params=prior.load_params("kuril_kamchatka"),
                          cat=SimpleNamespace(gauge_ids=["a", "b"]))
    ph1 = SimpleNamespace(**{**vars(ph0), "params": prior.load_params("kuril_kamchatka_kinematic")})
    n = len(basis.sources)
    store, _ = _store(tmp_path, n_src=n, n_rec=2, n_t=120, seed=5)
    ph0.store = ph1.store = store
    for i in range(4):
        a, b = gen.scenario_of(cfg, ph0, i, 0), gen.scenario_of(cfg, ph1, i, 0)
        assert "kin" not in a and isinstance(b["kin"], kinematic.Kinematics)
        assert all(np.array_equal(a[k], b[k]) for k in ("units", "slip", "eps")) and a["hypo"] == b["hypo"]
        assert np.array_equal(b["kin_scenario"]["units"], b["units"])           # a full store: rows = basis indices
        assert b["kin"] == kinematic.draw(ph1.params, b["prior_seed"], i, pr.scenario(b["prior_seed"], i).m0_nm)
        x0 = gen.station_series(ph0, a, "dart", [0, 1])
        assert np.array_equal(x0, store.series_sparse(a["units"], a["slip"], "dart", [0, 1]))
        x1 = gen.station_series(ph1, b, "dart", [0, 1])
        assert np.array_equal(x1, kinematic.station_series(store, basis, b["kin_scenario"], "dart", [0, 1], b["kin"]))
