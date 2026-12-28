"""V3 towns (docs/v3/towns.md): G6's lethality points, monotonicity, the town grid, people per cell and D0."""
import math

import numpy as np
import pytest

from tsunamisim_v3 import geo, towns


def test_g6_jonkman_exact_at_listed_points():
    assert len(towns.G6_POINTS) == 12
    h, v, w = (np.array(c) for c in zip(*towns.G6_POINTS))
    got = towns.jonkman(h, v, w)
    for p, g, e in zip(towns.G6_POINTS, got, towns.G6_EXPECTED):
        assert abs(g - e) <= 1e-12, (p, g, e)
    # every branch is exercised
    assert set(towns.jonkman_branch(h, v, w).tolist()) == {0, 1, 2, 3}


def test_g6_values_from_the_paper():
    # rapid-rise branch: 50 % at h = exp(1.46) = 4.306 m; remaining zone at 2 m: Phi((ln 2 - 7.6) / 2.75) = 0.0060
    assert towns.jonkman(math.exp(1.46), 0.1, 1.0) == pytest.approx(0.5, abs=1e-12)
    assert towns.jonkman(2.0, 0.1, 0.0) == pytest.approx(0.0060, abs=5e-5)
    # Koshimura 2009 at 2 m: Phi((2 - 3.92) / 1.15) = 0.0475
    assert towns.koshimura(2.0) == pytest.approx(0.0475, abs=5e-5)
    assert towns.koshimura(0.0) == 0.0


def test_g6_monotone_in_h_v_w():
    rng = np.random.default_rng(20261228)
    for _ in range(2000):
        h, v, w = rng.uniform(0, 12), rng.uniform(0, 8), rng.uniform(0, 6)
        f = towns.jonkman(h, v, w)
        for dh, dv, dw in ((0.05, 0, 0), (0, 0.05, 0), (0, 0, 0.05)):
            assert towns.jonkman(h + dh, v + dv, w + dw) >= f - 1e-15
    hs = np.linspace(0, 12, 1201)
    assert np.all(np.diff(towns.koshimura(hs)) >= 0)


def test_town_box_tiles_every_level():
    w, e, s, n = towns.town_box("hilo")
    for cell in (15.0, 3.0, 1.0):     # levels 4, 5, 6 of the bank's ladder (20' / 10 / 2 / 4 / 5 / 3)
        for lo, v in ((110.0, w), (110.0, e), (-62.0, s), (-62.0, n)):
            k = (v - lo) * 3600.0 / cell
            assert abs(k - round(k)) < 1e-6
    xc, yc = towns.cell_centres((w, e, s, n), 1.0)
    assert (xc.size, yc.size) == (450, 300)


def test_town_topo_shift_and_g1_on_a_plane():
    d = towns.ARCSEC / 3.0
    lon = 204.85 + d * (np.arange(2400) + 0.5)
    lat = 19.65 + d * (np.arange(1800) + 0.5)
    X, Y = np.meshgrid(lon, lat)
    z = 30.0 * (X - 204.95) + 50.0 * (Y - 19.74)          # a plane: bilinear and cell averages are exact
    lo, la, zt = towns.town_topo(lon, lat, z, "hilo")
    w, e, s, _ = towns.town_box("hilo")
    assert lo[0] >= w - 0.02 - d and lo[-1] <= e + 0.02 + d and la[0] >= s - 0.02 - d
    off = towns.msl_offset("hilo")
    assert off == pytest.approx(0.35052)
    st = towns.g1_stats(lon, lat, z, zt, "hilo", off)
    assert st["file_max_abs_m"] < 1e-9 and st["cells_max_abs_m"] < 1e-9 and st["pass_median_le_0.1"]


def test_allocate_blocks_conserves_people():
    xc = 204.9 + towns.ARCSEC * (np.arange(40) + 0.5)
    yc = 19.70 + towns.ARCSEC * (np.arange(30) + 0.5)
    land = np.ones((30, 40), bool)
    land[:, :10] = False                                    # sea on the west
    sq = lambda x0, y0, x1, y1: [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])]
    a = towns.ARCSEC
    blocks = [
        {"pop": 120, "rings": sq(204.9 + 12 * a, 19.70 + 2 * a, 204.9 + 20 * a, 19.70 + 8 * a), "ilat": 0, "ilon": 0},
        {"pop": 7, "rings": sq(204.9 + 1 * a, 19.70 + 1 * a, 204.9 + 4 * a, 19.70 + 4 * a),           # all sea
         "ilat": 19.70 + 2.5 * a, "ilon": 204.9 + 2.5 * a},
        {"pop": 0, "rings": sq(204.9 + 30 * a, 19.70, 204.9 + 35 * a, 19.70 + 5 * a), "ilat": 0, "ilon": 0},
    ]
    pop, how = towns.allocate_blocks(xc, yc, land, blocks, geo.points_in_rings)
    assert how == ["land_cells", "nearest_land_cell", "empty"]
    assert pop.sum() == pytest.approx(127.0, abs=1e-9)
    assert pop[2:8, 12:20].sum() == pytest.approx(120.0, abs=1e-9) and pop[2:8, 12:20].min() == pytest.approx(2.5)
    assert pop[:, :10].sum() == 0.0                         # nobody at sea
    st = towns.g5_stats(pop, blocks, 200629, 200629)
    assert st["pass_within_1pct"] and st["rel_diff"] == pytest.approx(0.0, abs=1e-12)


def test_rise_rate_and_d0():
    t = np.arange(0, 7200.1, 30.0)
    # one cell rising linearly 0 -> 3 m from 1800 s to 3600 s, then falling
    h = np.where(t < 1800, 0.0, np.where(t <= 3600, (t - 1800) / 1800 * 3.0, np.maximum(3.0 - (t - 3600) / 600, 0)))
    w = towns.rise_rate(t, h[:, None], np.array([3600.0]), np.array([3.0]))
    assert w[0] == pytest.approx(6.0)                        # 3 m in the 30 minutes before the maximum
    w2 = towns.rise_rate(t, h[:, None], np.array([1900.0]), np.array([h[np.searchsorted(t, 1890)]]))
    assert w2[0] >= 0.0
    f = towns.jonkman(np.array([3.0, 0.0]), np.array([1.0, 0.0]), np.array([6.0, 0.0]))
    assert towns.d0(np.array([100.0, 50.0]), f) == pytest.approx(100.0 * towns._phi_by_hand((math.log(3) - 1.46) / 0.28))


def test_g4_aida_and_dedupe():
    # Aida's K and kappa: obs/model = 2 and 1/2 give K = 1 and kappa = 2
    k, kappa = towns.aida([2.0, 1.0], [1.0, 2.0])
    assert abs(k - 1.0) < 1e-12 and abs(kappa - 2.0) < 1e-12
    k, kappa = towns.aida([1.5, 3.0], [1.0, 2.0])
    assert abs(k - 1.5) < 1e-12 and abs(kappa - 1.0) < 1e-12
    rows = [{"id": 1, "locationName": "A", "runupHt": 1.24, "typeMeasurementId": 5, "latitude": 19.7300, "longitude": -155.07},
            {"id": 2, "locationName": "A", "runupHt": 1.24, "typeMeasurementId": 5, "latitude": 19.7305, "longitude": -155.07},
            {"id": 3, "locationName": "A", "runupHt": 1.22, "typeMeasurementId": 5, "latitude": 19.7300, "longitude": -155.07},
            {"id": 4, "locationName": "A", "runupHt": 1.24, "typeMeasurementId": 5, "latitude": 19.7400, "longitude": -155.07}]
    obs = towns.dedupe_observations(rows)
    assert [o["ids"] for o in obs] == [[1, 2], [3], [4]]
    assert abs(obs[0]["lat"] - 19.73025) < 1e-12
    # the model height: the largest surface over wet cells within 50 m, else 150 m, else dry
    lat = np.array([19.7300, 19.7303, 19.7310])
    lon = np.array([-155.07 % 360.0])
    eta = np.array([[1.0], [2.0], [5.0]])
    wet = np.array([[True], [True], [True]])
    assert towns.model_height(19.7300, -155.07, lat, lon, eta, wet) == (2.0, 50.0)
    wet2 = np.array([[False], [False], [True]])
    assert towns.model_height(19.7300, -155.07, lat, lon, eta, wet2) == (5.0, 150.0)
    assert towns.model_height(19.7300, -155.07, lat, lon, eta, np.zeros((3, 1), bool)) == (None, None)


def test_g3_split_and_compare():
    people = np.array([[9.0, 3.0]])
    land = np.zeros((3, 6), bool)
    land[:, :3] = True                       # cell 0: all 9 sub-cells land
    land[0, 3] = True                        # cell 1: one land sub-cell
    fine, nfall = towns.split_people(people, land)
    assert nfall == 0 and abs(fine.sum() - 12.0) < 1e-12
    assert np.allclose(fine[:, :3], 1.0) and fine[0, 3] == 3.0
    fine2, nfall2 = towns.split_people(people, np.zeros((3, 6), bool))
    assert nfall2 == 2 and fine2[1, 1] == 9.0 and fine2[1, 4] == 3.0 and abs(fine2.sum() - 12.0) < 1e-12
    r = towns.g3_compare(2.0, 2.2, np.array([1.0, 2.0, 3.0]), np.array([1.1, 2.4, 3.0]), 10.0, 14.0)
    assert r["tests"] == {"area": True, "depth": True, "d0": True} and r["pass"]
    r = towns.g3_compare(2.0, 2.4, np.array([1.0]), np.array([2.0]), 10.0, 16.0)
    assert r["tests"] == {"area": False, "depth": False, "d0": False}


def test_place_visitors_conserves_and_weights():
    lat = 19.72 + np.arange(20) / 3600.0
    lon = (204.93 + np.arange(20) / 3600.0)
    land = np.ones((20, 20), bool)
    std = np.zeros((20, 20), bool)
    std[:, :10] = True
    props = [{"name": "Grand Naniloa Hotel", "lat": lat[5], "lon": lon[3], "rooms": None, "tourism": "hotel"},
             {"name": "X", "lat": lat[5], "lon": lon[5], "rooms": "128", "tourism": "hotel"},
             {"name": "Y", "lat": lat[5], "lon": lon[15], "rooms": None, "tourism": "hotel"},     # outside the zone
             {"name": "Z", "lat": lat[15], "lon": lon[2], "rooms": None, "tourism": "camp_site"}]  # not lodging
    vis, rows = towns.place_visitors(props, lat, lon, land, std)
    assert [r["name"] for r in rows] == ["Grand Naniloa Hotel", "X"]
    assert abs(vis.sum() - 4400.0) < 1e-9 and vis[:, 10:].sum() == 0.0
    assert abs(rows[0]["visitors"] - 4400.0 * 325 / (325 + 128)) < 1e-9


def test_draw_rows_reproducible_and_stratified():
    rng = np.random.default_rng(1)
    frame = [{"catalogue": c, "row": i, "peak": p, "Z": (z if p >= 0.3 else np.nan)}
             for c in ("a.npz", "b.npz") for i, (p, z) in enumerate(zip(rng.uniform(0, 4, 800), rng.uniform(0, 8, 800)))]
    for r in frame:
        if np.isfinite(r["Z"]):
            r["Z"] = min(r["Z"], r["peak"])
    d1 = towns.draw_rows(frame)
    d2 = towns.draw_rows(list(reversed(frame)))
    assert [(r["catalogue"], r["row"]) for r in d1] == [(r["catalogue"], r["row"]) for r in d2]
    n = {s[0]: s[4] for s in towns.DRAW["strata"]}
    for name, key, lo, hi, _ in towns.DRAW["strata"]:
        rows = [r for r in d1 if r["stratum"] == name]
        assert len(rows) == n[name] and all(lo <= r[key] < hi for r in rows)
    assert len({(r["catalogue"], r["row"]) for r in d1}) == len(d1)
