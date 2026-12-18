"""V2 M1 slip inversion: the patching rule, the Laplacian, NNLS, and the smoothed NNLS solve on synthetic data."""

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from tsunamisim_v2 import hindcast, inversion
from tsunamisim_v2.ffm import Subfault
from tsunamisim_v2.swe import Grid

KM_DEG = 111.19492664455873


def fault(n_rows=12, n_cols=25, strike=30.0, dip=15.0, dx=20.0, dz=10.0, lat0=40.0, lon0=143.0, top_km=5.0,
          segment=1, rake=90.0, slip=None, offset_dip_km=0.0):
    """A planar USGS-like segment: n_rows down dip x n_cols along strike, row-major from the top row."""
    out = []
    th = math.radians(strike)
    dd = math.radians(dip)
    for r in range(n_rows):
        for c in range(n_cols):
            u = (c - 0.5 * (n_cols - 1)) * dx                  # along strike, km
            v = offset_dip_km + (r + 0.5) * dz                 # down dip from the top edge, km
            east = u * math.sin(th) + v * math.cos(dd) * math.cos(th)
            north = u * math.cos(th) - v * math.cos(dd) * math.sin(th)
            lat = lat0 + north / KM_DEG
            lon = lon0 + east / (KM_DEG * math.cos(math.radians(lat0)))
            s = 1.0 if slip is None else slip(r, c)
            out.append(Subfault(lat=lat, lon=lon, depth_km=top_km + v * math.sin(dd), slip_m=s, rake=rake,
                                strike=strike, dip=dip, length_km=dx, width_km=dz, t_rup_s=0.0, rise_s=0.0,
                                segment=segment))
    return out


def partition(subfaults, patches):
    return sorted(tuple(sorted((round(subfaults[i].lat, 9), round(subfaults[i].lon, 9), subfaults[i].depth_km)
                               for i in p.members)) for p in patches)


# ------------------------------------------------------------------ patching rule

def test_single_segment_gives_3_bands_by_10_columns():
    sfs = fault()
    ps = inversion.make_patches(sfs)
    assert len(ps) == 30
    members = sorted(i for p in ps for i in p.members)
    assert members == list(range(len(sfs)))                     # every subfault in exactly one patch
    assert [(p.band, p.col) for p in ps] == [(b, c) for b in range(3) for c in range(10)]
    for p in ps:                                                # bands of 4 rows, columns of 2-3 subfaults
        rows = {i // 25 for i in p.members}
        cols = {i % 25 for i in p.members}
        assert rows == set(range(4 * p.band, 4 * p.band + 4))
        assert len(cols) in (2, 3) and max(cols) - min(cols) == len(cols) - 1
    assert all(abs(p.rake - 90.0) < 1e-9 for p in ps)
    assert sum(p.area_km2 for p in ps) == pytest.approx(len(sfs) * 200.0)


def test_patching_is_deterministic_and_order_free():
    sfs = fault(slip=lambda r, c: 1.0 + r + 0.1 * c)
    a = inversion.make_patches(sfs)
    assert a == inversion.make_patches(sfs)
    shuffled = list(sfs)
    random.Random(4).shuffle(shuffled)
    assert partition(sfs, a) == partition(shuffled, inversion.make_patches(shuffled))


def test_stacked_segments_are_banded_by_depth_and_strikes_are_axes():
    # Tohoku-like: shallow, middle and deep segments with different dips, same along-strike extent
    s1 = fault(n_rows=5, dip=8.0, top_km=2.0, segment=1)
    s2 = fault(n_rows=5, dip=15.0, top_km=2.0 + 5 * 10 * math.sin(math.radians(8)), segment=2,
               offset_dip_km=50.0 * math.cos(math.radians(8)) / math.cos(math.radians(15)))
    s3 = fault(n_rows=3, dip=21.0, top_km=s2[-1].depth_km + 5.0, segment=3,
               offset_dip_km=s2[-1].depth_km / math.tan(math.radians(21)))
    sfs = s1 + s2 + s3
    ps = inversion.make_patches(sfs)
    assert 20 <= len(ps) <= 30
    zb = [max(sfs[i].depth_km for p in ps if p.band == b for i in p.members) for b in range(3)]
    zt = [min(sfs[i].depth_km for p in ps if p.band == b for i in p.members) for b in range(3)]
    assert zb[0] < zt[1] and zb[1] < zt[2]                     # bands do not overlap in depth
    # a strike-slip pair of segments with opposite strike directions (140 and 320) shares one axis
    a = fault(n_rows=4, n_cols=10, strike=140.0, dip=80.0, rake=0.0)
    b = fault(n_rows=4, n_cols=10, strike=320.0, dip=80.0, rake=0.0, lat0=a[0].lat - 1.5, lon0=a[0].lon + 1.3)
    strike = inversion.fault_axis(a + b)[2]
    assert math.isfinite(strike) and min(abs(strike - 140.0), abs(strike - 320.0 + 180.0)) < 10.0
    assert len({p.col for p in inversion.make_patches(a + b)}) == 10


def test_patch_rake_is_the_slip_weighted_circular_mean():
    sfs = fault(n_rows=6, n_cols=20)                            # 2 x 2 subfaults per patch, two of each rake
    sfs = [replace(s, rake=350.0 if k % 2 else 10.0, slip_m=1.0) for k, s in enumerate(sfs)]
    ps = inversion.make_patches(sfs)
    assert len(ps) == 30 and all(len(p.members) == 4 for p in ps)
    assert all(abs(((p.rake + 180) % 360) - 180) < 1e-9 for p in ps)      # 350 and 10 average to 0, not 180


def test_laplacian_rows_and_ghosts():
    ps = inversion.make_patches(fault())
    L = inversion.laplacian(ps)
    pos = {(p.band, p.col): p.index for p in ps}
    assert np.allclose(np.diag(L), 1.0)
    # top row, interior column: free up-dip edge, three neighbours, no ghost -> uniform slip is not penalised
    assert L[pos[(0, 4)]].sum() == pytest.approx(0.0)
    assert L[pos[(1, 4)]].sum() == pytest.approx(0.0)
    # ends and bottom carry zero-slip ghosts: uniform slip is penalised there
    assert L[pos[(1, 0)]].sum() == pytest.approx(1.0 / 4.0)
    assert L[pos[(2, 4)]].sum() == pytest.approx(1.0 / 4.0)
    assert L[pos[(2, 9)]].sum() == pytest.approx(2.0 / 4.0)


def test_patch_fields_superpose_to_the_full_uplift():
    sfs = fault(n_rows=6, n_cols=10, dx=10.0, dz=8.0, lat0=0.0, lon0=150.0)
    ps = inversion.make_patches(sfs)
    lat = np.arange(-2.0, 2.0, 0.05)
    lon = np.arange(148.0, 152.0, 0.05)
    grid = Grid(z=np.full((lat.size, lon.size), -4000.0), lon0=float(lon[0]), lat0=float(lat[0]), d=0.05)
    cfg = hindcast.HindcastConfig(source_margin_deg=1.0)
    slip = np.linspace(0.5, 3.0, len(ps))
    js, is_, fields = hindcast.patch_fields(sfs, ps, grid, cfg)
    sup = np.tensordot(slip, fields, axes=1)
    by_sf = {i: slip[p.index] for p in ps for i in p.members}
    direct = hindcast.initial_condition([replace(s, slip_m=by_sf[k]) for k, s in enumerate(sfs)], grid, cfg)
    assert np.max(np.abs(direct[js, is_] - sup)) <= 1e-12 * np.max(np.abs(sup))


# ------------------------------------------------------------------ NNLS

def test_nnls_matches_kkt_conditions_and_scipy():
    scipy_opt = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(11)
    for _ in range(20):
        m, n = rng.integers(5, 40), rng.integers(2, 15)
        A = rng.normal(size=(m, n))
        b = rng.normal(size=m)
        x = inversion.nnls(A, b)
        assert np.all(x >= 0)
        g = A.T @ (A @ x - b)                                     # KKT: g >= 0, g = 0 where x > 0
        assert np.all(g >= -1e-9) and np.all(np.abs(g[x > 0]) < 1e-9)
        xs, _ = scipy_opt.nnls(A, b)
        assert np.allclose(x, xs, atol=1e-8)


# ------------------------------------------------------------------ smoothed NNLS on a synthetic case

def synthetic_case(noise=0.0, seed=0):
    """12 patches (3 x 4) seen by 3 DARTs: each Green's function is a pulse whose delay, width and amplitude depend
    on the patch-to-DART geometry. Returns (patches, data, true slip)."""
    sfs = fault(n_rows=6, n_cols=8)
    ps = inversion.make_patches(sfs, n_bands=3, n_cols=4)
    assert len(ps) == 12
    t = np.arange(0, 71, dtype=float)
    true = np.array([0.5 + 2.0 * math.exp(-((p.col - 1.5) ** 2) / 2.0) * (1.4 - 0.3 * p.band) for p in ps])
    rng = np.random.default_rng(seed)
    darts = [(-300.0, 50.0), (200.0, 400.0), (500.0, -100.0)]
    data = []
    for k, (dx, dy) in enumerate(darts):
        G = np.zeros((len(ps), t.size))
        for p in ps:
            dist = math.hypot(dx - 60.0 * (p.col - 1.5), dy + 40.0 * p.band)
            tau = 10.0 + dist / 12.0
            width = 4.0 + 1.5 * p.band
            amp = 0.05 * (1.0 - 0.25 * p.band) * 300.0 / (100.0 + dist)
            G[p.index] = amp * (np.exp(-0.5 * ((t - tau) / width) ** 2)
                                - 0.6 * np.exp(-0.5 * ((t - tau - 1.8 * width) / width) ** 2))
        obs = true @ G + 0.003 * k                     # a different constant offset per DART
        if noise:
            obs = obs + noise * float(np.max(np.abs(obs))) * rng.normal(size=t.size)
        obs[:3] = np.nan                               # masked minutes
        data.append(inversion.DartData(station=f"D{k}", w0=0, w1=70, obs=obs, greens=G))
    return ps, data, true


def test_smoothed_nnls_recovers_a_known_slip():
    ps, data, true = synthetic_case()
    L = inversion.laplacian(ps, n_cols=4)
    s, info = inversion.solve_slip(data, L, beta=1e-6)          # nearly no smoothing: exact data, exact answer
    assert np.allclose(s, true, rtol=1e-3, atol=1e-3)
    assert info["variance_reduction"] > 0.999999
    s, info = inversion.solve_slip(data, L)                       # the fixed smoothing: still close, data fitted
    assert np.all(s >= 0)
    assert np.max(np.abs(s - true)) / true.max() < 0.25
    assert inversion.moment_nm(ps, s) == pytest.approx(inversion.moment_nm(ps, true), rel=0.1)
    for d in info["darts"]:
        assert abs(d["fit_peak_ratio"] - 1.0) < 0.1 and d["fit_corr"] > 0.98


def test_smoothed_nnls_with_noise_and_invariances():
    ps, data, true = synthetic_case(noise=0.05, seed=3)
    L = inversion.laplacian(ps, n_cols=4)
    s = inversion.solve_slip(data, L)[0]
    assert np.max(np.abs(s - true)) / true.max() < 0.3
    # offsets per DART are free, and a DART's weight does not depend on its amplitude unit
    shifted = [replace(d, obs=d.obs + 0.5) for d in data]
    scaled = [replace(data[0], obs=7.0 * data[0].obs, greens=7.0 * data[0].greens)] + data[1:]
    assert np.allclose(inversion.solve_slip(shifted, L)[0], s, atol=1e-9)
    assert np.allclose(inversion.solve_slip(scaled, L)[0], s, atol=1e-9)
    # slip is never negative even when the data ask for it
    neg = [replace(d, obs=-d.obs) for d in data]
    assert np.all(inversion.solve_slip(neg, L)[0] >= 0)


def test_inversion_window():
    assert inversion.window(25, 1441) == (15, 85)
    assert inversion.window(4, 1441) == (0, 64)
    assert inversion.window(1400, 1441) == (1390, 1440)


def test_first_wave_window():
    assert inversion.first_wave_window(25, 1441) == (20, 60)
    assert inversion.first_wave_window(3, 1441) == (0, 38)
    assert inversion.first_wave_window(1420, 1441) == (1415, 1440)


def pulse(t, t0, w=4.0):
    return np.exp(-0.5 * ((t - t0) / w) ** 2) - 0.6 * np.exp(-0.5 * ((t - t0 - 7.0) / w) ** 2)


def test_best_shift_recovers_a_lag_and_is_bounded():
    t = np.arange(300, dtype=float)
    template = pulse(t, 100.0)
    for true in (-4, -1, 0, 2, 5):
        obs = pulse(t, 100.0 + true)
        obs[90:93] = np.nan                                  # masked minutes do not matter
        lag, c_lag, c0 = inversion.best_shift(obs, template, 95, 135)
        assert lag == true and c_lag == pytest.approx(1.0)
        assert c0 <= c_lag
    lag, _, _ = inversion.best_shift(pulse(t, 109.0), template, 95, 135)   # beyond the bound: stops at it
    assert lag == inversion.MAX_SHIFT_MIN == 5
    lag, _, _ = inversion.best_shift(pulse(t, 102.0), template, 0, 40, max_shift=3)   # never leaves the series
    assert lag in range(4)
    flat = np.zeros_like(t)                                  # nothing to correlate: no shift
    assert inversion.best_shift(flat, template, 95, 135)[0] == 0


def test_shift_removes_least_squares_shrinkage():
    """The round-3 hypothesis in miniature: a 4-min timing error makes the unshifted fit low; the shift fixes it."""
    ps, data, true = synthetic_case()
    late = []
    for d in data:
        obs = np.full(d.obs.size + 10, np.nan)
        obs[4:4 + d.obs.size] = true @ d.greens          # the observed wave arrives 4 min late
        late.append(obs)
    L = inversion.laplacian(ps, n_cols=4)
    unshifted = [replace(d, obs=o[:d.obs.size]) for d, o in zip(data, late, strict=True)]
    _, info0 = inversion.solve_slip(unshifted, L)
    shifted = []
    for d, o in zip(data, late, strict=True):
        template = np.concatenate([true @ d.greens, np.zeros(10)])
        lag, _, _ = inversion.best_shift(o, template, 5, 60)
        assert lag == 4
        shifted.append(replace(d, obs=o[lag:lag + d.obs.size]))
    s1, info1 = inversion.solve_slip(shifted, L)
    assert info1["variance_reduction"] > 0.99 > info0["variance_reduction"]
    assert inversion.moment_nm(ps, s1) == pytest.approx(inversion.moment_nm(ps, true), rel=0.1)
    assert np.median([d["fit_peak_ratio"] for d in info0["darts"]]) < 0.9 < \
        np.median([d["fit_peak_ratio"] for d in info1["darts"]])


def test_r3b_split_top_band_and_rake_components():
    sfs = fault(n_rows=12, n_cols=20, dx=10.0, dz=8.0, lat0=0.0, lon0=150.0)
    ps = inversion.make_patches(sfs, band_edges=inversion.R3B_BAND_EDGES)
    assert len(ps) == 40 and {p.band for p in ps} == {0, 1, 2, 3}
    area = {b: sum(p.area_km2 for p in ps if p.band == b) for b in range(4)}
    tot = sum(area.values())
    assert [round(area[b] / tot, 3) for b in range(4)] == [0.167, 0.167, 0.333, 0.333]
    old = inversion.make_patches(sfs)                          # bands 2, 3 are the round-2 bands 1, 2
    assert {(p.band - 1, p.col, p.members) for p in ps if p.band >= 2} == \
        {(p.band, p.col, p.members) for p in old if p.band >= 1}
    # slip s in the patch rake = s / (2 cos 45) on each of the two components (linear uplift)
    lat = np.arange(-2.0, 2.0, 0.05)
    lon = np.arange(148.0, 152.0, 0.05)
    grid = Grid(z=np.full((lat.size, lon.size), -4000.0), lon0=float(lon[0]), lat0=float(lat[0]), d=0.05)
    cfg = hindcast.HindcastConfig(source_margin_deg=1.0)
    js, is_ = hindcast.source_box(sfs, grid, cfg.source_margin_deg)
    p = ps[13]
    one = hindcast.box_uplift(inversion.patch_subfaults(sfs, p, 2.0), grid, js, is_, cfg.horizontal)
    two = sum(hindcast.box_uplift(inversion.patch_subfaults(sfs, p, 2.0 / math.sqrt(2.0), o), grid, js, is_,
                                  cfg.horizontal) for o in inversion.R3B_RAKE_OFFSETS)
    assert np.max(np.abs(one - two)) <= 1e-12 * np.max(np.abs(one))
    mag = inversion.component_slip(np.array([3.0, 4.0, 1.0, 0.0]), inversion.R3B_RAKE_OFFSETS)
    assert np.allclose(mag, [5.0, 1.0])
