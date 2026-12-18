"""V2 linear long-wave solver: wave speed, conservation, open boundaries, CFL, station placement, determinism."""

import hashlib
import math

import numpy as np
import pytest

from tsunamisim_v2.swe import EARTH_RADIUS_M, G, Grid, LinearSWE

DEG_M = math.pi * EARTH_RADIUS_M / 180.0


def channel(depth=4000.0, nlon=400, d=0.1):
    """An equatorial channel 40 deg long, walls (land rows) along its north and south sides, open ends."""
    z = np.full((7, nlon), -depth)
    z[0, :] = z[-1, :] = 100.0
    return Grid(z=z, lon0=0.05, lat0=-0.3, d=d)


def gaussian_in_lon(g: Grid, lon_c: float, sigma: float) -> np.ndarray:
    x = g.lons()
    return np.ones((g.ny, 1)) * np.exp(-0.5 * ((x - lon_c) / sigma) ** 2)[None, :]


def test_wave_speed_and_split_on_flat_channel():
    g = channel()
    m = LinearSWE(g, coriolis=False, speed_factor=1.0)      # pure long-wave theory: c = sqrt(g h)
    m.set_initial(gaussian_in_lon(g, 20.0, 1.0))
    T = 3000.0
    n = round(T / m.dt)
    for _ in range(n):
        m.step()
    row = m.eta[3]
    x = g.lons()
    c = math.sqrt(G * 4000.0)
    shift_deg = c * n * m.dt / DEG_M
    for side in (-1, 1):
        sel = (x - 20.0) * side > 0
        k = np.flatnonzero(sel)[np.argmax(row[sel])]
        # parabolic peak position
        y0, y1, y2 = row[k - 1], row[k], row[k + 1]
        xp = x[k] + 0.5 * g.d * (y0 - y2) / (y0 - 2 * y1 + y2)
        assert abs(abs(xp - 20.0) - shift_deg) < 0.05, (side, xp, shift_deg)   # within half a cell
        assert abs(y1 - 0.5) < 0.01                                            # d'Alembert: half the hump each way
    # exact solution 0.5 [f(x - ct) + f(x + ct)] everywhere, to grid-dispersion accuracy
    exact = 0.5 * (np.exp(-0.5 * ((x - 20 - shift_deg) / 1.0) ** 2) + np.exp(-0.5 * ((x - 20 + shift_deg) / 1.0) ** 2))
    assert np.max(np.abs(row - exact)) < 0.01


def test_open_ends_absorb_outgoing_waves():
    g = channel()
    m = LinearSWE(g, coriolis=False, speed_factor=1.0)
    m.set_initial(gaussian_in_lon(g, 20.0, 1.0))
    v0 = m.volume()
    # both halves need about 22 deg / (198 m/s) = 3.4 h to leave; run 5 h
    for _ in range(round(5 * 3600 / m.dt)):
        m.step()
    assert np.max(np.abs(m.eta)) < 0.01        # less than 1 % of the hump left anywhere
    assert abs(m.volume()) < 0.01 * abs(v0)


@pytest.mark.parametrize("coriolis", [False, True])
def test_volume_conserved_in_closed_basin(coriolis):
    rng = np.random.default_rng(7)
    ny, nx = 40, 60
    z = -1000.0 - 3000.0 * rng.random((ny, nx))
    z[:, :2] = z[:, -2:] = 50.0
    z[:2, :] = z[-2:, :] = 50.0
    z[15:20, 25:30] = 10.0                     # an island
    g = Grid(z=z, lon0=150.0, lat0=20.0, d=0.25)
    m = LinearSWE(g, coriolis=coriolis)
    lat, lon = np.meshgrid(g.lats(), g.lons(), indexing="ij")
    m.set_initial(np.exp(-((lat - 25.0) ** 2 + (lon - 157.0) ** 2) / 2.0))
    v0 = m.volume()
    for _ in range(500):
        m.step()
    assert abs(m.volume() - v0) <= 1e-12 * abs(v0) * 500
    assert np.all(m.eta[~m.wet] == 0.0)        # land stays dry


def test_time_step_divides_a_minute_and_satisfies_cfl():
    g = channel(depth=6000.0, d=0.0667)
    m = LinearSWE(g)
    assert abs(60.0 / m.dt - round(60.0 / m.dt)) < 1e-12
    assert m.dt <= m.dt_cfl
    with pytest.raises(ValueError):
        LinearSWE(g, dt=2 * m.dt_cfl)


def test_default_speed_factor_is_0985():
    assert LinearSWE(channel(), coriolis=False).speed_factor == 0.985


def test_speed_factor_slows_the_wave():
    g = channel()
    peaks = []
    for sf in (1.0, 0.985):
        m = LinearSWE(g, coriolis=False, dt=10.0, speed_factor=sf)
        m.set_initial(gaussian_in_lon(g, 20.0, 1.0))
        for _ in range(300):
            m.step()
        row = m.eta[3]
        peaks.append(g.lons()[200 + int(np.argmax(row[200:]))])
    assert peaks[1] < peaks[0]


def test_locate_picks_nearest_wet_cell():
    z = np.full((20, 20), -500.0)
    z[:, 10:] = 20.0                           # land east of lon0 + 10 d
    g = Grid(z=z, lon0=170.0, lat0=-10.0, d=0.1)
    m = LinearSWE(g)
    st = m.locate("g", -9.0, 171.25)           # on land, 0.35 deg east of the coast
    assert (st.j, st.i) == (10, 9) and st.depth_m == 500.0
    assert m.locate("far", 40.0, 20.0) is None
    # longitudes given on the other branch map to the same cell
    st2 = m.locate("g2", -9.0, 171.05 - 360.0)
    assert (st2.j, st2.i) == (10, 9)


def _run_hash(threads: int, block_rows: int = 0) -> str:
    rng = np.random.default_rng(3)
    z = -200.0 - 4000.0 * rng.random((50, 70))
    z[20:24, 30:40] = 30.0
    g = Grid(z=z, lon0=140.0, lat0=30.0, d=0.2)
    m = LinearSWE(g, threads=threads, block_rows=block_rows)
    lat, lon = np.meshgrid(g.lats(), g.lons(), indexing="ij")
    m.set_initial(np.exp(-((lat - 35.0) ** 2 + (lon - 145.0) ** 2)))
    sts = [m.locate("a", 36.0, 150.0), m.locate("b", 32.0, 143.0)]
    t, series, emax = m.run(1800.0, sts)
    m.close()
    h = hashlib.sha256()
    for a in (t, series, emax, m.eta, m.P, m.Q):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def test_deterministic_and_thread_independent():
    a = _run_hash(1)
    assert a == _run_hash(1)
    assert a == _run_hash(3)


def test_row_blocking_is_bit_identical():
    a = _run_hash(1)
    assert a == _run_hash(1, block_rows=7)
    assert a == _run_hash(3, block_rows=4)
