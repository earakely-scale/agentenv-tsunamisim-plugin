"""V2 seafloor deformation: Okada (1985) against the paper's check list, geographic placement, FSP parsing."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_v2 import ffm
from tsunamisim_v2.okada import okada85, subfault_displacement

REPO = Path(__file__).resolve().parents[1]

# Okada (1985) BSSA 75(4), Table 2, case 2: finite rectangular source, x = 2, y = 3, d = 4, dip = 70 deg, L = 3,
# W = 2, lambda = mu; unit slip. Columns ux, uy, uz.
OKADA_TABLE2_CASE2 = {
    "strike": (-8.689e-3, -4.298e-3, -2.747e-3),
    "dip": (-4.682e-3, -3.527e-2, -3.564e-2),
    "tensile": (-2.660e-4, 1.056e-2, 3.214e-3),
}


@pytest.mark.parametrize("mode", sorted(OKADA_TABLE2_CASE2))
def test_okada_table2_case2(mode):
    U = {"strike": (1, 0, 0), "dip": (0, 1, 0), "tensile": (0, 0, 1)}[mode]
    got = okada85(2.0, 3.0, 4.0, 70.0, 3.0, 2.0, *U)
    for g, ref in zip(got, OKADA_TABLE2_CASE2[mode], strict=True):
        # the table gives 4 significant figures
        assert abs(float(g) - ref) <= 0.6e-3 * abs(ref) + 1e-9, (mode, float(g), ref)


def test_okada_vectorised_matches_scalar():
    x = np.array([[2.0, -5.0], [0.3, 12.0]])
    y = np.array([[3.0, 1.0], [-4.0, 0.5]])
    ux, uy, uz = okada85(x, y, 4.0, 35.0, 3.0, 2.0, 0.4, 0.9, 0.1)
    for k in np.ndindex(x.shape):
        s = okada85(float(x[k]), float(y[k]), 4.0, 35.0, 3.0, 2.0, 0.4, 0.9, 0.1)
        assert np.allclose([ux[k], uy[k], uz[k]], [float(v) for v in s], rtol=0, atol=1e-15)


def test_okada_vertical_fault_finite_and_far_field_decay():
    # dip 90 uses the cos(dip) = 0 branch; the field must be finite and decay with distance
    near = okada85(1.5, 3.0, 4.0, 90.0, 3.0, 2.0, 0, 1, 0)
    far = okada85(1.5, 300.0, 4.0, 90.0, 3.0, 2.0, 0, 1, 0)
    assert all(np.isfinite(v) for v in near)
    assert abs(far[2]) < 1e-3 * abs(near[2])


def test_thrust_uplifts_the_trench_side():
    # strike north, dipping east: the hanging wall (west, up-dip) rises and moves west, the land side (east) subsides
    lon = np.linspace(-1.5, 1.5, 61)
    e, _n, z = subfault_displacement(np.zeros_like(lon), lon, lat_c=0.0, lon_c=0.0, depth_c_m=20e3, strike_deg=0.0,
                                    dip_deg=15.0, rake_deg=90.0, slip_m=1.0, length_m=100e3, width_m=50e3)
    assert lon[np.argmax(z)] < 0 < lon[np.argmin(z)]
    assert z.max() > 0.25 and z.min() < -0.1
    assert e[np.argmax(z)] < 0


def test_subfault_rotation_invariance():
    # rotating the fault's strike and the observation points by the same angle leaves the vertical field unchanged
    r = np.linspace(5e3, 150e3, 7)
    a = np.radians(np.array([10.0, 80.0, 170.0, 260.0]))
    rr, aa = np.meshgrid(r, a)
    deg = 180.0 / (math.pi * 6371000.0)
    out = []
    for rot in (0.0, 37.0):
        b = aa + math.radians(rot)
        lat = 10.0 + rr * np.cos(b) * deg
        lon = 150.0 + rr * np.sin(b) * deg / math.cos(math.radians(10.0))
        _, _, z = subfault_displacement(lat, lon, lat_c=10.0, lon_c=150.0, depth_c_m=15e3, strike_deg=20.0 + rot,
                                        dip_deg=20.0, rake_deg=100.0, slip_m=2.0, length_m=40e3, width_m=20e3)
        out.append(z)
    assert np.allclose(out[0], out[1], rtol=0, atol=2e-3 * np.abs(out[0]).max())


def test_subfault_above_surface_rejected():
    with pytest.raises(ValueError):
        subfault_displacement(0.0, 0.0, lat_c=0, lon_c=0, depth_c_m=1e3, strike_deg=0, dip_deg=30, rake_deg=90,
                              slip_m=1, length_m=10e3, width_m=10e3)


FSP_TWO_SEGMENTS = """% ---------------------------------- FINITE-SOURCE RUPTURE MODEL --------------
% Mech : STRK = 200 DIP = 10 RAKE = 90  Htop = 5 km
% Invs : Dx = 20 km  Dz = 10 km
% Coordinates are given for center of each subfault or segment: |'|
% SEGMENT # 1: STRIKE = 200 deg DIP = 10 deg
% LEN = 40 km WID = 10 km
% Nsbfs = 2 subfaults
% LAT LON X==EW Y==NS Z SLIP RAKE TRUP RISE SF_MOMENT
  10.0000  150.0000   0.0  0.0  6.0  1.5  90.0  10.0  8.0  1e19
  10.1690  150.0620   0.0  0.0  6.0  0.5  95.0  15.0  8.0  1e19
% SEGMENT # 2: STRIKE = 200 deg DIP = 20 deg
% LEN = 20 km WID = 10 km
% Dx = 20 km  Dz = 10 km
% Nsbfs = 1 subfaults
% LAT LON X==EW Y==NS Z SLIP RAKE TRUP RISE SF_MOMENT
  10.0300  149.9200   0.0  0.0  9.0  2.0  80.0  20.0  8.0  1e19
"""


def test_parse_fsp_segments():
    sfs = ffm.parse_fsp(FSP_TWO_SEGMENTS)
    assert len(sfs) == 3
    assert [s.segment for s in sfs] == [1, 1, 2]
    assert [s.dip for s in sfs] == [10.0, 10.0, 20.0]
    assert sfs[1].slip_m == 0.5 and sfs[1].rake == 95.0 and sfs[0].length_km == 20.0 and sfs[2].width_km == 10.0
    assert ffm.geometry_report(sfs)["n_top_clipped"] == 0


def test_parse_fsp_rejects_row_count_mismatch():
    bad = FSP_TWO_SEGMENTS.replace("% LEN = 40 km WID = 10 km", "% LEN = 60 km WID = 10 km")
    with pytest.raises(ValueError):
        ffm.parse_fsp(bad)


def _pinned(event_id, name):
    pins = {r["event_id"]: r for r in json.loads((REPO / "data/v2/hindcast/ffm_sources.json").read_text())}
    for f in pins[event_id]["files"]:
        if f["name"] == name:
            return REPO / f["path"]
    return None


@pytest.mark.skipif(not (REPO / "raw/v2/ffm/2011-03-11-tohoku").exists(),
                    reason="USGS finite-fault files not fetched (scripts/v2_fetch_ffm.py)")
def test_okada_matches_usgs_surface_deformation_tohoku():
    # USGS publishes its own Okada surface deformation of the model: the centre-of-subfault convention must match it
    sfs = ffm.read_fsp(_pinned("2011-03-11-tohoku", "complete_inversion.fsp"))
    disp = ffm.read_disp(_pinned("2011-03-11-tohoku", "surface_deformation.disp"))
    _, _, uz = ffm.deformation(sfs, disp[:, 1], disp[:, 0])
    ref = disp[:, 5]
    assert np.sqrt(np.mean((uz - ref) ** 2)) / np.abs(ref).max() < 0.02
