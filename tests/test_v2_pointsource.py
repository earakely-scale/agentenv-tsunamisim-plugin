"""The point-source forecast of the M1 point-source calibration (scripts/v2_m1ps.py)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import v2_m1ps as P

from tsunamisim_v2 import ffm


def test_allen_hayes_median_sizes():
    # Allen & Hayes (2017) Table 2, interface: L = 10^(-2.90 + 0.63 Mw), W = 10^(-1.91 + 0.48 Mw), 10^2.29 above 8.75
    assert P.ah_length_km(8.0) == pytest.approx(10 ** 2.14)
    assert P.ah_width_km(8.0) == pytest.approx(10 ** 1.93)
    assert P.ah_width_km(9.0) == pytest.approx(10 ** 2.29)


@pytest.mark.parametrize("mw,depth,dip", [(8.0, 20.0, 15.0), (9.1, 11.5, 8.0), (8.8, 32.5, 18.0), (7.8, 50.0, 30.0)])
def test_rectangle_carries_the_moment_inside_the_basis_depths(mw, depth, dip):
    sfs, meta = P.rectangle(mw, 40.0, 150.0, depth, 200.0, dip, 90.0)
    assert ffm.moment_nm(sfs, P.RIGIDITY_PA) == pytest.approx(P.mw_to_m0(mw), rel=1e-9)
    assert meta["top_km"] >= P.SLAB_TOP_KM - 1e-9 and meta["bottom_km"] <= P.SLAB_BOTTOM_KM + 1e-9
    tops = [s.depth_km - 0.5 * s.width_km * math.sin(math.radians(s.dip)) for s in sfs]
    assert min(tops) == pytest.approx(meta["top_km"], abs=1e-6)
    assert max(max(s.length_km, s.width_km) for s in sfs) <= P.PATCH_KM + 1e-9
    assert meta["length_km"] == pytest.approx(P.ah_length_km(mw))


def test_nearest_point_lies_on_the_plane():
    anchor, strike, dip = (38.0, 142.5, 20.0), 195.0, 12.0
    lat, lon, z = P.nearest_on_plane(anchor, strike, dip, (38.3, 142.9, 11.0))
    _, _, n = P._axes(strike, dip)
    a = P._local(anchor[0], anchor[1], *anchor)
    p = P._local(anchor[0], anchor[1], lat, lon, z)
    assert abs(float(np.dot(p - a, n))) < 1e-6
    # a point already on the plane maps to itself
    lat2, lon2, z2 = P.nearest_on_plane(anchor, strike, dip, (lat, lon, z))
    assert (lat2, lon2, z2) == pytest.approx((lat, lon, z), abs=1e-9)


def test_wphase_file_covers_m1b_megathrust_events():
    d = json.loads(P.WPHASE.read_text())
    assert sorted(d["events"]) == sorted(P.EVENTS)
    for e in d["events"].values():
        assert e["plane"]["dip"] == min(p["dip"] for p in e["nodal_planes"])
        assert 7.5 <= e["mww"] <= 9.2 and len(e["detail_sha256"]) == 64
