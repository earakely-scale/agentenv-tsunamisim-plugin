"""V2 M3 fault bases (docs/v2/faults.md, "M3 zones"): the committed bases, their gates and decision-18 exceptions, the
joins between bases, determinism, the strike check through 0/360, and the M3 superposition composite."""

import hashlib
import itertools
import json
import math
import sys

import numpy as np
import pytest

from tsunamisim_v2 import faults

FAULTS = faults.REPO_ROOT / "data" / "v2" / "faults"
M3_BASES = {"japan_trench": "japan_trench_r18", "cascadia": "cascadia_r20", "aleutians": "aleutians_r12",
            "aleutians_kodiak_pws": "aleutians_kodiak_pws_r30", "tonga_kermadec": "tonga_kermadec_r14",
            "peru_chile": "peru_chile_r14", "cascadia_north": "cascadia_north_r18"}
EXCEPTIONS = {"cascadia_r20", "aleutians_kodiak_pws_r30", "cascadia_north_r18"}      # adopted under decision 18


def _json(name):
    return json.loads((FAULTS / name).read_text())


@pytest.mark.parametrize("zone,name", sorted(M3_BASES.items()))
def test_committed_m3_basis_shape_index_and_rows(zone, name):
    b = faults.load_basis(name)
    assert b.config.zone == zone and name == faults.m3_basis_name(zone, b.n_rows)
    assert b.n == b.n_rows * b.n_cols
    for k, u in enumerate(b.sources):
        assert u.index == k == b.index(u.row, u.col)
        assert u.rake == 90.0 and 0.0 < u.dip < 60.0
    for c in range(b.n_cols):                                  # rows go down dip
        d = [b.sources[b.index(r, c)].depth_km for r in range(b.n_rows)]
        assert all(y > x for x, y in itertools.pairwise(d))
    assert abs(max(max(c[2] for c in u.corners) for u in b.sources) - 60.0) < 0.5
    assert min(min(c[2] for c in u.corners) for u in b.sources) >= 5.0 - 1e-6
    W = np.array([u.width_km for u in b.sources])
    assert 11.0 < np.median(W) < 14.0                          # doubled rows: about 12.5 km down dip


@pytest.mark.parametrize("name", sorted(M3_BASES.values()))
def test_committed_gate_or_decision_18_exception(name):
    chk = _json(f"{name}_check.json")
    assert chk["basis_sha256"] == hashlib.sha256(faults.basis_path(name).read_bytes()).hexdigest()
    other = max(chk["abs_dz_centre_km"]["max"], chk["abs_dlength_km"]["max"], chk["abs_dwidth_km"]["max"])
    assert other <= 2.0                                        # only corner depth may fail
    if name not in EXCEPTIONS:
        assert chk["pass"] is True and chk["worst_km"] <= 2.0
        assert not (FAULTS / f"{name}_exception.json").exists()
        return
    assert chk["pass"] is False
    ex = _json(f"{name}_exception.json")
    assert ex["basis_sha256"] == chk["basis_sha256"]
    assert (ex["min_row_top_km"], ex["max_rel_l2"], tuple(ex["peak_range"])) == (30.0, 0.02, (0.98, 1.02))
    assert ex["sub"] == 4 and ex["box_deg"] == 3.0 and ex["tol_km"] == 2.0
    assert ex["worst_corner_error_km"] == pytest.approx(chk["abs_dz_corners_km"]["max"], abs=1e-3)
    assert all(v >= 30.0 for v in ex["row_top_depth_km"].values())
    assert [p["patch_set"][0] for p in ex["patch_sets"]] == ["a", "b", "c", "d"]
    for p in ex["patch_sets"]:
        assert p["failing_units"] == ex["n_failing"]
        assert p["rel_l2_wet"] <= 0.02 and 0.98 <= p["peak_ratio_wet"] <= 1.02
    assert ex["rule1_rows_top_ge_30km"] and ex["rule2_rel_l2"] and ex["rule3_peak"] and ex["pass"]


def test_aleutian_bases_meet_exactly_at_155w():
    a = faults.load_basis("aleutians_r12")
    k = faults.load_basis("aleutians_kodiak_pws_r30")
    assert k.config.join_profile[1] == 205.0 == a.config.lon_end
    ca = a.n_cols - 1
    for ra in range(0, a.n_rows, 2):                           # rows k/12 = 5k/30 of the shared trace
        assert a.sources[a.index(ra, ca)].corners[1] == k.sources[k.index(ra * 5 // 2, 0)].corners[0]
    assert a.sources[a.index(a.n_rows - 1, ca)].corners[2] == k.sources[k.index(k.n_rows - 1, 0)].corners[3]


def test_japan_trench_shares_kuril_kamchatkas_first_profile():
    j = faults.load_basis("japan_trench_r18")
    kk = faults.load_basis("kuril_kamchatka_r14")
    assert j.config.lat_end == kk.config.lat_start == 41.0
    cj = j.n_cols - 1
    for rj, rk in ((0, 0), (9, 7)):                            # rows 9/18 = 7/14
        assert j.sources[j.index(rj, cj)].corners[1] == kk.sources[kk.index(rk, 0)].corners[0]
    assert j.sources[j.index(j.n_rows - 1, cj)].corners[2] == kk.sources[kk.index(kk.n_rows - 1, 0)].corners[3]


def _slab_or_skip(cfg):
    try:
        faults.verify_slab_pins(cfg)
        if cfg.join_zone is not None:
            faults.verify_slab_pins(faults.ZONES[cfg.join_zone])
    except (FileNotFoundError, OSError):
        pytest.skip("slab files not under raw/v2/slab2 (or raw/v2/mccrory2012)")
    return faults.load_slab(cfg, "dep")


@pytest.mark.parametrize("zone,name", sorted(M3_BASES.items()))
def test_m3_rebuild_from_the_slab_model_is_byte_identical(tmp_path, zone, name):
    cfg = faults.ZONES[zone]
    slab = _slab_or_skip(cfg)
    n_rows = 2 * faults.build_basis(slab, cfg).n_rows
    b = faults.build_basis(slab, cfg, n_rows=n_rows)
    out = tmp_path / "b.json"
    faults.write_basis(b, out)
    assert out.read_bytes() == faults.basis_path(name).read_bytes()


def test_kodiak_pws_join_profile_is_the_aleutians_last():
    cfg = faults.ALEUTIANS
    slab = _slab_or_skip(cfg)
    assert faults.end_profile(slab, cfg) == faults.ALEUTIANS_KODIAK_PWS.join_profile


def _synthetic_slab(trench: str) -> faults.SlabGrid:
    """A plane dipping 10 degrees away from the trench, 7 km deep at it, on a 0.05 degree grid near the equator."""
    d = 0.05
    lat = np.arange(-2.0, 2.0 + 1e-9, d)
    lon = np.arange(-2.0, 2.0 + 1e-9, d)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    km = {"east": -LO, "west": LO, "south": LA}[trench] * 111.195      # distance from x = 0, positive down dip
    v = 7.0 + np.tan(math.radians(10.0)) * (km + 111.195)              # the trench at -1 degree on the far side
    return faults.SlabGrid(v=v, lon0=float(lon[0]), lat0=float(lat[0]), d=d)


@pytest.mark.parametrize("trench", ["east", "west", "south"])
def test_contour_finds_the_depth_from_the_trench_side(trench):
    slab = _synthetic_slab(trench)
    lat, lon = faults.contour(slab, 30.0, trench)
    x = (30.0 - 7.0) / math.tan(math.radians(10.0)) / 111.195 - 1.0   # degrees from x = 0, down dip
    want = {"east": -x, "west": x, "south": x}[trench]
    got = lat if trench == "south" else lon
    assert np.all(np.isfinite(got)) and len(got) > 10
    assert np.allclose(got, want, atol=0.01)


def test_strike_is_interpolated_through_its_unit_vector():
    g = faults.SlabGrid(v=np.array([[359.0, 1.0], [359.0, 1.0]]), lon0=0.0, lat0=0.0, d=1.0)
    assert float(g.at(0.5, 0.5)) == pytest.approx(180.0)           # interpolating the angle itself: wrong
    assert abs(float(faults.angle_diff_deg(g.angle_at(0.5, 0.5), 0.0))) < 1e-9
    assert float(g.angle_at(0.0, 0.0)) == pytest.approx(359.0)
    assert float(g.angle_at(0.25, 0.75)) == pytest.approx(math.degrees(math.atan2(0.5 * math.sin(math.radians(1.0)),
                                                                                 math.cos(math.radians(1.0)))))
    assert np.isnan(g.angle_at(2.0, 0.5))
    assert float(faults.angle_diff_deg(1.0, 359.0)) == pytest.approx(2.0)
    assert float(faults.angle_diff_deg(359.0, 1.0)) == pytest.approx(-2.0)


def test_check_basis_strike_on_a_field_that_wraps_through_north():
    b = faults.load_basis("cascadia_r20")                         # strikes within about 40 degrees of north
    lats = np.array([c[0] for u in b.sources for c in u.corners])
    lons = np.array([c[1] for u in b.sources for c in u.corners])
    d = 0.05
    lat0, lon0 = math.floor(lats.min()) - 1.0, math.floor(lons.min()) - 1.0
    ny, nx = int((lats.max() + 1.0 - lat0) / d) + 2, int((lons.max() + 1.0 - lon0) / d) + 2
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    strike = np.where((ii + jj) % 2 == 0, 359.0, 1.0)              # a checkerboard of 359 and 1: north everywhere
    sg = faults.SlabGrid(v=strike, lon0=lon0, lat0=lat0, d=d)
    depth = faults.SlabGrid(v=np.full((ny, nx), 30.0), lon0=lon0, lat0=lat0, d=d)
    chk = faults.check_basis(b, depth, strike_grid=sg)
    # the checkerboard interpolates to within 1 degree of north: sin = sin(1) (1 - 2 fx)(1 - 2 fy)
    want = np.abs(faults.angle_diff_deg([u.strike for u in b.sources], 0.0))
    assert abs(chk["strike_minus_slab2_deg"]["max"] - float(want.max())) <= 1.0 + 1e-6
    assert chk["strike_minus_slab2_deg"]["max"] < 60.0          # interpolating the angle itself gives up to 180


def test_m3_superposition_composite_is_the_central_12_columns():
    sys.path.insert(0, str(faults.REPO_ROOT / "scripts"))
    import v2_build_greens as V

    assert list(V.composite_cols(faults.load_basis("kuril_kamchatka_r14"))) == list(range(60, 72))
    for name in M3_BASES.values():
        b = faults.load_basis(name)
        cols = list(V.composite_cols(b))
        c0 = max(0, (b.n_cols - 12) // 2)                      # every column of a basis narrower than 12
        assert cols == list(range(c0, min(b.n_cols, c0 + 12)))
        s = np.asarray(V.composite_slip(b))
        on = {(b.sources[k].row, b.sources[k].col) for k in np.nonzero(s)[0]}
        assert on == {(r, c) for r in range(round(5 * b.n_rows / 7)) for c in cols}


def test_mccrory_grid_reader_and_derived_dip(tmp_path):
    d = 0.0833
    rows = ["Longitude,Latitude,Depth_km"]                     # DS 633's layout: lon < 0, depth negative down
    for j in range(5):
        for i in range(6):
            lon, lat = -128.0 + i * d, 48.0 + j * d
            x = i * d * 111.195 * math.cos(math.radians(lat))  # km east of the first column
            rows.append(f"{lon:.4f},{lat:.4f},{-(7.0 + math.tan(math.radians(10.0)) * x):.6f}")
    p = tmp_path / "grid.txt"
    p.write_text("\n".join(rows) + "\n")
    g = faults.load_mccrory_xyz(p)
    assert (g.d, g.v.shape) == (0.0833, (5, 6))
    assert g.lon0 == pytest.approx(232.0) and g.lat0 == pytest.approx(48.0)
    assert g.v[0, 0] == pytest.approx(7.0) and np.all(np.diff(g.v, axis=1) > 0)   # positive down, deepening east
    dip = faults.derived_dip_strike(g, "dip").v[1:-1, 1:-1]
    strike = faults.derived_dip_strike(g, "str").v[1:-1, 1:-1]
    assert np.allclose(dip, 10.0, atol=0.05)
    assert np.all(np.abs(faults.angle_diff_deg(strike, 0.0)) < 0.5)                # dips east: strike north
    p.write_text("\n".join([*rows, "-127.9000,48.0000,-9.0"]) + "\n")             # off the 5' lattice
    with pytest.raises(ValueError):
        faults.load_mccrory_xyz(p)


def test_mccrory_pins_record_the_source_and_licence():
    pins = _json("mccrory2012_pins.json")
    assert pins["archive"]["url"] == "https://pubs.usgs.gov/ds/633/DS633_Data.zip"
    assert pins["doi"] == "10.3133/ds633" and "B09306" in pins["citation"]
    assert pins["licence"].startswith("Public domain")
    assert [f["member"] for f in pins["files"]] == [faults.MCCRORY_GRID]
    try:
        got = faults.verify_slab_pins(faults.CASCADIA_NORTH)
    except (FileNotFoundError, OSError):
        pytest.skip("McCrory grid not under raw/v2/mccrory2012")
    assert got == [{"name": f["name"], "sha256": f["sha256"]} for f in pins["files"]]


def _unit_vector(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


def test_cascadia_bases_meet_on_one_profile_without_gap_or_overlap():
    c = faults.load_basis("cascadia_r20")
    n = faults.load_basis(M3_BASES["cascadia_north"])
    assert n.config.join_zone == "cascadia" and n.config.lat_start == c.config.lat_end
    cc = c.n_cols - 1
    right = [c.sources[c.index(r, cc)].corners[1] for r in range(c.n_rows)] + [c.sources[c.index(c.n_rows - 1, cc)].corners[2]]
    left = [n.sources[n.index(r, 0)].corners[0] for r in range(n.n_rows)] + [n.sources[n.index(n.n_rows - 1, 0)].corners[3]]
    g = math.gcd(c.n_rows, n.n_rows)
    for k in range(g + 1):                                     # identical edges at every shared row fraction k/g
        assert right[k * c.n_rows // g] == left[k * n.n_rows // g]
    # both edges lie on the shared profile's great circle; every other corner of the north basis lies on one side of
    # it and every other corner of Cascadia's on the other: no gap, no overlap
    nrm = np.cross(_unit_vector(*right[0][:2]), _unit_vector(*right[-1][:2]))
    nrm /= np.linalg.norm(nrm)

    def side(p):
        return 6371.0 * math.asin(float(np.dot(nrm, _unit_vector(p[0], p[1]))))
    assert max(abs(side(p)) for p in right + left) < 0.01     # within 10 m of the line
    north = [side(p) for u in n.sources for k, p in enumerate(u.corners) if u.col > 0 or k in (1, 2)]
    south = [side(p) for u in c.sources for k, p in enumerate(u.corners) if u.col < cc or k in (0, 3)]
    s = math.copysign(1.0, float(np.median(north)))
    assert min(s * x for x in north) > 1.0 and min(-s * x for x in south) > 1.0


def test_cascadia_north_join_profile_is_the_cut_cascadias_last():
    slab = _slab_or_skip(faults.CASCADIA)
    assert faults.end_profile(slab, faults.CASCADIA) == faults.CASCADIA_NORTH.join_profile
