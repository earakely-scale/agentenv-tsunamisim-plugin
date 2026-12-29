"""Tier 2 (docs/v2/tier2.md): the GeoClaw source is the Tier-1 uplift, the file writers, gauge placement on the fine
patches, gauge resampling, the pairing metrics and the cost projection. No Clawpack needed."""

import json

import numpy as np
import pytest

from tsunamisim_v2 import faults, greens, tier2
from tsunamisim_v2.swe import Grid


@pytest.fixture(scope="module")
def basis():
    return faults.load_basis("kuril_kamchatka")


def test_dtopo_is_the_tier1_uplift(basis):
    """The instantaneous dtopo's last frame, on nodes that are also Tier-1 cell centres, is the Tier-1 uplift."""
    cfg = tier2.RunConfig()
    d = cfg.dtopo_arcmin / 60.0
    k = basis.index(2, 45)
    u = basis.sources[k]
    lon0, lat0 = d * np.floor((u.lon - 4.0) / d), d * np.floor((u.lat - 4.0) / d)
    n = round(8.0 / d)
    grid = Grid(z=np.full((n, n), -4000.0), lon0=lon0, lat0=lat0, d=d)
    js, is_, f = greens.unit_uplift(u, grid, 1.0, slip=3.0)
    dt = tier2.slip_dtopo([u], [3.0], cfg)
    assert dt["t"].tolist() == [0.0, 1.0]
    assert np.all(dt["dz"][0] == 0.0)
    glat = grid.lat0 + grid.d * np.arange(grid.ny)[js]
    glon = grid.lon0 + grid.d * np.arange(grid.nx)[is_]
    jj = np.round((glat - dt["lat"][0]) / d).astype(int)
    ii = np.round((glon - dt["lon"][0]) / d).astype(int)
    assert np.allclose(dt["lat"][jj], glat, atol=1e-9) and np.allclose(dt["lon"][ii], glon, atol=1e-9)
    near = (np.abs(glat - u.lat)[:, None] < 1.0) & (np.abs(glon - u.lon)[None, :] < 1.0)
    got = dt["dz"][1][np.ix_(jj, ii)]
    assert np.abs(f).max() > 0.1
    np.testing.assert_allclose(got[near], f[near], rtol=1e-5, atol=1e-5)


def test_timed_dtopo_ramps_to_the_instantaneous_field(basis):
    cfg = tier2.RunConfig()
    us = [basis.sources[basis.index(1, 44)], basis.sources[basis.index(1, 46)]]
    inst = tier2.slip_dtopo(us, [2.0, 4.0], cfg)
    timed = tier2.slip_dtopo(us, [2.0, 4.0], cfg, onsets_s=[0.0, 60.0], rise_s=20.0)
    assert timed["t"][1] - timed["t"][0] == cfg.frame_dt_s and timed["t"][-1] >= 80.0
    np.testing.assert_allclose(timed["dz"][-1], inst["dz"][-1], atol=1e-6)
    only_first = tier2.slip_dtopo(us[:1], [2.0], cfg)
    j0 = np.searchsorted(timed["lat"], only_first["lat"][0] - 1e-9)
    i0 = np.searchsorted(timed["lon"], only_first["lon"][0] - 1e-9)
    ny, nx = only_first["lat"].size, only_first["lon"].size
    at50 = timed["dz"][int(np.argmin(np.abs(timed["t"] - 50.0)))]       # first source done, second not started
    np.testing.assert_allclose(at50[j0:j0 + ny, i0:i0 + nx], only_first["dz"][-1], atol=1e-6)
    assert np.all(timed["dz"][0] == 0.0)


def test_horizontal_term_is_tier1s(basis):
    """With a depth grid, the instantaneous dtopo adds u_e dh/dx + u_n dh/dy: on nodes that are also cells of a 2'
    grid, exactly Tier 1's box_uplift term (the same Okada displacements and numpy's centred slopes)."""
    from tsunamisim_v2 import ffm, hindcast

    cfg = tier2.RunConfig()
    d = cfg.dtopo_arcmin / 60.0
    u = basis.sources[basis.index(2, 45)]
    lon0, lat0 = d * np.floor((u.lon - 5.0) / d), d * np.floor((u.lat - 5.0) / d)
    n = round(10.0 / d)
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    z = -4000.0 - 30.0 * xx + 10.0 * yy - 0.5 * xx * yy          # a sloping, twisted seafloor (no land)
    grid = Grid(z=z, lon0=lon0, lat0=lat0, d=d)
    vert = tier2.slip_dtopo([u], [3.0], cfg)
    hor = tier2.slip_dtopo([u], [3.0], cfg, horizontal_grid=grid)
    sf = faults.subfaults([u], [3.0])[0]
    jj = np.round((vert["lat"] - lat0) / d).astype(int)
    ii = np.round((vert["lon"] - lon0) / d).astype(int)
    js, is_ = slice(int(jj[0]) - 1, int(jj[-1]) + 2), slice(int(ii[0]) - 1, int(ii[-1]) + 2)
    t1 = hindcast.box_uplift([ffm.Subfault(**{k: getattr(sf, k) for k in ffm.Subfault.__dataclass_fields__})],
                             grid, js, is_, horizontal=True)
    t1v = hindcast.box_uplift([ffm.Subfault(**{k: getattr(sf, k) for k in ffm.Subfault.__dataclass_fields__})],
                              grid, js, is_, horizontal=False)
    term1 = (t1 - t1v)[1:-1, 1:-1]
    term2 = hor["dz"][-1].astype(np.float64) - vert["dz"][-1].astype(np.float64)
    inside = vert["dz"][-1] != 0.0               # the source's own box (+- dtopo_margin_deg); Tier 1 has no box
    assert np.abs(term1).max() > 0.01 and inside.mean() > 0.9
    np.testing.assert_allclose(term2[inside], term1[inside], rtol=1e-4, atol=1e-5)
    assert np.all(term2[~inside] == 0.0)
    with pytest.raises(ValueError):
        tier2.slip_dtopo([u], [3.0], cfg, onsets_s=[0.0], rise_s=10.0, horizontal_grid=grid)


def test_tt3_writers(tmp_path):
    lon = 150.0 + 0.5 * np.arange(4)
    lat = 40.0 + 0.5 * np.arange(3)
    z = np.arange(12, dtype=float).reshape(3, 4) - 6.0
    p = tmp_path / "t.tt3"
    tier2.write_topo_tt3(p, lon, lat, z)
    lines = p.read_text().splitlines()
    assert lines[0].split()[0] == "4" and lines[1].split()[0] == "3" and lines[2].split()[1] == "xlower"
    body = np.loadtxt(lines[6:])
    np.testing.assert_allclose(body, z[::-1])                        # north row first
    with pytest.raises(ValueError):
        tier2.write_topo_tt3(p, lon, 40.0 + 0.25 * np.arange(3), z)
    dt = {"lon": lon, "lat": lat, "t": np.array([0.0, 1.0]), "dz": np.stack([0 * z, z]).astype(np.float32)}
    q = tmp_path / "d.tt3"
    tier2.write_dtopo_tt3(q, dt)
    lines = q.read_text().splitlines()
    assert [ln.split()[1] for ln in lines[:9]] == ["mx", "my", "mt", "xlower", "ylower", "t0", "dx", "dy", "dt"]
    frames = np.loadtxt(lines[9:]).reshape(2, 3, 4)
    np.testing.assert_allclose(frames[1], z[::-1], rtol=1e-5)


def test_place_fine_skips_lakes_and_shallows():
    """A deep lake next to the gauge is not ocean-connected; the nearest connected node 5 m deep is chosen."""
    d = 0.01
    lon = 200.0 + d * np.arange(30)
    lat = 20.0 + d * np.arange(20)
    z = np.full((20, 30), 10.0)
    z[:, :10] = -100.0                                                # ocean to the west
    z[:, 10] = -3.0                                                   # a shallow strip
    z[9:12, 14:17] = -50.0                                            # a lake
    out = tier2.place_fine(lon, lat, z, glat=lat[10], glon=lon[15] - 360.0, min_depth_m=5.0)
    assert out["ok"] and out["lon"] == pytest.approx(lon[9]) and out["lat"] == pytest.approx(lat[10])
    assert out["depth_m"] == 100.0 and out["own_node_z_m"] == -50.0
    assert out["offset_km"] == pytest.approx(6 * d * tier2.KM_PER_DEG * np.cos(np.radians(lat[10])), rel=1e-3)
    assert tier2.place_fine(lon, lat, np.full((20, 30), 5.0), 20.1, 200.1, 5.0) == {"ok": False}


def test_resample_keeps_the_last_of_repeated_times():
    t = np.array([0.0, 10.0, 10.0, 20.0])
    x = np.array([0.0, 1.0, 3.0, 5.0])
    y = tier2.resample(t, x, np.array([-5.0, 5.0, 10.0, 15.0, 25.0, 55.0]))
    assert np.isnan(y[0]) and np.isnan(y[-1])
    np.testing.assert_allclose(y[1:5], [1.5, 3.0, 4.0, 5.0])


def test_pair_metrics_ratio_and_shift():
    t = np.arange(600.0)
    lin = np.where(t >= 100, np.sin((t - 100) / 8.0) * np.exp(-(t - 100) / 200.0), 0.0)
    nl = 1.25 * np.r_[np.zeros(3), lin[:-3]]
    m = tier2.pair_metrics(lin, nl, dt_s=60.0, horizon_s=599 * 60.0)
    assert m["ratio"] == pytest.approx(1.25, rel=1e-3)
    assert m["arrival_shift_min"] == 3.0
    assert m["first_wave_ratio"] == pytest.approx(1.25, rel=0.05)
    small = tier2.pair_metrics(1e-3 * lin, nl, dt_s=60.0)
    assert small["ratio"] is None and small["arrival_shift_min"] is None
    s = tier2.summarise_ratios([{"ratio": 1.0}, {"ratio": 1.5}, {"ratio": None}, {"ratio": 0.9}])
    assert s["n"] == 3 and s["median"] == 1.0 and s["within_20pct"] == pytest.approx(2 / 3)


def test_project_cost():
    flat = tier2.project_cost([(7.5, 1.0), (9.0, 1.0)], np.array([7.6, 8.0, 9.5]), n_episodes=320)
    assert flat["core_h_per_episode_mean"] == pytest.approx(1.0)
    assert flat["box_hours"] == pytest.approx(10.0) and flat["usd"] == pytest.approx(28.6)
    grow = tier2.project_cost([(8.0, 1.0), (9.0, 100.0)], np.array([7.0, 8.5, 10.0]))
    np.testing.assert_allclose(grow["core_h_per_episode_mean"], (1.0 + 10.0 + 100.0) / 3)
    rec = tier2.CostRecord(case="x", mw=8.0, threads=8, wall_s=1800.0, cpu_s=7200.0, max_rss_mb=1.0, sim_hours=36)
    assert rec.core_h() == 4.0 and rec.cpu_h() == 2.0 and rec.to_json()["core_h"] == 4.0


def test_parse_timing():
    log = """
Integration Time (stepgrid + BC + overhead)
Level           Wall Time (seconds)    CPU Time (seconds)   Total Cell Updates
  1                     2.524                 20.125            0.264E+08
  2                     5.156                 41.163            0.574E+08
total                  22.023                176.223            0.234E+09

All levels:
"""
    t = tier2.parse_timing(log)
    assert [x["level"] for x in t["levels"]] == [1, 2] and t["levels"][1]["cell_updates"] == 0.574e8
    assert t["total"]["cpu_s"] == 176.223
    assert tier2.parse_timing("nothing") == {"levels": []}


def test_read_gauge_txt_drops_a_partial_line(tmp_path):
    p = tmp_path / "gauge00001.txt"
    p.write_text("# header\n# more\n 01  0.0E+00  4.0E+03  0.0E+00\n 02  1.0E+01  4.0E+03  1.0E-03\n 02  2.0E+01  4.0E\n")
    lv, t, _h, e = tier2.read_gauge_txt(p)
    assert lv.tolist() == [1, 2] and t.tolist() == [0.0, 10.0] and e[-1] == 1e-3


def test_check_geoclaw_tree(tmp_path, monkeypatch):
    import hashlib

    f = tmp_path / tier2.GEOCLAW_PATCH["file"]
    f.parent.mkdir(parents=True)
    f.write_text("patched\n")
    h = hashlib.sha256(b"patched\n").hexdigest()
    with pytest.raises(RuntimeError, match="not the pinned"):
        tier2.check_geoclaw_tree(tmp_path)
    monkeypatch.setitem(tier2.GEOCLAW_BUILDS, h, "5.15.0")
    assert tier2.check_geoclaw_tree(tmp_path) == h
    assert tier2.geoclaw_build(h) == "5.15.0"
    assert tier2.geoclaw_build(tier2.GEOCLAW_PATCH["sha256_patched"]) == "5.14.0+topo0save"
    assert tier2.geoclaw_build(None).startswith("5.14.0 stock")
    monkeypatch.setitem(tier2.GEOCLAW_PATCH, "sha256_upstream", h)
    with pytest.raises(RuntimeError, match="unpatched"):
        tier2.check_geoclaw_tree(tmp_path)


def test_tt3_roundtrip_and_coarsen(tmp_path):
    d = 1.0 / 240.0
    lon = 140.0 + d / 2 + d * np.arange(16)          # 15" nodes as the ERDDAP patches lie (cell centres)
    lat = 35.0 + d / 2 + d * np.arange(8)
    z = np.add.outer(np.arange(8.0), 10.0 * np.arange(16.0)) - 50.0
    p = tmp_path / "p.tt3"
    tier2.write_topo_tt3(p, lon, lat, z, fmt="%.3f")
    lo, la, zz = tier2.read_topo_tt3(p)
    assert np.allclose(lo, lon) and np.allclose(la, lat) and np.allclose(zz, z)
    clo, cla, cz = tier2.coarsen_cells(lon, lat, z, 1.0 / 60.0, 110.0, -62.0)
    assert clo.shape == (4,) and cla.shape == (2,)
    assert np.allclose(clo, 140.0 + (np.arange(4) + 0.5) / 60.0)
    assert np.allclose(cla, 35.0 + (np.arange(2) + 0.5) / 60.0)
    assert np.isclose(cz[0, 0], z[:4, :4].mean()) and np.isclose(cz[1, 3], z[4:8, 12:16].mean())


def _pilot_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "v2_tier2_pilot.py"
    spec = importlib.util.spec_from_file_location("v2_tier2_pilot_t", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_project_bank_zone_factor_and_sgn(tmp_path):
    """The bank projection: the reference zone's curve, another zone scaled by its runs over the curve, SGN priced by
    the SGN / SWE ratio of the same episode."""
    import argparse
    import json

    P = _pilot_script()
    ok = {"notes": {"returncode": 0, "complete": True}}

    def row(case, season, index, mw, core_h, bouss=False):
        return {"case": case, "kind": "episode", "mw": mw, "bouss": bouss, "season": season, "index": index,
                "hours": 33.0, "kinematic": False, "geoclaw_build": "5.15.0", "cost": {**ok, "core_h": core_h}}

    rep = {"cases": [row("b_1", "ref", 1, 7.6, 10.0), row("b_2", "ref", 2, 8.6, 40.0),
                     row("b_3", "oth", 3, 7.6, 20.0), row("b_4", "oth", 4, 8.6, 80.0),
                     row("b_1_sgn", "ref", 1, 7.6, 30.0, bouss=True),
                     {**row("b_5", "ref", 5, 8.0, 99.0), "geoclaw_build": "5.14.0+topo0save"}]}
    (tmp_path / "r.json").write_text(json.dumps(rep))
    for s in ("ref", "oth"):
        eps = [{"index": i, "mw": 7.6 if i % 2 else 8.6} for i in range(10)]
        (tmp_path / f"{s}.json").write_text(json.dumps({"season": s, "episodes": eps}))
    a = argparse.Namespace(reports=[str(tmp_path / "r.json")], bank_episodes=[str(tmp_path / f"{s}.json")
                           for s in ("ref", "oth")], ref_season="ref", per_zone=[4], sgn_share=[0.0, 0.5],
                           out=str(tmp_path / "p.json"))
    P.cmd_project(a)
    out = json.loads((tmp_path / "p.json").read_text())
    assert out["zone_factor"] == pytest.approx({"ref": 1.0, "oth": 2.0})
    assert out["sgn_over_swe"] == pytest.approx(3.0)
    o = out["options"]["n4_sgn0"]
    assert o["zones"]["ref"]["core_h"] == pytest.approx(2 * 10.0 + 2 * 40.0)
    assert o["zones"]["oth"]["core_h"] == pytest.approx(2 * (2 * 10.0 + 2 * 40.0))
    assert out["options"]["n4_sgn0.5"]["core_h"] == pytest.approx(o["core_h"] * 2.0)


def test_run_complete_needs_the_end_time():
    """AMRClaw stops with status 0 on 'free list full': only reaching the end time counts as complete."""
    log = (" AMRCLAW: level  1  CFL = .750E+00  dt = 0.5888E+02  final t = 0.497647E+05\n"
           " AMRCLAW: level  1  CFL = .750E+00  dt = 0.5888E+02  final t = 0.498825E+05\n  free list full with  5000 items\n")
    assert tier2.last_sim_time(log) == pytest.approx(49882.5)
    assert not tier2.run_complete(log, 34.3, 0)
    done = log + " AMRCLAW: level  1  CFL = .750E+00  dt = 0.4E+02  final t = 0.123480E+06\n"
    assert tier2.run_complete(done, 34.3, 0)
    assert not tier2.run_complete(done, 34.3, 1)
    assert tier2.last_sim_time("no steps") is None


def test_amr_free_list_check(tmp_path):
    f = tmp_path / tier2.AMR_LFDIM_PATCH["file"]
    f.parent.mkdir(parents=True)
    f.write_text("module amr_module\n    integer, parameter :: lfdim=5000\nend module\n")
    assert tier2.amr_lfdim(tmp_path)[0] == 5000
    with pytest.raises(RuntimeError, match="lfdim 5000"):
        tier2.check_amr_tree(tmp_path)
    f.write_text(f"module amr_module\n    integer, parameter :: lfdim = {tier2.AMR_LFDIM}\nend module\n")
    n, h = tier2.check_amr_tree(tmp_path)
    assert n == tier2.AMR_LFDIM and len(h) == 64


def test_run_config_json_round_trip():
    cfg = tier2.RunConfig(ratios=(10, 2, 4), checkpt_times=(14400.0,), max1d=120, cfl=0.9)
    back = tier2.RunConfig.from_json(json.loads(json.dumps(cfg.to_json())))
    assert back == cfg
