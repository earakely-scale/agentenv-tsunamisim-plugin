"""V2 M1a/M1b: published-source manifest, SRCMOD-style FSP reading, first-wave peaks, log-ratio statistics."""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_v2 import ffm, published
from tsunamisim_v2.swe import Grid

REPO = Path(__file__).resolve().parents[1]

# SRCMOD's own layout: top-centre rows, several spaces in the column header, no RAKE column (header rake applies)
FSP_TOP = """% Event : test
% Mech : STRK = 200.0		DIP = 10.0		RAKE = 95.0	Htop = 0.0 km
% Invs :  Dx  =  20.00 km 	Dz  = 10.00 km
%   Coordinates are given for top-center of each subfault or segment: |'|
% SEGMENT #  1:  STRIKE =  200.0 deg       DIP =  10.0 deg
%                   LEN  =  40.00 km       WID =  10.00 km
%		      Dx =   20.00 km       Dz = 10.00 km
%    LAT     LON     X==EW     Y==NS     Z     SLIP
   10.0000  150.0000   0.0  0.0    2.0000    1.5000
   10.1690  150.0620   0.0  0.0    2.0000    0.5000
% SEGMENT #  2:  STRIKE =  200.0 deg       DIP =  20.0 deg
%                   LEN  =  20.00 km       WID =  20.00 km
%		      Dx =   20.00 km       Dz = 20.00 km
%    LAT     LON     X==EW     Y==NS     Z     SLIP
   10.0300  149.9200   0.0  0.0    5.0000    2.0000
"""


def test_top_centre_rows_moved_half_a_width_down_dip():
    sfs = ffm.parse_fsp(FSP_TOP)
    assert len(sfs) == 3 and all(s.rake == 95.0 for s in sfs)
    s = sfs[0]
    assert s.depth_km == pytest.approx(2.0 + 5.0 * math.sin(math.radians(10.0)), abs=1e-12)
    # 5 km down dip = 5 cos(10) km horizontally towards azimuth 290 (strike + 90)
    h = 5.0 * math.cos(math.radians(10.0))
    deg = 180.0 / (math.pi * 6371.0)
    assert s.lat - 10.0 == pytest.approx(h * math.cos(math.radians(290.0)) * deg, abs=1e-12)
    assert s.lon - 150.0 == pytest.approx(h * math.sin(math.radians(290.0)) * deg / math.cos(math.radians(10.0)),
                                          abs=1e-12)
    assert sfs[2].depth_km == pytest.approx(5.0 + 10.0 * math.sin(math.radians(20.0)), abs=1e-12)
    assert sfs[2].width_km == 20.0 and sfs[0].length_km == 20.0


def test_centre_rows_fix_leaves_declared_segments_alone():
    sfs = ffm.parse_fsp(FSP_TOP, centre_rows_dz_km=10.0)
    assert (sfs[0].lat, sfs[0].lon, sfs[0].depth_km) == (10.0, 150.0, 2.0)
    assert sfs[2].depth_km == pytest.approx(5.0 + 10.0 * math.sin(math.radians(20.0)), abs=1e-12)


def test_header_rake_required_without_rake_column():
    with pytest.raises(ValueError):
        ffm.parse_fsp(FSP_TOP.replace("RAKE = 95.0", "RK = 95.0"))


def test_fw_peak_recovers_shift_and_ratio():
    n = 300
    t = np.arange(n, dtype=float)
    on = 100
    mod = np.where(t >= on, np.sin(2 * np.pi * (t - on) / 30.0) * np.exp(-(t - on) / 40.0), 0.0)
    obs = np.full(n, np.nan)
    obs[3:] = 2.0 * mod[:-3]                       # observed wave twice as large and 3 min late
    r = published.fw_peak(obs, mod, on)
    assert r["fw_lag_min"] == 3 and r["fw_coverage"] == 1.0
    assert r["fw_ratio"] == pytest.approx(0.5, rel=1e-12)
    gappy = obs.copy()
    gappy[on: on + 20] = np.nan                    # half the window missing: not usable
    assert published.fw_peak(gappy, mod, on)["fw_ratio"] is None


def test_ratio_stats_bias_and_scatter():
    a, b, e = 0.1, -0.5, 0.1
    rows = [{"event": "A", "r": math.exp(a + e)}, {"event": "A", "r": math.exp(a - e)},
            {"event": "B", "r": math.exp(b + e)}, {"event": "B", "r": math.exp(b - e)}]
    s = published.ratio_stats(rows, key="r")
    assert s["n"] == 4 and s["n_events"] == 2
    assert s["bias_exp_mean_ln"] == pytest.approx(math.exp((a + b) / 2))
    assert s["sigma_within_event"] == pytest.approx(e * math.sqrt(2.0))
    assert s["sigma_between_event"] == pytest.approx(math.sqrt((a - b) ** 2 / 2 - e ** 2))
    x = np.log([r["r"] for r in rows])
    assert s["sigma_ln"] == pytest.approx(float(np.std(x, ddof=1)))
    assert s["within_20pct"] == 1 and s["within_50pct"] == 4     # ratios 1.22, 1.00, 0.67, 0.55


def test_eta_on_grid_bilinear_and_longitude_convention():
    lons = np.round(np.arange(-72.0, -69.99, 0.25), 6)          # western-hemisphere longitudes
    lats = np.round(np.arange(-22.0, -17.99, 0.25), 6)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    eta = 0.3 * LA + 0.1 * LO                                     # linear: bilinear is exact
    grid = Grid(z=-np.ones((60, 60)), lon0=285.0, lat0=-24.0, d=0.1)
    out = published.eta_on_grid(lons, lats, eta, grid)
    glat, glon = grid.lats(), grid.lons()
    j = int(np.argmin(np.abs(glat + 20.0)))
    i = int(np.argmin(np.abs(glon - 289.0)))                    # 289 E = 71 W
    assert out[j, i] == pytest.approx(0.3 * glat[j] + 0.1 * (glon[i] - 360.0), abs=1e-9)
    assert out[0, 0] == 0.0                                       # outside the source extent


def test_read_eta_grid_round_trip(tmp_path):
    p = tmp_path / "src.txt"
    rows = [f"{lo:.6f},{la:.6f},{lo * la:.6f}" for lo in (-71.5, -71.0) for la in (-21.0, -20.5, -20.0)]
    p.write_text("\n".join(rows) + "\n")
    lons, lats, eta = published.read_eta_grid(p)
    assert list(lons) == [-71.5, -71.0] and list(lats) == [-21.0, -20.5, -20.0]
    assert eta[2, 1] == pytest.approx(-71.0 * -20.0)
    p.write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError):
        published.read_eta_grid(p)


def test_mean_rake_is_circular():
    base = {"lat": 0.0, "lon": 0.0, "depth_km": 10.0, "strike": 0.0, "dip": 10.0, "length_km": 10.0,
            "width_km": 10.0, "t_rup_s": 0.0, "rise_s": 0.0, "segment": 1}
    sfs = [ffm.Subfault(slip_m=1.0, rake=170.0, **base), ffm.Subfault(slip_m=1.0, rake=-170.0, **base)]
    assert abs(abs(published.mean_rake(sfs)) - 180.0) < 1e-9


def test_manifest_complete_with_licence_or_terms():
    man = json.loads(published.MANIFEST.read_text())
    assert man["sources"]
    assert {s["event_id"] for s in man["sources"] if s["role"] == "m1a"} >= {
        "2025-07-29-kamchatka", "2014-04-01-iquique", "2011-03-11-tohoku", "2010-02-27-maule"}
    for s in man["sources"]:
        assert s["licence"] and s["citation"] and s["role"] in ("m1a", "sensitivity", "prospective") and s["redistribution"]
        if s["licence_explicit"]:
            assert s["licence_text"], s["id"]
        else:                                       # no licence stated: terms quoted, maintainer's decision recorded
            assert s["terms_text"] and "maintainer's decision of 2026-12-18" in s["licence"], s["id"]
        assert s["kind"] in ("fsp", "eta_grid") and s["in_sample_source"]
        assert s["in_sample_darts"] is None or all(re.fullmatch(r"\d{5}", d) for d in s["in_sample_darts"])
        names = {f["name"] for f in s["files"]}
        assert s["source_file"] in names
        for f in s["files"]:
            assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"])
            assert "url" in f or f.get("from_zip") in names
            if f["bundled"]:
                assert f["path"].startswith("data/v2/published/")
            else:
                assert f["cache_path"].startswith("raw/v2/published/") and f["why_not_bundled"]
        assert next(f for f in s["files"] if f["name"] == s["source_file"])["bundled"]


def test_bundled_source_files_match_their_pins():
    """Decision D4: everything a run reads is in the repository, byte for byte as published."""
    total, seen = 0, set()
    for s in published.load_sources():
        for f in s["files"]:
            if f["bundled"] and f["path"] not in seen:
                seen.add(f["path"])
                p = REPO / f["path"]
                assert p.stat().st_size == f["bytes"] and published.sha256_file(p) == f["sha256"], f["path"]
                total += f["bytes"]
    assert 6.5e6 < total < 7.2e6                    # about 6.9 MB with Sand Point's H0 (5.2 MB): keep data/v2 small


def test_sand_point_h0_parses_as_a_sea_surface_grid():
    """Prospective option A (docs/v2/m1-prospective.md): Santellanes et al.'s H0, whitespace-separated."""
    src = next(s for s in published.load_sources() if s["role"] == "prospective")
    _, _, eta = published.read_eta_grid(published.file_path(src, src["source_file"]))
    assert eta.shape == (428, 428) and abs(float(eta.max()) - 1.41378) < 1e-6 and abs(float(eta.min()) + 1.18888) < 1e-6
    assert src["in_sample_darts"] == ["46402", "46409", "46414"] and not src["horizontal"]


def test_kamchatka_published_model_parses_with_paper_moment():
    src = next(s for s in published.load_sources() if s["role"] == "m1a" and s["kind"] == "fsp")
    sfs = published.subfaults(src)
    assert len(sfs) == 465
    # the FSP header's moment uses a layered rigidity; 40 GPa throughout gives about 13 % less
    assert 0.8 < ffm.moment_nm(sfs) / src["paper_values"]["Mo_Nm"] < 0.95


# ------------------------------------------------------------------ round-4 ladder pieces

def test_kajiura_uniform_depth_mode_and_limits():
    from tsunamisim_v2 import kajiura

    ny, nx, d = 64, 64, 2000.0
    y = np.arange(ny)[:, None] * d * np.ones((1, nx))
    lam = 16 * d                                   # periodic in the box: exact Fourier mode
    f = np.cos(2 * np.pi * y / lam)
    h = 3000.0
    got = kajiura.filter_uniform(f, h, d, d, pad=0)
    assert np.allclose(got, f / np.cosh(2 * np.pi / lam * h), atol=1e-12)
    bump = np.exp(-(((np.arange(ny) - 32)[:, None] ** 2 + (np.arange(nx) - 32)[None, :] ** 2) / 50.0))
    assert np.allclose(kajiura.kajiura_filter(bump, np.zeros((ny, nx)), d, d), bump)       # land: unchanged
    deep = kajiura.kajiura_filter(bump, np.full((ny, nx), 4000.0), d, d)
    assert deep.max() < bump.max() and abs(deep.sum() - bump.sum()) < 1e-6 * bump.sum()   # smoother, same volume
    mid = kajiura.kajiura_filter(bump, np.full((ny, nx), 3000.0), d, d)                   # between levels 2400, 3200
    lo = kajiura.filter_uniform(bump, 2400.0, d, d)
    hi = kajiura.filter_uniform(bump, 3200.0, d, d)
    w = np.log(3000 / 2400) / np.log(3200 / 2400)
    assert np.allclose(mid, (1 - w) * lo + w * hi)


def test_kinematic_source_ramps_to_static_and_forces_solver():
    from tsunamisim_v2 import hindcast, swe

    ny, nx = 40, 50
    z = np.full((ny, nx), -4000.0)
    grid = swe.Grid(z=z, lon0=150.0, lat0=30.0, d=0.1)
    fields = np.zeros((2, 10, 10))
    fields[0, 4:6, 4:6] = 1.0
    fields[1, 2:4, 6:8] = -0.5
    ks = hindcast.KinematicSource(slice(10, 20), slice(10, 20), fields, np.array([0.0, 30.0]), np.array([20.0, 0.0]))
    assert ks.t_end_s == 30.0
    assert np.allclose(ks.uplift(10.0), 0.5 * fields[0]) and np.allclose(ks.uplift(31.0), fields.sum(0))
    tot = np.zeros((10, 10))
    for t0 in np.arange(0.0, 40.0, 7.0):
        tot += ks.increment(t0, t0 + 7.0)[2]
    assert np.allclose(tot, fields.sum(0))
    model = swe.LinearSWE(grid, open_boundary=False, dt=5.0)
    model.set_initial(ks.initial((ny, nx)))
    v0 = model.volume()
    model.run(60.0, [], out_dt_s=5.0, track_max=False, forcing=ks)
    added = float(np.sum(fields.sum(0) * model.area[10:20, 10:20]))
    assert abs(model.volume() - v0 - added) < 1e-9 * abs(v0 + added) + 1e-6    # closed basin: the volume forced in stays


def test_dispersion_relations_and_delay():
    om = np.array([2 * np.pi / 600.0, 2 * np.pi / 1800.0])
    h = 4000.0
    k = published.k_physical(om, h)
    assert np.allclose(om ** 2, published.G * k * np.tanh(k * h))
    kn = published.k_numerical(om, h, 1e-3, 1000.0, 1000.0, 0.0)      # fine grid, tiny dt: non-dispersive
    assert np.allclose(kn, om / np.sqrt(published.G * h), rtol=1e-3)
    # a pulse delayed by physical dispersion over 5000 km: its peak drops and its high frequencies arrive later
    t = np.arange(600) * 60.0
    pulse = np.exp(-((t - 6000.0) / 400.0) ** 2)
    path_h, ds = np.full(100, h), np.full(100, 50e3)
    fn = lambda w: published.dispersion_delay(w, path_h, ds, np.full(100, 7000.0), 7400.0, np.zeros(100), 10.0)
    out = published.apply_delay(pulse, 60.0, fn)
    assert out.max() < pulse.max() and abs(out.sum() - pulse.sum()) < 1e-6 * pulse.sum()
    zero = published.apply_delay(pulse, 60.0, lambda w: np.zeros_like(w))
    assert np.allclose(zero, pulse)
    lat, _lon, dss, th = published.great_circle_path(0.0, 150.0, 0.0, 160.0, n=10)
    assert np.allclose(lat, 0.0) and np.allclose(th, 0.0) and abs(dss.sum() - 6371e3 * np.radians(10.0)) < 1.0


def test_despike_and_clean_first_wave():
    t = np.arange(400, dtype=float)
    wave = 0.1 * np.exp(-((t - 215.0) / 6.0) ** 2)
    obs = wave + 0.0002 * t                       # a drift (residual tide)
    obs[230] = -0.3                               # a one-minute glitch
    ds = published.despike(obs)
    assert np.isnan(ds[230]) and np.isfinite(ds[200:229]).all()        # the wave itself survives
    raw = published.fw_peak(obs, wave, 210)
    clean = published.fw_peak_clean(obs, wave, 210)
    assert raw["fw_ratio"] < 0.5                                       # the glitch dominates the raw peak
    assert abs(clean["fwc_ratio"] - 1.0) < 0.05 and clean["fwc_baseline"] == "pre-arrival line"


def test_clean_window_and_acf_times():
    rng = np.random.default_rng(3)
    n = 600
    t = np.arange(n, dtype=float)
    obs = 0.001 * t + 0.05                           # drift, then a wave from sample 300 and one spike
    obs[300:] += 0.2 * np.sin(2 * np.pi * (t[300:] - 300) / 20.0)
    obs[350] += 1.0
    o, kind = published.clean_window(obs, 290, 400)
    assert kind == "pre-window line" and np.isnan(o[350 - 290])
    assert np.allclose(o[:10], 0.0, atol=1e-9)       # baseline: the pre-window line, extrapolated
    phi = 0.8                                        # AR(1): autocorrelation phi**k, e-folding -1/ln(phi) = 4.48
    x = np.zeros(20000)
    e = rng.normal(size=x.size)
    for i in range(1, x.size):
        x[i] = phi * x[i - 1] + e[i]
    x[::97] = np.nan                                 # gaps are skipped pairwise
    tt = published.acf_times(x, 50)
    assert abs(tt["efold"] - (-1.0 / np.log(phi))) < 0.4
    assert tt["zero"] is None or tt["zero"] > 10
    s = np.sin(2 * np.pi * np.arange(2000) / 40.0)   # a sine of period 40: first zero at 10
    assert abs(published.acf_times(s)["zero"] - 10.0) < 0.3
