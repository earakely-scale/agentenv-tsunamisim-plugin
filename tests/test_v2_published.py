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


def test_repository_manifest_only_redistributable_and_complete():
    man = json.loads(published.MANIFEST.read_text())
    assert man["sources"]
    for s in man["sources"]:
        assert s["redistribution"].startswith("allowed"), s["id"]
        assert s["licence"] and s["licence_text"] and s["citation"] and s["role"] in ("m1a", "sensitivity")
        assert s["kind"] in ("fsp", "eta_grid") and s["in_sample_source"]
        assert s["in_sample_darts"] is None or all(re.fullmatch(r"\d{5}", d) for d in s["in_sample_darts"])
        names = {f["name"] for f in s["files"]}
        assert s["source_file"] in names
        for f in s["files"]:
            assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["path"].startswith("raw/v2/published/")
            assert "url" in f or f.get("from_zip") in names
            assert "equake-rc" not in f.get("url", "")           # SRCMOD terms are pending: never in the repo


@pytest.mark.skipif(not (REPO / "raw/v2/published/2025-07-29-kamchatka").exists(),
                    reason="published sources not fetched (scripts/v2_m1a.py fetch)")
def test_kamchatka_published_model_parses_with_paper_moment():
    src = next(s for s in published.load_sources(include_pending=False) if s["role"] == "m1a" and s["kind"] == "fsp")
    sfs = published.subfaults(src)
    assert len(sfs) == 465
    # the FSP header's moment uses a layered rigidity; 40 GPa throughout gives about 13 % less
    assert 0.8 < ffm.moment_nm(sfs) / src["paper_values"]["Mo_Nm"] < 0.95
