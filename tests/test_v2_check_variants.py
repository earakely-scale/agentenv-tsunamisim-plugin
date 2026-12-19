"""Check (b)'s variants (scripts/v2_final_error.py, lead's decisions of 2026-12-19): the W-phase-plane forecast and
the real-record scoring path."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import v2_final_error as FE
import v2_m1ps as P

from tsunamisim_core import dart as D1
from tsunamisim_v2 import dartsim, ffm
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import magstream as MS


def test_shallower_plane_picks_the_thrust_plane_from_either_nodal_plane():
    thrust = (200.0, 15.0, 95.0)
    aux = MS.aux_plane(*thrust)
    assert aux[1] > 60.0
    assert FE.shallower_plane(*thrust) == thrust
    back = FE.shallower_plane(*aux)
    assert back[1] == pytest.approx(15.0, abs=1e-6)
    assert (back[0] - 200.0 + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-6)


def test_plane_source_is_m1s_wphase_plane_rectangle():
    rel = {"mag": 8.6, "lat": 50.1, "lon": 157.3, "depth_km": 24.0, "strike": 218.0, "dip": 17.0, "rake": 93.0}
    sfs, meta = FE.plane_source(rel)
    ref, _ = P.rectangle(8.6, 50.1, 157.3, 24.0, 218.0, 17.0, 93.0)
    assert sfs == ref
    assert ffm.moment_nm(sfs, P.RIGIDITY_PA) == pytest.approx(P.mw_to_m0(8.6), rel=1e-9)
    assert meta["rake"] == 93.0
    # given the auxiliary plane, the same rectangle (up to the plane's round trip)
    sfs2, meta2 = FE.plane_source({**rel, **dict(zip(("strike", "dip", "rake"), MS.aux_plane(218.0, 17.0, 93.0),
                                                    strict=True))})
    assert meta2["dip"] == pytest.approx(17.0, abs=1e-6) and len(sfs2) == len(sfs)


def test_real_record_scoring_recovers_a_clean_wave():
    """A synthetic tide as the 15-min record, a 10-cm wave through dartsim.emulate (event mode by the TDA), scored
    as M1 scores a real record: the forecast that equals the signal gets a ratio near 1."""
    origin = 1.7e9
    tb = np.arange(origin - 3.5 * 86400.0, origin + 31 * 3600.0, 900.0)
    bg = [(float(t), 0.4 * math.sin(2 * math.pi * (t - origin) / (12.42 * 3600.0))) for t in tb]
    t_s = np.arange(2161) * 60.0
    sig = 0.10 * np.exp(-0.5 * ((t_s / 60.0 - 150.0) / 6.0) ** 2) * np.sin(2 * math.pi * (t_s / 60.0 - 150.0) / 20.0)
    sig[0] = 0.0
    noise = json.loads((ROOT / "data/v2/dartsim/noise_ar2.json").read_text())["pooled"]
    seismic = json.loads((ROOT / "data/v2/dartsim/seismic.json").read_text())
    built = dartsim.emulate(origin, 3000.0, 8.5, bg, origin + t_s, sig, noise, seismic, 7, seismic="off")
    assert built["samples"]
    meta = {"station": "99999", "name": "test", "owner": "", "licence": ""}
    rec = E.dart_doc("test", D1.iso(origin), meta, 40.0, 170.0, built, D1.LATENCY_S)
    rec["distance_km"] = 3000.0
    q, snr = FE.RealRecords.score(rec, sig, t_s, origin)
    assert q is not None and abs(q - 1.0) < 0.15
    assert snr
    q2, _ = FE.RealRecords.score(rec, 0.5 * sig, t_s, origin)
    assert q2 == pytest.approx(0.5 * q, rel=0.05)
