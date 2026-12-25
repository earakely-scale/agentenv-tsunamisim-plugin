"""V3 M3: the behaviour track (cost.py) and its gates (gates.py).

Gate 1: with behaviour fixed to V1's curve, the track reproduces v1c-1 exactly. Gate 2: under the track (model B
in JP zones, V1's inputs in US zones), a zone's life-safety cost does not rise when a product comes earlier, is
higher, or is not cancelled prematurely."""

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_core.scoring import score_products
from tsunamisim_v3 import behaviour as B
from tsunamisim_v3 import cost as K
from tsunamisim_v3 import gates as G
from tsunamisim_v3 import municipal as M

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def zones():
    return K.load_zones(ROOT)


@pytest.fixture(scope="module")
def events():
    return {e["event_id"]: e for e in G.load_events(ROOT)}


@pytest.fixture(scope="module")
def params_b():
    """v3b-1's parameters if pinned, else v3b-0's with the municipal-1 rule at cover-preserving receipt."""
    if B.PARAMS_V3B1_PATH.exists():
        return B.load_params(B.PARAMS_V3B1_PATH)
    p0 = B.load_params(B.PARAMS_PATH)
    g2 = M.receipt_given_cover(p0.cover[2], 0.33, 2)
    return replace(p0, order_rule="municipal-1", order_receipt=(0.0, g2, g2, p0.cover[3]))


def test_v1fixed_reproduces_v1c1_exactly():
    res = G.exactness(ROOT, n_random=20)
    assert res["episodes"] >= 29 * 5
    assert res["differ"] == 0, res["examples"]


def test_v1fixed_idle_and_skill_match_v1(zones, events):
    ev = events["2011-03-11-tohoku"]
    st = K.TrackSettings(behaviour="v1fixed")
    r = K.score_products_v3(zones, ev["truth"], ev["operator"], ev["t0"], ev["horizon"], ev["origin"], settings=st)
    idle = score_products(zones, ev["truth"], [], ev["t0"], ev["horizon"])
    assert r["behaviour_track"]["C"] == r["C"]
    assert r["behaviour_track"]["C_idle"] == idle["C"]


def _miss(zones, ev, prods_by_zone, params, n=4000, b_regions=("JP",)):
    prods, j = [], 0
    for zid, seq in prods_by_zone.items():
        for m, lv in seq:
            prods.append({"seq": j, "t": ev["origin"] + 60.0 * m, "levels": {zid: lv}})
            j += 1
    st = K.TrackSettings(n_per_zone=n, b_regions=b_regions)
    r = K.behaviour_track(zones, ev["truth"], prods, ev["t0"], ev["horizon"], ev["origin"], params, st)
    return r


def test_track_b_runs_and_reports_diagnostics(zones, events, params_b):
    ev = events["2025-07-29-kamchatka"]
    r = _miss(zones, ev, {"JP-SANRIKU": [(10.0, 2)], "HI-HONOLULU": [(60.0, 2), (900.0, 0)]}, params_b)
    d = r["zones_B"]["JP-SANRIKU"]
    assert 0.0 < d["evacuated_share"] < 1.0 and d["evacuee_hours"] > 0
    assert r["per_zone"]["JP-SANRIKU"]["behaviour"] == "B"
    assert r["life_safety"] == r["miss"] and r["C"] == pytest.approx(r["miss"] + r["fa"], abs=2e-9)


def test_us_zones_keep_v1_inputs_unless_asked(zones, events, params_b):
    """Decision B2 (2026-12-24): US zones keep V1's inputs until Hawaii DOT's data can calibrate the shadow load;
    b_regions=("JP", "US") runs them under model B as a sensitivity."""
    ev = events["2025-07-29-kamchatka"]
    prods = {"JP-SANRIKU": [(10.0, 2)], "HI-HONOLULU": [(60.0, 2), (900.0, 0)]}
    r = _miss(zones, ev, prods, params_b)
    assert r["per_zone"]["HI-HONOLULU"]["behaviour"] == "v1fixed" and "HI-HONOLULU" not in r["zones_B"]
    assert r["b_regions"] == ["JP"]
    v1 = K.behaviour_track(zones, ev["truth"], [{"seq": 0, "t": ev["origin"] + 3600.0, "levels": {"HI-HONOLULU": 2}},
                                                {"seq": 1, "t": ev["origin"] + 54000.0, "levels": {"HI-HONOLULU": 0}}],
                           ev["t0"], ev["horizon"], ev["origin"], settings=K.TrackSettings(behaviour="v1fixed"))
    assert r["per_zone"]["HI-HONOLULU"] == v1["per_zone"]["HI-HONOLULU"]
    rb = _miss(zones, ev, prods, params_b, b_regions=("JP", "US"))
    assert rb["per_zone"]["HI-HONOLULU"]["behaviour"] == "B" and rb["zones_B"]["HI-HONOLULU"]["evacuee_hours"] > 0
    with pytest.raises(ValueError):
        K.TrackSettings(b_regions=("JP", "INTL"))


@pytest.mark.parametrize("eid,zone", [("2025-07-29-kamchatka", "JP-SANRIKU"), ("2011-03-11-tohoku", "JP-SANRIKU"),
                                      ("2025-07-29-kamchatka", "JP-KII"), ("2025-07-29-kamchatka", "HI-HILO")])
def test_monotonicity_small(zones, events, params_b, eid, zone):
    ev = events[eid]
    earlier = [_miss(zones, ev, {zone: [(m, 2)]}, params_b)["per_zone"][zone]["miss"] for m in (3.0, 30.0, 120.0)]
    higher = [_miss(zones, ev, {zone: [(10.0, lv)]}, params_b)["per_zone"][zone]["miss"] for lv in (3, 2, 1, 0)]
    assert all(b >= a for a, b in itertools.pairwise(earlier)), earlier
    assert all(b >= a for a, b in itertools.pairwise(higher)), higher


def test_cells_and_lethality_replace_the_m_based_life_safety(zones, events, params_b):
    ev = events["2025-07-29-kamchatka"]
    cells = {"JP-SANRIKU": [K.Cell(population=1000.0, t_flood_min=600.0, depth_m=2.0, stratum="std"),
                            K.Cell(population=500.0, t_flood_min=650.0, depth_m=6.0, stratum="ext")]}

    def leth(d, u):
        return np.clip(d / 10.0, 0.0, 1.0)

    st = K.TrackSettings(n_per_zone=4000)
    prods = [{"seq": 0, "t": ev["origin"] + 600.0, "levels": {"JP-SANRIKU": 3}}]
    none = K.behaviour_track(zones, ev["truth"], [], ev["t0"], ev["horizon"], ev["origin"], params_b, st,
                             cells=cells, lethality=leth)
    warned = K.behaviour_track(zones, ev["truth"], prods, ev["t0"], ev["horizon"], ev["origin"], params_b, st,
                               cells=cells, lethality=leth)
    # With no product nobody in a far-field zone leaves: deaths = sum P L.
    assert none["zones_B"]["JP-SANRIKU"]["cell_deaths"] == pytest.approx(1000 * 0.2 + 500 * 0.6, rel=1e-9)
    assert 0 < warned["zones_B"]["JP-SANRIKU"]["cell_deaths"] < none["zones_B"]["JP-SANRIKU"]["cell_deaths"]
    plain = K.behaviour_track(zones, ev["truth"], prods, ev["t0"], ev["horizon"], ev["origin"], params_b, st)
    other = [z for z in warned["per_zone"] if z != "JP-SANRIKU"]
    assert all(warned["per_zone"][z] == plain["per_zone"][z] for z in other)
    with pytest.raises(ValueError):
        K.behaviour_track(zones, ev["truth"], prods, ev["t0"], ev["horizon"], ev["origin"], params_b, st,
                          cells=cells)
    with pytest.raises(ValueError):
        K.behaviour_track(zones, ev["truth"], prods, ev["t0"], ev["horizon"], ev["origin"], params_b, st,
                          cells=cells, lethality=lambda d, u: d)
    with pytest.raises(ValueError):
        K.Cell(population=1.0, t_flood_min=1.0, depth_m=1.0, stratum="beach")


def test_track_settings_validate():
    with pytest.raises(ValueError):
        K.TrackSettings(behaviour="C")
    with pytest.raises(ValueError):
        K.TrackSettings(miss_norm="relative")
