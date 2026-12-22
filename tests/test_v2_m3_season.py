"""M3 zones in the season generator and the real-day pool: a store's unit count names its zone (prior parameter
file and basis), each zone reads its own real-day stations file, and the continuous refinement refuses a zone of two
bases."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fixtures import v2_season_toy as T

from tsunamisim_v2 import faults, prior
from tsunamisim_v2 import realday as R

GEN = T.load_script("v2_generate_season")
RD = T.load_script("v2_fetch_realdays")

# zone (prior parameter file) -> (basis, unit sources)
EXPECTED = {
    "kuril_kamchatka": ("kuril_kamchatka", 602),
    "kuril_kamchatka_r14": ("kuril_kamchatka_r14", 1204),
    "japan_trench": ("japan_trench_r18", 468),
    "peru_chile": ("peru_chile_r14", 2800),
    "tonga_kermadec": ("tonga_kermadec_r14", 1414),
    "aleutians": ("aleutians_zone", 1902),
    "cascadia": ("cascadia_zone", 936),
}


def test_zone_of_every_zone():
    assert set(GEN.ZONES) == set(EXPECTED)
    sizes = GEN.zone_sizes()
    for zone, (basis, n) in EXPECTED.items():
        assert GEN.basis_of(zone) == basis
        assert len(faults.load_basis(basis).sources) == n
        assert sizes[n] == zone
        assert GEN.zone_of(n) == zone
    assert GEN.zone_of(7) == GEN.ZONE                     # a toy store's count: the default


def test_realday_stations_paths():
    rd = GEN.REALDAYS
    assert GEN.realday_stations("kuril_kamchatka") == rd / "stations.json"
    assert GEN.realday_stations("kuril_kamchatka_r14") == rd / "stations.json"
    assert GEN.realday_stations("japan_trench") == rd / "stations_japan_trench.json"
    assert GEN.realday_stations("peru_chile") == rd / "stations_peru_chile.json"
    assert RD.stations_path("kuril_kamchatka") == RD.OUT / "stations.json"
    assert RD.stations_path("japan_trench") == RD.OUT / "stations_japan_trench.json"
    assert RD.out_name("noise_gate", "peru_chile") == RD.OUT / "noise_gate_peru_chile.json"
    assert RD.blocks_dir("kuril_kamchatka") == RD.RAW / "blocks"


def test_stations_zone_check():
    kuril = json.loads((GEN.REALDAYS / "stations.json").read_text())
    GEN.check_stations_zone(kuril, "kuril_kamchatka_r14", "stations.json")        # the same zone
    GEN.check_stations_zone({"zone": "toy"}, "japan_trench", "toy.json")           # not a known zone: allowed
    with pytest.raises(SystemExit, match="japan_trench"):
        GEN.check_stations_zone(kuril, "japan_trench", "stations.json")
    with pytest.raises(SystemExit):
        GEN.check_stations_zone({"zone": "japan_trench"}, "peru_chile", "x.json")


def test_zone_points():
    assert RD.zone_points("kuril_kamchatka") == [tuple(p) for p in R.ZONE_POINTS]
    pts = RD.zone_points("japan_trench")
    b = faults.load_basis("japan_trench_r18")
    assert len(pts) == len(b.sources) == 468
    u = b.sources[100]
    assert RD.zone_distance_km(pts, u.lat, u.lon) == pytest.approx(0.0, abs=1e-9)
    # Kuril-Kamchatka's six points give the realday rule's distance
    assert RD.zone_distance_km(RD.zone_points("kuril_kamchatka"), 20.0, -155.0) == \
        pytest.approx(R.zone_distance_km(20.0, -155.0))


def test_refine_refuses_zone_of_two_bases():
    from tsunamisim_v2 import refine as RF
    p = prior.Prior(prior.load_params("cascadia"), faults.load_basis("cascadia_zone"))
    assert p.zone_mode
    with pytest.raises(NotImplementedError, match="two bases"):
        RF.Refiner(SimpleNamespace(prior=p, basis=p.basis), None, [], 0.0, 0.0)


def test_event_rows_name_the_zone():
    """events.json's name and place follow the season's zone; Kuril-Kamchatka's are unchanged."""
    from tsunamisim_v2 import eventdir as E

    kk = E.event_row("e", "2020-01-01T00:00:00Z", "c", None)
    assert kk["name"] == "Synthetic Kuril-Kamchatka earthquake" == E.EVENT_NAME
    assert kk["place"] == "Kuril-Kamchatka subduction zone (synthetic Tier-1 event)" == E.EVENT_PLACE
    assert E.event_row("e", "2020-01-01T00:00:00Z", "c", None, zone=GEN.realday_zone("kuril_kamchatka_r14")) == kk
    for z, label in (("japan_trench", "Japan Trench"), ("peru_chile", "Peru-Chile"), ("aleutians", "Alaska-Aleutian"),
                     ("cascadia", "Cascadia")):
        r = E.event_row("e", "2020-01-01T00:00:00Z", "c", None, zone=GEN.realday_zone(z))
        assert label in r["name"] and label in r["place"] and "Kuril" not in r["name"] + r["place"]
