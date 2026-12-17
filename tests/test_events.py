"""Offline tests for events, ComCat versions, bulletins and PTWC's real products (reference R5)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import bulletins as B

DATA = ROOT / "data" / "v1"


def ep(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------------------
# Parsing units (synthetic snippets modelled on real products)
# ---------------------------------------------------------------------------------------------------------------

HWX_WARNING = """743
WEHW40 PHEB 300043
TSUHWX

HIZ001-003-006>007-009-016>018-023-026-029>035-037>050-051>054-
300243-
/O.CAN.PHEB.TS.A.0001.000000T0000Z-000000T0000Z/
/O.NEW.PHEB.TS.W.0001.250730T0043Z-000000T0000Z/

BULLETIN
TSUNAMI MESSAGE NUMBER   3
NWS PACIFIC TSUNAMI WARNING CENTER HONOLULU HI
243 PM HST TUE JUL 29 2025

SUBJECT - TSUNAMI WARNING

A TSUNAMI WARNING IS ISSUED FOR THE STATE OF HAWAII EFFECTIVE AT
0243 PM HST.

   ORIGIN TIME - 0125 PM HST 29 JUL 2025
   MAGNITUDE   - 8.7  MOMENT
$$
"""

PTWS_MSG1 = """392
WEPA40 PHEB 292334
TSUPAC

TSUNAMI MESSAGE NUMBER 1
NWS PACIFIC TSUNAMI WARNING CENTER HONOLULU HI
2334 UTC TUE JUL 29 2025

...PTWC TSUNAMI THREAT MESSAGE...

PRELIMINARY EARTHQUAKE PARAMETERS
---------------------------------

  * MAGNITUDE      8.0
  * ORIGIN TIME    2325 UTC JUL 29 2025

TSUNAMI THREAT FORECAST
-----------------------

  * HAZARDOUS TSUNAMI WAVES FROM THIS EARTHQUAKE ARE POSSIBLE
    WITHIN THE NEXT THREE HOURS ALONG SOME COASTS OF

      RUSSIA AND JAPAN


RECOMMENDED ACTIONS
-------------------

  * GOVERNMENT AGENCIES ...
$$
"""

PTWS_MSG3 = """WEPA40 PHEB 300109
TSUPAC
TSUNAMI MESSAGE NUMBER 3
0107 UTC WED JUL 30 2025
...PTWC TSUNAMI THREAT MESSAGE...
  * ORIGIN TIME    2325 UTC JUL 29 2025
TSUNAMI THREAT FORECAST...UPDATED
---------------------------------

  * TSUNAMI WAVES REACHING MORE THAN 3 METERS ABOVE THE TIDE
    LEVEL ARE POSSIBLE ALONG SOME COASTS OF

      ECUADOR... AND RUSSIA.

  * TSUNAMI WAVES REACHING 1 TO 3 METERS ABOVE THE TIDE LEVEL ARE
    POSSIBLE ALONG SOME COASTS OF

      CHILE... HAWAII... JAPAN... NORTHWESTERN HAWAIIAN
      ISLANDS... AND SOLOMON ISLANDS.

  * TSUNAMI WAVES REACHING 0.3 TO 1 METERS ABOVE THE TIDE LEVEL
    ARE POSSIBLE FOR SOME COASTS OF

      AMERICAN SAMOA... COLOMBIA
      COSTA RICA... GUAM.. HOWLAND AND BAKER... FRENCH
      POLYNESIA... WALLIS AND FUTUNA... AND YAP.

  * TSUNAMI WAVES ARE FORECAST TO BE LESS THAN 0.3 METERS ABOVE
    THE TIDE LEVEL FOR THE COASTS OF

      DPR OF KOREA... AND TAIWAN.

  * FOR OTHER AREAS COVERED BY THIS PRODUCT A FORECAST HAS NOT
    YET BEEN COMPUTED.


RECOMMENDED ACTIONS
-------------------
$$
"""

PTWS_FINAL = """WEPA40 PHEB 310202
TSUPAC
TSUNAMI MESSAGE NUMBER 24
...PTWC FINAL TSUNAMI THREAT MESSAGE...
  * ORIGIN TIME    2325 UTC JUL 29 2025
TSUNAMI THREAT FORECAST...UPDATED
---------------------------------

  * THE TSUNAMI THREAT HAS NOW LARGELY PASSED.


RECOMMENDED ACTIONS
-------------------
$$
"""

LEGACY_1 = """WEPA40 PHEB 270646
TSUPAC

TSUNAMI BULLETIN NUMBER 001
PACIFIC TSUNAMI WARNING CENTER/NOAA/NWS
ISSUED AT 0646Z 27 FEB 2010

... A TSUNAMI WARNING AND WATCH ARE IN EFFECT ...

A TSUNAMI WARNING IS IN EFFECT FOR

 CHILE / PERU / PAPUA NEW
 GUINEA / N. MARIANAS

A TSUNAMI WATCH IS IN EFFECT FOR

 ECUADOR

FOR ALL OTHER AREAS COVERED BY THIS BULLETIN... IT IS FOR
INFORMATION ONLY AT THIS TIME.

 ORIGIN TIME -  0634Z 27 FEB 2010
"""

LEGACY_2 = """WEPA40 PHEB 270745
TSUPAC

TSUNAMI BULLETIN NUMBER 002
PACIFIC TSUNAMI WARNING CENTER/NOAA/NWS

A TSUNAMI WARNING IS IN EFFECT FOR

CHILE / FR. POLYNESIA

THIS BULLETIN IS ISSUED AS ADVICE TO GOVERNMENT AGENCIES.
 ORIGIN TIME -  0634Z 27 FEB 2010
"""

LEGACY_CANCEL = """WEPA40 PHEB 280940
TSUPAC
TSUNAMI BULLETIN NUMBER 027
PACIFIC TSUNAMI WARNING CENTER/NOAA/NWS

... TSUNAMI WARNING CANCELLATION ...

THE TSUNAMI WARNING ISSUED BY THE PACIFIC TSUNAMI
WARNING CENTER IS NOW CANCELLED FOR ALL COUNTRIES.
"""


def test_split_afos_and_issue_time():
    prods = B.split_afos(HWX_WARNING)
    assert len(prods) == 1
    p = prods[0]
    assert p["wmo"] == "WEHW40 PHEB 300043" and p["pil"] == "TSUHWX"
    assert p["body"].startswith("WEHW40 PHEB 300043")
    # header DDHHMM resolved against the archive time; month rollover handled
    assert B.issue_time_from(p, ep("2025-07-30T00:43:00Z")) == ep("2025-07-30T00:43:00Z")
    q = B.split_afos(PTWS_MSG3)[0]
    assert B.issue_time_from(q, ep("2025-07-30T01:07:00Z")) == ep("2025-07-30T01:09:00Z")
    r = {"wmo_time": "312359"}
    assert B.issue_time_from(r, ep("2025-08-01T00:01:00Z")) == ep("2025-07-31T23:59:00Z")


@pytest.mark.parametrize("text,expect", [
    ("ORIGIN TIME    2325 UTC JUL 29 2025", "2025-07-29T23:25:00Z"),
    ("ORIGIN TIME -  0634Z 27 FEB 2010", "2010-02-27T06:34:00Z"),
    ("ORIGIN TIME - 0125 PM HST 29 JUL 2025", "2025-07-29T23:25:00Z"),
    ("ORIGIN TIME 1525 AKDT JUL 29 2025 1625 PDT JUL 29 2025", "2025-07-29T23:25:00Z"),
    ("At 425 PM Pacific Daylight Time on July 29 an earthquake with", "2025-07-29T23:25:00Z"),
    ("OCCURRED OFF KAMCHATKA AT 925 AM CHST ON WEDNESDAY JULY 30 2025.", "2025-07-29T23:25:00Z"),
    ("AT 1225 PM SST ON TUESDAY JULY 29 2025", "2025-07-29T23:25:00Z"),
    (" TIME      - 2046 AKST MAR 10 2011\n 0546  UTC MAR 11 2011", "2011-03-11T05:46:00Z"),
])
def test_stated_origin_formats(text, expect):
    assert B.stated_origin(text, ref_epoch=ep(expect)) == ep(expect)


def test_stated_origin_none():
    assert B.stated_origin("THE TSUNAMI ADVISORY IS CANCELED FOR THE COASTAL AREAS OF ALASKA") is None


def test_hawaii_vtec_levels():
    rec = B.parse_ptwc_product(B.split_afos(HWX_WARNING)[0]["body"], pil="TSUHWX")
    assert rec["kind"] == "hawaii"
    assert rec["hawaii"] == {"level": 2, "islands": "statewide", "watch": False}
    assert rec["message_number"] == 3 and rec["headline"] == "TSUNAMI WARNING"
    adv = HWX_WARNING.replace("/O.NEW.PHEB.TS.W.0001", "/O.NEW.PHEB.TS.Y.0001")
    assert B.parse_ptwc_product(adv, pil="TSUHWX")["hawaii"]["level"] == 1
    watch = HWX_WARNING.replace("/O.NEW.PHEB.TS.W.0001", "/O.CON.PHEB.TS.A.0001")
    h = B.parse_ptwc_product(watch, pil="TSUHWX")["hawaii"]
    assert h["level"] == 0 and h["watch"] is True
    canc = HWX_WARNING.replace("/O.NEW.PHEB.TS.W.0001", "/O.CAN.PHEB.TS.W.0001")
    rec = B.parse_ptwc_product(canc, pil="TSUHWX")
    assert rec["hawaii"]["level"] == 0 and rec["cancellation"] is True


def test_hawaii_islands_and_over_3m():
    t = ("SUBJECT - TSUNAMI WARNING\nA TSUNAMI WARNING IS ISSUED FOR THE ISLANDS OF KAUAI AND NIIHAU.\n"
         "TSUNAMI WAVE HEIGHTS OF UP TO 12 FEET ARE FORECAST FOR NORTH SHORES.\n")
    rec = B.parse_ptwc_product(t, pil="TSUHWX")
    assert rec["hawaii"]["level"] == 3 and sorted(rec["hawaii"]["islands"]) == ["KAUAI", "NIIHAU"]
    info = "TSUNAMI INFORMATION STATEMENT NUMBER 1\nNO TSUNAMI THREAT TO HAWAII.\n"
    assert B.parse_ptwc_product(info, pil="TIBHWX")["hawaii"]["level"] == 0


def test_ptws_modern_threat_categories():
    m1 = B.parse_ptwc_product(B.split_afos(PTWS_MSG1)[0]["body"], pil="TSUPAC")
    assert m1["kind"] == "ptws" and m1["countries"] == {"RUSSIA": 2, "JAPAN": 2}
    assert "unquantified" in m1["flags"]
    m3 = B.parse_ptwc_product(PTWS_MSG3, pil="TSUPAC")
    c = m3["countries"]
    assert c["ECUADOR"] == 3 and c["RUSSIA"] == 3
    assert c["CHILE"] == 2 and c["NORTHWESTERN HAWAIIAN ISLANDS"] == 2 and c["SOLOMON ISLANDS"] == 2
    # missing separator and two-dot separator are split; inner AND names kept
    assert c["COLOMBIA"] == 1 and c["COSTA RICA"] == 1 and c["GUAM"] == 1
    assert c["HOWLAND AND BAKER"] == 1 and c["WALLIS AND FUTUNA"] == 1 and c["FRENCH POLYNESIA"] == 1
    assert c["DPR OF KOREA"] == 0 and c["TAIWAN"] == 0
    assert all(B.canon_country(k) in B.KNOWN_COUNTRIES for k in c)
    fin = B.parse_ptwc_product(PTWS_FINAL, pil="TSUPAC")
    assert fin["passed"] is True and fin["countries"] == {}


def test_apply_threat_passed_modern_and_legacy():
    prods = [B.parse_ptwc_product(t, pil="TSUPAC") for t in (PTWS_MSG1, PTWS_MSG3, PTWS_FINAL)]
    B.apply_threat_passed(prods)
    fin = prods[-1]
    assert fin["countries"]["RUSSIA"] == 0 and fin["countries"]["ECUADOR"] == 0
    assert set(fin["implied_zero"]) == set(prods[0]["countries"]) | set(prods[1]["countries"])

    leg = [B.parse_ptwc_product(t, pil="TSUPAC") for t in (LEGACY_1, LEGACY_2, LEGACY_CANCEL)]
    assert all(p["kind"] == "ptws-legacy" for p in leg)
    assert leg[0]["countries"] == {"CHILE": 2, "PERU": 2, "PAPUA NEW GUINEA": 2, "N. MARIANAS": 2, "ECUADOR": 1}
    B.apply_threat_passed(leg)
    assert leg[1]["countries"]["CHILE"] == 2 and leg[1]["countries"]["FR. POLYNESIA"] == 2
    assert leg[1]["countries"]["PERU"] == 0 and leg[1]["countries"]["ECUADOR"] == 0  # dropped from the lists
    assert leg[2]["cancellation"] is True
    assert set(leg[2]["countries"].values()) == {0} and "FR. POLYNESIA" in leg[2]["countries"]


def test_operator_levels_mapping():
    zones = [
        {"zone_id": "HI-HILO", "name": "Hawaii Island, east (Hilo)", "region": "hawaii", "country": "USA-HAWAII"},
        {"zone_id": "HI-NAWILIWILI", "name": "Kauai (Nawiliwili)", "region": "hawaii", "country": "USA-HAWAII"},
        {"zone_id": "GU-APRA", "name": "Guam", "region": "intl", "country": "GUAM", "ptwc_coast": "GUAM"},
        {"zone_id": "MP-SAIPAN", "name": "Saipan", "region": "intl", "country": "NORTHERN MARIANAS"},
        {"zone_id": "PF-TAHITI", "name": "Tahiti", "region": "intl", "country": "FRENCH POLYNESIA"},
        {"zone_id": "RU-KAM", "name": "Kamchatka", "region": "intl", "country": "russia"},
        {"zone_id": "FM-POHNPEI", "name": "Pohnpei", "region": "intl", "country": "MICRONESIA", "ptwc_coast": "POHNPEI"},
    ]
    raw = {"products": [
        {"issued_utc": "2025-07-30T00:43:00Z", "pil": "TSUHWX", "kind": "hawaii", "headline": "W",
         "hawaii": {"level": 2, "islands": "statewide", "watch": False}, "countries": {}},
        {"issued_utc": "2025-07-30T01:00:00Z", "pil": "TSUHWX", "kind": "hawaii", "headline": "W-Kauai",
         "hawaii": {"level": 3, "islands": ["KAUAI"], "watch": False}, "countries": {}},
        {"issued_utc": "2025-07-30T00:17:00Z", "pil": "TSUPAC", "kind": "ptws", "headline": "T",
         "hawaii": None, "countries": {"GUAM": 2, "N. MARIANAS": 2, "FR. POLYNESIA": 1, "RUSSIA": 3, "POHNPEI": 1}},
        {"issued_utc": "2025-07-30T00:56:00Z", "pil": "TSUGUM", "kind": "guam", "headline": "A",
         "hawaii": None, "countries": {"GUAM": 1, "NORTHERN MARIANAS": 1}},
    ]}
    op = B.operator_levels(raw, zones)["products"]
    assert [p["issued_utc"] for p in op] == sorted(p["issued_utc"] for p in op)
    by_pil = {(p["pil"], p["headline"]): p for p in op}
    ptws = by_pil[("TSUPAC", "T")]
    assert ptws["kind"] == "ptws" and ptws["levels"] == {"FM-POHNPEI": 1, "PF-TAHITI": 1, "RU-KAM": 3}
    assert by_pil[("TSUGUM", "A")]["levels"] == {"GU-APRA": 1, "MP-SAIPAN": 1}  # domestic precedence
    assert by_pil[("TSUHWX", "W")]["levels"] == {"HI-HILO": 2, "HI-NAWILIWILI": 2}
    assert by_pil[("TSUHWX", "W-Kauai")]["levels"] == {"HI-NAWILIWILI": 3}


def test_canon_country_variants():
    for a, b in [("N. MARIANAS", "NORTHERN MARIANAS"), ("CNMI", "NORTHERN MARIANAS"), ("FR. POLYNESIA",
                 "FRENCH POLYNESIA"), ("SOLOMON IS.", "SOLOMON ISLANDS"), ("usa-guam", "GUAM"),
                 ("BELAU", "PALAU"), ("CHINESE TAIPEI", "TAIWAN"), ("RUSSIAN FEDERATION", "RUSSIA"),
                 ("MINAMITORISHIMA", "MARCUS ISLAND")]:
        assert B.canon_country(a) == b
    # Santa Cruz Islands 2013, PTWC bulletin 6: "WAKE ISLAND / CHUUKJARVIS ISLAND / GUAM"
    assert B._split_countries("WAKE ISLAND / CHUUKJARVIS ISLAND / GUAM") == ["WAKE ISLAND", "CHUUK", "JARVIS ISLAND",
                                                                            "GUAM"]


def test_extract_comcat_versions_synthetic():
    fc = load_script("fetch_comcat")
    geo = {"properties": {"products": {
        "origin": [
            {"source": "pt", "code": "pt1", "status": "UPDATE", "updateTime": 1753832048161,
             "properties": {"latitude": "52.2", "longitude": "160.0", "depth": "74", "magnitude": "8.0",
                            "magnitude-type": "Mi", "eventtime": "2025-07-29T23:24:52.000Z"}},
            {"source": "at", "code": "at1", "status": "UPDATE", "updateTime": 1764472065000,
             "properties": {"latitude": "51", "longitude": "177", "depth": "31", "magnitude": "7.5",
                            "magnitude-type": "mwp", "eventtime": "2025-11-30T03:07:45.000Z"}},
            {"source": "us", "code": "us1", "status": "DELETE", "updateTime": 1, "properties": {}},
        ],
        "moment-tensor": [
            {"source": "us", "code": "mt", "status": "UPDATE", "updateTime": 1753834971040,
             "properties": {"derived-latitude": "52.5", "derived-longitude": "160.2", "derived-depth": "23.5",
                            "derived-magnitude": "8.7", "derived-magnitude-type": "Mww", "nodal-plane-1-strike": "65.6",
                            "nodal-plane-1-dip": "70", "nodal-plane-1-rake": "90",
                            "eventtime": "2025-07-29T23:26:34.000Z"}},
        ] * 2,
    }}}
    rows, stats = fc.extract_versions(geo)
    assert stats["deleted"] == 1 and stats["dupes_dropped"] == 1
    assert [r["release_utc"] for r in rows] == sorted(r["release_utc"] for r in rows)
    pt = next(r for r in rows if r["source"] == "pt")
    assert pt["withheld"] is True and pt["release_utc"] == "2025-07-29T23:34:09Z"  # 23:34:08.161 rounded up
    mt = next(r for r in rows if r["product"] == "moment-tensor")
    assert mt["release_utc"] == "2025-07-30T00:22:52Z" and mt["mag"] == 8.7 and mt["strike"] == 65.6
    at = next(r for r in rows if r["source"] == "at")
    assert at["release_suspect"] is True and at["withheld"] is False


# ---------------------------------------------------------------------------------------------------------------
# Built data (skipped if a file has not been built)
# ---------------------------------------------------------------------------------------------------------------

EVENTS = json.loads((DATA / "events.json").read_text())
COMCAT_FIELDS = {"release_utc", "source", "product", "lat", "lon", "depth_km", "mag", "mag_type", "strike", "dip",
                 "rake", "withheld"}


def _load(eid: str, name: str):
    p = DATA / "events" / eid / name
    if not p.exists():
        pytest.skip(f"{p} not built")
    return json.loads(p.read_text())


@pytest.mark.parametrize("ev", EVENTS, ids=[e["event_id"] for e in EVENTS])
def test_comcat_versions_file(ev):
    rows = _load(ev["event_id"], "comcat_versions.json")
    assert rows, "no versions"
    assert [r["release_utc"] for r in rows] == sorted(r["release_utc"] for r in rows)
    keys = [json.dumps(r, sort_keys=True) for r in rows]
    assert len(keys) == len(set(keys))
    for r in rows:
        assert COMCAT_FIELDS <= set(r)
        assert r["product"] in ("origin", "moment-tensor", "finite-fault")
        assert r["withheld"] == (r["source"] == "pt")
        assert r["release_utc"].endswith("Z")
        if r["product"] != "moment-tensor":
            assert r["strike"] is None and r["dip"] is None and r["rake"] is None


def test_kamchatka_comcat_releases():
    rows = _load("2025-07-29-kamchatka", "comcat_versions.json")
    vis = [r for r in rows if not r["withheld"]]
    assert vis[0]["release_utc"] == "2025-07-29T23:36:07Z" and vis[0]["source"] == "at" and vis[0]["mag"] == 8.0
    mww87 = [r for r in rows if r["product"] == "moment-tensor" and r["mag"] == 8.7]
    assert mww87 and mww87[0]["release_utc"] == "2025-07-30T00:22:52Z"
    assert any(r["withheld"] and r["source"] == "pt" and r["release_utc"] == "2025-07-29T23:34:09Z" for r in rows)


@pytest.mark.parametrize("ev", EVENTS, ids=[e["event_id"] for e in EVENTS])
def test_bulletins_and_operator_raw_files(ev):
    eid = ev["event_id"]
    bl = _load(eid, "bulletins.json")
    raw = _load(eid, "operator_raw.json")
    o, t1 = ep(ev["origin_utc"]), ep(ev["origin_utc"]) + 30 * 3600
    for b in bl:
        assert b["center"] == "NTWC" and "PHEB" not in b["wmo"]
        assert {"issued_utc", "center", "pil", "headline", "text"} <= set(b)
        assert o - 600 <= ep(b["issued_utc"]) <= t1 + 600
    assert [b["issued_utc"] for b in bl] == sorted(b["issued_utc"] for b in bl)
    prods = raw["products"]
    assert prods, f"{eid}: no PTWC products"
    for p in prods:
        assert "PHEB" in p["wmo"]
        assert p["kind"] in ("hawaii", "ptws", "ptws-legacy", "guam", "samoa")
        if p["kind"] == "hawaii":
            assert p["hawaii"]["level"] in (0, 1, 2, 3)
        assert all(v in (0, 1, 2, 3) for v in p["countries"].values())
        assert all(B.canon_country(c) in B.KNOWN_COUNTRIES for c in p["countries"])
    assert [p["issued_utc"] for p in prods] == sorted(p["issued_utc"] for p in prods)


# A looser pattern than the build rule, so it also catches a decision stated mid-sentence: PTWC's name, then (in the
# same whitespace-normalised sentence) a verb reporting one of its product actions.
_PTWC_LEAK_RE = re.compile(
    r"(PACIFIC TSUNAMI WARNING CENTER|\bPTWC\b)[^.]*?\b("
    r"HA(S|VE|D) (ISSUED|CANCEL+ED|UPGRADED|DOWNGRADED|EXTENDED|EXPANDED|CONTINUED|ENDED|LIFTED)|"
    r"IS (ISSUING|CANCEL+ING|CONTINUING|CLOSING|UPGRADING|DOWNGRADING|EXTENDING|EXPANDING)|"
    r"CANCEL+(ED|S)\b|CONTINUE[SD]\b|UPGRADE[SD]\b|DOWNGRADE[SD]\b|"
    r"WILL (ISSUE|CANCEL|CONTINUE|UPGRADE|DOWNGRADE|EXTEND|EXPAND) (A |AN |ITS |THE |THEIR )?"
    r"(TSUNAMI )?(WARNING|WATCH|ADVISOR|CANCELLATION|FINAL|INFORMATION|THREAT))")

# PTWC-product sentences the build rule removes (fetch_bulletins.py, docs/data-events.md section 2), per event
PTWC_REDACTED = {"2006-11-15-kuril": 1, "2007-08-15-pisco": 3, "2009-09-29-samoa": 4, "2010-02-27-maule": 5}


def test_no_bulletin_states_a_ptwc_product_decision():
    """The agent plays PTWC, so no NTWC bulletin may tell it what PTWC issued, cancelled or continued (finding C)."""
    hits, marks = [], {}
    for ev in EVENTS:
        eid = ev["event_id"]
        for b in _load(eid, "bulletins.json"):
            text = " ".join(((b["headline"] or "") + "\n" + (b["text"] or "")).split())
            for sent in re.split(r"(?<=\.)\s+", text):
                if _PTWC_LEAK_RE.search(sent):
                    hits.append((eid, b["issued_utc"], sent))
            marks[eid] = marks.get(eid, 0) + text.count(B.PTWC_REDACTION)
    assert not hits, hits
    assert {k: v for k, v in marks.items() if v} == PTWC_REDACTED


def test_ptwc_redaction_rule():
    keep = (("THE PACIFIC TSUNAMI WARNING CENTER IN EWA BEACH HAWAII WILL ISSUE MESSAGES FOR HAWAII AND OTHER AREAS OF "
            "THE PACIFIC."),
            "PACIFIC COASTAL REGIONS OUTSIDE CALIFORNIA SHOULD REFER TO THE PACIFIC TSUNAMI WARNING CENTER MESSAGES.",
            ("MESSAGES WILL BE ISSUED HOURLY UNTIL THE PACIFIC TSUNAMI WARNING CENTER ISSUES A CANCELLATION OR FINAL "
            "MESSAGE."))
    drop = (("THE PACIFIC TSUNAMI WARNING CENTER IN EWA BEACH HAWAII HAS ISSUED A TSUNAMI WARNING FOR AREAS OF THE "
            "PACIFIC OUTSIDE OF\nCALIFORNIA/ OREGON/ WASHINGTON/ BRITISH COLUMBIA AND ALASKA."),
            ("THE PACIFIC TSUNAMI WARNING CENTER HAS CANCELLED THEIR WARNING FOR COUNTRIES AROUND SAMOA AND CONTINUED "
            "THE ADVISORY FOR HAWAII."),
            "THE PACIFIC TSUNAMI WARNING CENTER IN EWA BEACH HAWAII IS CLOSING ITS INVESTIGATION.",
            ("THE PACIFIC TSUNAMI WARNING CENTER IN EWA BEACH HAWAII WILL ISSUE A TSUNAMI WARNING FOR REGIONS NEAR THE "
            "EPICENTER."))
    assert not any(B.ptwc_action_sentence(s) for s in keep)
    assert all(B.ptwc_action_sentence(s) for s in drop)
    params = "PRELIMINARY EARTHQUAKE PARAMETERS\n MAGNITUDE - 7.7\n DEPTH     - 21 MILES\n"
    text = f"HEADER\n\n{params}\n{keep[0]} {drop[0]}\n{keep[1]}\n\n{drop[2]}\n\n$$\n"
    out, n = B.redact_ptwc_actions(text)
    assert n == 2 and out.count(B.PTWC_REDACTION) == 2
    assert out.startswith(f"HEADER\n\n{params}\n{keep[0]} {B.PTWC_REDACTION}\n{keep[1]}\n\n{B.PTWC_REDACTION}\n\n$$")
    assert B.redact_ptwc_actions(out) == (out, 0)


def test_kamchatka_ptwc_products():
    prods = _load("2025-07-29-kamchatka", "operator_raw.json")["products"]
    pac = [p for p in prods if p["pil"] == "TSUPAC"]
    assert pac[0]["issued_utc"] == "2025-07-29T23:34:00Z" and pac[0]["message_number"] == 1
    assert pac[0]["countries"] == {"RUSSIA": 2, "JAPAN": 2}
    hwx = [p for p in prods if p["kind"] == "hawaii"]
    levels = [(p["issued_utc"], p["hawaii"]["level"], p["hawaii"]["watch"]) for p in hwx]
    first_warning = next(t for t, lv, _ in levels if lv == 2)
    assert first_warning == "2025-07-30T00:43:00Z"
    assert levels[0][1:] == (0, True)  # watch first
    downgrade = next(t for t, lv, _ in levels if t > first_warning and lv == 1)
    assert downgrade == "2025-07-30T08:38:00Z"
    assert levels[-1][:2] == ("2025-07-30T18:59:00Z", 0)
    final = pac[-1]
    assert final["passed"] and set(final["countries"].values()) == {0} and len(final["countries"]) > 40


def test_manifest_rows_match_files():
    mpath = DATA / "manifest.d" / "events.json"
    if not mpath.exists():
        pytest.skip("manifest not built")
    rows = json.loads(mpath.read_text())
    assert rows
    for r in rows:
        assert {"path", "sha256", "bytes", "source", "source_url", "licence", "nc"} <= set(r)
        f = ROOT / r["path"]
        assert f.exists(), r["path"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"], r["path"]
        assert f.stat().st_size == r["bytes"]
        assert r["nc"] is False


# ---------------------------------------------------------------------------------------------------------------
# Event list (contract section 1) and the historical events added on 2026-12-17
# ---------------------------------------------------------------------------------------------------------------

ADDED_2026_12_17 = ["2006-11-15-kuril", "2007-08-15-pisco", "2009-09-29-samoa", "2013-02-06-santa-cruz",
                    "2014-04-03-iquique-aftershock", "2016-04-16-ecuador", "2016-11-13-kaikoura",
                    "2016-12-17-new-ireland", "2021-02-10-loyalty", "2022-09-19-michoacan", "2023-12-02-mindanao"]


def test_event_list_and_splits():
    ids = [e["event_id"] for e in EVENTS]
    assert len(ids) == 29 and len(set(ids)) == 29
    assert [e["origin_utc"] for e in EVENTS] == sorted(e["origin_utc"] for e in EVENTS)
    split = {e["event_id"]: e["split"] for e in EVENTS}
    assert [i for i, s in split.items() if s == "showcase"] == ["2011-03-11-tohoku"]
    # decision Q2 (2026-12-17): every 2025-2026 event is eval (the "recent" slice), dev holds only pre-2025 events
    recent = {e["event_id"] for e in EVENTS if e["origin_utc"] >= "2025-01-01"}
    assert len(recent) == 10 and all(split[i] == "eval" for i in recent)
    assert all(e["origin_utc"] < "2025-01-01" for e in EVENTS if e["split"] == "dev")
    assert sum(s == "dev" for s in split.values()) == 9 and sum(s == "eval" for s in split.values()) == 19
    # the prompt was developed on these in the 2026-12-16 pilot (docs/runner.md), so they never enter eval
    assert all(split[i] == "dev" for i in ("2012-10-28-haida-gwaii", "2014-04-01-iquique", "2021-07-29-chignik"))
    # every per-event file built for the events added on 2026-12-17
    for eid in ADDED_2026_12_17:
        for name in ("comcat_versions.json", "bulletins.json", "operator_raw.json", "operator.json",
                     "travel_times.json", "truth.json"):
            assert (DATA / "events" / eid / name).exists(), (eid, name)


def test_split_follows_the_rule_and_the_strata_targets():
    """events.json carries exactly the split scripts/split_events.py derives (docs/data-events.md section 4). If a
    truth change moves an event to another stratum this fails: re-splitting is then a decision, not a drift."""
    sp = load_script("split_events")
    strata = sp.event_strata(EVENTS)
    split = {e["event_id"]: e["split"] for e in EVENTS}
    assert sp.assign(EVENTS, strata) == split
    c = sp.counts(split, strata, EVENTS)
    assert c["eval"] == {"n": 19, "threat": 4, "advisory": 3, "null": 12}
    assert c["dev"] == {"n": 9, "threat": 1, "advisory": 3, "null": 5}
    assert c["eval-recent"] == {"n": 10, "threat": 1, "advisory": 1, "null": 8}
    assert c["showcase"] == {"n": 1, "threat": 1, "advisory": 0, "null": 0}
    # both splits hold advisory and null events; eval has at least 4 threat events (decision Q2)
    assert c["eval"]["threat"] >= 4 and all(c[s][k] > 0 for s in ("dev", "eval") for k in ("advisory", "null"))
    # the rule is deterministic and independent of the input order
    assert sp.assign(list(reversed(EVENTS)), strata) == split


def test_bulletin_parameters_depth_in_miles():
    """NTWC bulletins before about 2010 give the depth in miles only (2006 Kuril, message 1)."""
    from tsunamisim_core import data as D

    text = ("PRELIMINARY EARTHQUAKE PARAMETERS\n MAGNITUDE - 7.7\n TIME      - 0214 AKST NOV 15 2006\n"
            "             0314  PST NOV 15 2006\n             1114  UTC NOV 15 2006\n"
            " LOCATION  - 46.7 NORTH 153.5 EAST\n           - KURIL ISLANDS\n DEPTH     - 21 MILES\n")
    p = D.parse_bulletin_parameters(text)
    assert p == {"mag": 7.7, "lat": 46.7, "lon": 153.5, "depth_km": 34.0, "origin_utc": "2006-11-15T11:14:00Z"}
    both = text.replace("21 MILES", "21 MILES/34 KM")
    assert D.parse_bulletin_parameters(both)["depth_km"] == 34.0


def test_every_data_file_has_a_current_manifest_row():
    rows = {}
    for mf in sorted((DATA / "manifest.d").glob("*.json")):
        for r in json.loads(mf.read_text()):
            assert r["path"] not in rows, (r["path"], mf.name, rows.get(r["path"]))
            rows[r["path"]] = r
    files = {str(p.relative_to(ROOT)) for p in DATA.rglob("*") if p.is_file() and "manifest.d" not in p.parts}
    assert set(rows) == files
    for path, r in rows.items():
        b = (ROOT / path).read_bytes()
        assert r["sha256"] == hashlib.sha256(b).hexdigest() and r["bytes"] == len(b), path
