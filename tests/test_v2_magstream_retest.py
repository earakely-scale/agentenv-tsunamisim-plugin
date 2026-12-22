"""The magnitude-stream re-test stage (scripts/v2_fit_magstream.py retest): its per-event extraction on a tiny
synthetic ComCat detail document, offline, and its agreement with magstream.gate on that one event."""
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import v2_fit_magstream as F

from tsunamisim_v2 import magstream as MS

PARAMS = json.loads((ROOT / "data" / "v2" / "magstream" / "params.json").read_text())
ORIGIN_MS = 1_800_000_000_853   # 2027-01-15T08:00:00.853Z
MIN = 60_000


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _origin(source, code, after_ms, mag, mtype):
    return {"source": source, "code": code, "status": "UPDATE", "updateTime": ORIGIN_MS + after_ms,
            "properties": {"latitude": "44.03", "longitude": "147.61", "depth": "35", "magnitude": str(mag),
                           "magnitude-type": mtype, "eventtime": _iso(ORIGIN_MS), "review-status": "reviewed"}}


def _mt(code, after_ms, mag, mtype):
    return {"source": "us", "code": code, "status": "UPDATE", "updateTime": ORIGIN_MS + after_ms,
            "properties": {"derived-latitude": "44.05", "derived-longitude": "147.58", "derived-depth": "41.5",
                           "derived-magnitude": str(mag), "derived-magnitude-type": mtype,
                           "derived-eventtime": _iso(ORIGIN_MS + 20_000), "nodal-plane-1-strike": "220",
                           "nodal-plane-1-dip": "25", "nodal-plane-1-rake": "95", "review-status": "reviewed"}}


def _ff(after_ms):
    return {"source": "us", "code": "ff", "status": "UPDATE", "updateTime": ORIGIN_MS + after_ms,
            "properties": {"latitude": "44.03", "longitude": "147.61", "depth": "35", "derived-magnitude": "7.5012",
                           "derived-magnitude-type": "Mw", "eventtime": _iso(ORIGIN_MS)}}


def detail(at_after_ms=9 * MIN + 30_000):
    """A trimmed ComCat detail (includesuperseded): NTWC, PTWC and NEIC origins, NEIC moment tensors, one finite fault
    released before the origin (dropped) and one after."""
    return {"type": "Feature", "id": "zz0000test",
            "properties": {"mag": 7.5, "magType": "mww", "time": ORIGIN_MS, "place": "synthetic",
                           "products": {
                               "origin": [_origin("at", "at1", at_after_ms, 7.4, "mi"),
                                          _origin("pt", "pt1", 6 * MIN, 7.3, "mwp"),
                                          _origin("us", "us1", 17 * MIN, 7.5, "mww")],
                               "moment-tensor": [_mt("ww", 17 * MIN + 20_000, 7.5, "Mww"),
                                                 _mt("mwc", 120 * MIN, 7.6, "Mwc")],
                               "finite-fault": [_ff(-50 * 1440 * MIN), _ff(300 * MIN)]}},
            "geometry": {"type": "Point", "coordinates": [147.61, 44.03, 35.0]}}


def test_retest_stream_and_event_values_on_a_synthetic_detail():
    s = F.retest_stream("zz0000test", detail())
    assert s is not None and s.mw == 7.5 and MS.in_era(s)
    n = {c: len(s.channels[c]) for c in MS.CHANNELS}
    # PTWC's origin is withheld, the NEIC origin and W-phase MT form one release, the early finite fault is dropped
    assert n == {"at": 1, "us_fast": 0, "us_ww": 1, "us_mwb": 0, "us_mwc": 1, "us_ff": 1}
    assert s.channels["at"][0].delay_min == pytest.approx(9.5, abs=1 / 60)
    assert s.mech == (220.0, 25.0, 95.0)

    v = F.retest_event_values(PARAMS, s, n_draws=200)
    fr, ww, dp = v["first_release"], v["first_wphase"], v["delay_pit"]
    assert (fr["channel"], fr["mag"], fr["type"]) == ("at", 7.4, "mi")
    assert (ww["mag"], ww["type"]) == (7.5, "mww")
    for x in (fr, ww):
        assert 0.0 <= x["rpit"] <= 1.0
        assert x["inside_central_90"] == (0.05 <= x["rpit"] <= 0.95)
    assert dp["first_delay_us_mwb"] is None and dp["first_delay_us_fast"] is None
    assert dp["first_wphase"] == dp["first_delay_us_ww"]
    assert all(0.0 <= dp[k] <= 1.0 for k in dp if dp[k] is not None)
    ff = v["channel_first_release"]["us_ff"]
    assert ff["anchor"] == "us_ww" and ff["delay_after_anchor_min"] == pytest.approx(300 - 17, abs=0.02)

    # the gate on this one event gives the same rPITs and, at n = 1, KS D = max(u, 1 - u); raises otherwise
    rep = MS.gate(PARAMS, [s], [], n_draws=200)
    F._check_against_gate(rep, [v])
    assert rep["checks"]["first_magnitude_90pct_coverage"]["coverage"] in (0.0, 1.0)


def test_suspect_ntwc_origin_gives_no_delay_and_a_descriptive_verdict():
    """An NTWC origin whose updateTime is its own event time is flagged and dropped, so the event has no `at` delay;
    the verdict at n = 1 is descriptive, with the binomial range [0, 1]."""
    geo = detail(at_after_ms=0)
    s = F.retest_stream("zz0000test", geo)
    assert not s.channels["at"]
    rows, _ = F.FC.extract_versions(geo)
    at = F.at_origin_rows(rows, s.origin)
    assert len(at) == 1 and at[0]["release_suspect"] and at[0]["release_after_origin_s"] < 1.0
    v = F.retest_event_values(PARAMS, s, n_draws=50)
    assert v["first_release"]["channel"] == "us_ww" and v["delay_pit"]["first_delay_at"] is None
    verdict = F.retest_verdict(1)
    assert verdict["binomial_95pct_range_of_90pct_coverage"] == [0.0, 1.0]
    assert "descriptive, not a test" in verdict["statement"]
