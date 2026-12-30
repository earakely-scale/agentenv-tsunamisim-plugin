"""scripts/v3_ptwc_warnings.py: the real-event track on the seven zones PTWC warns directly. A made-up log on a real
event's truth (Kamchatka 2025) is scored on those zones only, the same as the scorer on that zone list; levels
elsewhere change nothing; the first alert, first warning and highest level come from the products; reference tags
outside --policies and errored rows are not read."""

from __future__ import annotations

import json

import pytest
from fixtures import v2_season_toy as T

from tsunamisim_core import data as D
from tsunamisim_core.logs import products_from_log
from tsunamisim_core.scoring import score_products

EID = "2025-07-29-kamchatka"


@pytest.fixture(scope="module")
def W():
    return T.load_script("v3_ptwc_warnings")


def _log(origin, products, tag="m"):
    iso = D.epoch_to_iso
    return {"event": {"event_id": EID}, "model": "fake/model", "tag": tag, "t_start_utc": iso(origin + 180),
            "horizon_utc": iso(origin + 24 * 3600),
            "products": [{"seq": i + 1, "issued_utc": iso(origin + m * 60), "levels": lv, "headline": "x", "by": "agent"}
                         for i, (m, lv) in enumerate(products)]}


def _run(tmp_path, name, logs):
    d = tmp_path / name
    (d / "episodes").mkdir(parents=True)
    rows = []
    for tag, log, err in logs:
        p = d / "episodes" / f"{EID}.{tag}.json"
        p.write_text(json.dumps(log))
        rows.append({"event_id": EID, "tag": tag, "error": err, "log": str(p.relative_to(d))})
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_the_seven_zones_alone_are_scored(W, tmp_path):
    origin = D.iso_to_epoch(D.get_event(None, EID)["origin_utc"])
    prods = [(20, {"JP-SANRIKU": 3}), (45, {"HI-HILO": 1, "GU-APRA": 1}), (70, {"HI-HILO": 2, "HI-HONOLULU": 2}),
             (600, {"HI-HILO": 0, "HI-HONOLULU": 0, "GU-APRA": 0})]
    log = _log(origin, prods)
    other = _log(origin, [p for p in prods if "JP-SANRIKU" not in p[1]])
    d = _run(tmp_path, "m", [("m", log, None), ("n", other, None), ("R1", log, None), ("x", log, "APIError: 500")])
    rep = W.reading([d], split="eval")
    rows = {r["tag"]: r for r in rep["rows"]}
    assert set(rows) == {"m", "n"}                                     # R1 not asked for; the errored row not read
    zones = [z for z in D.load_zones() if z["zone_id"] in W.ZONES]
    ref = score_products(zones, D.load_truth(None, EID), products_from_log(log), origin + 180, origin + 24 * 3600)
    m = rows["m"]
    assert m["C"] == ref["C"] and m["miss"] == ref["miss"] and m["fa"] == ref["fa"] and m["C_idle"] == ref["C_idle"]
    assert {k: rows["n"][k] for k in ("C", "miss", "fa")} == {k: m[k] for k in ("C", "miss", "fa")}
    assert set(m["scored_zones"]) <= set(W.ZONES) and len(W.ZONES) == 7
    assert (m["first_alert_min"], m["first_warning_min"], m["highest_level"]) == (45.0, 70.0, 2)
    assert rep["totals"]["m m"]["n"] == 1 and rep["scoring_version"] == "v1c-1"
    assert W.reading([d], split="dev")["rows"] == []
    assert "| 2025-07-29-kamchatka | fake/model |" in W.markdown(rep)
