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


def test_the_space_draws_ptwcs_real_warnings_beside_a_real_replay(W, tmp_path):
    """The V3 Space (real_track.ptwc): each real replay of an event with an R5 log carries PTWC's levels at the seven
    zones and the 7-zone rows of the player, PTWC and idle, the same as this script's; the viewer labels it PTWC's
    real warnings, never a human score; without the key or without an R5 log nothing is added."""
    HS2 = T.load_script("hub_space_v2")
    origin = D.iso_to_epoch(D.get_event(None, EID)["origin_utc"])
    r5 = {**_log(origin, [(30, {"HI-HILO": 1, "JP-SANRIKU": 2}), (52, {"HI-HILO": 2, "AS-PAGOPAGO": 1}),
                          (500, {"HI-HILO": 0, "AS-PAGOPAGO": 0})], "R5"), "policy": "R5",
          "levels_timeline": {"HI-HILO": [[D.epoch_to_iso(origin + 1800), 1], [D.epoch_to_iso(origin + 3120), 2],
                                          [D.epoch_to_iso(origin + 30000), 0]],
                              "JP-SANRIKU": [[D.epoch_to_iso(origin + 1800), 2]],
                              "HI-HONOLULU": [[D.epoch_to_iso(origin + 1800), 0]]}}
    model = {**_log(origin, [(80, {"HI-HILO": 2})]), "policy": "model"}
    idle = {**_log(origin, [], "R0"), "policy": "R0"}
    d = _run(tmp_path, "real", [("R5", r5, None), ("m", model, None), ("R0", idle, None)])
    zones = [z for z in D.load_zones() if z["zone_id"] in W.ZONES]
    want = {t: W.score_log(lg, zones, D.load_truth(None, EID), origin) for t, lg in (("R5", r5), ("m", model),
                                                                                    ("R0", idle))}

    def cfg(ptwc=True):
        return {"hub": "hub/v3", "seasons": [], "labels": {}, "space": {"real_events": [EID]},
                "real_track": {"runs": [d], **({"ptwc": True} if ptwc else {})}}

    out = tmp_path / "space"
    HS2.build(cfg(), out, isochrones=False, quiet=True, allow_placeholders=True)
    reps = {t: json.loads((out / "data" / "replays" / f"{EID}__{t}.json").read_text()) for t in ("R5", "m", "R0")}
    pw = reps["m"]["ptwc"]
    assert pw["reading"] == W.READING_VERSION and pw["zones"] == list(W.ZONES)
    assert pw["levels"] == {"HI-HILO": [[1800, 1], [3120, 2], [30000, 0]]}       # the seven zones, ever above none
    for key, tag in (("self", "m"), ("ptwc", "R5"), ("idle", "R0")):
        assert pw[key]["C"] == round(want[tag]["C"], 4) and pw[key]["miss"] == round(want[tag]["miss"], 4)
        assert pw[key]["first_warning_min"] == want[tag]["first_warning_min"]
    assert (pw["ptwc"]["first_alert_min"], pw["ptwc"]["first_warning_min"], pw["ptwc"]["highest_level"]) == (30.0, 52.0, 2)
    assert pw["self"]["first_warning_min"] == 80.0 and pw["idle"]["highest_level"] == 0
    assert reps["R5"]["ptwc"]["self"] == reps["R5"]["ptwc"]["ptwc"]
    js = (out / "app.js").read_text()
    assert "PTWC's real warnings" in js and "without hindsight" in js and "not a human score" in js
    assert "human score" not in js.replace("not a human score", "").replace("never a human score", "")
    HS2.build(cfg(ptwc=False), out, isochrones=False, quiet=True, allow_placeholders=True)
    assert "ptwc" not in json.loads((out / "data" / "replays" / f"{EID}__m.json").read_text())
    (d / "episodes" / f"{EID}.R5.json").unlink()
    HS2.build(cfg(), out, isochrones=False, quiet=True, allow_placeholders=True)
    assert "ptwc" not in json.loads((out / "data" / "replays" / f"{EID}__m.json").read_text())


def test_a_real_replay_does_not_pass_through_the_label_minute_cut(tmp_path, monkeypatch):
    """The Space's regret cut (hub_space_v2.oracle_block with regret.log_cut, for a V3 label from minute 2) is the
    simulated track's alone: a real-event build that cannot reach it writes the same replays, byte for byte."""
    from tsunamisim_v2 import regret as RG

    HS2 = T.load_script("hub_space_v2")
    origin = D.iso_to_epoch(D.get_event(None, EID)["origin_utc"])
    d = _run(tmp_path, "real", [("m", {**_log(origin, [(80, {"HI-HILO": 2})]), "policy": "model"}, None),
                                ("R0", {**_log(origin, [], "R0"), "policy": "R0"}, None)])
    cfg = {"hub": "hub/v3", "seasons": [], "labels": {}, "space": {"real_events": [EID]}, "real_track": {"runs": [d]}}
    HS2.build(cfg, tmp_path / "a", isochrones=False, quiet=True, allow_placeholders=True)

    def never(*a, **k):
        raise AssertionError("the real track reached the simulated track's regret")

    for mod, name in ((HS2, "oracle_block"), (RG, "log_cut"), (RG, "log_regret"), (RG, "minutes_cut")):
        monkeypatch.setattr(mod, name, never)
    HS2.build(cfg, tmp_path / "b", isochrones=False, quiet=True, allow_placeholders=True)
    files = sorted(p.name for p in (tmp_path / "a" / "data" / "replays").glob("*.json"))
    assert files == [f"{EID}__R0.json", f"{EID}__m.json"]
    for f in files:
        assert (tmp_path / "a" / "data" / "replays" / f).read_bytes() == (tmp_path / "b" / "data" / "replays" / f).read_bytes()
