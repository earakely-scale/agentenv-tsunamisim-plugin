"""V2 event directories on a SYNTHETIC toy season: V1's loaders validate them, V1's Session plays them with all 12
tools, and a red-team pass finds no scenario identity in any agent-visible file or tool output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fixtures import v2_season_toy as T
from fixtures.common import STUB_FORECAST

from tsunamisim_core import data as D
from tsunamisim_core import references as REF
from tsunamisim_core.session import Session
from tsunamisim_core.tools import TOOL_NAMES, call_tool
from tsunamisim_v2 import eventdir as E

V1 = Path(__file__).resolve().parents[1] / "data" / "v1"


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v2eventdir")
    store, darts = T.make_store(tmp / "greens.npz")
    cat = T.make_catalogue(store, tmp / "cat.npz")
    gen = T.load_script("v2_generate_season")
    cfg = T.season_config(gen, tmp, tmp / "cat.npz", store)
    gen.generate(cfg, 0, 2, 1, pool=T.ToyPool(darts))
    man = gen.merge(cfg.dir)
    return {"root": cfg.dir / "root", "man": man, "cat": cat, "cfg": cfg}


def test_v1_loaders_validate(season):
    root = season["root"]
    events = D.load_events(root)
    assert [e["event_id"] for e in events] == sorted(r["episode_id"] for r in season["man"]["episodes"])
    assert all(e["split"] == "eval" for e in events)
    assert len(D.load_zones(root)) == 46 and len(D.load_gauges_extra(root)) == 16
    for name in ("zones.json", "gauges_extra.json"):
        assert (root / name).read_bytes() == (V1 / name).read_bytes()
    for e in events:
        ed = D.load_event_data(root, e["event_id"])
        assert ed.gauges and ed.darts and ed.comcat and ed.bulletins == []
        assert ed.travel_times == {"zones": {}, "gauges": {}, "darts": {}}
        tr = D.load_truth(root, e["event_id"])
        assert set(tr["zones"]) == {z["zone_id"] for z in D.load_zones(root)}
        for d in ed.darts.values():
            assert np.all(np.diff(d.t) > 0)


def test_session_plays_with_all_twelve_tools(season):
    eid = season["man"]["episodes"][0]["episode_id"]
    s = Session(eid, season["root"], {"forecast_module": STUB_FORECAST})
    ed = D.load_event_data(season["root"], eid)
    gid = min(ed.gauges)
    st = min(ed.darts)
    zid = D.load_zones(season["root"])[0]["zone_id"]
    # wait (turn by turn) for the first synthetic solution with a magnitude, as an agent would
    while not s.done and not any(v.get("mag") is not None for v in s.visible_comcat()):
        call_tool(s, "end_turn", {})
    assert not s.done
    calls = [("get_situation", {}), ("get_earthquake", {}), ("get_bulletins", {}), ("list_zones", {}),
             ("list_gauges", {}), ("get_gauge", {"gauge_id": gid, "minutes": 120}), ("list_darts", {}),
             ("get_dart", {"station": st, "minutes": 120}), ("forecast", {"use_dart": True}),
             ("issue_product", {"levels": {zid: 1}, "headline": "Advisory for a test zone"}),
             ("set_reminder", {"minutes": 30}), ("end_turn", {})]
    assert sorted(n for n, _ in calls) == sorted(TOOL_NAMES)
    for name, args in calls:
        out = call_tool(s, name, args)
        assert not (isinstance(out, dict) and out.get("error")), (name, out)
    assert s.products and s.products[-1]["levels"] == {zid: 1}
    s2 = Session(eid, season["root"], {"forecast_module": STUB_FORECAST})
    REF.run_policy(s2, REF.make_policy("R3"))
    assert s2.done and s2.end_reason == "horizon"


def needles(season) -> list[str]:
    cat, cfg = season["cat"], season["cfg"]
    out = [cat.tag, str(cfg.seed), cat.digest()[:16]]
    for row in season["man"]["episodes"]:
        r = row["scenario"]["row"]
        out += [repr(float(cat.hypo[r, 0])), repr(float(cat.hypo[r, 1])), repr(float(cat.mw[r])),
                row["scenario"]["slip_sha256"][:16], row["oracle"]["sha256"][:16], row["real_day"]["block_id"]]
        _u, s = cat.scenario_slip(r)
        out += [repr(float(x)) for x in s]
        out += [repr(float(x)) for x in cat.eps[r]]
    return out


def test_red_team_no_scenario_identity_in_agent_visible_files(season):
    root = season["root"]
    assert E.audit(root, needles(season)) == []
    files = E.agent_visible_files(root)
    assert not any(p.name == "truth.json" for p in files)
    assert not any("oracle" in p.parts or p.suffix == ".npz" for p in files)
    for row in season["man"]["episodes"]:
        assert f"-{row['index']}" not in row["episode_id"].split("-", 2)[-1][:2]
        assert not (root / "events" / row["episode_id"] / "travel_times.json").exists()


def test_red_team_audit_catches_leaks(season, tmp_path):
    import shutil

    root = tmp_path / "root"
    shutil.copytree(season["root"], root)
    eid = season["man"]["episodes"][0]["episode_id"]
    p = root / "events" / eid / "dart" / min(D.load_event_data(root, eid).darts)
    p = p.with_suffix(".json")
    doc = json.loads(p.read_text())
    doc["distance_km"] = 812.4
    doc["cause"] = "seismic"
    p.write_bytes(E.dumps(doc))
    (root / "events" / eid / "travel_times.json").write_text("{}")
    probs = E.audit(root, needles(season))
    assert any("distance_km" in x for x in probs) and any("travel_times.json" in x for x in probs)
    g = min((root / "events" / eid / "gauges").glob("*.json"))
    gd = json.loads(g.read_text())
    gd["name"] = season["cat"].tag
    g.write_bytes(E.dumps(gd))
    assert any(season["cat"].tag in x for x in E.audit(root, needles(season)))


def test_tool_outputs_never_name_the_scenario(season):
    eid = season["man"]["episodes"][1]["episode_id"]
    s = Session(eid, season["root"], {"forecast_module": STUB_FORECAST})
    REF.run_policy(s, REF.make_policy("R2"))
    text = json.dumps([c["output"] for c in s.calls])
    for n in needles(season):
        assert n not in text, n


def test_dumps_is_deterministic_and_nan_free():
    obj = {"b": [1.0, float("nan"), np.float32(2.5)], "a": np.int64(3), "c": np.array([True, False])}
    assert E.dumps(obj) == b'{"b":[1.0,null,2.5],"a":3,"c":[true,false]}\n'
    assert E.dumps(obj, indent=1) == E.dumps(obj, indent=1)
