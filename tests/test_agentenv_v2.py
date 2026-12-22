"""A V2 Tier-1 episode on the AgentEnv server (docs/agentenv.md, "V2 episodes"): parity with scripts/run_episode.py.

One scripted agent plays the same episode of the SYNTHETIC toy season twice: through run_episode's own ModelDriver
(a fake model client) and through the env's MCP tools with the tsunamisim-hook post-turn hook on a stand-in gateway.
Every page message, every tool output, the tool list, the prompt and the presentation record must be the same, and
no cue word, episode id or real-day date reaches the agent. The script covers the console's paths: every tool, a
name outside the 11 (get_bulletins, end_turn), a call after stand_by, a turn ended by a reply with no stand_by, and a
turn ended at the 40-call limit. The real-event track (V1) is tests/test_agentenv.py's, unchanged."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import threading

import pytest

pytest.importorskip("agentenv_protocol")
pytest.importorskip("fastmcp")

from fastmcp import Client
from fixtures import v2_season_toy as T
from fixtures.common import STUB_FORECAST

from agentenv_tsunamisim import desk_tasks
from agentenv_tsunamisim.server import HIDDEN, MAX_CALLS_PER_TURN, TsunamiSimEnv, clock_iso, dumps, parse_time
from tsunamisim_core import data as D
from tsunamisim_core.prompt import PROMPT_VERSIONS, system_prompt
from tsunamisim_core.session import Session
from tsunamisim_v2 import present as PRES

CLOCK = "urn:agentenv:clock/v1"
MAX_TURNS = 7
SETTINGS = {"forecast_module": STUB_FORECAST, "max_turns": MAX_TURNS}
# words that would tell the agent the event is not real (hub_dataset_v2.AGENT_BANNED, plus the env's own name)
CUES = re.compile(r"simulat|synthetic|\bexercise\b|\bdrill\b|tier[- ]?1|\bseason\b|\breplay|\bv2-|tsunamisim|"
                  r"\bscor(e|ed|ing)\b", re.IGNORECASE)
REAL_DAY_DATE = re.compile(r"(?<![0-9])(19[0-9]{2}|20[01][0-9]|202[0-6])-[01][0-9]-[0-3][0-9]")


def _hook():
    spec = importlib.util.spec_from_file_location("tsunamisim_hook_v2", desk_tasks.ARTIFACTS / "tsunamisim-hook" /
                                                  "hook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOOK = _hook()


class Gateway:
    """The hook's view of the env: a frozen clock it advances, and tool calls as a role."""

    env_id = "tsunamisim"

    def __init__(self, client, t0: str):
        self.client, self.time = client, t0

    def supports(self, extension, method):
        return extension == CLOCK

    async def invoke(self, extension, method, params=None):
        if method == "advance":
            assert parse_time(params["virtual_time"]) >= parse_time(self.time)
            self.time = params["virtual_time"]
        return {"armed": True, "virtual_time": self.time}

    async def call_tool(self, tool, args, role):
        r = await self.client.call_tool(tool, args, raise_on_error=False, meta={"agentenv.io/role": role})
        return {"content": [{"type": "text", "text": r.content[0].text}], "isError": r.is_error}


class Turn:
    def __init__(self, env, last, reply):
        self.envs, self.last, self.agent_reply, self.records = [env], last, reply, []

    def record(self, entry):
        self.records.append(entry)

    def heartbeat(self):
        pass


def script(zones: list[str]) -> list[dict]:
    """The agent's steps: each {text, calls}; a step with no calls ends the turn without stand_by."""
    g = T.GAUGES_WITH_DATA[0]
    return [
        # page 1: every tool, two names outside the 11, a bad gauge, a product, a reminder, stand_by, one call after
        {"text": "Checking the alarm.", "calls": [("get_situation", {}), ("get_earthquake", {}), ("list_zones", {}),
                                                  ("list_darts", {}), ("list_gauges", {}), ("get_bulletins", {}),
                                                  ("end_turn", {})]},
        {"text": "Forecast and records.", "calls": [("forecast", {}), ("get_gauge", {"gauge_id": g, "minutes": 60}),
                                                    ("get_dart", {"station": T.DART_STATIONS[1], "minutes": 60}),
                                                    ("get_gauge", {"gauge_id": "nowhere:0"}),
                                                    ("list_gauges", {"zone_id": zones[0]})]},
        {"text": "Advisory issued; standing by.", "calls": [
            ("issue_product", {"levels": {zones[0]: 1, zones[1]: 2}, "headline": "Advisory for two zones"}),
            ("set_reminder", {"minutes": 30}), ("stand_by", {}), ("get_situation", {})]},
        # page 2: one call, then a reply with no request (the console stands by; the next page says so)
        {"text": "Looking.", "calls": [("get_situation", {})]},
        {"text": "Nothing new; waiting.", "calls": []},
        # page 3: 41 requests in one reply (the 41st is past the limit; the next page says so)
        {"text": "Polling.", "calls": [("get_situation", {})] * (MAX_CALLS_PER_TURN + 1)},
        # later pages: stand by until the episode ends
    ]


class FakeModel:
    """run_episode's model client: plays ``steps`` in order, then stands by."""

    def __init__(self, steps: list[dict]):
        self.steps, self.k, self.payloads, self.lock = list(steps), 0, [], threading.Lock()

    def call(self, method, path, payload=None, stats=None):
        with self.lock:
            self.payloads.append(payload)
            st = self.steps[self.k] if self.k < len(self.steps) else {"text": "Standing by.", "calls": [("stand_by", {})]}
            self.k += 1
        tcs = [{"id": f"c{self.k}_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
               for i, (n, a) in enumerate(st["calls"])]
        msg = {"role": "assistant", "content": st["text"], **({"tool_calls": tcs} if tcs else {})}
        return ({"choices": [{"message": msg, "finish_reason": "tool_calls" if tcs else "stop"}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 10}}, {})


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("agentenv-v2")
    store, darts = T.make_store(tmp / "greens.npz")
    T.make_catalogue(store, tmp / "cat.npz")
    gen = T.load_script("v2_generate_season")
    cfg = T.season_config(gen, tmp, tmp / "cat.npz", store)
    gen.generate(cfg, 0, 1, 1, pool=T.ToyPool(darts))
    man = gen.merge(cfg.dir)
    root = cfg.dir / "root"
    return {"tmp": tmp, "dir": cfg.dir, "root": str(root), "eid": man["episodes"][0]["episode_id"],
            "zones": [z["zone_id"] for z in D.load_zones(root)]}


@pytest.fixture(scope="module")
def runner(season, monkeypatch_module):
    """The episode through run_episode's ModelDriver: its turns (page message, tool messages) as the model got them."""
    run_mod = T.load_script("run_episode")
    captured = {}
    orig = run_mod.context

    def context(system, turns, *a, **k):
        captured["turns"] = turns
        return orig(system, turns, *a, **k)

    monkeypatch_module.setattr(run_mod, "context", context)
    a = run_mod.argparse.Namespace(
        model="fake/agent", base_url="http://localhost:9/v1", reasoning_effort="high", temperature=None,
        max_completion_tokens=None, timeout=5.0, retries=0, no_echo=False, drop_unsupported_params=False,
        data_root=season["root"], forecast_module=STUB_FORECAST, max_turns=MAX_TURNS, max_tool_calls=None,
        policy=None, ssm_param=None, aws_profile=None, aws_region=None, nudges=0, cache_control="auto", world="auto")
    client = FakeModel(script(season["zones"]))
    s = Session(season["eid"], season["root"], SETTINGS)
    record: dict = {}
    _notes, _usage, error = run_mod.ModelDriver(a, client=client).run(s, record)
    assert error is None
    turns = [{"page": t["messages"][0]["content"],
              "outputs": [(m["_name"], m["content"]) for m in t["messages"] if m["role"] == "tool"]}
             for t in captured["turns"]]
    return {"turns": turns, "record": record, "payload": client.payloads[0], "session": s}


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


async def _play_env(season) -> dict:
    env = TsunamiSimEnv(data_root=season["root"])
    loaded = env.load(season["eid"], SETTINGS)
    gateway = Gateway(None, clock_iso(env.session.now))
    steps = script(season["zones"])
    turns = [{"page": env.first_page, "outputs": []}]
    async with Client(env.create_app()) as client:
        gateway.client = client
        listed = await client.list_tools()
        k = 0
        while True:
            st = steps[k] if k < len(steps) else {"text": "Standing by.", "calls": [("stand_by", {})]}
            k += 1
            for name, args in st["calls"]:
                r = await client.call_tool(name, args, raise_on_error=False)
                turns[-1]["outputs"].append((name, r.content[0].text))
            if st["calls"] and not env.turn_closed and not env.session.done:
                continue                                   # the agent goes on in the same turn
            answer = await HOOK.post_turn(Turn(gateway, False, st["text"]), {"env_id": "tsunamisim"})
            if answer == {"end": "episode_over"}:
                break
            turns.append({"page": answer["message"], "outputs": []})
        episode = json.loads((await client.call_tool("episode", {}, meta={"agentenv.io/role": "hook"})).content[0].text)
    return {"env": env, "loaded": loaded, "listed": listed, "turns": turns, "episode": episode}


@pytest.fixture(scope="module")
def served(season):
    return asyncio.run(_play_env(season))


# ---------------------------------------------------------------- parity with run_episode

def test_tool_list_is_the_presentations_eleven(runner, served):
    want = [t["function"] for t in runner["payload"]["tools"]]
    assert [w["name"] for w in want] == list(PRES.TOOL_ORDER) and len(want) == 11
    listed = served["listed"]
    assert [(t.name, t.description, t.inputSchema) for t in listed[:11]] == \
        [(w["name"], w["description"], w["parameters"]) for w in want]
    assert [t.name for t in listed[11:]] == list(HIDDEN)
    assert not {"end_turn", "get_bulletins"} & {t.name for t in listed}


def test_prompt_and_first_page_match_the_runner(season, runner, served):
    task = {st["id"]: st for st in desk_tasks.steps(season["eid"], data_root=season["root"], settings=SETTINGS)}
    play = task["play"]
    runner_system = runner["payload"]["messages"][0]["content"]
    # the runner's prompt adds one sentence on how it condenses older pages; an AgentEnv agent keeps its own context
    s = Session(season["eid"], season["root"], SETTINGS)
    with_note = system_prompt(s.zones, s.settings, context_note=True, world=PRES.WORLD)
    plain = system_prompt(s.zones, s.settings, world=PRES.WORLD)
    assert runner_system == PRES.Presenter(s).text(with_note)
    assert play["system_prompt"] == PRES.Presenter(s).text(plain)
    assert len(with_note) > len(plain) and with_note.replace("older pages stay", "") != with_note
    assert play["prompt"] == served["env"].first_page == runner["turns"][0]["page"]
    assert task["clock"]["virtual_time"] == clock_iso(s.wakes[0]["t"])     # the gateway clock stays internal
    assert served["loaded"]["world"] == "v2t1" and served["loaded"]["prompt_version"] == PROMPT_VERSIONS["v2t1"]
    assert served["loaded"]["present_version"] == PRES.PRESENT_VERSION


def test_every_page_and_tool_output_matches_the_runner(runner, served):
    rt, st = runner["turns"], served["turns"]
    assert len(rt) == len(st) == MAX_TURNS
    assert sum(len(t["outputs"]) for t in st) == 16 + 1 + (MAX_CALLS_PER_TURN + 1) + (MAX_TURNS - 3)
    for k, (a, b) in enumerate(zip(rt, st, strict=True), 1):
        assert b["page"] == a["page"], f"page {k}"
        assert b["outputs"] == a["outputs"], f"page {k}"
    # the console's paths were all taken
    out1 = dict(st[0]["outputs"])
    assert json.loads(out1["get_bulletins"])["error"].startswith("Console: no request named")
    assert json.loads(out1["end_turn"])["error"].startswith("Console: no request named")
    assert json.loads(out1["stand_by"]) == PRES.STOOD_BY
    assert st[0]["outputs"][-1] == ("get_situation", dumps({"error": PRES.AFTER_STAND_BY}))
    assert st[2]["page"].startswith(PRES.NOTE_IMPLICIT_END + "\n\n")
    assert st[2]["outputs"][-1] == ("get_situation", dumps({"error": PRES.CAP_ERROR}))
    assert sum(1 for _n, o in st[2]["outputs"] if "error" not in json.loads(o)) == MAX_CALLS_PER_TURN
    assert st[3]["page"].startswith(PRES.NOTE_FORCED_END + "\n\n")


def test_presentation_record_and_log_match_the_runner(season, runner, served):
    ep = served["episode"]
    assert ep["harness"]["present"] == runner["record"]["present"]
    assert ep["harness"]["world"] == "v2t1" and ep["harness"]["prompt_version"] == "p6-v2t1"
    assert ep["end_reason"] == runner["session"].end_reason == "turn_cap"
    # the session played the same calls at the same internal times: the logs' calls agree
    s_env, s_run = served["env"].session, runner["session"]
    assert [(c["name"], c["t_utc"], json.dumps(c["output"], sort_keys=True)) for c in s_env.calls] == \
        [(c["name"], c["t_utc"], json.dumps(c["output"], sort_keys=True)) for c in s_run.calls]
    assert [p["levels_set"] if "levels_set" in p else p.get("levels") for p in s_env.products] == \
        [p["levels_set"] if "levels_set" in p else p.get("levels") for p in s_run.products]


def test_the_agent_sees_no_cue_no_id_and_no_real_day_date(season, served):
    task = {st["id"]: st for st in desk_tasks.steps(season["eid"], data_root=season["root"], settings=SETTINGS)}
    seen = [task["play"]["system_prompt"]] + [t.description or "" for t in served["listed"][:11]]
    for t in served["turns"]:
        seen.append(t["page"])
        seen += [o for _n, o in t["outputs"]]
    ev = D.get_event(season["root"], season["eid"])
    for text in seen:
        assert not CUES.search(text), CUES.search(text)[0]
        assert season["eid"] not in text and (not ev.get("comcat_id") or ev["comcat_id"] not in text)
        assert not REAL_DAY_DATE.search(text), REAL_DAY_DATE.search(text)[0]


def test_v2_root_lists_v2_tools_before_a_load(season):
    async def run():
        async with Client(TsunamiSimEnv(data_root=season["root"]).create_app()) as client:
            return await client.list_tools()

    names = [t.name for t in asyncio.run(run())]
    assert names == [*PRES.TOOL_ORDER, *HIDDEN]


def test_v2_log_scores_with_score_logs(season, served, tmp_path):
    rep = T.load_script("v2_season_report")
    rep.play(season["dir"], ("R0", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    run = tmp_path / "agentenv-run"
    (run / "episodes").mkdir(parents=True)
    ep = served["episode"]
    (run / "episodes" / f"{season['eid']}.{ep['tag']}.json").write_text(json.dumps(ep))
    out = rep.score_logs(season["dir"], run, tag=ep["tag"])[0]
    assert out["n_logs"] == 1 and out["warnings"] == []
    assert out["episodes"][0]["data_check"] == "events.json hash matches"


def test_v2_bundle_readme_says_simulated(season, tmp_path):
    desk_tasks.generate(tmp_path / "bundle", data_root=season["root"], settings=SETTINGS)
    txt = (tmp_path / "bundle" / "README.md").read_text()
    assert "SIMULATED" in txt and "not told" in txt
    task = json.loads((tmp_path / "bundle" / "tasks" / f"{season['eid']}.json").read_text())
    play = next(st for st in task if st["id"] == "play")
    assert "duty scientist on watch" in play["system_prompt"] and "replay of a real earthquake" not in play["system_prompt"]
