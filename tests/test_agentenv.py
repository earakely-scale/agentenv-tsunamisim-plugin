"""TsunamiSimEnv on AgentEnv, in process: the env's MCP tool surface, role gating, load, the frozen clock, the
tsunamisim-hook post-turn hook and the tsunamisim-verifier, and parity: a full R3 episode played through the env's
tools and the hook (a stand-in gateway with a frozen clock) scores byte-identically to a shadow in-process Session and
to tsunamisim_core's own run_policy. The fixture tests use the SYNTHETIC event; one parity test plays a real event."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("agentenv_protocol")
pytest.importorskip("fastmcp")

import httpx
from fastmcp import Client
from fixtures.common import EID, FIXTURE_ROOT, REPO, SETTINGS
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from agentenv_tsunamisim import desk_tasks
from agentenv_tsunamisim.grading import grade, reward
from agentenv_tsunamisim.server import (
    HIDDEN,
    MAX_CALLS_PER_TURN,
    TURN_OVER,
    TsunamiSimEnv,
    clock_iso,
    dumps,
    parse_time,
)
from agentenv_tsunamisim.shadow import Shadow, make_policy
from tsunamisim_core import data as D
from tsunamisim_core import references
from tsunamisim_core.logs import episode_log, score_session
from tsunamisim_core.prompt import system_prompt
from tsunamisim_core.references import run_policy
from tsunamisim_core.scoring import minute_grid, score_levels
from tsunamisim_core.session import Session
from tsunamisim_core.tools import TOOL_SPECS, call_tool

CLOCK = "urn:agentenv:clock/v1"
HOOK_META = {"agentenv.io/role": "hook"}
ROOT = str(FIXTURE_ROOT)
REAL_EVENT = "2021-03-04-kermadec"
NULL_EVENT = "2021-07-29-chignik"      # no observed zone reached 0.3 m: C_idle = 0
ADVISORY_EVENT = "2012-10-28-haida-gwaii"   # an advisory where always-max costs more than idle
# Keys only truth.json and the scorer carry: no agent tool output may hold one.
TRUTH_KEYS = {"H2", "T_z", "T_end", "completeness", "censored", "detide", "truth_version", "S_event", "C_idle",
              "miss", "fa", "fa_zone_hours", "stratum", "score", "per_zone", "per_threshold", "has_truth"}


def module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOOK = module(desk_tasks.ARTIFACTS / "tsunamisim-hook" / "hook.py", "tsunamisim_hook_under_test")
VERIFY = module(desk_tasks.ARTIFACTS / "tsunamisim-verifier" / "verify.py", "tsunamisim_verify_under_test")


class Gateway:
    """The hook's view of a deployed env: a frozen clock it advances, and tool calls as a role (stamped in _meta, as
    the gateway's /step stamps them)."""

    env_id = "tsunamisim"

    def __init__(self, client: Client, t0: str):
        self.client, self.time, self.roles = client, t0, []

    def supports(self, extension, method):
        return extension == CLOCK

    async def invoke(self, extension, method, params=None):
        if method == "advance":
            assert parse_time(params["virtual_time"]) >= parse_time(self.time)
            self.time = params["virtual_time"]
        return {"armed": True, "virtual_time": self.time}

    async def call_tool(self, tool, args, role):
        self.roles.append(role)
        result = await self.client.call_tool(tool, args, raise_on_error=False, meta={"agentenv.io/role": role})
        return {"content": [{"type": "text", "text": result.content[0].text}], "isError": result.is_error}

    def clock(self) -> httpx.MockTransport:
        """The gateway's get_time, for the env's sync_time."""
        return httpx.MockTransport(lambda request: httpx.Response(200, json={"virtual_time": self.time}))


class Turn:
    def __init__(self, env, number, last, reply):
        self.envs, self.number, self.last, self.agent_reply, self.records = [env], number, last, reply, []

    def record(self, entry):
        assert not {"hook", "turn"} & set(entry)
        self.records.append(entry)

    def heartbeat(self):
        pass


def step_app(client: Client) -> Starlette:
    """The gateway's /step, as the verifier calls it: the AgentEnv-Role header becomes the call's role."""

    async def step(request):
        body = await request.json()
        role = request.headers.get("AgentEnv-Role", "default")
        result = await client.call_tool(body["tool_name"], body.get("arguments") or {}, raise_on_error=False,
                                        meta={"agentenv.io/role": role})
        return JSONResponse({"content": [{"type": "text", "text": result.content[0].text}],
                             "isError": result.is_error})

    return Starlette(routes=[Route("/step", step, methods=["POST"])])


async def hidden(client, name, args=None):
    return json.loads((await client.call_tool(name, args or {}, meta=HOOK_META)).content[0].text)


def keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from keys(v)


async def play(event_id: str, root: str | None, settings: dict | None, policy_name: str, *, cut: int | None = None):
    """Play ``policy_name`` through the env's tools (default role), ending each turn with end_turn, and wake it with
    the post-turn hook on a frozen clock; the shadow Session plays the same calls in lockstep."""
    shadow = Session(event_id, root, settings)
    gateway = Gateway(None, clock_iso(shadow.now))
    env = TsunamiSimEnv(data_root=root, http_transport=gateway.clock())
    env.load(event_id, settings)
    loop = asyncio.get_running_loop()
    report = {"answers": [], "problems": [], "outputs": [], "replies": {}}
    async with Client(env.create_app()) as client:
        gateway.client = client
        await env.sync_time("http://gateway/clock/time")

        def send(name, args):
            out = asyncio.run_coroutine_threadsafe(client.call_tool(name, args, raise_on_error=False), loop).result()
            report["outputs"].append(out.content[0].text)
            return out.content[0].text

        sh = Shadow(shadow, send)
        policy = make_policy(policy_name)
        wake, k = shadow.wakes[-1], 1
        while True:
            await asyncio.to_thread(sh.act, policy, wake)
            if not shadow.done:
                ended = (await client.call_tool("end_turn", {})).content[0].text
                assert ended == '{"ended_turn":true}'
                after = (await client.call_tool("get_situation", {})).content[0].text
                assert after == dumps({"error": TURN_OVER})
            reply = f"turn {k}: done"
            report["replies"][k] = reply
            turn = Turn(gateway, k, k == cut, reply)
            answer = await HOOK.post_turn(turn, {"env_id": "tsunamisim"})
            report["answers"].append((answer, turn.records))
            if k == cut:
                assert answer is None and env.session.done
                while not shadow.done:
                    call_tool(shadow, "end_turn", {})
                break
            if not shadow.done:
                call_tool(shadow, "end_turn", {})
            if shadow.done:
                if answer != {"end": "episode_over"}:
                    report["problems"].append(f"turn {k}: the hook answered {answer}, not episode_over")
                break
            if answer != {"message": shadow.wakes[-1]["digest"]}:
                report["problems"].append(f"turn {k}: the hook's message is not the shadow's wake digest")
            if abs(parse_time(gateway.time) - shadow.now) > 1e-3:
                report["problems"].append(f"turn {k}: the gateway clock reads {gateway.time}, the session "
                                          f"{clock_iso(shadow.now)}")
            wake, k = shadow.wakes[-1], k + 1
        report["problems"] += sh.problems
        report.update(calls=sh.calls, turns=k, roles=set(gateway.roles), shadow=shadow, env=env)
        report["grade"] = await hidden(client, "grade")
        report["episode"] = await hidden(client, "episode")
        report["agent_grade"] = await client.call_tool("grade", {}, raise_on_error=False)
        report["agent_episode"] = await client.call_tool("episode", {}, raise_on_error=False)
        transport = httpx.ASGITransport(app=step_app(client))
        VERIFY.httpx = SimpleNamespace(AsyncClient=lambda: httpx.AsyncClient(transport=transport))
        try:
            report["verify"] = await VERIFY.verify("http://gateway/mcp")
        finally:
            VERIFY.httpx = httpx
    return report


@pytest.fixture(scope="module")
def r3_fixture():
    return asyncio.run(play(EID, ROOT, SETTINGS, "R3"))


# ---------------------------------------------------------------- the tool surface


def test_tools_listed_as_core_specs():
    async def run():
        async with Client(TsunamiSimEnv(data_root=ROOT).create_app()) as client:
            return await client.list_tools()

    listed = asyncio.run(run())
    want = [t["function"] for t in TOOL_SPECS]
    assert len(want) == 12
    assert [(t.name, t.description, t.inputSchema) for t in listed[:12]] == \
        [(w["name"], w["description"], w["parameters"]) for w in want]
    assert [t.name for t in listed[12:]] == list(HIDDEN)
    assert all(t.meta and t.meta.get("agentenv.io/hiddenByDefault") for t in listed[12:])
    assert not any((t.meta or {}).get("agentenv.io/hiddenByDefault") for t in listed[:12])


def test_role_gating_and_no_episode():
    async def run():
        env = TsunamiSimEnv(data_root=ROOT)
        async with Client(env.create_app()) as client:
            before = (await client.call_tool("get_situation", {})).content[0].text
            env.load(EID, SETTINGS)
            out = {}
            for role in (None, "default", "agent", "hook"):
                meta = {"agentenv.io/role": role} if role else None
                out[role] = [await client.call_tool(name, {}, raise_on_error=False, meta=meta) for name in HIDDEN]
            return before, out

    before, out = asyncio.run(run())
    assert json.loads(before) == {"error": "no_episode: load an event with urn:tsunamisim:load-event/v1 first"}
    for role in (None, "default", "agent"):
        for name, result in zip(HIDDEN, out[role]):
            assert result.is_error and result.content[0].text == f"{name} answers the 'hook' role only", (role, name)
    next_wakeup, advance_to, episode, grade_ = out["hook"]
    assert not next_wakeup.is_error and json.loads(next_wakeup.content[0].text)["at_utc"] == "2099-01-01T00:10:00Z"
    assert advance_to.is_error and "virtual_time" in advance_to.content[0].text   # a schema error, not a refusal
    assert not episode.is_error and "score" not in json.loads(episode.content[0].text)
    assert grade_.is_error and "not over" in grade_.content[0].text


def test_load_through_the_extension_route():
    async def run():
        env = TsunamiSimEnv(data_root=ROOT)
        app = env.create_app().http_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://env") as http:
            card = (await http.get("/.well-known/agent-env.json")).json()
            bad = await http.post("/agentenv/ext/load", json={"event_id": "1900-01-01-nowhere"})
            unknown = await http.post("/agentenv/ext/load", json={"event_id": EID, "settings": {"surprise": 1}})
            ok = await http.post("/agentenv/ext/load", json={"event_id": EID, "settings": SETTINGS})
            again = await http.post("/agentenv/ext/load", json={"event_id": EID, "settings": SETTINGS})
        return env, card, bad, unknown, ok, again

    env, card, bad, unknown, ok, again = asyncio.run(run())
    uris = {e["uri"] for e in card["capabilities"]["extensions"]}
    assert uris == {"urn:tsunamisim:load-event/v1", CLOCK}
    assert bad.status_code >= 400 and "unknown event" in bad.text
    assert unknown.status_code >= 400 and "surprise" in unknown.text
    assert ok.status_code == 200
    assert ok.json() == {"event_id": EID, "virtual_time": "2099-01-01T00:03:00Z", "t_start_utc": "2099-01-01T00:03:00Z",
                         "horizon_utc": "2099-01-01T09:15:00Z", "horizon_source": "truth", "n_zones": 3,
                         "solution_source": "comcat", "turn": 1}
    assert again.status_code >= 400 and "already loaded" in again.text
    assert env.session.event_id == EID and env.session.settings["merge_s"] == 300


def test_frozen_clock_gates_advance_to():
    async def run():
        clock = {"t": "2099-01-01T00:04:00Z"}
        env = TsunamiSimEnv(data_root=ROOT, http_transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"virtual_time": clock["t"]})))
        env.load(EID, SETTINGS)
        with pytest.raises(ValueError, match="arm the clock"):
            await env.sync_time("http://gateway/clock/time")
        assert env.time_url is None
        clock["t"] = "2099-01-01T00:03:00Z"
        synced = await env.sync_time("http://gateway/clock/time")
        async with Client(env.create_app()) as client:
            nxt = await hidden(client, "next_wakeup")
            wrong = await client.call_tool("advance_to", {"virtual_time": "2099-01-01T00:20:00Z"},
                                           raise_on_error=False, meta=HOOK_META)
            stale = await client.call_tool("advance_to", {"virtual_time": nxt["advance_utc"]}, raise_on_error=False,
                                           meta=HOOK_META)
            clock["t"] = nxt["advance_utc"]
            moved = await hidden(client, "advance_to", {"virtual_time": nxt["advance_utc"], "reply": "first"})
        return synced, nxt, wrong, stale, moved, env

    synced, nxt, wrong, stale, moved, env = asyncio.run(run())
    assert synced["session_time"] == synced["virtual_time"] == "2099-01-01T00:03:00Z"
    assert (nxt["at_utc"], nxt["reasons"], nxt["done"]) == ("2099-01-01T00:10:00Z", ["bulletin"], False)
    assert wrong.is_error and "next step is at 2099-01-01T00:10:00Z" in wrong.content[0].text
    assert stale.is_error and "gateway clock reads 2099-01-01T00:03:00Z" in stale.content[0].text
    assert moved["wake"]["turn"] == 2 and moved["wake"]["virtual_time"] == "2099-01-01T00:10:00Z"
    assert moved["message"] == env.session.wakes[-1]["digest"] and env.session.now == parse_time(nxt["at_utc"])
    assert env.replies == {1: ["first"]}
    assert [c["name"] for c in env.session.calls] == ["end_turn"]       # stale and wrong advances changed nothing


def test_turn_closes_after_end_turn_and_after_40_calls():
    async def run():
        env = TsunamiSimEnv(data_root=ROOT)
        env.load(EID, SETTINGS)
        async with Client(env.create_app()) as client:
            outs = [(await client.call_tool("list_zones", {})).content[0].text for _ in range(MAX_CALLS_PER_TURN + 1)]
            end = (await client.call_tool("end_turn", {})).content[0].text
            gateway = Gateway(client, clock_iso(env.session.now))
            answer = await HOOK.post_turn(Turn(gateway, 1, False, "busy"), {})
            again = (await client.call_tool("end_turn", {})).content[0].text
            later = (await client.call_tool("get_situation", {})).content[0].text
        return env, outs, end, answer, again, later

    env, outs, end, answer, again, later = asyncio.run(run())
    assert all("zones" in json.loads(o) for o in outs[:MAX_CALLS_PER_TURN])
    assert json.loads(outs[-1]) == json.loads(end) == {"error": TURN_OVER}
    assert answer == {"message": env.session.wakes[1]["digest"]}
    assert json.loads(again) == {"ended_turn": True} and json.loads(later) == {"error": TURN_OVER}
    assert [c["name"] for c in env.session.calls] == ["list_zones"] * MAX_CALLS_PER_TURN + ["end_turn"]


def test_budget_on_the_env_and_a_hard_stop_at_the_hooks_end_turn():
    """Through the env's tools: past the budget only issue_product runs; when the hook's end_turn would be the hard
    stop, next_wakeup says so (end tool_cap, no clock move) and advance_to ends the episode without a wake-up."""
    async def run():
        env = TsunamiSimEnv(data_root=ROOT)
        env.load(EID, {**SETTINGS, "max_tool_calls": 3, "tool_cap_grace": 2})
        async with Client(env.create_app()) as client:
            outs = [json.loads((await client.call_tool("list_zones", {})).content[0].text) for _ in range(3)]
            refused = json.loads((await client.call_tool("get_situation", {})).content[0].text)
            await client.call_tool("end_turn", {})
            nxt = await hidden(client, "next_wakeup")
            moved = await hidden(client, "advance_to", {"virtual_time": nxt["advance_utc"], "reply": "out of calls"})
        return env, outs, refused, nxt, moved

    env, outs, refused, nxt, moved = asyncio.run(run())
    s = env.session
    assert "tool budget exhausted" in outs[-1]["notice"] and s.tool_cap_t == s.t_start
    assert refused["error"].startswith("tool budget exhausted (3/3): only issue_product is available")
    assert nxt["end"] == "tool_cap" and not nxt["done"] and nxt["advance_utc"] == clock_iso(s.t_start)
    assert moved == {"wake": None, "message": None, "done": True, "end_reason": "tool_cap"}
    assert s.done and s.end_reason == "tool_cap" and len(s.calls) == 5 and len(s.wakes) == 1
    assert env.replies == {1: ["out of calls"]}


# ---------------------------------------------------------------- parity and the artifacts


def test_r3_parity_fixture(r3_fixture):
    rep = r3_fixture
    shadow = rep["shadow"]
    assert rep["problems"] == []
    assert rep["roles"] == {"hook"} and rep["calls"] > 10 and rep["turns"] > 10
    ref = Session(EID, ROOT, SETTINGS)
    run_policy(ref, make_policy("R3"))
    want = grade(shadow)
    assert dumps(rep["grade"]) == dumps(want)
    assert dumps(rep["grade"]["score"]) == dumps(score_session(ref))
    notes = {k: {"text": [v]} for k, v in rep["replies"].items()}
    assert rep["episode"] == json.loads(dumps(episode_log(shadow, "agent", "agentenv", turn_notes=notes)))
    assert [c["name"] for c in rep["env"].session.calls] == [c["name"] for c in ref.calls]
    g = rep["grade"]
    assert g["reward_basis"] == "anchored_idle" and g["reward"] == round(0.5 + 0.5 * want["score"]["S_event"], 6)


def test_truth_isolation(r3_fixture):
    rep = r3_fixture
    assert len(rep["outputs"]) == rep["calls"]
    for text in rep["outputs"]:
        assert not TRUTH_KEYS & set(keys(json.loads(text))), text[:200]
    for message, _ in rep["answers"]:
        if message and "message" in message:
            assert "S_event" not in message["message"] and "C_idle" not in message["message"]
    for result in (rep["agent_grade"], rep["agent_episode"]):
        assert result.is_error and "'hook' role only" in result.content[0].text


def test_hook_records_and_end(r3_fixture):
    rep = r3_fixture
    shadow = rep["shadow"]
    woke = [records[-1] for answer, records in rep["answers"][:-1]]
    want = shadow.wakes[1:]
    assert [(r["session_turn"], r["reasons"]) for r in woke] == [(w["turn"], w["reasons"]) for w in want]
    assert [parse_time(r["at"]) for r in woke] == pytest.approx([w["t"] for w in want], abs=1e-3)
    last_answer, last_records = rep["answers"][-1]
    assert last_answer == {"end": "episode_over"} and last_records[-1]["end_reason"] == "horizon"


def test_verifier_reports_the_grade(r3_fixture):
    rep = r3_fixture
    rows = {r["criterion"]: r for r in rep["verify"]}
    main = rows["tsunamisim"]
    g = rep["grade"]
    assert main["weight"] == 1.0 and main["score"] == g["reward"] and main["metadata"]["grade"] == g
    assert {k: main["metadata"][k] for k in ("S_event", "C", "miss", "fa")} == {k: g[k] for k in ("S_event", "C",
                                                                                                  "miss", "fa")}
    assert main["episode"] == rep["episode"]
    assert [rows[k]["score"] for k in ("S_event", "C", "miss", "fa")] == [g["S_event"], g["C"], g["miss"], g["fa"]]
    assert all(rows[k]["weight"] == 0.0 for k in ("S_event", "C", "miss", "fa"))


def test_last_turn_runs_the_desk_to_the_end():
    rep = asyncio.run(play(EID, ROOT, SETTINGS, "R2", cut=3))
    assert rep["problems"] == []
    answer, records = rep["answers"][-1]
    assert answer is None and records[-1]["end"] == "episode_over" and len(records[-1]["passed"]) > 3
    assert rep["env"].session.done and rep["env"].session.end_reason == "horizon"
    assert dumps(rep["grade"]["score"]) == dumps(score_session(rep["shadow"]))


def test_episode_ending_inside_a_turn():
    """The tool-call hard stop (budget + grace) ends the episode in the middle of a turn: the hook ends the
    conversation, the turn's reply is still its note, and the grade and log match the shadow's."""
    settings = {**SETTINGS, "max_tool_calls": 12, "tool_cap_grace": 3}
    rep = asyncio.run(play(EID, ROOT, settings, "R3"))
    shadow = rep["shadow"]
    assert rep["problems"] == [] and shadow.end_reason == "tool_cap" and len(shadow.calls) == 15
    assert shadow.tool_cap_t is not None and rep["episode"]["tool_cap_utc"] is not None
    assert rep["answers"][-1][0] == {"end": "episode_over"}
    assert rep["answers"][-1][1][-1]["end_reason"] == "tool_cap"
    notes = {k: {"text": [v]} for k, v in rep["replies"].items()}
    assert rep["episode"] == json.loads(dumps(episode_log(shadow, "agent", "agentenv", score=True, turn_notes=notes)))
    assert shadow.turn in rep["env"].replies
    assert dumps(rep["grade"]) == dumps(grade(shadow))


def test_null_event_reward():
    """A null event (C_idle = 0, S_event undefined) is rewarded 1 - C / C_max: 1 for silence, about 0 for always-max."""
    graded = {}
    for name in ("R0", "R1"):
        s = Session(NULL_EVENT)
        run_policy(s, make_policy(name))
        graded[name] = grade(s)
    idle, loud = graded["R0"], graded["R1"]
    assert idle["C_idle"] == 0.0 and idle["S_event"] is None and idle["reward_basis"] == "null"
    assert idle["C"] == 0.0 and idle["reward"] == 1.0 and idle["C_max"] > 0
    assert loud["reward_basis"] == "null" and 0.0 <= loud["reward"] < 0.01
    assert loud["reward"] == round(1 - loud["C"] / loud["C_max"], 6)


def test_reward_worked_numbers():
    """The anchored reward by hand: C_idle 10, C_max 100 (non-null) and C_idle 0, C_max 50 (null)."""
    cases = [(0.0, 1.0), (5.0, 0.75), (10.0, 0.5), (60.0, 0.25), (110.0, 0.0)]
    assert [reward(c, 10.0, 100.0) for c, _ in cases] == [(r, "anchored_idle") for _, r in cases]
    assert [reward(c, 0.0, 50.0) for c in (0.0, 10.0, 50.0)] == [(1.0, "null"), (0.8, "null"), (0.0, "null")]
    assert reward(110.000004, 10.0, 100.0) == (0.0, "anchored_idle")       # rounding residue is clamped
    with pytest.raises(ValueError, match="outside"):
        reward(120.0, 10.0, 100.0)                                           # C > C_idle + C_max: a scorer bug


def test_reward_is_anchored_at_idle():
    """On the fixture (a threat): idle 0.5, the clairvoyant 1, R3 in between at 0.5 + 0.5 S_event. On a real advisory
    where always-max costs more than idle (Haida Gwaii 2012), level 3 everywhere from the first minute costs C_max
    (it misses nothing) and gets 0.5 C_idle / C_max, in (0, 0.5): worse than idle, as it should be."""
    got = {}
    for name in ("R0", "clairvoyant", "R3"):
        s = Session(EID, ROOT, SETTINGS)
        run_policy(s, references.make_policy(name))
        got[name] = grade(s)
    assert got["R0"]["reward"] == 0.5 and got["R0"]["S_event"] == 0.0
    assert got["clairvoyant"]["C"] == 0.0 and got["clairvoyant"]["reward"] == 1.0
    r3 = got["R3"]
    assert 0.5 < r3["reward"] < 1.0 and r3["reward"] == round(0.5 + 0.5 * r3["S_event"], 6)
    assert all(g["reward_basis"] == "anchored_idle" and g["C_max"] > 0 for g in got.values())

    s = Session(ADVISORY_EVENT)
    s.schedule_product(s.t_start, {z: 3 for z in s.zone_ids}, "always-max from the first minute", by="test")
    run_policy(s, references.make_policy("R0"))
    g = grade(s)
    assert g["stratum"] == "advisory" and g["C"] == pytest.approx(g["C_max"], abs=1e-5) and g["C"] > g["C_idle"] > 0
    assert 0.0 < g["reward"] < 0.5
    assert g["reward"] == pytest.approx(0.5 * g["C_idle"] / g["C_max"], abs=1e-5)
    assert g["reward"] == pytest.approx(0.5 * (1 - (g["C"] - g["C_idle"]) / g["C_max"]), abs=1e-6)


def test_reward_bound_holds_for_any_levels():
    """No level matrix costs more than C_idle + C_max (miss at most idle's, false alarms at most always-max's), so the
    reward of random level matrices on the fixture and on a real advisory never leaves [0, 1] and never raises. The
    shipped per-zone, per-threshold coefficients differ by orders of magnitude between zones and thresholds; the bound
    is also checked with coefficients drawn at random per zone and threshold, some of them 0."""
    rng = np.random.default_rng(20261217)
    for event_id, root, settings in ((EID, ROOT, SETTINGS), (ADVISORY_EVENT, None, None), (REAL_EVENT, None, None)):
        s = Session(event_id, root, settings)
        truth = D.load_truth(s.root, s.event_id)
        grid = minute_grid(s.t_start, s.horizon)
        shape = (len(s.zone_ids), grid.size)
        args = (s.zone_ids, truth, grid)
        drawn = [{"zone_id": z, "M_de": (rng.lognormal(0, 3, 3) * (rng.random(3) > 0.2)).tolist(),
                  "A_de_per_hour": (rng.lognormal(-3, 3, 3) * (rng.random(3) > 0.2)).tolist()} for z in s.zone_ids]
        for costs in (s.zones, drawn):
            c_idle, c_max = (score_levels(*args, np.full(shape, lv, dtype=np.int8), costs, s.horizon)["C"]
                             for lv in (0, 3))
            for _ in range(25):
                levels = rng.integers(0, 4, size=shape).astype(np.int8)
                c = score_levels(*args, levels, costs, s.horizon)["C"]
                assert c <= c_idle + c_max + 1e-6
                r, basis = reward(c, c_idle, c_max)
                assert 0.0 <= r <= 1.0 and basis == ("anchored_idle" if c_idle > 0 else "null")


def test_grade_when_every_scored_zone_has_zero_exposure():
    """An event whose scored zones all have exposure 0 (NZ-KERMADEC-like: every coefficient 0) costs nothing at any
    level: C = C_idle = C_max = 0, S_event undefined and the reward 1, with no division by zero."""
    s = Session(EID, ROOT, SETTINGS)
    for z in s.zones:
        z["M_de"], z["A_de_per_hour"] = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    s.schedule_product(s.t_start, {z: 3 for z in s.zone_ids}, "always-max from the first minute", by="test")
    run_policy(s, references.make_policy("R0"))
    g = grade(s)
    assert g["C"] == g["C_idle"] == g["C_max"] == 0.0 and g["S_event"] is None
    assert g["reward"] == 1.0 and g["reward_basis"] == "null"
    assert reward(0.0, 0.0, 0.0) == (1.0, "null")


def test_r3_parity_real_event():
    rep = asyncio.run(play(REAL_EVENT, None, None, "R3"))
    assert rep["problems"] == []
    ref = Session(REAL_EVENT)
    run_policy(ref, make_policy("R3"))
    assert dumps(rep["grade"]["score"]) == dumps(score_session(ref))
    assert dumps(rep["grade"]) == dumps(grade(rep["shadow"]))
    assert rep["grade"]["end_reason"] == ref.end_reason and rep["grade"]["n_tool_calls"] == len(ref.calls)


# ---------------------------------------------------------------- the bundle


def test_task_steps():
    task = desk_tasks.steps(EID, data_root=ROOT, settings=SETTINGS)
    s = Session(EID, ROOT, SETTINGS)
    assert [st["type"] for st in task] == ["deploy_env", "apply_server_config", "modify_env_tool_access",
                                           "modify_env_tool_access", "deploy_agent", "sync_env_clock", "prompt_agent",
                                           "env_outcome_verifier"]
    assert task[1]["directives"] == [{"service": "tsunamisim", "uri": "urn:tsunamisim:load-event/v1",
                                      "args": {"event_id": EID, "settings": SETTINGS}}]
    assert task[2]["role"] == "hook" and task[2]["tools"] == list(HIDDEN) and task[3]["tools"] == ["get_time"]
    assert task[5]["virtual_time"] == "2099-01-01T00:03:00Z" and task[5]["virtual_seconds_per_real_second"] == 0
    play_step = task[6]
    assert play_step["prompt"] == s.wakes[0]["digest"] and play_step["system_prompt"] == system_prompt(s.zones,
                                                                                                        s.settings)
    assert play_step["max_conversation_turns"] == 120
    assert play_step["post_turn_hooks"] == [{"file_artifact_id": desk_tasks.HOOK, "params": {"env_id": "tsunamisim"}}]
    assert task[7]["file_artifact_id"] == desk_tasks.VERIFIER
    assert task[4] == {"id": "deploy-agent", "type": "deploy_agent", "env_ids": ["tsunamisim"],
                       "builtin_tools": {"disable": "*"}, "web_tools": False, "peer_tools": False}
    registry = pytest.importorskip("agent_env.task_step.registry").get_task_step_registry()
    built = [registry[st["type"]].from_dict(st) for st in task]
    assert built[6].post_turn_hooks == play_step["post_turn_hooks"]
    assert built[4].web_tools is False and built[4].peer_tools is False and built[4].network_policy is None


def test_task_steps_egress_allowlist():
    """--egress-allow adds an allowlist network policy to deploy_agent (for providers that enforce one)."""
    task = desk_tasks.steps(EID, data_root=ROOT, settings=SETTINGS, egress_allow=["llm.example.com", "llm.example.com"])
    agent = task[4]
    assert agent["network_policy"] == {"mode": "allowlist", "allow_hosts": ["llm.example.com"], "allow_cidrs": []}
    assert agent["builtin_tools"] == {"disable": "*"} and agent["web_tools"] is False
    with pytest.raises(ValueError):
        desk_tasks.steps(EID, data_root=ROOT, settings=SETTINGS, egress_allow=["*"])
    registry = pytest.importorskip("agent_env.task_step.registry").get_task_step_registry()
    built = registry["deploy_agent"].from_dict(agent)
    assert built.network_policy is not None


def test_bundle_matches_the_generator():
    """bundles/tsunamisim is what scripts/desk_tasks.py writes from the current data (rerun it when this fails)."""
    bundle = REPO / "bundles" / desk_tasks.BUNDLE
    if not bundle.is_dir():
        pytest.skip("bundles/tsunamisim not generated")
    for artifact, name in desk_tasks.ARTIFACT_FILES.items():
        assert (bundle / "artifacts" / artifact / name).read_bytes() == \
            (desk_tasks.ARTIFACTS / artifact / name).read_bytes()
    names = sorted(p.stem for p in (bundle / "tasks").glob("*.json"))
    assert names == sorted(desk_tasks.event_ids())
    for event_id in names[:3] + names[-2:]:
        written = json.loads((bundle / "tasks" / f"{event_id}.json").read_text())
        assert written == desk_tasks.steps(event_id), f"{event_id}: the bundle is stale; run scripts/desk_tasks.py"
