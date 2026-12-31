"""The model runner (scripts/run_episode.py) on the SYNTHETIC fixture, with a scripted fake model and a fake HTTP layer:
key redaction, retries with backoff, parameter rejection, the tool-call message format, turn ending, the context policy,
usage accounting, resume and parallel-safe result rows. No network."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import re
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from email.message import Message

import pytest
from fixtures.common import EID, FIXTURE_ROOT, REPO, STUB_FORECAST

from tsunamisim_core.session import DEFAULTS as SESSION_DEFAULTS

_spec = importlib.util.spec_from_file_location("run_episode", REPO / "scripts" / "run_episode.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

KEY = "sk-test-SYNTHETIC-0123456789abcdef"


def args(**over) -> argparse.Namespace:
    base = {"model": "fake/model-x", "base_url": "http://localhost:9/v1", "reasoning_effort": "high",
            "temperature": None, "max_completion_tokens": None, "timeout": 5.0, "retries": 3, "no_echo": False,
            "drop_unsupported_params": False, "data_root": str(FIXTURE_ROOT), "forecast_module": STUB_FORECAST,
            "max_turns": None, "max_tool_calls": None, "policy": None, "ssm_param": None, "aws_profile": None,
            "aws_region": None, "nudges": 0, "cache_control": "auto"}
    base.update(over)
    return argparse.Namespace(**base)


def reply(content=None, tool_calls=None, finish="stop", usage=None, extra=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"id": f"call_{i}_{name}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(a)}}
                             for i, (name, a) in enumerate(tool_calls)]
        finish = "tool_calls"
    msg.update(extra or {})
    return {"choices": [{"message": msg, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 10,
                               "completion_tokens_details": {"reasoning_tokens": 4},
                               "prompt_tokens_details": {"cached_tokens": 50}}}


class FakeClient:
    """Stands in for ChatClient: `policy(payload, n)` returns the response body for the n-th call."""

    def __init__(self, policy, headers=None):
        self.policy = policy
        self.headers = headers or {}
        self.payloads = []
        self.lock = threading.Lock()

    def call(self, method, path, payload=None, stats=None):
        with self.lock:
            self.payloads.append(json.loads(json.dumps(payload)))
            n = len(self.payloads)
        body = self.policy(payload, n)
        if isinstance(body, Exception):
            raise body
        return body, dict(self.headers)


def last_user_turn(payload) -> str:
    users = [m for m in payload["messages"] if m["role"] == "user"]
    return users[-1]["content"]


def scripted_agent(payload, n):
    """Turn 1: look around, warn ZA, set a reminder, end the turn. Every later turn: end it at once."""
    msgs = payload["messages"]
    tail = msgs[-1]
    if tail["role"] == "user" and "You are paged" in tail["content"]:
        return reply("Paged. Checking the situation.", [("get_situation", {}), ("list_zones", {})])
    if tail["role"] == "tool" and any(m.get("role") == "user" and "You are paged" in (m.get("content") or "")
                                      for m in msgs[-6:]):
        if not any(m.get("role") == "tool" and '"accepted":true' in m["content"] for m in msgs):
            return reply("Warning ZA.", [("issue_product", {"levels": {"ZA": 2}, "headline": "test warning"}),
                                         ("set_reminder", {"minutes": 30})])
        return reply(None, [("end_turn", {})])
    return reply(None, [("end_turn", {})])


# ---------------------------------------------------------------- secrets

def test_redact_removes_registered_and_key_shaped_secrets():
    R.register_secret(KEY)
    txt = (f"Authentication Error, Received API Key = {KEY}; header Authorization: Bearer {KEY}; "
           f"masked sk-...cdef and api_key=abcd1234efgh")
    out = R.redact(txt)
    assert KEY not in out and "0123456789abcdef" not in out
    assert "sk-***" in out and "abcd1234efgh" not in out and "Authorization: ***" in out
    assert R.redact("got Bearer abc.def-123 back") == "got Bearer *** back"
    assert R.redact("plain text, nothing secret") == "plain text, nothing secret"


def _http_error(code, body, headers=None):
    h = Message()
    for k, v in (headers or {}).items():
        h[k] = v
    return urllib.error.HTTPError("http://x/v1/chat/completions", code, "err", h, io.BytesIO(body.encode()))


class _Resp:
    def __init__(self, body, headers=None, status=200):
        self._b = json.dumps(body).encode()
        self.status = status
        self.headers = Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_client_retries_with_backoff_then_succeeds():
    seen, sleeps = [], []
    script = [_http_error(429, '{"error": {"message": "rate limited"}}', {"Retry-After": "7"}),
              _http_error(503, "upstream down"), _Resp({"ok": 1}, {"x-litellm-response-cost": "0.25"})]

    def opener(req, timeout):
        seen.append(req)
        x = script.pop(0)
        if isinstance(x, Exception):
            raise x
        return x

    c = R.ChatClient("http://x/v1/", KEY, retries=3, sleep=sleeps.append, opener=opener)
    stats = {}
    body, hdrs = c.call("POST", "/chat/completions", {"a": 1}, stats)
    assert body == {"ok": 1} and hdrs["x-litellm-response-cost"] == "0.25"
    assert stats["retries"] == 2 and stats["retry_status"] == {"429": 1, "503": 1}
    assert sleeps[0] >= 7.0 and 0.75 * 2 <= sleeps[1] <= 1.25 * 2      # Retry-After honoured, then 2^1 s +-25%
    r0 = seen[0]
    assert r0.full_url == "http://x/v1/chat/completions"
    assert r0.get_header("User-agent").startswith("TsunamiSimEnv-build/0.1 (+https://github.com/")
    assert r0.get_header("Authorization") == "Bearer " + KEY
    assert KEY not in repr(c)


def test_client_errors_never_carry_the_key():
    def opener(req, timeout):
        raise _http_error(401, json.dumps({"error": {"message": f"Invalid proxy token. Received API Key = {KEY}"}}))

    c = R.ChatClient("http://x/v1", KEY, retries=5, sleep=lambda s: None, opener=opener)
    with pytest.raises(R.APIError) as ei:
        c.call("POST", "/chat/completions", {})
    e = ei.value
    assert e.status == 401 and not e.retryable
    assert KEY not in str(e) and KEY not in e.detail and "Invalid proxy token" in str(e)
    assert e.__cause__ is None and e.__suppress_context__


def test_client_gives_up_after_retries_and_network_errors_retry():
    n = {"calls": 0}

    def opener(req, timeout):
        n["calls"] += 1
        raise urllib.error.URLError(ConnectionRefusedError("refused"))

    c = R.ChatClient("http://x/v1", KEY, retries=2, sleep=lambda s: None, opener=opener)
    with pytest.raises(R.APIError) as ei:
        c.call("GET", "/models")
    assert n["calls"] == 3 and ei.value.retryable and ei.value.status is None


def test_client_retries_the_misrouted_400_but_no_other_400():
    misroute = json.dumps({"error": {"message": "litellm.BadRequestError: AzureException - Function tools with "
                                                "reasoning_effort are not supported for gpt-6.1-terra in "
                                                "/v1/chat/completions."}})
    script = [_http_error(400, misroute), _Resp({"ok": 1})]

    def opener(req, timeout):
        x = script.pop(0)
        if isinstance(x, Exception):
            raise x
        return x

    c = R.ChatClient("http://x/v1", KEY, retries=3, sleep=lambda s: None, opener=opener)
    stats = {}
    assert c.call("POST", "/chat/completions", {}, stats)[0] == {"ok": 1}
    assert stats["retry_status"] == {"400": 1}

    def bad(req, timeout):
        raise _http_error(400, '{"error": {"message": "Unsupported value: \'reasoning_effort\'"}}')

    c = R.ChatClient("http://x/v1", KEY, retries=3, sleep=lambda s: None, opener=bad)
    with pytest.raises(R.APIError) as ei:
        c.call("POST", "/chat/completions", {})
    assert ei.value.status == 400 and not ei.value.retryable


# ---------------------------------------------------------------- the driver on the fixture

def run_fake(tmp_path, policy, headers=None, tag="fake", **over):
    a = args(**over)
    client = FakeClient(policy, headers)
    driver = R.ModelDriver(a, client=client)
    row = R.run_one(EID, a, tmp_path, tag, driver)
    log = json.loads((tmp_path / row["log"]).read_text())
    return row, log, client


def test_driver_end_to_end_tool_format_usage_and_cost(tmp_path):
    row, log, client = run_fake(tmp_path, scripted_agent, headers={"x-litellm-response-cost": "0.001"})
    assert row["error"] is None and log["end_reason"] == "horizon" and log["done"]
    assert [p["levels"] for p in log["products"]] == [{"ZA": 2}]
    u = row["usage"]
    assert u["calls"] == len(client.payloads) and u["prompt_tokens"] == 100 * u["calls"]
    assert u["completion_tokens"] == 10 * u["calls"] and u["reasoning_tokens"] == 4 * u["calls"]
    assert u["cached_tokens"] == 50 * u["calls"] and u["cost_usd"] == pytest.approx(0.001 * u["calls"])
    assert log["harness"]["params_sent"] == {"reasoning_effort": "high"} and log["harness"]["prompt_version"]
    p = client.payloads[0]
    assert p["model"] == "fake/model-x" and p["reasoning_effort"] == "high" and p["tool_choice"] == "auto"
    assert {t["function"]["name"] for t in p["tools"]} >= {"issue_product", "end_turn", "forecast"}
    # every assistant tool call is answered by exactly one tool message, in order, before the next model call
    for p in client.payloads:
        msgs = p["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and m.get("tool_calls"):
                ids = [tc["id"] for tc in m["tool_calls"]]
                answers = [x["tool_call_id"] for x in msgs[i + 1:i + 1 + len(ids)]]
                assert answers == ids
    rows = R.read_rows(tmp_path / "results.jsonl")
    assert len(rows) == 1 and rows[0]["usage"]["calls"] == u["calls"]
    assert KEY not in (tmp_path / row["log"]).read_text()


def test_context_policy_keeps_last_turns_and_summarises_older(tmp_path):
    _, log, client = run_fake(tmp_path, scripted_agent)
    late = client.payloads[-1]["messages"]
    assert late[0]["role"] == "system"
    summaries = [m for m in late if m["role"] == "assistant" and "summarised by the harness" in (m["content"] or "")]
    assert len(summaries) == R.n_summarised(log["n_turns"]) > 0
    assert "Products I issued" in summaries[0]["content"] and '"ZA": 2' in summaries[0]["content"]
    assert "My last note: Warning ZA." in summaries[0]["content"]
    assert sum(1 for m in late if m["role"] == "user") == log["n_turns"]   # one digest per turn


def test_text_only_reply_ends_the_turn_by_default(tmp_path):
    def chatty(payload, n):
        if sum(1 for m in payload["messages"] if m["role"] == "user") == 1:
            return reply("Nothing to do yet.")
        return reply(None, [("end_turn", {})])

    _, log, client = run_fake(tmp_path, chatty, max_turns=2)
    assert log["turns"][0]["agent"]["implicit_end_turn"] is True and "nudges" not in log["turns"][0]["agent"]
    assert client.payloads[1]["messages"][-1]["content"].startswith(R.NOTE_IMPLICIT_END)


def test_text_only_reply_gets_one_nudge_then_ends_the_turn(tmp_path):
    def chatty(payload, n):
        msgs = payload["messages"]
        if sum(1 for m in msgs if m["role"] == "user" and m["content"] != R.NUDGE) == 1:   # turn 1: two text replies
            return reply("I am thinking about it.")
        return reply(None, [("end_turn", {})])

    _, log, client = run_fake(tmp_path, chatty, max_turns=3, nudges=1)
    t1 = log["turns"][0]["agent"]
    assert t1["nudges"] == 1 and t1["implicit_end_turn"] is True
    assert client.payloads[1]["messages"][-1]["content"] == R.NUDGE
    second_turn_first = client.payloads[2]["messages"][-1]["content"]
    assert second_turn_first.startswith(R.NOTE_IMPLICIT_END)
    assert log["end_reason"] == "turn_cap" and log["n_turns"] == 3


def test_forced_end_after_max_calls_per_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "MAX_CALLS_PER_TURN", 5)

    def busy(payload, n):
        msgs = payload["messages"]
        if sum(1 for m in msgs if m["role"] == "user") == 1:
            return reply(None, [("list_zones", {}), ("list_darts", {})])
        return reply(None, [("end_turn", {})])

    _, log, client = run_fake(tmp_path, busy, max_turns=2)
    t1 = log["turns"][0]
    assert t1["agent"]["forced_end_turn"] is True
    assert sum(1 for c in t1["calls"] if c["name"] != "end_turn") == 5     # exactly the cap, even mid-reply
    tool_msgs = [m for m in client.payloads[3]["messages"] if m["role"] == "tool"]
    assert "per-turn cap of 5" in json.loads(tool_msgs[5]["content"])["error"]
    assert client.payloads[3]["messages"][-1]["content"].startswith(R.NOTE_FORCED_END)


def test_spam_past_the_tool_budget_runs_products_only_until_the_hard_stop(tmp_path, monkeypatch):
    """A model that asks for 45 calls in every reply: 40 run per turn, then the turn is forced to end. Past the
    budget (100 here) get_situation is refused and issue_product still runs; the hard stop (budget + 200 here; the
    default grace, 4000, is out of reach) ends the episode. A small turn cap ends it first when it comes sooner."""
    monkeypatch.setitem(SESSION_DEFAULTS, "tool_cap_grace", 200)
    def spam(payload, n):
        calls = [("get_situation", {}) if i % 3 == 0 else ("issue_product", {"levels": {"ZA": 1 + i % 3},
                                                                              "headline": f"spam {n}.{i}"})
                 for i in range(45)]
        return reply(None, calls)

    _, log, client = run_fake(tmp_path, spam, max_tool_calls=100)
    calls = [c for turn in log["turns"] for c in turn["calls"]]
    assert log["end_reason"] == "tool_cap" and len(calls) == 300 and log["tool_cap_utc"] is not None
    assert all(sum(1 for c in turn["calls"] if c["name"] != "end_turn") <= 40 for turn in log["turns"])
    assert all(turn["agent"]["forced_end_turn"] for turn in log["turns"][:-1])
    past = calls[100:]
    assert all("tool budget exhausted" in c["output"]["error"] for c in past if c["name"] == "get_situation")
    assert all(c["output"].get("accepted") for c in past if c["name"] == "issue_product")
    assert sum(1 for c in past if c["name"] == "issue_product") > 100
    assert any("tool budget exhausted (100/100 calls used" in last_user_turn(p) for p in client.payloads)

    _, log, _ = run_fake(tmp_path / "turns", spam, max_tool_calls=100, max_turns=2)
    calls = [c for turn in log["turns"] for c in turn["calls"]]
    assert log["end_reason"] == "turn_cap" and len(calls) <= 2 * 41 and log["tool_cap_utc"] is None


def test_calls_after_end_turn_in_one_reply_are_not_run(tmp_path):
    def eager(payload, n):
        if sum(1 for m in payload["messages"] if m["role"] == "user") == 1:
            return reply(None, [("end_turn", {}), ("issue_product", {"levels": {"ZA": 3}, "headline": "late"})])
        return reply(None, [("end_turn", {})])

    _, log, client = run_fake(tmp_path, eager, max_turns=2)
    assert log["products"] == []
    tool_msgs = [m for m in client.payloads[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[1]["content"])["error"].startswith("the turn has ended")


def test_rejected_parameter_fails_by_default_and_is_dropped_on_request(tmp_path):
    def picky(payload, n):
        if "reasoning_effort" in payload:
            return R.APIError(400, "Unsupported value: 'reasoning_effort' does not support 'high' with this model.",
                              False)
        return reply(None, [("end_turn", {})])

    row, log, _ = run_fake(tmp_path, picky, max_turns=2)
    assert row["error"].startswith("APIError: HTTP 400") and log["n_turns"] == 1
    row, log, _ = run_fake(tmp_path, picky, max_turns=2, drop_unsupported_params=True, tag="drop")
    assert row["error"] is None and log["harness"]["params_dropped"] == ["reasoning_effort"]
    assert row["params_dropped"] == ["reasoning_effort"] and log["end_reason"] == "turn_cap"


def test_provider_fields_echoed_and_duplicate_ids_made_unique(tmp_path):
    def thinker(payload, n):
        body = reply("ok", [("end_turn", {})], extra={"thinking_blocks": [{"type": "thinking", "thinking": "x"}]})
        body["choices"][0]["message"]["tool_calls"][0]["id"] = "dup"
        return body

    _, _, client = run_fake(tmp_path, thinker, max_turns=3)
    msgs = client.payloads[-1]["messages"]
    am = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
    assert all(m["thinking_blocks"] == [{"type": "thinking", "thinking": "x"}] for m in am)
    ids = [m["tool_calls"][0]["id"] for m in am]
    assert len(ids) == len(set(ids)) == 2
    assert R.strip_echo(msgs)[-2].get("thinking_blocks") is None


def test_api_failure_mid_episode_is_logged_redacted_and_scored(tmp_path):
    R.register_secret(KEY)

    def dies(payload, n):
        if n >= 3:
            return R.APIError(500, f"boom {KEY}", True)
        return scripted_agent(payload, n)

    row, log, _ = run_fake(tmp_path, dies)
    assert row["error"] and KEY not in row["error"] and "***" in row["error"]
    assert log["score"]["C"] is not None and not log["done"]
    assert R.finished_events(tmp_path, "fake") == set()            # an errored row does not count for --resume



def test_budget_stop_runs_out_the_day_without_the_agent_and_scores_it(tmp_path, monkeypatch):
    """SIGUSR1 (the round's episode cap): from the next model call on the agent is not called; the day runs out with
    the products it issued, so the episode ends at the horizon with no error, scored as it stood (the same score as an
    agent that issued the same products and stood by), and the log says when it stopped. The probe is not asked."""
    monkeypatch.setattr(R, "BUDGET", threading.Event())
    after = {}

    def stopped(payload, n):
        body = scripted_agent(payload, n)
        if any(tc["function"]["name"] == "issue_product" for tc in body["choices"][0]["message"].get("tool_calls") or []):
            R._on_budget(R.signal.SIGUSR1, None)            # the signal arrives while the reply is in flight
            after["n"] = n
        return body

    _base_row, base_log, base_client = run_fake(tmp_path / "a", scripted_agent, tag="a")
    row, log, client = run_fake(tmp_path / "b", stopped, tag="b", awareness_probe=True)
    assert R.BUDGET.is_set() and len(client.payloads) == after["n"]      # no model call after the stop
    assert row["error"] is None and log["end_reason"] == "horizon" and log["done"]
    assert [p["levels"] for p in log["products"]] == [p["levels"] for p in base_log["products"]] == [{"ZA": 2}]
    assert log["score"]["C"] == base_log["score"]["C"] and len(base_client.payloads) > after["n"]
    assert log["harness"]["budget_stop"] == {"turn": 1, "model_calls": after["n"]}
    assert "budget_stop" not in base_log["harness"]
    assert log["awareness_probe"]["error"] == "not asked: budget stop" and log["awareness_probe"]["usage"]["calls"] == 0
    assert row["usage"]["calls"] == after["n"]


# ---------------------------------------------------------------- resume and parallel safety

def test_resume_skips_finished_events(tmp_path, capsys):
    base = ["--data-root", str(FIXTURE_ROOT), "--forecast-module", STUB_FORECAST, "--runs-dir", str(tmp_path),
            "--run", "r", "--events", EID, "--refs", ""]
    assert R.main(["--policy", "R0", *base]) == 0
    assert R.main(["--policy", "R0", "--resume", *base]) == 0
    rows = R.read_rows(tmp_path / "r" / "results.jsonl")
    assert len(rows) == 1
    assert "skipping 1 finished event(s)" in capsys.readouterr().err
    assert R.main(["--policy", "R2", "--resume", *base]) == 0         # another tag still runs
    assert len(R.read_rows(tmp_path / "r" / "results.jsonl")) == 2


def test_parallel_episodes_and_appends_are_safe(tmp_path):
    a = args()
    client = FakeClient(scripted_agent)
    driver = R.ModelDriver(a, client=client)
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(lambda t: R.run_one(EID, a, tmp_path, t, driver), ["p0", "p1", "p2", "p3"]))
    assert all(r["error"] is None for r in rows)
    got = R.read_rows(tmp_path / "results.jsonl")
    assert sorted(r["tag"] for r in got) == ["p0", "p1", "p2", "p3"]
    assert len({json.dumps(r["usage"]["calls"]) for r in got}) == 1     # identical, independent episodes
    assert not list((tmp_path / "episodes").glob("*.tmp"))

    path = tmp_path / "hammer.jsonl"
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda i: R.append_row(path, {"i": i, "pad": "x" * 5000}), range(200)))
    lines = path.read_text().splitlines()
    assert len(lines) == 200 and sorted(json.loads(x)["i"] for x in lines) == list(range(200))


def test_compare_table_reads_references(tmp_path):
    refs = tmp_path / "refs.jsonl"
    refs.write_text(json.dumps({"event_id": EID, "tag": "R3", "C": 1.5}) + "\n")
    row = {"event_id": EID, "stratum": "threat", "C": 1.0, "C_idle": 2.0, "S_event": 0.5, "n_turns": 3,
           "usage": {"calls": 4, "prompt_tokens": 10, "completion_tokens": 2}, "wall_s": 1.0, "end_reason": "horizon",
           "fa": 0.0, "fa_zone_hours": 0.0}
    out = R.compare_table([row], refs)
    assert "C_R3" in out and "1.500" in out and "S=0.5" in out


# ---------------------------------------------------------------- the system prompt

def test_prompt_states_the_scorer_constants_and_names_no_event():
    from tsunamisim_core import data as D
    from tsunamisim_core.prompt import PROMPT_VERSION, cost_scale, system_prompt
    from tsunamisim_core.scoring import BETA
    from tsunamisim_core.session import DEFAULTS

    zones = D.load_zones(REPO / "data" / "v1")
    p = system_prompt(zones, DEFAULTS)
    body = p[:p.index("\nZONES\n")]
    assert PROMPT_VERSION == "p5"
    # decision D2 in plain words: de units, the two per-zone costs from list_zones, the miss split and the break-even
    assert "deaths-equivalent (de)" in body and "M_de" in body and "A_de_per_hour" in body and "list_zones" in body
    assert f"{BETA:.0%} of it is for the people not warned in time" in body and "pays exactly M_de" in body
    assert "p > A x H / (A x H + M)" in body
    sc = cost_scale(zones)
    assert sc["n_zero"] == 1 and "One zone has no exposure" in body
    assert "alpha" not in body.lower() and "a_k" not in body
    assert "origin + 24 h" in body and "cancelling (level 0)" in body and "at-bulletin" in body
    words = set(re.findall(r"[a-z]+", body.lower()))
    for e in D.load_events(REPO / "data" / "v1"):
        place = e["event_id"].split("-", 3)[3].replace("-", " ")
        # "rat" (Rat Islands) and "new" (New Ireland) are common words; the full place name is still checked
        assert place not in body.lower() and place.split()[0] not in words - {"rat", "new"}, place
        assert e["origin_utc"][:4] not in body
    assert "origin + 6 h" in system_prompt(zones, {**DEFAULTS, "horizon_mode": "truth"})


def test_cache_marks_for_claude_models_only(tmp_path):
    assert R.wants_cache_marks("auto", "anthropic/claude-opus-5-5") and not R.wants_cache_marks("auto", "gpt-6.1-terra")
    assert R.wants_cache_marks("on", "x") and not R.wants_cache_marks("off", "claude")
    _, log, client = run_fake(tmp_path, scripted_agent, model="anthropic/claude-x", max_turns=9)
    assert log["harness"]["cache_marks"] is True
    late = client.payloads[-1]["messages"]
    marked = [i for i, m in enumerate(late) if isinstance(m["content"], list)]
    n_old = R.n_summarised(log["n_turns"])
    assert n_old > 0 and marked == [0, 2 * n_old, len(late) - 1]
    assert late[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    _, _, client = run_fake(tmp_path, scripted_agent, tag="g", max_turns=3)
    assert not any(isinstance(m["content"], list) for p in client.payloads for m in p["messages"])


def test_stop_signal_writes_partial_episode_and_skips_unstarted(tmp_path):
    def stopper(payload, n):
        if n == 4:
            R.STOP.set()            # as the first SIGINT/SIGTERM would
        return scripted_agent(payload, n)

    try:
        row, log, client = run_fake(tmp_path, stopper)
        assert row["error"].startswith("Interrupted") and not log["done"] and len(client.payloads) == 4
        assert log["score"]["C"] is not None and R.finished_events(tmp_path, "fake") == set()
        assert R.run_one(EID, args(), tmp_path, "later", R.ModelDriver(args(), client=FakeClient(scripted_agent))) is None
        assert not (tmp_path / "episodes" / f"{EID}.later.json").exists()
    finally:
        R.STOP.clear()
