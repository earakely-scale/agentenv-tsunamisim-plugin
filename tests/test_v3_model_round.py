"""scripts/v3_model_round.py with a scripted runner in place of run_episode.py: pairing, the cap, the watchdog, the
ledger. No model and no network."""

from __future__ import annotations

import json
import sys

import pytest
from fixtures import v2_season_toy as T

PRICE = {"input": 1.0, "cached": 0.0, "cache_write": 0.0, "output": 0.0}      # $1 per million input tokens
RUNNER = """
import json, signal, sys, time, pathlib
out, eid, tag, turns, per_turn, err = sys.argv[1:7]
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
n = 0
for k in range(int(turns)):
    n += int(per_turn)
    print(f"[{eid}] turn {k} calls=1 products=0 model_calls=1 in={n} out=0 cached=0 cache_write=0", file=sys.stderr, flush=True)
    for _ in range(20):
        if stop: break
        time.sleep(0.01)
    if stop: break
p = pathlib.Path(out); (p / "episodes").mkdir(parents=True, exist_ok=True)
with (p / "results.jsonl").open("a") as f:
    f.write(json.dumps({"event_id": eid, "tag": tag, "error": "Interrupted" if stop else (err or None),
                        "prompt_version": "p-new", "usage": {"prompt_tokens": n}}) + "\\n")
"""


@pytest.fixture(scope="module")
def M():
    return T.load_script("v3_model_round")


@pytest.fixture
def cfg():
    seen = {"input": 1_000_000, "cached": 0, "cache_write": 0, "output": 0}
    return {"round": "t", "cap_usd": 10.0, "episode_cap_usd": 8.0, "turn_reserve_usd": 0.5, "reserve_factor": 1.5,
            "prompt_version": "p-new", "reasoning_effort": "high", "picks": [],
            "models": [{"tag": t, "model": t, "usd_per_mtok": dict(PRICE), "tokens_seen": dict(seen)} for t in "ab"]}


def eps(n):
    return [{"season": "s", "stratum": "threat", "episode": f"e{i}"} for i in range(n)]


def maker(calls, turns=2, per_turn=500_000, err="", special=None):
    def make(_cfg, m, ep, _seasons, runs, _url):
        calls.append((ep["episode"], m["tag"]))
        t, p, e = (special or {}).get((ep["episode"], m["tag"]), (turns, per_turn, err))
        return [sys.executable, "-c", RUNNER, str(runs / f"{ep['season']}-{m['tag']}"), ep["episode"], m["tag"],
                str(t), str(p), e]
    return make


def test_a_round_is_paired_and_stops_before_the_cap(M, cfg, tmp_path):
    calls = []
    st = M.run(cfg, eps(9), tmp_path, tmp_path / "runs", "http://x", True, maker(calls))
    # $1 an episode, reserves of $1.50: a pair starts while spent + 3 <= 10, so four pairs are played
    assert calls == [(f"e{i}", t) for i in range(4) for t in "ab"]
    assert st["spent_usd"] == 8.0 and len(st["complete_pairs"]) == 4 and st["not_complete"] == {}
    assert st["model_runs"] == {"s": [{"dir": "runs/s-a"}, {"dir": "runs/s-b"}]}
    again = []
    M.run(cfg, eps(9), tmp_path, tmp_path / "runs", "http://x", True, maker(again))
    assert again == []


def test_the_watchdog_stops_an_episode_near_the_cap(M, cfg, tmp_path):
    calls = []
    st = M.run(cfg, eps(3), tmp_path, tmp_path / "runs", "http://x", True,
               maker(calls, special={("e1", "a"): (100, 500_000, "")}))
    assert calls == [("e0", "a"), ("e0", "b"), ("e1", "a")]          # its other half and the rest are not paid for
    assert st["not_complete"] == {"e1 a": "stopped: round cap"} or st["not_complete"] == {"e1 a": "stopped: episode cap"}
    assert st["spent_usd"] <= cfg["cap_usd"] and [e["episode"] for e in st["complete_pairs"]] == ["e0"]


def test_a_crash_keeps_its_reserve_and_a_failure_without_tokens_can_be_retried(M, cfg, tmp_path):
    runs = tmp_path / "runs"
    with pytest.raises(SystemExit, match="no tokens were used"):
        M.run(cfg, eps(1), tmp_path, runs, "http://x", True, maker([], special={("e0", "a"): (0, 0, "401")}))
    calls = []
    assert M.run(cfg, eps(1), tmp_path, runs, "http://x", True, maker(calls))["spent_usd"] == 2.0 and len(calls) == 2
    led = M.Ledger(runs / "rounds" / "t" / "ledger.jsonl")
    led.add(season="s", stratum="threat", episode="e7", tag="a", state="started", usd=1.5)
    assert M.Ledger(led.path).spent() == 3.5


def test_another_prompt_version_is_not_a_result(M, cfg, tmp_path):
    cfg["prompt_version"] = "p-other"
    st = M.run(cfg, eps(1), tmp_path, tmp_path / "runs", "http://x", True, maker([]))
    assert st["complete_pairs"] == [] and "prompt p-new" in st["not_complete"]["e0 a"]


def test_nothing_runs_without_prices_or_without_go(M, cfg, tmp_path, capsys):
    calls = []
    M.run(cfg, eps(1), tmp_path, tmp_path / "runs", "http://x", False, maker(calls))
    assert len(calls) == 2 and not (tmp_path / "runs").exists() and "e0" in capsys.readouterr().out
    cfg["models"][1]["usd_per_mtok"]["output"] = None
    with pytest.raises(SystemExit, match="price of output"):
        M.run(cfg, eps(1), tmp_path, tmp_path / "runs", "http://x", True, maker(calls))


def test_the_committed_config_is_paired_capped_and_not_ready(M):
    c = M.load_config(M.CONFIG)
    assert c["cap_usd"] == 100 and len(c["models"]) == 2
    opus = c["models"][0]
    assert M.cost(opus["tokens_seen"], opus["usd_per_mtok"]) == pytest.approx(8.33, abs=0.02)
    cmd = M.command(c, opus, {"season": "m2r3", "episode": "e"}, M.ROOT, M.ROOT, "http://x")
    assert "--awareness-probe" in cmd and "--progress" in cmd and not any("key" in x.lower() for x in cmd)
    assert json.dumps(c).count("null") >= 1 or M.missing(c) == []


def test_picks_follow_the_season_order_without_repeats(M, tmp_path):
    d = tmp_path / "s"
    (d / "rows").mkdir(parents=True)
    eps_, strata = [], ["threat", "null", "threat", "advisory", "threat"]
    for i, st in enumerate(strata):
        eps_.append({"episode_id": f"e{i}", "index": i})
        (d / "rows" / f"e{i}.json").write_text(json.dumps({"policies": {"R0": {"stratum": st}}}))
    (d / "season_index.json").write_text(json.dumps({"episodes": eps_}))
    pk = [{"season": "s", "stratum": s, "n": n} for s, n in (("threat", 1), ("null", 1), ("threat", 2))]
    assert [e["episode"] for e in M.plan({"picks": pk}, tmp_path)] == ["e0", "e1", "e2", "e4"]
    with pytest.raises(SystemExit, match="has 1 advisory"):
        M.plan({"picks": [{"season": "s", "stratum": "advisory", "n": 2}]}, tmp_path)
