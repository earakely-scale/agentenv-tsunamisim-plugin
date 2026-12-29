"""scripts/v3_model_round.py with a scripted runner in place of run_episode.py: pairing, the cap, the watchdog, the
ledger. No model and no network."""

from __future__ import annotations

import json
import sys

import pytest
from fixtures import v2_season_toy as T

from tsunamisim_v2 import regret as RG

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


def toy_season(root, strata, sets, name="s"):
    """A published-style season ``root/name`` with R0 strata in its play rows, and its task selection."""
    d = root / name
    (d / "rows").mkdir(parents=True)
    eps_ = []
    for i, st in enumerate(strata):
        eps_.append({"episode_id": f"e{i}", "index": i})
        (d / "rows" / f"e{i}.json").write_text(json.dumps({"policies": {"R0": {"stratum": st}}}))
    (d / "season_index.json").write_text(json.dumps({"season": {"season": name}, "episodes": eps_}))
    return {"selection_version": "v3-tasksel-1", "score_version": RG.SCORE_VERSION, "sha256": "f" * 64,
            "tasks": {name: [{"episode_id": f"e{i}", "set": x} for i, x in enumerate(sets)]}}


def test_picks_follow_the_season_order_without_repeats(M, tmp_path):
    sel = toy_season(tmp_path, ["threat", "null", "threat", "advisory", "threat"], ["main"] * 5)
    sel["tasks"]["s"][1]["set"] = "quiet"
    pk = [{"season": "s", "stratum": "threat", "n": 1}, {"season": "s", "set": "quiet", "n": 1},
          {"season": "s", "stratum": "threat", "n": 2}]
    got = M.plan({"picks": pk}, tmp_path, sel)
    assert [e["episode"] for e in got] == ["e0", "e1", "e2", "e4"]
    assert [e["stratum"] for e in got] == ["threat", "null", "threat", "threat"]
    with pytest.raises(SystemExit, match="has 1 main advisory tasks left for a pick of 2"):
        M.plan({"picks": [{"season": "s", "stratum": "advisory", "n": 2}]}, tmp_path, sel)


def test_the_round_never_plays_a_dropped_task_and_takes_quiet_tasks_only_where_a_pick_says_so(M, tmp_path):
    strata = ["threat", "threat", "null", "threat", "null", "advisory", "threat", "null"]
    sets = ["dropped", "main", "dropped", "main", "quiet", "dropped", "main", "quiet"]
    sel = toy_season(tmp_path, strata, sets)
    pk = [{"season": "s", "stratum": "threat", "n": 2}, {"season": "s", "set": "quiet", "n": 1},
          {"season": "s", "n": 1}]
    got = M.plan({"picks": pk}, tmp_path, sel)
    assert [(e["episode"], e["set"]) for e in got] == [("e1", "main"), ("e3", "main"), ("e4", "quiet"), ("e6", "main")]
    assert not {e["episode"] for e in got} & {"e0", "e2", "e5"}
    assert M.plan({"picks": pk}, tmp_path, sel) == got                     # the selection and the order decide alone
    cfg = {"picks": pk, "models": [{"tag": t} for t in "ab"]}
    assert M.per_model(cfg, got) == {"a": {"main": 3, "quiet": 1}, "b": {"main": 3, "quiet": 1}}
    with pytest.raises(SystemExit, match="has 0 main advisory"):           # e5 is the only advisory task, and dropped
        M.plan({"picks": [{"season": "s", "stratum": "advisory", "n": 1}]}, tmp_path, sel)
    with pytest.raises(SystemExit, match="set is one of"):
        M.plan({"picks": [{"season": "s", "set": "dropped", "n": 1}]}, tmp_path, sel)
    with pytest.raises(SystemExit, match="needs the task selection"):
        M.plan({"picks": pk}, tmp_path, None)
    with pytest.raises(SystemExit, match="no season 's'"):
        M.plan({"picks": pk}, tmp_path, {**sel, "tasks": {"other": []}})
    with pytest.raises(SystemExit, match="score version"):
        M.plan({"picks": pk}, tmp_path, {**sel, "score_version": "v0"})


def test_the_plan_prints_each_models_tasks_and_neither_the_command_nor_the_ledger_carries_the_set(M, cfg, tmp_path,
                                                                                                capsys):
    sel = toy_season(tmp_path / "seasons", ["threat", "null", "threat"], ["main", "quiet", "dropped"])
    del sel["sha256"]
    (tmp_path / "selection.json").write_text(json.dumps(sel))
    cfg["picks"] = [{"season": "s", "stratum": "threat", "n": 1}, {"season": "s", "set": "quiet", "n": 1}]
    (tmp_path / "round.json").write_text(json.dumps(cfg))
    base = ["--config", str(tmp_path / "round.json"), "--seasons", str(tmp_path / "seasons"),
            "--runs-dir", str(tmp_path / "runs")]
    with pytest.raises(SystemExit, match="needs the task selection"):
        M.main(["plan", *base])
    assert M.main(["plan", *base, "--selection", str(tmp_path / "selection.json")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tasks_per_model"] == {"a": {"main": 1, "quiet": 1}, "b": {"main": 1, "quiet": 1}}
    assert [e["episode"] for e in out["episodes"]] == ["e0", "e1"] and len(out["selection"]["sha256"]) == 64
    eps_ = M.plan(cfg, tmp_path / "seasons", {**sel, "sha256": "f" * 64})
    real = M.command(cfg, cfg["models"][0], eps_[1], tmp_path / "seasons", tmp_path / "runs", "http://x")
    assert not {"quiet", "main", "dropped"} & set(real) and not any("selection" in x for x in real)
    calls = []
    M.run(cfg, eps_, tmp_path, tmp_path / "runs", "http://x", True, maker(calls, turns=1, per_turn=1000),
          selection_sha="f" * 64)
    assert len(calls) == 4
    rows = [json.loads(x) for x in (tmp_path / "runs" / "rounds" / "t" / "ledger.jsonl").read_text().splitlines()]
    assert rows and all("set" not in r and r["selection_sha256"] == "f" * 64 for r in rows)
    assert not any(x in (tmp_path / "runs").joinpath("s-a", "results.jsonl").read_text() for x in ("quiet", "main"))
    with pytest.raises(SystemExit, match="another task selection"):
        M.run(cfg, eps_, tmp_path, tmp_path / "runs", "http://x", True, maker(calls), selection_sha="0" * 64)


def test_the_committed_picks_are_main_set_tasks_and_one_quiet_task(M):
    c = M.load_config(M.CONFIG)
    assert len(c["picks"]) == 6 and sum(p["n"] for p in c["picks"]) == 6
    assert [p.get("set", "main") for p in c["picks"]].count("quiet") == 1
    assert not any(p.get("stratum") == "null" for p in c["picks"])
