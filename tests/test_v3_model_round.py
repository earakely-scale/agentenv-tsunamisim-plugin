"""scripts/v3_model_round.py with a scripted runner in place of run_episode.py: pairing, the cap and its hold-back,
the watchdog (round cap and the budget stop), the failure classes fixed before the round (scored, infrastructure rerun
once, void), the ledger, exclusion and the real-event picks. No model and no network."""

from __future__ import annotations

import json
import sys

import pytest
from fixtures import v2_season_toy as T

from tsunamisim_v2 import regret as RG

PRICE = {"input": 1.0, "cached": 0.0, "cache_write": 0.0, "output": 0.0}      # $1 per million input tokens
RUNNER = """
import json, signal, sys, time, pathlib
out, eid, tag, turns, per_turn, err, pv = sys.argv[1:8]
stop, budget = [], []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
signal.signal(signal.SIGUSR1, lambda *_: budget.append(1))
n = 0
for k in range(int(turns)):
    if stop or budget: break
    n += int(per_turn)
    print(f"[{eid}] turn {k} calls=1 products=0 model_calls=1 in={n} out=0 cached=0 cache_write=0", file=sys.stderr, flush=True)
    for _ in range(20):
        if stop or budget: break
        time.sleep(0.01)
if err == "norow": sys.exit(1)
p = pathlib.Path(out); (p / "episodes").mkdir(parents=True, exist_ok=True)
calls = [{"name": "wphase", "internal_error": "RuntimeError: x"}] if err == "internal" else [{"name": "end_turn"}]
log = {"harness": {"budget_stop": {"turn": 1, "model_calls": 1}} if budget else {}, "turns": [{"calls": calls}]}
(p / "episodes" / f"{eid}.{tag}.json").write_text(json.dumps(log))
error = "Interrupted: interrupted by signal" if stop else (None if err in ("", "internal") else err)
with (p / "results.jsonl").open("a") as f:
    f.write(json.dumps({"event_id": eid, "tag": tag, "error": error, "end_reason": "horizon",
                        "prompt_version": pv, "usage": {"prompt_tokens": n}}) + "\\n")
"""


@pytest.fixture(scope="module")
def M():
    return T.load_script("v3_model_round")


@pytest.fixture
def cfg():
    seen = {"input": 1_000_000, "cached": 0, "cache_write": 0, "output": 0}
    return {"round": "t", "cap_usd": 10.0, "episode_cap_usd": 8.0, "turn_reserve_usd": 0.5, "reserve_factor": 1.5,
            "prompt_version": "p-new", "real_prompt_version": "p-real", "reasoning_effort": "high", "picks": [],
            "models": [{"tag": t, "model": t, "usd_per_mtok": dict(PRICE), "tokens_seen": dict(seen)} for t in "ab"]}


def eps(n, track="sim"):
    season = "v3real" if track == "real" else "s"
    return [{"track": track, "season": season, "stratum": "threat", "episode": f"{track[0]}{i}" if track == "real"
             else f"e{i}"} for i in range(n)]


def go(M, cfg, eps_, *a, **k):
    """``run`` with the config's task list fixed to this list (``episodes_sha256``), as committed before a round."""
    cfg["episodes_sha256"] = M.episodes_sha256(eps_)
    return M.run(cfg, eps_, *a, **k)


def maker(calls, turns=2, per_turn=500_000, err="", special=None):
    """The scripted runner. ``special`` maps (episode, tag) to (turns, tokens per turn, failure) or to a list of them,
    one per attempt."""
    seen: dict = {}

    def make(_cfg, m, ep, _seasons, runs, _url, _desk=None):
        calls.append((ep["episode"], m["tag"]))
        k = (ep["episode"], m["tag"])
        spec = (special or {}).get(k, (turns, per_turn, err))
        if isinstance(spec, list):
            spec = spec[min(seen.get(k, 0), len(spec) - 1)]
        seen[k] = seen.get(k, 0) + 1
        t, p, e = spec
        pv = _cfg["real_prompt_version"] if ep.get("track") == "real" else "p-new"
        return [sys.executable, "-c", RUNNER, str(runs / f"{ep['season']}-{m['tag']}"), ep["episode"], m["tag"],
                str(t), str(p), e, pv]
    return make


def test_a_round_is_paired_and_stops_before_the_cap(M, cfg, tmp_path):
    calls = []
    st = go(M, cfg, eps(9), tmp_path, tmp_path / "runs", "http://x", True, maker(calls))
    # $1 an episode, reserves of $1.50: a pair starts while spent + 3 <= 10, so four pairs are played
    assert calls == [(f"e{i}", t) for i in range(4) for t in "ab"]
    assert st["spent_usd"] == 8.0 and len(st["complete_pairs"]) == 4 and st["not_complete"] == {}
    assert st["model_runs"] == {"s": [{"dir": "runs/s-a"}, {"dir": "runs/s-b"}]}
    again = []
    go(M, cfg, eps(9), tmp_path, tmp_path / "runs", "http://x", True, maker(again))
    assert again == []


def test_the_watchdog_stops_an_episode_near_the_round_cap(M, cfg, tmp_path):
    calls = []
    cfg["episode_cap_usd"] = 100.0
    st = go(M, cfg, eps(3), tmp_path, tmp_path / "runs", "http://x", True,
               maker(calls, special={("e1", "a"): (100, 500_000, "")}))
    assert calls == [("e0", "a"), ("e0", "b"), ("e1", "a")]          # its other half and the rest are not paid for
    assert st["not_complete"] == {"e1 a a1": "stopped: round cap"}
    assert st["spent_usd"] <= cfg["cap_usd"] and [e["episode"] for e in st["complete_pairs"]] == ["e0"]
    again = []
    go(M, cfg, eps(3), tmp_path, tmp_path / "runs", "http://x", True, maker(again))
    assert again == [("e2", "a"), ("e2", "b")] or again == []                 # e1 is never played again


def test_past_the_episode_cap_the_budget_stop_finishes_and_scores_the_episode(M, cfg, tmp_path):
    cfg.update(cap_usd=100.0, episode_cap_usd=3.0)
    calls = []
    st = go(M, cfg, eps(2), tmp_path, tmp_path / "runs", "http://x", True,
               maker(calls, special={("e0", "a"): (100, 500_000, "")}))
    assert calls == [("e0", "a"), ("e0", "b"), ("e1", "a"), ("e1", "b")]     # the pair is complete; the round goes on
    assert [e["episode"] for e in st["complete_pairs"]] == ["e0", "e1"] and st["not_complete"] == {}
    assert list(st["episode_cap_stops"]) == ["e0 a"] and st["episode_cap_stops"]["e0 a"] <= 3.0


def test_a_crash_keeps_its_reserve_and_a_failure_without_tokens_can_be_retried(M, cfg, tmp_path):
    runs = tmp_path / "runs"
    with pytest.raises(SystemExit, match="no tokens were used"):
        go(M, cfg, eps(1), tmp_path, runs, "http://x", True, maker([], special={("e0", "a"): (0, 0, "401")}))
    calls = []
    assert go(M, cfg, eps(1), tmp_path, runs, "http://x", True, maker(calls))["spent_usd"] == 2.0 and len(calls) == 2
    led = M.Ledger(runs / "rounds" / "t" / "ledger.jsonl")
    led.add(season="s", stratum="threat", episode="e7", tag="a", state="started", usd=1.5)
    assert M.Ledger(led.path).spent() == 3.5


def test_another_prompt_version_is_not_a_result(M, cfg, tmp_path):
    cfg["prompt_version"] = "p-other"
    with pytest.raises(SystemExit, match="prompt p-new"):
        go(M, cfg, eps(1), tmp_path, tmp_path / "runs", "http://x", True, maker([]))
    st = M.status(cfg, M.Ledger(tmp_path / "runs" / "rounds" / "t" / "ledger.jsonl"))
    assert st["complete_pairs"] == [] and "prompt p-new" in st["not_complete"]["e0 a a1"]
    calls = []
    with pytest.raises(SystemExit, match="prompt p-new"):
        go(M, cfg, eps(2), tmp_path, tmp_path / "runs", "http://x", True, maker(calls))
    assert calls == [("e1", "a")]                                       # e0 is out for good


@pytest.mark.parametrize("failure", ["APIError: HTTP 500 after 3 retries", "internal", "norow"])
def test_an_infrastructure_failure_stops_the_round_and_is_rerun_once(M, cfg, tmp_path, failure):
    cfg["cap_usd"] = 100.0
    runs = tmp_path / "runs"
    first = [(1, 500_000, failure), (2, 500_000, "")]
    with pytest.raises(SystemExit, match="A person looks first; run again to rerun it once"):
        go(M, cfg, eps(2), tmp_path, runs, "http://x", True, maker([], special={("e0", "b"): first}))
    calls = []
    st = go(M, cfg, eps(2), tmp_path, runs, "http://x", True,
               maker(calls, special={("e0", "b"): first[1:]}))
    assert calls == [("e0", "b"), ("e1", "a"), ("e1", "b")]                   # a's finished half is kept
    assert [e["episode"] for e in st["complete_pairs"]] == ["e0", "e1"]
    assert list(st["not_complete"]) == ["e0 b a1"] and st["not_complete"]["e0 b a1"].startswith("infra")
    assert st["spent_usd"] == pytest.approx(0.5 + 1 + 1 + 1 + 1)            # the failed attempt stays spent
    failed = runs / "rounds" / "t" / "failed"
    assert (failed / "e0.b.a1.json").exists() == (failure != "norow")      # recorded, never silently replaced
    assert (runs / "s-b" / "episodes" / "e0.b.json").exists()


def test_a_second_infrastructure_failure_breaks_the_pair_for_good(M, cfg, tmp_path):
    cfg["cap_usd"] = 100.0
    runs = tmp_path / "runs"
    bad = {("e0", "a"): (1, 500_000, "APIError: HTTP 503")}
    for _ in range(2):
        with pytest.raises(SystemExit, match="A person looks first"):
            go(M, cfg, eps(2), tmp_path, runs, "http://x", True, maker([], special=bad))
    calls = []
    st = go(M, cfg, eps(2), tmp_path, runs, "http://x", True, maker(calls))
    assert calls == [("e1", "a"), ("e1", "b")] and [e["episode"] for e in st["complete_pairs"]] == ["e1"]
    assert sorted(st["not_complete"]) == ["e0 a a1", "e0 a a2"]


def test_the_hold_back_pays_for_reruns_and_real_events_not_new_simulated_episodes(M, cfg, tmp_path):
    cfg.update(cap_usd=10.0, hold_back=0.3)                                 # new simulated episodes inside $7
    calls = []
    real = eps(2, "real")
    st = go(M, cfg, [eps(1)[0], real[0], *eps(3)[1:], real[1]], tmp_path, tmp_path / "runs", "http://x", True,
               maker(calls))
    # e0 ($2), r0 ($2): spent 4 + reserves 3 <= 7 allows e1; spent 6 + 3 > 7 stops e2, and the round stops there
    assert [c[0] for c in calls] == ["e0", "e0", "r0", "r0", "e1", "e1"] and st["spent_usd"] == 6.0
    calls = []
    st = go(M, cfg, real[1:], tmp_path, tmp_path / "runs", "http://x", True, maker(calls))
    assert calls == [("r1", "a"), ("r1", "b")] and st["spent_usd"] == 8.0   # a real event may use the held-back part
    assert st["real_runs"] == ["runs/v3real-a", "runs/v3real-b"] and set(st["model_runs"]) == {"s"}


def test_nothing_runs_without_prices_or_without_go(M, cfg, tmp_path, capsys):
    calls = []
    go(M, cfg, eps(1), tmp_path, tmp_path / "runs", "http://x", False, maker(calls))
    assert len(calls) == 2 and not (tmp_path / "runs").exists() and "e0" in capsys.readouterr().out
    cfg["models"][1]["usd_per_mtok"]["output"] = None
    with pytest.raises(SystemExit, match="price of output"):
        go(M, cfg, eps(1), tmp_path, tmp_path / "runs", "http://x", True, maker(calls))


def test_the_committed_config_is_the_release_round(M):
    c = M.load_config(M.CONFIG)
    assert c["cap_usd"] == 300 and c["hold_back"] == 0.15 and len(c["models"]) == 2 and M.missing(c) == []
    assert c["prompt_version"] == "p7-v3s1" and c["real_prompt_version"] == "p5"
    assert [m["model"] for m in c["models"]] == ["anthropic/claude-opus-5-6", "gpt-6.1-terra"]
    opus = c["models"][0]
    assert M.cost(opus["tokens_seen"], opus["usd_per_mtok"]) == pytest.approx(13.59, abs=0.02)
    desk = {"desk_secret_file": "/s", "wphase_gf": "/g.h5", "wphase_python": "/py"}
    cmd = M.command(c, opus, {"track": "sim", "season": "m2r3", "episode": "e"}, M.ROOT, M.ROOT, "http://x", desk)
    assert "--awareness-probe" in cmd and "--progress" in cmd and not any("key" in x.lower() for x in cmd)
    assert cmd[cmd.index("--world") + 1] == "v3s1" and cmd[cmd.index("--desk-secret-file") + 1] == "/s"
    assert cmd[cmd.index("--seismic-fields") + 1].endswith("m2r3/seismic")
    real = M.command(c, opus, {"track": "real", "season": "v3real", "episode": "e"}, M.ROOT, M.ROOT, "http://x", desk)
    assert real[real.index("--world") + 1] == "v1" and "--awareness-probe" not in real
    assert not {"--data-root", "--desk-secret-file", "--seismic-fields"} & set(real)
    # the final selection and the eval set are pinned; the held-out seasons take the eval set, scored on its key
    assert c["selection"] == {"version": "v3-tasksel-2",
                              "sha256": "cc934ce7607b3abcc7c73613bffea1e2b74177efe3c06c2dccfa9723b6b748b8"}
    assert c["eval_set"] == {"seasons": ["m3al2", "m3pc2"], "label": "evalkey-1",
                             "sha256": "aa2079bca8f58a8af702146a0f6cb7f1cbf7396b8bffd03ee7c089b15d44d397"}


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


def test_held_out_seasons_take_the_eval_set_in_list_order_scored_on_its_key(M, cfg, tmp_path, capsys):
    """No season folder is needed to plan: a training season's order is the selection's index, a held-out season's
    the eval set's list. A listed task that is not of its set, another file, a stratum or no eval set stop the plan;
    run --go stops before an eval-set task whose key is not in its season folder."""
    sel = {"selection_version": "v3-tasksel-2", "score_version": RG.SCORE_VERSION,
           "tasks": {"t": [{"episode_id": f"t{i}", "index": i, "set": s} for i, s in
                           reversed(list(enumerate(["dropped", "main", "quiet", "main", "main"])))],
                     "h": [{"episode_id": f"h{i}", "index": i, "set": s} for i, s in
                           enumerate(["main", "dropped", "main", "main", "quiet"])]}}
    ev = {"seasons": {"h": {"main": [{"episode_id": "h3"}, {"episode_id": "h0"}], "quiet": [{"episode_id": "h4"}]}}}
    (tmp_path / "sel.json").write_text(json.dumps(sel))
    (tmp_path / "ev.json").write_text(json.dumps(ev))
    sel, ev = M.load_pinned(tmp_path / "sel.json"), M.load_pinned(tmp_path / "ev.json")
    picks = [{"season": "t", "n": 1}, {"season": "h", "n": 1}, {"season": "t", "set": "quiet", "n": 1},
             {"season": "h", "set": "quiet", "n": 1}, {"season": "t", "n": 1}, {"season": "h", "n": 1}]
    c = {**cfg, "picks": picks, "selection": {"sha256": sel["sha256"]},
         "eval_set": {"seasons": ["h"], "label": "evalkey-1", "sha256": ev["sha256"]}}
    none = tmp_path / "no-seasons"
    got = M.plan(c, none, sel, eval_set=ev)
    assert [(e["episode"], e["set"], e["label"]) for e in got] == [
        ("t1", "main", "label A"), ("h3", "main", "evalkey-1"), ("t2", "quiet", "label A"),
        ("h4", "quiet", "evalkey-1"), ("t3", "main", "label A"), ("h0", "main", "evalkey-1")]
    with pytest.raises(SystemExit, match="has 0 main tasks left for a pick of 1 in the eval set"):   # h2: not listed
        M.plan({**c, "picks": [*picks, {"season": "h", "n": 1}]}, none, sel, eval_set=ev)
    with pytest.raises(SystemExit, match="come from the eval set"):
        M.plan(c, none, sel)
    with pytest.raises(SystemExit, match="no stratum"):
        M.plan({**c, "picks": [{"season": "h", "stratum": "threat", "n": 1}]}, none, sel, eval_set=ev)
    bad = {**ev, "seasons": {"h": {"main": [{"episode_id": "h1"}], "quiet": []}}}
    with pytest.raises(SystemExit, match="position 0 is 'dropped' in the selection"):
        M.plan(c, none, sel, eval_set={**bad, "sha256": ev["sha256"]})
    with pytest.raises(SystemExit, match="the eval set file's SHA-256"):
        M.plan(c, none, sel, eval_set={**ev, "sha256": "c" * 64})
    with pytest.raises(SystemExit, match="the selection file's SHA-256"):
        M.plan(c, none, {**sel, "sha256": "c" * 64}, eval_set=ev)
    (tmp_path / "round.json").write_text(json.dumps(c))
    assert M.main(["plan", "--config", str(tmp_path / "round.json"), "--seasons", str(none), "--runs-dir",
                   str(tmp_path / "runs"), "--selection", str(tmp_path / "sel.json"), "--eval-set",
                   str(tmp_path / "ev.json")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["eval_set"] == {"sha256": ev["sha256"], "seasons": ["h"]} and len(out["episodes"]) == 6
    seasons, calls = tmp_path / "seasons", []
    with pytest.raises(SystemExit, match="its eval key is not in the season folder"):
        go(M, c, got[:2], seasons, tmp_path / "runs", "http://x", True, maker(calls))
    assert [x[0] for x in calls] == ["t1", "t1"]
    (seasons / "h" / "evalkey").mkdir(parents=True)
    (seasons / "h" / "evalkey" / "h3.npz").write_bytes(b"")
    go(M, c, got[:2], seasons, tmp_path / "runs", "http://x", True, maker(calls))
    assert [x[0] for x in calls] == ["t1", "t1", "h3", "h3"]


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
    go(M, cfg, eps_, tmp_path, tmp_path / "runs", "http://x", True, maker(calls, turns=1, per_turn=1000),
          selection_sha="f" * 64)
    assert len(calls) == 4
    rows = [json.loads(x) for x in (tmp_path / "runs" / "rounds" / "t" / "ledger.jsonl").read_text().splitlines()]
    assert rows and all("set" not in r and r["selection_sha256"] == "f" * 64 for r in rows)
    assert not any(x in (tmp_path / "runs").joinpath("s-a", "results.jsonl").read_text() for x in ("quiet", "main"))
    with pytest.raises(SystemExit, match="another task selection"):
        go(M, cfg, eps_, tmp_path, tmp_path / "runs", "http://x", True, maker(calls), selection_sha="0" * 64)


def test_the_committed_picks_play_all_19_eval_events_after_dev_and_simulated_smoke_pairs(M):
    c = M.load_config(M.CONFIG)
    evs = M.real_events()
    real = M.plan({"picks": [p for p in c["picks"] if p.get("track") == "real"]}, M.ROOT, None, evs)
    split = {e["event_id"]: e["split"] for e in evs}
    assert [split[e["episode"]] for e in real] == ["dev"] + ["eval"] * 19
    assert {e["episode"] for e in real[1:]} == {e for e, s in split.items() if s == "eval"}
    assert c["picks"][0] == {"track": "real", "events": ["2012-10-28-haida-gwaii"]}    # the smoke: a dev event
    assert c["picks"][1].get("track") is None and c["picks"][2] == {"track": "real", "split": "eval", "n": 19}
    sims = [p for p in c["picks"] if p.get("track") != "real"]
    assert [p.get("set", "main") for p in sims].count("quiet") == 1 and not any("stratum" in p for p in sims)
    assert {p["season"] for p in sims} == {"m2r3", "m3pc2", "m3jt2", "m3ca2", "m3al2"}
    eps_ = real[:1] + [{"track": "sim", "set": "main"}] + real[1:] + [{"track": "sim", "set": "main"}] * 11
    ex = M.expected(c, eps_)
    # runner-4's predicted costs (docs/v3/model-runs.md, "What it costs"): 7 pairs by this arithmetic (5 at runner-2's)
    assert ex["real_fits"] and ex["planned_within_usd"] == 255.0 and 6 <= ex["sim_pairs_expected"] <= 8


def test_real_event_picks_and_exclusion(M, cfg, tmp_path):
    evs = [{"event_id": f"v{i}", "split": s} for i, s in enumerate(["dev", "eval", "eval", "dev"])]
    pk = [{"track": "real", "events": ["v3"]}, {"track": "real", "split": "eval", "n": 2}]
    got = M.plan({"picks": pk}, tmp_path, None, evs)
    assert [(e["episode"], e["set"]) for e in got] == [("v3", "real dev"), ("v1", "real eval"), ("v2", "real eval")]
    with pytest.raises(SystemExit, match="taken by an earlier pick"):
        M.plan({"picks": [*pk, {"track": "real", "events": ["v1"]}]}, tmp_path, None, evs)
    with pytest.raises(SystemExit, match="0 eval events left"):
        M.plan({"picks": [*pk, {"track": "real", "split": "eval", "n": 1}]}, tmp_path, None, evs)
    runs = tmp_path / "runs"
    cfg["cap_usd"] = 100.0
    st = go(M, cfg, got, tmp_path, runs, "http://x", True, maker([]), max_pairs=1)
    assert [e["episode"] for e in st["complete_pairs"]] == ["v3"]           # the smoke pair alone
    st = M.exclude(cfg, runs, got, "v3", "smoke: the prompt changed after it")
    assert st["complete_pairs"] == [] and st["spent_usd"] == 2.0
    assert sorted(p.name for p in (runs / "rounds" / "t" / "excluded").iterdir()) == ["v3.a.a1.json", "v3.b.a1.json"]
    calls = []
    st = go(M, cfg, got, tmp_path, runs, "http://x", True, maker(calls))
    assert [c[0] for c in calls] == ["v1", "v1", "v2", "v2"] and len(st["complete_pairs"]) == 2


def test_run_go_wants_the_key_in_its_environment_and_the_desk_paths(M, cfg, tmp_path, monkeypatch):
    cfg["picks"] = [{"track": "real", "events": ["2012-10-28-haida-gwaii"]}]
    (tmp_path / "round.json").write_text(json.dumps(cfg))
    base = ["run", "--config", str(tmp_path / "round.json"), "--runs-dir", str(tmp_path / "runs"),
            "--base-url", "http://x", "--go"]
    monkeypatch.delenv("TSUNAMI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match='TSUNAMI_API_KEY="\\$\\(cat <key file>\\)"'):
        M.main(base)
    cfg["picks"].append({"season": "s", "n": 1})
    sel = toy_season(tmp_path / "seasons", ["threat"], ["main"])
    (tmp_path / "selection.json").write_text(json.dumps({k: v for k, v in sel.items() if k != "sha256"}))
    (tmp_path / "round.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="need --desk-secret-file"):
        M.main([*base, "--seasons", str(tmp_path / "seasons"), "--selection", str(tmp_path / "selection.json")])


def test_the_task_list_is_fixed_before_any_play(M, cfg, tmp_path):
    e = eps(2)
    cfg["episodes_sha256"] = None
    with pytest.raises(SystemExit, match="fixed by rule before any play"):
        M.run(cfg, e, tmp_path, tmp_path / "runs", "http://x", True, maker([]))
    cfg["episodes_sha256"] = M.episodes_sha256(e)
    with pytest.raises(SystemExit, match="fixed by rule before any play"):
        M.run(cfg, list(reversed(e)), tmp_path, tmp_path / "runs", "http://x", True, maker([]))
    assert M.episodes_sha256([{**x, "set": "quiet", "stratum": "null"} for x in e]) == M.episodes_sha256(e)
    calls = []
    M.run(cfg, e, tmp_path, tmp_path / "runs", "http://x", False, maker(calls))   # printing commands needs no list
    assert len(calls) == 4 and not (tmp_path / "runs").exists()
    sha = M.load_config(M.CONFIG)["episodes_sha256"]                             # committed once the selection was made
    assert isinstance(sha, str) and len(sha) == 64 and int(sha, 16) >= 0


def test_after_the_smoke_pairs_the_projection_uses_their_measured_costs(M, cfg, tmp_path):
    cfg.update(cap_usd=100.0, hold_back=0.2)
    for m, (s, r) in zip(cfg["models"], [(10.0, 3.0), (6.0, 2.0)]):
        m["expected_usd"] = {"sim": s, "real": r}
    plan_ = [*eps(1, "real"), *eps(1)]
    more = [{"track": "real", "season": "v3real", "stratum": None, "episode": f"x{i}"} for i in range(5)] + [
        {"track": "sim", "season": "s", "stratum": "threat", "episode": f"y{i}"} for i in range(9)]
    before = M.expected(cfg, plan_ + more)
    assert before["real_events_usd"] == 30.0 and before["sim_pair_usd"] == 16.0 and before["sim_pairs_expected"] == 3
    runs = tmp_path / "runs"
    go(M, cfg, plan_, tmp_path, runs, "http://x", True, maker([], turns=1))     # each episode costs $0.50
    after = M.expected(cfg, plan_ + more, M.Ledger(runs / "rounds" / "t" / "ledger.jsonl"))
    assert after["spent_usd"] == 2.0 and after["real_events_to_play"] == 5 and after["real_events_usd"] == 5.0
    assert after["sim_pair_usd"] == 1.0 and after["sim_pairs_listed"] == 9 and after["sim_pairs_expected"] == 9
    assert after["basis"]["a"] == {"sim": "measured, 1 episode(s)", "real": "measured, 1 episode(s)"}
