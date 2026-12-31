"""Reference policies (contract section 8) and episode logs (section 9) on the SYNTHETIC fixture."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from fixtures.common import EID, FIXTURE_ROOT, REPO, STUB_FORECAST, session

from tsunamisim_core import data as D
from tsunamisim_core.logs import MAX_OUTPUT_BYTES, episode_log, rescore_log, truncate
from tsunamisim_core.prompt import system_prompt
from tsunamisim_core.references import (
    POLICIES,
    R3_POST_MIN,
    bayes_level,
    magnitude_tier,
    make_policy,
    miss_density,
    run_policy,
)
from tsunamisim_core.scoring import BETA, F

O = D.iso_to_epoch("2099-01-01T00:00:00Z")


def run(name, **over):
    s = session(**over)
    run_policy(s, make_policy(name))
    return s, episode_log(s, name, "test")


@pytest.fixture(scope="module")
def logs():
    return {name: run(name)[1] for name in POLICIES}


def test_all_references_finish(logs):
    for name, log in logs.items():
        assert log["done"] and log["end_reason"] == "horizon", name
        assert log["score"]["C_idle"] == pytest.approx(logs["R0"]["score"]["C"])


def test_clairvoyant_zero_through_session(logs):
    assert logs["clairvoyant"]["score"]["C"] == 0.0
    assert logs["clairvoyant"]["score"]["S_event"] == 1.0


def test_idle_and_always_max(logs):
    r0, r1 = logs["R0"]["score"], logs["R1"]["score"]
    # idle pays the full-miss cost of each threshold reached: M_ZA(0.3 m) + M_ZA(1 m) + M_ZB(0.3 m)
    assert r0["fa"] == 0 and r0["miss"] == r0["C"] == pytest.approx(0.01 + 2.0 + 0.005) and not logs["R0"]["products"]
    assert r1["miss"] == 0
    # R1's product goes out at t_start + 1 min, so the first minute is at level 0 (ZA k3, ZB k2+k3 not charged).
    # Needless minutes per threshold (0.3 m, 1 m, 3 m): ZA 119, 309, 551; ZB 179, 551, 551 (ZC is not observed).
    A = {z["zone_id"]: z["A_de_per_hour"] for z in D.load_zones(FIXTURE_ROOT)}
    exp = sum(a * n for a, n in zip(A["ZA"], (119, 309, 551))) / 60 + sum(
        a * n for a, n in zip(A["ZB"], (179, 551, 551))) / 60
    assert r1["fa"] == pytest.approx(exp, abs=1e-6)
    assert logs["R1"]["levels_timeline"]["ZC"] == [["2099-01-01T00:03:00Z", 0], ["2099-01-01T00:04:00Z", 3]]


def test_magnitude_rule(logs):
    assert [magnitude_tier(m) for m in (7.5, 7.6, 7.8, 7.9, 8.5, 8.6, 9.1)] == [0, 1, 1, 2, 2, 3, 3]
    p = logs["R2"]["products"]
    # Mw 7.9 at the page: ZA (ETA < 3 h) warning, ZB and ZC advisory
    assert p[0]["levels"] == {"ZA": 2, "ZB": 1, "ZC": 1}
    # each zone is cancelled at its ETA + 3 h (from the stub's travel times)
    cancels = {z: lv for pr in p[1:] for z, lv in pr["levels"].items()}
    assert set(cancels.values()) == {0}


def test_miss_density_matches_scorer():
    eta = 10_000.0
    assert miss_density(eta - 61 * 60, eta) == 0.0
    assert miss_density(eta - 30 * 60, eta) == pytest.approx(BETA * (F(30.0) - F(29.0)))
    assert miss_density(eta, eta) == miss_density(eta + 3600, eta) == pytest.approx((1 - BETA) / R3_POST_MIN)
    # a level in place for the whole last hour avoids BETA of a full miss before arrival
    assert sum(miss_density(eta - 60 * j, eta) for j in range(1, 61)) == pytest.approx(BETA)


def test_bayes_level():
    M, A = [0.01, 2.0, 40.0], [0.003, 0.1, 0.15]
    # more than an hour ahead a level protects nothing: stay at 0 even when the threat is certain
    assert bayes_level((1.0, 1.0, 1.0), M, A, 0.0) == 0
    m = miss_density(0.0, 30 * 60)
    for k in range(3):
        p_star = A[k] / (A[k] + 60 * M[k] * m)
        lo, hi = [0.0, 0.0, 0.0], [1.0] * k + [0.0] * (3 - k)
        lo[:k] = hi[:k] = [1.0] * k
        lo[k], hi[k] = p_star * 0.99, min(p_star * 1.01, 1.0)
        assert bayes_level(lo, M, A, m) == k and bayes_level(hi, M, A, m) == k + 1, k
    # ties go to the lower level; missing probabilities count as 0
    assert bayes_level((None, None, None), M, A, m) == 0
    assert bayes_level((1.0, 1.0, 1.0), M, [0.0, 0.0, 0.0], 0.0) == 0


def test_forecast_rule(logs):
    calls = [c for t in logs["R3"]["turns"] for c in t["calls"]]
    assert sum(c["name"] == "forecast" for c in calls) >= len(logs["R3"]["turns"]) - 1
    assert logs["R3"]["products"]


def test_operator_replay(logs):
    p = logs["R5"]["products"]
    assert [x["issued_utc"] for x in p] == ["2099-01-01T00:08:00Z", "2099-01-01T06:00:00Z"]
    assert all(x["by"] == "operator" for x in p)
    assert p[0]["levels"] == {"ZA": 2, "ZB": 1, "ZC": 1}


def test_policy_runs_are_deterministic():
    for name in ("R2", "R3", "R5"):
        a = json.dumps(run(name)[1], sort_keys=True)
        b = json.dumps(run(name)[1], sort_keys=True)
        assert a == b, name


def test_log_shape_and_rescore(logs):
    log = logs["R3"]
    assert log["schema"] == "tsunamisim-episode/1" and log["task_id"] == f"tsunamisim-v1/{EID}"
    t0 = log["turns"][0]
    assert t0["turn"] == 1 and t0["digest"] and t0["calls"][0]["name"] == "forecast"
    assert {"name", "args", "t_utc", "cost_s", "output"} <= set(t0["calls"][0])
    assert rescore_log(log, FIXTURE_ROOT)["C"] == pytest.approx(log["score"]["C"])
    for name, lg in logs.items():
        assert rescore_log(lg, FIXTURE_ROOT)["C"] == pytest.approx(lg["score"]["C"]), name
    assert len(json.dumps(log)) < 200_000


def test_truncate_marker():
    big = {"x": "a" * 10_000}
    t = truncate(big)
    assert t["_truncated"].startswith("[truncated: ") and len(json.dumps(t)) <= MAX_OUTPUT_BYTES + 200
    assert truncate({"x": 1}) == {"x": 1}


def test_prompt_is_event_agnostic():
    s = session()
    p = system_prompt(s.zones, s.settings)
    for word in ("EXERCISE", "0.3 m", "1 m", "3 m", "half the largest", "crest", "end_turn", "ZA"):
        assert word in p
    for leak in ("2099", "synthetic test event", "Tohoku", "Maule", "Kamchatka"):
        assert leak.lower() not in p.lower()


def test_run_episode_script_reference(tmp_path):
    cmd = [sys.executable, str(REPO / "scripts" / "run_episode.py"), "--policy", "R1", "--data-root", str(FIXTURE_ROOT),
           "--forecast-module", STUB_FORECAST, "--run", "t", "--runs-dir", str(tmp_path), "--split", "dev"]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    row = json.loads((tmp_path / "t" / "results.jsonl").read_text().splitlines()[0])
    assert row["event_id"] == EID and row["miss"] == 0
    assert (tmp_path / "t" / "episodes" / f"{EID}.R1.json").exists()
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "score_run.py"), str(tmp_path / "t"), "--data-root",
                        str(FIXTURE_ROOT)], capture_output=True, text=True, check=False)
    assert r.returncode == 0 and "R1" in r.stdout


def test_model_context_policy():
    sys.path.insert(0, str(REPO / "scripts"))
    import run_episode as RE

    turns = [{"turn": i, "digest": f"d{i}", "products": ([{"issued_utc": "t", "levels_set": {"ZA": 1}}] if i == 2 else
                                                       []),
              "messages": [{"role": "user", "content": f"d{i}"}, {"role": "assistant", "content": f"a{i}"}]}
             for i in range(1, 10)]
    msgs = RE.context("SYS", turns, every=1)                # trimmed at every turn (runner-3)
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert [m["content"] for m in msgs[1:7]][::2] == ["d1", "d2", "d3"]
    assert "ZA" in msgs[4]["content"] and "no product" in msgs[2]["content"]
    assert [m["content"] for m in msgs[7:]] == [x for i in range(4, 10) for x in (f"d{i}", f"a{i}")]
    # runner-4: 9 turns were last trimmed at 7 (turns 1, 4, 7 start a trim): one summary, then turns 2-9 in full
    msgs = RE.context("SYS", turns)
    assert RE.TRIM_EVERY == 3 and msgs[:3] == RE.context("SYS", turns[:7], every=1)[:3] and msgs[1]["content"] == "d1"
    assert [m["content"] for m in msgs[3:]] == [x for i in range(2, 10) for x in (f"d{i}", f"a{i}")]


def test_model_driver_loop_with_scripted_client():
    """The chat-completions loop end to end with a scripted fake client (no network)."""
    import types

    sys.path.insert(0, str(REPO / "scripts"))
    import run_episode as RE

    def tc(i, name, args):
        return types.SimpleNamespace(id=f"c{i}", function=types.SimpleNamespace(name=name, arguments=json.dumps(args)))

    script = iter([
        [tc(1, "get_situation", {}), tc(2, "issue_product", {"levels": {"ZA": 2, "ZB": 1}, "headline": "m"})],
        [tc(3, "end_turn", {})],
    ])

    class FakeCompletions:
        def create(self, **kw):
            assert kw["messages"][0]["role"] == "system" and kw["tools"]
            calls = next(script, None)
            msg = types.SimpleNamespace(content="thinking aloud" if calls else "", tool_calls=calls)
            usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

    import openai

    drv = RE.ModelDriver.__new__(RE.ModelDriver)
    drv.openai = openai
    drv.a = types.SimpleNamespace(model="fake", reasoning_effort=None, temperature=None, max_completion_tokens=None,
                                  retries=0)
    drv.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))
    drv.tools = RE.tool_specs()
    s = session()
    notes, usage, error = drv.run(s)
    assert error is None and s.done and s.end_reason == "horizon"
    assert s.products[0]["levels"] == {"ZA": 2, "ZB": 1}
    assert notes[1]["text"] == ["thinking aloud", "thinking aloud"] and notes[2]["implicit_end_turn"]
    assert usage["calls"] == s.turn + 1
    log = episode_log(s, "model", "fake", model="fake", turn_notes=notes)
    assert log["turns"][0]["agent"]["text"] and log["score"]["C"] > 0
