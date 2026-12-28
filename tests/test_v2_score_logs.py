"""Scoring model runs on a V2 season (docs/v2/oracle.md, "Scoring model runs"): a log's regret against hand-made
expected costs, the pooled rho of a model beside the references, the V2 Tier-1 prompt, and the whole path on the
SYNTHETIC toy season: scripts/run_episode.py with a scripted fake model on the season's data root, then
v2_season_report.py score-logs and report. No network. What the agent sees in a V2 episode (p6-v2t1 and the
presentation layer) is tested in tests/test_v2_present.py."""

from __future__ import annotations

import json
import shutil
import threading

import numpy as np
import pytest
from fixtures import v2_season_toy as T
from fixtures.common import STUB_FORECAST

from tsunamisim_core import data as D
from tsunamisim_core import scoring
from tsunamisim_core.prompt import PROMPT_VERSIONS, system_prompt, world_of
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

N_EP = 2


# ---------------------------------------------------------------- units: a synthetic EC table and a synthetic log

def _log(t0: float, minutes: int, products: list[tuple[float, dict]]) -> dict:
    return {"event": {"event_id": "v2-unit-000000000000"}, "t_start_utc": D.epoch_to_iso(t0),
            "horizon_utc": D.epoch_to_iso(t0 + 60.0 * minutes),
            "products": [{"seq": i + 1, "issued_utc": D.epoch_to_iso(t), "levels": lv}
                         for i, (t, lv) in enumerate(products)]}


def test_log_regret_against_a_hand_made_table():
    t0 = 1_000_000_020.0
    t_grid = scoring.minute_grid(t0, t0 + 240.0)                   # 4 scored minutes
    ec = np.zeros((2, 4, 4))
    ec[0, :, :] = [[0.0, 0.0, 5.0, 5.0],                           # zone a, level 0: cheap early, dear late
                   [1.0, 1.0, 1.0, 1.0],
                   [2.0, 2.0, 0.5, 0.5],                           # level 2 is the Bayes action in minutes 2-3
                   [9.0, 9.0, 9.0, 9.0]]
    ec[1, 0, :] = 0.2                                              # zone b: idle is best throughout
    ec[1, 1:, :] = 0.7
    # a level-2 warning for a issued 30 s into minute 1 counts from minute 2; b raised to 1 at minute 3
    lg = _log(t0, 4, [(t0 + 90.0, {"a": 2}), (t0 + 180.0, {"b": 1})])
    r = RG.log_regret(lg, ec, ["a", "b"], t_grid)
    assert r["levels"].tolist() == [[0, 0, 2, 2], [0, 0, 0, 1]]
    assert r["R"] == pytest.approx(0.5)                            # zone b, minute 3: 0.7 - 0.2
    assert r["EC_bayes"] == pytest.approx(0.0 + 0.0 + 0.5 + 0.5 + 4 * 0.2)
    assert r["n_minutes_off_bayes"] == 1
    # idle: zone a pays 5 - 0.5 twice
    assert RG.log_regret(_log(t0, 4, []), ec, ["a", "b"], t_grid)["R"] == pytest.approx(9.0)
    # a log on another clock is refused
    with pytest.raises(ValueError, match="scored minutes"):
        RG.log_regret(_log(t0 + 60.0, 4, []), ec, ["a", "b"], t_grid)
    with pytest.raises(ValueError, match="scored minutes"):
        RG.log_regret(_log(t0, 5, []), ec, ["a", "b"], t_grid)


@pytest.fixture(scope="module")
def rep():
    return T.load_script("v2_season_report")


def _ep(R, refs, C=1.0, C_idle=2.0, stratum="threat", usage=None, wall=None):
    return {"R": R, "C": C, "C_idle": C_idle, "stratum": stratum, "fa": 0.0, "fa_zone_hours": 0.0,
            "refs": {p: {"R": r, "C": c, "C_idle": C_idle, "stratum": stratum, "fa": 0.0, "fa_zone_hours": 0.0}
                     for p, (r, c) in refs.items()}, "usage": usage, "wall_s": wall}


def test_pool_model_rho_on_the_same_rows(rep):
    eps = [_ep(1.0, {"R0": (4.0, 2.0), "R3": (2.0, 1.5), "bayes": (0.0, 0.5)}, C=1.0),
           _ep(3.0, {"R0": (6.0, 2.0), "R3": (1.0, 1.0), "bayes": (0.0, 0.25)}, C=0.5)]
    out = rep.pool_model(eps)
    assert out["refs"] == ["R0", "R3", "bayes"]
    assert out["rho"]["model"] == pytest.approx(4.0 / 10.0)
    assert out["rho"]["R3"] == pytest.approx(3.0 / 10.0) and out["rho"]["bayes"] == 0.0
    assert out["R_total"]["R0"] == pytest.approx(10.0) and out["R_mean"]["model"] == pytest.approx(2.0)
    # delta-method SE of a ratio of sums, as regret.rho gives it for the season
    assert out["rho_se"]["model"] == pytest.approx(RG.rho([{"m": 1.0, "R0": 4.0}, {"m": 3.0, "R0": 6.0}],
                                                          ["m"])["rho_se"]["m"])
    assert out["skill"]["model"]["S"] == pytest.approx(1.0 - 1.5 / 4.0)
    assert out["skill"]["R3"]["S"] == pytest.approx(1.0 - 2.5 / 4.0)
    assert out["strata"] == {"threat": 2, "advisory": 0, "null": 0}
    # a reference missing on one row is left out; without R0 there is no rho
    eps[1]["refs"].pop("R3")
    assert rep.pool_model(eps)["refs"] == ["R0", "bayes"]
    assert "error" in rep.pool_model([_ep(1.0, {"R3": (1.0, 1.0)})])
    assert rep.pool_model([])["error"] == "no episodes"


def test_usage_totals_count_cost_only_where_reported(rep):
    u = {"prompt_tokens": 1000, "completion_tokens": 100, "calls": 4, "api_s": 2.5, "cost_usd": 0.5}
    eps = [_ep(0, {}, usage=u, wall=10.0), _ep(0, {}, usage={**u, "cost_usd": None}, wall=30.0),
           _ep(0, {}, usage=None, wall=None)]
    out = rep.usage_totals(eps)
    assert out["total"]["prompt_tokens"] == 2000 and out["total"]["calls"] == 8
    assert out["total"]["cost_usd"] == 0.5 and out["total"]["n_with_cost"] == 1
    assert out["per_episode"]["cost_usd"] == 0.5 and out["per_episode"]["wall_s"] == 20.0
    assert out["per_episode"]["prompt_tokens"] == pytest.approx(2000 / 3)


# ---------------------------------------------------------------- the V2 Tier-1 prompt (decision of 2026-12-21)

def test_v2_prompt_is_p6_and_keeps_v1_numbers():
    zones = D.load_zones(None)
    v1 = system_prompt(zones, None, 40, True)
    v2 = system_prompt(zones, None, 40, True, world="v2t1")
    assert v1 == system_prompt(zones, None, 40, True, world="v1")
    assert "replay of a real earthquake" in v1 and "NTWC) at their issue times" in v1
    for s in ("replay of a real earthquake", "real tide gauge recorded", "another centre's bulletin",
              "NTWC broadcast", "they really became available", "simulated", "EXERCISE", "solo desk",
              "get_bulletins", "end_turn", "HOW YOU ARE SCORED"):
        assert s not in v2
    assert "DECISION COSTS" in v2 and "stand_by" in v2 and "duty scientist on watch" in v2 and "only scientist" not in v2
    # the same numbers: the cost weighing from the break-even rule on, and the zones table
    assert v1[v1.index("Weighing a level"):v1.index(" Zones whose gauges")] == v2[v2.index("Weighing a level"):
                                                                                 v2.index("\n\nTIME AND PAGES")]
    assert v1[v1.index("ZONES\n"):] == v2[v2.index("ZONES\n"):]
    assert world_of("v2-m2t1-0123456789ab") == "v2t1" and world_of("2021-07-29-chignik") == "v1"
    assert PROMPT_VERSIONS == {"v1": "p5", "v2t1": "p6-v2t1", "v3s1": "p7-v3s1"}       # v3s1: tests/test_v3_seis_desk.py
    with pytest.raises(ValueError):
        system_prompt(zones, world="v3")


# ---------------------------------------------------------------- integration on the toy season

@pytest.fixture(scope="module")
def season(tmp_path_factory, rep):
    tmp = tmp_path_factory.mktemp("v2score")
    store, darts = T.make_store(tmp / "greens.npz")
    T.make_catalogue(store, tmp / "cat.npz")
    gen = T.load_script("v2_generate_season")
    cfg = T.season_config(gen, tmp, tmp / "cat.npz", store)
    gen.generate(cfg, 0, N_EP, 1, pool=T.ToyPool(darts))
    man = gen.merge(cfg.dir)
    rep.play(cfg.dir, ("R0", "R3", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    return {"tmp": tmp, "dir": cfg.dir, "man": man}


def reply(tool_calls, n):
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{n}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}
        for i, (name, a) in enumerate(tool_calls)]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 20}}


class FakeModel:
    """A scripted model: ``warn`` zones get a level at the first turn; every turn ends at once (stand_by where the
    request offers it, a V2 episode; else end_turn)."""

    def __init__(self, warn: dict | None = None):
        self.warn = warn or {}
        self.payloads = []
        self.lock = threading.Lock()

    def call(self, method, path, payload=None, stats=None):
        with self.lock:
            self.payloads.append(payload)
            n = len(self.payloads)
        first = sum(1 for m in payload["messages"] if m["role"] == "assistant") == 0
        calls = ([("issue_product", {"levels": self.warn, "headline": "test"})] if first and self.warn else [])
        end = "stand_by" if any(t["function"]["name"] == "stand_by" for t in payload["tools"]) else "end_turn"
        return reply([*calls, (end, {})], n), {"x-litellm-response-cost": "0.01"}


def run_model(run_mod, season, run: str, tag: str, client, max_turns: int = 3):
    a = run_mod.argparse.Namespace(
        model=f"fake/{tag}", base_url="http://localhost:9/v1", reasoning_effort="high", temperature=None,
        max_completion_tokens=None, timeout=5.0, retries=0, no_echo=False, drop_unsupported_params=False,
        data_root=str(season["dir"] / "root"), forecast_module=STUB_FORECAST, max_turns=max_turns,
        max_tool_calls=None, policy=None, ssm_param=None, aws_profile=None, aws_region=None, nudges=0,
        cache_control="auto", world="auto")
    out = season["tmp"] / "runs" / run
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    driver = run_mod.ModelDriver(a, client=client)
    rows = [run_mod.run_one(m["episode_id"], a, out, tag, driver) for m in season["man"]["episodes"]]
    return out, rows


@pytest.fixture(scope="module")
def runs(season):
    run_mod = T.load_script("run_episode")
    idle_client, warn_client = FakeModel(), FakeModel()
    zones = D.load_zones(season["dir"] / "root")
    warn_client.warn = {z["zone_id"]: 1 for z in zones[:3]}
    out, _ = run_model(run_mod, season, "pair", "idle", idle_client)
    run_model(run_mod, season, "pair", "warn", warn_client)
    return {"out": out, "idle": idle_client, "warn": warn_client, "zones": zones}


def test_model_runs_on_the_season_get_the_v2_prompt_and_a_data_hash(season, runs):
    for client in (runs["idle"], runs["warn"]):
        system = client.payloads[0]["messages"][0]["content"]
        assert "duty scientist on watch" in system and "replay of a real earthquake" not in system
        names = {t["function"]["name"] for t in client.payloads[0]["tools"]}
        assert names >= {"issue_product", "stand_by"} and not names & {"end_turn", "get_bulletins"}
    lg = json.loads(next((runs["out"] / "episodes").glob("*.warn.json")).read_text())
    assert lg["harness"]["world"] == "v2t1" and lg["harness"]["prompt_version"] == "p6-v2t1"
    assert isinstance(lg["harness"]["present"]["offset_days"], int)
    assert lg["harness"]["events_sha256"] == season["man"]["root_files"]["events.json"]
    assert "/" not in json.dumps(lg["harness"]).replace("fake/", "")      # no local path in the log


def test_score_logs_idle_model_matches_r0_and_pools_rho(season, runs, rep):
    sd = season["dir"]
    outs = {o["tag"]: o for o in rep.score_logs(sd, runs["out"])}
    assert sorted(outs) == ["idle", "warn"]
    idle = outs["idle"]
    assert idle["label"] == "DRY RUN" and idle["note"].startswith("DRY RUN")
    assert idle["n_logs"] == N_EP and idle["n_finished"] == N_EP and idle["warnings"] == []
    for e in idle["episodes"]:
        row = json.loads((sd / "rows" / f"{e['episode_id']}.json").read_text())
        assert e["end_reason"] == "turn_cap" and e["finished"] and e["n_products"] == 0
        # an agent that never issues a product is the idle policy: the same regret and realised cost as R0's row
        assert e["R"] == row["policies"]["R0"]["R"] and e["refs"]["R0"]["R"] == row["policies"]["R0"]["R"]
        assert e["C"] == pytest.approx(row["policies"]["R0"]["C"]) and e["C_logged_agrees"] is True
        assert e["data_check"] == "events.json hash matches" and e["prompt_version"] == "p6-v2t1"
        assert e["usage"]["calls"] == 3 and e["usage"]["cost_usd"] == pytest.approx(0.03)
        assert e["wall_s"] is not None
    pl = idle["pooled"]
    assert pl["refs"] == ["R0", "R3", "bayes"] and pl["rho"]["bayes"] in (0.0, None)
    if pl["R_total"]["R0"] > 0:
        assert pl["rho"]["model"] == pytest.approx(1.0)
    assert idle["usage"]["total"]["cost_usd"] == pytest.approx(0.06)
    assert (sd / "models" / "idle.json").exists()


def test_score_logs_warning_model_regret_from_its_levels(season, runs, rep):
    sd = season["dir"]
    out = rep.score_logs(sd, runs["out"], tag="warn", label="warn-x")[0]
    assert out["model_label"] == "warn-x" and (sd / "models" / "warn-x.json").exists()
    zone_ids = [z["zone_id"] for z in runs["zones"]]
    for e, m in zip(out["episodes"], season["man"]["episodes"], strict=True):
        assert e["n_products"] == 1
        lg = json.loads((runs["out"] / "episodes" / f"{m['episode_id']}.warn.json").read_text())
        res = O.read_result(sd / m["oracle"]["path"])
        ec = res.ec(O.Weights.from_zones(runs["zones"], zone_ids))
        lv = RG.levels_from_log(lg, zone_ids, res.t_grid)
        assert lv[:3].max() == 1 and lv[3:].max() == 0
        assert e["R"] == pytest.approx(RG.regret_of_levels(ec, lv)["R"]) and e["R"] >= 0.0
        assert e["C"] == pytest.approx(lg["score"]["C"])
    rpt = rep.report(sd)
    assert set(rpt["models"]) >= {"idle", "warn", "warn-x"}
    assert rpt["models"]["warn-x"]["label"] == "DRY RUN" and rpt["models"]["warn-x"]["n_finished"] == N_EP
    assert "rho" in rpt["models"]["warn-x"]
    assert "R0" in rep.model_table(out) and "DRY RUN" in rep.model_table(out)


def test_score_logs_refuses_logs_from_elsewhere(season, runs, rep, tmp_path):
    sd = season["dir"]
    bad = tmp_path / "bad"
    shutil.copytree(runs["out"], bad)
    p = next((bad / "episodes").glob("*.idle.json"))
    lg = json.loads(p.read_text())
    lg["harness"]["events_sha256"] = "0" * 64
    p.write_text(json.dumps(lg))
    with pytest.raises(SystemExit, match="another data root"):
        rep.score_logs(sd, bad, tag="idle")
    lg["event"]["event_id"] = "v2-other-000000000000"
    p.write_text(json.dumps(lg))
    with pytest.raises(SystemExit, match="not episodes of this season"):
        rep.score_logs(sd, bad, tag="idle")
    with pytest.raises(SystemExit, match="--label needs one tag"):
        rep.score_logs(sd, runs["out"], label="x")


# ---------------------------------------------------------------- a V3 label from minute 2, logs from minute 3

def test_log_minutes_drops_only_a_v3_labels_minute_2(rep):
    """score-logs leaves out the label's first minute only when it is minute 2 and the log's minutes are the rest."""
    import types

    origin = 1_000_000_000.0
    lab = types.SimpleNamespace(origin=origin, t_grid=scoring.minute_grid(origin + 120.0, origin + 600.0))
    v2 = types.SimpleNamespace(origin=origin, t_grid=scoring.minute_grid(origin + 180.0, origin + 600.0))
    assert rep.log_minutes(_log(origin + 120.0, 8, []), lab) == 0          # the label's own minutes
    assert rep.log_minutes(_log(origin + 180.0, 7, []), lab) == 1          # a v3s1 log: minute 2 left out
    assert rep.log_minutes(_log(origin + 180.0, 7, []), v2) == 0           # V2: unchanged
    for t0, n, res in ((origin + 240.0, 6, lab),                           # two minutes short
                       (origin + 240.0, 6, v2),                            # a V2 label's minute 3: never dropped
                       (origin + 180.0, 6, lab),                           # the end differs
                       (origin + 150.0, 7, lab)):                          # off the label's grid
        with pytest.raises(ValueError, match="scored minutes"):
            rep.log_minutes(_log(t0, n, []), res)
    ec = np.ones((2, 4, 3))
    ec[0, :, 0] = [3.0, 2.5, 1.0, 4.0]                                     # zone 0, minute 0: idle 3, best 1
    ec[1, 0, 1] = 9.0                                                      # minute 1: not counted below
    assert rep.idle_regret(ec[:, :, :1]) == pytest.approx(2.0) and rep.idle_regret(ec[:, :, :0]) == 0.0


@pytest.fixture(scope="module")
def season_v3(tmp_path_factory, season, rep):
    """The toy season with a V3-like label: each oracle's tables start a minute earlier, at minute 2, with the copy
    of its costliest-to-ignore minute there (so that minute carries regret), and play rerun on them."""
    sd = tmp_path_factory.mktemp("v3score") / "season"
    shutil.copytree(season["dir"], sd, ignore=shutil.ignore_patterns("rows", "models"))
    zones = D.load_zones(sd / "root")
    w = O.Weights.from_zones(zones, [z["zone_id"] for z in zones])
    r2 = {}
    for m in season["man"]["episodes"]:
        path = sd / m["oracle"]["path"]
        res = O.read_result(path)
        assert res.t_grid[0] - res.origin == pytest.approx(180.0)          # the toy's V2 labels start at minute 3
        ec = res.ec(w)
        k = int(np.argmax((ec[:, 0, :] - ec.min(axis=1)).sum(axis=0)))
        tb = {key: np.concatenate([v[..., k:k + 1], v], axis=-1) for key, v in res.tables.items()}
        new = O.OracleResult(tables=tb, t_grid=np.r_[res.t_grid[0] - 60.0, res.t_grid], origin=res.origin,
                             horizon=res.horizon, zone_ids=res.zone_ids, meta=res.meta)
        O.write_result(path, new)
        r2[m["episode_id"]] = rep.idle_regret(new.ec(w)[:, :, :1])
    rep.play(sd, ("R0", "R3", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    return {"dir": sd, "r2": r2, "w": w, "zones": zones}


def test_score_logs_on_a_v3_label_leaves_out_minute_2_for_model_and_references(season, season_v3, runs, rep):
    sd = season_v3["dir"]
    assert max(season_v3["r2"].values()) > 0.0                              # the dropped minute carries regret
    outs = {o["tag"]: o for o in rep.score_logs(sd, runs["out"])}
    v2 = {o["tag"]: o for o in rep.score_logs(season["dir"], runs["out"])}
    for tag in ("idle", "warn"):
        assert any("minute 2 is left out" in x for x in outs[tag]["warnings"])
        assert not any("minute 2" in x for x in v2[tag]["warnings"])
        for e, e2 in zip(outs[tag]["episodes"], v2[tag]["episodes"], strict=True):
            row = json.loads((sd / "rows" / f"{e['episode_id']}.json").read_text())
            r2 = season_v3["r2"][e["episode_id"]]
            assert e["minutes_cut"] == 1 and e["R_idle_cut"] == pytest.approx(r2) and e2["minutes_cut"] == 0
            # the minutes after minute 2 are the V2 label's: the model's regret and realised cost are unchanged
            assert e["R"] == pytest.approx(e2["R"]) and e["C"] == pytest.approx(e2["C"])
            # play scored each reference over minute 2 too, at level 0; score-logs takes that minute off
            for p in ("R0", "R3", "bayes"):
                assert row["policies"][p]["R"] - e["refs"][p]["R"] == pytest.approx(r2)
                assert e["refs"][p]["R"] == pytest.approx(e2["refs"][p]["R"])
                assert e["refs"][p]["C"] == pytest.approx(e2["refs"][p]["C"])
            if tag == "idle":
                assert e["R"] == pytest.approx(e["refs"]["R0"]["R"])          # idle is still R0, minute for minute


def test_pick_first_n_and_by_stratum(season, rep):
    sd = season["dir"]
    eps = sorted(season["man"]["episodes"], key=lambda r: r["index"])
    assert rep.pick(sd, 1) == [eps[0]["episode_id"]]
    assert rep.pick(sd, 5, start=1) == [e["episode_id"] for e in eps[1:]]
    strata = {e["episode_id"]: json.loads((sd / "rows" / f"{e['episode_id']}.json").read_text())["policies"]["R0"]
              ["stratum"] for e in eps}
    for s in ("threat", "advisory", "null"):
        assert rep.pick(sd, 5, [s]) == [e["episode_id"] for e in eps if strata[e["episode_id"]] == s]


def test_picked_ids_pass_to_the_runner_as_one_quoted_string(season, rep):
    run_mod = T.load_script("run_episode")
    ids = rep.pick(season["dir"], 5)
    root = str(season["dir"] / "root")
    cases = [([" ".join(ids)], ids), ([",".join(ids)], ids), (ids, ids),   # "$EV" in zsh, commas, split words
             ([f"{ids[0]} ", ids[0]], ids[:1])]                             # repeats are dropped
    for given, want in cases:
        a = run_mod.argparse.Namespace(data_root=root, events=given, split=None)
        assert run_mod.select_events(a) == want
