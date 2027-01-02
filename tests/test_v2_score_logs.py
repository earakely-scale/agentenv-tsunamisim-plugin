"""Scoring model runs on a V2 season (docs/v2/oracle.md, "Scoring model runs"): a log's regret against hand-made
expected costs, the pooled rho of a model beside the references, the V2 Tier-1 prompt, and the whole path on the
SYNTHETIC toy season: scripts/run_episode.py with a scripted fake model on the season's data root, then
v2_season_report.py score-logs and report. No network. What the agent sees in a V2 episode (p6-v2t1 and the
presentation layer) is tested in tests/test_v2_present.py."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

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


def _as_world(src: Path, dest: Path, tag: str, versions: list[dict]) -> Path:
    """A copy of a run's logs of one tag, each log's harness given ``versions[i]`` (world, prompt_version,
    present_version, desk_version, harness_version; None leaves the log's own value)."""
    (dest / "episodes").mkdir(parents=True)
    for p, v in zip(sorted((src / "episodes").glob(f"*.{tag}.json")), versions, strict=True):
        lg = json.loads(p.read_text())
        hz = lg["harness"]
        for k in ("world", "prompt_version"):
            if v.get(k) is not None:
                hz[k] = v[k]
        if v.get("harness_version") is not None:
            hz["version"] = v["harness_version"]
        if v.get("present_version") is not None:
            hz["present"]["version"] = v["present_version"]
        if v.get("desk_version") is not None:
            hz["present"]["desk"] = {"version": v["desk_version"], "wphase_runs": 0, "shift_s": 0}
        (dest / "episodes" / p.name).write_text(json.dumps(lg))
    return dest


def test_score_logs_on_a_v3s1_season_wants_one_exact_version_set(season, season_v3, runs, rep, tmp_path):
    """A v3s1 season's logs must carry world v3s1, prompt p7-v3s1, presentation v3-present-3 and the current desk;
    then the label's minute 2 left out is a note, not a warning. Any other version, a V2 log on it, a round of mixed
    desk versions, and pilot logs of an older desk (desk-4, before the finished-window rule) are warnings, which a
    release build refuses; a v3s1 log on a v2t1 season is one too."""
    from tsunamisim_core.prompt import PROMPT_VERSIONS
    from tsunamisim_v3 import present as P3
    from tsunamisim_v3.seismic import desk as DK

    run_mod = T.load_script("run_episode")
    cur = {"world": "v3s1", "prompt_version": PROMPT_VERSIONS["v3s1"], "present_version": P3.PRESENT_VERSION,
           "desk_version": DK.DESK_VERSION, "harness_version": run_mod.HARNESS_VERSION}
    assert rep.world_expect("v3s1") == cur and DK.DESK_VERSION == "v3-desk-6" and rep.V3_RUNNER == "runner-4"
    sd = season_v3["dir"]

    def score(name, versions, world="v3s1", season_dir=sd):
        d = _as_world(runs["out"], tmp_path / name, "warn", versions)
        return rep.score_logs(season_dir, d, "warn", name, world=world)[0]

    ok = score("current", [cur] * N_EP)
    assert ok["warnings"] == [] and ok["world"] == "v3s1"
    assert any("minute 2 is left out" in n for n in ok["notes"])
    assert all(e["desk_version"] == DK.DESK_VERSION for e in ok["episodes"])
    old = score("pilot-desk4", [{**cur, "desk_version": "v3-desk-4"}] * N_EP)
    assert any("desk_version v3-desk-4" in w for w in old["warnings"])
    mixed = score("mixed", [cur] + [{**cur, "desk_version": "v3-desk-5"}] * (N_EP - 1))
    assert any("mixed desk versions" in w for w in mixed["warnings"])
    for name, bad in (("prompt", {"prompt_version": "p8-v3s1"}), ("present", {"present_version": "v3-present-2"}),
                      ("runner-2", {"harness_version": "runner-2"}), ("runner-3", {"harness_version": "runner-3"})):
        assert score(name, [{**cur, **bad}] * N_EP)["warnings"], name
    v2_log = score("v2-on-v3", [{}] * N_EP)                         # the run's own V2 logs on the v3s1 season
    assert any("not played with this season's v3s1" in w for w in v2_log["warnings"])
    assert any("minute 2 is left out" in w for w in v2_log["warnings"]) and not v2_log["notes"]
    v3_on_v2 = score("v3-on-v2", [cur] * N_EP, world="v2t1", season_dir=season["dir"])
    assert any("harness.world != v2t1" in w for w in v3_on_v2["warnings"])


def test_score_logs_on_a_v3s1_season_wants_every_desk_answer_as_received(season_v3, runs, rep, tmp_path):
    """A v3s1 log keeps each seismic desk answer as the agent received it: short ones in the call row, long ones in
    the episode's side file. A desk call without it, a side file missing, or a text that does not match its sha256
    is a warning (a release refuses it)."""
    import gzip

    from tsunamisim_core import logs as L
    from tsunamisim_core.prompt import PROMPT_VERSIONS
    from tsunamisim_v3 import present as P3
    from tsunamisim_v3.seismic import desk as DK

    cur = rep.world_expect("v3s1")
    short, long = L.tool_text({"pick": None, "now_utc": "2027-01-01T00:00:00Z"}), L.tool_text({"samples": [7] * 3000})
    assert len(long) > L.SHOWN_INLINE_BYTES >= len(short)

    def round_(name, mode):
        d = _as_world(runs["out"], tmp_path / name, "warn", [cur] * N_EP)
        for p in sorted((d / "episodes").glob("*.json")):
            lg = json.loads(p.read_text())
            calls = lg["turns"][0]["calls"]
            calls += [{"name": "pick_p", "args": {}, "t_utc": lg["turns"][0]["t_utc"], "cost_s": 10.0,
                       "output": json.loads(short)},
                      {"name": "get_seismogram", "args": {}, "t_utc": lg["turns"][0]["t_utc"], "cost_s": 30.0,
                       "output": L.truncate(json.loads(long))}]
            shown = {0: short, 1: long}
            if mode != "no-shown":
                calls[-2]["shown"], calls[-1]["shown"] = L.shown_ref(short), L.shown_ref(long)
            side = L.shown_side(lg["event"]["event_id"], "warn", shown)
            if mode == "bad-text":
                side["texts"] = {k: v + " " for k, v in side["texts"].items()}
                L.shown_path(p).write_bytes(gzip.compress(json.dumps(side).encode(), mtime=0))
            elif mode != "no-side":
                L.shown_path(p).write_bytes(L.shown_bytes(side))
            p.write_text(json.dumps(lg))
        return rep.score_logs(season_v3["dir"], d, "warn", name, world="v3s1")[0]

    assert round_("full", "full")["warnings"] == []
    for mode in ("no-shown", "no-side"):
        w = round_(mode, mode)["warnings"]
        assert any("do not keep every seismic desk answer" in x for x in w), (mode, w)
    with pytest.raises(ValueError, match="differ from their sha256"):
        round_("bad-text", "bad-text")
    assert (PROMPT_VERSIONS["v3s1"], P3.PRESENT_VERSION, DK.DESK_VERSION) == (
        cur["prompt_version"], cur["present_version"], cur["desk_version"])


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


# ---------------------------------------------------------------- V3's main score on the season (v3-score-1)

def _selection(season, sets: dict[str, str], tmp_path, rep):
    """A task selection of the toy season (scripts/v3_select_tasks.py's file shape), written outside the root."""
    sel = {"selection_version": "v3-tasksel-1", "score_version": RG.SCORE_VERSION, "seed": 1,
           "tasks": {season["man"]["season"]["season"]: [{"episode_id": e, "set": s} for e, s in sets.items()]}}
    p = tmp_path / "hidden" / "selection.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sel))
    return rep.load_selection(p)


def test_play_rows_carry_the_main_score_over_the_sessions_minutes(season, season_v3):
    for sd, cut in ((season["dir"], 0), (season_v3["dir"], 1)):
        for m in season["man"]["episodes"]:
            row = json.loads((sd / "rows" / f"{m['episode_id']}.json").read_text())
            assert row["score_version"] == RG.SCORE_VERSION and row["minutes_cut"] == cut
            r2 = season_v3["r2"][m["episode_id"]] if cut else 0.0
            assert row["R_idle"] == pytest.approx(row["policies"]["R0"]["R"] - r2)
            for v in row["policies"].values():
                assert v["score"] == pytest.approx(RG.task_score(max(v["R"] - r2, 0.0), row["R_idle"])["score"])
            assert row["policies"]["R0"]["score"] == pytest.approx(max(0.0, 1.0 - row["R_idle"] / max(row["R_idle"], 1.0)))
            assert row["policies"]["bayes"]["score"] >= row["policies"]["R0"]["score"]


def test_score_logs_headline_pools_the_main_set_and_reports_quiet_tasks_apart(season, season_v3, runs, rep, tmp_path):
    eids = [m["episode_id"] for m in season["man"]["episodes"]]
    for sd in (season["dir"], season_v3["dir"]):
        plain = rep.score_logs(sd, runs["out"], tag="warn", label="warn-plain")[0]
        assert plain["score"]["main"]["n"] == N_EP and plain["score"]["quiet"]["n"] == 0 and plain["selection"] is None
        sel = _selection(season, {eids[0]: "main", eids[1]: "quiet"}, tmp_path, rep)
        out = rep.score_logs(sd, runs["out"], tag="warn", label="warn-sel", selection=sel)[0]
        e0, e1 = out["episodes"]
        assert (e0["set"], e1["set"]) == ("main", "quiet")
        for e in (e0, e1):
            assert e["score"] == pytest.approx(RG.task_score(e["R"], e["R_idle"])["score"])
            assert e["refs"]["R0"]["score"] == pytest.approx(RG.task_score(e["refs"]["R0"]["R"], e["R_idle"])["score"])
        main, quiet = out["score"]["main"], out["score"]["quiet"]
        assert main["n"] == 1 and main["mean"] == pytest.approx(e0["score"]) and main["refs"]["R0"] == e0["refs"]["R0"]["score"]
        assert quiet["n"] == 1 and quiet["mean"] == pytest.approx(e1["score"])
        assert out["selection"]["sha256"] == sel["sha256"] and out["score_logs_version"] == "v2-score-logs-8"
        assert main["mean_raw"] == pytest.approx(e0["score_raw"]) and main["n_below_0"] == int(e0["score_raw"] < 0)
        txt = rep.model_table(out)
        assert "main set, the headline" in txt and "quiet tasks, not in the headline" in txt
        assert "before the floor at 0" in txt and f"{main['n_below_0']} of 1 below 0" in txt
        assert f"{e0['score_raw']:.3f}" in txt
        # an idle agent scores what idle scores; its regret over the same minutes is R_idle
        idle = rep.score_logs(sd, runs["out"], tag="idle", label="idle-sel", selection=sel)[0]
        for e in idle["episodes"]:
            row = json.loads((sd / "rows" / f"{e['episode_id']}.json").read_text())
            assert e["R"] == pytest.approx(e["R_idle"]) and e["score"] == pytest.approx(row["policies"]["R0"]["score"])
        rpt = rep.report(sd, sel)
        assert rpt["score"]["main"]["n"] == 1 and rpt["score"]["quiet"]["n"] == 1
    bad = dict(sel, score_version="v3-score-0")
    with pytest.raises(SystemExit, match="score version"):
        rep.score_logs(season["dir"], runs["out"], tag="warn", selection=bad)


def test_the_env_reward_on_a_simulated_episode_is_the_main_score(season, season_v3, monkeypatch, tmp_path):
    """The AgentEnv grade of a simulated episode: reward = the main score against the episode's label over the
    session's minutes, the same as play's row for the same policy; it refuses without the label."""
    from agentenv_tsunamisim.grading import grade
    from tsunamisim_core import references as REF
    from tsunamisim_core.session import Session

    monkeypatch.delenv("TSUNAMISIM_LABELS", raising=False)
    for sd in (season["dir"], season_v3["dir"]):
        for m in season["man"]["episodes"]:
            row = json.loads((sd / "rows" / f"{m['episode_id']}.json").read_text())
            for p in ("R0", "R3"):
                s = Session(m["episode_id"], sd / "root", {"forecast_module": STUB_FORECAST})
                REF.run_policy(s, REF.make_policy(p))
                g = grade(s, sd / "oracle")
                assert g["reward_basis"] == "main_score"
                assert g["reward"] == pytest.approx(row["policies"][p]["score"], abs=1e-6)
                assert g["main_score"]["R_idle"] == pytest.approx(row["R_idle"])
                assert g["main_score"]["minutes_cut"] == row["minutes_cut"]
                assert g["C"] == pytest.approx(row["policies"][p]["C"]) and "C_max" in g      # secondary fields stay
    with pytest.raises(ValueError, match="TSUNAMISIM_LABELS"):
        grade(s)
    with pytest.raises(ValueError, match="no label"):
        grade(s, tmp_path)
    monkeypatch.setenv("TSUNAMISIM_LABELS", str(season["dir"] / "oracle"))
    assert grade(s)["reward_basis"] == "main_score"


def _labels_from(res: O.OracleResult, factors) -> list[O.OracleResult]:
    """Stand-in labels of one task: its label's tables scaled by each factor (kept in [0, 1]), everything else kept."""
    out = []
    for j, f in enumerate(factors):
        tb = {k: (np.clip(v.astype(np.float64) * f, 0.0, 1.0).astype(np.float32) if k in O.TABLE_KEYS else v)
              for k, v in res.tables.items()}
        out.append(O.OracleResult(tables=tb, t_grid=res.t_grid, origin=res.origin, horizon=res.horizon,
                                  zone_ids=res.zone_ids, meta={**res.meta, "seed": 1000 + j}))
    return out


def test_an_eval_key_is_the_label_score_logs_play_and_the_grader_read(season, season_v3, rep, tmp_path):
    """A task with an eval key (evalkey/<id>.npz, the mean of its labels) is scored on the key everywhere: score-logs'
    oracle_path, play's row (which records the key's label version), and the env's grade from a labels directory
    holding the key. The selection's own reading (evalkey=False) stays on label A. A file there that is not a key is
    refused, never passed over."""
    from agentenv_tsunamisim.grading import grade
    from tsunamisim_core import references as REF
    from tsunamisim_core.logs import episode_log
    from tsunamisim_core.session import Session
    from tsunamisim_v2 import evalkey as EK

    sd = tmp_path / "season"
    shutil.copytree(season_v3["dir"], sd)
    settings = {"forecast_module": STUB_FORECAST}
    mrow = rep.load_manifest(sd)["episodes"][0]
    eid = mrow["episode_id"]
    a_path = rep.oracle_path(sd, mrow)
    res = O.read_result(a_path)
    key = EK.average(_labels_from(res, np.linspace(1.0, 1.6, EK.N_LABELS)))
    (sd / EK.DIR).mkdir()
    O.write_result(EK.key_path(sd, eid), key)
    assert rep.oracle_path(sd, mrow) == EK.key_path(sd, eid)
    assert rep.oracle_path(sd, mrow, evalkey=False) == a_path
    row = rep.play_episode(sd, mrow, ("R0", "R3", "bayes"), settings)
    old = json.loads((sd / "rows" / f"{eid}.json").read_text())
    ec = O.read_result(EK.key_path(sd, eid)).ec(season_v3["w"])
    k = rep.session_cut(sd / "root", eid, key, settings)
    assert k == old["minutes_cut"] == 1
    assert row["label_version"] == "evalkey-1" and "label_version" not in old
    assert row["R_idle"] == pytest.approx(rep.idle_regret(ec[:, :, k:])) and abs(row["R_idle"] - old["R_idle"]) > 1e-3
    assert row["policies"]["bayes"]["score"] == pytest.approx(1.0)             # the Bayes policy reads the key too
    s = Session(eid, sd / "root", settings)
    REF.run_policy(s, REF.make_policy("R3"))
    g = grade(s, sd / EK.DIR)
    assert g["reward"] == pytest.approx(row["policies"]["R3"]["score"], abs=1e-6)
    assert g["main_score"]["R_idle"] == pytest.approx(row["R_idle"]) and g["main_score"]["minutes_cut"] == 1
    sl = rep.score_log(sd, mrow, episode_log(s, "R3", "v2-season", score=True))
    assert sl["R_idle"] == pytest.approx(row["R_idle"]) and sl["score"] == pytest.approx(row["policies"]["R3"]["score"])
    O.write_result(EK.key_path(sd, eid), res)
    with pytest.raises(ValueError, match="not a complete evalkey-1 key"):
        rep.oracle_path(sd, mrow)


def test_the_eval_key_script_averages_plays_and_checks_a_season(season, season_v3, rep, tmp_path, monkeypatch):
    """scripts/v3_eval_key.py on stand-in labels (the label's tables scaled; halves equal by construction): average
    writes each pick's key once, rows plays it, and check finds no fault: score-logs and the grader read the key and
    agree with the check's numbers. The summary carries no episode id."""
    from tsunamisim_core import session as SS
    from tsunamisim_v2 import evalkey as EK

    monkeypatch.setitem(SS.DEFAULTS, "forecast_module", STUB_FORECAST)
    ekey = T.load_script("v3_eval_key")
    sd = tmp_path / "season"
    shutil.copytree(season_v3["dir"], sd)
    man = rep.load_manifest(sd)
    name = man["season"]["season"]
    eps = man["episodes"][:2]
    picks = tmp_path / "picks.json"
    picks.write_text(json.dumps({"seasons": {name: {"main": [{"episode_id": eps[0]["episode_id"],
                                                              "index": eps[0]["index"]}],
                                                     "quiet": [{"episode_id": eps[1]["episode_id"],
                                                                "index": eps[1]["index"]}]}}}))
    runs = tmp_path / "runs"
    for m in eps:
        res = O.read_result(rep.oracle_path(sd, m))
        for j, lab in enumerate(_labels_from(res, [1.0, 1.2, 1.4, 1.6] * 2)):
            p = ekey.member_path(runs, m["episode_id"], j)
            p.parent.mkdir(parents=True)
            O.write_result(p, lab)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["v3_eval_key.py", *args])
        return ekey.main()

    common = ["--season", str(sd), "--picks", str(picks)]
    assert run("average", *common, "--runs", str(runs)) == 0
    assert all(EK.read_key(sd, m["episode_id"]) for m in eps)
    with pytest.raises(SystemExit, match="written once"):
        run("average", *common, "--runs", str(runs))
    assert run("rows", *common, "--out", str(tmp_path / "rows")) == 0
    rows = {m["episode_id"]: json.loads((tmp_path / "rows" / f"{m['episode_id']}.json").read_text()) for m in eps}
    assert all(r["label_version"] == "evalkey-1" for r in rows.values())
    hid, summ = tmp_path / "check.json", tmp_path / "summary.json"
    assert run("check", *common, "--runs", str(runs), "--out", str(hid), "--summary", str(summ)) == 0
    h, s = json.loads(hid.read_text()), json.loads(summ.read_text())
    assert h["n"] == 2 and h["n_fault"] == 0 and [p["set"] for p in h["picks"]] == ["main", "quiet"]
    for p in h["picks"]:
        assert p["faults"] == [] and p["r_idle"]["gap"] == 0.0 and p["cross"]["pass"]
        assert all(v["diff"] == 0.0 and v["pass"] for v in p["policies"].values())
        assert p["r_idle"]["key"] == pytest.approx(rows[p["episode_id"]]["R_idle"])
        assert p["readers"]["grader"] == pytest.approx(p["readers"]["R3_score"], abs=1e-9)
    assert not any(m["episode_id"] in summ.read_text() for m in eps) and "index" not in s["picks"][0]


def test_no_selection_flag_reaches_what_the_agent_sees_or_the_task_files(season, rep, tmp_path):
    """Quiet tasks are in the training mix and flagged only in the hidden selection and the scoring files: the task
    of a quiet episode is byte for byte the task without any selection, and the season's root is untouched."""
    from agentenv_tsunamisim import desk_tasks

    root = season["dir"] / "root"
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    eids = [m["episode_id"] for m in season["man"]["episodes"]]
    sel = _selection(season, {eids[0]: "main", eids[1]: "quiet"}, tmp_path, rep)
    ids = T.load_script("v3_select_tasks").training_ids(sel, season["man"]["season"]["season"])
    assert ids == eids
    settings = {"forecast_module": STUB_FORECAST}
    desk_tasks.generate(tmp_path / "mix", events=ids, data_root=str(root), settings=settings)
    desk_tasks.generate(tmp_path / "alone", events=[eids[1]], data_root=str(root), settings=settings)
    for e in eids[1:]:
        assert (tmp_path / "mix" / "tasks" / f"{e}.json").read_bytes() == \
            (tmp_path / "alone" / "tasks" / f"{e}.json").read_bytes()
    for p in (tmp_path / "mix").rglob("*"):
        if p.is_file() and "artifacts" not in p.parts:      # the verifier's own code names the score's terms
            txt = p.read_text(errors="replace").lower()
            for word in ("quiet", "selection", "selected", "r_idle", "main set", "tasksel", "v3-score", "dropped"):
                assert word not in txt, (p.name, word)
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_the_selection_script_on_a_season_selects_on_its_labels_r_idle_only(season, rep, tmp_path, monkeypatch):
    """scripts/v3_select_tasks.py on the toy season: each task's R_idle is play's (over the session's minutes), the
    sets follow the cutoff, the task lists carry main and quiet ids only (no flag), an episode without a label is left
    out and counted, and on a season with the seismic desk a label without the seismic term is refused."""
    import sys

    sel_mod = T.load_script("v3_select_tasks")
    sd = tmp_path / "season"
    shutil.copytree(season["dir"], sd, ignore=shutil.ignore_patterns("models"))
    man = json.loads((sd / "manifest.json").read_text())
    rows = {json.loads(p.read_text())["episode_id"]: json.loads(p.read_text()) for p in (sd / "rows").glob("*.json")}
    gone = man["episodes"][1]["episode_id"]
    man["episodes"][1]["oracle"] = None                                  # built without a label, never labelled
    (sd / "manifest.json").write_text(json.dumps(man))

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["v3_select_tasks.py", "--seasons", str(sd), "--seed", "7",
                                          "--out", str(tmp_path / "hidden" / "sel.json"), *extra])
        (tmp_path / "hidden").mkdir(exist_ok=True)
        assert sel_mod.main() == 0
        return json.loads((tmp_path / "hidden" / "sel.json").read_text())

    out = run("--tasks-out", str(tmp_path / "lists"))
    name = man["season"]["season"]
    tasks = out["tasks"][name]
    assert [t["episode_id"] for t in tasks] == [m["episode_id"] for m in man["episodes"] if m["episode_id"] != gone]
    assert out["seasons"][0]["n_unlabelled"] == 1 and out["seasons"][0]["n_labelled"] == len(tasks)
    for t in tasks:
        assert t["R_idle"] == pytest.approx(rows[t["episode_id"]]["R_idle"], rel=1e-12, abs=1e-12)
        assert (t["set"] == "main") == RG.in_main_set(t["R_idle"])
    listed = (tmp_path / "lists" / f"{name}.txt").read_text().split()
    assert listed == [t["episode_id"] for t in tasks if t["set"] in ("main", "quiet")]
    # a seismic season whose labels have no seismic term: refused, not used
    man["season"]["seismic"] = {"world": "toy"}
    (sd / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(SystemExit, match="not a final joined label"):
        run()


def test_the_near_zone_baseline_is_r1_in_the_near_zones_and_scores_like_a_reference(season_v3, rep, tmp_path):
    """scripts/v3_near_baseline.py: level 3 from R1's first counted minute in the zones whose true first arrival is
    within 3 h, 0 elsewhere. Its levels on every zone are R1's: their score equals R1's play row (the self-check). The
    summary carries counts and statistics, no episode id."""
    NB = T.load_script("v3_near_baseline")
    sd = tmp_path / "season"
    shutil.copytree(season_v3["dir"], sd)
    settings = {"forecast_module": STUB_FORECAST}
    mrows = rep.load_manifest(sd)["episodes"]
    for m in mrows:                                           # R1's row beside the others, as the release's play has
        row = json.loads((sd / "rows" / f"{m['episode_id']}.json").read_text())
        row["policies"]["R1"] = rep.play_episode(sd, m, ("R1",), settings)["policies"]["R1"]
        (sd / "rows" / f"{m['episode_id']}.json").write_text(json.dumps(row))
    m = mrows[0]
    res = O.read_result(rep.oracle_path(sd, m))
    k = rep.session_cut(sd / "root", m["episode_id"], res, settings)
    truth = D.load_truth(sd / "root", m["episode_id"])
    lv, n_near = NB.near_levels(res, res.zone_ids, truth, k)
    tz = np.asarray(scoring.truth_arrays(res.zone_ids, truth, res.horizon)["tz"])
    near = np.isfinite(tz) & (tz - res.origin < NB.NEAR_S)
    assert n_near == int(near.sum()) and (lv[near, k + 1:] == 3).all() and not lv[:, :k + 1].any()
    assert not lv[~near].any() and 0 < n_near < len(res.zone_ids), n_near     # some zones near, some not
    one = NB.score_task(sd, m)
    assert one["self_R1"] <= 1e-9 and 0.0 <= one["score"] <= 1.0
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([[sd.name, x["episode_id"], "main"] for x in mrows]))
    out = tmp_path / "near.json"
    assert NB.main(["--seasons", str(sd), "--tasks", str(tasks), "--out", str(out)]) == 0
    summ = json.loads(out.read_text())
    assert summ["version"] == "near3-1" and summ["n_tasks"] == len(mrows) and summ["self_check"]["ok"]
    main = summ["seasons"][sd.name]["main"]
    assert main["N3"]["n"] == len(mrows) and summ["seasons"][sd.name]["quiet"]["N3"] == {"n": 0}
    assert main["R1"]["n"] == len(mrows) and main["R2"] == {"n": 0}                  # the toy rows have no R2
    rows = [json.loads((sd / "rows" / f"{x['episode_id']}.json").read_text()) for x in mrows]
    assert main["R3"]["mean"] == pytest.approx(np.mean([r["policies"]["R3"]["score"] for r in rows]))
    assert not any(x["episode_id"] in out.read_text() for x in mrows)
