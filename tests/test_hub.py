"""The Hugging Face Space and dataset builders (scripts/hub_space.py, scripts/hub_dataset.py) on the SYNTHETIC fixture.
Nothing here touches the network or the real data; the model run below is a SYNTHETIC copy of a reference log."""

from __future__ import annotations

import copy
import gzip
import json
import re
import sys

import numpy as np
import pytest
from fixtures.common import EID, FIXTURE_ROOT, REPO, session

sys.path.insert(0, str(REPO / "scripts"))

import hub_dataset as HD
import hub_seasons as HSN
import hub_space as HS

from tsunamisim_core.logs import episode_log, public_log_bytes, result_row, write_log
from tsunamisim_core.references import make_policy, run_policy
from tsunamisim_core.scoring import skill

POLICIES = ("R0", "R1", "R3", "R5", "clairvoyant")
NEEDLE = "/srv/build/runs/hub-needle/coops.json"   # a path in an internal error's exception text


@pytest.fixture(scope="module")
def run_dirs(tmp_path_factory):
    """Two run folders on the fixture: the references, and a SYNTHETIC 'model' run (R3's log relabelled)."""
    base = tmp_path_factory.mktemp("runs")
    refs, model = base / "refs", base / "model-synthetic"
    for name in POLICIES:
        s = session()
        run_policy(s, make_policy(name))
        log = episode_log(s, name, name)
        write_log(log, refs / "episodes" / f"{EID}.{name}.json")
        with (refs / "results.jsonl").open("a") as f:
            f.write(json.dumps({**result_row(log), "log": f"episodes/{EID}.{name}.json"}) + "\n")
        if name == "R3":
            m = copy.deepcopy(log)
            m.update(policy="model", model="synthetic/gpt-0.1-test", tag="gpt-0.1-test", reasoning_effort="high")
            m["turns"][0]["agent"] = {"text": ["SYNTHETIC note: watching the DART."]}
            # one call failed unexpectedly: the run's own log keeps the exception, which names a local path
            next(c for t in m["turns"] for c in t.get("calls") or [])["internal_error"] = f"OSError: cannot open {NEEDLE}"
            write_log(m, model / "episodes" / f"{EID}.gpt-0.1-test.json")
            with (model / "results.jsonl").open("a") as f:
                row = {**result_row(m), "log": f"episodes/{EID}.gpt-0.1-test.json",
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1, "calls": 2}}
                f.write(json.dumps(row) + "\n")
                f.write(json.dumps(row) + "\n")  # a duplicate row: must be dropped
    return [refs, model]


@pytest.fixture(scope="module")
def space(run_dirs, tmp_path_factory):
    out = tmp_path_factory.mktemp("space") / "hf-space"
    res = HS.build(run_dirs, out, data_root=FIXTURE_ROOT, isochrones=False, quiet=True)
    return out, res


RECALL_ROW = {"probe_version": "recall-1", "model": "synthetic/gpt-0.1-test", "tag": "gpt-0.1-test", "event_id": EID,
              "split": "dev", "origin_utc": "2099-01-01T00:00:00Z", "asked_zones": ["ZA", "ZB"], "error": None,
              "event_recognized": False,
              "height": {"n_asked": 2, "n_answered": 1, "share_answered": 0.5, "accuracy": 1.0, "baseline_bin": 1,
                         "baseline_accuracy": 0.0, "recall": 1.0},
              "ptwc_level": None,
              "per_zone": {"ZA": {"truth_bin": 2, "answer_m": 1.5, "answer_bin": 2, "ptwc_truth": None,
                                  "ptwc_answer": None},
                           "ZB": {"truth_bin": 1, "answer_m": None, "answer_bin": None, "ptwc_truth": None,
                                  "ptwc_answer": None}}}


@pytest.fixture(scope="module")
def dataset(run_dirs, tmp_path_factory):
    base = tmp_path_factory.mktemp("dataset")
    out = base / "hf-dataset"
    cutoffs = base / "cutoffs.json"
    cutoffs.write_text(json.dumps({"synthetic/gpt-0.1-test": {"cutoff": "2098-12", "source": "SYNTHETIC test"}}))
    recall = base / "recall"
    (recall / "gpt-0.1-test").mkdir(parents=True)
    (recall / "gpt-0.1-test" / "results.jsonl").write_text(json.dumps({**RECALL_ROW, "error": "APIError: HTTP 500"})
                                                           + "\n" + json.dumps(RECALL_ROW) + "\n")
    res = HD.build(run_dirs, out, data_root=FIXTURE_ROOT, gzip_mode="all", cutoffs_path=cutoffs, recall_dir=recall)
    return out, res


# ---------------------------------------------------------------- pieces

def test_truth_level_follows_d1():
    assert HS.truth_level(0.5, 0.9) == 1
    assert HS.truth_level(1.4, 0.9) == 1      # a big swing alone is not a warning: warnings are judged on Z
    assert HS.truth_level(0.2, 1.1) == 2      # the crest decides the warning even with a small H2
    assert HS.truth_level(3.5, 2.9) == 2
    assert HS.truth_level(2.0, 3.1) == 3
    assert HS.truth_level(0.29, 0.29) == 0
    assert HS.truth_level(None, None) == 0


def test_model_label():
    assert HS.model_label("openai/gpt-6.1-terra", "x") == "GPT-6.1 Terra"
    assert HS.model_label(None, "claude-opus-5") == "Claude Opus 5"
    assert HS.model_label("anthropic/claude-opus-5-5", "x") == "Claude Opus 5.5"
    assert HS.player_name("R5", "R5") == "R5 PTWC's real products (reference)"
    assert HS.player_name("m", "model", "a/gpt-6.1-terra", "high") == "GPT-6.1 Terra (high)"
    assert HS.player_name("m", "model", "a/b", labels={"m": "Mine"}) == "Mine"


def test_binned_series_keeps_extremes():
    origin = 1000.0
    t = origin + 60.0 * np.arange(10)
    r = np.array([0.01, -0.5, 0.2, 0.3, np.nan, np.nan, 0.04, -0.05, 0.0, 0.1])
    out = HS.binned_series(t, r, origin, 600.0, 120.0)
    assert out == [-50, 30, None, -5, 10]


def test_contours_of_a_radial_field():
    xs = np.arange(0.0, 41.0)
    ys = np.arange(-20.0, 21.0)
    X, Y = np.meshgrid(xs, ys)
    f = np.hypot(X - 20.0, Y)
    lines = HS.contour_lines(f, xs, ys, 10.0)
    assert len(lines) == 1
    ln = lines[0]
    assert np.allclose(ln[0], ln[-1])                          # a closed ring
    assert np.allclose(np.hypot(ln[:, 0] - 20.0, ln[:, 1]), 10.0, atol=0.1)
    s = HS.simplify(ln, 0.5)
    assert 4 <= len(s) < len(ln) and np.allclose(s[0], ln[0])
    f2 = f.copy()
    f2[:, 20] = np.nan                                         # a wall of land: the ring breaks into two arcs
    assert len(HS.contour_lines(f2, xs, ys, 10.0)) == 2


def test_isochrone_set_window_and_levels():
    lats = np.arange(-60.0, 61.0, 1.0)
    lons = np.arange(-179.5, 180.0, 1.0)
    LON, LAT = np.meshgrid(lons, lats)
    field = np.hypot(np.mod(LON, 360.0) - 180.0, LAT) * 300.0   # 1 degree = 5 min, from (0 N, 180 E)
    iso = HS.isochrone_set(field, lats, lons, 3 * 3600.0)
    assert [i["t"] for i in iso] == [3600, 7200, 10800]
    for i in iso:
        pts = np.array([p for ln in i["lines"] for p in ln])
        assert pts[:, 0].min() >= 85.0 and pts[:, 0].max() <= 305.0   # 0-360 longitudes in the Pacific window
        r = np.hypot(pts[:, 0] - 180.0, pts[:, 1])
        assert np.allclose(r, i["t"] / 300.0, atol=0.5)


def test_summaries_of_tool_calls():
    o = 1_000_000.0
    t, d = HS.summarize_call("get_gauge", {"gauge_id": "ioc:x", "minutes": 60},
                             {"name": "X", "n": 3, "last_visible_utc": "1970-01-12T13:50:00Z",
                              "max_abs_residual_m": -0.31, "max_abs_residual_utc": "1970-01-12T13:48:00Z"}, o)
    assert t == "get_gauge(ioc:x, 60 min)" and "max |residual| -0.31 m" in d
    t, d = HS.summarize_call("forecast", {"use_dart": True}, {"error": "no earthquake solution"}, o)
    assert d.startswith("error:")
    pv = '{"now_utc":"x","source":{"lat":1,"lon":2,"mag":8.1,"mag_type":"Mww","release_utc":"y","source":"us"},' \
         '"used_dart":["21413"],"zones":[{"zone_id":"A","eta_utc":"z","median_m":0.4,"p03":0.6,"p1":0.2,"p3":0.0'
    t, d = HS.summarize_call("forecast", {}, {"_truncated": "[truncated]", "preview": pv}, o)
    assert "M8.1" in d and "A 0.40 m" in d and "1 DART" in d and "first 1 zones" in d


# ---------------------------------------------------------------- the Space

def test_space_files_and_index(space):
    out, res = space
    for f in ("index.html", "style.css", "app.js", "README.md", "data/index.json", "data/land.json"):
        assert (out / f).exists(), f
    idx = json.loads((out / "data" / "index.json").read_text())
    assert idx["default"] == {"event": EID, "player": "gpt-0.1-test"}   # the default event is absent: first event
    assert {r["tag"] for r in idx["runs"]} == set(POLICIES) | {"gpt-0.1-test"}
    assert idx["runs"][0]["kind"] == "model"                            # models first in the picker
    for r in idx["runs"]:
        assert (out / "data" / "replays" / r["file"]).exists()
    assert max(res["sizes"].values()) < HS.MAX_REPLAY_BYTES


def test_replay_content(space):
    out, _ = space
    rep = json.loads((out / "data" / "replays" / f"{EID}__R3.json").read_text())
    zones = {z["id"]: z for z in rep["zones"]}
    assert zones["ZA"]["truth"]["observed"] and zones["ZA"]["truth"]["level"] == 2      # Z 1.548 m
    assert zones["ZB"]["truth"]["level"] == 1                                           # H2 0.468 m
    assert not zones["ZC"]["truth"]["observed"] and "H2" not in zones["ZC"]["truth"]
    assert set(rep["series"]) == {"ZA", "ZB"}                                           # scored zones only
    s = rep["series"]["ZA"]
    assert s["dt"] == 120 and s["scale"] == 0.01 and len(s["resid"]) == int(np.ceil(rep["t_end"] / 120))
    peak = max(abs(v) for v in s["resid"] if v is not None) * s["scale"]
    assert peak == pytest.approx(max(zones["ZA"]["truth"]["Z"], zones["ZA"]["truth"]["H2"]), abs=0.6)
    assert rep["t_start"] == 0 and rep["t_page"] == 180
    kinds = {e["kind"] for e in rep["log"]}
    assert {"wake", "tool", "product"} <= kinds
    ts = [e["t"] for e in rep["log"]]
    assert ts == sorted(ts)
    assert {r["tag"] for r in rep["compare"]} == set(POLICIES) | {"gpt-0.1-test"}
    assert rep["score"]["C"] == pytest.approx(next(r["C"] for r in rep["compare"] if r["tag"] == "R3"))
    model = json.loads((out / "data" / "replays" / f"{EID}__gpt-0.1-test.json").read_text())
    assert model["player"]["kind"] == "model" and model["player"]["name"] == "GPT-0.1 Test (high)"
    assert any(e["kind"] == "text" and "SYNTHETIC" in e["detail"] for e in model["log"])


def test_space_readme_and_viewer(space):
    out, _ = space
    readme = (out / "README.md").read_text()
    front = readme.split("---")[1]
    assert "sdk: static" in front and "title: TsunamiSimEnv" in front and "license:" in front
    assert "colorFrom:" in front and "colorTo:" in front and "emoji:" in front
    sd = re.search(r"short_description: (.*)", front).group(1)
    assert len(sd) <= 60
    for f in ("README.md", "index.html"):
        assert not re.search(r"\bV1\b|\bv1\b", (out / f).read_text()), f   # no talk of versions
        txt = (out / f).read_text().lower()
        assert "provisional" not in txt and "deaths-equivalent" in txt and "decision d2" in txt, f
    app = (out / "app.js").read_text()
    assert "LV[lv] + '55'" in app and "LV[lv] + '33'" not in app


# ---------------------------------------------------------------- the dataset

def test_dataset_tasks_carry_no_truth(dataset):
    out, _ = dataset
    t = json.loads((out / "tasks" / f"{EID}.json").read_text())
    assert t["task_id"] == f"tsunamisim-v1/{EID}" and t["origin_utc"] == "2099-01-01T00:00:00Z"
    assert not HD.truth_leaks(t)
    txt = json.dumps({k: v for k, v in t.items() if k != "tools"})
    for bad in ('"H2"', '"T_z"', '"T_end"', '"mw_final"', '"observed"'):
        assert bad not in txt
    assert HD.truth_leaks({**t, "mw_final": 9.0}) == ["task.mw_final"]
    assert len(t["zones"]) == 3 and len(t["tools"]) == 12 and t["page_message"].startswith("EXERCISE")


def test_dataset_leaderboard_and_results(dataset, run_dirs):
    out, res = dataset
    assert res["stats"]["duplicates_dropped"] == 1 and not res["stats"]["score_mismatches"]
    lb = json.loads((out / "leaderboard.json").read_text())["rows"]
    rows = [json.loads(ln) for ln in (out / "results" / "dev.jsonl").read_text().splitlines()]
    assert len(rows) == len(POLICIES) + 1
    assert all(list(r) == list(HD.RESULT_COLUMNS) for r in rows)
    r3 = next(r for r in rows if r["player"] == "R3")
    expect = skill([{"C": r3["C"], "C_idle": r3["C_idle"], "stratum": r3["stratum"]}])["overall"]["S"]
    assert next(x for x in lb if x["player"] == "R3")["S"] == expect
    clair = next(x for x in lb if x["player"] == "clairvoyant")
    assert clair["S"] == 1.0 and lb[0]["player"] == "clairvoyant"
    m = next(r for r in rows if r["player"] == "gpt-0.1-test")
    assert m["kind"] == "model" and m["prompt_tokens"] == 10 and m["reasoning_effort"] == "high"
    log = json.loads(gzip.decompress((out / m["log"]).read_bytes()))
    assert log["tag"] == "gpt-0.1-test"
    csv_head = (out / "leaderboard.csv").read_text().splitlines()[0].split(",")
    assert csv_head == list(HD.LB_COLUMNS)


def test_dataset_card(dataset):
    out, _ = dataset
    card = (out / "README.md").read_text()
    front = card.split("---")[1]
    assert "license: cc-by-nc-4.0" in front and "pretty_name:" in front
    for tag in ("tsunami", "agents", "reinforcement-learning", "agentenv", "earth-science"):
        assert f"- {tag}\n" in front
    assert "config_name: leaderboard" in front and "path: leaderboard.csv" in front
    assert "path: results/dev.jsonl" in front and "results/eval.jsonl" not in front   # only splits that exist
    assert "<!--" not in card                                                         # every block filled
    for must in ("EXERCISE", "not for operational use", "NOAA", "IOC", "USGS", "NDBC", "CC BY-NC 4.0",
                 "Apache-2.0", "ETOPO 2022", "JMA", "latenc", "at-bulletin", "near-null", "doi:10.25921/fd45-gt74", "Adopted weights",
                 "deaths-equivalent", "outside review is welcome", "FA ratio p05", "β = 0.8", "no internet",
                 "Recall probe", "1000 tool calls"):
        assert must.lower() in card.lower(), must
    assert "400 tool calls per episode" not in card
    assert "provisional" not in card.lower() and "α" not in card


def test_dataset_weights_sensitivity_cutoff_and_recall(dataset):
    out, _ = dataset
    lb = json.loads((out / "leaderboard.json").read_text())
    w = lb["weights"]
    assert lb["units"] == "de" and w["decision"] == "D2" and w["status"] == "adopted" and "**" not in w["note"]
    assert "outside review is welcome" in w["note"].lower() and "provisional" not in json.dumps(lb).lower()
    assert lb["slices"] == ["eval", "recent", "dev", "showcase"] and lb["recent_from"] == "2025-01-01"
    ws = lb["weight_sensitivity"]
    keys = [v["key"] for v in ws["variants"]]
    assert keys == ["fa_p05", "fa_p95", "precaution_3", "beta_0.3", "beta_0.8"] and ws["max_abs_dC"] < 1e-8
    mc = json.loads(HD.D2_JSON.read_text())["monte_carlo"]["A2/M2 factor"]
    assert [v["fa_factor"] for v in ws["variants"][:2]] == [mc["p05"], mc["p95"]]
    sens = {r["player"]: r for r in ws["rows"]}
    rows = {r["player"]: r for r in lb["rows"]}
    for player, r in sens.items():
        assert r["S"] == rows[player]["S"] and r["C_idle"] == pytest.approx(rows[player]["C_idle"], abs=1e-6)
    for k in keys:
        assert sens["R0"][f"S_{k}"] == 0.0 and sens["clairvoyant"][f"S_{k}"] == 1.0
    # always-max is all false alarm: its S falls as false alarms get dearer; a precaution multiplier on misses is the
    # same S as false-alarm costs / 3
    assert sens["R1"]["S_fa_p95"] < sens["R1"]["S"] < sens["R1"]["S_fa_p05"]
    assert sens["R1"]["S_precaution_3"] > sens["R1"]["S"]
    assert sens["R0"]["C_idle_precaution_3"] == pytest.approx(3 * sens["R0"]["C_idle"], abs=1e-6)
    assert sens["R0"]["C_idle_fa_p95"] == sens["R0"]["C_idle"]             # idle has no false alarms
    # beta moves only the miss term: idle still pays the full miss (both fixture zones arrive > 1 h after the page)
    assert sens["R0"]["C_idle_beta_0.3"] == pytest.approx(sens["R0"]["C_idle"], abs=1e-6)

    (cmp,) = lb["cutoff_comparison"]
    assert cmp["model"] == "synthetic/gpt-0.1-test" and cmp["after_from"] == "2099-01-01"
    before, after = cmp["sides"]["before"], cmp["sides"]["after"]
    assert before["n_events"] == 0 and before["too_few"] and after["events"] == [EID] and after["n_non_null"] == 1
    assert after["too_few"] and after["note"] == "only 1 non-null event: too few to compare skill"
    assert after["diff_vs_R3"]["S"] == 0.0                              # the model run is R3's log relabelled
    assert after["model"]["S"] == rows["gpt-0.1-test"]["S"]
    assert after["diff_vs_R5"]["S"] == round(after["model"]["S"] - after["R5"]["S"], 4)

    (rec,) = lb["recall_probe"]
    assert rec["tag"] == "gpt-0.1-test" and rec["n_events"] == 1 and rec["n_errors"] == 0   # the last row wins
    assert rec["height"]["recall"] == 1.0 and rec["after"]["n_events"] == 1 and rec["before"]["n_events"] == 0
    card = (out / "README.md").read_text()
    assert "only 1 non-null event: too few to compare skill" in card and "| synthetic" not in card.lower()
    assert "1.000 (0 ev) / 1.000 (1 ev)" not in card and "- (0 ev) / 1.000 (1 ev)" in card


def test_recent_slice_and_cutoff_helpers():
    base = {"name": "x", "kind": "reference", "model": None, "stratum": "threat", "miss": 1.0, "fa": 0.0,
            "fa_zone_hours": 0.0, "run": "r", "player": "R3"}
    rows = [{**base, "event_id": "old", "split": "eval", "C": 1.0, "C_idle": 4.0},
            {**base, "event_id": "new", "split": "eval", "C": 3.0, "C_idle": 4.0},
            {**base, "event_id": "dev1", "split": "dev", "C": 2.0, "C_idle": 4.0}]
    origins = {"old": "2024-12-31T23:59:00Z", "new": "2025-01-01T00:00:00Z", "dev1": "2026-01-01T00:00:00Z"}
    lb = {r["split"]: r for r in HD.leaderboard(rows, origins)}
    assert [r["split"] for r in HD.leaderboard(rows, origins)] == ["eval", "recent", "dev"]
    assert lb["eval"]["n_events"] == 2 and lb["eval"]["S"] == 0.5
    assert lb["recent"]["n_events"] == 1 and lb["recent"]["S"] == 0.25      # eval events from 2025-01-01 only
    assert "recent" not in {r["split"] for r in HD.leaderboard(rows)}       # no origins: no recent slice
    assert HD.cutoff_boundary("2026-06") == "2026-07-01" and HD.cutoff_boundary("2026-12") == "2027-01-01"
    reps = [{"event_id": "a", "C": 1.0, "C_idle": 4.0, "fa": 0.0}, {"event_id": "a", "C": 3.0, "C_idle": 4.0, "fa": 0.0},
            {"event_id": "n", "C": 0.5, "C_idle": 0.0, "fa": 0.5}, {"event_id": "n", "C": 1.5, "C_idle": 0.0, "fa": 1.5}]
    st = HD.side_stats(reps)
    # repeats averaged per event: a mean C 2 (S 0.5), the null event adds mean C 1 and mean FA 1: pooled 1 - 3 / 4
    assert st == {"n_events": 2, "n_runs": 4, "S": 0.25, "S_mean_non_null": 0.5, "fa_null": 1.0}


def test_cutoff_comparison_differences_are_on_shared_events():
    """A reference that lacks one of the model's events is compared on the shared events only, and the gap is listed."""
    def row(player, kind, model, eid, c):
        return {"player": player, "kind": kind, "model": model, "name": player, "event_id": eid, "split": "eval",
                "C": c, "C_idle": 4.0, "fa": 0.0, "stratum": "threat"}
    rows = [row("m", "model", "x/m", "e1", 1.0), row("m", "model", "x/m", "e2", 3.0),
            row("R5", "reference", None, "e1", 2.0),                               # R5 has no run on e2
            row("R3", "reference", None, "e1", 2.0), row("R3", "reference", None, "e2", 2.0)]
    origins = {"e1": "2026-08-01T00:00:00Z", "e2": "2026-09-01T00:00:00Z"}
    (cmp,) = HD.cutoff_comparison(rows, origins, {"x/m": {"cutoff": "2026-06", "source": "test"}})
    after = cmp["sides"]["after"]
    assert after["model"]["S"] == 0.5 and after["R5"]["n_events"] == 1 and after["R5_missing_events"] == ["e2"]
    assert after["diff_vs_R5"]["S"] == 0.25                     # e1 only: model 1 - 1/4 = 0.75, R5 1 - 2/4 = 0.5
    assert after["R3_missing_events"] == [] and after["diff_vs_R3"]["S"] == 0.0   # both events: 0.5 vs 0.5
    card = HD.contamination_md([cmp], [], {})
    assert "R5 has no run on e2, so the difference from R5 is taken on the shared events only" in card


def test_rescore_variants_are_exact(run_dirs):
    """The re-scored parts reproduce score_levels with scaled coefficients and another beta."""
    from tsunamisim_core import data as D
    from tsunamisim_core.logs import products_from_log
    from tsunamisim_core.products import level_matrix
    from tsunamisim_core.scoring import minute_grid, score_levels

    log = json.loads((run_dirs[0] / "episodes" / f"{EID}.R3.json").read_text())
    vs = HD.d2_variants()
    res = HD.rescore_log(log, FIXTURE_ROOT, vs)
    assert res["base"][0] == pytest.approx(log["score"]["C"], abs=1e-9)
    zones = D.load_zones(FIXTURE_ROOT)
    zids = [z["zone_id"] for z in zones]
    truth = D.load_truth(FIXTURE_ROOT, EID)
    t0, hz = D.iso_to_epoch(log["t_start_utc"]), D.iso_to_epoch(log["horizon_utc"])
    grid = minute_grid(t0, hz)
    lv = level_matrix(products_from_log(log), zids, grid)
    for v in vs:
        scaled = [{**z, "M_de": [v["miss_factor"] * x for x in z["M_de"]],
                   "A_de_per_hour": [v["fa_factor"] * x for x in z["A_de_per_hour"]]} for z in zones]
        c = score_levels(zids, truth, grid, lv, scaled, hz, beta=v["beta"])["C"]
        assert res[v["key"]][0] == pytest.approx(c, rel=1e-7, abs=1e-8), v["key"]


def test_a_logs_internal_error_reaches_no_published_file(run_dirs, space, dataset):
    assert HSN.scan_text(run_dirs[1], [NEEDLE]), "the run folder's own log holds the exception text"
    assert HSN.scan_text(space[0], [NEEDLE]) == []
    assert HSN.scan_text(dataset[0], [NEEDLE]) == []
    # the published log keeps the call itself, less the private key
    pub = [json.loads(gzip.decompress(p.read_bytes()))
           for p in (dataset[0] / "runs" / run_dirs[1].name / "episodes").glob("*.json.gz")]
    calls = [c for lg in pub for t in lg["turns"] for c in t.get("calls") or []]
    assert pub and calls and not any("internal_error" in c for c in calls)
    # a log without private keys is published byte for byte
    ref = (run_dirs[0] / "episodes" / f"{EID}.R3.json").read_bytes()
    assert public_log_bytes(ref) == ref
