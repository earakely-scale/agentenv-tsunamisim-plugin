"""The V2 publishing path (docs/hub.md, "V2") on the SYNTHETIC toy season: the dataset builder never publishes the
season seed or a private file, a published season unpacks into one the scorer reads (the scores reproduce), the Space
builder renders a simulated replay with the agent's view and the oracle, the release refusals, and the placeholder
list. No network; nothing is uploaded."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import pytest
from fixtures import v2_season_toy as T
from fixtures.common import STUB_FORECAST

from tsunamisim_core import data as D
from tsunamisim_core.logs import write_log

N_EP = 2
SEED = "987654321987"            # the toy season's seed (fixtures/v2_season_toy.season_config)
NEEDLE = "/srv/build/runs/hub-needle/coops.json"   # a path in an internal error's exception text
DEFERRED = {"include": False, "zone": "Tonga-Kermadec", "role": "held-out", "deferred": "its toy gate failed"}


@pytest.fixture(scope="module")
def mods():
    rep = T.load_script("v2_season_report")
    return {"rep": rep, "HSN": T.load_script("hub_seasons"), "HD2": T.load_script("hub_dataset_v2"),
            "HS2": T.load_script("hub_space_v2"), "HP": T.load_script("hub_placeholders")}


class FakeModel:
    """Every turn: warn the first three zones at the first turn (``warn``), then stand by."""

    def __init__(self, warn: dict | None = None):
        self.warn = warn or {}
        self.n = 0

    def call(self, method, path, payload=None, stats=None):
        self.n += 1
        first = sum(1 for m in payload["messages"] if m["role"] == "assistant") == 0
        calls = [("issue_product", {"levels": self.warn, "headline": "test"})] if first and self.warn else []
        calls.append(("stand_by", {}))
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{self.n}_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls)]}
        return ({"choices": [{"message": msg, "finish_reason": "tool_calls"}],
                 "usage": {"prompt_tokens": 1000, "completion_tokens": 20}}, {"x-litellm-response-cost": "0.01"})


@pytest.fixture(scope="module")
def season(tmp_path_factory, mods):
    rep = mods["rep"]
    tmp = tmp_path_factory.mktemp("hubv2")
    store, darts = T.make_store(tmp / "greens.npz")
    T.make_catalogue(store, tmp / "cat.npz")
    gen = T.load_script("v2_generate_season")
    cfg = T.season_config(gen, tmp, tmp / "cat.npz", store)
    gen.generate(cfg, 0, N_EP, 1, pool=T.ToyPool(darts))
    man = gen.merge(cfg.dir)
    rep.play(cfg.dir, ("R0", "R3", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    (cfg.dir / "report.json").write_text(json.dumps(rep.report(cfg.dir)))
    run_mod = T.load_script("run_episode")
    zones = D.load_zones(cfg.dir / "root")
    runs = tmp / "runs" / "pair"
    (runs / "episodes").mkdir(parents=True)
    for tag, client in (("idle", FakeModel()), ("warn", FakeModel({z["zone_id"]: 1 for z in zones[:3]}))):
        a = run_mod.argparse.Namespace(
            model=f"fake/{tag}", base_url="http://localhost:9/v1", reasoning_effort="high", temperature=None,
            max_completion_tokens=None, timeout=5.0, retries=0, no_echo=False, drop_unsupported_params=False,
            data_root=str(cfg.dir / "root"), forecast_module=STUB_FORECAST, max_turns=3, max_tool_calls=None,
            policy=None, ssm_param=None, aws_profile=None, aws_region=None, nudges=0, cache_control="auto",
            world="auto")
        driver = run_mod.ModelDriver(a, client=client)
        for m in man["episodes"]:
            run_mod.run_one(m["episode_id"], a, runs, tag, driver)
    # one call of one log failed unexpectedly: the run's own log keeps the exception, which names a local path
    lp = runs / "episodes" / f"{man['episodes'][0]['episode_id']}.warn.json"
    lg = json.loads(lp.read_text())
    call = next(c for t in lg["turns"] for c in t.get("calls") or [])
    call["internal_error"] = f"OSError: cannot open {NEEDLE}"
    write_log(lg, lp)
    return {"tmp": tmp, "dir": cfg.dir, "man": man, "runs": runs}


def config(mods, season, path, **over):
    """A build config for the toy season, written to ``path`` and read back with load_config."""
    cfg = {"dry_run": True,
           "seasons": [{"name": "toy", "zone": "Kuril-Kamchatka", "role": "train", "dir": str(season["dir"]),
                        "episodes": "available", "episodes_per_shard": 1,
                        "model_runs": [{"dir": str(season["runs"]), "tag": "idle", "label": "idle-x"},
                                       {"dir": str(season["runs"]), "tag": "warn", "label": "warn-x"}]}],
           "real_track": {"runs": []}, "space": {"real_track": False}}
    for k, v in over.items():
        if k in ("episodes", "model_runs", "note"):
            cfg["seasons"][0][k] = v
        elif k == "extra_seasons":
            cfg["seasons"] += v
        else:
            cfg[k] = v
    path.write_text(json.dumps(cfg))
    return mods["HSN"].load_config(path)


@pytest.fixture(scope="module")
def dataset(mods, season):
    out = season["tmp"] / "hf-dataset"
    cfg = config(mods, season, season["tmp"] / "dryrun.json", note="a toy note", extra_seasons=[DEFERRED])
    res = mods["HD2"].build(cfg, out, allow_placeholders=True, with_data=False, quiet=True)
    return {"out": out, "res": res}


@pytest.fixture(scope="module")
def space(mods, season):
    out = season["tmp"] / "hf-space"
    cfg = config(mods, season, season["tmp"] / "dryrun-space.json")
    res = mods["HS2"].build(cfg, out, isochrones=False, quiet=True)
    return {"out": out, "res": res}


# ---------------------------------------------------------------- the private season seed

def test_the_seed_needle_is_in_the_private_manifest(season):
    # the positive control for the scans below: the seed is written in the generator's private files
    assert SEED in (season["dir"] / "manifest.json").read_text()


def test_published_dataset_holds_no_seed_and_no_private_file(mods, season, dataset):
    HSN = mods["HSN"]
    out = dataset["out"]
    assert HSN.scan_text(season["dir"], [SEED]), "the scan must find the seed where it is"
    assert HSN.scan_text(out, [SEED]) == []
    assert HSN.file_names_private(out) == []
    assert not list(out.rglob("manifest.d")) and not list(out.rglob("season.json"))
    for p in out.rglob("manifest.json"):
        assert p.parent == out                   # only the dataset's own file list
    # every shard member is in the season's file list, with a licence
    sd = out / "seasons" / "toy"
    members = [json.loads(x) for x in gzip.decompress((sd / "files.jsonl.gz").read_bytes()).decode().splitlines()]
    assert members and all(m["licence"] and m["sha256"] and m["source"] for m in members)
    assert {m["shard"] for m in members} == {f"root/events-{k:05d}.tar.gz" for k in range(N_EP)} | {
        f"oracle/oracle-{k:05d}.tar" for k in range(N_EP)}


def test_a_logs_internal_error_reaches_no_published_file(mods, season, dataset, space):
    HSN = mods["HSN"]
    assert HSN.scan_text(season["runs"], [NEEDLE]), "the run folder's own log holds the exception text"
    assert HSN.scan_text(dataset["out"], [NEEDLE]) == []
    assert HSN.scan_text(space["out"], [NEEDLE]) == []
    # the published log keeps the call itself, less the private key
    pub = [json.loads(gzip.decompress(p.read_bytes())) for p in dataset["out"].rglob("*.warn.json.gz")]
    calls = [c for lg in pub for t in lg["turns"] for c in t.get("calls") or []]
    assert pub and calls and not any("internal_error" in c for c in calls)


def test_the_allow_list_refuses_private_paths(mods):
    HSN = mods["HSN"]
    for rel in ("manifest.json", "season.json", "manifest.d/00000.json", "x/manifest.d/y"):
        with pytest.raises((SystemExit, ValueError, AssertionError)):
            HSN.assert_public(rel)
    HSN.assert_public("root/events.json")


def test_shards_are_deterministic(mods, season, dataset, tmp_path, monkeypatch):
    # built again in one process: the fixture's build used parallel workers for the shards and the task pages
    monkeypatch.setenv("HUB_WORKERS", "1")
    out2 = tmp_path / "again"
    cfg = config(mods, season, tmp_path / "c.json")
    mods["HD2"].build(cfg, out2, allow_placeholders=True, with_data=False, quiet=True)
    sd = dataset["out"] / "seasons" / "toy"
    for p in [*sorted(sd.rglob("*.tar*")), sd / "files.jsonl.gz", sd / "tasks" / "task_common.json",
              sd / "tasks" / "pages.jsonl"]:
        q = out2 / p.relative_to(dataset["out"])
        assert p.read_bytes() == q.read_bytes(), p.name


def test_dataset_tasks_say_nothing_simulated(dataset):
    sd = dataset["out"] / "seasons" / "toy"
    common = json.loads((sd / "tasks" / "task_common.json").read_text())
    pages = [json.loads(x) for x in (sd / "tasks" / "pages.jsonl").read_text().splitlines()]
    assert len(pages) == N_EP
    # what the agent sees: the system prompt, the tools and each first page (episode_id is the file's own key)
    seen = common["system_prompt"] + json.dumps(common["tools"]) + "".join(p["page_message"] for p in pages)
    for w in ("simulat", "synthetic", "EXERCISE", "v2-toy", "Tier-1"):
        assert w not in seen
    assert common["prompt_version"] == "p6-v2t1" and len(common["tools"]) == 11


def test_dataset_card_and_leaderboard_are_labelled_dry_run(dataset):
    out = dataset["out"]
    card = (out / "README.md").read_text()
    assert "DRY RUN" in card and "{{" not in card.split("---", 2)[1]       # the YAML header holds no placeholder
    lb = json.loads((out / "leaderboard.json").read_text())
    assert lb["seasons"] == [{"name": "toy", "zone": "Kuril-Kamchatka", "role": "train", "label": "DRY RUN",
                              "note": "a toy note"}]
    # the excluded zone is listed with its reason, in the card's zones line and seasons table and in the leaderboard
    assert lb["deferred"] == [{"zone": "Tonga-Kermadec", "role": "held-out", "reason": "its toy gate failed"}]
    assert ("Train: Kuril-Kamchatka. Held out: none. Tonga-Kermadec (held out) is not in this release: its toy gate "
            "failed.") in card
    assert "| - | Tonga-Kermadec | held-out | not in this release |" in card and "a toy note |" in card
    assert not (out / "seasons" / "Tonga-Kermadec").exists() and len(dataset["res"]["seasons"]) == 1
    names = {r["name"] for r in lb["rows"] if r["track"] == "tier1"}
    assert {"idle-x", "warn-x"} <= names
    assert dataset["res"]["seasons"][0]["n"] == N_EP


# ---------------------------------------------------------------- the public view is enough to score

def test_unpack_and_score_logs_reproduce_the_published_score(mods, season, dataset, tmp_path):
    HSN, rep = mods["HSN"], mods["rep"]
    dest = HSN.unpack(dataset["out"], "toy", tmp_path / "toy")
    assert not (dest / "manifest.json").exists()
    man = rep.load_manifest(dest)                      # falls back to season_index.json
    assert sorted(e["episode_id"] for e in man["episodes"]) == sorted(e["episode_id"] for e in season["man"]["episodes"])
    assert SEED not in json.dumps(man)
    for label in ("idle-x", "warn-x"):
        src = dataset["out"] / "seasons" / "toy" / "models" / label
        run = tmp_path / "runs" / label
        (run / "episodes").mkdir(parents=True)
        for p in (src / "episodes").glob("*.json.gz"):
            (run / "episodes" / p.name[:-3]).write_bytes(gzip.decompress(p.read_bytes()))
        shutil.copy2(src / "results.jsonl", run / "results.jsonl")
        published = json.loads((src / "score.json").read_text())
        again = json.loads(json.dumps(rep.score_logs(dest, run, published["tag"], label)[0]))
        assert {k: v for k, v in again.items() if k != "run"} == {k: v for k, v in published.items()
                                                                  if k not in ("run",)}
        assert published["warnings"] == []


# ---------------------------------------------------------------- the Space

def test_space_renders_simulated_replays_with_the_agents_view(mods, space):
    from tsunamisim_v2 import regret as RG

    out = space["out"]
    idx = json.loads((out / "data" / "index.json").read_text())
    sim = [e for e in idx["events"] if e["track"] == "simulated"]
    assert len(sim) == N_EP and all(e["season"] == "toy" for e in sim)
    assert len(idx["runs"]) == 2 * N_EP and idx["default"]["event"] in {e["id"] for e in sim}
    for r in idx["runs"]:
        rp = json.loads((out / "data" / "replays" / r["file"]).read_text())
        assert rp["schema"] == "tsunamisim-replay/2" and rp["simulated"] is True and rp["track"] == "simulated"
        assert rp["season"]["label"] == "DRY RUN"
        av = rp["agent_view"]
        assert av["fidelity"]["differ"] == 0 and av["present_record_in_log"] and av["matches_log_present"] is True
        assert av["pages"] and all(q["name"] != "end_turn" for pg in av["pages"] for q in pg["requests"])
        assert rp["warnings"] == []
        assert rp["oracle"]["thresholds_m"] == [0.3, 1.0, 3.0]
        g = rp["regret"]
        if r["tag"] == "idle":
            assert g["R"] == pytest.approx(g["R_idle"])
        assert g["R"] >= 0.0
        ts = RG.task_score(g["R"], g["R_idle"])                          # from the rounded R and R_idle
        assert g["score"] == pytest.approx(ts["score"], abs=1e-3) and g["score_raw"] == pytest.approx(ts["score_raw"], abs=1e-3)
        assert g["score"] == max(0.0, min(1.0, g["score_raw"])) and g["score_version"] == RG.SCORE_VERSION
        assert (r["score"], r["score_raw"]) == (g["score"], g["score_raw"])
        cmp = {c["tag"]: c for c in rp["compare"]}
        assert set(cmp) == {"R0", "R3", "bayes", "idle", "warn"}
        assert cmp["idle"]["name"] == "idle-x" and rp["player"]["name"] in ("idle-x", "warn-x")
        assert cmp["idle"]["R"] == pytest.approx(cmp["R0"]["R"], abs=1e-3)     # never issuing is the idle policy
        assert cmp[r["tag"]]["score_raw"] == g["score_raw"]
        for c in cmp.values():
            assert c["score"] == pytest.approx(max(0.0, min(1.0, c["score_raw"])), abs=1e-4)
            assert c["miss"] + c["fa"] == pytest.approx(c["C"], abs=1e-3)
            assert c["S"] is None or str(c["S"]) != "-0.0"
    prompts = json.loads((out / "data" / "prompts.json").read_text())
    pr = prompts["toy"]
    assert pr["prompt_version"] == "p6-v2t1" and len(pr["tools"]) == 11
    assert "simulat" not in pr["system_prompt"].lower() and "EXERCISE" not in pr["system_prompt"]
    for f in ("index.html", "style.css", "app.js", "README.md", "data/land.json"):
        assert (out / f).exists()
    assert mods["HSN"].scan_text(out, [SEED]) == []


def test_log_issues_flag_an_old_prompt_and_a_missing_presentation(mods, season):
    HS2 = mods["HS2"]
    lg = json.loads(next((season["runs"] / "episodes").glob("*.idle.json")).read_text())
    assert HS2.log_issues(lg) == []
    old = json.loads(json.dumps(lg))
    old["harness"]["prompt_version"] = "p5-v2t1"
    old["harness"].pop("present")
    issues = HS2.log_issues(old)
    assert any("told the agent the event was simulated" in x for x in issues)
    assert any("no presentation" in x for x in issues)
    old["harness"]["world"] = "v1"
    assert any("world" in x for x in HS2.log_issues(old))


# ---------------------------------------------------------------- refusals and selection

def test_config_with_a_placeholder_is_refused_unless_a_draft(mods, season, tmp_path):
    HSN = mods["HSN"]
    p = tmp_path / "r.json"
    config(mods, season, p)
    cfg = json.loads(p.read_text())
    cfg["seasons"][0]["name"] = "{{SEASON_KURIL_KAMCHATKA}}"
    p.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="unfilled placeholders"):
        HSN.load_config(p)
    assert HSN.load_config(p, allow_placeholders=True)["placeholders_left"] == ["{{SEASON_KURIL_KAMCHATKA}}"]
    # the committed release config has its config placeholders filled (release checklist, step 2)
    assert HSN.load_config(HSN.ROOT / "hub" / "v2" / "release.json", allow_placeholders=True)["placeholders_left"] == []


def test_release_build_refuses_a_dry_run_season(mods, season, tmp_path):
    cfg = config(mods, season, tmp_path / "c.json", release=True, dry_run=False)
    with pytest.raises(SystemExit, match="dry run"):
        mods["HD2"].build(cfg, tmp_path / "out", with_data=False, quiet=True)


def _all_main_selection(season, path: Path) -> str:
    """A task selection of the toy season with every episode in the main set (scripts/v3_select_tasks.py's shape)."""
    from tsunamisim_v2 import regret as RG

    man = json.loads((Path(season["dir"]) / "manifest.json").read_text())
    path.write_text(json.dumps({"selection_version": "v3-tasksel-1", "score_version": RG.SCORE_VERSION, "seed": 1,
                                "tasks": {"toy": [{"episode_id": m["episode_id"], "set": "main"}
                                                  for m in man["episodes"]]}}))
    return str(path)


def test_release_build_refuses_model_runs_without_the_awareness_probe(mods, season, tmp_path, monkeypatch):
    HSN = mods["HD2"].HSN
    real = HSN.labelled_report
    # the toy season is a dry run by construction; label it a season so the build reaches the model runs
    monkeypatch.setattr(HSN, "labelled_report", lambda s, c: {**real(s, c), "dry_run": False, "label": "season"})
    cfg = config(mods, season, tmp_path / "c.json", release=True, dry_run=False)
    with pytest.raises(SystemExit, match="needs the task selection"):        # scored rows: a release needs it
        mods["HD2"].build(cfg, tmp_path / "out", with_data=False, quiet=True)
    cfg = config(mods, season, tmp_path / "c.json", release=True, dry_run=False,
                 selection=_all_main_selection(season, tmp_path / "sel.json"))
    with pytest.raises(SystemExit, match="without the awareness probe"):
        mods["HD2"].build(cfg, tmp_path / "out", with_data=False, quiet=True)


def test_an_excluded_zone_needs_its_reason_and_is_not_built(mods, season, tmp_path):
    HSN, HP = mods["HSN"], mods["HP"]
    p = tmp_path / "c.json"
    with_ph = {**DEFERRED, "name": "{{SEASON_TONGA_KERMADEC}}"}
    cfg = config(mods, season, p, extra_seasons=[with_ph])
    assert [s.name for s in cfg["seasons"]] == ["toy"] and cfg["placeholders_left"] == []
    assert cfg["deferred"] == [{"zone": "Tonga-Kermadec", "role": "held-out", "reason": "its toy gate failed"}]
    # an excluded season's placeholders do not count in the registry check either
    assert "SEASON_TONGA_KERMADEC" not in HP.active_text("c.json", p.read_text())
    assert "SEASON_TONGA_KERMADEC" in HP.active_text("c.md", p.read_text())
    for bad, msg in (({k: v for k, v in DEFERRED.items() if k != "deferred"}, "deferred reason"),
                     ({**DEFERRED, "deferred": " "}, "deferred reason"),
                     ({**DEFERRED, "role": "test"}, "deferred reason"),
                     ({**DEFERRED, "include": "no"}, "include must be true or false")):
        with pytest.raises(SystemExit, match=msg):
            config(mods, season, p, extra_seasons=[bad])
    assert HSN.load_config(HSN.ROOT / "hub" / "v2" / "release.json", allow_placeholders=True)["deferred"] == [
        {"zone": "Tonga-Kermadec", "role": "held-out", "reason": json.loads(
            (HSN.ROOT / "hub" / "v2" / "release.json").read_text())["seasons"][4]["deferred"]}]


def test_episode_selection_modes(mods, season, tmp_path):
    HSN = mods["HSN"]
    ids = sorted(e["episode_id"] for e in season["man"]["episodes"])
    one = tmp_path / "one"
    (one / "episodes").mkdir(parents=True)
    lg = min((season["runs"] / "episodes").glob("*.idle.json"))
    shutil.copy2(lg, one / "episodes" / lg.name)
    picked = lg.name.split(".")[0]

    def sel(episodes, runs):
        cfg = config(mods, season, tmp_path / "s.json", episodes=episodes,
                     model_runs=[{"dir": str(r), "tag": "idle"} for r in runs])
        return [r["episode_id"] for r in HSN.Season(cfg["seasons"][0]).select()]

    assert sorted(sel("available", [])) == ids
    assert sel("models", [one]) == [picked]
    assert sorted(sel("models", [season["runs"]])) == ids
    assert len(sel(1, [])) == 1
    with pytest.raises(SystemExit, match="no episode to publish"):
        sel("models", [])
    with pytest.raises(SystemExit, match="episodes must be"):
        sel("some", [])


# ---------------------------------------------------------------- placeholders

def test_placeholder_list_matches_the_release_files(mods):
    HP = mods["HP"]
    reg = HP.load_registry()
    assert HP.check(reg) == []
    assert set(HP.left(reg)) <= set(reg["placeholders"])


def test_fill_writes_values_and_refuses_bad_ones(mods, tmp_path):
    HP = mods["HP"]
    (tmp_path / "a.md").write_text("rho {{RHO_A}} and {{RHO_B}}\n")
    (tmp_path / "c.json").write_text('{"season": "{{RHO_A}}"}\n')
    reg = {"files": ["a.md", "c.json"], "placeholders": {
        n: {"stage": "results", "what": "x", "how": "y", "files": ["a.md"]} for n in ("RHO_A", "RHO_B")}}
    reg["placeholders"]["RHO_A"]["files"] = ["a.md", "c.json"]
    assert HP.check(reg, tmp_path) == []
    dry = HP.fill(reg, {"RHO_A": "0.80"}, False, tmp_path)
    assert dry["changed"] == {"a.md": ["RHO_A"], "c.json": ["RHO_A"]} and "{{RHO_A}}" in (tmp_path / "a.md").read_text()
    res = HP.fill(reg, {"RHO_A": "0.80"}, True, tmp_path)
    assert (tmp_path / "a.md").read_text() == "rho 0.80 and {{RHO_B}}\n"
    assert json.loads((tmp_path / "c.json").read_text()) == {"season": "0.80"}
    assert res["left"] == {"RHO_B": ["a.md"]}
    for bad in ({"RHO_C": "1"}, {"RHO_B": ""}, {"RHO_B": "{{RHO_A}}"}):
        with pytest.raises(SystemExit):
            HP.fill(reg, bad, True, tmp_path)
    (tmp_path / "a.md").write_text("{{RHO_A}} {{NEW_ONE}}\n")
    assert any("NEW_ONE" in p for p in HP.check(reg, tmp_path))


def test_suggest_reads_the_values_a_draft_build_gives(mods, dataset, monkeypatch):
    import re

    from tsunamisim_v2 import present as PRES

    HP = mods["HP"]
    version = re.search(r'^version\s*=\s*"([^"]+)"', (HP.ROOT / "pyproject.toml").read_text(), re.MULTILINE).group(1)
    monkeypatch.setattr(HP, "RELEASE_VERSION", version)
    # README.md's own values moved to the current release's list (hub/v3)
    names = set(HP.load_registry()["placeholders"]) | set(
        HP.load_registry(HP.ROOT / "hub" / "v3" / "placeholders.json")["placeholders"])
    sg = HP.suggest(dataset["out"], names)
    v = sg["values"]
    assert sg["dry_run_seasons"] == ["toy"] and sg["problems"] == []
    assert v["PRESENT_VERSION"] == PRES.PRESENT_VERSION
    assert v["ORACLE_VERSION"] and v["N_MODEL_EPISODES"] == str(N_EP)
    # the references on the models' own episodes, from score.json (every model played the same ones)
    assert re.fullmatch(r"-?\d+\.\d{2,3} ± \d+\.\d{2,3}", v["RHO_MODELSET_R3"])
    # the zones and the seasons table come from the leaderboard's seasons and deferred zones
    assert v["ZONES_TRAIN"] == "Kuril-Kamchatka" and v["ZONES_HELDOUT"] == "none"
    assert v["RELEASE_SEASONS"] == "`toy` (Kuril-Kamchatka, train)"
    assert v["ZONES_DEFERRED"] == "Tonga-Kermadec (held out) is not in this release: its toy gate failed."
    table = v["SEASONS_TABLE"].splitlines()
    assert table[2].startswith(f"| `toy` | Kuril-Kamchatka | train | {N_EP} | ") and table[2].endswith("| a toy note |")
    assert table[3] == "| - | Tonga-Kermadec | held out | not in this release | | | its toy gate failed |"
    # only the registry's names: the Kuril-Kamchatka season's name is written in the release config (m2r2)
    assert "SEASON_KURIL_KAMCHATKA" not in v
    assert set(v) <= names
    assert all(sg["sources"][k] for k in v)
    # the release version is a problem until pyproject.toml says it
    monkeypatch.setattr(HP, "RELEASE_VERSION", "9.9.9")
    assert any("pyproject.toml version" in p for p in HP.suggest(dataset["out"])["problems"])


def test_shards_written_in_parallel_are_byte_identical(mods, tmp_path):
    HSN = mods["HSN"]
    src = tmp_path / "src"
    src.mkdir()
    jobs_for = []
    for k in range(4):
        files = []
        for j in range(3):
            f = src / f"e{k}_{j}.json"
            f.write_text(f'{{"k": {k}, "j": {j}, "pad": "{"x" * (100 * j + k)}"}}')
            files.append((f"root/events/e{k}/{j}.json", f))
        jobs_for.append(files)
    one = HSN.write_tars([(fs, tmp_path / "a" / f"s{k}.tar.gz", True) for k, fs in enumerate(jobs_for)], workers=1)
    two = HSN.write_tars([(fs, tmp_path / "b" / f"s{k}.tar.gz", True) for k, fs in enumerate(jobs_for)], workers=2)
    assert one == two and len(one) == 4
    for k in range(4):
        assert (tmp_path / "a" / f"s{k}.tar.gz").read_bytes() == (tmp_path / "b" / f"s{k}.tar.gz").read_bytes()


def test_a_build_with_a_task_selection_leads_with_the_main_set_and_scores_quiet_tasks_apart(mods, season, tmp_path):
    """With the config's task selection: the leaderboard's score pools the main set (references and models alike,
    with do nothing and R3 on the same tasks) and the quiet tasks are apart; rows.jsonl carries each task's set and
    leaderboard.json the rule and counts, never the seed or the task list; nothing the agent sees carries the set; and
    the unpacked season's selection.json gives score-logs the published score."""
    from tsunamisim_v2 import regret as RG

    HD2, HSN, rep = mods["HD2"], mods["HSN"], mods["rep"]
    ids = [m["episode_id"] for m in season["man"]["episodes"]]
    sel = {"selection_version": "v3-tasksel-1", "score_version": RG.SCORE_VERSION, "seed": 424242,
           "rule": {"main": "R_idle >= 0.7"}, "n_main": 1, "n_quiet": 1, "n_final": 2, "quiet_share": 0.5,
           "shortfall": 0, "seasons": [{"season": "toy", "n_labelled": 2, "n_main": 1, "n_dropped": 1, "quiet_quota": 1,
                                        "n_quiet": 1, "shortfall": 0, "n_unlabelled": 0}],
           "tasks": {"toy": [{"episode_id": ids[0], "set": "main"}, {"episode_id": ids[1], "set": "quiet"}]}}
    sp = tmp_path / "hidden" / "sel.json"
    sp.parent.mkdir()
    sp.write_text(json.dumps(sel))
    out = tmp_path / "out"
    HD2.build(config(mods, season, tmp_path / "c.json", selection=str(sp)), out, allow_placeholders=True,
              with_data=False, quiet=True)
    rows = {(r := json.loads(x))["episode_id"]: r for x in (out / "seasons/toy/rows.jsonl").read_text().splitlines()}
    assert {e: r["set"] for e, r in rows.items()} == {ids[0]: "main", ids[1]: "quiet"}
    text = (out / "leaderboard.json").read_text()
    lbj = json.loads(text)
    assert "424242" not in text and "seed" not in lbj["selection"] and "tasks" not in lbj["selection"]
    assert lbj["selection"]["seasons"] == sel["seasons"] and lbj["selection"]["n_main"] == 1
    lb = {r["player"]: r for r in lbj["rows"] if r["track"] == "tier1"}
    main, quiet = rows[ids[0]]["policies"], rows[ids[1]]["policies"]
    for p in ("R0", "R3", "bayes"):
        r = lb[p]
        assert (r["n"], r["n_quiet"]) == (1, 1)
        assert r["score"] == pytest.approx(main[p]["score"]) and r["score_quiet"] == pytest.approx(quiet[p]["score"])
        assert r["score_idle"] == pytest.approx(main["R0"]["score"]) and r["score_r3"] == pytest.approx(main["R3"]["score"])
        assert r["score_max"] is None                                    # the toy plays no R1
        assert r["score_raw"] == pytest.approx(main[p]["score_raw"]) and r["n_below_0"] == int(main[p]["score_raw"] < 0)
        assert r["rho"] is not None or main["R0"]["R"] == 0              # rho over the same (main) task
    assert lb["bayes"]["score"] == 1.0
    for name in ("idle-x", "warn-x"):
        sc = json.loads((out / "seasons/toy/models" / name / "score.json").read_text())
        eps = {e["episode_id"]: e for e in sc["episodes"]}
        assert {e: x["set"] for e, x in eps.items()} == {ids[0]: "main", ids[1]: "quiet"}
        m, e0 = lb[name], eps[ids[0]]
        assert m["n"] == 1 and m["score"] == pytest.approx(e0["score"]) and m["score"] == sc["score"]["main"]["mean"]
        assert m["score_r3"] == pytest.approx(e0["refs"]["R3"]["score"])
        assert m["score_quiet"] == pytest.approx(eps[ids[1]]["score"])
        assert m["score_raw"] == pytest.approx(e0["score_raw"]) and m["n_below_0"] == int(e0["score_raw"] < 0)
    card = (out / "README.md").read_text()
    assert "Quiet tasks, not in the score above" in card
    assert "| Player | Score (± SE) | Before the floor at 0 | Tasks below 0 | Do nothing |" in card
    assert all(k in lbj["rows"][0] for k in ("score_raw", "n_below_0")) and "before the floor at 0" in lbj["metric"]["tier1"]
    assert "| `toy` | Kuril-Kamchatka | 2 | 1 | 1 | 0 |" in HD2.selection_md([{"name": "toy", "zone": "Kuril-Kamchatka"}],
                                                                           HD2.selection_public(sel))
    for f in (out / "seasons/toy/tasks").rglob("*"):                      # what the agent sees: no set, no selection
        if f.is_file():
            t = f.read_text().lower()
            assert not any(w in t for w in ("quiet", "main set", "dropped", '"set"', "selection")), f.name
    u = HSN.unpack(out, "toy", tmp_path / "u")
    assert (u / "selection.json").exists() and not list((u / "root").rglob("selection*"))
    again = rep.score_logs(u, season["runs"], "warn", "again", selection=rep.load_selection(u / "selection.json"))[0]
    published = json.loads((out / "seasons/toy/models/warn-x/score.json").read_text())
    assert again["score"]["main"]["mean"] == published["score"]["main"]["mean"]
    assert again["score"]["quiet"]["mean"] == published["score"]["quiet"]["mean"]
