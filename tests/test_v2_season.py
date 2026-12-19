"""V2 season generator on SYNTHETIC toy inputs: byte-identical re-runs, manifest hashes, the episode recipe (real
record + Tier-1 signal, truth from the catalogue row), and the Bayes policy's zero regret through V1's Session."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fixtures import v2_season_toy as T
from fixtures.common import STUB_FORECAST

from tsunamisim_core import data as D
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG

N_EP = 3


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v2season")
    store, darts = T.make_store(tmp / "greens.npz")
    cat = T.make_catalogue(store, tmp / "cat.npz")
    gen = T.load_script("v2_generate_season")
    cfg = T.season_config(gen, tmp, tmp / "cat.npz", store)
    pool = T.ToyPool(darts)
    gen.generate(cfg, 0, N_EP, 1, pool=pool)
    man = gen.merge(cfg.dir)
    return {"tmp": tmp, "gen": gen, "cfg": cfg, "cat": cat, "pool": pool, "man": man, "darts": darts,
            "store": store}


def tree(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*"))
            if p.is_file() and "timing" not in p.parts}


def test_rerun_is_byte_identical_in_any_order(toy):
    gen = toy["gen"]
    cfg2 = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], out=str(toy["tmp"] / "again"))
    gen.generate(cfg2, 2, 3, 1, pool=toy["pool"])
    gen.generate(cfg2, 0, 2, 1, pool=toy["pool"])
    gen.merge(cfg2.dir)
    a, b = tree(toy["cfg"].dir), tree(cfg2.dir)
    assert sorted(a) == sorted(b)
    diff = [k for k in a if a[k] != b[k]]
    assert diff == []


def test_manifest_hashes_every_file(toy):
    sd = toy["cfg"].dir
    man = toy["man"]
    assert man["n_episodes"] == N_EP and man["dry_run"] is True
    for row in man["episodes"]:
        for rel, h in row["files"].items():
            assert hashlib.sha256((sd / "root" / rel).read_bytes()).hexdigest() == h
        assert hashlib.sha256((sd / row["oracle"]["path"]).read_bytes()).hexdigest() == row["oracle"]["sha256"]
        assert not (sd / row["oracle"]["path"]).resolve().is_relative_to((sd / "root").resolve())
    assert hashlib.sha256((sd / "root" / "events.json").read_bytes()).hexdigest() == man["root_files"]["events.json"]


def test_draw_and_ids_depend_only_on_seed_and_index(toy):
    gen, cfg = toy["gen"], toy["cfg"]
    a = [gen.draw(cfg, i, 10, 1) for i in range(20)]
    assert a == [gen.draw(cfg, i, 10, 1) for i in range(20)]
    other = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], seed=5)
    assert a != [gen.draw(other, i, 10, 1) for i in range(20)]
    ids = [gen.episode_id("toy", cfg.seed, i) for i in range(200)]
    assert len(set(ids)) == 200
    assert gen.episode_id("toy", cfg.seed, 3) != gen.episode_id("toy", 5, 3)


def test_truth_is_the_catalogue_row(toy):
    root = toy["cfg"].dir / "root"
    for row in toy["man"]["episodes"]:
        r = row["scenario"]["row"]
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        assert D.load_truth(root, row["episode_id"]) == json.loads(
            json.dumps(O.catalogue_truth(toy["cat"], r, origin, row["episode_id"])))
        assert row["scenario"]["catalogue_index"] == int(toy["cat"].index[r])


def test_gauge_files_are_the_real_record_plus_the_signal(toy):
    gen, cfg, pool = toy["gen"], toy["cfg"], toy["pool"]
    ph = gen.Physics(cfg)
    root = cfg.dir / "root"
    for row in toy["man"]["episodes"]:
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        sc = gen.scenario_of(cfg, ph, row["index"], row["scenario"]["row"])
        ed = D.load_event_data(root, row["episode_id"])
        assert sorted(ed.gauges) == sorted(T.GAUGES_WITH_DATA)
        for gid, g in ed.gauges.items():
            rec = pool.gauge(T.BLOCK, gid, origin)
            sig = gen.gauge_signal(ph, sc, gid, g.t, origin)
            ok = np.isfinite(rec["raw"])
            assert np.array_equal(np.isfinite(g.raw), ok)
            assert np.max(np.abs(g.raw[ok] - (rec["raw"][ok] + sig[ok]))) <= 5e-4 + 1e-9
            assert np.all(sig[g.t < origin] == 0.0)
        assert ed.darts, "every toy DART has a receiver and a background"
        for d in ed.darts.values():
            assert np.all(np.isfinite(d.release)) and np.all(d.release >= d.t)


def test_oracle_tables_match_the_written_episode(toy):
    sd = toy["cfg"].dir
    for row in toy["man"]["episodes"]:
        res = O.read_result(sd / row["oracle"]["path"])
        assert res.meta["catalogue_digest"] == toy["cat"].digest()
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        assert res.origin == origin and res.t_grid[0] == origin + 180.0 and res.horizon == origin + 86400.0
        kinds = sorted({s["kind"] for s in res.meta["streams"]})
        assert "gauge" in kinds and "dart15" in kinds
        p = res.tables["p"]
        assert np.all((p >= 0) & (p <= 1 + 1e-6))


def test_bayes_policy_has_zero_regret_through_the_session(toy):
    rep = T.load_script("v2_season_report")
    sd = toy["cfg"].dir
    row = rep.play_episode(sd, toy["man"]["episodes"][0], ("R0", "R2", "bayes"),
                           {"forecast_module": STUB_FORECAST})
    assert row["policies"]["bayes"]["R"] == 0.0
    assert row["policies"]["R0"]["R"] >= 0.0 and row["policies"]["R2"]["R"] >= 0.0
    assert row["policies"]["bayes"]["EC"] == pytest.approx(row["EC_bayes"])
    assert row["policies"]["R0"]["C_idle"] == row["policies"]["R0"]["C"]


def test_report_and_sbc_label_dry_runs(toy):
    rep = T.load_script("v2_season_report")
    sd = toy["cfg"].dir
    rep.play(sd, ("R0", "R1", "R3", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    out = rep.report(sd)
    assert out["label"] == "DRY RUN" and out["gate"]["note"].startswith("DRY RUN")
    assert out["n_rows"] == N_EP
    assert out["rho"]["R1"] is None or math.isfinite(out["rho"]["R1"])
    assert out["bayes_regret_total"] == 0.0
    s = rep.sbc(sd, 500)
    assert s["label"] == "DRY RUN" and s["n_episodes"] == N_EP
    assert s["reliability"]["n_pairs"] == N_EP * 46 * 3 * len(O.SBC_CHECK_MIN)
    lv = RG.levels_from_log({"products": []}, ["a"], np.array([0.0]))
    assert lv.tolist() == [[0]]
