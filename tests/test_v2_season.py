"""V2 season generator on SYNTHETIC toy inputs: byte-identical re-runs, manifest hashes, the episode recipe (real
record + Tier-1 signal, truth from the catalogue row), and the Bayes policy's zero regret through V1's Session."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fixtures import v2_season_toy as T
from fixtures.common import STUB_FORECAST

from tsunamisim_core import data as D
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R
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


def test_generate_skips_finished_episodes_and_goes_on_after_an_error(toy, monkeypatch):
    gen = toy["gen"]
    cfg3 = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], out=str(toy["tmp"] / "robust"))
    real, calls = gen.build_episode, []

    def flaky(cfg, ph, pool, i):
        calls.append(i)
        if i == 1 and len(calls) <= 3:
            raise RuntimeError("boom")
        return real(cfg, ph, pool, i)

    monkeypatch.setattr(gen, "build_episode", flaky)
    with pytest.raises(SystemExit, match=r"1 episodes without a manifest row: \[1\]"):
        gen.generate(cfg3, 0, N_EP, 1, pool=toy["pool"])
    assert calls == [0, 1, 2]
    assert sorted(p.name for p in (cfg3.dir / "manifest.d").glob("*.json")) == \
        sorted(f"{gen.episode_id(cfg3.season, cfg3.seed, i)}.json" for i in (0, 2))
    gen.generate(cfg3, 0, N_EP, 1, pool=toy["pool"])          # only the missing episode is built
    assert calls == [0, 1, 2, 1]
    gen.merge(cfg3.dir)
    a, b = tree(toy["cfg"].dir), tree(cfg3.dir)
    assert sorted(a) == sorted(b) and [k for k in a if a[k] != b[k]] == []


def test_generate_pool_restarts_after_a_dead_worker_and_logs_errors(toy, monkeypatch, tmp_path):
    import concurrent.futures as cf
    from concurrent.futures.process import BrokenProcessPool
    from dataclasses import replace

    gen = toy["gen"]
    cfg4 = replace(toy["cfg"], out=str(tmp_path / "pool"))
    made, ran = [], []

    class Fake(cf.ThreadPoolExecutor):
        def __init__(self, workers):
            super().__init__(workers)
            self.k = len(made)
            made.append(workers)

        def submit(self, fn, i):
            if self.k == 0 and i == 3:                  # the first pool loses a worker at episode 3
                f = cf.Future()
                f.set_exception(BrokenProcessPool("a worker died"))
                return f
            return super().submit(fn, i)

    def job(i):
        ran.append(i)
        if i == 5:
            raise ValueError("bad episode")
        return i, f"e{i}"

    monkeypatch.setattr(gen, "_executor", lambda ctx, w, cfg: Fake(w))
    monkeypatch.setattr(gen, "_job", job)
    monkeypatch.setattr(gen, "_context", lambda: gen.mp.get_context("spawn"))
    with pytest.raises(SystemExit, match=r"1 episodes without a manifest row: \[5\]"):
        gen.generate(cfg4, 0, 10, 4, pool=toy["pool"])
    assert made[0] == 4 and made[1] == 3                # started again with 3/4 of the workers
    assert sorted(set(ran)) == list(range(10)) and ran.count(5) == 1


def test_generate_cap_file_sets_the_episodes_in_flight(toy, monkeypatch, tmp_path):
    """--cap-file: the pool is made at its full size, at most the file's number of episodes run at once, and raising
    the number while it runs raises it (read again at least once a minute; here at each completion)."""
    import concurrent.futures as cf
    import threading
    import time
    from dataclasses import replace

    gen = toy["gen"]
    cfg5 = replace(toy["cfg"], out=str(tmp_path / "cap"))
    cap = tmp_path / "cap.txt"
    cap.write_text("1\n")
    lock, now, peak = threading.Lock(), [0], {}

    def job(i):
        with lock:
            now[0] += 1
            peak[i] = now[0]
        time.sleep(0.05)
        if i == 2:
            cap.write_text("3")
        with lock:
            now[0] -= 1
        return i, f"e{i}"

    monkeypatch.setattr(gen, "_executor", lambda ctx, w, cfg: cf.ThreadPoolExecutor(w))
    monkeypatch.setattr(gen, "_job", job)
    monkeypatch.setattr(gen, "_context", lambda: gen.mp.get_context("spawn"))
    out = gen.generate(cfg5, 0, 10, 4, pool=toy["pool"], cap_file=str(cap))
    assert len(out) == 10
    assert max(peak[i] for i in range(3)) == 1 and max(peak.values()) == 3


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
        # decision 15, continued: each gauge's record carries its station discrepancy, kept (hidden) per episode
        assert row["discrepancy"] is not None
        blob = (cfg.dir / row["discrepancy"]["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == row["discrepancy"]["sha256"]
        draws = json.loads(blob)["draws"]
        for gid, g in ed.gauges.items():
            rec = pool.gauge(T.BLOCK, gid, origin)
            sig = gen.gauge_signal(ph, sc, gid, g.t, origin, draws.get(gid))
            ok = np.isfinite(rec["raw"])
            assert np.array_equal(np.isfinite(g.raw), ok)
            # finding 3, option B: the record is dithered by its native quantum (read from the pre-origin record as
            # the file shows it; scenario-free) and the unrounded signal added; the file is that to its millimetre
            pre = g.t < origin
            q = R.native_quantum(np.asarray(E._r3(rec["raw"][pre]), np.float64))
            assert q is not None
            u = R.dither(q, rec["raw"].size, gen.seed_of("dither", cfg.season, cfg.seed, row["index"], gid))
            assert np.max(np.abs(u)) <= q / 2 and np.std(u) > q / 4
            want = np.asarray(E._r3(rec["raw"] + u + sig), np.float64)
            assert np.max(np.abs(g.raw[ok] - want[ok])) <= 1e-9
            if q == 0.01:                    # the dithered record shows no cm lattice, before the origin or after
                assert R.native_quantum(g.raw[pre]) == 0.001 and R.native_quantum(g.raw[~pre]) == 0.001
            assert np.all(sig[pre] == 0.0)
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
    s = rep.sbc(sd, 500, bins_out=sd / "sbc_bins.npz")
    assert s["label"] == "DRY RUN" and s["n_episodes"] == N_EP and s["start"] == 0
    assert s["reliability"]["n_pairs"] == N_EP * 46 * 3 * len(O.SBC_CHECK_MIN)
    assert s["sbc_version"] == rep.SBC_VERSION and len(s["cluster"]["cluster_se"]) == 10
    assert s["cluster"]["n_episodes"] == N_EP
    assert s["gate"]["season_part"] == rep.sbc_rule(s["reliability"]["bins"], s["cluster"]["cluster_se"], 4.0)
    with np.load(sd / "sbc_bins.npz") as z:      # the decile sums reproduce the season's table and bootstrap
        assert z["n"].shape == (N_EP, 10) and z["index"].tolist() == list(range(N_EP))
        tb = rep.table_from_bins(z["n"], z["sum_p"], z["sum_y"])
        assert rep.cluster_from_bins(z["n"], z["sum_p"], z["sum_y"]) == s["cluster"]
    for a, b in zip(tb["bins"], s["reliability"]["bins"]):
        assert a["n"] == b["n"] and (a["n"] == 0 or (a["gap"] == pytest.approx(b["gap"], abs=2e-5)
                                                     and a["judged"] == b["judged"]))
    (sd / "sbc.json").write_bytes(E.dumps(s, indent=1))
    s1 = rep.sbc(sd, 2, start=1)
    assert s1["start"] == 1 and s1["n_episodes"] == 2 and s1["cluster"]["n_episodes"] == 2
    pool = rep.sbc_pool([sd, sd])                  # a season pooled with itself: twice the pairs, the same gaps
    assert pool["label"] == "DRY RUN" and pool["n_episodes"] == 2 * N_EP and pool["n_seasons"] == 2
    for a, b in zip(pool["pooled"]["table"]["bins"], tb["bins"]):
        assert a["n"] == 2 * b["n"] and (a["n"] == 0 or a["gap"] == pytest.approx(b["gap"], abs=1e-5))
    assert pool["pooled"]["part"]["z"] == 3.0 and pool["seasons"][0]["season_part"] == s["gate"]["season_part"]
    assert pool["pass"] == (pool["pooled"]["part"]["pass"] and s["gate"]["season_part"]["pass"])
    lv = RG.levels_from_log({"products": []}, ["a"], np.array([0.0]))
    assert lv.tolist() == [[0]]


def test_streams_carry_the_final_solution_layer(toy):
    """Decision 15: the generator draws the hidden final solution from its own stream, the manifest keeps the draw
    (hidden), and the oracle integrates over the same layer."""
    from tsunamisim_v2 import magstream as MS

    gen, cfg = toy["gen"], toy["cfg"]
    layer = json.loads(Path(cfg.inputs["final_error"]).read_text())["layer"]
    assert MS.layer_on(layer)
    for row in toy["man"]["episodes"]:
        sc = gen.scenario_of(cfg, gen.Physics(cfg), row["index"], row["scenario"]["row"])
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        scen = O.magstream_scenario(sc["mw"], sc["hypo"], sc["geom"], origin)
        _, delta = MS.final_solution(scen, layer, gen.rng_of(cfg.seed, row["index"], gen.STREAM_FINAL))
        assert row["scenario"]["final_error_delta"] == {k: round(v, 6) for k, v in delta.items()}
        res = O.read_result(cfg.dir / row["oracle"]["path"])
        assert res.meta["final_error_layer"] == {k: float(layer[k]) for k in MS.FINAL_KEYS}
    rep = T.load_script("v2_season_report")
    q = rep.oracle_quality(cfg.dir, toy["man"])
    assert "catalogue mode" in q["se_certificate"]["note"]
    assert len(q["ess_quantiles"]["0.5"]) == len(rep.ESS_MINUTES)


def test_continuous_draws_on_a_sub_store_are_restricted_and_reindexed():
    """Dry runs: a continuous truth is the first prior draw whose unit sources the sub-store holds, re-indexed to
    store rows; with a full store it is the first draw."""
    from types import SimpleNamespace

    from tsunamisim_v2 import faults, prior

    gen = T.load_script("v2_generate_season")
    params = prior.load_params(gen.ZONE)
    basis = faults.load_basis(gen.ZONE)
    pr = prior.Prior(params, basis)
    cfg = SimpleNamespace(mode="continuous", season="t", seed=12345)
    half = [k for k, u in enumerate(basis.sources) if u.col < basis.n_cols // 2]
    full = SimpleNamespace(prior=pr, basis=basis, unit_rows=None, params=params, cat=SimpleNamespace(gauge_ids=["a"]))
    sub = SimpleNamespace(**{**vars(full), "unit_rows": {u: j for j, u in enumerate(half)}})
    inv = {j: u for u, j in sub.unit_rows.items()}
    attempts = []
    for i in range(6):
        a = gen.scenario_of(cfg, full, i, 0)
        assert a["prior_attempt"] == 0
        b = gen.scenario_of(cfg, sub, i, 0)
        b2 = gen.scenario_of(cfg, sub, i, 0)
        assert np.array_equal(b["units"], b2["units"]) and np.array_equal(b["slip"], b2["slip"])
        orig = [inv[int(j)] for j in b["units"]]
        assert all(basis.sources[u].col < basis.n_cols // 2 for u in orig)
        g = O.source_geometry(basis, orig, b["slip"])
        assert g["centroid"] == pytest.approx(b["geom"]["centroid"])
        attempts.append(b["prior_attempt"])
        if b["prior_attempt"] == 0:
            assert np.array_equal(orig, a["units"])
    assert max(attempts) > 0


def test_dart_with_a_level_step_is_left_out(toy):
    """v2-season-4: a DART whose real 15-min record steps by more than DART_STEP_M between consecutive samples (a
    redeployment) is dropped from the episode, and the manifest says why."""
    gen = toy["gen"]
    st = toy["pool"].darts[0]["station"]

    class StepPool(T.ToyPool):
        def dart_background(self, station, t0, t1):
            rows = super().dart_background(station, t0, t1)
            if station != st:
                return rows
            mid = rows[len(rows) // 3][0]
            return [(t, h + 35.0 if t >= mid else h) for t, h in rows]

    assert gen.dart_level_step([(0.0, 1.0), (900.0, 1.2), (1800.0, 36.2)]) == pytest.approx(35.0)
    cfg = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], out=str(toy["tmp"] / "step"))
    gen.generate(cfg, 0, 1, 1, pool=StepPool(toy["darts"]))
    eid = gen.episode_id(cfg.season, cfg.seed, 0)
    row = json.loads((Path(cfg.out) / "manifest.d" / f"{eid}.json").read_text())
    assert row["dropped"]["dart_level_step"] == [st]
    assert not list((Path(cfg.out) / "root" / "events" / eid / "dart").glob(f"{st}.json"))
    base = json.loads((toy["cfg"].dir / "manifest.d" / f"{eid}.json").read_text())
    assert base["dropped"]["dart_level_step"] == [] and row["n_darts"] == base["n_darts"] - 1


def test_event_mode_residuals_are_relevelled():
    """The oracle's DART event-mode stream is re-levelled on its back-filled samples before the origin: a level the
    page's tide fit cannot see (here 0.25 m) is removed, and the pre-origin residuals sit at the AR model's mean."""
    origin = 1_700_000_000.0
    origin = math.floor(origin / 900.0) * 900.0
    t15 = np.arange(origin - 3 * 86400.0, origin + 86400.0 + 1.0, 900.0)
    tide = lambda t: 4000.0 + 0.4 * np.sin(2 * np.pi * t / 44712.0)
    trig = origin + 480.0
    t1 = np.arange(origin - 3600.0, origin + 7200.0 + 1.0, 60.0)
    rng = np.random.default_rng(3)
    h1 = np.round(tide(t1) + 0.25 + rng.normal(0.0, 0.0008, t1.size), 3)
    t = np.r_[t15, t1]
    h = np.r_[np.round(tide(t15), 3), h1]
    mode = np.r_[np.full(t15.size, 15.0), np.full(t1.size, 1.0)]
    rel = np.r_[t15 + 3600.0, np.maximum(t1, trig) + 180.0]
    o = np.argsort(t, kind="stable")
    d = D.Dart(station="99999", lat=0.0, lon=0.0, t=t[o], height=h[o], mode=mode[o], release=rel[o], latency_s=180.0,
               trigger=trig)
    nm = json.loads((Path(__file__).resolve().parents[1] / "data/v2/dartsim/noise_ar2.json").read_text())["pooled"]
    sts = O.dart_streams(d, origin, origin + 180.0, origin + 86400.0, 0, nm)
    s1 = next(s for s in sts if s.kind == "dart1")
    assert s1.model["level_m"] == pytest.approx(0.25, abs=0.03)       # plus the tide fit's extrapolation error
    pre = (s1.t < origin) & np.isfinite(s1.e)
    assert np.median(s1.e[pre][-O.DART1_LEVEL_N:]) == pytest.approx(s1.model["mean"], abs=1e-9)
    assert np.all(np.abs(s1.e[np.isfinite(s1.e)] - s1.model["mean"]) < 0.01)


def test_dart_streams_carry_the_tide_error():
    """v2-oracle-0.6: with the tide-error parameters, both DART streams carry the station's tide error (t_end one 15-min
    step after the last pre-origin sample visible at the page, p0 and q by realday.te_prior), the 15-min AR is by
    BIC, the event-mode stream is not re-levelled, and its back-filled pre-origin samples are innovations."""
    origin = math.floor(1_700_000_000.0 / 900.0) * 900.0
    t15 = np.arange(origin - 3 * 86400.0, origin + 86400.0 + 1.0, 900.0)
    tide = lambda t: 4000.0 + 0.4 * np.sin(2 * np.pi * t / 44712.0)
    trig = origin + 480.0
    t1 = np.arange(origin - 3600.0, origin + 7200.0 + 1.0, 60.0)
    rng = np.random.default_rng(3)
    h1 = np.round(tide(t1) + 0.25 + rng.normal(0.0, 0.0008, t1.size), 3)
    t = np.r_[t15, t1]
    h = np.r_[np.round(tide(t15) + rng.normal(0.0, 0.002, t15.size), 3), h1]
    mode = np.r_[np.full(t15.size, 15.0), np.full(t1.size, 1.0)]
    b0 = origin - 4 * 3600.0                     # 6-h batches from here: the one holding the origin comes 2 h after it
    batch = b0 + 21600.0 * (np.floor((t15 - b0) / 21600.0) + 1.0) + 600.0
    rel = np.r_[np.where(t15 < b0, t15 + 600.0, batch), np.maximum(t1, trig) + 180.0]
    o = np.argsort(t, kind="stable")
    d = D.Dart(station="99999", lat=0.0, lon=0.0, t=t[o], height=h[o], mode=mode[o], release=rel[o], latency_s=180.0,
               trigger=trig)
    nm = json.loads((Path(__file__).resolve().parents[1] / "data/v2/dartsim/noise_ar2.json").read_text())["pooled"]
    tp = O.te_params()
    assert tp["form"] == "relative"
    sts = O.dart_streams(d, origin, origin + 180.0, origin + 86400.0, 0, nm, tp)
    s15 = next(s for s in sts if s.kind == "dart15")
    s1 = next(s for s in sts if s.kind == "dart1")
    vis = t15[t15 < b0]
    assert s15.te is s1.te and s15.te["t_end"] == vis[-1] + 900.0
    assert s15.model["kind"] == "ar_bic" and s1.model["level_m"] == 0.0
    p0, q = R.te_prior(tp, s15.te["A_D"], s15.te["A_S"], s15.te["rrms"])
    assert np.allclose(s15.te["p0"], p0[0]) and s15.te["q"] == pytest.approx(float(q[0]))
    it = O.innovation_terms(s1, origin)
    assert np.any(s1.t[it["k"]] < origin) and np.all(s1.t[it["k"]] >= s1.te["t_end"])
    it15 = O.innovation_terms(s15, origin)
    assert np.any(s15.t[it15["k"]] < origin) and np.all(s15.t[it15["k"]] >= s15.te["t_end"])
    seq = O.disc_sequence(sts, origin)
    assert seq["te"]["k_end"] == round((s15.te["t_end"] - origin) / 60.0)
    plain = O.dart_streams(d, origin, origin + 180.0, origin + 86400.0, 0, nm)
    assert all(s.te is None for s in plain) and "te" not in O.disc_sequence(plain, origin)


def test_season_config_pins_the_dart_tide_error():
    """v2-oracle-0.6 is a season's choice: on, season.json says so; off, the key is left out, so a season begun before
    0.6 (no key) resumes only with --no-dart-te, and a worker rebuilds the same config either way."""
    G = T.load_script("v2_generate_season")
    base = {"season": "s", "seed": 1, "n": 2, "catalogue": "c.npz", "store": "g.npz"}
    on, off = G.SeasonConfig(**base, dart_te=True).to_json(), G.SeasonConfig(**base).to_json()
    assert on["dart_te"] is True and "dart_te" not in off
    for d in (on, off):
        cfg = G.SeasonConfig(**{k: v for k, v in d.items() if k != "generator_version"}, out="x")
        assert cfg.to_json() == d


def test_season_config_pins_the_refreshes_at_any_minute():
    """v2-oracle-0.7 is a season's choice too: on, season.json says so; off, the key is left out, so a season begun
    before 0.7 (no key) resumes only with --no-refresh-any (as 0.6)."""
    G = T.load_script("v2_generate_season")
    base = {"season": "s", "seed": 1, "n": 2, "catalogue": "c.npz", "store": "g.npz", "dart_te": True}
    on, off = G.SeasonConfig(**base, refresh_any=True).to_json(), G.SeasonConfig(**base).to_json()
    assert on["refresh_any"] is True and "refresh_any" not in off
    for d in (on, off):
        cfg = G.SeasonConfig(**{k: v for k, v in d.items() if k != "generator_version"}, out="x")
        assert cfg.to_json() == d


def test_season_config_pins_the_gauge_noise_mixture():
    """v2-oracle-0.8 likewise: on, season.json says so; off, the key is left out (a season begun before 0.8 resumes
    only with --no-gauge-mix, as 0.7)."""
    G = T.load_script("v2_generate_season")
    base = {"season": "s", "seed": 1, "n": 2, "catalogue": "c.npz", "store": "g.npz", "dart_te": True,
            "refresh_any": True}
    on, off = G.SeasonConfig(**base, gauge_mix=True).to_json(), G.SeasonConfig(**base).to_json()
    assert on["gauge_mix"] is True and "gauge_mix" not in off
    for d in (on, off):
        cfg = G.SeasonConfig(**{k: v for k, v in d.items() if k != "generator_version"}, out="x")
        assert cfg.to_json() == d


def test_season_label_catalogue_truth_is_the_design(toy, tmp_path):
    """Decision 15 (approved) made catalogue truth the design: a season generated without --dry-run is "season" in
    either truth mode, with no DEBUG label and a gate note on the season as generated; DRY RUN stays for dry runs."""
    import shutil

    rep = T.load_script("v2_season_report")
    for mode in ("catalogue", "continuous"):
        assert rep.season_label({"dry_run": False, "season": {"mode": mode}}) == "season"
        assert rep.season_label({"dry_run": True, "season": {"mode": mode}}) == "DRY RUN"
    sd = tmp_path / "real"
    shutil.copytree(toy["cfg"].dir, sd)
    man = json.loads((sd / "manifest.json").read_text())
    assert man["season"]["mode"] == "catalogue"
    man["dry_run"] = False
    (sd / "manifest.json").write_text(json.dumps(man))
    rep.play(sd, ("R0", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    out = rep.report(sd)
    assert out["label"] == "season" and out["mode"] == "catalogue"
    assert out["gate"]["note"] == "on the season as generated"
    assert "DEBUG" not in json.dumps(out)
    assert "catalogue mode" in out["oracle_quality"]["se_certificate"]["note"]


def test_report_late_p_hit_is_test_3s_statistic(toy, tmp_path):
    """report's late_p_hit (v2-season-report-4): per episode, the sum over zones of p - hit at 720, 1,080 and
    1,439 min by threshold, split by whether the zone's truth gauge has a stream this episode; the season mean with
    the episode-cluster se; reported with no pass/fail."""
    import shutil

    rep = T.load_script("v2_season_report")
    sd = tmp_path / "s"
    shutil.copytree(toy["cfg"].dir, sd)
    rep.play(sd, ("R0", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    out = rep.report(sd)
    lp = out["late_p_hit"]
    assert out["report_version"] == "v2-season-report-4"
    assert lp["minutes"] == [720, 1080, 1439] and lp["thresholds_m"] == [0.3, 1.0, 3.0]
    assert lp["n_episodes"] == N_EP

    def keys(o):
        return set(o) | set().union(*(keys(v) for v in o.values())) if isinstance(o, dict) else \
            set().union(*(keys(v) for v in o)) if isinstance(o, list) else set()
    assert "pass" not in keys(lp)                                 # a reported statistic: no pass/fail
    root = sd / "root"
    zones = D.load_zones(root)
    direct = []
    for r in toy["man"]["episodes"]:
        res = O.read_result(sd / r["oracle"]["path"])
        truth = D.load_truth(root, r["episode_id"])
        hits = O.truth_hits(truth, res.zone_ids, res.horizon).astype(float)
        t = np.rint((res.t_grid - res.origin) / 60.0)
        gid = {q["sid"].split(":", 1)[1] for q in res.meta["streams"] if q["kind"] == "gauge"}
        has = np.array([bool(z["gauges"]) and str(z["gauges"][0]) in gid for z in zones])
        p = np.asarray(res.tables["p"], np.float64)
        d = [[float((p[has, k, int(np.argmin(np.abs(t - m)))] - hits[has, k]).sum()) for m in (720, 1080, 1439)]
             for k in range(3)]
        tt = rep.p_hit_terms(res, truth, zones)
        assert np.allclose(tt["gauge_unweighted"], d)
        assert np.allclose(np.add(tt["gauge_unweighted"], tt["no_gauge_unweighted"]), tt["all_unweighted"])
        assert tt["hits"] == hits.sum(axis=0).tolist()
        direct.append(d)
    a = np.array(direct)                                          # [episode, threshold, minute]
    for k in range(3):
        for j in range(3):
            st = lp["gauge_unweighted"][k][j]
            assert st["n"] == N_EP and st["mean"] == pytest.approx(a[:, k, j].mean())
            assert st["se"] == pytest.approx(a[:, k, j].std(ddof=1) / math.sqrt(N_EP))
    with pytest.raises(ValueError, match="truth"):
        rep.p_hit_terms(res, None, zones)


def test_pool_p_hit_cluster_se_and_minutes_off_the_grid():
    rep = T.load_script("v2_season_report")
    keys = ("gauge_unweighted", "gauge_M", "no_gauge_unweighted", "no_gauge_M", "all_unweighted", "all_M")
    terms = [{"hits": [h, 0, 0], "hits_gauge": [h, 0, 0], "n_gauge_zones": 2,
              **{k: [[x, None, None], [0.0, None, None], [0.0, None, None]] for k in keys}}
             for x, h in ((1.0, 1), (3.0, 2))]
    out = rep.pool_p_hit(terms)
    s = out["gauge_unweighted"][0][0]
    assert s["n"] == 2 and s["mean"] == 2.0 and s["se"] == pytest.approx(1.0) and s["z"] == pytest.approx(2.0)
    assert out["gauge_unweighted"][0][1] == {"n": 0, "mean": None, "se": None, "z": None}
    assert out["hits_per_episode"] == [1.5, 0.0, 0.0] and out["n_gauge_zones_mean"] == 2.0
    assert rep.pool_p_hit([])["n_episodes"] == 0


def _catalogue_copy(toy, path: Path, **meta) -> Path:
    from dataclasses import replace

    cat = O.read_catalogue(toy["tmp"] / "cat.npz")
    O.write_catalogue(path, replace(cat, meta={**cat.meta, **meta}))
    return path


def test_generate_refuses_a_catalogue_the_oracle_cannot_use(toy, tmp_path, monkeypatch):
    """With the discrepancy model on, a catalogue without the zone_int meta would send the oracle to the exact
    filter over every row, shift and station (hours per episode): refused before any file is written, except for a
    dry run on at most EXACT_ORACLE_MAX_ROWS rows (the toys) or with V2_SKIP_ORACLE=1. A catalogue built on another
    store is refused too."""
    from dataclasses import replace

    gen = toy["gen"]
    monkeypatch.delenv("V2_SKIP_ORACLE", raising=False)
    store_sha = gen.hindcast.sha256_file(toy["store"])
    base = T.season_config(gen, tmp_path, toy["tmp"] / "cat.npz", toy["store"], out=str(tmp_path / "s"))
    assert gen.disc_on_inputs(base)
    gen.check_oracle_inputs(base, store_sha)                    # a dry run on the 10-row toy: allowed
    real = replace(base, dry_run=False)
    with pytest.raises(SystemExit, match="no zone_int meta"):
        gen.generate(real, 0, 1, 1, pool=toy["pool"])
    assert not (tmp_path / "s").exists()
    monkeypatch.setattr(gen, "EXACT_ORACLE_MAX_ROWS", 5)
    with pytest.raises(SystemExit, match="plain catalogue"):
        gen.check_oracle_inputs(base, store_sha)                # a dry run on more rows than the cap
    zd = _catalogue_copy(toy, tmp_path / "zd.npz", zone_disc={"version": "toy"})
    with pytest.raises(SystemExit, match="zone-disc catalogue"):
        gen.check_oracle_inputs(replace(real, catalogue=str(zd)), store_sha)
    zi = _catalogue_copy(toy, tmp_path / "zi.npz", zone_int={"version": "v2-zoneint-1"})
    gen.check_oracle_inputs(replace(real, catalogue=str(zi)), store_sha)
    gen.check_oracle_inputs(replace(real, inputs={**real.inputs, "discrepancy": ""}), store_sha)
    monkeypatch.setenv("V2_SKIP_ORACLE", "1")
    gen.check_oracle_inputs(real, store_sha)
    other = _catalogue_copy(toy, tmp_path / "other.npz", store_sha256="0" * 64)
    with pytest.raises(SystemExit, match="another store"):
        gen.check_oracle_inputs(replace(real, catalogue=str(other)), store_sha)


def test_receivers_and_site_factors_follow_the_store(toy, tmp_path):
    """The 4' store's receivers and site factors are not the 8' (c2) ones: the generator takes the receivers from the
    store's manifest and the site-factor grid from the receivers' grid tag, and refuses a receivers file whose DART
    receivers are not rows of the store (the DARTs would drop out of every episode) or a catalogue built with
    another grid's site factors."""
    from dataclasses import replace

    gen = toy["gen"]
    root = Path(__file__).resolve().parents[1]
    r4 = gen.store_receivers("raw/v2/greens/kuril_kamchatka_r14_pacific_4m_36h/greens.npz")
    assert r4 == root / "data/v2/greens/receivers_pacific_4m.json"
    assert gen.site_grid_of(json.loads(r4.read_text())) == "pacific_4m"
    r8 = gen.store_receivers("raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz")
    assert gen.site_grid_of(json.loads(r8.read_text())) == "pacific_4m_c2"
    assert gen.store_receivers(toy["store"]) is None
    assert (root / "data/v2/prior/site_factors_pacific_4m.json").exists()
    ph = gen.Physics(toy["cfg"])
    assert ph.site_grid == "pacific_4m_c2"
    rec = [dict(r) for r in ph.receivers]
    gen.check_receivers(rec, ph.store, "toy", "toy")
    for r in rec:                                                  # every DART at another cell: another grid's file
        if r["kind"] == "dart":
            r["id"] = r["id"].rsplit(":", 1)[0] + ":9999"
    with pytest.raises(SystemExit, match="receivers are on another grid"):
        gen.check_receivers(rec, ph.store, "toy", "toy")
    c4 = _catalogue_copy(toy, tmp_path / "c4.npz", site_grid="pacific_4m")
    with pytest.raises(SystemExit, match="site factors of grid pacific_4m"):
        gen.Physics(replace(toy["cfg"], catalogue=str(c4)))


def test_label_adds_the_tables_the_generator_would_have_written(toy, monkeypatch):
    """Episodes built with V2_SKIP_ORACLE=1 and labelled later carry the same oracle files as episodes built with
    the oracle inline; each manifest row differs only by the ``labelled`` record. Episodes not built yet are skipped,
    labelled ones are left alone, and inputs that differ from season.json's are refused."""
    gen = toy["gen"]
    out = toy["tmp"] / "skip_then_label"
    cfg = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], out=str(out))
    monkeypatch.setenv("V2_SKIP_ORACLE", "1")
    gen.generate(cfg, 0, 2, 1, pool=toy["pool"])
    rows = {p.name: json.loads(p.read_text()) for p in (out / "manifest.d").glob("*.json")}
    assert len(rows) == 2 and all(r["oracle"] is None for r in rows.values())
    assert not (out / "oracle").exists()
    assert gen.label(out, 0, N_EP) == [gen.episode_id(cfg.season, cfg.seed, i) for i in (0, 1)]   # 2 not built
    assert os.environ.get("V2_SKIP_ORACLE") == "1"                 # label does not leave the switch changed
    sd = toy["cfg"].dir
    for i in (0, 1):
        eid = gen.episode_id(cfg.season, cfg.seed, i)
        assert (out / "oracle" / f"{eid}.npz").read_bytes() == (sd / "oracle" / f"{eid}.npz").read_bytes()
        a = json.loads((out / "manifest.d" / f"{eid}.json").read_text())
        b = json.loads((sd / "manifest.d" / f"{eid}.json").read_text())
        lab = a["oracle"].pop("labelled")
        assert a == b
        assert lab == {"generator_version": gen.GENERATOR_VERSION,
                       "oracle_version": O.read_result(out / "oracle" / f"{eid}.npz").meta.get("oracle_version"),
                       "code_commit": None}                        # no pinned commit in the environment
        assert "code_commit" not in O.read_result(out / "oracle" / f"{eid}.npz").meta
        assert json.loads((out / "timing" / f"{eid}.json").read_text())["labelled"] is True
    before = {p.name: p.read_bytes() for p in (out / "manifest.d").glob("*.json")}
    assert gen.label(out, 0, N_EP) == []                           # nothing left to label
    assert before == {p.name: p.read_bytes() for p in (out / "manifest.d").glob("*.json")}
    # a relabel's job sets its pinned commit: the tables' meta and the labelled row record it beside the version
    gen.generate(cfg, 2, 3, 1, pool=toy["pool"])
    monkeypatch.setenv(gen.CODE_COMMIT_ENV, "f" * 40)
    eid = gen.episode_id(cfg.season, cfg.seed, 2)
    assert gen.label(out, 0, N_EP) == [eid]
    meta = O.read_result(out / "oracle" / f"{eid}.npz").meta
    lab = json.loads((out / "manifest.d" / f"{eid}.json").read_text())["oracle"]["labelled"]
    assert meta["code_commit"] == lab["code_commit"] == "f" * 40
    assert lab["oracle_version"] == meta["oracle_version"]
    monkeypatch.delenv(gen.CODE_COMMIT_ENV)
    sj = json.loads((out / "season.json").read_text())
    sj["input_sha256"]["catalogue"] = "0" * 64
    (out / "season.json").write_text(json.dumps(sj))
    with pytest.raises(SystemExit, match=r"inputs differ from season.json's: \['catalogue'\]"):
        gen.label(out, 0, N_EP)


def test_sbc_rule_and_pooled_table():
    """The gate's test (v2-sbc-3): a judged decile fails when |gap| exceeds max(0.03, z se), the floor binding for a
    small se; unjudged deciles never fail; the pooled table from decile sums is oracle.reliability's table."""
    rep = T.load_script("v2_season_report")
    bins = [{"bin": [0.0, 0.1], "n": 500, "gap": 0.029, "judged": True},
            {"bin": [0.1, 0.2], "n": 500, "gap": 0.05, "judged": True},
            {"bin": [0.2, 0.3], "n": 50, "gap": 0.4, "judged": False},
            {"bin": [0.3, 0.4], "n": 0}]
    assert rep.sbc_rule(bins, [0.001, 0.0124, 0.5, None], 4.0)["failing_deciles"] == [[0.1, 0.2]]   # 0.05 > 0.0496
    assert rep.sbc_rule(bins, [0.001, 0.0126, 0.5, None], 4.0)["pass"]                               # 0.05 <= 0.0504
    assert rep.sbc_rule(bins, [0.001, 0.0126, 0.5, None], 3.0)["failing_deciles"] == [[0.1, 0.2]]
    assert not rep.sbc_rule(bins, [None, 0.02, 0.5, None], 3.0)["pass"]       # a judged decile without an se fails
    rng = np.random.default_rng(3)
    ps = [rng.uniform(size=400) ** 2 for _ in range(30)]
    ys = [(rng.uniform(size=400) < p).astype(float) for p in ps]
    n, sp, sy = rep.episode_bins(ps, ys)
    tb, rel = rep.table_from_bins(n, sp, sy), O.reliability(np.concatenate(ps), np.concatenate(ys))
    for a, b in zip(tb["bins"], rel["bins"]):
        assert a["n"] == b["n"] and a["judged"] == b["judged"]
        assert a["gap"] == pytest.approx(b["gap"], abs=2e-5) and a["mean_p"] == pytest.approx(b["mean_p"], abs=2e-5)
    assert tb["n_pairs"] == rel["n_pairs"] and rep.sbc_cluster(ps, ys) == rep.cluster_from_bins(n, sp, sy)


def test_sbc_cluster_bootstrap():
    """sbc's episode-cluster bootstrap: identical episodes give se 0 and the pooled band gap is the direct one;
    episodes that disagree give a positive se; the draws are seeded."""
    rep = T.load_script("v2_season_report")
    p = np.array([0.05, 0.35, 0.45, 0.65, 0.75, 0.95])
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    c = rep.sbc_cluster([p] * 20, [y] * 20, boot=200)
    band = (p >= 0.3) & (p < 0.9)
    assert c["band_gap"] == pytest.approx((y[band] - p[band]).mean(), abs=1e-5)
    assert c["band_se"] == pytest.approx(0.0, abs=1e-12) and c["band_n"] == 20 * int(band.sum())
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in c["cluster_se"] if v is not None)
    assert c["cluster_se"][1] is None                      # an empty decile
    ys = [y if k % 2 else np.ones_like(y) for k in range(20)]
    c2 = rep.sbc_cluster([p] * 20, ys, boot=200)
    assert c2["band_se"] > 0 and c2 == rep.sbc_cluster([p] * 20, ys, boot=200)
    assert rep.sbc_cluster([], [])["band_gap"] is None


# ------------------------------------------------------------------ option A: gauge noise drawn from the oracle's model

@pytest.fixture(scope="module")
def toy_model(toy):
    """The toy season again, same name and seed, with gauge_noise "model" (docs/v2/oracle.md, "Option A")."""
    gen = toy["gen"]
    cfg = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], out=str(toy["tmp"] / "model"),
                          gauge_noise="model")
    gen.generate(cfg, 0, N_EP, 1, pool=toy["pool"])
    man = gen.merge(cfg.dir)
    return {"cfg": cfg, "man": man}


def test_season_config_pins_the_gauge_noise_mode():
    G = T.load_script("v2_generate_season")
    base = {"season": "s", "seed": 1, "n": 2, "catalogue": "c.npz", "store": "g.npz"}
    on, off = G.SeasonConfig(**base, gauge_noise="model").to_json(), G.SeasonConfig(**base).to_json()
    assert on["gauge_noise"] == "model" and "gauge_noise" not in off
    assert on["generator_version"] == G.GENERATOR_VERSION == "v2-season-12"
    assert G.SeasonConfig(**base, gauge_noise="gauss").to_json()["gauge_noise"] == "gauss"


def test_model_noise_changes_only_the_gauge_records_after_the_origin(toy, toy_model):
    real, model = toy["cfg"].dir / "root", toy_model["cfg"].dir / "root"
    assert (real / "events.json").read_bytes() == (model / "events.json").read_bytes()
    assert E.audit(model, [str(toy["cfg"].seed), toy["cat"].tag]) == []
    n_cmp = 0
    for row in toy_model["man"]["episodes"]:
        ed_dir = model / "events" / row["episode_id"]
        rd_dir = real / "events" / row["episode_id"]
        files = sorted(p.relative_to(ed_dir).as_posix() for p in ed_dir.rglob("*") if p.is_file())
        assert files == sorted(p.relative_to(rd_dir).as_posix() for p in rd_dir.rglob("*") if p.is_file())
        for rel in files:
            a, b = (rd_dir / rel).read_bytes(), (ed_dir / rel).read_bytes()
            if not rel.startswith("gauges/"):
                assert a == b, rel                     # DARTs, ComCat, bulletins, truth: byte-identical
                continue
            ga, gb = json.loads(a), json.loads(b)
            assert {k: v for k, v in ga.items() if k != "raw"} == {k: v for k, v in gb.items() if k != "raw"}
            origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
            t = D.iso_to_epoch(ga["t0_utc"]) + ga["dt_s"] * np.arange(len(ga["raw"]))
            pre = t < origin
            assert [ga["raw"][k] for k in np.flatnonzero(pre)] == [gb["raw"][k] for k in np.flatnonzero(pre)]
            post = np.flatnonzero(~pre)
            obs_real = np.array([ga["raw"][k] is not None and ga["tide_agent"][k] is not None for k in post])
            obs_model = np.array([gb["raw"][k] is not None for k in post])
            assert np.array_equal(obs_real, obs_model)
            assert any(ga["raw"][k] != gb["raw"][k] for k in post if ga["raw"][k] is not None)
            n_cmp += 1
    assert n_cmp >= N_EP * len(T.GAUGES_WITH_DATA)


def test_model_noise_fits_are_hidden_and_read_by_the_oracle(toy_model):
    sd = toy_model["cfg"].dir
    for row in toy_model["man"]["episodes"]:
        gn = row["gauge_noise"]
        blob = (sd / gn["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == gn["sha256"]
        assert not (sd / gn["path"]).resolve().is_relative_to((sd / "root").resolve())
        d = json.loads(blob)
        assert d["version"] == "v2-gnoise-3" and d["gauge_mix"] is None        # the toy's oracle is the plain one
        assert sorted(d["gauges"]) == sorted(T.GAUGES_WITH_DATA)
        assert all(r["status"] == "model" for r in d["gauges"].values()) and gn["n_model"] == len(d["gauges"])
        res = O.read_result(sd / row["oracle"]["path"])
        fd = res.meta["gauge_fits"]
        assert fd["n_stored"] == fd["n_refit"] == len(d["gauges"])
        assert fd["max_dphi"] == 0.0 and fd["max_dsigma_rel"] == 0.0 and fd["n_class_differs"] == 0
        by = {s["sid"].split(":", 1)[1]: s for s in res.meta["streams"] if s["kind"] == "gauge"}
        for gid, r in d["gauges"].items():
            assert by[gid]["model"] == r["model"]


def test_model_noise_innovations_have_the_models_law(toy, toy_model):
    """At the true wave, the oracle's innovations of the written records are draws of its own model (here the
    plain oracle's Gaussian AR): their robust sd is the model's, per gauge."""
    gen, cfg = toy["gen"], toy_model["cfg"]
    ph = gen.Physics(cfg)
    for row in toy_model["man"]["episodes"]:
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        sc = gen.scenario_of(cfg, ph, row["index"], row["scenario"]["row"])
        draws = json.loads((cfg.dir / row["discrepancy"]["path"]).read_bytes())["draws"]
        ed = D.load_event_data(cfg.dir / "root", row["episode_id"])
        fits = O.stored_gauge_fits(cfg.dir / row["gauge_noise"]["path"])
        sts = O.streams_from_event(ed, origin, origin + 180.0, origin + 86400.0, ph.rmap, ph.site_table,
                                   ph.gauge_cols, ph.dart_noise, gauge_fits=fits)
        for st in (s for s in sts if s.kind == "gauge"):
            gid = st.sid.split(":", 1)[1]
            sig = gen.gauge_signal(ph, sc, gid, st.t, origin, draws.get(gid))
            it = O.innovation_terms(st, origin)
            r = it["u"] - np.sum(it["coef"] * sig[it["lags"]], axis=1)
            if r.size < 200:
                continue
            mad = 1.4826 * np.median(np.abs(r - np.median(r)))
            assert abs(mad / st.model["sigma"] - 1.0) < 5 * 1.17 / math.sqrt(r.size), gid    # 5 se of the MAD


def test_nowave_twins_match_the_season_until_the_wave(toy, toy_model, tmp_path):
    gen, cfg = toy["gen"], toy_model["cfg"]
    n = gen.nowave_export(cfg.dir, [0, 1], tmp_path / "nw", zone_only=False, pool=toy["pool"])
    assert n == 2 * len(T.GAUGES_WITH_DATA)
    ph = gen.Physics(cfg)
    for row in toy_model["man"]["episodes"][:2]:
        i = row["index"]
        meta = json.loads((tmp_path / "nw" / str(i) / "meta.json").read_text())
        assert meta["gauge_noise"] == "model" and sorted(meta["files"]) == sorted(T.GAUGES_WITH_DATA)
        tw_fits = O.stored_gauge_fits(tmp_path / "nw" / str(i) / "noise.json")
        se_fits = O.stored_gauge_fits(cfg.dir / row["gauge_noise"]["path"])
        assert tw_fits == se_fits
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        sc = gen.scenario_of(cfg, ph, i, row["scenario"]["row"])
        draws = json.loads((cfg.dir / row["discrepancy"]["path"]).read_bytes())["draws"]
        for gid, name in meta["files"].items():
            tw = D.load_gauge_file(tmp_path / "nw" / str(i) / "gauges" / name)
            se = D.load_gauge_file(cfg.dir / "root" / "events" / row["episode_id"] / "gauges" / name)
            sig = gen.gauge_signal(ph, sc, gid, se.t, origin, draws.get(gid))
            k1 = int(np.flatnonzero(sig != 0.0)[0])
            assert np.array_equal(tw.raw[:k1], se.raw[:k1], equal_nan=True)
            assert not np.array_equal(tw.raw, se.raw, equal_nan=True)


def _subst_file(gen, ph, sc, path, scale=1.0):
    """A substitution file of the source's linear waves (times ``scale``) at every store row."""
    arrays = {"t_s": ph.store.t_s}
    for k in gen.SUBST_KINDS:
        arrays[f"ids_{k}"] = np.array(ph.store.ids[k])
        arrays[f"X_{k}"] = scale * ph.store.series_sparse(sc["units"], sc["slip"], k)
    np.savez_compressed(path, **arrays)
    return path


def test_tier2_build_control_is_byte_identical_and_new_waves_change_only_the_records(toy, toy_model, tmp_path):
    gen, cfg = toy["gen"], toy_model["cfg"]
    rows = toy_model["man"]["episodes"]
    idx = [r["index"] for r in rows]
    ph = gen.Physics(cfg)
    for r in rows:
        sc = gen.scenario_of(cfg, ph, r["index"], r["scenario"]["row"])
        _subst_file(gen, ph, sc, tmp_path / f"lin{r['index']:03d}.npz")
        _subst_file(gen, ph, sc, tmp_path / f"x15{r['index']:03d}.npz", scale=1.5)
    with pytest.raises(SystemExit, match="plain catalogue"):
        gen.tier2_build(cfg.dir, idx, tmp_path / "ctl", lambda i: tmp_path / f"lin{i:03d}.npz", pool=toy["pool"])
    out = gen.tier2_build(cfg.dir, idx, tmp_path / "ctl", lambda i: tmp_path / f"lin{i:03d}.npz", pool=toy["pool"],
                          series_truth=False)
    assert [o["index"] for o in out] == idx and os.environ.get("V2_SKIP_ORACLE") is None
    cmp = gen.tier2_compare(cfg.dir, tmp_path / "ctl", idx)
    for i in idx:
        assert gen.tier2_identical(cmp[i]), (i, cmp[i]["row_differ"])
        assert cmp[i]["same"] > 5 and "noise.json" not in cmp[i]["only_season"]
    with pytest.raises(SystemExit, match="already built"):
        gen.tier2_build(cfg.dir, idx[:1], tmp_path / "ctl", lambda i: tmp_path / f"lin{i:03d}.npz",
                        pool=toy["pool"], series_truth=False)

    gen.tier2_build(cfg.dir, idx, tmp_path / "x15", lambda i: tmp_path / f"x15{i:03d}.npz", pool=toy["pool"],
                    series_truth=False)
    cmp = gen.tier2_compare(cfg.dir, tmp_path / "x15", idx)
    n_cmp = 0
    for r in rows:
        i, eid = r["index"], r["episode_id"]
        c = cmp[i]
        assert c["only_build"] == [] and c["only_season"] == []
        assert any(k.startswith("events/gauges/") for k in c["differ"])
        assert all(k.startswith(("events/gauges/", "events/dart/", "disc.json", "noise.json")) for k in c["differ"])
        a = json.loads((tmp_path / "x15" / "manifest.d" / f"{eid}.json").read_text())
        assert a["scenario"] == r["scenario"] and a["real_day"] == r["real_day"] and a["event_row"] == r["event_row"]
        origin = D.iso_to_epoch(r["real_day"]["origin_utc"])
        sc = gen.scenario_of(cfg, ph, i, r["scenario"]["row"])
        draws = json.loads((cfg.dir / r["discrepancy"]["path"]).read_bytes())["draws"]
        for k in c["differ"]:
            if not k.startswith("events/gauges/"):
                continue
            tw = D.load_gauge_file(tmp_path / "x15" / "root" / "events" / eid / k.split("/", 1)[1])
            se = D.load_gauge_file(cfg.dir / "root" / "events" / eid / k.split("/", 1)[1])
            assert np.array_equal(tw.t, se.t)
            sig = gen.gauge_signal(ph, sc, se.gauge_id, se.t, origin, draws.get(se.gauge_id))
            k1 = int(np.flatnonzero(sig != 0.0)[0])
            assert np.array_equal(tw.raw[:k1], se.raw[:k1], equal_nan=True)
            assert np.array_equal(np.isnan(tw.raw), np.isnan(se.raw))       # the same samples, outages and gaps
            n_cmp += 1
    assert n_cmp > 0


def test_tier2_subst_store_refuses_another_source_and_bad_files(toy, tmp_path):
    gen, cfg = toy["gen"], toy["cfg"]
    ph = gen.Physics(cfg)
    sc = gen.scenario_of(cfg, ph, 0, 0)
    p = _subst_file(gen, ph, sc, tmp_path / "s.npz")
    sub = gen.read_subst(p, ph.store)
    st = gen.SubstStore(ph.store, sub["X"], sc["units"], sc["slip"])
    assert np.array_equal(st.series_sparse(sc["units"], sc["slip"], "gauge", [1]),
                          ph.store.series_sparse(sc["units"], sc["slip"], "gauge", [1]))
    with pytest.raises(ValueError, match="another source"):
        st.series_sparse(sc["units"], 2.0 * np.asarray(sc["slip"]), "gauge", [1])
    with pytest.raises(AttributeError):
        st.batch(np.zeros((1, ph.store.n_src)), "gauge")
    z = dict(np.load(p))
    z["X_dart"] = z["X_dart"].copy()
    z["X_dart"][0, 5] = np.nan
    np.savez(tmp_path / "nan.npz", **z)
    with pytest.raises(ValueError, match="not finite"):
        gen.read_subst(tmp_path / "nan.npz", ph.store)
    z = dict(np.load(p))
    z["ids_gauge"] = z["ids_gauge"][::-1]
    np.savez(tmp_path / "ids.npz", **z)
    with pytest.raises(ValueError, match="store's rows"):
        gen.read_subst(tmp_path / "ids.npz", ph.store)



def test_dart_rebuild_control_reproduces_the_dart_files_and_only_the_dart_rows(toy, toy_model, tmp_path):
    gen, cfg = toy["gen"], toy_model["cfg"]
    rows = toy_model["man"]["episodes"]
    idx = [r["index"] for r in rows]
    out = gen.dart_rebuild(cfg.dir, idx, tmp_path / "d", pool=toy["pool"])
    assert [o["index"] for o in out] == idx and all(o["n_changed"] == 0 for o in out)
    cmp = gen.dart_compare(cfg.dir, tmp_path / "d", idx)
    for r in rows:
        c = cmp[r["index"]]
        assert gen.tier2_identical(c), (r["index"], c)
        assert c["same"] == r["n_darts"] > 0
        row = json.loads((tmp_path / "d" / "manifest.d" / f"{r['episode_id']}.json").read_text())
        assert row["dart_rebuild"]["dartsim"] == gen.dartsim.VERSION and len(row["dart_rebuild"]["old_sha256"]) == c["same"]
        meta = json.loads((tmp_path / "d" / "dartmeta" / f"{r['episode_id']}.json").read_text())
        assert len(meta["episodes_model"]) == c["same"]
    written = [p.relative_to(tmp_path / "d" / "root").parts for p in (tmp_path / "d" / "root").rglob("*") if p.is_file()]
    assert written and all(len(w) == 4 and w[0] == "events" and w[2] == "dart" for w in written)
    chk = gen.dart_check(cfg.dir, tmp_path / "d", idx)["totals"]
    assert chk["episodes"] == len(idx) and chk["files_changed"] == 0 and chk["unexplained"] == 0
    assert chk["rows_differ"] == 0 and chk["files_one_side"] == 0
    with pytest.raises(SystemExit, match="already under"):
        gen.dart_rebuild(cfg.dir, idx[:1], tmp_path / "d", pool=toy["pool"])
    with pytest.raises(SystemExit, match="dest is the season"):
        gen.dart_rebuild(cfg.dir, idx[:1], cfg.dir, pool=toy["pool"])

    # a Tier-2 build's DART files, from its own waves; the linear waves against it do not pass for its draws
    ph = gen.Physics(cfg)
    for r in rows:
        sc = gen.scenario_of(cfg, ph, r["index"], r["scenario"]["row"])
        _subst_file(gen, ph, sc, tmp_path / f"x15{r['index']:03d}.npz", scale=1.5)
    sub = lambda i: tmp_path / f"x15{i:03d}.npz"
    gen.tier2_build(cfg.dir, idx, tmp_path / "x15", sub, pool=toy["pool"], series_truth=False)
    gen.dart_rebuild(cfg.dir, idx, tmp_path / "d15", built_dir=tmp_path / "x15", subst_of=sub, pool=toy["pool"])
    cmp = gen.dart_compare(tmp_path / "x15", tmp_path / "d15", idx, season_dir=cfg.dir)
    assert all(gen.tier2_identical(c) for c in cmp.values())
    gen.dart_rebuild(cfg.dir, idx, tmp_path / "lin", built_dir=tmp_path / "x15", pool=toy["pool"])
    cmp = gen.dart_compare(tmp_path / "x15", tmp_path / "lin", idx, season_dir=cfg.dir)
    assert any(c["differ"] for c in cmp.values())
    # a built row whose DARTs left out are not what the rebuild finds is refused
    fake = tmp_path / "fake"
    shutil.copytree(cfg.dir / "manifest.d", fake / "manifest.d")
    shutil.copytree(cfg.dir / "disc", fake / "disc")
    r0 = json.loads((fake / "manifest.d" / f"{rows[0]['episode_id']}.json").read_text())
    r0["dropped"]["dart_no_data"].append("00000")
    (fake / "manifest.d" / f"{rows[0]['episode_id']}.json").write_text(json.dumps(r0))
    with pytest.raises(SystemExit, match="left out"):
        gen.dart_rebuild(cfg.dir, idx[:1], tmp_path / "bad", built_dir=fake, pool=toy["pool"])


def test_dart_explain_sorts_each_change_into_the_kinds_the_fix_allows(toy):
    gen = toy["gen"]
    iso = D.epoch_to_iso
    o = 1_700_000_000.0 - (1_700_000_000.0 % 3600)
    lat = 180.0
    models = [{"trigger": iso(o + 600), "start": iso(o - 3600), "end": iso(o + 4 * 3600 - 60), "last_exceedance": iso(o + 600)},
              {"trigger": iso(o + 6 * 3600 + 30), "start": iso(o + 5 * 3600), "end": iso(o + 9 * 3600 - 60),
               "last_exceedance": iso(o + 6 * 3600 + 30)}]
    trig2 = o + 6 * 3600 + 30
    head = {"station": "x", "origin_utc": iso(o), "latency_s": lat, "trigger_utc": iso(o + 600)}
    fill, quarter, live, other = o + 5 * 3600 + 120, o + 5 * 3600 + 900, o + 2 * 3600, o + 7 * 3600
    fill0, quarter0 = o - 1800 + 60, o - 2700      # the first episode's own back-fill, released live by the old model
    old = dict(head, samples=[[iso(quarter0), 0.9, 1.0, iso(quarter0 + lat)], [iso(fill0), 0.95, 1.0, iso(fill0 + lat)],
                              [iso(fill), 1.0, 1.0, iso(fill + lat)], [iso(quarter), 1.1, 1.0, iso(quarter + lat)],
                              [iso(live), 1.2, 1.0, iso(live + lat)], [iso(other), 1.3, 1.0, iso(other + lat)]])
    new = dict(head, samples=[[iso(quarter0), 0.91, 15.0, iso(o)], [iso(fill0), 0.95, 1.0, iso(o + 600 + lat)],
                              [iso(fill), 1.0, 1.0, iso(trig2 + lat)], [iso(quarter), 1.05, 15.0, iso(o + 6 * 3600 + lat)],
                              [iso(live), 1.2, 1.0, iso(live + lat)], [iso(other), 1.31, 1.0, iso(other + lat)]])
    e = gen.dart_explain(old, new, models)
    assert (e["changed"], e["backfill_release"], e["fifteen_first"], e["unexplained"]) == (5, 1, 1, 1)
    assert (e["backfill_release_first"], e["fifteen_first_first"]) == (1, 1)
    assert e["old_early"] == 4 and e["new_early"] == 0 and e["outside_episodes"] == 0 and e["header_differ"] == 0
    assert e["examples"][0]["kind"] == "row" and e["examples"][0]["height_same"] is False
    assert e["trigger_changed"] == 0 and e["trigger_early"] == 0 and e["trigger_late"] == 0 and e["trigger_changes"] == []
    e = gen.dart_explain(old, dict(new, name="y"), models)
    assert e["header_differ"] == 1 and e["examples"][0]["keys"] == ["name"]
    # trigger_utc / trigger_basis: a burst-less run's trigger now the emulator's own (old None, old run start), the
    # candidate that comes first once a run's trigger moved later, a trigger no rule explains, an early trigger
    run, burst = gen.RUN_BASIS, "15-s burst"
    t1, c = o + 600, o + 5 * 3600 + 1200
    oldc = dict(old, samples=[*old["samples"], [iso(c), 1.4, 0.25, iso(c + lat)]])
    newc = dict(new, samples=[*new["samples"], [iso(c), 1.4, 0.25, iso(c + lat)]])
    cases = [(dict(old, trigger_utc=None), dict(new, trigger_utc=iso(t1), trigger_basis=run), "trigger_old_none", 0),
             (dict(old, trigger_utc=iso(o + 300), trigger_basis=run), dict(new, trigger_utc=iso(t1), trigger_basis=run),
              "trigger_old_run", 0),
             (dict(old, trigger_utc=iso(o + 300), trigger_basis=burst), dict(new, trigger_utc=iso(t1), trigger_basis=run),
              "trigger_old_burst", 0),
             (dict(oldc, trigger_utc=iso(o + 5 * 3600 + 60), trigger_basis=run),
              dict(newc, trigger_utc=iso(c), trigger_basis=burst), "trigger_old_run", 1),
             (dict(old, trigger_utc=None), dict(new, trigger_utc=iso(o + 700), trigger_basis=run), "trigger_unexplained", 1),
             (old, dict(new, trigger_utc=iso(o + 300), trigger_basis=burst), "trigger_unexplained", 0)]
    for a, b, kind, late in cases:
        e = gen.dart_explain(a, b, models)
        assert e["trigger_changed"] == 1 and e[kind] == 1 and e["header_differ"] == 0, kind
        assert e["unexplained"] == 1 + (kind == "trigger_unexplained") and e["trigger_late"] == late, kind
        assert e["trigger_next_candidate"] == (b is not new and b["trigger_utc"] == iso(c)), kind
        assert e["trigger_changes"][0]["kind"] == kind and e["trigger_changes"][0]["new_min"] == round((D.iso_to_epoch(b["trigger_utc"]) - o) / 60, 2)
    assert e["trigger_early"] == 1 and e["old_trigger_early"] == 0
    assert gen.dart_explain(dict(old, trigger_utc=iso(o + 300)), new, models)["old_trigger_early"] == 1
    # trigger_basis says "15-s burst" exactly when there is a 15-s sample at trigger_utc
    assert gen.dart_explain(oldc, dict(newc, trigger_utc=iso(c), trigger_basis=burst), models)["trigger_basis_bad"] == 0
    assert gen.dart_explain(oldc, dict(newc, trigger_utc=iso(c), trigger_basis=run), models)["trigger_basis_bad"] == 1
    assert gen.dart_explain(old, dict(new, trigger_utc=iso(t1), trigger_basis=burst), models)["trigger_basis_bad"] == 1
    assert gen.dart_explain(old, dict(new, trigger_utc=None, trigger_basis=run), models)["trigger_basis_bad"] == 1
    for k in ("unexplained", "trigger_early", "trigger_unexplained", "header_differ", "trigger_basis_bad"):
        assert not gen.dart_check_passes({k: 1}), k
    assert gen.dart_check_passes({"backfill_release": 3, "trigger_old_none": 2, "trigger_late": 1})


def test_dart_explain_live_after_gap_and_a_stored_trigger_15_s_short(toy):
    gen = toy["gen"]
    iso = D.epoch_to_iso
    o = 1_700_000_000.0 - (1_700_000_000.0 % 3600)
    lat = 180.0
    models = [{"trigger": iso(o + 600), "start": iso(o - 3600), "end": iso(o + 4 * 3600 - 60), "last_exceedance": iso(o + 600)},
              {"trigger": iso(o + 6 * 3600 + 30), "start": iso(o + 5 * 3600), "end": iso(o + 9 * 3600 - 60),
               "last_exceedance": iso(o + 6 * 3600 + 30)}]
    trig2 = o + 6 * 3600 + 30
    head = {"station": "x", "origin_utc": iso(o), "latency_s": lat, "trigger_utc": iso(o + 600), "trigger_basis": "15-s burst"}
    # after a gap: the old model held a stretch of each episode back to the next trigger's back-fill (or later);
    # the new releases it live, its own release. Released later than its own: unexplained
    a, b, c = o + 3 * 3600, o + 8 * 3600, o + 3 * 3600 + 60
    old = dict(head, samples=[[iso(a), 1.0, 1.0, iso(trig2 + lat)], [iso(b), 1.1, 1.0, iso(b + 3600)],
                              [iso(c), 1.2, 1.0, iso(trig2 + lat)]])
    new = dict(head, samples=[[iso(a), 1.0, 1.0, iso(a + lat)], [iso(b), 1.1, 1.0, iso(b + lat)],
                              [iso(c), 1.2, 1.0, iso(c + lat + 60)]])
    e = gen.dart_explain(old, new, models)
    assert (e["changed"], e["live_after_gap_first"], e["live_after_gap"], e["unexplained"]) == (3, 1, 1, 1)
    assert e["new_early"] == 0 and e["known_trigger_plus15"] == 0
    # a trigger stored on the 15-s grid may stand for a burst 15 s later (the emulator's time was < 0.5 s after it):
    # the burst-less run's trigger and its back-fill 15 s after the stored time are explained, and counted
    run = gen.RUN_BASIS
    f = o - 1800
    old = dict(head, trigger_utc=None, trigger_basis=None, samples=[[iso(f), 0.9, 1.0, iso(f + lat)]])
    new = dict(head, trigger_utc=iso(o + 615), trigger_basis=run, samples=[[iso(f), 0.9, 1.0, iso(o + 615 + lat)]])
    e = gen.dart_explain(old, new, models)
    assert (e["known_trigger_plus15"], e["trigger_old_none"], e["backfill_release_first"], e["unexplained"]) == (1, 1, 1, 0)
    assert e["trigger_late"] == 0 and e["trigger_early"] == 0 and e["new_early"] == 0
    # the stored times win a tie; 30 s later, or a stored trigger off the grid, is not explained
    assert gen.dart_explain(old, dict(new, trigger_utc=iso(o + 600), samples=[[iso(f), 0.9, 1.0, iso(o + 600 + lat)]]),
                            models)["known_trigger_plus15"] == 0
    e = gen.dart_explain(old, dict(new, trigger_utc=iso(o + 630), samples=[[iso(f), 0.9, 1.0, iso(o + 630 + lat)]]), models)
    assert e["trigger_unexplained"] == 1 and e["unexplained"] == 2
    off = [dict(models[0], trigger=iso(o + 607)), models[1]]
    new2 = dict(new, trigger_utc=iso(o + 630), samples=[[iso(f), 0.9, 1.0, iso(o + 630 + lat)]])
    e = gen.dart_explain(old, new2, off)
    assert e["known_trigger_plus15"] == 0 and e["trigger_unexplained"] == 1
    # with the burst 15 s later, a back-fill minute released at the stored time + latency is early
    g = f + 60
    e = gen.dart_explain(dict(old, samples=[*old["samples"], [iso(g), 0.95, 1.0, iso(g + lat)]]),
                         dict(new, samples=[*new["samples"], [iso(g), 0.95, 1.0, iso(o + 600 + lat)]]), models)
    assert (e["known_trigger_plus15"], e["new_early"], e["unexplained"], e["trigger_old_none"]) == (1, 1, 1, 1)
    assert gen.dart_check_passes({"live_after_gap": 3, "live_after_gap_first": 1, "known_trigger_plus15": 2})

@pytest.fixture(scope="module")
def toy_gauss(toy):
    """The toy season again, same name and seed, with gauge_noise "gauss" (docs/v2/oracle.md, "The Gaussian law")."""
    gen = toy["gen"]
    cfg = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], out=str(toy["tmp"] / "gauss"),
                          gauge_noise="gauss")
    gen.generate(cfg, 0, N_EP, 1, pool=toy["pool"])
    return {"cfg": cfg, "man": gen.merge(cfg.dir)}


def test_gauss_noise_season_stores_the_law_and_the_oracle_reads_it(toy, toy_model, toy_gauss):
    gen, cfg = toy["gen"], toy_gauss["cfg"]
    ph = gen.Physics(cfg)
    assert E.audit(cfg.dir / "root", [str(toy["cfg"].seed), toy["cat"].tag]) == []
    for row, mrow in zip(toy_gauss["man"]["episodes"], toy_model["man"]["episodes"]):
        d = json.loads((cfg.dir / row["gauge_noise"]["path"]).read_bytes())
        dm = json.loads((toy_model["cfg"].dir / mrow["gauge_noise"]["path"]).read_bytes())
        assert d["version"] == "v2-gnoise-3"
        for gid, r in d["gauges"].items():
            m, mm = r["model"], dm["gauges"][gid]["model"]
            assert m["law"] == "gauss-core-1" and "mix" not in m and len(m["lags"]["e"]) == m["p"]
            assert all(m[k] == mm[k] for k in ("p", "phi", "sigma", "mean"))       # the same fit as the v08 law
        res = O.read_result(cfg.dir / row["oracle"]["path"])
        fd = res.meta["gauge_fits"]
        assert fd["max_dphi"] == 0.0 and fd["max_dsigma_rel"] == 0.0 and fd["max_dlag_m"] == 0.0
        by = {s["sid"].split(":", 1)[1]: s for s in res.meta["streams"] if s["kind"] == "gauge"}
        assert all(by[gid]["model"] == r["model"] for gid, r in d["gauges"].items())
        # the oracle's innovations at the true wave: Gaussian with the model's sd, none beyond 6.5 sd
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        sc = gen.scenario_of(cfg, ph, row["index"], row["scenario"]["row"])
        draws = json.loads((cfg.dir / row["discrepancy"]["path"]).read_bytes())["draws"]
        ed = D.load_event_data(cfg.dir / "root", row["episode_id"])
        sts = O.streams_from_event(ed, origin, origin + 180.0, origin + 86400.0, ph.rmap, ph.site_table,
                                   ph.gauge_cols, ph.dart_noise, gauge_fits=O.stored_gauge_fits(
                                       cfg.dir / row["gauge_noise"]["path"]))
        for st in (s for s in sts if s.kind == "gauge"):
            gid = st.sid.split(":", 1)[1]
            sig = gen.gauge_signal(ph, sc, gid, st.t, origin, draws.get(gid))
            it = O.innovation_terms(st, origin)
            r = (it["u"] - np.sum(it["coef"] * sig[it["lags"]], axis=1)) / st.model["sigma"]
            if r.size >= 200:
                assert abs(np.std(r) - 1.0) < 5 / math.sqrt(2 * r.size) and np.max(np.abs(r)) < 6.5, gid


def test_rebuild_reads_the_seed_file_and_keeps_the_inputs(toy, tmp_path, monkeypatch):
    gen, cfg = toy["gen"], toy["cfg"]
    sf = tmp_path / "seeds" / "toyb.json"
    gen.new_seed_file(sf, "toyb")
    assert (sf.stat().st_mode & 0o777) == 0o600
    seed = json.loads(sf.read_text())["seed"]

    def no_draw(*a, **k):
        raise AssertionError("a rebuilt season's seed is drawn only by new_seed_file")

    monkeypatch.setattr(gen.secrets, "randbits", no_draw)
    new = gen.rebuild_config(cfg.dir, "toyb", sf, out=str(tmp_path / "toyb"))
    assert new.seed == seed != cfg.seed and new.gauge_noise == "gauss" and new.season == "toyb"
    keep = ("n", "catalogue", "store", "mode", "truth_rows", "dry_run", "dart_te", "refresh_any", "gauge_mix",
            "inputs")
    assert all(getattr(new, k) == getattr(cfg, k) for k in keep)
    gen.generate(new, 0, 1, 1, pool=toy["pool"])
    again = gen.rebuild_config(cfg.dir, "toyb", sf, out=str(tmp_path / "toyb"))
    assert again.seed == seed
    # a later build in a fresh directory (e.g. under another generator version) reads the same seed
    assert gen.rebuild_config(cfg.dir, "toyb", sf, out=str(tmp_path / "toyb-later")).seed == seed
    other = tmp_path / "seeds" / "toyb-other.json"
    other.write_text(json.dumps({"season": "toyb", "seed": seed + 1}))
    with pytest.raises(SystemExit, match="holds another seed"):
        gen.rebuild_config(cfg.dir, "toyb", other, out=str(tmp_path / "toyb"))
    with pytest.raises(SystemExit, match="not season toyc's seed file"):
        gen.rebuild_config(cfg.dir, "toyc", sf, out=str(tmp_path / "toyc"))
    c2 = tmp_path / "seeds" / "toyc.json"
    c2.write_text(json.dumps({"season": "toyc", "seed": 5}))
    with pytest.raises(SystemExit, match="belongs to another season"):
        gen.rebuild_config(cfg.dir, "toyc", c2, out=str(tmp_path / "toyb"))
    with pytest.raises(SystemExit, match="never the released one"):
        gen.rebuild_config(cfg.dir, "toy", sf, out=str(cfg.dir))


def test_a_seed_file_is_written_once_and_can_adopt_a_season_seed(toy, tmp_path):
    gen, cfg = toy["gen"], toy["cfg"]
    sf = tmp_path / "s.json"
    gen.new_seed_file(sf, "toyd")
    before = sf.read_bytes()
    with pytest.raises(SystemExit, match="drawn once"):
        gen.new_seed_file(sf, "toyd")
    assert sf.read_bytes() == before
    ad = tmp_path / "adopt.json"
    gen.new_seed_file(ad, "toy", adopt=cfg.dir)
    assert json.loads(ad.read_text()) == {"season": "toy", "seed": cfg.seed}
    with pytest.raises(SystemExit, match="another season's directory"):
        gen.new_seed_file(tmp_path / "x.json", "toye", adopt=cfg.dir)
    assert not (tmp_path / "x.json").exists()
    gen.new_seed_file(tmp_path / "p.json", "toyp", adopt=cfg.dir, adopt_season="toy")   # a pilot under a new name
    assert json.loads((tmp_path / "p.json").read_text()) == {"season": "toyp", "seed": cfg.seed}
    with pytest.raises(SystemExit, match="another season's directory"):
        gen.new_seed_file(tmp_path / "q.json", "toyq", adopt=cfg.dir, adopt_season="other")


def test_the_cli_rebuild_needs_a_seed_file(toy, tmp_path, monkeypatch, capsys):
    gen, cfg = toy["gen"], toy["cfg"]
    monkeypatch.setattr("sys.argv", ["v2_generate_season.py", "rebuild", "--from", str(cfg.dir), "--season", "toyf",
                                     "--out", str(tmp_path / "toyf")])
    with pytest.raises(SystemExit):
        gen.main()
    assert "--seed-file" in capsys.readouterr().err
    assert not (tmp_path / "toyf").exists()


@pytest.mark.parametrize("truth_rows", [0, 4])
def test_quake_row_is_the_draws_row(toy, truth_rows):
    gen, cfg = toy["gen"], toy["cfg"]
    c = replace(cfg, truth_rows=truth_rows)
    for n_blocks in (1, 7, 1000):
        for i in range(200):
            assert gen.quake_row(c, i, 10) == gen.draw(c, i, 10, n_blocks)["row"]


def test_the_quake_list_matches_the_built_season_and_holds_no_seed(toy, tmp_path):
    gen, cfg = toy["gen"], toy["cfg"]
    sf = tmp_path / "toyg.json"
    gen.new_seed_file(sf, "toyg")
    seed = json.loads(sf.read_text())["seed"]
    new = gen.rebuild_config(cfg.dir, "toyg", sf, out=str(tmp_path / "toyg"), gauge_noise="real")
    gen.generate(new, 0, 2, 1, pool=toy["pool"])
    lst = gen.quake_list(cfg.dir, "toyg", sf, 3)
    assert [e["index"] for e in lst["episodes"]] == [0, 1, 2] and lst["source_season"] == "toy"
    text = gen.E.dumps(lst).decode()
    assert str(seed) not in text and "seed" not in text
    for i in (0, 1):
        sc = json.loads((new.dir / "manifest.d" / f"{gen.episode_id('toyg', seed, i)}.json").read_text())["scenario"]
        e = lst["episodes"][i]
        assert (sc["row"], sc["catalogue_index"], sc["mw"]) == (e["row"], e["catalogue_index"], e["mw"])
    r = gen.check_quake_list(lst, new.dir)
    assert r == {"same": 2, "differ": [], "missing": [2]}
    bad = json.loads(json.dumps(lst))
    bad["episodes"][1]["mw"] += 0.1
    assert gen.check_quake_list(bad, new.dir)["differ"] == [1]
    with pytest.raises(SystemExit, match="not the season's catalogue"):
        gen.quake_list(cfg.dir, "toyg", sf, 3, catalogue=str(toy["store"]))


