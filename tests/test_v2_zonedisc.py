"""Catalogue rows with their own zone discrepancy (zonedisc) on SYNTHETIC toy inputs: a row's draws depend only on
(catalogue seed, catalogue index, station); its outcomes are V1's truth of its perturbed series; the world's zone
gauges carry the truth row's draws; the oracle reads zone gauges with each row's own series (exact tables); one nested
pass equals separate oracles on the first N rows; staged enumeration without pruning equals the plain one."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fixtures import v2_season_toy as T

from tsunamisim_core import data as D
from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R
from tsunamisim_v2 import zonedisc as ZD

N_CAT = 12
TRUTH_ROWS = 6
N_EP = 3


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v2zonedisc")
    store, darts = T.make_store(tmp / "greens.npz")
    gen = T.load_script("v2_generate_season")
    disc_path = gen.DEFAULT_INPUTS["discrepancy"]
    cat = T.make_catalogue(store, tmp / "cat.npz", n=N_CAT, zone_disc=disc_path)
    cfg = T.season_config(gen, tmp, tmp / "cat.npz", store, truth_rows=TRUTH_ROWS)
    pool = T.ToyPool(darts)
    gen.generate(cfg, 0, N_EP, 1, pool=pool)
    man = gen.merge(cfg.dir)
    ph = gen.Physics(cfg)
    return {"tmp": tmp, "gen": gen, "cfg": cfg, "cat": cat, "pool": pool, "man": man, "ph": ph, "store": store}


def test_a_rows_draws_do_not_depend_on_the_other_rows(toy):
    ph, cat = toy["ph"], toy["cat"]
    zd = cat.meta["zone_disc"]
    assert zd["version"] == ZD.VERSION and zd["series_shape"] == [N_CAT, len(ph.zones), ZD.SERIES_MIN]
    assert len({ZD.row_seed(99, i, "a") for i in range(50)} | {ZD.row_seed(99, 0, "b"), ZD.row_seed(98, 0, "a")}) == 52
    # rows 3..5 built on their own: the same draws, series and outcomes as in the 12-row catalogue
    sc = {"mw": cat.mw[3:6], "index": cat.index[3:6], "indptr": cat.indptr[3:7] - cat.indptr[3],
          "units": cat.units[cat.indptr[3]:cat.indptr[6]], "slip_m": cat.slip[cat.indptr[3]:cat.indptr[6]]}
    etas = np.tile(np.array([3600.0 + 60.0 * (7 * ph.store.ids["gauge"].index(z["gauge"]) % 300)
                             for z in ph.zones]), (3, 1))
    out, series, info = ZD.outcomes(ph.store, ph.zones, sc, etas, cat.eps[3:6, :len(ph.zones)], ph.site_table,
                                    ph.disc["gauge"], 99)
    assert np.array_equal(series, ph.zs.series[3:6])
    assert np.array_equal(info["first"], ph.zs.first[3:6])
    assert np.array_equal(np.stack([out["H2"], out["Z"], out["Z"]], axis=-1).astype(float), cat.Y[3:6])
    assert np.array_equal(out["T_z"].astype(float), cat.T_z[3:6])
    # the draws perturb: the stored series is not the unperturbed one
    u, s = cat.scenario_slip(4)
    x = ZD.zone_series(ph.store, ph.zones, u, s)
    assert not np.allclose(series[1], x[:, :ZD.SERIES_MIN])
    d = ZD.row_draws(x, ph.zones, ph.disc["gauge"], 99, int(cat.index[4]))
    assert np.allclose(series[1], ZD.perturbed(x, ph.zones, d)[:, :ZD.SERIES_MIN], rtol=1e-6, atol=1e-9)


def test_world_zone_gauges_carry_the_truth_rows_draws(toy):
    gen, cfg, pool, ph, cat = toy["gen"], toy["cfg"], toy["pool"], toy["ph"], toy["cat"]
    root = cfg.dir / "root"
    zg = {z["gauge"] for z in ph.zones}
    for row in toy["man"]["episodes"]:
        r = row["scenario"]["row"]
        assert r < TRUTH_ROWS
        origin = D.iso_to_epoch(row["real_day"]["origin_utc"])
        assert D.load_truth(root, row["episode_id"]) == json.loads(
            json.dumps(O.catalogue_truth(cat, r, origin, row["episode_id"])))
        sc = gen.scenario_of(cfg, ph, row["index"], r)
        x = ZD.zone_series(ph.store, ph.zones, sc["units"], sc["slip"])
        want = ZD.row_draws(x, ph.zones, ph.disc["gauge"], 99, int(cat.index[r]))
        draws = json.loads((cfg.dir / row["discrepancy"]["path"]).read_bytes())["draws"]
        ed = D.load_event_data(root, row["episode_id"])
        n_zone = 0
        for gid, g in ed.gauges.items():
            if gid not in zg:
                continue
            n_zone += 1
            assert json.loads(json.dumps(want[gid])) == draws[gid]
            rec = pool.gauge(T.BLOCK, gid, origin)
            sig = gen.gauge_signal(ph, sc, gid, g.t, origin, want[gid])
            ok = np.isfinite(rec["raw"])
            q = R.native_quantum(np.asarray(E._r3(rec["raw"][g.t < origin]), np.float64))
            sq = R.quantise_signal(sig, q)                  # finding 3: the signal on the record's native lattice
            assert np.max(np.abs(g.raw[ok] - (rec["raw"][ok] + sq[ok]))) <= 5e-4 + 1e-9
        assert n_zone > 0


def test_oracle_reads_zone_gauges_with_each_rows_series(toy):
    sd, ph = toy["cfg"].dir, toy["ph"]
    zg = {z["gauge"] for z in ph.zones}
    for row in toy["man"]["episodes"]:
        res = O.read_result(sd / row["oracle"]["path"])
        assert res.meta["tables"] == "exact" and res.meta["zone_disc"] == ZD.VERSION
        zone_terms = [q for q in res.meta["stream_terms"] if q.get("zone_disc")]
        assert {q["sid"].split(":", 1)[1] for q in zone_terms} == {s["sid"].split(":", 1)[1]
                                                                   for s in res.meta["streams"]
                                                                   if s["kind"] == "gauge"} & zg


def _episode(toy, k=0):
    gen, cfg = toy["gen"], toy["cfg"]
    row = toy["man"]["episodes"][k]
    ed = gen.load_event(cfg.dir / "root", row["event_row"])
    return ed, float(ed.origin)


def test_zone_gauge_terms_are_the_plain_terms_of_the_rows_series(toy):
    """With every row's kept series set to its unperturbed series, the zone gauge terms are the oracle's plain AR
    terms (``station_loglik_increments``) for those gauges. Quantised (finding 3) the two agree when the series are
    float64; the catalogue keeps them as float32, whose rounding can move a sample across a lattice cell (one entry
    in 17,244 here), so the float32 comparison is made on the unquantised terms."""
    ph, cat = toy["ph"], toy["cat"]
    ed, origin = _episode(toy)
    grid = O.episode_grid(origin, origin + 180.0, origin + 86400.0)
    streams = O.streams_from_event(ed, origin, origin + 180.0, origin + 86400.0, ph.rmap, ph.site_table,
                                   ph.gauge_cols, ph.dart_noise)
    zone_st, other = O.split_streams(cat, streams)
    assert zone_st and other and len(zone_st) + len(other) == len(streams)
    assert all(st.quantum is not None for st in zone_st)
    for dtype, quantised in ((np.float32, False), (np.float64, True)):
        sts = zone_st if quantised else [dataclasses.replace(st, quantum=None) for st in zone_st]
        ser = np.stack([ZD.zone_series(ph.store, ph.zones, *cat.scenario_slip(i))[:, :ZD.SERIES_MIN]
                        for i in range(cat.n)]).astype(dtype)
        nz = ser != 0
        fake = SimpleNamespace(series=ser, first=np.where(nz.any(axis=2), np.argmax(nz, axis=2), ZD.SERIES_MIN),
                               stations=ph.zs.stations, series_min=ZD.SERIES_MIN)
        got, _ = O.zone_gauge_loglik(cat, fake, np.arange(cat.n), sts, origin, grid)
        want, _ = O.station_loglik_increments(cat, ph.store, sts, origin, grid)
        assert np.abs(want).max() > 1.0
        assert np.allclose(got, want, rtol=1e-4, atol=1e-6 * np.abs(want).max())


def test_nested_oracles_equal_separate_ones_and_staging_changes_nothing(toy):
    ph, cat = toy["ph"], toy["cat"]
    ed, origin = _episode(toy, 1)
    args = (ed, ed.comcat, ph.ms, ph.rmap, ph.site_table, ph.gauge_cols, ph.dart_noise, origin + 180.0,
            origin + 86400.0)
    kw = {"layer": ph.layer, "disc": ph.disc, "zs": ph.zs}
    nested, _ = O.run_episode_nested(cat, ph.store, *args, sizes=[TRUTH_ROWS, N_CAT], **kw)
    alone = O.run_episode(cat.subset(np.arange(TRUTH_ROWS)), ph.store, *args, **kw)
    whole = O.run_episode(cat, ph.store, *args, **kw)
    for a, b in ((nested[TRUTH_ROWS], alone), (nested[N_CAT], whole)):
        for k in (*O.TABLE_KEYS, "ess"):
            assert np.allclose(a.tables[k], b.tables[k], rtol=1e-6, atol=1e-7), k
    staged, log = O.run_episode_nested(cat, ph.store, *args, sizes=[TRUTH_ROWS, N_CAT], prune_nats=1e300, **kw)
    assert len(log) == len(O.STAGES_MIN) + 1 and all(q["kept"][str(N_CAT)] == N_CAT for q in log)
    for n in (TRUTH_ROWS, N_CAT):
        for k in (*O.TABLE_KEYS, "ess"):
            assert np.allclose(staged[n].tables[k], nested[n].tables[k], rtol=1e-6, atol=1e-7), (n, k)
    pruned, plog = O.run_episode_nested(cat, ph.store, *args, sizes=[TRUTH_ROWS, N_CAT], prune_nats=40.0, **kw)
    assert plog[-1]["kept"][str(N_CAT)] <= N_CAT
    for n in (TRUTH_ROWS, N_CAT):
        for k in O.TABLE_KEYS:
            assert np.allclose(pruned[n].tables[k], nested[n].tables[k], atol=1e-6), (n, k)


def test_physics_refuses_a_world_whose_discrepancy_differs_from_the_catalogues(toy, tmp_path):
    gen = toy["gen"]
    p = Dz.load_params(gen.DEFAULT_INPUTS["discrepancy"])
    doc = json.loads(json.dumps(p["doc"]))
    doc["params"]["gauge"]["c0"] = float(doc["params"]["gauge"]["c0"]) + 0.1
    other = tmp_path / "disc.json"
    other.write_text(json.dumps(doc))
    cfg = T.season_config(gen, toy["tmp"], toy["tmp"] / "cat.npz", toy["store"], out=str(tmp_path / "s"))
    cfg.inputs = {**cfg.inputs, "discrepancy": str(other)}
    with pytest.raises(SystemExit, match="zone discrepancy"):
        gen.Physics(cfg)
