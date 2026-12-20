"""V2 unit-source Green's functions on a small synthetic basin: superposition, unit files (atomic, idempotent),
the store's sums, the gates' arithmetic."""

import json
from dataclasses import replace

import numpy as np
import pytest

from tsunamisim_v2 import faults, greens, hindcast
from tsunamisim_v2.swe import Grid, LinearSWE


@pytest.fixture(scope="module")
def basis():
    return faults.load_basis("kuril_kamchatka")


@pytest.fixture(scope="module")
def basin():
    """A flat 4000 m basin at 0.2 deg over 150-162 E, 44-52 N with a land rim, so unit sources of columns 40-50
    (off the central Kurils) lie well inside it."""
    d = 0.2
    nx, ny = 60, 40
    z = np.full((ny, nx), -4000.0)
    z[0, :] = z[-1, :] = 50.0
    z[:, 0] = z[:, -1] = 50.0
    return Grid(z=z, lon0=150.0 + d / 2, lat0=44.0 + d / 2, d=d)


def receivers_on(model: LinearSWE, pts):
    out = []
    for n, (la, lo) in enumerate(pts):
        st = model.locate(f"r{n}", la, lo)
        out.append({"id": f"r{n}", "kind": "dart", "station": f"r{n}", "lat": la, "lon": lo, "j": st.j, "i": st.i,
                    "depth_m": st.depth_m, "offset_km": st.offset_km})
    return out


def test_superposition_on_synthetic_basin(basis, basin):
    units = [basis.index(r, c) for c in (44, 45) for r in (0, 3)]
    for k in units:   # the test basin must contain the sources' boxes
        u = basis.sources[k]
        assert 151 < u.lon < 161 and 45 < u.lat < 51
    model = LinearSWE(basin, coriolis=True, speed_factor=0.985)
    rec = receivers_on(model, [(46.0, 157.0), (49.0, 154.0), (47.5, 159.5)])
    hours = 1.0
    series = []
    for k in units:
        js, is_, f = greens.unit_uplift(basis.sources[k], basin, 1.0)
        eta0 = np.zeros((basin.ny, basin.nx))
        eta0[js, is_] = f
        _, s, _ = greens.run_source(model, eta0, rec, hours)
        series.append(s)
    slip = np.zeros(basis.n)
    slip[units] = [2.0, 5.0, 1.5, 7.0]
    eta0 = greens.composite_eta0(basis, slip, basin, 1.0)
    _, direct, _ = greens.run_source(model, eta0, rec, hours)
    sup = sum(slip[k] * s for k, s in zip(units, series, strict=True))
    res = greens.superposition_check(direct, sup, [r["id"] for r in rec], min_peak=1e-4)
    assert res["pass"] and res["max_rel_err"] < 1e-9


def test_unit_files_atomic_and_idempotent(tmp_path):
    cfg = greens.GreensConfig(hours=1.0)
    meta = greens.unit_meta(cfg, "b" * 64, "g" * 64, "r" * 64, 7)
    p = greens.unit_path(tmp_path, 7)
    assert not greens.unit_done(p, meta)
    greens.write_unit(p, np.ones((3, cfg.n_out())), {**meta, "run": {"wall_s": 1.0}})
    assert greens.unit_done(p, meta)
    assert not list(tmp_path.glob("*.tmp"))
    eta, m = greens.read_unit(p)
    assert eta.dtype == np.float32 and eta.shape == (3, 61) and m["unit"] == 7
    # where the grid lies does not matter (its hash does); other settings do
    assert greens.unit_done(p, greens.unit_meta(replace(cfg, grid_path="/elsewhere.npz"), "b" * 64, "g" * 64,
                                                "r" * 64, 7))
    assert not greens.unit_done(p, greens.unit_meta(replace(cfg, hours=2.0), "b" * 64, "g" * 64, "r" * 64, 7))
    assert not greens.unit_done(p, greens.unit_meta(cfg, "x" * 64, "g" * 64, "r" * 64, 7))
    # the basis is identified by its hash as well: a unit written before the basis option existed (no "basis" key)
    # and one written under another file name of the same basis count as done
    old_style = {**meta, "config": {k: v for k, v in meta["config"].items() if k != "basis"}}
    greens.write_unit(p, np.ones((3, cfg.n_out())), old_style)
    assert greens.unit_done(p, greens.unit_meta(replace(cfg, basis="renamed"), "b" * 64, "g" * 64, "r" * 64, 7))
    p.write_bytes(b"truncated")
    assert not greens.unit_done(p, meta)


def test_pack_and_store(tmp_path, basis):
    cfg = greens.GreensConfig(hours=0.05, out_dt_s=60.0)      # 4 samples
    small = faults.Basis(config=basis.config, sources=basis.sources[:3], n_rows=3, n_cols=1)
    rec = [{"id": "dart:a", "kind": "dart"}, {"id": "g1", "kind": "gauge"}, {"id": "zone:Z", "kind": "zone"}]
    rng = np.random.default_rng(1)

    def want(k):
        return greens.unit_meta(cfg, "b", "g", "r", k)

    for k in range(3):
        greens.write_unit(greens.unit_path(tmp_path, k), rng.normal(size=(3, cfg.n_out())), want(k))
    info = greens.pack(cfg, small, rec, tmp_path, tmp_path / "greens.npz", want)
    st = greens.GreensStore(tmp_path / "greens.npz")
    assert st.n_src == 3 and st.ids["gauge"] == ["g1"] and st.G["dart"].shape == (3, 1, 4)
    s = np.array([1.5, 0.0, -2.0])
    dense = st.series(s, "dart")
    sparse = st.series_sparse([0, 2], [1.5, -2.0], "dart")
    assert np.allclose(dense, sparse, atol=1e-12, rtol=0)
    assert np.allclose(st.batch(s[None], "dart")[0], dense, atol=1e-5)
    assert info["n_units"] == 3 and len(info["sha256"]) == 64
    # a stale unit stops the pack
    greens.write_unit(greens.unit_path(tmp_path, 1), np.zeros((3, cfg.n_out())), greens.unit_meta(cfg, "x", "g", "r", 1))
    with pytest.raises(FileNotFoundError):
        greens.pack(cfg, small, rec, tmp_path, tmp_path / "g2.npz", want)


def test_dart_window_peak_and_projection_check():
    t = np.arange(24 * 60, dtype=float)
    x = np.where(t > 100, 0.05 * np.sin((t - 100) / 8.0), 0.0) * np.exp(-np.maximum(t - 100, 0) / 300.0)
    pk, on = greens.dart_window_peak(x, len(t))
    assert on is not None and 100 < on < 110 and abs(pk - np.max(np.abs(x))) < 1e-12
    res = greens.projection_check(x[None, :], 1.03 * x[None, :], ["dart:1"])
    assert res["pass"] and abs(res["darts"][0]["ratio"] - 1.03) < 1e-9
    res = greens.projection_check(x[None, :], 1.06 * x[None, :], ["dart:1"])
    assert not res["pass"] and not res["restated"]["pass"]         # median 6 % off


def test_projection_restated_reading():
    """Decision 17: median within 2 % and >= 90 % of DARTs within 10 %."""
    rows = [{"ratio": 1.0}] * 18 + [{"ratio": 0.92}, {"ratio": 0.85}]
    r = greens.projection_restated(rows)
    assert r["pass"] and r["n_within_10pct"] == 19 and r["share_within_10pct"] == 0.95
    assert not greens.projection_restated(rows[:16] + [{"ratio": 0.85}] * 4)["pass"]     # 80 % within 10 %
    assert not greens.projection_restated([{"ratio": 0.97}] * 20)["pass"]                # median 3 % off
    assert not greens.projection_restated([])["pass"]


def test_receiver_ids_and_hash():
    rec = json.loads((greens.DATA_GREENS / "receivers_pacific_4m.json").read_text())
    ids = [r["id"] for r in rec["receivers"]]
    assert len(ids) == len(set(ids)) == rec["n"]
    kinds = [r["kind"] for r in rec["receivers"]]
    assert kinds == sorted(kinds, key=greens.KINDS.index)
    assert sum(k == "zone" for k in kinds) == 46
    assert greens.receivers_hash(rec["receivers"]) == greens.receivers_hash(json.loads(json.dumps(rec["receivers"])))
    assert hindcast.SOLVER_VERSION


def test_basis_option_names_the_store():
    cfg = greens.GreensConfig(coarsen=2)
    assert cfg.basis_name() == "kuril_kamchatka" and cfg.tag() == "kuril_kamchatka_pacific_4m_c2_36h"
    r14 = replace(cfg, basis="kuril_kamchatka_r14")
    assert r14.tag() == "kuril_kamchatka_r14_pacific_4m_c2_36h"
    b7, b14 = faults.load_basis(), faults.load_basis("kuril_kamchatka_r14")
    assert (b7.n_rows, b14.n_rows, b7.n_cols, b14.n_cols) == (7, 14, 86, 86)
    # the 14-row basis halves every row of the 7-row one
    for c in (0, 43, 85):
        for r in range(7):
            u, a, b = b7.sources[b7.index(r, c)], b14.sources[b14.index(2 * r, c)], b14.sources[b14.index(2 * r + 1, c)]
            assert abs(u.width_km - a.width_km - b.width_km) < 1e-3
            assert abs(u.length_km - 0.5 * (a.length_km + b.length_km)) < 0.05
    bg = _load_script("v2_build_greens")
    assert bg.composite_rows(b7) == range(5) and bg.composite_rows(b14) == range(10)
    s7 = bg.composite_slip(b7)
    assert np.count_nonzero(s7) == 60 and np.count_nonzero(bg.composite_slip(b14)) == 120


def _load_script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, faults.REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _open_basin():
    """All water, 20 x 30 cells of 0.2 deg from (40 N, 150 E): the cell-face extent is 149.9-155.9 E, 39.9-43.9 N."""
    return LinearSWE(Grid(z=np.full((20, 30), -4000.0), lon0=150.0, lat0=40.0, d=0.2))


def test_a_point_west_of_the_edge_column_centre_is_placed_only_inside_the_extent():
    model = _open_basin()
    ocean = greens.ocean_mask(model)
    # 0.3 cell west of the edge column's centre: inside the extent (cell 0); M1's index wraps it 360 degrees away
    assert greens.in_extent(model.grid, 42.0, 150.0 - 0.06) and model.locate("w", 42.0, 150.0 - 0.06) is None
    st = greens.locate_ocean(model, ocean, "w", 42.0, 150.0 - 0.06)
    assert (st.j, st.i) == (10, 0) and abs(st.offset_km - faults.gc_km(42.0, 149.94, 42.0, 150.0)) < 1e-9
    # 0.7 cell west: outside the extent, not placed (no clamping, no search past the edge), on every side
    for la, lo in ((42.0, 150.0 - 0.14), (39.86, 152.0), (43.94, 152.0), (42.0, 155.0 + 0.94)):
        assert not greens.in_extent(model.grid, la, lo)
        assert greens.locate_ocean(model, ocean, "x", la, lo) is None
        assert greens.place(model, ocean, "x", la, lo) == (None, greens.OUTSIDE_EXTENT)
    assert model.locate("n", 43.94, 152.0) is not None          # M1's locate searches past the northern edge
    # inside, away from the edges: exactly M1's cell
    a, b = greens.locate_ocean(model, ocean, "in", 42.0, 151.0), model.locate("in", 42.0, 151.0)
    assert (a.j, a.i, a.offset_km) == (b.j, b.i, b.offset_km)


def test_a_cell_on_or_next_to_an_open_edge_is_not_placed():
    model = _open_basin()
    ocean = greens.ocean_mask(model)
    assert greens.EDGE_MARGIN_CELLS == 2
    for la, lo, cell in ((42.0, 150.0 - 0.06, (10, 0)), (42.0, 150.2, (10, 1)), (40.0, 152.0, (0, 10)),
                         (43.6, 152.0, (18, 10)), (42.0, 155.8, (10, 29))):
        st, why = greens.place(model, ocean, "e", la, lo)
        assert why == greens.AT_OPEN_EDGE and (st.j, st.i) == cell
    st, why = greens.place(model, ocean, "ok", 42.0, 150.4)       # two cells in: placed
    assert why is None and (st.j, st.i) == (10, 2)
    shut = LinearSWE(model.grid, open_boundary=False)              # no open edge, no margin
    assert greens.edge_cells(shut, 10, 0) is None


def test_committed_receivers_drop_56001_at_the_edge_and_keep_the_atlantic_darts_out():
    """56001 lies in the western edge column at 4' and 8' and is listed under outside (it stays a real-day pool
    station; the oracle's dart_receiver then finds no row for it). The Atlantic DARTs north of Puerto Rico stay under
    "Atlantic basin", before any placement."""
    atlantic = {"41420", "41424", "41425", "42407", "42408", "42409", "44402", "41421"}
    for grid, n, cell in (("pacific_4m", 239, [719, 0]), ("pacific_4m_c2", 219, [359, 0])):
        f = json.loads((greens.DATA_GREENS / f"receivers_{grid}.json").read_text())
        stations = {r["station"] for r in f["receivers"] if r["kind"] == "dart"}
        assert f["n"] == len(f["receivers"]) == n and f["counts"]["zone"] == 46 and f["counts"]["gauge"] == 62
        assert {"21346", "21347", "21348", "46451", "46452"} <= stations and "56001" not in stations
        edge = [o for o in f["outside"] if o["reason"] == greens.AT_OPEN_EDGE]
        assert [(o["station"], o["cell"]) for o in edge] == [("56001", cell)]
        assert not stations & atlantic
        out_atl = {o["station"]: o["reason"] for o in f["outside"] if o.get("station") in atlantic}
        assert set(out_atl) == atlantic and set(out_atl.values()) == {"Atlantic basin"}
        assert all("note" not in r for r in f["receivers"])
        assert f["placement"]["edge_margin_cells"] == greens.EDGE_MARGIN_CELLS


def test_prune_drops_the_receivers_the_file_no_longer_holds():
    rec = [{"id": "dart:a:1:1", "kind": "dart"}, {"id": "dart:c:3:3", "kind": "dart"}, {"id": "g1", "kind": "gauge"},
           {"id": "zone:Z", "kind": "zone"}]
    G = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    arrays = {"G_dart": G, "ids_dart": np.array(["dart:a:1:1", "dart:b:2:0", "dart:c:3:3"]),
              "G_gauge": G[:, :1], "ids_gauge": np.array(["g1"]), "G_zone": G[:, 2:], "ids_zone": np.array(["zone:Z"]),
              "t_s": np.arange(4.0)}
    out, removed = greens.prune_arrays(arrays, rec)
    assert removed == ["dart:b:2:0"] and list(out["ids_dart"]) == ["dart:a:1:1", "dart:c:3:3"]
    assert np.array_equal(out["G_dart"], G[:, [0, 2]]) and np.array_equal(out["G_gauge"], arrays["G_gauge"])
    old_ids = ["dart:a:1:1", "dart:b:2:0", "dart:c:3:3", "g1", "zone:Z"]
    eta = np.arange(5.0)[:, None] * np.ones(4)
    assert np.array_equal(greens.prune_rows(eta, old_ids, rec)[:, 0], [0.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        greens.prune_arrays(arrays, rec + [{"id": "dart:new:9:9", "kind": "dart"}])     # not in the pack
    with pytest.raises(ValueError):
        greens.prune_arrays(arrays, [rec[1], rec[0]] + rec[2:])                            # another order


# ------------------------------------------------------------------ receiver placement: ocean-connected cells

def _pond_grid():
    """A 4000 m ocean open on every edge, a land block in the middle holding a 2-cell pond (60 m deep), and a deeper
    (6000 m) basin on the east edge walled off from the ocean."""
    d = 0.1
    z = np.full((30, 40), -4000.0)
    z[10:20, 10:20] = 20.0                 # land
    z[14, 14:16] = -60.0                   # the pond, inside the land
    z[:, 34] = 20.0                        # wall
    z[:, 35:] = -6000.0                    # walled-off deep basin on the east edge
    return Grid(z=z, lon0=150.0, lat0=40.0, d=d)


def test_ocean_rule_skips_a_pond_and_seeds_in_the_largest_edge_component():
    g = _pond_grid()
    model = LinearSWE(g)
    comps = greens.wet_components(model)
    ocean = greens.ocean_mask(model, comps)
    j, i = greens.ocean_seed(model, comps)
    assert i < 34 and model.h[j, i] == 4000.0          # not the deeper walled-off basin: the largest component
    assert not ocean[14, 14] and not ocean[:, 35:].any() and ocean[0, 0]
    lat, lon = 40.0 + 14 * 0.1, 150.0 + 14.4 * 0.1     # on the pond
    old = model.locate("g", lat, lon)
    new = greens.locate_ocean(model, ocean, "g", lat, lon)
    assert (old.j, old.i) == (14, 14) and ocean[new.j, new.i] and new.offset_km > old.offset_km
    mv = greens._moved(model, comps, old, new)
    assert mv["from"] == [14, 14] and mv["from_component_cells"] == 2 and "not connected to the open ocean" in mv["note"]
    # a receiver in open water is placed exactly as by M1's rule
    o2, n2 = model.locate("w", 40.5, 150.5), greens.locate_ocean(model, ocean, "w", 40.5, 150.5)
    assert (o2.j, o2.i, o2.offset_km) == (n2.j, n2.i, n2.offset_km) and greens._moved(model, comps, o2, n2) is None
    r = {"id": "g", "kind": "gauge", "lat": lat, "lon": lon, "j": new.j, "i": new.i, "depth_m": new.depth_m,
         "offset_km": new.offset_km, "moved": mv}
    back = greens.superseded_receivers([r])[0]
    assert (back["j"], back["i"]) == (14, 14) and "moved" not in back and "moved" in r


def _avacha():
    a = hindcast.read_npz(greens.DATA_GREENS / "avacha_bay_crop_pacific_4m.npz")
    g = Grid(z=a["z"].astype(np.float64), lon0=a["lon0"].item(), lat0=a["lat0"].item(), d=a["d"].item())
    return LinearSWE(g), a["j0"].item(), a["i0"].item()


def test_petropavlovsk_is_read_outside_the_cut_off_avacha_bay_remnant_at_4m():
    """At 4' the nearest wet cell to the Petropavlovsk gauge (M1's rule) is one of 3 wet cells of Avacha Bay that the
    grid cuts off from the ocean: no tsunami reaches it, and the 4' store first sampled it (RU-KAMCHATKA's truth was
    zero). On a 41 x 41 crop of the 4' grid around the bay (the remnant is cut off within the crop too), the ocean
    rule reads the gauge 13.5 km away, outside the remnant, at the cell the committed receivers file holds."""
    model, j0, i0 = _avacha()
    comps = greens.wet_components(model)
    ocean = greens.ocean_mask(model, comps)
    rec = {r["id"]: r for r in json.loads((greens.DATA_GREENS / "receivers_pacific_4m.json").read_text())["receivers"]}
    petr = rec["ioc:petr"]
    old = model.locate("ioc:petr", petr["lat"], petr["lon"])
    assert (old.j + j0, old.i + i0) == (1725, 728)
    assert not ocean[old.j, old.i] and comps[1][comps[0][old.j, old.i]] == 3          # M1's rule: the remnant
    new = greens.locate_ocean(model, ocean, "ioc:petr", petr["lat"], petr["lon"])
    assert (new.j + j0, new.i + i0) == (1724, 732) and abs(new.offset_km - 13.473) < 1e-3
    for rid in ("ioc:petr", "zone:RU-KAMCHATKA"):
        r = rec[rid]
        assert (r["j"], r["i"]) == (1724, 732) and r["moved"]["from"] == [1725, 728]
        assert ocean[r["j"] - j0, r["i"] - i0]


GRID_4M = hindcast.DEFAULT_GRID


@pytest.mark.skipif(not GRID_4M.exists(), reason="needs raw/v2/grids/pacific_4m.npz")
@pytest.mark.parametrize("coarsen, moved", [(1, {"coops:9459881", "ioc:petr", "zone:RU-KAMCHATKA"}),
                                            (2, {"coops:9462620"})])
def test_committed_receivers_are_the_ocean_rule_on_the_grid(coarsen, moved):
    """Every committed receiver lies in its grid's ocean-connected water, the files are exactly what the rule builds,
    and the receivers the rule moved are the ones reported (3 at 4', Unalaska at 8')."""
    cfg = greens.GreensConfig(coarsen=coarsen)
    model = greens.make_model(cfg)
    ocean = greens.ocean_mask(model)
    committed = json.loads((greens.DATA_GREENS / f"receivers_{cfg.grid_tag()}.json").read_text())
    assert all(ocean[r["j"], r["i"]] for r in committed["receivers"])
    assert {r["id"] for r in committed["receivers"] if "moved" in r} == moved
    built = greens.build_receivers(model)
    assert built["receivers"] == committed["receivers"] and built["outside"] == committed["outside"]
    assert built["placement"] == committed["placement"]
