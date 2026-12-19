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


def test_dart_just_west_of_the_grid_edge_is_placed_inside():
    d = 0.2
    z = np.full((20, 30), -4000.0)                     # all water: the west edge column is wet
    g = Grid(z=z, lon0=150.0, lat0=40.0, d=d)
    model = LinearSWE(g)
    st, note = greens._locate_dart(model, "w", 42.0, 150.0 - 0.3)       # 1.5 cells west of the edge
    assert st is not None and st.i == 0 and st.j == 10 and "west of the grid" in note
    assert abs(st.offset_km - faults.gc_km(42.0, 149.7, 42.0, 150.0)) < 1e-6
    assert model.locate("w", 42.0, 150.0 - 0.3) is None                # the plain index wraps it away
    st, note = greens._locate_dart(model, "far", 42.0, 150.0 - 12.0)    # far outside: still outside
    assert st is None and note is None
    st, note = greens._locate_dart(model, "in", 42.0, 151.0)            # inside: unchanged
    assert note is None and (st.j, st.i) == (model.locate("in", 42.0, 151.0).j, model.locate("in", 42.0, 151.0).i)


def test_committed_receivers_include_the_real_day_darts():
    for grid in ("pacific_4m", "pacific_4m_c2"):
        rec = json.loads((greens.DATA_GREENS / f"receivers_{grid}.json").read_text())["receivers"]
        stations = {r["station"] for r in rec if r["kind"] == "dart"}
        assert {"21346", "21347", "21348", "46451", "46452", "56001"} <= stations
