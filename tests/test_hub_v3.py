"""The 0.3.0 release path (scripts/hub_*.py with hub/v3): the seismograms' format and terms, whose are published, the
refusals of a release build, the replay's seismic block, and the placeholder list. Everything runs on STAND-IN data."""

from __future__ import annotations

import inspect
import io
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest
from fixtures import v2_season_toy as T

SEED = str(inspect.signature(T.season_config).parameters["seed"].default)        # the toy season's made-up seed
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mods():
    names = ("hub_seismic", "hub_seasons", "hub_dataset_v2", "hub_space_v2", "hub_placeholders", "hub_standin")
    return {n: T.load_script(n) for n in names}


@pytest.fixture(scope="module")
def standin(tmp_path_factory, mods):
    out = tmp_path_factory.mktemp("v3") / "standin"
    return {"dir": out, **mods["hub_standin"].build(out)}


def config(mods, standin, path: Path, release=False, runs=None, **season):
    cfg = json.loads((ROOT / "hub" / "v3" / "dryrun.json").read_text())
    cfg.update(release=release, dry_run=not release)
    cfg["seasons"][0].update({"dir": standin["season"], **season})
    cfg["seasons"][0]["model_runs"][0]["dir"] = str(runs or standin["runs"])
    path.write_text(json.dumps(cfg))
    return mods["hub_seasons"].load_config(path, allow_placeholders=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory, mods, standin):
    d = tmp_path_factory.mktemp("built")
    cfg = config(mods, standin, d / "c.json")
    mods["hub_dataset_v2"].build(cfg, d / "dataset", allow_placeholders=True, with_data=False, quiet=True)
    mods["hub_space_v2"].build(cfg, d / "space", quiet=True, allow_placeholders=True)
    return d


# ---------------------------------------------------------------- the format

def _traces(rng, S):
    """Traces that pick every predictor order, with the int32 extremes, gaps and empty traces among them."""
    t = np.arange(4000, dtype=np.float64)
    walk = np.cumsum(rng.integers(-50, 51, t.size))
    ends = np.array([-2**31, 2**31 - 1, 0, -1, 1, S.GAP, 2**31 - 1, -2**31, S.GAP, S.GAP], np.int32)
    gappy = np.rint(3e4 * np.sin(t / 40.0)).astype(np.int64)
    gappy[100:350] = S.GAP
    gappy[-7:] = S.GAP
    out = [np.zeros(0, np.int64), ends.astype(np.int64), rng.integers(-2**31, 2**31, 5000),
           rng.integers(-1000, 1001, 3000), walk, np.cumsum(walk), np.rint(2e6 * np.sin(t / 300.0) + rng.normal(0, 0.3, t.size)),   # smooth: 3-4
           np.rint(1e-5 * t**3 - 0.2 * t**2), np.zeros(0, np.int64), gappy,
           np.full(9, 2**31 - 1), np.array([S.GAP]), np.rint(1e9 * np.sin(t / 7.0))]
    return [np.asarray(x).astype(np.int64).clip(-2**31, 2**31 - 1).astype(np.int32) for x in out]


def test_samples_round_trip_exactly(mods):
    S = mods["hub_seismic"]
    tr = _traces(np.random.default_rng(1), S)
    for x in tr:                                               # one trace at a time
        z, order = S.encode(x)
        assert z.dtype == np.uint8 and z.size == 4 * x.size and order.shape == (1,)
        y = S.decode(z, None, order)
        assert y.dtype == np.int32 and np.array_equal(x, y)
    flat = np.concatenate(tr)                                  # all of them, as write_event stores a band
    ptr = np.concatenate([[0], np.cumsum([x.size for x in tr])]).astype(np.int64)
    z, order = S.encode(flat, ptr)
    assert np.array_equal(S.decode(z, ptr, order), flat)
    assert set(order.tolist()) == set(S.ORDERS)                # every order is chosen by some trace
    assert order[3] == 1 and order[6] >= 3                    # white noise keeps order 1; a smooth trace goes higher
    for k in range(len(tr)):                                   # each trace's order is its smallest sum |residual|
        u = tr[k].view("<u4")
        cost = [np.abs(S.residuals(u, j).view("<i4").astype(np.int64)).sum() for j in S.ORDERS]
        assert order[k] == S.ORDERS[int(np.argmin(cost))]
    old = S._planes(S._zig(np.diff(flat.view("<u4"), prepend=np.uint32(0)).astype("<u4")))
    assert np.array_equal(S.decode(old), flat)                 # format 1: one run of first differences


def test_files_round_trip_exactly_in_both_formats(mods, tmp_path):
    from tsunamisim_v3.seismic import desk as DK

    S = mods["hub_seismic"]
    assert DK.FORMAT == S.FORMAT and set(DK.FORMATS) == set(S.NPZ_KEYS_OF) and DK.ORDERS == S.ORDERS
    tr = _traces(np.random.default_rng(2), S)
    st = [{"id": f"IU.S{k:02d}", "lat": 0.0, "lon": float(k), "latency_s": 1.0,
           "bands": {"w": {"channel": "LHZ", "full_scale_counts": 2**31 - 1},
                     "p": {"channel": "BHZ", "full_scale_counts": 2**31 - 1}}} for k in range(len(tr))]
    traces = {"w": [(f"IU.S{k:02d}.LHZ", 1.7e9 + k, x) for k, x in enumerate(tr)],
              "p": [(f"IU.S{k:02d}.BHZ", 1.7e9 - k, x[::-1].copy()) for k, x in enumerate(tr)]}
    d = tmp_path / "seismic"
    S.write_event(d, {"noise_day": None, "networks": ["IU"], "stations": st}, traces)
    assert json.loads((d / "stations.json").read_text())["format"] == S.FORMAT == "tsunamisim-seismic/3"
    assert S.check_event(d)["w"]["traces"] == len(tr)

    def same(back):
        for b in S.BANDS:
            got = back(b)
            assert list(got) == [i for i, _t, _x in traces[b]]
            for i, t0, x in traces[b]:
                g0, v = got[i]
                assert g0 == t0 and v.dtype == np.float64
                assert np.array_equal(np.isnan(v), x == S.GAP)
                assert np.array_equal(v[x != S.GAP].astype(np.int64), x[x != S.GAP].astype(np.int64))

    same(lambda b: S.read_band(d, b))
    same(lambda b: DK.read_band(d, b))                         # the desk's own reader (the installed package's)
    with np.load(d / "w.npz") as f:
        assert set(f.files) == S.NPZ_KEYS and f["order"].dtype == np.uint8
    m = json.loads((d / "stations.json").read_text())
    bad = json.loads(json.dumps(m))                            # format 3 needs a whole full scale per band
    bad["stations"][0]["bands"]["w"]["full_scale_counts"] = 1.5
    (d / "stations.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="full_scale_counts"):
        S.check_event(d)
    bad["stations"][0]["bands"]["w"]["full_scale_counts"] = 2**31 - 1
    bad["stations"][2]["bands"]["w"]["full_scale_counts"] = 5    # a sample past full scale stops the check
    (d / "stations.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="past full scale"):
        S.check_event(d)
    for b in m["stations"]:                                    # a format-2 folder (world-5 pilots) still reads,
        for e in b["bands"].values():                          # without full scales
            e.pop("full_scale_counts")
    m["format"] = S.FORMAT_2
    (d / "stations.json").write_text(json.dumps(m))
    S.check_event(d)
    same(lambda b: S.read_band(d, b, S.FORMAT_2))
    m["format"] = S.FORMAT_1                                   # a format-1 folder (the pilot builds) still reads
    (d / "stations.json").write_text(json.dumps(m))
    for b in S.BANDS:
        with np.load(d / f"{b}.npz") as f:
            a = dict(f)
        flat = S.decode(a["z"], a["ptr"], a.pop("order"))
        a["z"] = S._planes(S._zig(np.diff(flat.view("<u4"), prepend=np.uint32(0)).astype("<u4")))
        np.savez_compressed(d / f"{b}.npz", **a)
    S.check_event(d)
    same(lambda b: S.read_band(d, b, S.FORMAT_1))
    same(lambda b: DK.read_band(d, b))
    m["format"] = S.FORMAT_2                                   # format 2 named, format-1 arrays: refused
    (d / "stations.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="arrays"):
        S.check_event(d)


def test_a_bad_order_or_pointer_stops_the_reader(mods, tmp_path):
    S = mods["hub_seismic"]
    st = [{"id": "IU.AAA", "lat": 0.0, "lon": 0.0, "latency_s": 1.0,
           "bands": {"w": {"channel": "LHZ", "full_scale_counts": 2**23}}}]
    d = tmp_path / "seismic"
    S.write_event(d, {"noise_day": None, "networks": ["IU"], "stations": st},
                  {"w": [("IU.AAA.LHZ", 1.7e9, np.arange(50, dtype=np.int32) ** 2)]})
    with np.load(d / "w.npz") as f:
        good = dict(f)
    assert good["order"].tolist() == [3]
    for bad in ({"order": np.array([5], np.uint8)}, {"order": np.array([0], np.uint8)},
                {"order": np.array([1, 1], np.uint8)}, {"ptr": np.array([0, 49], np.int64)}):
        np.savez_compressed(d / "w.npz", **{**good, **bad})
        with pytest.raises(SystemExit, match="w.npz"):
            S.check_event(d)


def test_a_private_key_or_array_stops_the_build(mods, standin, tmp_path):
    import shutil

    S = mods["hub_seismic"]
    src = next((Path(standin["season"]) / "root" / "events").glob("*/seismic"))
    d = tmp_path / "seismic"
    shutil.copytree(src, d)
    assert S.check_event(d)["stand_in"] is True
    good = (d / "stations.json").read_text()
    for where in ("top", "station"):
        m = json.loads(good)
        (m if where == "top" else m["stations"][0])["amplitude_error"] = 1.1
        (d / "stations.json").write_text(json.dumps(m))
        with pytest.raises(SystemExit, match="outside the published format"):
            S.check_event(d)
    (d / "stations.json").write_text(good)
    with np.load(d / "p.npz") as f:
        arrays = dict(f)
    np.savez_compressed(d / "p.npz", **arrays, row=np.array([7]))
    with pytest.raises(SystemExit, match="arrays"):
        S.check_event(d)


def test_terms_come_from_the_networks_and_an_unknown_one_stops(mods, tmp_path):
    S = mods["hub_seismic"]
    st = [{"id": i, "lat": 0.0, "lon": 0.0, "latency_s": 1.0, "bands": {}} for i in ("IU.AAA", "NZ.BBB")]
    S.write_event(tmp_path / "e", {"noise_day": None, "networks": ["IU", "NZ"], "stations": st}, {})
    row = S.licence_row(tmp_path / "e" / "stations.json")
    assert "CC BY 4.0" in row["licence"] and "CC BY 3.0 NZ" in row["licence"] and row["nc"] is False
    assert "10.7914/SN/IU" in row["source"] and row["removal_note"]
    st[1]["id"] = "CN.BBB"
    S.write_event(tmp_path / "f", {"noise_day": None, "networks": ["CN", "IU"], "stations": st}, {})
    with pytest.raises(SystemExit, match="no terms"):
        S.licence_row(tmp_path / "f" / "stations.json")


def test_every_network_of_the_station_set_has_its_terms(mods):
    from collections import Counter

    n = Counter(s["id"].split(".")[0]
                for s in json.loads((ROOT / "data" / "v3" / "seismic" / "stations_v1.json").read_text())["stations"])
    nets = mods["hub_seismic"].network_terms()
    assert {c: v["stations"] for c, v in nets.items()} == dict(n)
    texts = (ROOT / "NOTICE").read_text() + (ROOT / "data" / "LICENSE").read_text()
    for v in nets.values():
        assert v["citation"] and v["licence"] and texts.count(v["doi"]) >= 2
    for name in ("CC-BY-4.0", "CC-BY-3.0-NZ", "CC-BY-NC-4.0", "BSD-3-Clause-Clawpack"):
        assert (ROOT / "LICENSES" / f"{name}.txt").stat().st_size > 1000


# ---------------------------------------------------------------- the dataset

def test_whose_seismograms_are_published(mods, standin, tmp_path):
    HSN = mods["hub_seasons"]
    def ids(mode):
        s = HSN.Season(config(mods, standin, tmp_path / "c.json", seismic=mode)["seasons"][0])
        sel = s.select()
        return [r["episode_id"] for r in sel], s.seismic_ids(sel)
    every, got = ids("all")
    assert got == every and len(every) == 2
    assert ids("models")[1] == every and ids("none")[1] == [] and ids("1")[1] == every[:1]


def test_the_build_carries_the_seismograms_apart_and_no_seed(standin, built):
    d = built / "dataset"
    assert SEED in (Path(standin["season"]) / "manifest.json").read_text()       # the needle is the real one
    shards = sorted(d.glob("seasons/toy/seismic/*.tar"))
    assert len(shards) == 2
    for sh in shards:
        with tarfile.open(sh) as tf:
            blobs = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
        assert all("/seismic/" in n for n in blobs) and len(blobs) == 3
        for n, b in blobs.items():
            assert SEED.encode() not in b
            if n.endswith(".npz"):
                with np.load(io.BytesIO(b), allow_pickle=False) as f:
                    assert set(f.files) == {"ids", "t0", "ptr", "order", "z"}
    for sh in d.glob("seasons/toy/*/*.tar"):
        if sh.parent.name != "seismic":
            with tarfile.open(sh) as tf:
                assert not any("/seismic/" in n for n in tf.getnames())
    card = (d / "README.md").read_text()
    assert "failed its first rule" in card and "<!-- known_gaps -->" not in card and "DRY RUN" in card
    assert "10.21420/G19Y-9D40" in card and (d / "LICENSES" / "CC-BY-4.0.txt").exists()


def _dark(season: Path, eid: str) -> set:
    from tsunamisim_v3.seismic import desk as DK

    return DK.dark_channels(json.loads((season / "seismic" / f"{eid}.json").read_text()))


def test_unpack_restores_the_seismograms_without_the_unmodelled_channels(mods, standin, built, tmp_path):
    S = mods["hub_seismic"]
    mods["hub_seasons"].unpack(built / "dataset", "toy", tmp_path / "toy")
    season = Path(standin["season"])
    src = season / "root" / "events"
    eids = sorted(p.parent.name for p in src.glob("*/seismic"))
    assert len(eids) == 2
    for eid in eids:
        fields = json.loads((season / "seismic" / f"{eid}.json").read_text())
        want = tmp_path / "want" / eid
        S.strip_channels(src / eid / "seismic", want, _dark(season, eid), fields["release"])
        got = tmp_path / "toy" / "root" / "events" / eid / "seismic"
        assert sorted(p.name for p in got.iterdir()) == sorted(S.FILES)
        for n in S.FILES:
            assert (got / n).read_bytes() == (want / n).read_bytes()
        # the season's own files still have every channel: only the published copy is stripped
        assert set(S.read_band(src / eid / "seismic", "p")) > set(S.read_band(got, "p"))


def test_no_unmodelled_channel_reaches_the_shards_or_the_space(mods, standin, built, tmp_path):
    S = mods["hub_seismic"]
    season = Path(standin["season"])
    mods["hub_seasons"].unpack(built / "dataset", "toy", tmp_path / "toy")
    waves = {p.stem: json.loads(p.read_text()) for p in sorted((built / "space" / "data" / "seismic").glob("*.json"))}
    assert len(waves) == 2
    for eid in sorted(p.parent.name for p in (season / "root" / "events").glob("*/seismic")):
        dark = _dark(season, eid)
        assert {b for _s, b in dark} == {"w", "p"} and len({s for s, _b in dark}) == 2
        orig = S.read_stations(season / "root" / "events" / eid / "seismic")
        d = tmp_path / "toy" / "root" / "events" / eid / "seismic"
        m = S.read_stations(d)
        assert [s["id"] for s in m["stations"]] == [s["id"] for s in orig["stations"]]   # every station still listed
        assert m["networks"] == orig["networks"]
        by = {s["id"]: s for s in m["stations"]}
        cha = {(s["id"], b): e["channel"] for s in orig["stations"] for b, e in s["bands"].items()}
        for sid, b in dark:
            assert b not in by[sid]["bands"]
            assert f"{sid}.{cha[(sid, b)]}" not in S.read_band(d, b)
        full = [sid for sid in {s for s, _b in dark} if not by[sid]["bands"]]
        assert len(full) == 1 and "latency_s" not in by[full[0]]                          # a station with no band
        alive = [s for s in m["stations"] if s["bands"]]
        assert all("latency_s" in s for s in alive)
        # the replay lists every station, as the files do, and shows no trace of an unmodelled channel
        w = waves[eid]
        assert [s["id"] for s in sorted(w["stations"], key=lambda s: s["id"])] == sorted(by)
        shown = {(r["id"], b) for b, v in w["bands"].items() for r in v["traces"]}
        assert shown and not shown & dark


class _Wphase:
    """W-phase's stand-in for the desk: keeps every input record (channel, place, first time, interval, the samples'
    bytes, so gaps compare too, full scale, response, dip), the hypocentre and the release time, and answers a fixed
    summary."""

    def __init__(self):
        self.calls = []

    def __call__(self, recs, hyp, t_release):
        self.calls.append([(r.id, r.lat, r.lon, r.elevation, r.t0, r.dt, str(r.data.dtype), r.data.tobytes(),
                            r.full_scale, repr(r.response), r.dip, r.azimuth) for r in recs]
                          + [json.dumps(hyp, sort_keys=True), t_release])
        return {"ok": True, "mww": 8.0, "n_records": len(recs)}


def _every_call(desk, shown_origin: float, ids: list, hyp: dict) -> list:
    """Every tool at several times (before the event to an hour after), on every station and band, an unknown
    station among them: (tool, time, arguments, output or the refusal's text)."""
    from tsunamisim_core import data as D

    o, out = shown_origin, []

    def one(name, now, args):
        try:
            res = desk.call(name, now, args)
        except ValueError as e:
            res = ("refused", str(e))
        out.append((name, now, json.dumps(args, sort_keys=True), json.dumps(res, sort_keys=True, default=str)))

    iso = D.epoch_to_iso
    for now in (o - 300.0, o + 120.0, o + 600.0, o + 1500.0, o + 3300.0):
        one("list_seismic_stations", now, {})
        for sid in [*ids, "XX.NONE"]:
            for band in ("w", "p"):
                one("get_seismogram", now, {"station": sid, "band": band, "minutes": 60})
            one("pick_p", now, {"station": sid, "search_from_utc": iso(o + 60.0), "search_to_utc": iso(o + 1500.0)})
            one("mwp", now, {**hyp, "picks": {sid: iso(o + 400.0)}})
            one("wphase", now, {**hyp, "origin_utc": iso(o), "stations": [sid]})
        one("predicted_arrivals", now, {**hyp, "stations": ids})
        one("mwp", now, {**hyp, "picks": {sid: iso(o + 400.0) for sid in ids}})
        one("wphase", now, {**hyp, "origin_utc": iso(o)})
        one("wphase", now, {**hyp, "origin_utc": iso(o), "stations": ids})
    return out


def test_the_desk_serves_the_same_from_the_published_folder(mods, standin, built, tmp_path, monkeypatch):
    """End to end through the publish step: the desk opened on the published seismograms (the strip's output, and
    the dataset's copy packed into its shards and unpacked) with the episode's hidden fields serves exactly what it
    serves from the season's own folder with the same fields: every tool's output and refusal at every time, the
    station list, and every record W-phase receives."""
    from tsunamisim_core import data as D
    from tsunamisim_v2 import present as P2
    from tsunamisim_v3.seismic import desk as DK

    # every W window counts as finished here (the window rule has its own tests in test_v3_seis_desk.py): this test
    # compares what the desk serves from the three folders, and needs no travel times (no ObsPy)
    monkeypatch.setattr(DK, "WPHASE_MIN_READY", 1)
    monkeypatch.setattr(DK.WP, "split_ready", lambda recs, hyp, t, *a, **k: (list(recs), [], []))
    S = mods["hub_seismic"]
    season = Path(standin["season"])
    mods["hub_seasons"].unpack(built / "dataset", "toy", tmp_path / "toy")
    eids = sorted(p.parent.name for p in (season / "root" / "events").glob("*/seismic"))
    assert len(eids) == 2
    for eid in eids:
        ev = D.get_event(season / "root", eid)
        origin, shift = D.iso_to_epoch(ev["origin_utc"]), P2.origin_offset_s(eid)
        fp = season / "seismic" / f"{eid}.json"
        fields = json.loads(fp.read_text())
        dark = DK.dark_channels(fields)
        src = season / "root" / "events" / eid / "seismic"
        S.strip_channels(src, tmp_path / "strip" / eid, dark, fields["release"])
        ids = [s["id"] for s in S.read_stations(src)["stations"]]
        hyp = {"lat": float(ev["lat"]), "lon": float(ev["lon"]), "depth_km": 20.0}
        got = {}
        for name, d in (("season", src), ("stripped", tmp_path / "strip" / eid),
                        ("unpacked", tmp_path / "toy" / "root" / "events" / eid / "seismic")):
            wp = _Wphase()
            desk = DK.open_desk(d, fp, origin, b"s" * 16, eid, shift_s=shift, wphase_run=wp)
            got[name] = (desk.stations, sorted(desk.traces), _every_call(desk, origin + shift, ids, hyp), wp.calls)
        assert got["stripped"] == got["season"]
        assert got["unpacked"] == got["season"]
        # the comparison has teeth: data were served, the dark channels read as an outage, W-phase had records
        _st, traces, calls, recs = got["season"]
        assert not set(traces) & dark and len(traces) > 10
        assert sum('"refused"' not in c[3] for c in calls if c[0] == "get_seismogram") > 50
        for sid, b in dark:
            assert any(f"no {b.upper()}-band data from {sid}" in c[3] for c in calls)
        dark_w = {sid for sid, b in dark if b == "w"}
        given = {".".join(r[0].split(".")[:2]) for call in recs for r in call[:-2]}      # NET.STA of NET.STA.LOC.CHA
        assert dark_w and len(given) > 5 and given <= set(ids) and not given & dark_w


def test_a_release_refuses_unfilled_placeholders_and_stand_in_data(mods, standin, tmp_path, monkeypatch):
    HSN, HD2, HS2 = mods["hub_seasons"], mods["hub_dataset_v2"], mods["hub_space_v2"]
    cfg = config(mods, standin, tmp_path / "c.json", release=True)
    if mods["hub_placeholders"].left(mods["hub_placeholders"].load_registry(ROOT / "hub/v3/placeholders.json")):
        for b in (HD2, HS2):
            with pytest.raises(SystemExit, match="unfilled placeholders"):
                b.build(cfg, tmp_path / "out", quiet=True)
        assert not (tmp_path / "out").exists()
    # with every placeholder filled, the stand-in data still stop it
    for b in (HD2, HS2):
        monkeypatch.setattr(b.HSN, "require_filled", lambda _c: None)
        with pytest.raises(SystemExit):
            b.build(cfg, tmp_path / "out", quiet=True)
    (tmp_path / "p.json").write_text(json.dumps(
        {"release": True, "seasons": [{"name": "{{X}}", "zone": "z", "role": "train"}]}))
    with pytest.raises(SystemExit, match="unfilled placeholders"):
        HSN.load_config(tmp_path / "p.json")


def test_seismograms_stop_a_build_that_does_not_name_them(mods, standin, tmp_path):
    cfg = config(mods, standin, tmp_path / "c.json", seismic=None)
    with pytest.raises(SystemExit, match="unknown file"):
        mods["hub_dataset_v2"].build(cfg, tmp_path / "o", allow_placeholders=True, with_data=False, quiet=True)


# ---------------------------------------------------------------- the replay

def test_the_replay_has_the_waveforms_picks_and_magnitudes(built):
    reps = [json.loads(p.read_text()) for p in sorted((built / "space" / "data" / "replays").glob("*.json"))]
    assert len(reps) == 2
    for r in reps:
        q = r["seismic"]
        assert q["stand_in"] is True and q["picks"] and q["magnitudes"]
        w = json.loads((built / "space" / q["waves"]).read_text())
        assert w["stand_in"] is True and SEED not in json.dumps(w)
        assert all(m["t"] <= 86400 for m in q["magnitudes"])
    txt = (built / "space" / "README.md").read_text()
    assert "{" not in txt.replace("{{", "").split("---", 2)[2] and "seismograms" in txt


@pytest.fixture(scope="module")
def standin_v3_label(tmp_path_factory, mods, standin):
    """The stand-in season with a label like a V3 season's: each oracle starts a minute earlier, at minute 2, holding a
    copy of its costliest-to-ignore minute (so that minute carries regret), and play rerun on it. The stand-in's logs
    (the real runner's, on the v3s1 world, from minute 3) are unchanged."""
    from fixtures.common import STUB_FORECAST

    from tsunamisim_core import data as D
    from tsunamisim_v2 import oracle as O

    rep = T.load_script("v2_season_report")
    sd = tmp_path_factory.mktemp("v3label") / "season"
    shutil.copytree(standin["season"], sd, ignore=shutil.ignore_patterns("rows", "models"))
    zones = D.load_zones(sd / "root")
    w = O.Weights.from_zones(zones, [z["zone_id"] for z in zones])
    man = rep.load_manifest(sd)
    r2 = {}
    for m in man["episodes"]:
        path = sd / m["oracle"]["path"]
        res = O.read_result(path)
        assert res.t_grid[0] - res.origin == pytest.approx(180.0)          # the toy's labels start at minute 3
        ec = res.ec(w)
        k = int(np.argmax((ec[:, 0, :] - ec.min(axis=1)).sum(axis=0)))
        tb = {key: np.concatenate([v[..., k:k + 1], v], axis=-1) for key, v in res.tables.items()}
        O.write_result(path, O.OracleResult(tables=tb, t_grid=np.r_[res.t_grid[0] - 60.0, res.t_grid],
                                            origin=res.origin, horizon=res.horizon, zone_ids=res.zone_ids,
                                            meta=res.meta))
        r2[m["episode_id"]] = rep.idle_regret(O.read_result(path).ec(w)[:, :, :1])
    rep.play(sd, ("R0", "R3", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    (sd / "report.json").write_text(json.dumps(rep.report(sd)))
    return {"dir": sd, "man": man, "r2": r2, "rep": rep}


def _v3s1_round(v3s1_log: dict, runs: Path, shift_s: float = 0.0) -> Path:
    """The v3s1 log (the real runner's format, from minute 3) as a model round, its start moved by ``shift_s``."""
    from tsunamisim_core import data as D
    from tsunamisim_core import logs as L

    lg = json.loads(json.dumps(v3s1_log["log"]))
    lg["t_start_utc"] = D.epoch_to_iso(D.iso_to_epoch(lg["t_start_utc"]) + shift_s)
    (runs / "episodes").mkdir(parents=True)
    p = runs / "episodes" / f"{lg['event']['event_id']}.v3fake.json"
    L.write_log(lg, p)
    L.shown_path(p).write_bytes(L.shown_bytes(v3s1_log["side"]))
    (runs / "results.jsonl").write_text(json.dumps(L.result_row(lg)) + "\n")
    return p


V3FAKE = [{"dir": "x", "tag": "v3fake", "label": "Scripted v3s1 player"}]


def test_a_v3s1_replay_on_a_label_from_minute_2_is_scored_as_score_logs_scores_it(mods, standin, standin_v3_label,
                                                                                v3s1_log, tmp_path):
    """The Space's regret of a v3s1 log (from minute 3) on a label from minute 2 leaves minute 2 out, as score-logs
    does: the replay's R and R_idle are score-logs', the oracle block starts at minute 3, and the references' regret
    in the comparison has minute 2 taken off play's. All of it equals the build on the minute-3 label."""
    rep, sd = standin_v3_label["rep"], standin_v3_label["dir"]
    p = _v3s1_round(v3s1_log, tmp_path / "runs" / "v3fake")
    lg = json.loads(p.read_text())
    eid = lg["event"]["event_id"]
    assert max(standin_v3_label["r2"].values()) > 0.0                    # the minute left out carries regret
    assert rep.version_issues(lg, "v3s1") == []
    got = {}
    for name, season_dir in (("v3", str(sd)), ("v2", standin["season"])):
        cfg = config(mods, standin, tmp_path / f"{name}.json", runs=p.parent.parent, model_runs=V3FAKE, dir=season_dir)
        mods["hub_space_v2"].build(cfg, tmp_path / name, quiet=True, allow_placeholders=True)
        got[name] = json.loads((tmp_path / name / "data" / "replays" / f"{eid}__v3fake.json").read_text())
    r, old = got["v3"], got["v2"]
    mrow = next(m for m in standin_v3_label["man"]["episodes"] if m["episode_id"] == eid)
    sl = rep.score_log(sd, mrow, lg)
    assert sl["minutes_cut"] == 1 and sl["R_idle_cut"] == pytest.approx(standin_v3_label["r2"][eid])
    assert r["regret"]["R"] == pytest.approx(sl["R"], abs=1e-4) and r["regret"]["R"] == old["regret"]["R"]
    assert r["regret"]["R_idle"] == pytest.approx(sl["R_idle"], abs=1e-4) == old["regret"]["R_idle"]
    assert r["oracle"]["t0"] == old["oracle"]["t0"] == 180
    assert r["oracle"]["p"] == old["oracle"]["p"] and r["oracle"]["bayes_levels"] == old["oracle"]["bayes_levels"]
    assert r["agent_view"]["fidelity"]["differ"] == 0 and r["warnings"] == []
    play = json.loads((sd / "rows" / f"{eid}.json").read_text())["policies"]
    cmp, cmp_old = ({c["tag"]: c for c in x["compare"]} for x in (r, old))
    for ref in ("R0", "R3", "bayes"):               # play scored minute 2 too, at level 0: taken off here
        assert cmp[ref]["R"] == pytest.approx(play[ref]["R"] - standin_v3_label["r2"][eid], abs=1e-4)
        assert cmp[ref]["R"] == pytest.approx(cmp_old[ref]["R"], abs=1e-4)
    assert cmp["v3fake"]["R"] == r["regret"]["R"]
    # the score and the value before the floor at 0, beside it: score-logs' (and the play row's, minute 2 taken off)
    assert r["regret"]["score"] == pytest.approx(sl["score"], abs=1e-4)
    assert r["regret"]["score_raw"] == pytest.approx(sl["score_raw"], abs=1e-4)
    assert r["regret"]["score_raw"] == cmp["v3fake"]["score_raw"]
    from tsunamisim_v2 import regret as RG

    for ref in ("R0", "R3", "bayes"):
        ts = RG.task_score(max(play[ref]["R"] - standin_v3_label["r2"][eid], 0.0), sl["R_idle"])
        assert cmp[ref]["score_raw"] == pytest.approx(ts["score_raw"], abs=1e-4)
        assert cmp[ref]["score"] == pytest.approx(ts["score"], abs=1e-4)
        assert cmp[ref]["score"] == pytest.approx(cmp_old[ref]["score"], abs=1e-4)


def test_the_space_and_the_published_season_take_the_eval_key(mods, standin, standin_v3_label, v3s1_log, tmp_path):
    """A task with an eval key (evalkey/<id>.npz) is published with the key as its label (kind "evalkey", the file the
    grader's labels directory and the Space read) and its play row played on the key; the Space's regret and score
    are score-logs' on the key. A play row left from the other label stops the build."""
    from fixtures.common import STUB_FORECAST

    from tsunamisim_v2 import evalkey as EK
    from tsunamisim_v2 import oracle as O

    rep = standin_v3_label["rep"]
    sd = tmp_path / "season"
    shutil.copytree(standin_v3_label["dir"], sd)
    p = _v3s1_round(v3s1_log, tmp_path / "runs" / "v3fake")
    lg = json.loads(p.read_text())
    eid = lg["event"]["event_id"]
    mrow = next(m for m in standin_v3_label["man"]["episodes"] if m["episode_id"] == eid)
    res = O.read_result(rep.oracle_path(sd, mrow))
    labs = []
    for j, f in enumerate(np.linspace(1.0, 1.6, EK.N_LABELS)):
        tb = {k: (np.clip(v.astype(np.float64) * f, 0.0, 1.0).astype(np.float32) if k in O.TABLE_KEYS else v)
              for k, v in res.tables.items()}
        labs.append(O.OracleResult(tables=tb, t_grid=res.t_grid, origin=res.origin, horizon=res.horizon,
                                   zone_ids=res.zone_ids, meta={**res.meta, "seed": 1000 + j}))
    (sd / EK.DIR).mkdir()
    O.write_result(EK.key_path(sd, eid), EK.average(labs))
    cfg = config(mods, standin, tmp_path / "c.json", runs=p.parent.parent, model_runs=V3FAKE, dir=str(sd))
    with pytest.raises(SystemExit, match="played on another label"):
        mods["hub_space_v2"].build(cfg, tmp_path / "stale", quiet=True, allow_placeholders=True)
    rep.play(sd, ("R0", "R3", "bayes"), 1, {"forecast_module": STUB_FORECAST})
    season = mods["hub_seasons"].Season(cfg["seasons"][0])
    sel = {r["episode_id"]: r for r in season.select()}
    assert sel[eid]["oracle_kind"] == "evalkey" and sel[eid]["oracle_path"] == EK.key_path(sd, eid)
    assert {r["oracle_kind"] for e, r in sel.items() if e != eid} == {"catalogue"}
    mods["hub_space_v2"].build(cfg, tmp_path / "space", quiet=True, allow_placeholders=True)
    r = json.loads((tmp_path / "space" / "data" / "replays" / f"{eid}__v3fake.json").read_text())
    sl, sl_a = rep.score_log(sd, mrow, lg), rep.score_log(standin_v3_label["dir"], mrow, lg)
    assert abs(sl["R_idle"] - sl_a["R_idle"]) > 1e-3                             # the key is not label A
    assert r["regret"]["R_idle"] == pytest.approx(sl["R_idle"], abs=1e-4)
    assert r["regret"]["R"] == pytest.approx(sl["R"], abs=1e-4)
    assert r["regret"]["score"] == pytest.approx(sl["score"], abs=1e-4)
    play = json.loads((sd / "rows" / f"{eid}.json").read_text())
    assert play["label_version"] == "evalkey-1"
    cmp = {c["tag"]: c for c in r["compare"]}
    assert cmp["bayes"]["score"] == pytest.approx(1.0, abs=1e-4)              # the references scored on the key


def test_a_log_whose_minutes_do_not_match_the_label_still_stops_the_space(mods, standin, standin_v3_label, v3s1_log,
                                                                           tmp_path):
    p = _v3s1_round(v3s1_log, tmp_path / "runs" / "v3fake", shift_s=60.0)   # from minute 4: not the label's
    for name, season_dir in (("v3", str(standin_v3_label["dir"])), ("v2", standin["season"])):
        cfg = config(mods, standin, tmp_path / f"{name}.json", runs=p.parent.parent, model_runs=V3FAKE, dir=season_dir)
        with pytest.raises(ValueError, match="scored minutes"):
            mods["hub_space_v2"].build(cfg, tmp_path / name, quiet=True, allow_placeholders=True)


def test_the_label_scan_allows_only_its_exact_strings_in_their_own_files(mods, tmp_path):
    """hub_seasons labels: the three V2 records' status lines and the viewer's two banners pass, each by exact path
    and exact string with its reason; another DRY RUN or STAND-IN in those files, the same string in another file, or
    a label inside a shard is a hit."""
    import gzip

    HSN = mods["hub_seasons"]
    src = {"dataset": ROOT, "space": ROOT / "hub" / "v3" / "space"}
    for tree, path, text, why in HSN.LABEL_ALLOWED:
        assert why and any(lb in text for lb in HSN.LABELS)
        assert text in (src[tree] / path).read_text(), path                   # the list follows the shipped files
    ds, sp = tmp_path / "dataset", tmp_path / "space"
    for tree, path, _text, _why in HSN.LABEL_ALLOWED:
        dest = (ds if tree == "dataset" else sp) / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src[tree] / path, dest)
    (ds / "README.md").write_text("a card\n")
    ok = {t: HSN.label_scan(d, t) for t, d in (("dataset", ds), ("space", sp))}
    assert ok["dataset"]["hits"] == ok["space"]["hits"] == [] and ok["dataset"]["unused"] == ok["space"]["unused"] == []
    assert len(ok["dataset"]["allowed"]) == 3 and len(ok["space"]["allowed"]) == 2
    assert HSN.main(["labels", "--dataset", str(ds), "--space", str(sp)]) == 0
    rec = ds / "data" / "v2" / "magstream" / "final_error_check.json"
    rec.write_text(rec.read_text() + "\nDRY RUN\n")                          # a second label in an allowed file
    (ds / "README.md").write_text(HSN.LABEL_ALLOWED[0][2])                  # an allowed string in another file
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        data = b"STAND-IN seismograms"
        ti = tarfile.TarInfo("events/x/seismic.json")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    (ds / "seasons" / "s").mkdir(parents=True)
    (ds / "seasons" / "s" / "events-00000.tar.gz").write_bytes(gzip.compress(buf.getvalue(), mtime=0))
    (sp / "data" / "replays").mkdir(parents=True)
    (sp / "data" / "replays" / "e__m.json").write_text('{"label": "DRY RUN"}')
    assert HSN.label_scan(ds, "dataset")["hits"] == ["README.md", "data/v2/magstream/final_error_check.json",
                                                     "seasons/s/events-00000.tar.gz!/events/x/seismic.json"]
    assert HSN.label_scan(sp, "space")["hits"] == ["data/replays/e__m.json"]
    assert HSN.label_scan(sp, "dataset")["hits"] == ["app.js", "data/replays/e__m.json"]   # not the dataset's list
    assert HSN.main(["labels", "--space", str(sp)]) == 1
    (sp / "app.js").unlink()
    assert len(HSN.label_scan(sp, "space")["unused"]) == 2                  # reported, not a failure by itself


# ---------------------------------------------------------------- placeholders and public wording

def test_the_placeholder_list_matches_the_files(mods):
    HP = mods["hub_placeholders"]
    reg = HP.load_registry(ROOT / "hub" / "v3" / "placeholders.json")
    assert HP.check(reg) == []
    assert set(reg["needs_a_person"]) <= set(reg["placeholders"])


def test_public_pages_do_not_tell_a_version_history():
    import re

    old = re.compile(r"\bV[123]\b|\bTier[- ]?1\b|\bm2r2\b|\bm3(?:jt|ca|al|pc)1\b")
    for f in ("README.md", "hub/v3/dataset/README.md", "hub/v3/space/README.md", "hub/v3/space/index.html",
              "docs/v3/known-gaps.md"):
        assert not old.findall((ROOT / f).read_text()), f


# ---------------------------------------------------------------- the tools the agent is given

def _card_tools(card: str) -> list[str]:
    import re

    table = card.split("The tools of a simulated episode, as the agent sees them:", 1)[1].split("\n\n", 2)[1]
    return [re.match(r"\| `([a-z_]+)\(", ln)[1] for ln in table.splitlines() if ln.startswith("| `")]


def test_the_card_lists_every_tool_the_agent_is_given(built):
    """The card's table is made from the schemas a v3s1 agent gets (tsunamisim_v3.present.tool_specs), the seismic
    desk's six included, in the agent's order."""
    from tsunamisim_v3 import present as P3
    from tsunamisim_v3.seismic import desk as DK

    want = [t["function"]["name"] for t in P3.tool_specs()]
    assert set(DK.TOOLS) <= set(want)
    assert _card_tools((built / "dataset" / "README.md").read_text()) == want


def test_the_published_task_and_the_space_show_the_desk(built):
    """A season with seismograms is published as a v3s1 agent sees it: prompt p7-v3s1 with the desk's paragraph, the
    V3 presentation and its tools, in the dataset's task files and the Space's prompt view alike."""
    from tsunamisim_core.prompt import PROMPT_VERSIONS
    from tsunamisim_v3 import present as P3

    want = [t["function"]["name"] for t in P3.tool_specs()]
    common = json.loads((built / "dataset" / "seasons" / "toy" / "tasks" / "task_common.json").read_text())
    assert (common["world"], common["prompt_version"], common["present_version"]) == \
        ("v3s1", PROMPT_VERSIONS["v3s1"], P3.PRESENT_VERSION)
    assert [t["function"]["name"] for t in common["tools"]] == want and "The seismic desk" in common["system_prompt"]
    pr = json.loads((built / "space" / "data" / "prompts.json").read_text())["toy"]
    assert pr["prompt_version"] == PROMPT_VERSIONS["v3s1"] and [t["name"] for t in pr["tools"]] == want


def test_the_readme_seismic_table_is_made_from_the_desk_schemas(mods):
    assert mods["hub_dataset_v2"].seismic_tools_md() in (ROOT / "README.md").read_text()


# ---------------------------------------------------------------- v3s1 logs: what a release accepts and how they replay

class _ScriptedDesk:
    """A desk for a live v3s1 session in the tests: scripted answers and times, W-phase inversions counted as the desk
    counts them (a "too early" reply and a refusal are not)."""

    SECRET = "/private/maintainer-only-path-1f2e"

    def __init__(self, shift_s):
        self.shift_s, self.n_wphase, self._asked = shift_s, 0, 0

    def call(self, name, now, args):
        from tsunamisim_v3.seismic import desk as DK

        if name == "pick_p":
            return {"station": "XX.AAA", "channel": "BHZ", "pick": None, "now_utc": DK.iso_ms(now)}, 10.0
        if name == "list_seismic_stations":            # longer than a log keeps (tsunamisim_core.logs.truncate)
            return {"now_utc": DK.iso_ms(now), "stations": [{"station": f"XX.S{i:03d}", "lat": 10.0 + i / 10,
                                                              "lon": 140.0, "latency_s": 3.5} for i in range(150)]}, 0.0
        if name == "get_seismogram":
            return {"now_utc": DK.iso_ms(now), "station": args.get("station"), "start_utc": DK.iso_ms(now - 600),
                    "sample_interval_s": 1.0, "samples": list(range(-900, 900))}, 30.0
        if name == "mwp":                                # a bug in the desk: the agent reads only that it failed
            raise RuntimeError(f"no such file {self.SECRET}/z.npz")
        if name == "wphase":
            if args.get("lat") is None:
                raise ValueError("lat, lon, depth_km and origin_utc are required")
            self._asked += 1
            base = {"stations_given": 40, "now_utc": DK.iso_ms(now)}
            if self._asked == 1:
                return {**base, "stations_ready": 4, "ok": False, "error": DK.TOO_EARLY.format(r=4, g=40, n=10),
                        "enough_windows_utc": DK.iso_ms(now + 300)}, float(DK.WPHASE_EARLY_S)
            self.n_wphase += 1
            return {**base, "stations_ready": 31, "ok": True, "mww": 8.12}, 11.3
        raise ValueError(f"not scripted: {name}")


@pytest.fixture()
def v3s1_log(standin, monkeypatch):
    """A log of a live v3s1 session on the stand-in season (tsunamisim_v3.present on ``_ScriptedDesk``), as
    run_episode (runner-3 and later) writes it: each desk answer as the agent received it (the tool message's text), long ones
    in the side file's ``texts``; with what the agent was shown at each request and page."""
    import hashlib

    from fixtures.common import STUB_FORECAST

    from tsunamisim_core import data as D
    from tsunamisim_core import session as SS
    from tsunamisim_core.logs import episode_log, shown_side, tool_text
    from tsunamisim_core.prompt import PROMPT_VERSIONS
    from tsunamisim_v2 import present as P2
    from tsunamisim_v3 import present as P3
    from tsunamisim_v3.seismic import desk as DK

    monkeypatch.setitem(SS.DEFAULTS, "forecast_module", STUB_FORECAST)      # live and replayed sessions alike
    root = Path(standin["season"]) / "root"
    eid = json.loads((root / "events.json").read_text())[0]["event_id"]
    s = SS.Session(eid, root)
    desk = _ScriptedDesk(P2.origin_offset_s(eid))
    pres = P3.Presenter(s, desk)
    page = (pres.digest(s, s.wakes[-1]), pres.page_utc)
    ev = D.get_event(root, eid)
    hyp = {"lat": ev["lat"], "lon": ev["lon"], "depth_km": 30, "origin_utc": pres.text(pres.origin_iso)}
    shown, received = [], {}
    for n, a in (("get_situation", {}), ("pick_p", {"station": "XX.AAA"}), ("wphase", hyp), ("wphase", {}),
                 ("wphase", hyp), ("list_darts", {}), ("list_seismic_stations", {}),
                 ("get_seismogram", {"station": "XX.S001", "channel": "BHZ"}), ("mwp", hyp)):
        shown.append(pres.call(s, n, a)[0])
        if n in DK.TOOLS:
            received[len(s.calls) - 1] = tool_text(shown[-1])
    lg = episode_log(s, "model", "v3fake", model="fake/v3", shown=received, extra={"harness": {
        "version": "runner-4", "world": "v3s1", "prompt_version": PROMPT_VERSIONS["v3s1"], "present": pres.record(),
        "events_sha256": hashlib.sha256((root / "events.json").read_bytes()).hexdigest()}})
    assert pres.record()["desk"]["wphase_runs"] == 1
    calls = lg["turns"][0]["calls"]
    assert ["_truncated" in c["output"] for c in calls[6:8]] == [True, True]
    assert _ScriptedDesk.SECRET in calls[8]["internal_error"]                       # the run's own log keeps it
    side = shown_side(eid, "v3fake", received)
    assert sorted(side["texts"].values()) == sorted(received[i] for i in (6, 7))       # the two long ones, once each
    return {"root": root, "log": lg, "page": page, "shown": shown, "received": received, "side": side,
            "texts": side["texts"], "origin": D.iso_to_epoch(ev["origin_utc"])}


def _without_shown(lg: dict) -> dict:
    """A log as a runner before runner-3 wrote it: no desk answer kept as received."""
    x = json.loads(json.dumps(lg))
    for t in x["turns"]:
        for c in t["calls"]:
            c.pop("shown", None)
    x["harness"]["version"] = "runner-2"
    return x


def test_a_v3s1_replay_shows_v3s_clock_and_the_desk_answers_from_the_log(mods, v3s1_log):
    from tsunamisim_core.logs import shown_ref, tool_text

    HSP = mods["hub_space_v2"]
    lg, texts, received = v3s1_log["log"], v3s1_log["texts"], v3s1_log["received"]
    av = HSP.agent_view(v3s1_log["root"], lg, v3s1_log["origin"], texts)
    assert av["world"] == "v3s1" and av["fidelity"]["differ"] == 0 and av["fidelity"]["logged_only"] == 0
    assert av["matches_log_present"] is True and av["present_differs"] is False
    p1 = av["pages"][0]
    assert (p1["text"], p1["shown_utc"]) == v3s1_log["page"]                  # V3's clock, the origin offset in it
    reqs = p1["requests"]
    got = [json.loads(r["result"]) for i, r in enumerate(reqs) if i not in (6, 7)]
    assert got == [x for i, x in enumerate(v3s1_log["shown"]) if i not in (6, 7)]     # what the agent was shown
    assert got[2]["error"].startswith("Too early") and got[4]["mww"] == 8.12 and "error" in got[3]
    assert got[-1] == {"error": got[-1]["error"]} and "internal" not in json.dumps(got[-1]).lower().replace(
        "internal error", "")
    # every desk answer is the text the agent received, uncut; a long one is named on the page and written apart
    for i in (1, 2, 3, 4, 8):
        assert reqs[i]["result"] == received[i] and "full" not in reqs[i]
    for i in (6, 7):
        f = reqs[i]["full"]
        assert av["full_texts"][f["sha256"]] == received[i] == tool_text(v3s1_log["shown"][i])
        assert f["bytes"] == len(received[i].encode()) and len(reqs[i]["result"]) <= HSP.RESULT_CHARS + 2
        assert not reqs[i].get("cut_in_log")
    fid = av["fidelity"]
    assert (fid["desk_from_log"], fid["desk_full"], fid["desk_cut_in_log"]) == (7, 7, 0)
    # nothing private of the run's log reaches the page or the texts kept: an internal error's text stays in the log
    assert _ScriptedDesk.SECRET not in json.dumps(av) and not any(_ScriptedDesk.SECRET in x for x in received.values())
    # a log before runner-3 keeps the first bytes of a long desk answer only: the page shows that, marked
    old = HSP.agent_view(v3s1_log["root"], _without_shown(lg), v3s1_log["origin"])
    assert [bool(r.get("cut_in_log")) for r in old["pages"][0]["requests"]] == [False] * 6 + [True, True, False]
    assert all("[truncated:" in r["result"] for r in old["pages"][0]["requests"][6:8])
    assert (old["fidelity"]["desk_full"], old["fidelity"]["desk_cut_in_log"], old["fidelity"]["differ"]) == (0, 2, 0)
    # a desk answer is the log's own: a different logged output shows as that output, never a recomputed one ...
    lg2 = _without_shown(lg)
    lg2["turns"][0]["calls"][4]["output"]["mww"] = 7.0
    av2 = HSP.agent_view(v3s1_log["root"], lg2, v3s1_log["origin"])
    assert json.loads(av2["pages"][0]["requests"][4]["result"])["mww"] == 7.0 and av2["fidelity"]["differ"] == 0
    # ... and when the log keeps what the agent received, the presented output must be that text
    lg2 = json.loads(json.dumps(lg))
    lg2["turns"][0]["calls"][4]["output"]["mww"] = 7.0
    av2 = HSP.agent_view(v3s1_log["root"], lg2, v3s1_log["origin"], texts)
    assert av2["fidelity"]["differ"] == 1 and "differs from the one the agent received" in av2["fidelity"]["first"]
    lg2 = json.loads(json.dumps(lg))
    lg2["turns"][0]["calls"][1]["shown"] = shown_ref(received[1].replace("XX.AAA", "XX.BBB"))
    assert HSP.agent_view(v3s1_log["root"], lg2, v3s1_log["origin"], texts)["fidelity"]["differ"] == 1
    # a session output that differs from the log is counted, and so is a presentation record that does
    lg3 = json.loads(json.dumps(lg))
    lg3["turns"][0]["calls"][5]["output"] = {"darts": []}
    assert HSP.agent_view(v3s1_log["root"], lg3, v3s1_log["origin"])["fidelity"]["differ"] == 1
    lg4 = json.loads(json.dumps(lg))
    lg4["harness"]["present"]["desk"]["wphase_runs"] = 2
    assert HSP.agent_view(v3s1_log["root"], lg4, v3s1_log["origin"])["present_differs"] is True


def test_a_release_takes_only_logs_of_the_seasons_world_and_current_desk(mods, standin, v3s1_log):
    """log_issues: a v3s1 season takes only world v3s1, p7-v3s1, v3-present-3 and v3-desk-6; pilot logs of desk-5 or
    earlier, other prompts and presentations, V2 logs on it, and v3s1 logs on a v2t1 season are refused."""
    HSP = mods["hub_space_v2"]
    lg = v3s1_log["log"]
    assert HSP.log_issues(lg, "v3s1", v3s1_log["texts"]) == []
    assert HSP.log_issues(lg, "v2t1")
    # every desk answer as received: without the side file, or from a runner before runner-3, a release refuses it
    assert any("2 seismic desk answers not kept" in i for i in HSP.log_issues(lg, "v3s1"))
    old = HSP.log_issues(_without_shown(lg), "v3s1")
    assert any("harness_version 'runner-2'" in i for i in old) and any("7 seismic desk answers" in i for i in old)
    for path, bad in ((("present", "desk", "version"), "v3-desk-5"), (("present", "desk", "version"), "v3-desk-4"),
                      (("prompt_version",), "p8-v3s1"), (("present", "version"), "v3-present-2"),
                      (("world",), "v2t1")):
        x = json.loads(json.dumps(lg))
        d = x["harness"]
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = bad
        assert any(bad in i for i in HSP.log_issues(x, "v3s1")), bad
    v2 = json.loads(next((Path(standin["runs"]) / "episodes").glob("*.json")).read_text())
    assert v2["harness"]["world"] == "v2t1" and HSP.log_issues(v2, "v3s1")


def test_a_replay_that_differs_from_its_log_stops_the_build(mods, standin, tmp_path):
    """The stand-in's logs cannot replay (a stub forecast engine its logs do not record): without the dry run's
    stated exception the build stops, and a release may not state one."""
    cfg = config(mods, standin, tmp_path / "c.json")
    cfg["space"] = {k: v for k, v in cfg["space"].items() if k != "allow_replay_differences"}
    with pytest.raises(SystemExit, match="replayed view differs from the log"):
        mods["hub_space_v2"].build(cfg, tmp_path / "space", quiet=True, allow_placeholders=True)
    cfg2 = config(mods, standin, tmp_path / "c2.json")
    cfg2.update(release=True, dry_run=False)
    with pytest.raises(SystemExit, match="dry run only"):
        mods["hub_space_v2"].build(cfg2, tmp_path / "space2", quiet=True, allow_placeholders=True)


def _round_as(src: Path, dest: Path, desk_version: str) -> Path:
    """A copy of a run directory whose logs say they were played on v3s1 by runner-4 at the current prompt and
    presentation and the given desk version, each desk call keeping a text as received (only these; score_logs reads
    nothing else of them)."""
    from tsunamisim_core import logs as L
    from tsunamisim_core.prompt import PROMPT_VERSIONS
    from tsunamisim_v3 import present as P3
    from tsunamisim_v3.seismic import desk as DK

    shutil.copytree(src, dest)
    for f in (dest / "episodes").glob("*.json"):
        lg = json.loads(f.read_text())
        pres = {**(lg["harness"].get("present") or {}), "version": P3.PRESENT_VERSION,
                "desk": {"version": desk_version, "wphase_runs": 0}}
        lg["harness"].update(version="runner-4", world="v3s1", prompt_version=PROMPT_VERSIONS["v3s1"], present=pres)
        kept = {}
        for c in (c for tt in lg["turns"] for c in tt["calls"] if c["name"] in DK.TOOLS):
            kept[len(kept)] = L.tool_text(c["output"])
            c["shown"] = L.shown_ref(kept[len(kept) - 1])
        side = L.shown_side(lg["event"]["event_id"], lg["tag"], kept)
        if side:
            L.shown_path(f).write_bytes(L.shown_bytes(side))
        f.write_text(json.dumps(lg))
    return dest


def test_a_pilot_round_of_an_older_desk_does_not_enter_a_release(mods, standin, tmp_path):
    """A model round played on desk-5 or earlier (the pilot rounds were desk-4) gets a warning from the season's
    model scoring (hub_dataset_v2.model_run on the staged v3s1 season), and a release build refuses any model run with
    a warning; the same round on the current desk gets none of those. (A release of the stand-in itself stops
    earlier: it is a dry run with stand-in seismograms.)"""
    import inspect as _inspect

    from tsunamisim_v3.seismic import desk as DK

    HSN, HD = mods["hub_seasons"], mods["hub_dataset_v2"]
    import v2_season_report as rep

    assert 'model runs with warnings, not for a release' in _inspect.getsource(HD.build)
    for version, refused in (("v3-desk-4", True), ("v3-desk-5", True), (DK.DESK_VERSION, False)):
        cfg = config(mods, standin, tmp_path / f"c-{version}.json",
                     runs=_round_as(Path(standin["runs"]), tmp_path / version, version))
        spec = cfg["seasons"][0]
        season = HSN.Season(spec)
        sel = season.select()
        stage = HSN.stage_public(season, sel, HSN.labelled_report(season, cfg), tmp_path / f"stage-{version}")
        assert HSN.world_of(spec) == "v3s1"
        models = HD.model_run(stage, spec.model_runs[0], {r["episode_id"] for r in sel}, rep,
                              tmp_path / f"models-{version}", cfg["labels"], None, HSN.world_of(spec))
        warns = [w for m in models for w in m["score"].get("warnings") or []]
        assert any(version in w for w in warns) is refused, warns
        if not refused:
            assert warns == []


def test_the_space_shows_full_desk_answers_and_loads_long_ones_when_opened(mods, standin, v3s1_log, tmp_path):
    """A runner-4 v3s1 log on the Space: every desk answer as the agent received it; a long one stays out of the
    replay file, written once as data/shown/<sha256>.txt, which the viewer fetches only when its request is opened."""
    from tsunamisim_core import logs as L

    lg, side = v3s1_log["log"], v3s1_log["side"]
    runs = tmp_path / "runs" / "v3fake"
    (runs / "episodes").mkdir(parents=True)
    p = runs / "episodes" / f"{lg['event']['event_id']}.v3fake.json"
    L.write_log(lg, p)
    L.shown_path(p).write_bytes(L.shown_bytes(side))
    (runs / "results.jsonl").write_text(json.dumps(L.result_row(lg)) + "\n")
    cfg = config(mods, standin, tmp_path / "c.json", runs=runs,
                 model_runs=[{"dir": "x", "tag": "v3fake", "label": "Scripted v3s1 player"}])
    mods["hub_space_v2"].build(cfg, tmp_path / "space", quiet=True, allow_placeholders=True)
    rep = json.loads((tmp_path / "space" / "data" / "replays" / f"{lg['event']['event_id']}__v3fake.json").read_text())
    av = rep["agent_view"]
    assert av["fidelity"]["differ"] == 0 and av["fidelity"]["desk_full"] == 7 and "full_texts" not in av
    reqs = av["pages"][0]["requests"]
    shown_dir = tmp_path / "space" / "data" / "shown"
    assert sorted(f.stem for f in shown_dir.glob("*.txt")) == sorted(side["texts"])
    for i in (6, 7):
        sha = reqs[i]["full"]["sha256"]
        assert (shown_dir / f"{sha}.txt").read_text() == v3s1_log["received"][i] == side["texts"][sha]
        assert v3s1_log["received"][i] not in json.dumps(rep)                     # not in the replay file itself
    assert rep["warnings"] == []
    js = (tmp_path / "space" / "app.js").read_text()
    assert "details[data-full]" in js and "data/shown/${d.dataset.full}.txt" in js and "'toggle'" in js
    # the dataset publishes the side file beside the log, byte for byte, and scores the round without a warning
    import v2_season_report as rep_mod

    HSN, HD = mods["hub_seasons"], mods["hub_dataset_v2"]
    spec = cfg["seasons"][0]
    season = HSN.Season(spec)
    sel = season.select()
    stage = HSN.stage_public(season, sel, HSN.labelled_report(season, cfg), tmp_path / "stage")
    models = HD.model_run(stage, spec.model_runs[0], {r["episode_id"] for r in sel}, rep_mod, tmp_path / "models",
                          cfg["labels"], None, HSN.world_of(spec))
    assert [m["score"]["warnings"] for m in models] == [[]]
    pub = tmp_path / "models" / models[0]["dir"] / "episodes"
    assert (pub / L.shown_path(p).name).read_bytes() == L.shown_path(p).read_bytes()
    assert L.read_shown(L.shown_path(pub / f"{p.stem}.json.gz")) == side["texts"]
