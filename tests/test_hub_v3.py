"""The 0.3.0 release path (scripts/hub_*.py with hub/v3): the seismograms' format and terms, whose are published, the
refusals of a release build, the replay's seismic block, and the placeholder list. Everything runs on STAND-IN data."""

from __future__ import annotations

import inspect
import io
import json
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


def config(mods, standin, path: Path, release=False, **season):
    cfg = json.loads((ROOT / "hub" / "v3" / "dryrun.json").read_text())
    cfg.update(release=release, dry_run=not release)
    cfg["seasons"][0].update(dir=standin["season"], **season)
    cfg["seasons"][0]["model_runs"][0]["dir"] = standin["runs"]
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

def test_samples_round_trip_exactly(mods):
    S = mods["hub_seismic"]
    rng = np.random.default_rng(1)
    ends = np.array([-2**31, 2**31 - 1, 0, -1, 1, S.GAP, 2**31 - 1], np.int32)
    for x in (np.zeros(0, np.int32), ends, rng.integers(-2**31, 2**31, 5000).astype(np.int32)):
        y = S.decode(S.encode(x))
        assert y.dtype == np.int32 and np.array_equal(x, y)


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
                    assert set(f.files) == {"ids", "t0", "ptr", "z"}
    for sh in d.glob("seasons/toy/*/*.tar"):
        if sh.parent.name != "seismic":
            with tarfile.open(sh) as tf:
                assert not any("/seismic/" in n for n in tf.getnames())
    card = (d / "README.md").read_text()
    assert "failed its first rule" in card and "<!-- known_gaps -->" not in card and "DRY RUN" in card
    assert "10.21420/G19Y-9D40" in card and (d / "LICENSES" / "CC-BY-4.0.txt").exists()


def test_unpack_restores_the_seismograms(mods, standin, built, tmp_path):
    mods["hub_seasons"].unpack(built / "dataset", "toy", tmp_path / "toy")
    src = Path(standin["season"]) / "root" / "events"
    for f in src.glob("*/seismic/*"):
        assert (tmp_path / "toy" / "root" / "events" / f.relative_to(src)).read_bytes() == f.read_bytes()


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
