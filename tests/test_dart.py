"""Offline tests for DART parsing, cleaning, the release model, visibility, residuals and the shipped files."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsunamisim_core import dart as D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v1"
KAM = "2025-07-29-kamchatka"


def _line(t: float, tt: int, h: float) -> str:
    from datetime import UTC, datetime

    d = datetime.fromtimestamp(t, tz=UTC)
    return f"{d:%Y %m %d %H %M %S} {tt} {h:.3f}"


def _synthetic(origin: float) -> str:
    """15-min data for 3.5 days, a 1-min back-fill from 1 h before the trigger, a 15-s burst at the trigger,
    fills, an exact duplicate and a shifted duplicate hour."""
    lines = ["#YY  MM DD hh mm ss T   HEIGHT", "#yr  mo dy hr mn  s -        m"]
    t0 = origin - 3.5 * 86400
    t = t0 - t0 % 900
    while t <= origin + 86400:
        h = 5000 + 0.5 * math.sin(2 * math.pi * t / (12.42 * 3600))
        lines.append(_line(t, 1, 9999.0 if t > origin else h))  # standard mode stops (fill) after the trigger
        t += 900
    trig = origin + 150 - (origin + 150) % 15
    start = trig - 3600 - (trig - 3600) % 3600  # back-fill from the whole hour before
    t = start
    while t <= origin + 4 * 3600:
        lines.append(_line(t, 2, 5000.1))
        t += 60
    for k in range(16):
        lines.append(_line(trig + 15 * k, 3, 5000.2))
    lines.append(lines[-1])  # exact duplicate
    hour = start + 3600 * 2 - (start % 3600)
    for k in range(60):  # shifted copy of the 1-min data by +15 s for one hour
        lines.append(_line(hour + 60 * k + 15, 2, 5000.1))
    return "\n".join(lines) + "\n", trig, start


def test_parse_clean_trigger_release() -> None:
    origin = D.epoch("2025-07-29T23:24:52Z")
    text, trig, _start = _synthetic(origin)
    rows, bad = D.parse_ndbc_text(text + "garbage line\n")
    assert bad == 1
    clean, st = D.clean_rows(rows)
    assert st["fill"] > 0 and st["exact_duplicate"] == 1 and st["shifted_duplicate"] == 60
    assert all(h < 9999 for _, _, h in clean)
    b = D.build_samples(clean, origin)
    assert b["trigger_utc"] == D.iso(trig) and b["trigger_basis"] == "15-s burst"
    s = b["samples"]
    times = [D.epoch(x[0]) for x in s]
    assert all(b2 > a for a, b2 in itertools.pairwise(times))
    for t_iso, _h, mode, rel_iso in s:
        t, rel = D.epoch(t_iso), D.epoch(rel_iso)
        assert rel >= t
        if mode == 15.0:
            assert (rel - D.LATENCY_S) % D.BATCH_S == 0 and t < rel - D.LATENCY_S <= t + D.BATCH_S
        elif mode == 1.0 and t < trig:
            assert rel == trig + D.LATENCY_S  # back-fill
        else:
            assert rel == t + D.LATENCY_S
    assert D.epoch(s[0][0]) >= origin - D.WINDOW_BEFORE_S and D.epoch(s[-1][0]) <= origin + D.WINDOW_AFTER_S


def test_retrieved_blocks_are_not_triggers() -> None:
    origin = D.epoch("2021-03-04T19:28:33Z")
    rows = [(origin - 86400 + 900 * k, 1, 5000.0) for k in range(200)]
    blk = origin + 2.5 * 3600
    blk -= blk % 3600
    rows += [(blk + 60 * k, 2, 5000.0) for k in range(120)]  # two whole clock hours, no burst
    rows += [(origin - 20 * 3600 + 15 * k, 3, 5000.0) for k in range(240)]  # one hour of 15-s data
    rows.sort()
    b = D.build_samples(rows, origin)
    assert b["trigger_utc"] is None
    assert b["retrieved_1min_blocks"] and b["retrieved_15s_blocks"]
    for t_iso, _h, mode, rel_iso in b["samples"]:
        if mode == 1.0:
            assert D.epoch(rel_iso) > origin + D.WINDOW_AFTER_S  # withheld for the whole episode
        if mode == 0.25:
            assert D.epoch(rel_iso) <= origin


def test_tide_fit_recovers_synthetic_tide() -> None:
    t = np.arange(0, 4 * 86400, 900.0)
    w = {k: np.radians(v) / 3600.0 for k, v in D.CONSTITUENTS_DEG_PER_H.items()}
    h = 4000 + 0.6 * np.cos(w["M2"] * t + 0.3) + 0.2 * np.cos(w["S2"] * t) + 0.25 * np.cos(w["K1"] * t + 1.0) \
        + 0.15 * np.cos(w["O1"] * t + 2.0) + 0.1 * np.cos(w["N2"] * t)
    fit = t < 3 * 86400
    h_sp = h.copy()
    h_sp[50] += 25.0  # a transmission spike
    pred, method = D.tide_fit(t[fit], h_sp[fit], np.full(fit.sum(), 15.0))
    assert method == "harmonic-M2S2N2K1O1"
    err = h[~fit] - pred(t[~fit])
    assert np.sqrt(np.mean(err**2)) < 0.03


def test_spike_mask_does_not_flag_tsunami() -> None:
    t = np.arange(600) * 60.0
    wave = 1.8 * np.exp(-(((t - 18000) / 900.0) ** 2)) * np.sin(2 * np.pi * t / 1200.0)
    h = 5000 + wave
    assert not D.spike_mask(h).any()
    h[100] += 30.0
    m = D.spike_mask(h)
    assert m[100] and m.sum() == 1


@pytest.fixture(scope="module")
def kam21416() -> dict:
    return D.load(KAM, "21416")


def test_kamchatka_21416_trigger_backfill_crest(kam21416: dict) -> None:
    r = kam21416
    assert r["trigger_utc"] == "2025-07-29T23:26:30Z" and r["trigger_basis"] == "15-s burst"
    s = {x[0]: x for x in r["samples"]}
    assert s["2025-07-29T22:00:00Z"][2] == 1.0 and s["2025-07-29T22:00:00Z"][3] == "2025-07-29T23:29:30Z"
    assert s["2025-07-29T23:26:30Z"][2] == 0.25
    assert all(x[1] < 9999 for x in r["samples"])
    sh = [x for x in r["processing"]["files"] if x.get("shifted_duplicate")]
    assert sh and sh[0]["fill"] > 0
    o = r["origin"]
    q = D.residual(r, o + 6 * 3600)
    m = (q["t"] > o + 15 * 60) & (q["t"] < o + 3 * 3600) & ~q["spike"]
    crest = float(np.max(q["residual"][m]))
    assert 0.75 < crest < 0.95  # about 0.85 m
    assert q["method"] == "harmonic-M2S2N2K1O1"


def test_kamchatka_others_recorded() -> None:
    ev = json.loads((DATA / "darts.json").read_text())["events"][KAM]
    stations = {d["station"]: d for d in ev["darts"]}
    for st in ("21416", "21419", "21415"):
        assert st in stations
    assert stations["21419"]["triggered"]


def test_visible_is_causal(kam21416: dict) -> None:
    r = kam21416
    now = D.epoch(r["trigger_utc"]) + 60
    v = D.visible(r, now)
    assert v["t"].size and np.all(v["release"] <= now) and np.all(v["t"] <= now)
    # the back-fill is not visible before trigger + latency
    assert not np.any((v["mode"] == 1.0) & (v["t"] < D.epoch(r["trigger_utc"])))
    q1 = D.residual(r, now)
    # changing data released after `now` must not change anything visible at `now`
    samples = [list(x) for x in r["samples"]]
    for x in samples:
        if D.epoch(x[3]) > now:
            x[1] = 0.0
    q2 = D.residual({"samples": samples, "origin_utc": r["origin_utc"]}, now)
    assert np.array_equal(q1["t"], q2["t"]) and np.allclose(q1["residual"], q2["residual"])


def test_residual_tide_uses_only_pre_origin(kam21416: dict) -> None:
    r = kam21416
    o = r["origin"]
    late = o + 20 * 3600
    q = D.residual(r, late)
    samples = [list(x) for x in r["samples"]]
    for x in samples:
        if D.epoch(x[0]) >= o:
            x[1] += 5.0  # post-origin data must not move the tide fit
    q2 = D.residual({"samples": samples, "origin_utc": r["origin_utc"]}, late)
    assert np.allclose(q["tide"], q2["tide"])


def test_shipped_files_and_manifest() -> None:
    darts = json.loads((DATA / "darts.json").read_text())
    events = {e["event_id"] for e in json.loads((DATA / "events.json").read_text())}
    assert set(darts["events"]) == events
    manifest = {m["path"]: m for m in json.loads((DATA / "manifest.d" / "dart.json").read_text())}
    files = sorted((DATA / "events").glob("*/dart/*.json"))
    assert files
    listed = {d["file"] for e in darts["events"].values() for d in e["darts"]}
    assert listed == {str(f.relative_to(ROOT)) for f in files}
    for f in files:
        rel = str(f.relative_to(ROOT))
        assert rel in manifest
        m = manifest[rel]
        assert m["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest() and m["bytes"] == f.stat().st_size
        assert m["nc"] is False and m["licence"] and m["source_url"]
    for ev in darts["events"].values():
        for d in ev["darts"]:
            assert d["distance_km"] <= D.RADIUS_KM
    m = manifest["data/v1/darts.json"]
    assert m["sha256"] == hashlib.sha256((DATA / "darts.json").read_bytes()).hexdigest()


def test_file_format_contract() -> None:
    f = D.path_for(KAM, "21419")
    rec = json.loads(f.read_text())
    for k in ("station", "lat", "lon", "samples", "latency_s", "trigger_utc"):
        assert k in rec
    for x in rec["samples"][:50]:
        assert len(x) == 4 and x[0].endswith("Z") and x[3].endswith("Z") and x[2] in (15.0, 1.0, 0.25)


def test_station_page_entities_are_unescaped() -> None:
    """NDBC writes accented owner names as HTML entities; fetch_dart stores the text (DIMAR, station 32489)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("fetch_dart", ROOT / "scripts" / "fetch_dart.py")
    fd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fd)
    page = ("<h1>Station 32489 - Buenaventura</h1><p>Owned and maintained by Direcci&#243;n General "
            "Mar&#237;tima (DIMAR) - Colombia</p><b>3.000 N 81.200 W</b>")
    meta = fd.parse_ndbc_station(page)
    assert meta["owner"] == "Direcci\u00f3n General Mar\u00edtima (DIMAR) - Colombia"
    assert meta["name"] == "Buenaventura" and meta["current"]["lat"] == 3.0 and meta["current"]["lon"] == -81.2
    for f in [DATA / "darts.json", *sorted((DATA / "events").glob("*/dart/*.json"))]:
        assert "&#" not in f.read_text(), f
