#!/usr/bin/env python3
"""Magnitude-stream emulator (docs/v2/realworld.md, section 3): fetch ComCat histories, fix the split, fit, gate.

Stages (run in order; each is deterministic given its inputs):

  fetch   ComCat search for M >= 7 earthquakes from 2014-01-01 to 2026-12-01, then every event's detail with
          superseded products (the same URL and parser as V1's scripts/fetch_comcat.py). Raw downloads go to
          raw/v2/magstream/ (git-ignored); data/v2/magstream/events.json pins each detail's URL, bytes and sha256.
  split   the train/held-out split, fixed before any fit (data/v2/magstream/split.json): every V1 event that is not
          dev goes to held-out, and of the rest every event whose sha256(comcat id) is 0 mod 3.
  fit     fits tsunamisim_v2.magstream on the train events -> data/v2/magstream/params.json
  gate    held-out calibration of first and W-phase magnitudes, KS tests of the delay distributions
          -> data/v2/magstream/gate.json

A separate stage, not part of "all" (docs/v2/realworld.md, "Magnitude-stream re-test on new events"):

  retest  ComCat search for M >= 7 earthquakes in a fixed window after the fit's data (2026-12-01 to 2026-12-22),
          every event's detail with superseded products through the same fetcher (raw/v2/magstream/retest/,
          git-ignored; data/v2/magstream/retest_events.json pins each file's URL, retrieval time, bytes and sha256),
          then the gate's checks with the fitted params.json on the new events only, and each event's own PITs
          -> data/v2/magstream/retest.json. --offline re-reads the pinned raw files and checks their sha256.

ComCat products are U.S. Government works (public domain). PTWC's own products (source "pt") are kept in the raw
files and dropped from the streams, as the V1 session drops them (contract section 3).

Usage: .venv/bin/python -I scripts/v2_fit_magstream.py fetch|split|fit|gate|all|retest [--offline]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
# V1's ComCat fetcher: http_get (User-Agent) and extract_versions
import fetch_comcat as FC

from tsunamisim_v2 import magstream as MS

RAW = ROOT / "raw" / "v2" / "magstream"
OUT = ROOT / "data" / "v2" / "magstream"
SEARCH = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&eventtype=earthquake&orderby=time-asc"
          "&minmagnitude=7&starttime=2014-01-01&endtime=2026-12-01")
LICENCE = "Public domain (U.S. Government work; USGS ComCat)"
SPLIT_RULE = ("held_out = every V1 event (data/v1/events.json) whose split is not 'dev', plus every other event with "
              "int(sha256(comcat_id), 16) % 3 == 0; train = the rest. Fixed before any fit.")
# The re-test on new events (PLAN M2, "Magnitude stream"): a fixed window that starts where the fit's data ends.
RETEST_RAW = RAW / "retest"
RETEST_START = "2026-12-01"
RETEST_END = "2026-12-22"
RETEST_SEARCH = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&eventtype=earthquake&orderby=time-asc"
                 f"&minmagnitude=7&starttime={RETEST_START}&endtime={RETEST_END}")
RETEST_DRAWS = 4000   # the gate's default
RETEST_NOTE = ("The events were days old when retrieved. ComCat may still add or revise their products and final "
               "magnitude; the pinned files (retrieval time, bytes, sha256) are the snapshot this re-test used.")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def cmd_fetch(args) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    sp = RAW / "search.geojson"
    if not sp.exists():
        if args.offline:
            raise SystemExit("offline and no cached search")
        sp.write_bytes(FC.http_get(SEARCH))
    feats = json.loads(sp.read_text())["features"]
    rows, failures = [], []
    for i, f in enumerate(feats):
        cid = f["id"]
        url = FC.URL.format(cid=urllib.parse.quote(cid))
        p = RAW / "events" / f"{cid}.geojson"
        if not p.exists():
            if args.offline:
                failures.append(cid)
                continue
            try:
                b = FC.http_get(url)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"[magstream] {cid}: FAILED {exc}", flush=True)
                failures.append(cid)
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            time.sleep(1.0)
        b = p.read_bytes()
        pr = f["properties"]
        lon, lat, dep = f["geometry"]["coordinates"]
        rows.append({"comcat_id": cid, "origin_ms": pr["time"], "mag": pr["mag"], "mag_type": pr["magType"],
                     "lat": lat, "lon": lon, "depth_km": dep, "place": pr.get("place"), "url": url,
                     "path": str(p.relative_to(ROOT)), "bytes": len(b), "sha256": sha256_bytes(b),
                     "licence": LICENCE, "nc": False})
        print(f"[magstream] {i + 1}/{len(feats)} {cid} M{pr['mag']} {pr.get('place')}", flush=True)
    write_json(OUT / "events.json", {"search_url": SEARCH, "licence": LICENCE, "n_events": len(rows),
                                     "failures": failures, "events": rows})
    print(f"[magstream] pinned {len(rows)} events, {len(failures)} failures")


def cmd_split(args) -> None:
    ev = json.loads((OUT / "events.json").read_text())["events"]
    v1 = json.loads((ROOT / "data" / "v1" / "events.json").read_text())
    v1_heldout = {e["comcat_id"] for e in v1 if e["split"] != "dev"}
    v1_ids = {e["comcat_id"]: e for e in v1}
    train, held = [], []
    for e in ev:
        cid = e["comcat_id"]
        if cid in v1_heldout or (cid not in v1_ids and int(hashlib.sha256(cid.encode()).hexdigest(), 16) % 3 == 0):
            held.append(cid)
        else:
            train.append(cid)
    split = {"rule": SPLIT_RULE, "train": sorted(train), "held_out": sorted(held),
             "n_train": len(train), "n_held_out": len(held),
             "v1_events_in_held_out": sorted(c for c in held if c in v1_ids),
             "v1_events_in_train": sorted(c for c in train if c in v1_ids)}
    p = OUT / "split.json"
    if p.exists() and not args.force:
        old = json.loads(p.read_text())
        if old["train"] != split["train"] or old["held_out"] != split["held_out"]:
            raise SystemExit("split.json exists and differs; the split is fixed (use --force only to rebuild it)")
    write_json(p, split)
    print(f"[magstream] split: {len(train)} train, {len(held)} held out")


def load_streams(ids: list[str]) -> list[MS.EventStream]:
    ev = {e["comcat_id"]: e for e in json.loads((OUT / "events.json").read_text())["events"]}
    out = []
    for cid in ids:
        geo = json.loads((ROOT / ev[cid]["path"]).read_text())
        rows, _ = FC.extract_versions(geo)
        s = MS.event_stream(cid, geo, rows)
        if s is not None:
            out.append(s)
    return out


def cmd_fit(args) -> None:
    split = json.loads((OUT / "split.json").read_text())
    train = load_streams(split["train"])
    params = MS.fit(train)
    params["fitted_on"] = {"n_train_events": len(train), "n_in_era": sum(MS.in_era(x) for x in train),
                           "split": "data/v2/magstream/split.json",
                           "events_sha256": hashlib.sha256((OUT / "events.json").read_bytes()).hexdigest()}
    write_json(OUT / "params.json", params)
    print(json.dumps(MS.summary(params), indent=1))


def cmd_gate(args) -> None:
    split = json.loads((OUT / "split.json").read_text())
    params = json.loads((OUT / "params.json").read_text())
    held = load_streams(split["held_out"])
    train = load_streams(split["train"])
    rep = MS.gate(params, held, train)
    write_json(OUT / "gate.json", rep)
    print(json.dumps(rep["verdict"], indent=1))


# ---------------------------------------------------------------- re-test on new events

def _utc_iso(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pin(url: str, path: Path, b: bytes, retrieved_utc: str) -> dict:
    return {"url": url, "path": str(path.relative_to(ROOT)), "retrieved_utc": retrieved_utc, "bytes": len(b),
            "sha256": sha256_bytes(b)}


def _pinned_get(url: str, path: Path, pin: dict | None, offline: bool) -> tuple[bytes, str]:
    """The bytes of a re-test download and its retrieval time (UTC). A cached file is used only with a pin of the same
    URL and sha256 (its retrieval time is the pin's); otherwise the file is fetched now, unless offline."""
    if path.exists():
        b = path.read_bytes()
        if pin is None or pin.get("url") != url or pin.get("sha256") != sha256_bytes(b):
            raise SystemExit(f"{path.relative_to(ROOT)} is cached but not pinned with this sha256 in "
                             "retest_events.json; delete it to fetch it again")
        return b, pin["retrieved_utc"]
    if offline:
        raise SystemExit(f"offline and {path.relative_to(ROOT)} is not cached")
    b = FC.http_get(url)
    retrieved = _utc_iso(time.time())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b)
    return b, retrieved


def retest_fetch(offline: bool) -> dict:
    """Search the fixed window, fetch each new event's detail, pin both -> data/v2/magstream/retest_events.json."""
    pins_path = OUT / "retest_events.json"
    old = json.loads(pins_path.read_text()) if pins_path.exists() else {}
    old_ev = {e["comcat_id"]: e for e in old.get("events", [])}
    sp = RETEST_RAW / "search.geojson"
    b, t = _pinned_get(RETEST_SEARCH, sp, old.get("search"), offline)
    search = _pin(RETEST_SEARCH, sp, b, t)
    feats = json.loads(b)["features"]
    fitted = {e["comcat_id"] for e in json.loads((OUT / "events.json").read_text())["events"]}
    rows, failures, already = [], [], []
    for f in feats:
        cid = f["id"]
        if cid in fitted:
            already.append(cid)
            continue
        url = FC.URL.format(cid=urllib.parse.quote(cid))
        p = RETEST_RAW / "events" / f"{cid}.geojson"
        if offline and not p.exists():
            failures.append(cid)
            continue
        fresh = not p.exists()
        try:
            b, t = _pinned_get(url, p, old_ev.get(cid), offline)
        except (RuntimeError, OSError) as exc:   # http_get's failure after its retries; report and continue
            print(f"[magstream retest] {cid}: FAILED {exc}", flush=True)
            failures.append(cid)
            continue
        if fresh:
            time.sleep(1.0)
        geo = json.loads(b)
        pr = geo["properties"]
        lon, lat, dep = geo["geometry"]["coordinates"]
        rows.append({"comcat_id": cid, "origin_ms": pr["time"], "origin_utc": _utc_iso(pr["time"] / 1000.0),
                     "mag": pr["mag"], "mag_type": pr["magType"], "search_mag": f["properties"]["mag"],
                     "lat": lat, "lon": lon, "depth_km": dep, "place": pr.get("place"), **_pin(url, p, b, t),
                     "licence": LICENCE, "nc": False})
        print(f"[magstream retest] {cid} M{pr['mag']} {pr['magType']} {pr.get('place')} (retrieved {t})", flush=True)
    pins = {"window": {"starttime": RETEST_START, "endtime": RETEST_END, "minmagnitude": 7}, "search": search,
            "licence": LICENCE, "note": RETEST_NOTE, "n_events": len(rows), "failures": failures,
            "already_in_events_json": already, "events": rows}
    write_json(pins_path, pins)
    return pins


def retest_stream(comcat_id: str, geo: dict) -> MS.EventStream | None:
    """An event's stream exactly as load_streams builds it: V1's extract_versions, then magstream.event_stream."""
    rows, _ = FC.extract_versions(geo)
    return MS.event_stream(comcat_id, geo, rows)


def retest_event_values(params: dict, s: MS.EventStream, n_draws: int = RETEST_DRAWS) -> dict:
    """One event's place in the model's predictive distributions, computed with the module's functions exactly as
    magstream.gate computes it per event (same seeds and rules, so the values equal the gate's): the randomized PIT of
    the first released magnitude (by simulation) and of the first W-phase magnitude (exact), whether each is inside
    the central 90% (0.05 <= rPIT <= 0.95) and inside the lattice interval, and the PITs of the delays: the first
    release (by simulation), and every channel's first release (exact, truncated to 24 h; a timed channel counted
    from its anchor's first release, and skipped without it). PITs are rounded to 4 decimals, as in gate.json."""
    sc = MS._scenario_of(s)
    rng = np.random.Generator(np.random.PCG64(MS._seed("gate-rpit", s.comcat_id)))
    v_first, v_ww = float(rng.random()), float(rng.random())
    draws_mag, draws_t = [], []
    for k in range(n_draws):
        rows = MS.sample(sc, params, MS._seed("gate", s.comcat_id, k))
        if rows:
            r0 = min(rows, key=lambda r: MS._epoch(r["release_utc"]))
            draws_mag.append(r0["mag"])
            draws_t.append((MS._epoch(r0["release_utc"]) - sc.origin) / 60.0)
    out: dict = {"comcat_id": s.comcat_id, "origin_utc": _utc_iso(s.origin), "mw": s.mw, "lat": s.lat, "lon": s.lon,
                 "depth_km": s.depth_km, "in_era": MS.in_era(s), "n_draws": n_draws,
                 "releases_within_24h": {c: len(s.channels.get(c) or []) for c in MS.CHANNELS},
                 "first_release": None, "first_wphase": None, "channel_first_release": {},
                 "delay_pit": {"first_release": None, "first_wphase": None}}
    fr = MS._first_release(s)
    if fr is not None and draws_mag:
        a = np.round(np.array(draws_mag), 2)
        m = round(fr[1].mag, 2)
        u = MS._rpit(float(np.mean(a < m - 1e-9)), float(np.mean(np.abs(a - m) <= 1e-9)), v_first)
        lo, hi = float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))
        out["first_release"] = {"channel": fr[0], "mag": fr[1].mag, "type": fr[1].mag_type,
                                "delay_min": round(fr[1].delay_min, 2), "rpit": round(u, 4),
                                "inside_central_90": bool(0.05 <= u <= 0.95), "lattice_interval": [lo, hi],
                                "inside_lattice_interval": bool(lo - 1e-9 <= m <= hi + 1e-9)}
        tt = np.array(draws_t)
        pit = float(np.mean(tt < fr[1].delay_min) + 0.5 * np.mean(tt == fr[1].delay_min))
        out["delay_pit"]["first_release"] = round(pit, 4)
    p = params["channels"]["us_ww"]
    if s.channels.get("us_ww"):
        r = s.channels["us_ww"][0]
        below, at = MS.first_mag_cdf(r.mag, s.mw, p["mag_first"], p["resolution"])
        u = MS._rpit(below, at, v_ww)
        lo, hi = MS._lattice_interval(s.mw, p["mag_first"], p["resolution"])
        out["first_wphase"] = {"mag": r.mag, "type": r.mag_type, "delay_min": round(r.delay_min, 2),
                               "rpit": round(u, 4), "inside_central_90": bool(0.05 <= u <= 0.95),
                               "lattice_interval": [lo, hi],
                               "inside_lattice_interval": bool(lo - 1e-9 <= r.mag <= hi + 1e-9)}
    for c in MS.CHANNELS:
        out["delay_pit"][f"first_delay_{c}"] = None
        if not s.channels.get(c):
            continue
        r = s.channels[c][0]
        row = {"delay_min": round(r.delay_min, 2), "mag": r.mag, "type": r.mag_type, "anchor": MS.ANCHOR.get(c),
               "pit": None}
        out["channel_first_release"][c] = row
        a = MS.ANCHOR.get(c)
        if a is not None and not s.channels.get(a):
            continue
        base = s.channels[a][0].delay_min if a else 0.0
        x = max(1e-6, r.delay_min - base)
        d = params["channels"][c]["delay"]
        u = MS.delay_cdf(x, d, s.mw) / MS.delay_cdf(MS.HORIZON_MIN - base, d, s.mw)
        row["pit"] = round(u, 4)
        if a:
            row["delay_after_anchor_min"] = round(x, 2)
        out["delay_pit"][f"first_delay_{c}"] = round(u, 4)
    out["delay_pit"]["first_wphase"] = out["delay_pit"]["first_delay_us_ww"]
    return out


def _nan_to_none(x):
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_nan_to_none(v) for v in x]
    return x


def _check_against_gate(rep: dict, values: list[dict]) -> None:
    """The per-event values must be the gate's: the same rPITs in its rows and, with one event, KS D = max(u, 1 - u)
    for every delay (n = 0 where the event has no such delay)."""
    era = [e for e in values if e["in_era"]]
    bad = []
    for key, rows in (("first_release", rep["first_release_rows"]), ("first_wphase", rep["wphase_rows"])):
        got = {r["comcat_id"]: r["rpit"] for r in rows}
        want = {e["comcat_id"]: e[key]["rpit"] for e in era if e[key] is not None}
        if got != want:
            bad.append((key, got, want))
    if len(era) == 1:
        e = era[0]
        pairs = [("ks_first_release_delay", e["delay_pit"]["first_release"]),
                 ("ks_wphase_delay", e["delay_pit"]["first_wphase"])]
        pairs += [(f"ks_first_delay_{c}", e["delay_pit"][f"first_delay_{c}"]) for c in MS.CHANNELS]
        for k, u in pairs:
            ck = rep["checks"][k]
            ok = ck["n"] == 0 if u is None else (ck["n"] == 1 and abs(ck["D"] - max(u, 1.0 - u)) <= 1.01e-4)
            if not ok:
                bad.append((k, ck, u))
    if bad:
        raise RuntimeError(f"per-event values differ from magstream.gate: {bad}")


def at_origin_rows(rows: list[dict], origin: float) -> list[dict]:
    """An event's NTWC (source `at`) origin rows as V1's extract_versions gives them, with their release offsets."""
    return [{"release_utc": r["release_utc"], "release_after_origin_s": round(MS._epoch(r["release_utc"]) - origin, 1),
             "mag": r["mag"], "mag_type": r["mag_type"], "review_status": r["review_status"],
             "release_suspect": r["release_suspect"]}
            for r in rows if r["source"] == "at" and r["product"] == "origin"]


def _suspect_at_events() -> list[dict]:
    """The fitted events (events.json) whose NTWC origins are all flagged release_suspect, so none gives a delay."""
    split = json.loads((OUT / "split.json").read_text())
    train = set(split["train"])
    out = []
    for e in json.loads((OUT / "events.json").read_text())["events"]:
        geo = json.loads((ROOT / e["path"]).read_text())
        rows, _ = FC.extract_versions(geo)
        at = at_origin_rows(rows, geo["properties"]["time"] / 1000.0)
        if at and all(r["release_suspect"] for r in at):
            out.append({"comcat_id": e["comcat_id"], "origin_utc": _utc_iso(e["origin_ms"] / 1000.0),
                        "split": "train" if e["comcat_id"] in train else "held_out",
                        "release_after_origin_s": [r["release_after_origin_s"] for r in at]})
    return out


def _ntwc_drift(train: list[MS.EventStream], values: list[dict], at_rows: dict[str, list[dict]]) -> dict:
    """PLAN M2's NTWC delay question: the train events' median first `at` delay in 2017-2020 and 2021-2026 (from the
    origin's UTC year), and each new event's own `at` delay beside them, or why it has none. No trend is read."""
    groups: dict[str, list[float]] = {"2017-2020": [], "2021-2026": []}
    for s in train:
        if MS.in_era(s) and s.channels.get("at"):
            y = datetime.fromtimestamp(s.origin, tz=UTC).year
            groups["2017-2020" if y <= 2020 else "2021-2026"].append(s.channels["at"][0].delay_min)
    rows = []
    for e in values:
        a = e["channel_first_release"].get("at")
        d = a["delay_min"] if a else None
        ats = at_rows.get(e["comcat_id"], [])
        if d is not None:
            why = None
        elif ats and all(r["release_suspect"] for r in ats):
            why = ("NTWC's origin is in ComCat, but its updateTime is less than 60 s after its own event time, so V1's "
                   "extract_versions flags it release_suspect (not a real publication time) and the stream drops it, "
                   "as for the fitted events: its delay is unknown.")
        elif ats:
            why = "NTWC's origin rows fall outside the 24 h horizon or carry no magnitude."
        else:
            why = "No NTWC origin in ComCat."
        rows.append({"comcat_id": e["comcat_id"], "at_first_delay_min": d,
                     "at_delay_pit": e["delay_pit"]["first_delay_at"], "no_delay_reason": why,
                     "at_origin_rows": ats,
                     "share_of_train_delays_below": None if d is None else
                     {k: round(float(np.mean(np.array(v) < d)), 4) for k, v in groups.items() if v}})
    return {"question": ("PLAN M2, magnitude stream: the train events' median NTWC (`at`) first delay rose from "
                         "2017-2020 to 2021-2026; the NTWC delay gets a year trend if the re-test still shows the "
                         "drift."),
            "train_at_first_delay": {k: {"n": len(v), "median_min": round(float(np.median(v)), 2) if v else None}
                                     for k, v in groups.items()},
            "events": rows,
            "fitted_events_with_only_suspect_at_origins": _suspect_at_events(),
            "reading": ("Recorded, not decided: the new events give too few NTWC delays to show or rule out a trend. "
                        "The question stays open for the follow-up re-test.")}


def _binomial_range(n: int, p: float = 0.9, level: float = 0.95) -> list[float] | None:
    """The central `level` range of the coverage share of a correct p-interval at n events (Binomial(n, p) / n)."""
    if n == 0:
        return None
    a = (1.0 - level) / 2.0
    return [float(stats.binom.ppf(a, n, p) / n), float(stats.binom.ppf(1.0 - a, n, p) / n)]


def retest_verdict(n: int) -> dict:
    rng = _binomial_range(n)
    if n == 0:
        text = "n = 0: no new event in the window; nothing was checked."
    elif n == 1:
        text = (f"n = 1: descriptive, not a test. One event cannot test the 90% coverage (at n = 1 the 95% binomial "
                f"range for a 90% interval is [{rng[0]:g}, {rng[1]:g}], every possible value) or the delay "
                "distributions (a KS test of a single PIT). The pass flags under 'gate' are kept as the function "
                "returns them and are not read as results: at n = 1 a coverage is 0 or 1, never inside 0.85-0.95, "
                "and the KS p-values come from an asymptotic formula.")
    else:
        text = (f"n = {n}: read the coverage checks against the binomial range and the KS tests as one Holm-corrected "
                "family (PLAN M2, decision 12's restated gate); a small n is still weak evidence.")
    return {"n_events": n, "binomial_95pct_range_of_90pct_coverage": rng,
            "binomial_range_rule": "central 95% of Binomial(n, 0.9) / n (scipy.stats.binom.ppf at 0.025 and 0.975)",
            "statement": text,
            "follow_up": ("Repeat this re-test in the follow-up update, with a later window, once enough new M >= 7 "
                          "events exist.")}


def cmd_retest(args) -> None:
    pins = retest_fetch(args.offline)
    params = json.loads((OUT / "params.json").read_text())
    split = json.loads((OUT / "split.json").read_text())
    train = load_streams(split["train"])
    streams, provenance, at_rows, no_stream = [], {}, {}, []
    for e in pins["events"]:
        geo = json.loads((ROOT / e["path"]).read_text())
        s = retest_stream(e["comcat_id"], geo)
        if s is None:
            no_stream.append(e["comcat_id"])
            continue
        streams.append(s)
        rows, _ = FC.extract_versions(geo)
        at_rows[e["comcat_id"]] = at_origin_rows(rows, s.origin)
        hours = (datetime.fromisoformat(e["retrieved_utc"]).timestamp() - s.origin) / 3600.0
        after = [r["release_utc"] for r in rows if MS._epoch(r["release_utc"]) > s.origin]
        provenance[e["comcat_id"]] = {
            "retrieved_utc": e["retrieved_utc"], "sha256": e["sha256"], "final_mag_at_retrieval": e["mag"],
            "final_mag_type_at_retrieval": e["mag_type"], "place": e["place"],
            "hours_after_origin_at_retrieval": round(hours, 2), "full_24h_horizon_observed": bool(hours >= 24.0),
            "n_product_rows": len(rows), "last_product_update_utc": max(after, default=None),
            "rows_not_after_origin": [{"source": r["source"], "product": r["product"], "release_utc": r["release_utc"],
                                       "days_before_origin": round((s.origin - MS._epoch(r["release_utc"])) / 86400.0,
                                                                   2)}
                                      for r in rows if MS._epoch(r["release_utc"]) <= s.origin]}
    values = []
    for s in streams:
        v = retest_event_values(params, s)
        v["provenance"] = provenance[s.comcat_id]
        values.append(v)
        print(f"[magstream retest] {s.comcat_id}: {json.dumps({k: v[k] for k in ('first_release', 'first_wphase')})}"
              f" delay PITs {json.dumps(v['delay_pit'])}", flush=True)
    n = sum(e["in_era"] for e in values)
    rep = None
    if n:
        rep = MS.gate(params, streams, train, n_draws=RETEST_DRAWS)
        _check_against_gate(rep, values)
    out = {"version": MS.VERSION,
           "params": "data/v2/magstream/params.json",
           "params_sha256": sha256_bytes((OUT / "params.json").read_bytes()),
           "params_fitted_on_this_events_json": params["fitted_on"]["events_sha256"]
           == sha256_bytes((OUT / "events.json").read_bytes()),
           "pins": "data/v2/magstream/retest_events.json",
           "pins_sha256": sha256_bytes((OUT / "retest_events.json").read_bytes()),
           "window": pins["window"], "search_url": pins["search"]["url"],
           "search_retrieved_utc": pins["search"]["retrieved_utc"], "note": RETEST_NOTE,
           "n_train_streams": len(train), "n_events": len(values), "n_in_era": n, "no_stream": no_stream,
           "fetch_failures": pins["failures"], "events": values,
           "gate": _nan_to_none(rep),
           "gate_note": ("magstream.gate(params, new events, train streams of split.json, n_draws=4000) as returned, "
                         "with NaN (a check with no data) written as null. Its per-event rPITs and, at n = 1, its KS "
                         "D = max(u, 1 - u) were checked against 'events'."),
           "ntwc_delay_drift": _ntwc_drift(train, values, at_rows),
           "verdict": retest_verdict(n)}
    write_json(OUT / "retest.json", out)
    print(json.dumps(out["verdict"], indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["fetch", "split", "fit", "gate", "all", "retest"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for c in (["fetch", "split", "fit", "gate"] if args.cmd == "all" else [args.cmd]):
        {"fetch": cmd_fetch, "split": cmd_split, "fit": cmd_fit, "gate": cmd_gate, "retest": cmd_retest}[c](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
