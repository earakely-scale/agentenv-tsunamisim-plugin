#!/usr/bin/env python3
"""Mwp and the picker on real earthquakes, as a desk with this station set would compute them (decision T13;
docs/v3/seismic_tools.md, 3.3): what the formula reads on the real Earth, to set beside what it reads on the world's
own records (section 3.2).

Stages:

  events   the USGS ComCat events (FDSN event service, GeoJSON) of magnitude >= MINMAG and depth <= MAXDEPTH km in
           [START, END) -> EVENTS (each event's id, origin, hypocentre, USGS's preferred magnitude and its type; each
           query's URL, the response's SHA-256 and the time it was retrieved; --append adds a query's events)
  fetch    per event: the P-band channel (realnoise.choose_channels at the origin: BHZ, else HHZ) of every station of
           the fixed set (stations_v1.json) within 5-90 degrees, over [origin - 600 s, origin + 1,800 s], from each
           network's data centre (v3_fetch_seisnoise.py's requests, its User-Agent and limits)
           -> RAW/mseed/ev_<id>/, RAW/manifest_ev_<id>.json
  measure  per event and station: the record decimated to 5 samples/s as the P band is (realnoise.decimate), counts
           divided by the channel's sensitivity (the station book at the origin), the picker (default threshold) on
           iasp91's first P +- 30 s from USGS's hypocentre, Mwp (tools.mwp.station_mwp) with the pick and with
           iasp91's P as the onset, the window ending at iasp91's S or P + 120 s; per event the network Mwp (the
           mean at 15-90 degrees, and at 5-90), raw and with Whitmore's correction; summaries by magnitude leave
           out an event with another listed event in the 3 hours before it (whose waves fill its baseline) -> OUT

usage:
  v3_seis_mwp_real.py events EVENTS [--start 2016-01-01] [--end 2026-01-01] [--minmag 7.5] [--maxdepth 70] [--append]
  v3_seis_mwp_real.py fetch EVENTS --raw RAW --book BOOK [--stations JSON]
  v3_seis_mwp_real.py measure EVENTS --raw RAW --book BOOK --out OUT [--stations JSON]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v3_fetch_seisnoise as F

from tsunamisim_v3.seismic import realnoise as RN
from tsunamisim_v3.seismic.tools import arrivals as AR
from tsunamisim_v3.seismic.tools import mwp as MWP
from tsunamisim_v3.seismic.tools import picker as PK

MWP_REAL_VERSION = "v3seis-mwpreal-1"
USGS_EVENTS = "https://earthquake.usgs.gov/fdsnws/event/1/query"
BEFORE_S = 600.0
AFTER_S = 1800.0
SEARCH_S = 30.0
TELE_DEG = 15.0
DIST_DEG = (5.0, 90.0)
PRECEDED_S = 3 * 3600.0


def cmd_events(a):
    q = {"format": "geojson", "starttime": a.start, "endtime": a.end, "minmagnitude": a.minmag,
         "maxdepth": a.maxdepth, "orderby": "time-asc"}
    url = USGS_EVENTS + "?" + urllib.parse.urlencode(q)
    st, body, _ = F.http(url)
    if st != 200:
        raise SystemExit(f"USGS event service: HTTP {st}")
    d = json.loads(body)
    ev = []
    for f in d["features"]:
        p, (lon, lat, z) = f["properties"], f["geometry"]["coordinates"]
        ev.append({"id": f["id"], "time": p["time"] / 1000.0, "utc": F.ts(p["time"] / 1000.0), "lat": lat, "lon": lon,
                   "depth_km": z, "mag": p["mag"], "mag_type": p["magType"], "place": p["place"]})
    query = {"source": url, "user_agent": F.UA, "retrieved_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "response_sha256": F.sha(body), "events": len(ev)}
    path = Path(a.events)
    old = json.loads(path.read_text()) if a.append and path.exists() else {"queries": [], "events": []}
    have = {e["id"] for e in old["events"]}
    events = sorted(old["events"] + [e for e in ev if e["id"] not in have], key=lambda e: e["time"])
    F.write_json(path, {"version": MWP_REAL_VERSION, "queries": old["queries"] + [query], "events": events})
    print(len(ev), "events from the query,", len(events), "in the file", flush=True)


def station_set(path: str) -> dict:
    d = json.loads(Path(path).read_text())
    return {s["id"]: s for s in d["stations"]}


def event_choice(book: dict, stations: dict, ev: dict) -> dict:
    """{sid: (loc, cha, distance)} for the set's stations within 5-90 degrees that have a P-band channel open."""
    ch = RN.choose_channels(book["epochs"], ev["time"])
    out = {}
    for sid, s in stations.items():
        c = ch.get(sid)
        if not c or not c["p"]:
            continue
        d = AR.distance_azimuth(ev["lat"], ev["lon"], s["lat"], s["lon"])[0]
        if DIST_DEG[0] <= d <= DIST_DEG[1]:
            out[sid] = (c["loc"], c["p"], d)
    return out


def cmd_fetch(a):
    raw = Path(a.raw)
    F.BLOCK_FILE = raw / "blocked_hosts.json"       # a long 429 stops requests to that host (as the noise build)
    book = json.loads(Path(a.book).read_text())
    stations = station_set(a.stations)
    for ev in json.loads(Path(a.events).read_text())["events"]:
        label = f"ev_{ev['id']}"
        man = raw / f"manifest_{label}.json"
        if man.exists() and all(r["status"] in F.OK_STATUS for r in F.flat(json.loads(man.read_text())["requests"])):
            print(label, "done", flush=True)
            continue
        choice = event_choice(book, stations, ev)
        t0, t1 = ev["time"] - BEFORE_S, ev["time"] + AFTER_S
        jobs = []
        for net in RN.NETWORKS:
            lines = [f"{sid.split('.')[0]} {sid.split('.')[1]} {loc or '--'} {cha} {F.ts(t0)} {F.ts(t1)}"
                     for sid, (loc, cha, _d) in sorted(choice.items()) if sid.split(".")[0] == net]
            n = F.CHUNK_DC.get(F.NET_DC[net], F.CHUNK)
            for k in range(0, len(lines), n):
                jobs.append((net, k // n, lines[k:k + n]))
        t = time.time()
        res = F.run_jobs(jobs, label, raw)
        F.write_json(man, {"event": ev, "span_utc": [F.ts(t0), F.ts(t1)], "user_agent": F.UA,
                           "choice": {k: list(v) for k, v in choice.items()}, "requests": res,
                           "seconds": round(time.time() - t, 1), "bytes": sum(r["bytes"] for r in res)})
        print(label, ev["utc"], ev["mag"], len(choice), "stations", sum(r["bytes"] for r in res) / 1e6, "MB",
              [r["status"] for r in F.flat(res) if r["status"] != 200], flush=True)


def _stats(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], np.float64)
    if not x.size:
        return {"n": 0}
    q = np.quantile(x, [0.05, 0.5, 0.95])
    return {"n": int(x.size), "mean": round(float(x.mean()), 3),
            "sd": round(float(x.std(ddof=1)), 3) if x.size > 1 else None,
            "p05": round(float(q[0]), 3), "median": round(float(q[1]), 3), "p95": round(float(q[2]), 3)}


def measure_event(raw: Path, book_idx: dict, stations: dict, ev: dict) -> dict:
    label = f"ev_{ev['id']}"
    man = json.loads((raw / f"manifest_{label}.json").read_text())
    choice = {k: tuple(v) for k, v in man["choice"].items()}
    t0 = ev["time"] - BEFORE_S
    n_out = round((BEFORE_S + AFTER_S) * RN.P_FS)
    traces = {}
    for r in F.flat(man["requests"]):
        if not r.get("path"):
            continue
        st, _bad = F.read_mseed(str(raw / r["path"]))
        for tr in st:
            traces.setdefault(f"{tr.stats.network}.{tr.stats.station}", []).append(tr)
    rows = []
    for sid, (loc, cha, dist) in sorted(choice.items()):
        row = {"sid": sid, "dist": round(dist, 3), "cha": cha}
        sel = [tr for tr in traces.get(sid, []) if tr.stats.location == loc and tr.stats.channel == cha]
        net, sta = sid.split(".")
        ep = next((e for e in book_idx.get((net, sta, loc, cha), [])
                   if e["start"] <= ev["time"] and (e["end"] is None or ev["time"] < e["end"])), None)
        if not sel or ep is None:
            row["why"] = "no data" if not sel else "no epoch"
            rows.append(row)
            continue
        fs_in = RN.nominal_rate(sel[0].stats.sampling_rate)
        if fs_in is None:
            row["why"] = "rate"
            rows.append(row)
            continue
        x, _snap, _drift = F.lattice(sel, t0, round((BEFORE_S + AFTER_S) * fs_in), fs_in)
        y = RN.decimate(x, fs_in, RN.P_FS, t0)[0] if abs(fs_in - RN.P_FS) > 1e-9 else x
        y = y[:n_out] if y.size >= n_out else np.concatenate([y, np.full(n_out - y.size, np.nan)])
        v = y / float(ep["sensitivity"])
        rel0 = -BEFORE_S                                    # the trace's clock: seconds after the origin
        tt = AR.travel_times(dist, ev["depth_km"], ("P", "p", "S", "s"))
        tp = min(tt[q] for q in ("P", "p") if q in tt)
        ts_ = min((tt[q] for q in ("S", "s") if q in tt), default=None)
        row["iasp91_p"] = round(tp, 2)
        pk = PK.pick_p(v, rel0, 1.0 / RN.P_FS, (tp - SEARCH_S, tp + SEARCH_S))
        if pk is not None:
            row["pick"] = round(pk.time, 2)
        for tag, onset in (("pick", row.get("pick")), ("iasp91", tp)):
            if onset is None:
                continue
            m = MWP.station_mwp(v, rel0, 1.0 / RN.P_FS, float(onset), ts_, dist)
            row[f"mwp_{tag}"] = round(m.mwp, 4) if m.ok else None
            if not m.ok:
                row[f"mwp_{tag}_why"] = m.reason
        rows.append(row)
    out = {"event": ev, "stations": rows}
    for lab, lo in (("tele", TELE_DEG), ("all", DIST_DEG[0])):
        for tag in ("pick", "iasp91"):
            vals = [r[f"mwp_{tag}"] for r in rows if r["dist"] >= lo and r.get(f"mwp_{tag}") is not None]
            if vals:
                m = float(np.mean(vals))
                out[f"{lab}_{tag}"] = {"n": len(vals), "mean": round(m, 4),
                                       "whitmore": round((m - MWP.WHITMORE[0]) / MWP.WHITMORE[1], 4)}
            else:
                out[f"{lab}_{tag}"] = {"n": 0, "mean": None, "whitmore": None}
    return out


def cmd_measure(a):
    raw = Path(a.raw)
    book = json.loads(Path(a.book).read_text())
    idx: dict = {}
    for e in book["epochs"]:
        idx.setdefault((e["net"], e["sta"], e["loc"], e["cha"]), []).append(e)
    stations = station_set(a.stations)
    evs = json.loads(Path(a.events).read_text())
    per = []
    for ev in evs["events"]:
        if not (raw / f"manifest_ev_{ev['id']}.json").exists():
            continue
        r = measure_event(raw, idx, stations, ev)
        # another listed event in the 3 hours before: its waves fill this one's baseline and noise windows
        r["preceded_by"] = [e["id"] for e in evs["events"] if 0.0 < ev["time"] - e["time"] <= PRECEDED_S]
        per.append(r)
        print(ev["utc"], ev["mag"], ev["mag_type"], {k: r[k] for k in ("tele_iasp91", "tele_pick")}, flush=True)
    bins = [(7.5, 7.8), (7.8, 8.1), (8.1, 8.4), (8.4, 8.7), (8.7, 9.4)]
    summ = {}
    for lo, hi in [(7.5, 9.4), *bins]:
        sel = [r for r in per if lo <= r["event"]["mag"] < hi and not r["preceded_by"]]
        ent = {"events": len(sel)}
        for lab in ("tele", "all"):
            for tag in ("pick", "iasp91"):
                k = f"{lab}_{tag}"
                ent[f"{k}_mean_minus_mw"] = _stats([r[k]["mean"] - r["event"]["mag"] for r in sel
                                                    if r[k]["mean"] is not None])
                ent[f"{k}_whitmore_minus_mw"] = _stats([r[k]["whitmore"] - r["event"]["mag"] for r in sel
                                                        if r[k]["whitmore"] is not None])
                ent[f"{k}_stations"] = _stats([r[k]["n"] for r in sel])
        summ[f"{lo:.1f}-{hi:.1f}"] = ent
    picks = [s["pick"] - s["iasp91_p"] for r in per if not r["preceded_by"] for s in r["stations"]
             if s.get("pick") is not None]
    F.write_json(Path(a.out), {"version": MWP_REAL_VERSION, "queries": evs["queries"],
                               "picker": PK.PICKER_VERSION, "threshold": PK.THRESHOLD, "mwp": MWP.MWP_VERSION,
                               "summary": summ, "excluded": {r["event"]["id"]: r["preceded_by"] for r in per
                                                             if r["preceded_by"]},
                               "pick_minus_iasp91": _stats(picks), "events": per})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("events")
    e.add_argument("events")
    e.add_argument("--start", default="2016-01-01")
    e.add_argument("--end", default="2026-01-01")
    e.add_argument("--minmag", type=float, default=7.5)
    e.add_argument("--maxdepth", type=float, default=70.0)
    e.add_argument("--append", action="store_true", help="add this query's events to EVENTS")
    for name in ("fetch", "measure"):
        p = sub.add_parser(name)
        p.add_argument("events")
        p.add_argument("--raw", required=True)
        p.add_argument("--book", required=True)
        p.add_argument("--stations", default=str(ROOT / "data/v3/seismic/stations_v1.json"))
        if name == "measure":
            p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"events": cmd_events, "fetch": cmd_fetch, "measure": cmd_measure}[a.cmd](a)


if __name__ == "__main__":
    main()
