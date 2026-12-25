#!/usr/bin/env python3
"""Real seismic noise for the seismic desk (docs/v3/seismic_tools.md, 6): the station book, downloads of the real days
V2's seasons use, noise windows in the W and P bands, availability, and a live measurement of data-release latency.

Stages (each idempotent; raw downloads go under RAW, default raw/v3/seisnoise/, git-ignored):

  book     the open networks of decision S4 (tsunamisim_v3.seismic.realnoise.NETWORKS) at their primary FDSN data
           centres: vertical broadband channel epochs (LHZ, BHZ, HHZ) open in 2016-2025, with responses
           (StationXML, level=response; GEOFON without restricted stations) -> RAW/stationxml/<NET>.xml,
           RAW/book.json (every channel epoch: coordinates, rate, sensor, sensitivity, ga-wphase's response misfit)
  fetch    for each requested day D: per network, FDSN dataselect (POST, 40 channels per request, GeoNet 15; two
           requests at a time per data centre, the centres in parallel) of the channels realnoise.choose_channels
           picks at D 12:00 UTC (W band: LHZ else BHZ else HHZ; P band: BHZ else HHZ; a channel serving both bands
           is fetched once), over [D - 1 h, D + 1 d + 2 h]
           -> RAW/mseed/<D>/<NET>_<k>.mseed, RAW/manifest_<D>.json (URL, POST body sha256, bytes, sha256, HTTP
           status, seconds)
  fallback per day: where a chosen channel holds no data, the station's other candidate channels for that band
           (realnoise.candidates) -> RAW/mseed/<D>/fb_<NET>_<k>.mseed, RAW/manifest_<D>_fallback.json (alt choices)
  status   per day: complete (every request of the fetch and the fallback answered 200, 204 or 404) or incomplete;
           exit status 1 if any day is incomplete
  extract  per day: every station's W-band series at 1 sample/s and P-band series at 5 samples/s (counts, the
           channel's own response; realnoise.decimate), availability (the records' own gaps) and band rms ->
           RAW/noise/<D>_{w,p}.npz (ids, t0, fs, int32 counts with INT32_MIN for gaps), RAW/noise/<D>.json
  latency  a live SeedLink capture: every packet's arrival time against its last sample time, per network and
           channel, for SECONDS -> RAW/latency/<server>.jsonl (the box clock: chrony on the AWS time service)
  latency-summary  per network: packet delays, spans and per-station medians -> RAW/latency/summary.json

Every request carries the User-Agent below. Pilot days: realnoise.pilot_days on data/v2/realdays/pool.json.

usage:
  v3_fetch_seisnoise.py book [--raw RAW]
  v3_fetch_seisnoise.py fetch DAY[,DAY...]|pilot [--raw RAW]
  v3_fetch_seisnoise.py fallback DAY[,DAY...]|pilot [--raw RAW]
  v3_fetch_seisnoise.py status DAY[,DAY...]|pilot [--raw RAW]
  v3_fetch_seisnoise.py extract DAY[,DAY...]|pilot [--raw RAW] [--procs 16] [--again]
  v3_fetch_seisnoise.py latency SERVER NETWORKS SECONDS [--raw RAW]
  v3_fetch_seisnoise.py latency-summary [--raw RAW]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import http.client as http_client
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsunamisim_v3.seismic import realnoise as RN

UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
DC = {
    "EarthScope": "https://service.earthscope.org/fdsnws",
    "GEOFON": "https://geofon.gfz.de/fdsnws",
    "EPOSFR": "https://ws.resif.fr/fdsnws",
    "GeoNet": "https://service.geonet.org.nz/fdsnws",
    "NRCAN": "https://earthquakescanada.nrcan.gc.ca/fdsnws",
}
NET_DC = {"IU": "EarthScope", "II": "EarthScope", "US": "EarthScope", "AK": "EarthScope", "AT": "EarthScope",
          "C1": "EarthScope", "AU": "EarthScope", "GE": "GEOFON", "G": "EPOSFR", "NZ": "GeoNet", "CN": "NRCAN"}
CHANNELS = "LHZ,BHZ,HHZ"
BOOK_START, BOOK_END = "2016-01-01T00:00:00", "2026-01-01T00:00:00"
CHUNK = 40                     # channels per POST request
CHUNK_DC = {"GeoNet": 15}      # GeoNet counts channel-day files per request (a 27 h span touches 3 days; limit 60)
INT_GAP = np.iinfo(np.int32).min
LAT_SKIP_S = 120.0             # a SeedLink stream's first two minutes may come from the server's buffer
DC_LIMIT = 2                   # requests at a time per data centre
DC_LOCKS = {k: threading.Semaphore(DC_LIMIT) for k in DC}      # at most two requests at a time per data centre


HTTP_TRIES = 6
MAX_WAIT_S = 600.0             # the longest pause between tries
# A 429 whose Retry-After is longer than MAX_WAIT_S (EarthScope's daily volume limit answers with the seconds until
# 00:00 UTC) ends every request to that host until then, in this run and in later runs on the same RAW
# (RAW/blocked_hosts.json): nothing is sent to it before the time it gave.
BLOCK_FILE: Path | None = None
_BLOCKED: dict[str, float] = {}


def _blocked_until(host: str) -> float:
    if BLOCK_FILE is not None and BLOCK_FILE.exists():
        try:
            _BLOCKED.update({h: max(t, _BLOCKED.get(h, 0.0)) for h, t in json.loads(BLOCK_FILE.read_text()).items()})
        except (OSError, ValueError):
            pass
    return _BLOCKED.get(host, 0.0)


def _block(host: str, until: float) -> None:
    _BLOCKED[host] = max(until, _BLOCKED.get(host, 0.0))
    if BLOCK_FILE is not None:
        BLOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = BLOCK_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(_BLOCKED, indent=1, sort_keys=True) + "\n")
        tmp.replace(BLOCK_FILE)


def http(url: str, body: bytes | None = None, timeout: float = 600.0) -> tuple[int, bytes, float]:
    """(status, body, seconds). A 5xx, a 429 (EarthScope's rate limit; its Retry-After is honoured), a dropped
    connection or a body cut short (IncompleteRead) is retried with a growing pause; -1 when the network failed.
    A 429 asking for more than MAX_WAIT_S blocks the host until the time it gave (BLOCK_FILE): the request and every
    later one to that host return 429 without being sent."""
    req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
    host = url.split("/")[2]
    t0 = time.time()
    st = -1
    for attempt in range(HTTP_TRIES):
        wait = 15.0 * (attempt + 1)
        if time.time() < _blocked_until(host):
            return 429, b"", time.time() - t0
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(), time.time() - t0
        except urllib.error.HTTPError as e:
            st = e.code
            if e.code < 500 and e.code != 429:
                return e.code, b"", time.time() - t0
            ra = e.headers.get("Retry-After") if e.headers else None
            if ra and ra.strip().isdigit():
                if e.code == 429 and float(ra) > MAX_WAIT_S:
                    _block(host, time.time() + float(ra))
                    print(f"{host}: HTTP 429, Retry-After {ra.strip()}: no request to it before "
                          f"{ts(_BLOCKED[host])} UTC", file=sys.stderr, flush=True)
                    return 429, b"", time.time() - t0
                wait = max(wait, float(ra))
            why = f"HTTP {e.code}" + (f", Retry-After {ra.strip()}" if ra else "")
        except (OSError, http_client.HTTPException) as e:
            st = -1
            why = type(e).__name__
        if attempt < HTTP_TRIES - 1:
            print(f"retry {attempt + 2}/{HTTP_TRIES} {url.split('/')[2]}: {why}; waiting {wait:.0f} s",
                  file=sys.stderr, flush=True)
            time.sleep(wait)
    return st, b"", time.time() - t0


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def epoch(s) -> float | None:
    if s in (None, ""):
        return None
    return datetime.fromisoformat(str(s).replace("Z", "")).replace(tzinfo=UTC).timestamp()


def ts(x: float) -> str:
    return datetime.fromtimestamp(x, UTC).strftime("%Y-%m-%dT%H:%M:%S")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------- book

def cmd_book(args):
    from obspy import read_inventory

    raw = Path(args.raw)
    rows, files = [], []
    for net in RN.NETWORKS:
        dc = NET_DC[net]
        q = f"net={net}&cha={CHANNELS}&level=response&starttime={BOOK_START}&endtime={BOOK_END}"
        if dc == "GEOFON":
            q += "&includerestricted=false"
        url = f"{DC[dc]}/station/1/query?{q}"
        path = raw / "stationxml" / f"{net}.xml"
        if not path.exists():
            st, body, _secs = http(url)
            if st != 200:
                print(net, "station query failed", st, flush=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        body = path.read_bytes()
        files.append({"network": net, "data_centre": dc, "url": url, "path": str(path.relative_to(raw)),
                      "bytes": len(body), "sha256": sha(body)})
        inv = read_inventory(io.BytesIO(body), format="STATIONXML")
        n0 = len(rows)
        for nw in inv:
            for sta in nw:
                if getattr(sta, "restricted_status", None) == "closed":
                    continue
                for ch in sta:
                    if ch.code not in ("LHZ", "BHZ", "HHZ") or getattr(ch, "restricted_status", None) == "closed":
                        continue
                    r = ch.response
                    rec = {"net": nw.code, "sta": sta.code, "loc": ch.location_code, "cha": ch.code,
                           "lat": ch.latitude, "lon": ch.longitude, "elev": ch.elevation, "depth": ch.depth,
                           "dip": ch.dip, "sample_rate": ch.sample_rate,
                           "start": ch.start_date.timestamp if ch.start_date else None,
                           "end": ch.end_date.timestamp if ch.end_date else None,
                           "sensor": (ch.sensor.description if ch.sensor else None)}
                    try:
                        paz = r.get_paz()
                        rec.update({"sensitivity": r.instrument_sensitivity.value,
                                    "sensitivity_freq": r.instrument_sensitivity.frequency,
                                    "input_units": r.instrument_sensitivity.input_units,
                                    "transfer": paz.pz_transfer_function_type, "a0": paz.normalization_factor,
                                    "poles": [[p.real, p.imag] for p in paz.poles],
                                    "zeros": [[z.real, z.imag] for z in paz.zeros]})
                        tf = "A" if "RADIANS" in paz.pz_transfer_function_type.upper() else "B"
                        rec["wphase_misfit"] = RN.wphase_response_misfit(paz.poles, paz.zeros,
                                                                         paz.normalization_factor, tf)
                    except Exception as e:  # noqa: BLE001  (a response obspy cannot reduce to one PAZ stage)
                        rec["response_error"] = f"{type(e).__name__}: {str(e)[:120]}"
                    rows.append(rec)
        print(net, dc, len(rows) - n0, "channel epochs", flush=True)
    write_json(raw / "book.json", {"networks": list(RN.NETWORKS), "channels": CHANNELS,
                                   "span": [BOOK_START, BOOK_END], "files": files, "epochs": rows})


def load_book(raw: Path) -> dict:
    return json.loads((raw / "book.json").read_text())


def parse_days(spec: str) -> list[str]:
    if spec == "pilot":
        pool = json.loads((ROOT / "data" / "v2" / "realdays" / "pool.json").read_text())
        return RN.pilot_days(pool["blocks"], 20)
    return spec.split(",")


# ---------------------------------------------------------------- fetch

def day_choice(book: dict, day: str) -> dict:
    t = epoch(day + "T12:00:00")
    return RN.choose_channels(book["epochs"], t)


def flat(requests: list[dict]) -> list[dict]:
    """A manifest's requests with every split request (fetch_one, HTTP 413) replaced by its parts."""
    out = []
    for r in requests:
        out += flat(r["split"]) if r.get("split") else [r]
    return out


def fetch_one(net: str, k: int | str, lines: list[str], day: str, raw: Path, prefix: str = "") -> dict:
    """One POST request -> RAW/mseed/<D>/<prefix><NET>_<k>.mseed. A 413 (GeoNet: more channel-day files than it serves
    at once) is asked again in two halves, chunk k becoming ka and kb, recursively; the record keeps the parts."""
    dc = NET_DC[net]
    url = f"{DC[dc]}/dataselect/1/query"
    body = ("\n".join(lines) + "\n").encode()
    name = f"{k:02d}" if isinstance(k, int) else k
    path = raw / "mseed" / day / f"{prefix}{net}_{name}.mseed"
    if path.exists():
        data = path.read_bytes()
        return {"network": net, "chunk": k, "url": url, "post_sha256": sha(body), "lines": len(lines),
                "path": str(path.relative_to(raw)), "bytes": len(data), "sha256": sha(data), "status": 200,
                "seconds": None, "cached": True}
    with DC_LOCKS[dc]:
        st, data, secs = http(url, body)
    if st == 413 and len(lines) > 1:
        h = len(lines) // 2
        parts = [fetch_one(net, name + tag, part, day, raw, prefix) for tag, part in (("a", lines[:h]), ("b", lines[h:]))]
        return {"network": net, "chunk": k, "url": url, "post_sha256": sha(body), "lines": len(lines), "path": None,
                "bytes": sum(r["bytes"] for r in flat(parts)), "sha256": None, "status": 413,
                "seconds": round(secs, 1), "split": parts}
    if st == 200 and data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return {"network": net, "chunk": k, "url": url, "post_sha256": sha(body), "lines": len(lines),
            "path": str(path.relative_to(raw)) if st == 200 and data else None, "bytes": len(data),
            "sha256": sha(data) if data else None, "status": st, "seconds": round(secs, 1)}


def run_jobs(jobs: list[tuple], day: str, raw: Path, prefix: str = "") -> list[dict]:
    """Run (net, k, lines) requests: one pool per data centre, as many workers as its limit (DC_LOCKS), all data
    centres at once, so a slow centre never holds up the others' requests. Results in the order of jobs."""
    by_dc: dict[str, list[int]] = {}
    for i, (net, _k, _lines) in enumerate(jobs):
        by_dc.setdefault(NET_DC[net], []).append(i)
    res: list = [None] * len(jobs)
    pools = {dc: cf.ThreadPoolExecutor(DC_LIMIT) for dc in by_dc}
    try:
        futs = {pools[dc].submit(fetch_one, *jobs[i], day, raw, prefix): i for dc, idx in by_dc.items() for i in idx}
        for fu in cf.as_completed(futs):
            res[futs[fu]] = fu.result()
    finally:
        for pool in pools.values():
            pool.shutdown()
    return res


def day_lines(choice: dict, net: str, a: float, b: float) -> list[str]:
    """The network's POST lines for one day: each chosen channel once (a station whose W and P bands use the same
    channel, e.g. BHZ where there is no LHZ, is fetched once)."""
    out = []
    for sid, c in sorted(choice.items()):
        n, s = sid.split(".")
        if n != net:
            continue
        for cha in sorted({c["w"], c["p"]} - {None}):
            out.append(f"{n} {s} {c['loc'] or '--'} {cha} {ts(a)} {ts(b)}")
    return out


OK_STATUS = (200, 204, 404)    # 204 (or 404): the data centre holds nothing for that request


def day_complete(raw: Path, day: str, fallback: bool = False) -> bool:
    """Every request of the day's manifest (and of its fallback manifest) answered 200 or 204. A day with a failed
    request (a 5xx after retries, a time-out) is fetched again: files already on disk are kept, the rest re-asked."""
    names = [f"manifest_{day}.json"] + ([f"manifest_{day}_fallback.json"] if fallback else [])
    for name in names:
        path = raw / name
        if not path.exists() or any(r["status"] not in OK_STATUS for r in flat(json.loads(path.read_text())["requests"])):
            return False
    return True


def cmd_status(args):
    """One line per day, complete or incomplete (day_complete with its fallback); exit status 1 if any is incomplete.
    The build's driver asks this after each day's fetch and fallback, and fetches an incomplete day again."""
    raw = Path(args.raw)
    days = parse_days(args.days)
    bad = [d for d in days if not day_complete(raw, d, fallback=True)]
    for d in days:
        print(d, "incomplete" if d in bad else "complete", flush=True)
    sys.exit(1 if bad else 0)


def cmd_fetch(args):
    raw = Path(args.raw)
    book = load_book(raw)
    for day in parse_days(args.days):
        man = raw / f"manifest_{day}.json"
        if man.exists() and day_complete(raw, day):
            print(day, "done", flush=True)
            continue
        d0 = epoch(day + "T00:00:00")
        a, b = RN.day_span(d0)
        choice = day_choice(book, day)
        jobs = []
        for net in RN.NETWORKS:
            lines = day_lines(choice, net, a, b)
            n = CHUNK_DC.get(NET_DC[net], CHUNK)
            for k in range(0, len(lines), n):
                jobs.append((net, k // n, lines[k:k + n]))
        t0 = time.time()
        res = run_jobs(jobs, day, raw)
        write_json(man, {"day": day, "span_utc": [ts(a), ts(b)], "user_agent": UA, "choice": choice,
                         "requests": res, "seconds": round(time.time() - t0, 1),
                         "bytes": sum(r["bytes"] for r in res)})
        print(day, len(choice), "stations", len(res), "requests", sum(r["bytes"] for r in res) / 1e6, "MB",
              round(time.time() - t0), "s", [r["status"] for r in flat(res) if r["status"] != 200],
              "split" if any(r.get("split") for r in res) else "", flush=True)


# ---------------------------------------------------------------- extract

def lattice(traces, t0: float, n: int, fs: float) -> tuple[np.ndarray, float, float]:
    """Place traces on the lattice t0 + k / fs, each trace snapped to the nearest sample (noise is stationary on that
    scale; the largest snap, in samples, is returned and recorded); NaN where no sample. A trace whose stated rate is
    within realnoise.RATE_TOL of fs is laid at fs from its own start time; the largest timing slip this makes at a
    trace's end (seconds) is returned and recorded too. Traces at another nominal rate are left out."""
    y = np.full(n, np.nan)
    snap = drift = 0.0
    for tr in traces:
        fs_tr = tr.stats.sampling_rate
        if RN.nominal_rate(fs_tr) != fs:
            continue
        k0 = (tr.stats.starttime.timestamp - t0) * fs
        k = round(float(k0))
        x = tr.data.astype(np.float64)
        lo, hi = max(0, k), min(n, k + x.size)
        if hi > lo:
            y[lo:hi] = x[lo - k:hi - k]
            snap = max(snap, abs(k0 - k))
            drift = max(drift, x.size * abs(1.0 / fs - 1.0 / fs_tr))
    return y, snap, drift


def has_data(path: Path, a: float, b: float) -> set[str]:
    """The channel ids in a miniSEED file with at least one sample inside [a, b) (record headers only)."""
    from obspy import read

    return {tr.id for tr in read(str(path), format="MSEED", headonly=True)
            if tr.stats.npts and tr.stats.endtime.timestamp >= a and tr.stats.starttime.timestamp < b}


def cmd_fallback(args):
    """Where a chosen channel holds no data on the day, fetch the station's other candidate channels for that band
    (realnoise.candidates) and use the first that has data: a station is out only when all its sensors are."""
    raw = Path(args.raw)
    book = load_book(raw)
    for day in parse_days(args.days):
        out_path = raw / f"manifest_{day}_fallback.json"
        if not day_complete(raw, day):
            print(day, "fallback skipped: the day's fetch is incomplete", flush=True)
            continue
        if out_path.exists() and day_complete(raw, day, fallback=True):
            print(day, "fallback done", flush=True)
            continue
        man = json.loads((raw / f"manifest_{day}.json").read_text())
        a, b = RN.day_span(epoch(day + "T00:00:00"))
        present = set()
        for r in flat(man["requests"]):
            if r["path"]:
                present |= has_data(raw / r["path"], a, b)
        cand = RN.candidates(book["epochs"], epoch(day + "T12:00:00"))
        want: dict[str, list] = {}
        for sid, c in sorted(man["choice"].items()):
            for band in ("w", "p"):
                if c[band] and f"{sid}.{c['loc']}.{c[band]}" not in present:
                    rest = [lc for lc in cand[sid][band] if lc != [c["loc"], c[band]]]
                    if rest:
                        want.setdefault(sid, [])
                        want[sid] += [lc for lc in rest if lc not in want[sid]]
        jobs = []
        for net in RN.NETWORKS:
            lines = [f"{sid.split('.')[0]} {sid.split('.')[1]} {loc or '--'} {cha} {ts(a)} {ts(b)}"
                     for sid in sorted(want) if sid.split(".")[0] == net for loc, cha in want[sid]]
            n = CHUNK_DC.get(NET_DC[net], CHUNK)
            for k in range(0, len(lines), n):
                jobs.append((net, k // n, lines[k:k + n]))
        t0 = time.time()
        res = run_jobs(jobs, day, raw, prefix="fb_") if jobs else []
        got = set()
        for r in flat(res):
            if r["path"]:
                got |= has_data(raw / r["path"], a, b)
        alt = {}
        for sid, c in sorted(man["choice"].items()):
            for band in ("w", "p"):
                if c[band] and f"{sid}.{c['loc']}.{c[band]}" not in present:
                    for loc, cha in cand[sid][band]:
                        if [loc, cha] != [c["loc"], c[band]] and f"{sid}.{loc}.{cha}" in got:
                            alt.setdefault(sid, {})[band] = [loc, cha]
                            break
        write_json(out_path, {"day": day, "requests": res, "asked": want, "alt": alt,
                              "seconds": round(time.time() - t0, 1), "bytes": sum(r["bytes"] for r in res)})
        print(day, "fallback: stations asked", len(want), "found", len(alt), "requests", len(res),
              round(sum(r["bytes"] for r in res) / 1e6, 1), "MB", round(time.time() - t0), "s", flush=True)


def day_picks(raw: Path, day: str) -> tuple[dict, list[str]]:
    """{sid: {band: [loc, cha] | None}} after fallbacks, and the downloaded files."""
    man = json.loads((raw / f"manifest_{day}.json").read_text())
    picks = {sid: {band: ([c["loc"], c[band]] if c[band] else None) for band in ("w", "p")}
             for sid, c in man["choice"].items()}
    files = [str(raw / r["path"]) for r in flat(man["requests"]) if r["path"]]
    fb = raw / f"manifest_{day}_fallback.json"
    if fb.exists():
        f = json.loads(fb.read_text())
        for sid, bands in f["alt"].items():
            picks[sid].update(bands)
        files += [str(raw / r["path"]) for r in flat(f["requests"]) if r["path"]]
    return picks, files


def read_mseed(path: str):
    """(stream, bad records). A file with a corrupt record (GeoNet served one whose data decode short) is read record by
    record, each record's own length, and the records that fail to decode are left out: their samples are gaps."""
    from obspy import Stream, read
    from obspy.io.mseed import InternalMSEEDError
    from obspy.io.mseed.util import get_record_information

    try:
        return read(path, format="MSEED"), 0
    except InternalMSEEDError:
        pass
    data = Path(path).read_bytes()
    st, bad, off = Stream(), 0, 0
    with open(path, "rb") as fh:
        while off < len(data):
            try:
                reclen = get_record_information(fh, offset=off)["record_length"]
            except Exception:  # noqa: BLE001  (no record header here: the rest of the file is unreadable)
                bad += 1
                break
            try:
                st += read(io.BytesIO(data[off:off + reclen]), format="MSEED")
            except InternalMSEEDError:
                bad += 1
            off += reclen
    return st, bad


def extract_file(path: str, picks: dict, a: float, b: float) -> dict:
    """One downloaded file -> {(band, station id): (loc, cha, fs_in, snap, drift, series)} on each band's lattice over
    [a, b), for the picked channels it holds."""
    st, bad = read_mseed(path)
    out = {("bad", path): bad} if bad else {}
    for sid in sorted({f"{tr.stats.network}.{tr.stats.station}" for tr in st}):
        c = picks.get(sid)
        if not c:
            continue
        net, sta = sid.split(".")
        for band in ("w", "p"):
            if not c[band]:
                continue
            loc, cha = c[band]
            sel = st.select(network=net, station=sta, location=loc, channel=cha)
            if not len(sel):
                continue
            fs_out = RN.W_FS if band == "w" else RN.P_FS
            n_out = round(float((b - a) * fs_out))
            fs_in = RN.nominal_rate(sel[0].stats.sampling_rate)
            if fs_in is None:
                continue
            x, snap, drift = lattice(sel, a, round(float((b - a) * fs_in)), fs_in)
            y = RN.decimate(x, fs_in, fs_out, a)[0] if abs(fs_in - fs_out) > 1e-9 else x
            y = y[:n_out] if y.size >= n_out else np.concatenate([y, np.full(n_out - y.size, np.nan)])
            out[(band, sid)] = (loc, cha, fs_in, round(snap, 3), round(drift, 4), y)
    return out


def cmd_extract(args):
    raw = Path(args.raw)
    for day in parse_days(args.days):
        if not day_complete(raw, day, fallback=True):
            print(day, "extract skipped: the day's fetch or fallback is incomplete", flush=True)
            continue
        if (raw / "noise" / f"{day}.json").exists() and not args.again:
            print(day, "extract done", flush=True)
            continue
        a, b = RN.day_span(epoch(day + "T00:00:00"))
        picks, jobs = day_picks(raw, day)
        t0 = time.time()
        got = {"w": {}, "p": {}, "bad": {}}
        with cf.ProcessPoolExecutor(args.procs) as ex:
            for res in ex.map(extract_file, jobs, [picks] * len(jobs), [a] * len(jobs), [b] * len(jobs)):
                for (band, sid), v in res.items():
                    got[band][sid] = v
        bad = {str(Path(f).relative_to(raw)): n for f, n in sorted(got["bad"].items())}
        if bad:
            print(day, "corrupt records left out:", bad, flush=True)
        summary = {"day": day, "span": [a, b], "corrupt_records": bad, "stations": {}}
        for band, fs in (("w", RN.W_FS), ("p", RN.P_FS)):
            n_out = round(float((b - a) * fs))
            ids, arrs = [], []
            for sid in sorted(picks):
                if not picks[sid][band]:
                    continue
                loc, cha = picks[sid][band]
                loc, cha, fs_in, snap, drift, y = got[band].get(sid, (loc, cha, None, None, None,
                                                                      np.full(n_out, np.nan)))
                ids.append(sid)
                arrs.append(np.where(np.isfinite(y), np.clip(np.rint(np.nan_to_num(y)), INT_GAP + 1,
                                                             np.iinfo(np.int32).max), INT_GAP).astype(np.int32))
                av = RN.availability(y, fs)
                rms = RN.band_rms(y, fs, RN.W_BAND_HZ if band == "w" else RN.P_BAND_HZ)
                summary["stations"].setdefault(sid, {})[band] = {
                    "loc": loc, "cha": cha, "fs_in": fs_in, "snap_samples": snap, "drift_s": drift, "share": av["share"],
                    "n_gaps": av["n_gaps"], "gaps_s": av["gaps_s"][:50], "rms_counts": rms}
            path = raw / "noise" / f"{day}_{band}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, ids=np.array(ids), t0=a, fs=fs,
                                data=np.stack(arrs) if arrs else np.zeros((0, 0), np.int32))
            summary[f"{band}_npz_bytes"] = path.stat().st_size
        summary["seconds"] = round(time.time() - t0, 1)
        write_json(raw / "noise" / f"{day}.json", summary)
        print(day, len(picks), "stations", summary["w_npz_bytes"] / 1e6, summary["p_npz_bytes"] / 1e6, "MB",
              summary["seconds"], "s", flush=True)


# ---------------------------------------------------------------- latency

def cmd_latency(args):
    from obspy.clients.seedlink.easyseedlink import EasySeedLinkClient

    raw = Path(args.raw)
    book = load_book(raw)
    nets = set(args.networks.split(",")) - set(RN.HELD_NETWORKS)
    choice = RN.choose_channels(book["epochs"], time.time())
    out = raw / "latency" / f"{args.server.replace(':', '_')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    t_end = time.time() + float(args.seconds)
    fh = out.open("w")

    def on_data(tr):
        now = time.time()
        fh.write(json.dumps({"id": tr.id, "fs": tr.stats.sampling_rate, "n": tr.stats.npts,
                             "t_first": tr.stats.starttime.timestamp, "t_last": tr.stats.endtime.timestamp,
                             "arrival": now}) + "\n")
        if now > t_end:
            raise KeyboardInterrupt

    client = EasySeedLinkClient(args.server, autoconnect=False)
    client.on_data = on_data
    # obspy 1.5.2 leaves the connection's timeout None, which its connect() cannot use; it is also the limit on one
    # collect() call, which spans the whole stream negotiation (minutes for hundreds of streams), so it is set long.
    client.conn.timeout = float(args.seconds) + 600.0
    for attempt in range(10):                  # a server may refuse connections for a while; wait and retry
        try:
            client.connect()
            break
        except Exception as e:  # obspy raises SeedLinkException for every connect failure
            print("connect failed", attempt, str(e)[:120], flush=True)
            if attempt == 9:
                raise
            time.sleep(60)
    n = 0
    for sid, c in sorted(choice.items()):
        net, sta = sid.split(".")
        if net not in nets:
            continue
        for band in ("w", "p"):
            if c[band]:
                # SeedLink selector LLCCC; a bare CCC (empty location) matches every location, and the capture keeps
                # the trace id, so the summary filters on the chosen location.
                client.select_stream(net, sta, (c["loc"] or "") + c[band])
                n += 1
    print("streams", n, flush=True)
    try:
        client.run()
    except KeyboardInterrupt:
        pass
    fh.close()


def cmd_latency_summary(args):
    """Per network, from the captures: each packet's delay (arrival - its last sample's time), its span (last - first
    sample + one period) and the oldest sample's age at arrival; the first LAT_SKIP_S of each stream are skipped
    (the server's buffer). Only the chosen channel and location of each station count."""
    raw = Path(args.raw)
    book = load_book(raw)
    rows = []
    for f in sorted((raw / "latency").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["server"] = f.stem
                rows.append(r)
    t_cap = min(r["arrival"] for r in rows)
    choice = RN.choose_channels(book["epochs"], t_cap)
    want: dict[str, set] = {}                  # stream id -> the bands it serves (BHZ may serve both)
    for sid, c in choice.items():
        for b in ("w", "p"):
            if c[b]:
                want.setdefault(f"{sid}.{c['loc']}.{c[b]}", set()).add(b)
    first: dict[str, float] = {}
    per: dict[str, list] = {}
    for r in sorted(rows, key=lambda r: r["arrival"]):
        if r["id"] not in want:
            continue
        t0 = first.setdefault(r["id"], r["arrival"])
        if r["arrival"] < t0 + LAT_SKIP_S:
            continue
        per.setdefault(r["id"], []).append((r["arrival"] - r["t_last"], r["t_last"] - r["t_first"] + 1.0 / r["fs"],
                                            r["arrival"] - r["t_first"], r["server"]))
    q = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    out = {"captured_utc": [ts(t_cap), ts(max(r["arrival"] for r in rows))], "skip_s": LAT_SKIP_S, "quantiles": q,
           "networks": {}, "streams": {}}
    for sid in sorted(per):
        a = np.array([x[:3] for x in per[sid]])
        out["streams"][sid] = {"bands": sorted(want[sid]), "server": per[sid][0][3], "packets": len(a),
                               "delay_median_s": float(np.median(a[:, 0])), "span_median_s": float(np.median(a[:, 1]))}
    for net in RN.NETWORKS:
        ids = [k for k in per if k.split(".")[0] == net]
        chosen = [k for k in want if k.split(".")[0] == net]
        if not chosen:
            continue
        rec = {"streams_chosen": len(chosen), "streams_heard": len(ids)}
        for band in ("w", "p"):
            rec[f"{band}_chosen"] = sum(1 for k in chosen if band in want[k])
            bid = [k for k in ids if band in want[k]]
            if not bid:
                continue
            a = np.concatenate([np.array([x[:3] for x in per[k]]) for k in bid])
            med = np.array([out["streams"][k]["delay_median_s"] for k in bid])
            span = np.array([out["streams"][k]["span_median_s"] for k in bid])
            within = [float(np.quantile(np.array([x[0] for x in per[k]]), 0.95) - out["streams"][k]["delay_median_s"])
                      for k in bid]
            rec[band] = {"streams": len(bid), "packets": len(a),
                         "within_stream_delay_p95_minus_median_s": [float(np.quantile(within, x)) for x in q],
                         "pairs": [[out["streams"][k]["span_median_s"], out["streams"][k]["delay_median_s"]]
                                   for k in sorted(bid)],
                         "delay_s": [float(np.quantile(a[:, 0], x)) for x in q],
                         "oldest_s": [float(np.quantile(a[:, 2], x)) for x in q],
                         "station_delay_median_s": [float(np.quantile(med, x)) for x in q],
                         "station_span_median_s": [float(np.quantile(span, x)) for x in q]}
        out["networks"][net] = rec
    write_json(raw / "latency" / "summary.json", out)
    for net, rec in out["networks"].items():
        print(net, rec["w_chosen"], rec["p_chosen"], rec["streams_chosen"], rec["streams_heard"],
              {b: (rec[b]["streams"], [round(v, 1) for v in rec[b]["station_delay_median_s"]],
                   [round(v, 1) for v in rec[b]["station_span_median_s"]]) for b in ("w", "p") if b in rec})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "raw" / "v3" / "seisnoise"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("book")
    f = sub.add_parser("fetch")
    f.add_argument("days")
    fb = sub.add_parser("fallback")
    fb.add_argument("days")
    stt = sub.add_parser("status")
    stt.add_argument("days")
    e = sub.add_parser("extract")
    e.add_argument("days")
    e.add_argument("--procs", type=int, default=16)
    e.add_argument("--again", action="store_true", help="extract days already extracted")
    lt = sub.add_parser("latency")
    lt.add_argument("server")
    lt.add_argument("networks")
    lt.add_argument("seconds")
    sub.add_parser("latency-summary")
    args = ap.parse_args()
    global BLOCK_FILE
    BLOCK_FILE = Path(args.raw) / "blocked_hosts.json"
    {"book": cmd_book, "fetch": cmd_fetch, "fallback": cmd_fallback, "status": cmd_status, "extract": cmd_extract,
     "latency": cmd_latency,
     "latency-summary": cmd_latency_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
