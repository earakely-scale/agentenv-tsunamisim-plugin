#!/usr/bin/env python3
"""Real seismic noise for the seismic desk (docs/v3/seismic_tools.md, 6): the station book, downloads of the real days
V2's seasons use, noise windows in the W and P bands, availability, and a live measurement of data-release latency.

Stages (each idempotent; raw downloads go under RAW, default raw/v3/seisnoise/, git-ignored):

  book     the open networks of decision S4 (tsunamisim_v3.seismic.realnoise.NETWORKS) at their primary FDSN data
           centres: vertical broadband channel epochs (LHZ, BHZ, HHZ) open in 2016-2025, with responses
           (StationXML, level=response; GEOFON without restricted stations) -> RAW/stationxml/<NET>.xml,
           RAW/book.json (every channel epoch: coordinates, rate, sensor, sensitivity, ga-wphase's response misfit)
  fetch    for each requested day D: per network, FDSN dataselect (POST, 40 channels per request, GeoNet 15) of the
           channels realnoise.choose_channels picks at D 12:00 UTC (W band: LHZ else BHZ else HHZ; P band: BHZ else
           HHZ; a channel serving both bands is fetched once), over [D - 1 h, D + 1 d + 2 h]
           -> RAW/mseed/<D>/<NET>_<k>.mseed, RAW/manifest_<D>.json (URL, POST body sha256, bytes, sha256, HTTP
           status, seconds)
  extract  per day: every station's W-band series at 1 sample/s and P-band series at 5 samples/s (counts, the
           channel's own response; realnoise.decimate), availability (the records' own gaps) and band rms ->
           RAW/noise/<D>_{w,p}.npz (ids, t0, fs, int32 counts with INT32_MIN for gaps), RAW/noise/<D>.json
  latency  a live SeedLink capture: every packet's arrival time against its last sample time, per network and
           channel, for SECONDS -> RAW/latency/<server>.jsonl (the box clock: chrony on the AWS time service)
  latency-summary  per network: packet delays, spans and per-station medians -> RAW/latency/summary.json

Every request carries the User-Agent below. Pilot days: realnoise.pilot_days on data/v2/realdays/pool.json.

usage:
  v3_fetch_seisnoise.py book [--raw RAW]
  v3_fetch_seisnoise.py fetch DAY[,DAY...]|pilot [--raw RAW] [--threads 6]
  v3_fetch_seisnoise.py extract DAY[,DAY...]|pilot [--raw RAW] [--procs 16]
  v3_fetch_seisnoise.py latency SERVER NETWORKS SECONDS [--raw RAW]
  v3_fetch_seisnoise.py latency-summary [--raw RAW]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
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
DC_LOCKS = {k: threading.Semaphore(2) for k in DC}      # at most two requests at a time per data centre


def http(url: str, body: bytes | None = None, timeout: float = 600.0) -> tuple[int, bytes, float]:
    req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
    t0 = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(), time.time() - t0
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return e.code, b"", time.time() - t0
            if attempt == 3 or e.code < 500:
                return e.code, b"", time.time() - t0
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                return -1, b"", time.time() - t0
        time.sleep(10 * (attempt + 1))
    return -1, b"", time.time() - t0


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


def fetch_one(net: str, k: int, lines: list[str], day: str, raw: Path) -> dict:
    dc = NET_DC[net]
    url = f"{DC[dc]}/dataselect/1/query"
    body = ("\n".join(lines) + "\n").encode()
    path = raw / "mseed" / day / f"{net}_{k:02d}.mseed"
    if path.exists():
        data = path.read_bytes()
        return {"network": net, "chunk": k, "url": url, "post_sha256": sha(body), "lines": len(lines),
                "path": str(path.relative_to(raw)), "bytes": len(data), "sha256": sha(data), "status": 200,
                "seconds": None, "cached": True}
    with DC_LOCKS[dc]:
        st, data, secs = http(url, body)
    if st == 200 and data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return {"network": net, "chunk": k, "url": url, "post_sha256": sha(body), "lines": len(lines),
            "path": str(path.relative_to(raw)) if st == 200 and data else None, "bytes": len(data),
            "sha256": sha(data) if data else None, "status": st, "seconds": round(secs, 1)}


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


def cmd_fetch(args):
    raw = Path(args.raw)
    book = load_book(raw)
    for day in parse_days(args.days):
        man = raw / f"manifest_{day}.json"
        if man.exists():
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
        with cf.ThreadPoolExecutor(args.threads) as ex:
            res = list(ex.map(fetch_one, *zip(*jobs, strict=True), [day] * len(jobs), [raw] * len(jobs)))
        write_json(man, {"day": day, "span_utc": [ts(a), ts(b)], "user_agent": UA, "choice": choice,
                         "requests": res, "seconds": round(time.time() - t0, 1),
                         "bytes": sum(r["bytes"] for r in res)})
        print(day, len(choice), "stations", len(res), "requests", sum(r["bytes"] for r in res) / 1e6, "MB",
              round(time.time() - t0), "s", [r["status"] for r in res if r["status"] != 200], flush=True)


# ---------------------------------------------------------------- extract

def lattice(traces, t0: float, n: int, fs: float) -> tuple[np.ndarray, float]:
    """Place traces on the lattice t0 + k / fs, each trace snapped to the nearest sample (noise is stationary on that
    scale; the largest snap, in samples, is returned and recorded); NaN where no sample."""
    y = np.full(n, np.nan)
    snap = 0.0
    for tr in traces:
        if abs(tr.stats.sampling_rate - fs) > 1e-6 * fs:
            continue
        k0 = (tr.stats.starttime.timestamp - t0) * fs
        k = round(float(k0))
        x = tr.data.astype(np.float64)
        lo, hi = max(0, k), min(n, k + x.size)
        if hi > lo:
            y[lo:hi] = x[lo - k:hi - k]
            snap = max(snap, abs(k0 - k))
    return y, snap


def extract_file(path: str, choice: dict, a: float, b: float) -> dict:
    """One downloaded file (one network, up to CHUNK channels) -> {(band, station id): (cha, fs_in, snap, series)} on
    each band's lattice over [a, b)."""
    from obspy import read

    st = read(path, format="MSEED")
    out = {}
    for sid in sorted({f"{tr.stats.network}.{tr.stats.station}" for tr in st}):
        c = choice.get(sid)
        if not c:
            continue
        net, sta = sid.split(".")
        for band in ("w", "p"):
            if not c[band]:
                continue
            sel = st.select(network=net, station=sta, location=c["loc"], channel=c[band])
            if not len(sel):
                continue
            fs_out = RN.W_FS if band == "w" else RN.P_FS
            n_out = round(float((b - a) * fs_out))
            fs_in = sel[0].stats.sampling_rate
            x, snap = lattice(sel, a, round(float((b - a) * fs_in)), fs_in)
            y = RN.decimate(x, fs_in, fs_out, a)[0] if abs(fs_in - fs_out) > 1e-9 else x
            y = y[:n_out] if y.size >= n_out else np.concatenate([y, np.full(n_out - y.size, np.nan)])
            out[(band, sid)] = (c[band], fs_in, round(snap, 3), y)
    return out


def cmd_extract(args):
    raw = Path(args.raw)
    for day in parse_days(args.days):
        man = json.loads((raw / f"manifest_{day}.json").read_text())
        a, b = RN.day_span(epoch(day + "T00:00:00"))
        choice = man["choice"]
        jobs = [str(raw / r["path"]) for r in man["requests"] if r["path"]]
        t0 = time.time()
        got = {"w": {}, "p": {}}
        with cf.ProcessPoolExecutor(args.procs) as ex:
            for res in ex.map(extract_file, jobs, [choice] * len(jobs), [a] * len(jobs), [b] * len(jobs)):
                for (band, sid), v in res.items():
                    got[band][sid] = v
        summary = {"day": day, "span": [a, b], "stations": {}}
        for band, fs in (("w", RN.W_FS), ("p", RN.P_FS)):
            n_out = round(float((b - a) * fs))
            ids, arrs = [], []
            for sid in sorted(choice):
                c = choice[sid]
                if not c[band]:
                    continue
                cha, fs_in, snap, y = got[band].get(sid, (c[band], None, None, np.full(n_out, np.nan)))
                ids.append(sid)
                arrs.append(np.where(np.isfinite(y), np.clip(np.rint(np.nan_to_num(y)), INT_GAP + 1,
                                                             np.iinfo(np.int32).max), INT_GAP).astype(np.int32))
                av = RN.availability(y, fs)
                rms = RN.band_rms(y, fs, RN.W_BAND_HZ if band == "w" else RN.P_BAND_HZ)
                s = summary["stations"].setdefault(sid, {"loc": c["loc"]})
                s[band] = {"cha": cha, "fs_in": fs_in, "snap_samples": snap, "share": av["share"], "n_gaps": av["n_gaps"],
                           "gaps_s": av["gaps_s"][:50], "rms_counts": rms}
            path = raw / "noise" / f"{day}_{band}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, ids=np.array(ids), t0=a, fs=fs,
                                data=np.stack(arrs) if arrs else np.zeros((0, 0), np.int32))
            summary[f"{band}_npz_bytes"] = path.stat().st_size
        summary["seconds"] = round(time.time() - t0, 1)
        write_json(raw / "noise" / f"{day}.json", summary)
        print(day, len(choice), "stations", summary["w_npz_bytes"] / 1e6, summary["p_npz_bytes"] / 1e6, "MB",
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
    want = {f"{sid}.{c['loc']}.{c[b]}": b for sid, c in choice.items() for b in ("w", "p") if c[b]}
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
        out["streams"][sid] = {"band": want[sid], "server": per[sid][0][3], "packets": len(a),
                               "delay_median_s": float(np.median(a[:, 0])), "span_median_s": float(np.median(a[:, 1]))}
    for net in RN.NETWORKS:
        ids = [k for k in per if k.split(".")[0] == net]
        chosen = [k for k in want if k.split(".")[0] == net]
        if not chosen:
            continue
        rec = {"streams_chosen": len(chosen), "streams_heard": len(ids)}
        for band in ("w", "p"):
            bid = [k for k in ids if want[k] == band]
            if not bid:
                continue
            a = np.concatenate([np.array([x[:3] for x in per[k]]) for k in bid])
            med = np.array([out["streams"][k]["delay_median_s"] for k in bid])
            span = np.array([out["streams"][k]["span_median_s"] for k in bid])
            rec[band] = {"streams": len(bid), "packets": len(a),
                         "delay_s": [float(np.quantile(a[:, 0], x)) for x in q],
                         "oldest_s": [float(np.quantile(a[:, 2], x)) for x in q],
                         "station_delay_median_s": [float(np.quantile(med, x)) for x in q],
                         "station_span_median_s": [float(np.quantile(span, x)) for x in q]}
        out["networks"][net] = rec
    write_json(raw / "latency" / "summary.json", out)
    for net, rec in out["networks"].items():
        print(net, rec["streams_chosen"], rec["streams_heard"],
              {b: (rec[b]["streams"], [round(v, 1) for v in rec[b]["station_delay_median_s"]],
                   [round(v, 1) for v in rec[b]["station_span_median_s"]]) for b in ("w", "p") if b in rec})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "raw" / "v3" / "seisnoise"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("book")
    f = sub.add_parser("fetch")
    f.add_argument("days")
    f.add_argument("--threads", type=int, default=6)
    e = sub.add_parser("extract")
    e.add_argument("days")
    e.add_argument("--procs", type=int, default=16)
    lt = sub.add_parser("latency")
    lt.add_argument("server")
    lt.add_argument("networks")
    lt.add_argument("seconds")
    sub.add_parser("latency-summary")
    args = ap.parse_args()
    {"book": cmd_book, "fetch": cmd_fetch, "extract": cmd_extract, "latency": cmd_latency,
     "latency-summary": cmd_latency_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
