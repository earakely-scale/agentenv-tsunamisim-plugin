#!/usr/bin/env python3
"""Fetch tide-gauge data for every V1 event and build the per-event gauge files.

Sources (both public, no key):
  * NOAA CO-OPS data API (one_minute_water_level, water_level fallback, predictions), US public domain.
  * IOC Sea Level Station Monitoring Facility (SLSMF), CC BY-NC 4.0, DOI 10.14284/482.

Stages (run in order; each is idempotent and caches raw downloads under raw/sealevel/, git-ignored):
  stations   refresh the IOC station list and the CO-OPS station metadata into raw/sealevel/meta/
  fetch      download raw water levels around every event for every candidate gauge
  select     score candidate gauges per zone by coverage and write data/v1/zones.json + gauges_extra.json
  build      write data/v1/events/<event_id>/gauges/<gauge>.json (raw, tide_agent) and the manifest rows

Downloaded files are treated as untrusted data: they are parsed as JSON only, never executed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import hashlib
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "raw" / "sealevel"
META = RAW / "meta"
DATA = ROOT / "data" / "v1"
UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"

COOPS_API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
COOPS_MD = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels"
IOC_API = "https://www.ioc-sealevelmonitoring.org/service.php"
IOC_LIST = IOC_API + "?query=stationlist&showall=all"

COOPS_LICENCE = "Public domain (US Government work), NOAA CO-OPS"
IOC_LICENCE = "CC BY-NC 4.0, IOC Sea Level Station Monitoring Facility, doi:10.14284/482"

PRE_DAYS_IOC = 7  # IOC: fetch origin - 7 d to origin + 2 d (agent tide fit on [origin - 7 d, origin - 1 h])
AGENT_FIT_RAYLEIGH = 0.45  # relaxed Rayleigh criterion: keeps M2, S2, K1, O1, M4, MS4 in a 7-day window (tested out of sample)
PRE_DAYS_COOPS = 7
POST_DAYS = 2
GAUGE_PRE_H = 24  # gauge file covers origin - 24 h ..
GAUGE_POST_H = 36  # .. origin + 36 h, so far-field zones (ETA up to ~origin + 24 h) keep a full truth window
COOPS_LATENCY_S = 300
IOC_DEFAULT_LATENCY_S = 300
SENSOR_PREF = ["rad", "prs", "flt", "bub", "pwl", "ra2", "pr2", "wls", "aqu", "ras", "ecs", "bwl", "enc"]
# A sensor missing from the station list (units unknown) is used only if it records the station's tide: its tide
# amplitude within a factor 2 of the station's tide scale (station_tide_scale). The sensors chosen on the 29 events
# lie within 0.81 to 1.19 x their station's scale; Malakal "rad" in 2006-07 reads 3.0 to 3.1 x, dead channels
# 0.001 to 0.05 x.
SCALE_TOL = 2.0

# ---------------------------------------------------------------------------------------------------------------
# Zones: (zone_id, name, region, country, ptwc_coast, [candidate gauges, preferred first]).
# One gauge per zone is chosen by `select` (best coverage over the 18 events; ties go to the earlier candidate).
ZONE_CANDIDATES = [
    ("HI-HILO", "Hawaii Island, east (Hilo)", "hawaii", "USA-HAWAII", "HAWAII", ["coops:1617760"]),
    ("HI-KAWAIHAE", "Hawaii Island, northwest (Kawaihae)", "hawaii", "USA-HAWAII", "HAWAII", ["coops:1617433"]),
    ("HI-KAHULUI", "Maui, north (Kahului)", "hawaii", "USA-HAWAII", "HAWAII", ["coops:1615680"]),
    ("HI-HONOLULU", "Oahu, south (Honolulu)", "hawaii", "USA-HAWAII", "HAWAII", ["coops:1612340"]),
    ("HI-NAWILIWILI", "Kauai, east (Nawiliwili)", "hawaii", "USA-HAWAII", "HAWAII", ["coops:1611400"]),
    ("AS-PAGOPAGO", "American Samoa (Pago Pago)", "intl", "AMERICAN SAMOA", "AMERICAN SAMOA", ["coops:1770000"]),
    ("GU-APRA", "Guam (Apra Harbor)", "intl", "GUAM", "GUAM", ["coops:1630000"]),
    ("JP-HOKKAIDO-E", "Japan, Hokkaido Pacific coast (Hanasaki)", "intl", "JAPAN", "JAPAN", ["ioc:hana", "ioc:kush"]),
    ("JP-SANRIKU", "Japan, Sanriku coast (Ofunato)", "intl", "JAPAN", "JAPAN", ["ioc:ofun"]),
    ("JP-BOSO", "Japan, Boso and Izu (Mera)", "intl", "JAPAN", "JAPAN", ["ioc:mera", "ioc:omae"]),
    ("JP-KII", "Japan, Kii and Shikoku (Kushimoto)", "intl", "JAPAN", "JAPAN", ["ioc:kusm", "ioc:tosa"]),
    ("RU-KAMCHATKA", "Russia, Kamchatka (Petropavlovsk)", "intl", "RUSSIA", "RUSSIA", ["ioc:petr"]),
    ("RU-KURILS", "Russia, Kuril Islands (Kurilsk, Iturup)", "intl", "RUSSIA", "RUSSIA", ["ioc:kuri", "ioc:seve2"]),
    ("PH-MINDANAO", "Philippines, Mindanao (Davao)", "intl", "PHILIPPINES", "PHILIPPINES", ["ioc:davo"]),
    ("ID-SULAWESI-N", "Indonesia, north Sulawesi (Bitung)", "intl", "INDONESIA", "INDONESIA", ["ioc:bitu"]),
    ("PG-MANUS", "Papua New Guinea (Lombrum, Manus)", "intl", "PAPUA NEW GUINEA", "PAPUA NEW GUINEA", ["ioc:lomb"]),
    ("SB-HONIARA", "Solomon Islands (Honiara)", "intl", "SOLOMON ISLANDS", "SOLOMON ISLANDS", ["ioc:solo", "ioc:lata"]),
    ("VU-EFATE", "Vanuatu (Port Vila)", "intl", "VANUATU", "VANUATU", ["ioc:vanu", "ioc:luga"]),
    ("NC-LOYALTY", "New Caledonia (Lifou)", "intl", "NEW CALEDONIA", "NEW CALEDONIA", ["ioc:lifo", "ioc:numbo"]),
    ("FJ-SUVA", "Fiji (Suva)", "intl", "FIJI", "FIJI", ["ioc:viti"]),
    ("TO-TONGATAPU", "Tonga (Nuku'alofa)", "intl", "TONGA", "TONGA", ["ioc:nkfa", "ioc:nkfa2"]),
    ("WS-APIA", "Samoa (Apia)", "intl", "SAMOA", "SAMOA", ["ioc:upol"]),
    ("CK-RAROTONGA", "Cook Islands (Rarotonga)", "intl", "COOK ISLANDS", "COOK ISLANDS", ["ioc:raro", "ioc:penr"]),
    ("PF-TAHITI", "French Polynesia, Society Islands (Papeete)", "intl", "FRENCH POLYNESIA", "FRENCH POLYNESIA",
     ["ioc:pape"]),
    ("PF-MARQUESAS", "French Polynesia, Marquesas (Nuku Hiva)", "intl", "FRENCH POLYNESIA", "FRENCH POLYNESIA",
     ["ioc:nuku"]),
    ("NZ-EAST", "New Zealand, North Island east coast (Gisborne)", "intl", "NEW ZEALAND", "NEW ZEALAND",
     ["ioc:gist", "ioc:lott"]),
    # Raoul Island: Boat Cove (rbct) rather than Fishing Rock (rfrt), whose 2025-26 records are noisy (pre-event
    # residual sigma 0.07-0.19 m vs 0.02 m) and jump by up to 1.7 m (Rat Islands 2026), see docs/data-sealevel.md.
    ("NZ-KERMADEC", "Kermadec Islands (Raoul Island)", "intl", "KERMADEC ISLANDS", "KERMADEC ISLANDS",
     ["ioc:rbct", "ioc:rfrt"]),
    ("CL-IQUIQUE", "Chile, Tarapaca (Iquique)", "intl", "CHILE", "CHILE", ["ioc:iqui"]),
    ("CL-ANTOFAGASTA", "Chile, Antofagasta", "intl", "CHILE", "CHILE", ["ioc:anto"]),
    ("CL-COQUIMBO", "Chile, Coquimbo", "intl", "CHILE", "CHILE", ["ioc:coqu", "ioc:cald"]),
    ("CL-VALPARAISO", "Chile, Valparaiso", "intl", "CHILE", "CHILE", ["ioc:valp"]),
    ("CL-TALCAHUANO", "Chile, Biobio (Talcahuano)", "intl", "CHILE", "CHILE", ["ioc:talc", "ioc:corr"]),
    ("CL-RAPANUI", "Chile, Easter Island (Rapa Nui)", "intl", "CHILE", "CHILE", ["ioc:east"]),
    ("PE-CALLAO", "Peru, central (Callao)", "intl", "PERU", "PERU", ["ioc:call"]),
    ("EC-LIBERTAD", "Ecuador, mainland (La Libertad)", "intl", "ECUADOR", "ECUADOR", ["ioc:lali"]),
    ("EC-GALAPAGOS", "Ecuador, Galapagos (Baltra)", "intl", "ECUADOR", "ECUADOR", ["ioc:balt"]),
    ("CO-TUMACO", "Colombia, Pacific coast (Tumaco)", "intl", "COLOMBIA", "COLOMBIA", ["ioc:tumc2", "ioc:buve"]),
    ("MX-GUERRERO", "Mexico, Guerrero (Zihuatanejo)", "intl", "MEXICO", "MEXICO", ["ioc:zihu", "ioc:acap2"]),
    ("MX-MANZANILLO", "Mexico, Colima and Jalisco (Manzanillo)", "intl", "MEXICO", "MEXICO", ["ioc:mnza", "ioc:huat"]),
    ("SV-ACAJUTLA", "El Salvador (Acajutla)", "intl", "EL SALVADOR", "EL SALVADOR", ["ioc:acaj"]),
    ("CR-QUEPOS", "Costa Rica, Pacific coast (Quepos)", "intl", "COSTA RICA", "COSTA RICA", ["ioc:quepo"]),
    ("MH-MAJURO", "Marshall Islands (Majuro)", "intl", "MARSHALL ISLANDS", "MARSHALL ISLANDS", ["ioc:marsh"]),
    ("KI-TARAWA", "Kiribati, Gilbert Islands (Tarawa)", "intl", "KIRIBATI", "KIRIBATI", ["ioc:tara"]),
    ("KI-KIRITIMATI", "Kiribati, Line Islands (Kiritimati)", "intl", "KIRIBATI", "KIRIBATI", ["ioc:xmas"]),
    ("FM-POHNPEI", "Micronesia, Pohnpei (Dekehtik)", "intl", "MICRONESIA", "POHNPEI", ["ioc:deke"]),
    ("PW-MALAKAL", "Palau (Malakal)", "intl", "PALAU", "PALAU", ["ioc:mala"]),
]

# NTWC-area and remote gauges: readable by the agent through list_gauges/get_gauge, never scored.
EXTRA_GAUGES = [
    ("coops:9419750", "USA-CALIFORNIA", "NTWC area (US West Coast)"),
    ("coops:9416841", "USA-CALIFORNIA", "NTWC area (US West Coast)"),
    ("coops:9412110", "USA-CALIFORNIA", "NTWC area (US West Coast)"),
    ("coops:9443090", "USA-WASHINGTON", "NTWC area (US West Coast)"),
    ("coops:9451600", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9455090", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9457292", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9459450", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9459881", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9462620", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9462450", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9461710", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:9461380", "USA-ALASKA", "NTWC area (Alaska)"),
    ("coops:1619910", "MIDWAY ISLAND", "remote (Midway)"),
    ("coops:1890000", "WAKE ISLAND", "remote (Wake)"),
    ("coops:1820000", "MARSHALL ISLANDS", "remote (Kwajalein)"),
]

# ---------------------------------------------------------------------------------------------------------------
_host_sem: dict[str, threading.Semaphore] = {}
_host_lock = threading.Lock()


def _sem(url: str) -> threading.Semaphore:
    host = urllib.parse.urlparse(url).netloc
    with _host_lock:
        if host not in _host_sem:
            _host_sem[host] = threading.Semaphore(2)  # at most 2 concurrent requests per host
        return _host_sem[host]


def http_get(url: str, retries: int = 5, timeout: float = 120.0) -> bytes:
    delay = 2.0
    last = None
    for attempt in range(retries):
        try:
            with _sem(url):
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
            code = getattr(e, "code", None)
            if code in (400, 404):
                raise
            time.sleep(delay * (1 + attempt))
    raise RuntimeError(f"GET failed after {retries} tries: {url}: {last}")


def iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str) -> float:
    s = s.strip().replace("Z", "").replace("T", " ")
    fmt = "%Y-%m-%d %H:%M:%S" if s.count(":") == 2 else "%Y-%m-%d %H:%M"
    if "." in s:
        s = s.split(".")[0]
        fmt = "%Y-%m-%d %H:%M:%S"
    return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.UTC).timestamp()


def load_events() -> list[dict]:
    return json.loads((DATA / "events.json").read_text())


def gz_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb") as f:
        f.write(data)
    tmp.rename(path)


def gz_read_json(path: Path):
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


# ---------------------------------------------------------------------------------------------------------------
# stations


def cmd_stations(_args) -> None:
    META.mkdir(parents=True, exist_ok=True)
    (META / "ioc_stationlist.json").write_bytes(http_get(IOC_LIST))
    (META / "coops_stations.json").write_bytes(http_get(COOPS_MD))
    print("station lists refreshed")


def ioc_station_table() -> dict[str, list[dict]]:
    rows = json.loads((META / "ioc_stationlist.json").read_text())
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["Code"], []).append(r)
    return out


def coops_station_table() -> dict[str, dict]:
    rows = json.loads((META / "coops_stations.json").read_text())["stations"]
    return {r["id"]: r for r in rows}


def ioc_latency_s(rows: list[dict]) -> int:
    lags = []
    for r in rows:
        try:
            lag = parse_utc(r["lastupdate"]) - parse_utc(r["lasttime"])
        except (TypeError, ValueError, KeyError):
            continue
        if 0 <= lag < 6 * 3600:
            lags.append(lag)
    if not lags:
        return IOC_DEFAULT_LATENCY_S
    return int(round(float(np.median(lags)) / 60.0) * 60) or 60


# ---------------------------------------------------------------------------------------------------------------
# fetch


def all_candidate_gauges() -> list[str]:
    out = []
    for z in ZONE_CANDIDATES:
        out.extend(z[5])
    out.extend(g for g, _, _ in EXTRA_GAUGES)
    return list(dict.fromkeys(out))


def _coops_url(product: str, station: str, t0: float, t1: float, interval: str | None = None) -> str:
    q = {
        "product": product,
        "station": station,
        "begin_date": dt.datetime.fromtimestamp(t0, dt.UTC).strftime("%Y%m%d %H:%M"),
        "end_date": dt.datetime.fromtimestamp(t1, dt.UTC).strftime("%Y%m%d %H:%M"),
        "datum": "MSL",
        "units": "metric",
        "time_zone": "gmt",
        "format": "json",
        "application": "TsunamiSimEnv",
    }
    if interval:
        q["interval"] = interval
    return COOPS_API + "?" + urllib.parse.urlencode(q, quote_via=urllib.parse.quote)


def _chunks(t0: float, t1: float, days: float):
    t = t0
    while t < t1:
        yield t, min(t1, t + days * 86400 - 60)
        t += days * 86400


def fetch_coops(event: dict, station: str) -> str:
    origin = parse_utc(event["origin_utc"])
    d = RAW / event["event_id"]
    t0, t1 = origin - PRE_DAYS_COOPS * 86400, origin + POST_DAYS * 86400
    got = 0
    event_gap = False
    for a, b in _chunks(t0, t1, 3):
        p = d / f"coops_{station}_1min_{int(a)}.json.gz"
        if not p.exists():
            gz_write(p, http_get(_coops_url("one_minute_water_level", station, a, b)))
        if "data" in gz_read_json(p):
            got += 1
        elif b >= origin - GAUGE_PRE_H * 3600 and a <= origin + GAUGE_POST_H * 3600:
            event_gap = True
    if got == 0 or event_gap:  # 6-minute fallback (old dates, or 1-min gap around the event)
        p = d / f"coops_{station}_6min_{int(t0)}.json.gz"
        if not p.exists():
            gz_write(p, http_get(_coops_url("water_level", station, t0, t1)))
    for interval in ("1", "6"):
        p = d / f"coops_{station}_pred{interval}_{int(origin)}.json.gz"
        if not p.exists():
            gz_write(p, http_get(_coops_url("predictions", station, origin - 2 * 86400, t1, interval)))
        if "predictions" in gz_read_json(p):
            break
    return f"{event['event_id']} coops:{station} 1min_chunks={got}"


def fetch_ioc(event: dict, code: str) -> str:
    origin = parse_utc(event["origin_utc"])
    d = RAW / event["event_id"]
    t0, t1 = origin - PRE_DAYS_IOC * 86400, origin + POST_DAYS * 86400
    existing = sorted(d.glob(f"ioc_{code}_*.json.gz"))
    if not existing:  # one request for the whole window (fewer, larger requests are kinder to the server)
        p = d / f"ioc_{code}_{int(t0)}.json.gz"
        fa = dt.datetime.fromtimestamp(t0, dt.UTC).strftime("%Y-%m-%dT%H:%M")
        fb = dt.datetime.fromtimestamp(t1, dt.UTC).strftime("%Y-%m-%dT%H:%M")
        url = f"{IOC_API}?query=data&code={urllib.parse.quote(code)}&timestart={fa}&timestop={fb}&format=json"
        gz_write(p, http_get(url))
        existing = [p]
    n = 0
    for p in existing:
        try:
            n += len(gz_read_json(p))
        except (ValueError, TypeError, OSError):
            pass
    return f"{event['event_id']} ioc:{code} n={n}"


def cmd_fetch(args) -> None:
    events = load_events()
    if args.events:
        events = [e for e in events if e["event_id"] in args.events.split(",")]
    primary = [z[5][0] for z in ZONE_CANDIDATES] + [g for g, _, _ in EXTRA_GAUGES]
    alternates = [g for z in ZONE_CANDIDATES for g in z[5][1:]]
    gauges = args.gauges.split(",") if args.gauges else primary + (alternates if args.alternates else [])
    rank = {g: (0 if g in primary else 1) for g in gauges}
    jobs = sorted((rank[g], e["split"] != "eval", e["event_id"], g) for e in events for g in gauges)
    ev = {e["event_id"]: e for e in events}
    pools = {"coops": cf.ThreadPoolExecutor(max_workers=2), "ioc": cf.ThreadPoolExecutor(max_workers=2)}
    futs = []
    for _r, _s, eid, g in jobs:
        src, sid = g.split(":", 1)
        fn = fetch_coops if src == "coops" else fetch_ioc
        futs.append(pools[src].submit(fn, ev[eid], sid))
    for i, f in enumerate(cf.as_completed(futs)):
        try:
            msg = f.result()
        except Exception as exc:  # noqa: BLE001 - log and continue; gaps are reported, never filled
            msg = f"ERROR {exc}"
        print(f"[{i + 1}/{len(futs)}] {msg}", flush=True)
    for p in pools.values():
        p.shutdown()


# ---------------------------------------------------------------------------------------------------------------
# parse raw into regular grids


def _grid(t0: float, t1: float, dt_s: int) -> np.ndarray:
    return np.arange(t0, t1 + 0.5, dt_s, dtype=float)


def nearest_resample(ts: np.ndarray, vs: np.ndarray, grid: np.ndarray, tol: float) -> np.ndarray:
    out = np.full(grid.shape, np.nan)
    if ts.size == 0:
        return out
    order = np.argsort(ts, kind="stable")
    ts, vs = ts[order], vs[order]
    idx = np.searchsorted(ts, grid)
    lo = np.clip(idx - 1, 0, ts.size - 1)
    hi = np.clip(idx, 0, ts.size - 1)
    dlo = np.abs(grid - ts[lo])
    dhi = np.abs(ts[hi] - grid)
    pick = np.where(dhi < dlo, hi, lo)
    dmin = np.minimum(dlo, dhi)
    ok = dmin <= tol
    out[ok] = vs[pick[ok]]
    return out


def coops_series(event: dict, station: str):
    """Return (dt_s, sensor, times, values) for the raw water level, and (times, values) for the prediction."""
    d = RAW / event["event_id"]
    ts, vs = [], []
    sensor, dt_s = "1-min", 60
    for p in sorted(d.glob(f"coops_{station}_1min_*.json.gz")):
        j = gz_read_json(p)
        for r in j.get("data", []):
            if r.get("v") not in (None, ""):
                ts.append(parse_utc(r["t"]))
                vs.append(float(r["v"]))
    lo, hi = parse_utc(event["origin_utc"]) - GAUGE_PRE_H * 3600, parse_utc(event["origin_utc"]) + GAUGE_POST_H * 3600
    cov1 = sum(1 for t in ts if lo <= t <= hi) / ((hi - lo) / 60.0)
    if cov1 < 0.5 and list(d.glob(f"coops_{station}_6min_*.json.gz")):
        ts6, vs6 = [], []
        for p in sorted(d.glob(f"coops_{station}_6min_*.json.gz")):
            for r in gz_read_json(p).get("data", []):
                if r.get("v") not in (None, ""):
                    ts6.append(parse_utc(r["t"]))
                    vs6.append(float(r["v"]))
        cov6 = sum(1 for t in ts6 if lo <= t <= hi) / ((hi - lo) / 360.0)
        if cov6 > cov1:
            ts, vs = [], []
    if not ts:
        for p in sorted(d.glob(f"coops_{station}_6min_*.json.gz")):
            j = gz_read_json(p)
            for r in j.get("data", []):
                if r.get("v") not in (None, ""):
                    ts.append(parse_utc(r["t"]))
                    vs.append(float(r["v"]))
        sensor, dt_s = "6-min", 360
    pts, pvs = [], []
    for interval in ("1", "6"):
        ps = sorted(d.glob(f"coops_{station}_pred{interval}_*.json.gz"))
        if not ps:
            continue
        j = gz_read_json(ps[0])
        if "predictions" not in j:
            continue
        for r in j["predictions"]:
            pts.append(parse_utc(r["t"]))
            pvs.append(float(r["v"]))
        break
    return dt_s, sensor, np.array(ts), np.array(vs), np.array(pts), np.array(pvs)


def ioc_raw(event: dict, code: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    d = RAW / event["event_id"]
    by: dict[str, tuple[list, list]] = {}
    for p in sorted(d.glob(f"ioc_{code}_*.json.gz")):
        try:
            rows = gz_read_json(p)
        except (ValueError, OSError):
            continue
        if not isinstance(rows, list):
            continue
        for r in rows:
            try:
                v = float(r["slevel"])
                t = parse_utc(r["stime"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(v):
                continue
            a = by.setdefault(str(r.get("sensor")), ([], []))
            a[0].append(t)
            a[1].append(v)
    out = {}
    for s, (t, v) in by.items():
        t = np.array(t)
        v = np.array(v)
        t, ui = np.unique(t, return_index=True)
        out[s] = (t, v[ui])
    return out


def native_dt(ts: np.ndarray) -> int:
    if ts.size < 10:
        return 60
    d = np.diff(ts)
    d = d[d > 0]
    med = float(np.median(d)) if d.size else 60.0
    for cand in (60, 120, 180, 300, 360, 600, 900):
        if med <= cand * 1.05:
            return cand
    return int(round(med / 60.0) * 60)


def ioc_candidates(sensors: dict, origin: float, units: dict[str, str]) -> list[tuple]:
    """(coverage of origin - 24 h .. origin + 36 h, preference rank, sensor, native step) for every sensor that may
    be a water level in metres."""
    lo, hi = origin - GAUGE_PRE_H * 3600, origin + GAUGE_POST_H * 3600
    scored = []
    for s, (t, _v) in sensors.items():
        # units "M" (metres) and "F" (JMA stations; verified to be metres from fitted M2 amplitudes, e.g. Naha 0.58 m)
        # are accepted; "V" (volts) and the battery channel "bat" are not water levels. A sensor missing from the
        # station list has unknown units: it stays a candidate, and choose_ioc_sensor checks its tide scale.
        if units.get(s, "M") not in ("M", "F", None) or s == "bat":
            continue
        ndt = native_dt(t)
        n_exp = (hi - lo) / ndt
        inwin = (t >= lo) & (t <= hi)
        cov = float(np.sum(inwin)) / max(1.0, n_exp)
        vw = _v[inwin]
        if vw.size > 60:
            spread = float(np.percentile(vw, 99) - np.percentile(vw, 1))
            if spread < 0.05:  # dead or flat-lined sensor (e.g. Baltra rad in July 2025); every live gauge sees tide
                continue
        rank = SENSOR_PREF.index(s) if s in SENSOR_PREF else len(SENSOR_PREF)
        scored.append((cov, rank, s, ndt))
    return scored


def sensor_tide_amp(t: np.ndarray, v: np.ndarray, origin: float) -> float | None:
    """The size of the sensor's tide (``TideModel.amplitude_rms``, in the sensor's own units) from the agent-tide fit:
    robust, Rayleigh 0.45, on [origin - 7 d, origin - 1 h]. None when there are too few samples or the fit fails."""
    from tsunamisim_core import tides

    m = (t >= origin - PRE_DAYS_IOC * 86400) & (t <= origin - 3600)
    if m.sum() < 60:
        return None
    tf, vf = _despike_for_fit(t[m], v[m])
    model = tides.fit(tf, vf, robust=True, rayleigh=AGENT_FIT_RAYLEIGH)
    return None if model is None else model.amplitude_rms


_AMP_CACHE: dict[tuple[str, str, str], float | None] = {}
_SCALE_CACHE: dict[str, float | None] = {}


def _event_tide_amp(event: dict, code: str, sensor: str, sensors: dict) -> float | None:
    key = (event["event_id"], code, sensor)
    if key not in _AMP_CACHE:
        t, v = sensors[sensor]
        _AMP_CACHE[key] = sensor_tide_amp(t, v, parse_utc(event["origin_utc"]))
    return _AMP_CACHE[key]


def station_tide_scale(code: str, units: dict[str, str]) -> float | None:
    """The station's tide scale: over the events in events.json, the median of each event's largest candidate-sensor
    tide amplitude (sensor_tide_amp). The tide is a property of the place, so a sensor reading metres sees about the
    same tide in every year (see SCALE_TOL for the spread on the 29 events); a dead or stuck sensor sees almost
    none, a sensor in other units more or less. Dead sensors are common and wrong units rare, so the per-event maximum
    is a live sensor unless one in larger units is present, and the median over events removes those. None if no fit
    succeeds."""
    if code not in _SCALE_CACHE:
        per_event = []
        for e in load_events():
            sensors = ioc_raw(e, code)
            origin = parse_utc(e["origin_utc"])
            amps = [_event_tide_amp(e, code, s, sensors) for _c, _r, s, _n in ioc_candidates(sensors, origin, units)]
            amps = [x for x in amps if x is not None and x > 0]
            if amps:
                per_event.append(max(amps))
        _SCALE_CACHE[code] = float(np.median(per_event)) if per_event else None
    return _SCALE_CACHE[code]


def unit_check(amp: float | None, scale: float | None) -> bool:
    """True if a sensor with unknown units passes the tide-scale check: its tide amplitude within a factor SCALE_TOL
    of the station's tide scale (or nothing to check against)."""
    if scale is None or amp is None:
        return True
    return 1.0 / SCALE_TOL <= amp / scale <= SCALE_TOL


def choose_ioc_sensor(sensors: dict, origin: float, units: dict[str, str], amp_of=None, scale: float | None = None):
    """Prefer rad, prs, flt, bub, pwl, ... among sensors in metres with >= 50% coverage of origin - 24 h .. + 36 h.

    A sensor missing from the station list has unknown units. With ``amp_of`` (sensor -> its tide amplitude) and the
    station's tide scale ``scale`` (station_tide_scale), such a sensor is dropped when its tide is not within a factor
    SCALE_TOL of the station's: its readings are not metres of this station's sea (Malakal "rad" in 2006-07 reads
    3.0 to 3.1 x the station's tide, a dead channel almost none). Listed sensors (documented metres) are not
    checked."""
    best = None
    scored = ioc_candidates(sensors, origin, units)
    if amp_of is not None and scale is not None:
        scored = [x for x in scored if x[2] in units or unit_check(amp_of(x[2]), scale)]
    good = [x for x in scored if x[0] >= 0.5]
    if good:
        best = min(good, key=lambda x: (x[1], -x[0]))
    elif scored:
        best = max(scored, key=lambda x: (x[0], -x[1]))
    return best


def gauge_series(event: dict, gauge_id: str, ioc_tab, coops_tab, fit_tide: bool = True):
    """Build the gauge-file arrays for one event. Returns dict or None when there is no data at all."""
    from tsunamisim_core import tides

    origin = parse_utc(event["origin_utc"])
    src, sid = gauge_id.split(":", 1)
    lo, hi = origin - GAUGE_PRE_H * 3600, origin + GAUGE_POST_H * 3600
    if src == "coops":
        dt_s, sensor, ts, vs, pts, pvs = coops_series(event, sid)
        if ts.size == 0:
            return None
        t0 = math.floor(lo / dt_s) * dt_s
        grid = _grid(t0, hi, dt_s)
        raw = nearest_resample(ts, vs, grid, dt_s / 2.0)
        if pts.size:
            pdt = native_dt(pts)
            if pdt <= 60:
                tide = nearest_resample(pts, pvs, grid, 30.0)
            else:
                from scipy.interpolate import CubicSpline

                cs = CubicSpline(pts, pvs)
                tide = cs(grid)
                tide[(grid < pts[0]) | (grid > pts[-1])] = np.nan
        else:
            tide = np.full(grid.shape, np.nan)
        meta = coops_tab.get(sid, {})
        return {
            "gauge_id": gauge_id,
            "name": meta.get("name", sid),
            "lat": round(float(meta.get("lat", np.nan)), 4),
            "lon": round(float(meta.get("lng", np.nan)), 4),
            "source": "coops",
            "sensor": sensor,
            "t0_utc": iso(t0),
            "dt_s": dt_s,
            "raw": raw,
            "tide_agent": tide,
            "tide_agent_method": "coops-prediction",
            "latency_s": COOPS_LATENCY_S,
            "licence": COOPS_LICENCE,
            "nc": False,
            "_grid": grid,
        }
    rows = ioc_tab.get(sid, [])
    units = {r["sensor"]: r.get("units") for r in rows}
    sensors = ioc_raw(event, sid)
    if not sensors:
        return None
    scale = station_tide_scale(sid, units) if set(sensors) - set(units) else None
    pick = choose_ioc_sensor(sensors, origin, units, amp_of=lambda s: _event_tide_amp(event, sid, s, sensors),
                             scale=scale)
    if pick is None or pick[0] <= 0:
        return None
    _cov, _rank, sensor, ndt = pick
    ts, vs = sensors[sensor]
    dt_s = max(60, ndt)
    t0 = math.floor(lo / dt_s) * dt_s
    grid = _grid(t0, hi, dt_s)
    raw = nearest_resample(ts, vs, grid, min(30.0, dt_s / 2.0) if dt_s == 60 else dt_s / 2.0)
    # agent tide: harmonic fit on [origin - 7 d, origin - 1 h] only (information-feasible)
    fit_mask = (ts >= origin - PRE_DAYS_IOC * 86400) & (ts <= origin - 3600)
    tide = np.full(grid.shape, np.nan)
    method = None
    if fit_tide and fit_mask.sum() > 0:
        tf, vf = _despike_for_fit(ts[fit_mask], vs[fit_mask])
        model = tides.fit(tf, vf, robust=True, rayleigh=AGENT_FIT_RAYLEIGH)
        if model is not None:
            tide = model.predict(grid)
            method = f"harmonic-fit-pre-origin({','.join(model.names)};{model.span_days:.1f}d)"
    r0 = rows[0] if rows else {}
    return {
        "gauge_id": gauge_id,
        "name": r0.get("Location", sid),
        "lat": round(float(r0.get("Lat", np.nan)), 4),
        "lon": round(float(r0.get("Lon", np.nan)), 4),
        "source": "ioc",
        "sensor": sensor,
        "t0_utc": iso(t0),
        "dt_s": dt_s,
        "raw": raw,
        "tide_agent": tide,
        "tide_agent_method": method,
        "latency_s": ioc_latency_s([r for r in rows if r["sensor"] == sensor] or rows),
        "licence": IOC_LICENCE,
        "nc": True,
        "_grid": grid,
    }


def _despike_for_fit(t: np.ndarray, v: np.ndarray):
    """Drop gross outliers before a tide fit: |v - running median| > 1 m, or outside 6 robust sigmas."""
    if v.size < 50:
        return t, v
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 or 1.0
    ok = np.abs(v - med) < 8 * mad + 0.5
    return t[ok], v[ok]


def _round_list(a: np.ndarray, nd: int = 3) -> list:
    return [None if not math.isfinite(x) else round(float(x), nd) for x in a]


# ---------------------------------------------------------------------------------------------------------------
# select


def coverage(arr: np.ndarray | None, grid: np.ndarray | None, a: float, b: float) -> float:
    if arr is None:
        return 0.0
    m = (grid >= a) & (grid < b)
    if m.sum() == 0:
        return 0.0
    return float(np.isfinite(arr[m]).mean())


def cmd_select(args) -> None:
    ioc_tab, coops_tab = ioc_station_table(), coops_station_table()
    events = load_events()
    report = {}
    zones = []
    for zid, name, region, country, coast, cands in ZONE_CANDIDATES:
        scores = []
        for g in cands:
            covs = {}
            for e in events:
                origin = parse_utc(e["origin_utc"])
                s = gauge_series(e, g, ioc_tab, coops_tab) if args.full else _quick(e, g)
                covs[e["event_id"]] = round(
                    coverage(s["raw"], s["_grid"], origin, origin + 12 * 3600) if s else 0.0, 3)
            scores.append((sum(covs.values()), g, covs))
        report[zid] = {g: covs for _, g, covs in scores}
        # an alternate competes only if it was fetched for every event (otherwise the comparison is unfair)
        eligible = [x for x in scores if x[1] == cands[0] or _fetched_all(x[1], events)]
        # the primary keeps the zone unless an alternate covers at least one more full event
        prim = next(x for x in scores if x[1] == cands[0])
        best = max(eligible, key=lambda x: x[0])
        if best[0] < prim[0] + 1.0:
            best = prim
        g = best[1]
        lat, lon = _gauge_latlon(g, ioc_tab, coops_tab)
        zones.append({"zone_id": zid, "name": name, "region": region, "country": country, "lat": lat, "lon": lon,
                      "gauges": [g], "ptwc_coast": coast})
        print(f"{zid:18s} {g:16s} events_with_data={sum(1 for v in best[2].values() if v > 0.5)}", flush=True)
    (DATA / "zones.json").write_text(json.dumps(zones, indent=1) + "\n")
    print("zones.json has no cost weights now: run scripts/derive_weights.py --write-zones (decision D2)", flush=True)
    extras = []
    for g, country, note in EXTRA_GAUGES:
        lat, lon = _gauge_latlon(g, ioc_tab, coops_tab)
        name = coops_tab.get(g.split(":")[1], {}).get("name", g)
        extras.append({"gauge_id": g, "name": name, "country": country, "lat": lat, "lon": lon, "scored": False,
                       "note": note})
    (DATA / "gauges_extra.json").write_text(json.dumps(extras, indent=1) + "\n")
    (RAW / "selection_report.json").write_text(json.dumps(report, indent=1))


def _fetched_all(g: str, events: list[dict]) -> bool:
    src, sid = g.split(":", 1)
    pat = f"coops_{sid}_*.json.gz" if src == "coops" else f"ioc_{sid}_*.json.gz"
    return all(any((RAW / e["event_id"]).glob(pat)) for e in events)


def _quick(event, g):
    ioc_tab, coops_tab = _TABS
    return gauge_series(event, g, ioc_tab, coops_tab, fit_tide=False)


_TABS = None


def _gauge_latlon(g, ioc_tab, coops_tab):
    src, sid = g.split(":", 1)
    if src == "coops":
        m = coops_tab[sid]
        return round(float(m["lat"]), 4), round(float(m["lng"]), 4)
    r = ioc_tab[sid][0]
    return round(float(r["Lat"]), 4), round(float(r["Lon"]), 4)


# ---------------------------------------------------------------------------------------------------------------
# build


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_build(args) -> None:
    ioc_tab, coops_tab = ioc_station_table(), coops_station_table()
    zones = json.loads((DATA / "zones.json").read_text())
    extras = json.loads((DATA / "gauges_extra.json").read_text())
    gauges = [z["gauges"][0] for z in zones] + [x["gauge_id"] for x in extras]
    events = load_events()
    if args.events:
        events = [e for e in events if e["event_id"] in args.events.split(",")]
    for e in events:
        gdir = DATA / "events" / e["event_id"] / "gauges"
        gdir.mkdir(parents=True, exist_ok=True)
        for old in gdir.glob("*.json"):
            old.unlink()
        n = 0
        for g in gauges:
            s = gauge_series(e, g, ioc_tab, coops_tab)
            if s is None or not np.isfinite(s["raw"]).any():
                continue
            out = {k: v for k, v in s.items() if not k.startswith("_")}
            out["raw"] = _round_list(s["raw"])
            out["tide_agent"] = _round_list(s["tide_agent"])
            path = gdir / (g.replace(":", "_") + ".json")
            path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
            n += 1
        print(f"{e['event_id']}: {n} gauge files", flush=True)
    write_manifest()


def write_manifest() -> None:
    rows = []
    for p in sorted((DATA / "events").glob("*/gauges/*.json")):
        j = json.loads(p.read_text())
        src = j["source"]
        sid = j["gauge_id"].split(":", 1)[1]
        if src == "coops":
            url = f"{COOPS_API}?product=one_minute_water_level&station={sid}"
            source = "NOAA CO-OPS"
        else:
            url = f"{IOC_API}?query=data&code={sid}"
            source = "IOC SLSMF"
        rows.append({"path": str(p.relative_to(ROOT)), "sha256": sha256(p), "bytes": p.stat().st_size,
                     "source": source, "source_url": url, "licence": j["licence"], "nc": bool(j["nc"])})
    # Zone definitions are TsunamiSimEnv's own (Apache-2.0). Station identifiers, names and positions are factual
    # metadata, attributed to their sources: NOAA CO-OPS (public domain) and the IOC SLSMF (doi:10.14284/482).
    for name, src, url, lic in (
        ("zones.json",
         ("TsunamiSimEnv zone definitions; station metadata (station codes, names, positions) from the NOAA CO-OPS "
          "station list (public domain) and the IOC Sea Level Station Monitoring Facility station list "
          "(doi:10.14284/482); per-zone exposures and cost weights (E1-E3, M_de, A_de_per_hour; decision D2) from "
          "scripts/derive_weights.py, sources in docs/weights-d2.md (exposure partly modelled on GHS-POP R2023A, "
          "European Commission JRC, CC BY 4.0)"),
         f"{IOC_LIST} {COOPS_MD}",
         ("Apache-2.0 (zone definitions and cost weights); station codes, names and positions are factual metadata, "
          "attributed to NOAA CO-OPS (public domain) and IOC SLSMF (doi:10.14284/482)")),
        ("gauges_extra.json",
         ("TsunamiSimEnv gauge list; station metadata (station codes, names, positions) from the NOAA CO-OPS station "
          "list (public domain)"),
         COOPS_MD,
         ("Apache-2.0 (gauge list); station codes, names and positions are factual metadata, attributed to NOAA "
          "CO-OPS (public domain)")),
    ):
        p = DATA / name
        if p.exists():
            rows.append({"path": str(p.relative_to(ROOT)), "sha256": sha256(p), "bytes": p.stat().st_size,
                         "source": src, "source_url": url, "licence": lic, "nc": False})
    for p in sorted((DATA / "events").glob("*/truth*.json")):
        rows.append({"path": str(p.relative_to(ROOT)), "sha256": sha256(p), "bytes": p.stat().st_size,
                     "source": "TsunamiSimEnv truth processor (derived from NOAA CO-OPS and IOC SLSMF gauges)",
                     "source_url": "https://github.com/earakely-scale/agentenv-tsunamisim-plugin",
                     "licence": "CC BY-NC 4.0 (derived in part from IOC SLSMF data)", "nc": True})
    out = DATA / "manifest.d" / "sealevel.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"manifest: {len(rows)} rows -> {out.relative_to(ROOT)}")


def main() -> None:
    global _TABS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stations")
    f = sub.add_parser("fetch")
    f.add_argument("--events", default="")
    f.add_argument("--gauges", default="")
    f.add_argument("--alternates", action="store_true", help="also fetch the alternate candidate gauges")
    s = sub.add_parser("select")
    s.add_argument("--full", action="store_true")
    b = sub.add_parser("build")
    b.add_argument("--events", default="")
    sub.add_parser("manifest")
    args = ap.parse_args()
    if args.cmd in ("select",):
        _TABS = (ioc_station_table(), coops_station_table())
    {"stations": cmd_stations, "fetch": cmd_fetch, "select": cmd_select, "build": cmd_build,
     "manifest": lambda a: write_manifest()}[args.cmd](args)


if __name__ == "__main__":
    main()
