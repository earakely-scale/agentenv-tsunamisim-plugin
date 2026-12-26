#!/usr/bin/env python3
"""Calibration of the seismic model-error term on real earthquakes (docs/v3/seismic_likelihood.md, "Model-error
calibration"): the protocol's event list, the downloads, our synthetics of each event, and the misfit statistics.

Stages (each idempotent; files under RAW, default raw/v3/seiscal/, git-ignored):

  events   ComCat (USGS, public domain): every event 2000-01-01 .. 2026-12-01 with M >= 7.5 and depth <= 70 km whose
           epicentre is within 100 km of a unit source of a V3 zone; its USGS products (finite-fault, moment
           tensor); every M >= 7 within 3 h before to 2 h after it (the window's end) -> RAW/events.json
  src      per event: the preferred USGS finite-fault model (basic_inversion.param) and USGS moment tensor
           -> RAW/<id>/src/{ffm.param,mt.json}
  stations per event: FDSN station service (level=response) of the open networks (realnoise.NETWORKS without the
           held ones) at the event's time, LH channels -> RAW/<id>/stationxml/<NET>.xml
  fetch    per event: FDSN dataselect of each station's LH Z and horizontals (one location) at 5-90 deg from every
           subfault, [origin - 2 h, origin + 2 h 10 min] -> RAW/<id>/mseed/<NET>_<k>.mseed (one request at a time
           per data centre, Retry-After honoured)
  prep     per event: every station's Z/N/E on the 1 s lattice from origin - 2 h, response removed to displacement
           (m), rotated to Z/N/E -> RAW/<id>/data.npz            [obspy]
  synth    per event: our synthetics (store v1.1, geocentric geometry, interface-aware depth nodes, the generator's
           pre-P window) of the finite fault and of the moment tensor at the same stations -> RAW/<id>/synth.npz
  misfit   per event, station, band, window and source model: SNR, best shift, correlation, amplitude, shape
           residual -> RAW/misfit.jsonl
  laws     the error laws from the fitting events and their held-out check -> RAW/laws.json
  noise    the real noise before the origin: its W-band rms per component, and a pool of [origin - 4,320 s,
           origin - 120 s] per station for the decisiveness bench's --noise-pool -> RAW/noise_pool.npz
  precursor  the signal before P: in the store's node traces (--store) and, at 5-20 deg, in the finite-fault
           synthetics against the real records (rms over windows before P relative to the first minute of P)

The P band (amendment 3; the P-window store v1, --pstore): pstations (BHZ, else HHZ), pfetch ([origin - 4,500 s,
origin + 1,800 s]), pprep (displacement at 5 samples/s), psynth, pmisfit (-> RAW/pmisfit.jsonl), plaws
(-> RAW/plaws.json, with the C1 B amplitude mixture) and pnoise (-> RAW/pnoise_pool.npz).

Requests carry a generic User-Agent. numpy, scipy; obspy for miniSEED and StationXML (prep, stations); the store.

usage: v3_seis_cal.py STAGE [--raw RAW] [--events ID,ID] ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

UA = "seis-calibration/0.1"
COMCAT = "https://earthquake.usgs.gov/fdsnws/event/1/query"
ZONES = ("kuril_kamchatka_r14", "japan_trench", "cascadia", "aleutians", "peru_chile")
T0, T1 = "2000-01-01", "2026-12-01"
MIN_MAG, MAX_DEPTH_KM, ZONE_KM = 7.5, 70.0, 100.0
NEIGHBOUR_MAG, BEFORE_S, AFTER_S = 7.0, 3 * 3600.0, 2 * 3600.0
PAUSE_S = 1.0                   # between requests to one service
EXCLUDED = {"usp000hvpa": "a larger earthquake (Tohoku M9.1) 29 min before",
            "usp000hvpg": "a larger earthquake (Tohoku M9.1) 39 min before"}
PRE_S, POST_S = 7200.0, 7200.0  # the data window: [origin - PRE_S, origin + POST_S + TAIL_S] (amendment 1)
TAIL_S = 600.0
EDGE_S = 10.0                   # the analysis lattice starts and ends this far inside the fetched span (the data
                                # centres trim to the request, so a record may start up to one sample late)
NOISE_WIN = (-3600.0, -120.0)   # the noise window (s from the origin)
CUT_TAPER_S = 600.0             # both records cut at the analysis end with this cosine taper (amendment 1)
NETS = ("IU", "II", "US", "AK", "AT", "C1", "AU", "NZ", "G", "GE")      # S4 without CN (held back)
DC = {"EarthScope": "https://service.earthscope.org/fdsnws", "GEOFON": "https://geofon.gfz.de/fdsnws",
      "EPOSFR": "https://ws.resif.fr/fdsnws", "GeoNet": "https://service.geonet.org.nz/fdsnws"}
NET_DC = {"IU": "EarthScope", "II": "EarthScope", "US": "EarthScope", "AK": "EarthScope", "AT": "EarthScope",
          "C1": "EarthScope", "AU": "EarthScope", "GE": "GEOFON", "G": "EPOSFR", "NZ": "GeoNet"}
LINES_PER_POST = {"GeoNet": 15}     # GeoNet answers 413 to long POSTs; 120 elsewhere
BANDS_MHZ = {"W": (1.0, 10.0), "b1_2": (1.0, 2.0), "b2_5": (2.0, 5.0), "b5_10": (5.0, 10.0), "b10_20": (10.0, 20.0),
             "b20_50": (20.0, 50.0)}
SNR_MIN = 5.0
SHAPE_LAGS = (1, 2, 3, 4)       # the shape prototype's delays, in units of L = 0.25 / f_high


def http(url: str, body: bytes | None = None, timeout: float = 300.0, tries: int = 6) -> tuple[int, bytes]:
    """(status, body). 5xx, 429 (Retry-After honoured) and dropped connections are retried with a growing pause."""
    req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
    st = -1
    for attempt in range(tries):
        wait = 20.0 * (attempt + 1)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = r.status, r.read()
            time.sleep(PAUSE_S)
            return out
        except urllib.error.HTTPError as e:
            st = e.code
            if e.code < 500 and e.code != 429:
                return e.code, b""
            ra = e.headers.get("Retry-After") if e.headers else None
            if ra and ra.strip().isdigit():
                wait = max(wait, min(float(ra), 900.0))
        except OSError:
            st = -1
        if attempt < tries - 1:
            time.sleep(wait)
    return st, b""


def get_json(url: str) -> dict:
    st, b = http(url)
    if st != 200:
        raise RuntimeError(f"{url}: HTTP {st}")
    return json.loads(b)


def zone_points() -> dict:
    from tsunamisim_v2 import faults, prior
    out = {}
    for z in ZONES:
        b = faults.load_basis(prior.load_params(z)["basis"])
        out[z] = (np.array([u.lat for u in b.sources]), np.array([u.lon for u in b.sources]))
    return out


def km_between(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def stage_events(raw: Path):
    q = {"format": "geojson", "starttime": T0, "endtime": T1, "minmagnitude": MIN_MAG, "maxdepth": MAX_DEPTH_KM,
         "orderby": "time-asc"}
    big = get_json(COMCAT + "?" + urllib.parse.urlencode(q))["features"]
    q7 = {"format": "geojson", "starttime": "1999-12-31", "endtime": "2026-12-02", "minmagnitude": NEIGHBOUR_MAG,
          "orderby": "time-asc"}
    m7 = get_json(COMCAT + "?" + urllib.parse.urlencode(q7))["features"]
    zp = zone_points()
    events = []
    for f in big:
        lon, lat, dep = f["geometry"]["coordinates"]
        zone, dmin = None, np.inf
        for z, (la, lo) in zp.items():
            d = float(km_between(lat, lon, la, lo).min())
            if d < dmin:
                zone, dmin = z, d
        if dmin > ZONE_KM:
            continue
        t = f["properties"]["time"] / 1000.0
        nb = [{"id": g["id"], "mag": g["properties"]["mag"], "dt_s": round(g["properties"]["time"] / 1000.0 - t, 1)}
              for g in m7 if g["id"] != f["id"] and -BEFORE_S <= g["properties"]["time"] / 1000.0 - t <= AFTER_S]
        det = get_json(f["properties"]["detail"])
        prods = det["properties"].get("products", {})
        ff = prods.get("finite-fault", [])
        mt = [p for p in prods.get("moment-tensor", []) if p.get("source") == "us"]
        ev = {"id": f["id"], "time_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t * 1000) % 1000:03d}Z",
              "t": t, "lat": lat, "lon": lon, "depth_km": dep, "mag": f["properties"]["mag"],
              "mag_type": f["properties"]["magType"], "place": f["properties"]["place"], "zone": zone,
              "zone_km": round(dmin, 1), "neighbours_m7": nb,
              "finite_fault": [{"source": p.get("source"), "code": p.get("code"),
                                "files": sorted(k for k in p.get("contents", {}) if k.endswith((".param", ".fsp")))}
                               for p in ff],
              "moment_tensor_us": [{"code": p.get("code"), "type": p["properties"].get("derived-magnitude-type"),
                                    "mag": p["properties"].get("derived-magnitude")} for p in mt]}
        events.append(ev)
        print(ev["time_utc"], ev["id"], ev["mag"], ev["zone"], ev["zone_km"], "ff", len(ff), "mt", len(mt),
              "nb", [(n["mag"], n["dt_s"]) for n in nb], flush=True)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "events.json").write_text(json.dumps({"query": q, "zone_km": ZONE_KM, "neighbour_mag": NEIGHBOUR_MAG,
                                                 "events": events}, indent=1))


# ============================================================================ per event

def load_events(raw: Path, ids: str | None = None) -> list[dict]:
    evs = [e for e in json.loads((raw / "events.json").read_text())["events"] if e["id"] not in EXCLUDED]
    if ids:
        want = set(ids.split(","))
        evs = [e for e in evs if e["id"] in want]
    return evs


def analysis_end_s(ev: dict) -> float:
    """Seconds after the origin at which the event's analysis ends: 2 h or the next M >= 7's origin."""
    nxt = [n["dt_s"] for n in ev["neighbours_m7"] if n["dt_s"] > 0]
    return min([POST_S, *nxt])


def iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))


def stage_src(raw: Path, ids=None):
    for ev in load_events(raw, ids):
        d = raw / ev["id"] / "src"
        if (d / "ffm.param").exists() and (d / "mt.json").exists():
            continue
        det = get_json(f"{COMCAT}?eventid={ev['id']}&format=geojson")
        prods = det["properties"]["products"]
        ff = next(p for p in prods.get("finite-fault", []) if p.get("source") == "us")
        st, body = http(ff["contents"]["basic_inversion.param"]["url"])
        if st != 200:
            raise RuntimeError(f"{ev['id']}: finite fault HTTP {st}")
        mts = [p for p in prods.get("moment-tensor", []) if p.get("source") == "us"]
        mww = [p for p in mts if p["properties"].get("derived-magnitude-type") == "Mww"]
        mt = (mww or mts)[0]
        d.mkdir(parents=True, exist_ok=True)
        (d / "ffm.param").write_bytes(body)
        (d / "mt.json").write_text(json.dumps({"code": mt.get("code"), "properties": mt["properties"],
                                               "ffm_code": ff.get("code")}, indent=1))
        print(ev["id"], "ffm", ff.get("code"), len(body), "B; mt", mt.get("code"),
              mt["properties"].get("derived-magnitude-type"), mt["properties"].get("derived-magnitude"), flush=True)


def read_ffm(path: Path) -> np.ndarray:
    """Subfaults [n, 11]: lat, lon, depth (km), slip (cm), rake, strike, dip, t_rup, t_ris, t_fal (s), mo (dyne cm)."""
    rows = []
    for line in path.read_text().splitlines():
        f = line.split()
        if not f or line.lstrip().startswith("#") or len(f) != 11:
            continue
        try:
            rows.append([float(x) for x in f])
        except ValueError:
            continue
    return np.array(rows)


def stage_stations(raw: Path, ids=None):
    for ev in load_events(raw, ids):
        d = raw / ev["id"] / "stationxml"
        d.mkdir(parents=True, exist_ok=True)
        t = ev["t"]
        for net in NETS:
            f = d / f"{net}.xml"
            if f.exists():
                continue
            q = {"network": net, "channel": "LH?", "level": "response", "starttime": iso(t - PRE_S),
                 "endtime": iso(t + POST_S + TAIL_S), "format": "xml"}
            st, body = http(f"{DC[NET_DC[net]]}/station/1/query?" + urllib.parse.urlencode(q))
            if st not in (200, 204, 404):
                print(ev["id"], net, "HTTP", st, "- retry later", flush=True)
                continue
            f.write_bytes(body if st == 200 else b"")
            print(ev["id"], net, st, len(body), flush=True)


def choose(ev: dict, raw: Path) -> list[dict]:
    """Per station: one location with LHZ and two horizontals open over the window, every subfault at 5-90 deg."""
    from obspy import UTCDateTime, read_inventory

    from tsunamisim_v3.seismic import realnoise as RN
    from tsunamisim_v3.seismic import store as S
    sf = read_ffm(raw / ev["id"] / "src" / "ffm.param")
    t0, t1 = UTCDateTime(ev["t"] - PRE_S), UTCDateTime(ev["t"] + POST_S + TAIL_S)
    out = []
    for net in NETS:
        f = raw / ev["id"] / "stationxml" / f"{net}.xml"
        if not f.exists() or f.stat().st_size == 0:
            continue
        inv = read_inventory(str(f))
        for nw in inv:
            for sta in nw:
                if sta.code in RN.RESTRICTED_STATIONS.get(nw.code, ()):
                    continue
                locs: dict[str, dict] = {}
                for ch in sta:
                    if ch.start_date > t0 or (ch.end_date is not None and ch.end_date < t1):
                        continue
                    locs.setdefault(ch.location_code, {})[ch.code] = ch
                for loc in sorted(locs, key=lambda c: (RN.loc_rank(c), c)):
                    chans = locs[loc]
                    hz = [c for c in ("LHN", "LHE") if c in chans] or [c for c in ("LH1", "LH2") if c in chans]
                    if "LHZ" in chans and len(hz) == 2:
                        lat, lon = chans["LHZ"].latitude, chans["LHZ"].longitude
                        dd = S.geometry(sf[:, 0], sf[:, 1], lat, lon)[0]
                        if dd.min() >= 5.0 + 1e-6 and dd.max() <= 90.0 - 1e-6:
                            out.append({"net": nw.code, "sta": sta.code, "loc": loc, "chans": ["LHZ", *hz],
                                        "lat": lat, "lon": lon, "dc": NET_DC[nw.code]})
                        break
    return out


def stage_fetch(raw: Path, ids=None):
    import concurrent.futures as cf
    for ev in load_events(raw, ids):
        d = raw / ev["id"] / "mseed"
        d.mkdir(parents=True, exist_ok=True)
        if (d / "done.json").exists():
            continue
        sel = choose(ev, raw)
        (raw / ev["id"] / "stations.json").write_text(json.dumps(sel, indent=0))
        s0, s1 = iso(ev["t"] - PRE_S), iso(ev["t"] + POST_S + TAIL_S)
        jobs = {}
        for dc in sorted({x["dc"] for x in sel}):
            lines = [f"{x['net']} {x['sta']} {x['loc'] or '--'} {c} {s0} {s1}" for x in sel if x["dc"] == dc
                     for c in x["chans"]]
            k = LINES_PER_POST.get(dc, 120)
            jobs[dc] = [lines[i:i + k] for i in range(0, len(lines), k)]

        def run(dc, jobs=jobs, d=d):
            res = []
            for k, chunk in enumerate(jobs[dc]):
                f = d / f"{dc}_{k:02d}.mseed"
                if f.exists():
                    res.append((dc, k, "kept"))
                    continue
                st, body = http(f"{DC[dc]}/dataselect/1/query", ("\n".join(chunk) + "\n").encode())
                if st in (200, 204):
                    f.write_bytes(body)
                res.append((dc, k, st, len(body)))
            return res

        with cf.ThreadPoolExecutor(len(jobs)) as ex:         # the centres in parallel, one request at a time each
            res = [r for rr in ex.map(run, list(jobs)) for r in rr]
        bad = [r for r in res if r[2] not in (200, 204, "kept")]
        print(ev["id"], len(sel), "stations;", res if bad else f"{len(res)} requests ok", flush=True)
        if not bad:
            (d / "done.json").write_text(json.dumps({"stations": len(sel), "requests": res}))


def stage_prep(raw: Path, ids=None, procs=8):
    """Response removal, rotation and the 1 s lattice (obspy), events in parallel."""
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as pool:
        for r in pool.imap_unordered(prep_event, [(ev, raw) for ev in load_events(raw, ids)]):
            if r:
                print(r, flush=True)


def prep_event(args):
    from obspy import Stream, UTCDateTime, read, read_inventory
    ev, raw = args
    e = raw / ev["id"]
    if (e / "data.npz").exists() or not (e / "mseed" / "done.json").exists():
        return None
    sel = json.loads((e / "stations.json").read_text())
    st = Stream()
    for f in sorted((e / "mseed").glob("*.mseed")):
        if f.stat().st_size:
            st += read(str(f))
    inv = None
    for f in sorted((e / "stationxml").glob("*.xml")):
        if f.stat().st_size:
            inv = read_inventory(str(f)) if inv is None else inv + read_inventory(str(f))
    t0 = UTCDateTime(ev["t"] - PRE_S + EDGE_S)
    n = round(PRE_S + POST_S + TAIL_S - 2 * EDGE_S)
    Y = np.full((len(sel), 3, n), np.nan, np.float32)
    flags = []
    for i, x in enumerate(sel):
        sub = st.select(network=x["net"], station=x["sta"], location=x["loc"])
        why = ""
        try:
            sub = sub.copy()
            sub.merge(method=1, fill_value=None)
            if len(sub) != 3 or any(np.ma.is_masked(tr.data) for tr in sub):
                raise ValueError(f"{len(sub)} traces or gaps")
            for tr in sub:
                raw_i = np.abs(np.asarray(tr.data, np.float64))
                m = raw_i.max()
                if m == 0 or (m > 2.0 ** 22 and int((raw_i >= 0.999 * m).sum()) >= 3):
                    raise ValueError(f"{tr.id} flat or clipped")
                if tr.stats.starttime > t0 or tr.stats.endtime < t0 + n - 1:
                    raise ValueError(f"{tr.id} short")
            sub.detrend("demean")
            sub.detrend("linear")
            sub.taper(0.02)
            sub.remove_response(inventory=inv, output="DISP", pre_filt=(0.0005, 0.001, 0.2, 0.4),
                                water_level=None)
            sub.rotate("->ZNE", inventory=inv)
            for tr in sub:
                tr.interpolate(sampling_rate=1.0, method="lanczos", a=12, starttime=t0, npts=n)
            for c, comp in enumerate("ZNE"):
                Y[i, c] = sub.select(component=comp)[0].data[:n]
        except Exception as err:                # noqa: BLE001  (a station that fails any check is left out)
            why = str(err)[:160]
        flags.append(why)
    ok = np.array([f == "" and np.isfinite(Y[i]).all() for i, f in enumerate(flags)])
    np.savez_compressed(e / "data.npz", y=Y, ok=ok, t0_rel=-PRE_S + EDGE_S,
                        sid=np.array([f"{x['net']}.{x['sta']}.{x['loc']}" for x in sel]), flags=np.array(flags))
    return f"{ev['id']} {int(ok.sum())} of {len(sel)} stations ok"


# ============================================================================ synthetics

def asym_cosine(t_ris: float, t_fal: float, dt: float = 1.0) -> np.ndarray:
    """The USGS finite-fault source time function (rise t_ris, fall t_fal), unit area, on lattice dt."""
    n = int(np.ceil((t_ris + t_fal) / dt)) + 1
    t = np.arange(n) * dt
    s = np.where(t < t_ris, 0.5 * (1 - np.cos(np.pi * t / max(t_ris, 1e-9))),
                 np.where(t < t_ris + t_fal, 0.5 * (1 + np.cos(np.pi * (t - t_ris) / max(t_fal, 1e-9))), 0.0))
    return s / s.sum() if s.sum() > 0 else np.r_[1.0]


def triangle(duration: float, dt: float = 1.0) -> np.ndarray:
    h = max(duration / 2.0, dt)
    t = np.arange(-int(np.ceil(h / dt)), int(np.ceil(h / dt)) + 1) * dt
    s = np.maximum(0.0, 1.0 - np.abs(t) / h)
    return s / s.sum()


def mt_m6(props: dict) -> tuple[np.ndarray, float, float, float, float, float]:
    """(m6 NED in N m, centroid lat, lon, depth km, time shift s, duration s) of a ComCat moment-tensor product."""
    def g(k):
        return float(props[k])
    mrr, mtt, mpp, mrt, mrp, mtp = (g(f"tensor-{k}") for k in ("mrr", "mtt", "mpp", "mrt", "mrp", "mtp"))
    m6 = np.array([mtt, mpp, mrr, -mtp, mrt, -mrp])
    dur = float(props.get("sourcetime-duration") or 0.0)
    if dur <= 0.0:          # no duration in the product: GCMT's scaling, half duration 1.05e-8 M0^(1/3) (dyne cm)
        m0 = float(np.sqrt(0.5 * (m6[:3] @ m6[:3]) + m6[3:] @ m6[3:]))
        dur = 2.0 * 1.05e-8 * (m0 * 1e7) ** (1.0 / 3.0)
    return m6, g("derived-latitude"), g("derived-longitude"), g("derived-depth"), props.get("derived-eventtime"), dur


def synth_event(args):
    ev, raw, store_dir, ptimes = args
    from tsunamisim_v3.seismic import store as S
    e = raw / ev["id"]
    if (e / "synth.npz").exists() or not (e / "data.npz").exists():
        return ev["id"], "skip"
    pt = json.loads(Path(ptimes).read_text())
    gf = S.GFStore.from_dir(store_dir, window=S.PWindow(tp_s=np.asarray(pt["tp_s"]), pre_s=60.0, taper_s=20.0))  # as calibrated
    assert gf.dt == 1.0 and gf.t0 == 0.0, "the store's lattice must be 1 s from the origin"
    sel = json.loads((e / "stations.json").read_text())
    sf = read_ffm(e / "src" / "ffm.param")
    mtj = json.loads((e / "src" / "mt.json").read_text())
    m6c, clat, clon, cdep, ctime, cdur = mt_m6(mtj["properties"])
    if ctime:
        from datetime import datetime
        tc = datetime.fromisoformat(str(ctime)).timestamp() - ev["t"]
    else:
        tc = 0.0
    if abs(tc) < 5.0:       # amendment 2: an event time at the origin is not a centroid time; W phase's convention
        tc = 0.5 * cdur     # puts the centroid half a duration after the origin (Kanamori and Rivera 2008)
    n = round(POST_S)
    lo_d, hi_d = float(gf.depths_km[0]), float(gf.depths_km[-1])
    stf_keys = {}
    for r in sf:
        stf_keys.setdefault((r[8], r[9]), asym_cosine(r[8], r[9]))
    tri = triangle(cdur)
    out = {"ffm": np.zeros((len(sel), 3, n), np.float32), "mt": np.zeros((len(sel), 3, n), np.float32)}
    m6s = np.stack([S.fault_m6(r[5], r[6], r[4], r[10] * 1e-7) for r in sf])
    for i, x in enumerate(sel):
        dist, az, baz = S.geometry(sf[:, 0], sf[:, 1], x["lat"], x["lon"])
        acc = {k: np.zeros((3, n + 600)) for k in stf_keys}
        for j, r in enumerate(sf):
            a, g = gf.g10(min(max(r[2], lo_d), hi_d), float(dist[j]))
            u = S.g10_to_zne(m6s[j], float(az[j]), float(baz[j])) @ g
            k0 = a + round(r[7])
            m = min(u.shape[-1], n + 600 - k0)
            if m > 0:
                acc[(r[8], r[9])][:, k0:k0 + m] += u[:, :m]
        tot = np.zeros((3, n))
        for key, a_ in acc.items():
            for c in range(3):
                tot[c] += np.convolve(a_[c], stf_keys[key])[:n]
        out["ffm"][i] = tot
        d1, az1, baz1 = S.geometry(clat, clon, x["lat"], x["lon"])
        a, g = gf.g10(min(max(cdep, lo_d), hi_d), float(d1))
        u = S.g10_to_zne(m6c, float(az1), float(baz1)) @ g
        sh = round(tc) - (tri.size // 2)
        full = np.zeros((3, n + 2000))
        k0 = a + sh + 1000
        mlen = min(u.shape[-1], full.shape[-1] - k0)
        full[:, k0:k0 + mlen] = u[:, :mlen]
        full = np.stack([np.convolve(full[c], tri)[: full.shape[-1]] for c in range(3)])
        out["mt"][i] = full[:, 1000:1000 + n]
    np.savez_compressed(e / "synth.npz", **out, n_subfaults=len(sf), n_above_store=int((sf[:, 2] < lo_d).sum()),
                        n_below_store=int((sf[:, 2] > hi_d).sum()), m0_ffm=float(sf[:, 10].sum() * 1e-7),
                        m0_mt=float(np.sqrt(0.5 * (m6c[:3] @ m6c[:3]) + m6c[3:] @ m6c[3:])), mt_code=mtj.get("code"),
                        ffm_code=mtj.get("ffm_code"), centroid_shift_s=tc, mt_duration_s=cdur)
    return ev["id"], f"{len(sel)} stations, {len(sf)} subfaults"


def stage_synth(raw: Path, ids=None, store_dir=None, ptimes=None, procs=8):
    import multiprocessing as mp
    evs = load_events(raw, ids)
    with mp.get_context("fork").Pool(procs) as pool:
        for r in pool.imap_unordered(synth_event, [(ev, raw, store_dir, ptimes) for ev in evs]):
            print(*r, flush=True)


# ============================================================================ misfit

def misfit_event(args):
    ev, raw, ptimes = args
    from scipy.signal import butter, sosfiltfilt

    from tsunamisim_v3.seismic import store as S
    e = raw / ev["id"]
    if not (e / "synth.npz").exists():
        return []
    D = np.load(e / "data.npz")
    Z = np.load(e / "synth.npz")
    sel = json.loads((e / "stations.json").read_text())
    pt = json.loads(Path(ptimes).read_text())
    tp_tab = np.asarray(pt["tp_s"])
    t_end = analysis_end_s(ev)
    t0_rel = float(D["t0_rel"])
    n_pre = round(-t0_rel)
    n_tot = round(-t0_rel + t_end)
    t = np.arange(n_tot) + t0_rel                                      # s from the origin
    w_end = np.clip((t_end - t) / CUT_TAPER_S, 0.0, 1.0)
    w_beg = np.clip((t - t0_rel) / CUT_TAPER_S, 0.0, 1.0)
    taper = (0.5 - 0.5 * np.cos(np.pi * w_end)) * (0.5 - 0.5 * np.cos(np.pi * w_beg))
    nz = (t >= NOISE_WIN[0]) & (t < NOISE_WIN[1])
    rows = []
    iz = int(np.argmin(np.abs(np.asarray(pt["source_depths_km"]) - min(max(ev["depth_km"], 4), 80))))
    for i, x in enumerate(sel):
        if not D["ok"][i]:
            continue
        dist = float(S.geometry(ev["lat"], ev["lon"], x["lat"], x["lon"])[0])
        ix = int(np.clip(round((dist - 5.0) / 0.1), 0, tp_tab.shape[1] - 1))
        tp = float(tp_tab[iz, ix])
        d = np.asarray(D["y"][i, :, :n_tot], np.float64) * taper
        syn = {}
        for src in ("ffm", "mt"):
            s_ = np.zeros((3, n_tot))
            s_[:, n_pre:] = np.asarray(Z[src][i, :, : n_tot - n_pre], np.float64)
            syn[src] = s_ * taper
        for band, (f1, f2) in BANDS_MHZ.items():
            sos = butter(4, [f1 * 1e-3, f2 * 1e-3], btype="bandpass", fs=1.0, output="sos")
            df = sosfiltfilt(sos, d, axis=-1)
            noise_var = df[:, nz].var(axis=1)
            tmax = int(0.3 / (f2 * 1e-3))
            sf_ = {src: sosfiltfilt(sos, v, axis=-1) for src, v in syn.items()}
            for wname, (wa, wb) in (("W", (tp, tp + 15.0 * dist)), ("all", (tp - 60.0, t_end - CUT_TAPER_S))):
                wb = min(wb, t_end - CUT_TAPER_S)
                if wb - wa < 30.0:
                    continue
                win = (t >= wa) & (t < wb)
                nw = int(win.sum())
                snr = np.sqrt(df[:, win].var(axis=1) / np.maximum(noise_var, 1e-300))
                comps = np.flatnonzero(snr >= SNR_MIN)
                rec = {"event": ev["id"], "zone": ev["zone"], "sid": str(D["sid"][i]), "dist": round(dist, 2),
                       "band": band, "window": wname, "n": nw, "snr": [round(float(v), 2) for v in snr]}
                if comps.size == 0:
                    rows.append({**rec, "src": None})
                    continue
                dw = df[comps][:, win]
                ia = int(np.flatnonzero(win)[0])
                for src, sv in sf_.items():
                    best = None
                    for tau in range(-tmax, tmax + 1):
                        sw = sv[comps][:, ia - tau: ia - tau + nw]          # synthetic delayed by tau
                        num = float((dw * sw).sum())
                        den = float(np.sqrt((dw * dw).sum() * (sw * sw).sum()))
                        cc = num / den if den > 0 else 0.0
                        if best is None or cc > best[1]:
                            best = (tau, cc, sw)
                    tau, cc, sw = best
                    ss = float((sw * sw).sum())
                    A = float((dw * sw).sum()) / ss if ss > 0 else float("nan")
                    res = float(((dw - A * sw) ** 2).sum())
                    ne = float(noise_var[comps].sum() * nw)
                    # the shape prototype (L9 C): the synthetic plus delayed copies of itself (a random causal
                    # filter), lags SHAPE_LAGS x L with L = 0.25 / f_high, fitted jointly by least squares
                    L = max(1, round(0.25 / (f2 * 1e-3)))
                    X = [sw.ravel()] + [sv[comps][:, ia - tau - q * L: ia - tau - q * L + nw].ravel()
                                        for q in SHAPE_LAGS]
                    shp = {}
                    for K in (2, 4):
                        M = np.stack(X[:K + 1], axis=1)
                        coef, *_ = np.linalg.lstsq(M, dw.ravel(), rcond=None)
                        rk = float(((dw.ravel() - M @ coef) ** 2).sum())
                        shp[f"E{K}"] = (rk - ne) / ne if ne > 0 else None
                        shp[f"g{K}"] = [float(v) for v in coef[1:]]
                        shp[f"A{K}"] = float(coef[0])
                    rows.append({**rec, "src": src, "comps": "".join("ZNE"[c] for c in comps), "tau": tau,
                                 "edge": abs(tau) == tmax, "cc": round(cc, 5), "A": A,
                                 "E": (res - ne) / ne if ne > 0 else None, "res_frac": res / float((dw * dw).sum()),
                                 "noise_frac": ne / float((dw * dw).sum()), "shape_L": L, **shp})
    return rows


def stage_misfit(raw: Path, ids=None, ptimes=None, procs=8):
    import multiprocessing as mp
    evs = load_events(raw, ids)
    out = raw / "misfit.jsonl"
    with mp.get_context("fork").Pool(procs) as pool, out.open("w") as fh:
        for rows in pool.imap_unordered(misfit_event, [(ev, raw, ptimes) for ev in evs]):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            if rows:
                print(rows[0]["event"], len(rows), "rows", flush=True)


# ============================================================================ laws

def split_of(raw: Path) -> dict[str, str]:
    """The protocol's split: per zone, events in time order (exclusions removed) alternate F, H, F, ..."""
    out = {}
    evs = load_events(raw)
    for z in sorted({e["zone"] for e in evs}):
        for k, e in enumerate(sorted((e for e in evs if e["zone"] == z), key=lambda e: e["t"])):
            out[e["id"]] = "F" if k % 2 == 0 else "H"
    return out


def tn_sigma(a: np.ndarray) -> float:
    """Maximum-likelihood sigma of N(1, sigma^2) truncated to A > 0 for amplitudes a (> 0)."""
    from scipy.optimize import minimize_scalar
    from scipy.special import log_ndtr

    def nll(ls):
        sg = np.exp(ls)
        return float(np.sum(0.5 * ((a - 1.0) / sg) ** 2 + np.log(sg) + log_ndtr(1.0 / sg)))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.01), np.log(20.0)), method="bounded").x))


def tn_cdf(a, sg):
    from scipy.special import ndtr
    z0 = ndtr(-1.0 / sg)
    return (ndtr((np.asarray(a) - 1.0) / sg) - z0) / (1.0 - z0)


def tau_mid_cdf(t, sigma_tau, tau_max, step=1.0):
    me_t = np.arange(-round(tau_max / step), round(tau_max / step) + 1) * step
    w = np.exp(-0.5 * (me_t / sigma_tau) ** 2)
    w /= w.sum()
    t = np.clip(np.asarray(t), -tau_max - step, tau_max + step)
    return np.array([w[me_t < x - 1e-9].sum() + 0.5 * w[np.abs(me_t - x) <= 1e-9].sum() for x in np.atleast_1d(t)])


def stage_laws(raw: Path, out_path: Path | None = None, n_boot: int = 2000, misfit: Path | None = None,
               tau_step: float = 1.0):
    """Event terms, station residuals, the laws from the fitting events and their held-out coverage (tau on a
    lattice of ``tau_step`` s: 1 for the W band, 0.2 for the P band)."""
    rows = [json.loads(x) for x in (misfit or raw / "misfit.jsonl").read_text().splitlines() if x.strip()]
    split = split_of(raw)
    res: dict = {"split": split, "groups": {}}
    keys = sorted({(r["band"], r["window"], r["src"]) for r in rows if r["src"]})
    rng = np.random.default_rng(0)
    for band, win, src in keys:
        g = [r for r in rows if r["band"] == band and r["window"] == win and r["src"] == src]
        n_all = sum(1 for r in rows if r["band"] == band and r["window"] == win and r["src"] in (src, None))
        ok = [r for r in g if r["A"] is not None and np.isfinite(r["A"]) and r["A"] > 0]
        ev_terms = {}
        for ev in sorted({r["event"] for r in ok}):
            rr = [r for r in ok if r["event"] == ev]
            ev_terms[ev] = {"n": len(rr), "logA": float(np.median([np.log(r["A"]) for r in rr])),
                            "tau": float(np.median([r["tau"] for r in rr])), "split": split.get(ev),
                            "cc_med": float(np.median([r["cc"] for r in rr])),
                            "E_med": float(np.median([r["E"] for r in rr if r["E"] is not None]))}
        for r in ok:
            et = ev_terms[r["event"]]
            r["a_res"] = float(np.exp(np.log(r["A"]) - et["logA"]))
            r["t_res"] = float(r["tau"] - et["tau"])
        F = [r for r in ok if split.get(r["event"]) == "F"]
        H = [r for r in ok if split.get(r["event"]) == "H"]
        if len(F) < 10:
            continue
        aF = np.array([r["a_res"] for r in F])
        tF = np.array([r["t_res"] for r in F])
        sa = tn_sigma(aF)
        st = float(1.4826 * np.median(np.abs(tF - np.median(tF))))
        tmax = int(np.ceil(3 * st)) if tau_step == 1.0 else round(float(np.ceil(3 * st / tau_step - 1e-9)) * tau_step, 6)
        law = {"sigma_a": round(sa, 4), "sigma_tau_s": round(st, 3), "tau_max_s": tmax,
               "sd_logA": round(float(np.std(np.log(aF))), 4), "n_fit": len(F), "n_fit_events":
               len({r["event"] for r in F})}
        by_d = {}
        for lo, hi in ((5, 30), (30, 60), (60, 90)):
            sub = [r for r in F if lo <= r["dist"] < hi]
            if len(sub) >= 10:
                a_ = np.array([r["a_res"] for r in sub])
                t_ = np.array([r["t_res"] for r in sub])
                by_d[f"{lo}-{hi}"] = {"n": len(sub), "sigma_a": round(tn_sigma(a_), 4),
                                      "sigma_tau_s": round(float(1.4826 * np.median(np.abs(t_ - np.median(t_)))), 3)}
        # station terms (fitting events, stations with >= 3 events)
        sta: dict = {}
        for r in F:
            sta.setdefault(r["sid"], []).append(r)
        st_terms = {k: (float(np.mean([np.log(r["a_res"]) for r in v])), float(np.mean([r["t_res"] for r in v])))
                    for k, v in sta.items() if len({r["event"] for r in v}) >= 3}
        if st_terms:
            rl = [np.log(r["a_res"]) - st_terms[r["sid"]][0] for r in F if r["sid"] in st_terms]
            rt = [r["t_res"] - st_terms[r["sid"]][1] for r in F if r["sid"] in st_terms]
            law["station_terms"] = {"n_stations": len(st_terms), "var_logA_station": round(float(np.var(
                [v[0] for v in st_terms.values()])), 5), "var_logA_within": round(float(np.var(rl)), 5),
                "var_tau_station": round(float(np.var([v[1] for v in st_terms.values()])), 3),
                "var_tau_within": round(float(np.var(rt)), 3)}
        # held-out coverage
        cov = {}
        if H and st > 0:
            evH = sorted({r["event"] for r in H})
            aH = np.array([r["a_res"] for r in H])
            tH = np.array([r["t_res"] for r in H])
            fa = tn_cdf(aH, sa)
            ft = tau_mid_cdf(tH, st, tmax, tau_step)
            eid = np.array([evH.index(r["event"]) for r in H])
            for nm, f in (("A", fa), ("tau", ft)):
                for p in (0.5, 0.9):
                    inside = np.abs(f - 0.5) <= p / 2
                    bs = []
                    for _ in range(n_boot):
                        pick = rng.integers(len(evH), size=len(evH))
                        m = np.concatenate([np.flatnonzero(eid == k) for k in pick])
                        bs.append(inside[m].mean())
                    se = float(np.std(bs))
                    share = float(inside.mean())
                    cov[f"{nm}_{int(p * 100)}"] = {"share": round(share, 4), "se": round(se, 4),
                                                   "pass": abs(share - p) <= max(0.05, 2 * se)}
            cov["n"] = len(H)
            cov["n_events"] = len(evH)
        Es = [r["E"] for r in F if r["E"] is not None]
        shape = {}
        for K in (2, 4):                     # the shape prototype's taps over the event's amplitude (fitting events)
            gs_ = [np.asarray(r[f"g{K}"]) / np.exp(ev_terms[r["event"]]["logA"]) for r in F if f"g{K}" in r]
            ek = [r[f"E{K}"] for r in F if r.get(f"E{K}") is not None]
            if gs_:
                G_ = np.stack(gs_)
                shape[f"K{K}"] = {"sigma_g": round(float(np.sqrt(np.mean(G_ ** 2))), 4),
                                  "sigma_g_per_tap": [round(float(v), 4) for v in np.sqrt(np.mean(G_ ** 2, axis=0))],
                                  "mean_g_per_tap": [round(float(v), 4) for v in G_.mean(axis=0)],
                                  "E_median": round(float(np.median(ek)), 3) if ek else None}
        if F and "shape_L" in F[0]:
            shape["L_s"] = F[0]["shape_L"]
        res["groups"][f"{band}|{win}|{src}"] = {
            "rows_with_signal": len(g), "rows_all": n_all, "rows_A_pos": len(ok),
            "edge_share": round(float(np.mean([r["edge"] for r in g])), 4) if g else None,
            "cc_median_F": round(float(np.median([r["cc"] for r in F])), 4),
            "E_median_F": round(float(np.median(Es)), 3) if Es else None,
            "E_q_F": [round(float(q), 3) for q in np.quantile(Es, [0.1, 0.25, 0.75, 0.9])] if Es else None,
            "law": law, "by_distance": by_d, "heldout": cov, "shape": shape, "event_terms": ev_terms}
    out_path = out_path or raw / "laws.json"
    out_path.write_text(json.dumps(res, indent=1))
    for k, v in res["groups"].items():
        lw = v["law"]
        print(f"{k:22s} n={lw['n_fit']:4d} sA={lw['sigma_a']:.3f} sdlogA={lw['sd_logA']:.3f} "
              f"st={lw['sigma_tau_s']:.2f} tmax={lw['tau_max_s']:5g} cc={v['cc_median_F']:.3f} E={v['E_median_F']} "
              f"edge={v['edge_share']} cov={ {kk: vv['share'] for kk, vv in v['heldout'].items() if isinstance(vv, dict)} }")


# ============================================================================ noise and precursor (decisiveness)

def stage_noise(raw: Path):
    """W-band (1-10 mHz) rms of the real noise in [origin - 3,600 s, origin - 900 s] per component, and the pool of
    real pre-origin noise for ``v3_seis_lik_bench.py --noise-pool`` (station id NET.STA)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [1e-3, 1e-2], btype="bandpass", fs=1.0, output="sos")
    rms: list[list[float]] = [[], [], []]
    segs, sids = [], []
    for ev in load_events(raw):
        f = raw / ev["id"] / "data.npz"
        if not f.exists():
            continue
        D = np.load(f)
        Y, OK, SID = D["y"], D["ok"], D["sid"]
        t0 = float(D["t0_rel"])
        n0 = round(-t0)
        t = np.arange(n0) + t0
        w = np.clip((t - t0) / CUT_TAPER_S, 0, 1) * np.clip(-t / CUT_TAPER_S, 0, 1)
        tap = 0.5 - 0.5 * np.cos(np.pi * w)
        sel = (t >= -3600) & (t < -900)
        a, b = round(-4320 - t0), round(-120 - t0)
        for i in np.flatnonzero(OK):
            x = np.asarray(Y[i, :, :n0], np.float64)
            xf = sosfiltfilt(sos, x * tap, axis=-1)
            for c in range(3):
                rms[c].append(float(np.sqrt(np.mean(xf[c, sel] ** 2))))
            seg = np.asarray(Y[i, :, a:b], np.float32)
            if np.all(np.isfinite(seg)) and np.all(seg.std(axis=1) > 0):
                segs.append(seg)
                sids.append(".".join(str(SID[i]).split(".")[:2]))
    for c, name in enumerate("ZNE"):
        q = np.quantile(rms[c], [0.1, 0.25, 0.5, 0.75, 0.9])
        print(f"{name}: {len(rms[c])} records; W-band rms (m) 10/25/50/75/90 %: " + " ".join(f"{v:.2e}" for v in q))
    np.savez(raw / "noise_pool.npz", noise=np.stack(segs), sid=np.array(sids))
    print(f"noise_pool.npz: {len(segs)} segments, {len(set(sids))} stations")


def stage_precursor(raw: Path, store_dir: str, ptimes: str):
    """The signal before P. (1) Store node traces (pre-P window as the generator's, 60 s lead): rms over
    [tP-60, tP-30), [tP-30, tP-10), [tP-10, tP-2) over the rms of [tP, tP+60), raw 1 s samples, the largest of Z/N/E
    and eight azimuths of a 20 deg thrust. (2) At 5-20 deg: the same over [tP-30, tP-2) and [tP-10, tP-2), Z, each
    window's mean removed, in the finite-fault synthetics and the real records (medians)."""
    from tsunamisim_v3.seismic import store as S
    pt = json.loads(Path(ptimes).read_text())
    tp_tab = np.asarray(pt["tp_s"])
    gf = S.GFStore.from_dir(store_dir, window=S.PWindow(tp_s=tp_tab, pre_s=60.0, taper_s=20.0))  # 60 s lead
    m6 = S.fault_m6(0.0, 20.0, 90.0)
    for dep in (10.0, 20.0, 35.0):
        for dist in (5.1, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0):
            iz, ix, _ = gf.nodes(dep, dist)[0]
            a, g = gf.g10(dep, dist)
            t = gf.t0 + gf.dt * (a + np.arange(g.shape[-1]))
            tp = float(tp_tab[iz, ix])
            r: list[list[float]] = [[], [], []]
            for az in range(0, 360, 45):
                x = S.g10_to_zne(m6, float(az), float((az + 180) % 360)) @ g
                ref = np.sqrt((x[:, (t >= tp) & (t < tp + 60)] ** 2).mean(axis=1)).max()
                for o, (a0, a1) in zip(r, ((60, 30), (30, 10), (10, 2)), strict=True):
                    o.append(np.sqrt((x[:, (t >= tp - a0) & (t < tp - a1)] ** 2).mean(axis=1)).max() / ref)
            print(f"store {dep:4.0f} km {dist:5.1f} deg: " + " ".join(f"{max(o):.3f}" for o in r))

    def ratio(v, k0, a0, a1):
        q = v[k0 - a0:k0 - a1]
        p = v[k0:k0 + 60]
        return float(np.std(q) / np.std(p))

    rows = []
    for ev in load_events(raw):
        e = raw / ev["id"]
        if not (e / "synth.npz").exists():
            continue
        D, Z = np.load(e / "data.npz"), np.load(e / "synth.npz")
        Y, OK, SY = D["y"], D["ok"], Z["ffm"]
        sel = json.loads((e / "stations.json").read_text())
        n_pre = round(-float(D["t0_rel"]))
        iz = int(np.argmin(np.abs(np.asarray(pt["source_depths_km"]) - min(max(ev["depth_km"], 4), 80))))
        for i, x in enumerate(sel):
            if not OK[i]:
                continue
            dist = float(S.geometry(ev["lat"], ev["lon"], x["lat"], x["lon"])[0])
            if not 5 <= dist < 20:
                continue
            tp = round(float(tp_tab[iz, int(np.clip(round((dist - 5.0) / 0.1), 0, tp_tab.shape[1] - 1))]))
            y = np.asarray(Y[i, 0], np.float64)
            s_ = np.asarray(SY[i, 0], np.float64)
            rows.append((dist, ratio(y, n_pre + tp, 30, 2), ratio(y, n_pre + tp, 10, 2), ratio(s_, tp, 30, 2),
                         ratio(s_, tp, 10, 2)))
    arr = np.array(rows)
    for lo, hi in ((5, 10), (10, 15), (15, 20)):
        m = (arr[:, 0] >= lo) & (arr[:, 0] < hi)
        md = np.median(arr[m], axis=0)
        print(f"{lo}-{hi} deg, {m.sum()} records: real {md[1]:.3f} / {md[2]:.3f}; synthetic {md[3]:.3f} / {md[4]:.3f}")


# ============================================================================ the P band (amendment 3)

PPRE_S, PPOST_S = 4500.0, 1800.0    # the P band's data window [origin - PPRE_S, origin + PPOST_S] (amendment 3)
P_DT = 0.2                          # the P store's lattice (5 samples/s)
P_PRE_FILT = (0.004, 0.008, 1.6, 2.0)   # Hz: response removal's taper (zero above 2 Hz, under 5 sps's Nyquist)
P_CUT_TAPER_S = 300.0               # both records cut at the analysis end with this cosine taper
P_NOISE_WIN = (-2400.0, -120.0)     # the noise window for the SNR (s from the origin)
P_BANDS_HZ = {"P": (0.01, 1.0), "p10_50": (0.01, 0.05), "p50_200": (0.05, 0.2), "p200_500": (0.2, 0.5),
              "p500_1000": (0.5, 1.0)}
P_WINDOWS = {"P": (-10.0, 60.0), "all": (-10.0, 240.0)}     # s from t_P (the desk's channel: last P + 240 s)
P_TAU_MAX_S = 15.0                  # the best shift's range, |tau| <= 15 s on the 0.2 s lattice (amendment 3)
P_CHANS = ("BHZ", "HHZ")            # one vertical per station: BHZ, else HHZ


def stage_pstations(raw: Path, ids=None):
    for ev in load_events(raw, ids):
        d = raw / ev["id"] / "pxml"
        d.mkdir(parents=True, exist_ok=True)
        for net in NETS:
            f = d / f"{net}.xml"
            if f.exists():
                continue
            q = {"network": net, "channel": ",".join(P_CHANS), "level": "response", "starttime": iso(ev["t"] - PPRE_S),
                 "endtime": iso(ev["t"] + PPOST_S), "format": "xml"}
            st, body = http(f"{DC[NET_DC[net]]}/station/1/query?" + urllib.parse.urlencode(q))
            if st not in (200, 204, 404):
                print(ev["id"], net, "HTTP", st, "- retry later", flush=True)
                continue
            f.write_bytes(body if st == 200 else b"")
            print(ev["id"], net, st, len(body), flush=True)


def pchoose(ev: dict, raw: Path) -> list[dict]:
    """Per station: one location with BHZ (else HHZ) open over the window, every subfault at 5-90 deg."""
    from obspy import UTCDateTime, read_inventory

    from tsunamisim_v3.seismic import realnoise as RN
    from tsunamisim_v3.seismic import store as S
    sf = read_ffm(raw / ev["id"] / "src" / "ffm.param")
    t0, t1 = UTCDateTime(ev["t"] - PPRE_S), UTCDateTime(ev["t"] + PPOST_S)
    out = []
    for net in NETS:
        f = raw / ev["id"] / "pxml" / f"{net}.xml"
        if not f.exists() or f.stat().st_size == 0:
            continue
        for nw in read_inventory(str(f)):
            for sta in nw:
                if sta.code in RN.RESTRICTED_STATIONS.get(nw.code, ()):
                    continue
                locs: dict[str, dict] = {}
                for ch in sta:
                    if ch.start_date > t0 or (ch.end_date is not None and ch.end_date < t1):
                        continue
                    locs.setdefault(ch.location_code, {})[ch.code] = ch
                best = None
                for code in P_CHANS:
                    for loc in sorted(locs, key=lambda c: (RN.loc_rank(c), c)):
                        if code in locs[loc]:
                            best = (loc, code, locs[loc][code])
                            break
                    if best:
                        break
                if best is None:
                    continue
                loc, code, ch = best
                dd = S.geometry(sf[:, 0], sf[:, 1], ch.latitude, ch.longitude)[0]
                if dd.min() >= 5.0 + 1e-6 and dd.max() <= 90.0 - 1e-6:
                    out.append({"net": nw.code, "sta": sta.code, "loc": loc, "chan": code, "lat": ch.latitude,
                                "lon": ch.longitude, "dc": NET_DC[nw.code]})
    return out


def stage_pfetch(raw: Path, ids=None):
    import concurrent.futures as cf
    for ev in load_events(raw, ids):
        d = raw / ev["id"] / "pmseed"
        d.mkdir(parents=True, exist_ok=True)
        if (d / "done.json").exists():
            continue
        sel = pchoose(ev, raw)
        (raw / ev["id"] / "pstations.json").write_text(json.dumps(sel, indent=0))
        s0, s1 = iso(ev["t"] - PPRE_S), iso(ev["t"] + PPOST_S)
        jobs = {}
        for dc in sorted({x["dc"] for x in sel}):
            lines = [f"{x['net']} {x['sta']} {x['loc'] or '--'} {x['chan']} {s0} {s1}" for x in sel if x["dc"] == dc]
            k = LINES_PER_POST.get(dc, 120)
            jobs[dc] = [lines[i:i + k] for i in range(0, len(lines), k)]

        def run(dc, jobs=jobs, d=d):
            res = []
            for k, chunk in enumerate(jobs[dc]):
                f = d / f"{dc}_{k:02d}.mseed"
                if f.exists():
                    res.append((dc, k, "kept"))
                    continue
                st, body = http(f"{DC[dc]}/dataselect/1/query", ("\n".join(chunk) + "\n").encode())
                if st in (200, 204):
                    f.write_bytes(body)
                res.append((dc, k, st, len(body)))
            return res

        with cf.ThreadPoolExecutor(max(1, len(jobs))) as ex:
            res = [r for rr in ex.map(run, list(jobs)) for r in rr]
        bad = [r for r in res if r[2] not in (200, 204, "kept")]
        print(ev["id"], len(sel), "stations;", res if bad else f"{len(res)} requests ok", flush=True)
        if not bad:
            (d / "done.json").write_text(json.dumps({"stations": len(sel), "requests": res}))


def pprep_event(args):
    from obspy import Stream, UTCDateTime, read, read_inventory
    ev, raw = args
    e = raw / ev["id"]
    if (e / "pdata.npz").exists() or not (e / "pmseed" / "done.json").exists():
        return None
    sel = json.loads((e / "pstations.json").read_text())
    st = Stream()
    for f in sorted((e / "pmseed").glob("*.mseed")):
        if f.stat().st_size:
            st += read(str(f))
    inv = None
    for f in sorted((e / "pxml").glob("*.xml")):
        if f.stat().st_size:
            inv = read_inventory(str(f)) if inv is None else inv + read_inventory(str(f))
    t0 = UTCDateTime(ev["t"] - PPRE_S + EDGE_S)
    n = round((PPRE_S + PPOST_S - 2 * EDGE_S) / P_DT)
    Y = np.full((len(sel), n), np.nan, np.float32)
    flags = []
    for i, x in enumerate(sel):
        sub = st.select(network=x["net"], station=x["sta"], location=x["loc"], channel=x["chan"])
        why = ""
        try:
            sub = sub.copy()
            sub.merge(method=1, fill_value=None)
            if len(sub) != 1 or np.ma.is_masked(sub[0].data):
                raise ValueError(f"{len(sub)} traces or gaps")
            tr = sub[0]
            raw_i = np.abs(np.asarray(tr.data, np.float64))
            m = raw_i.max()
            if m == 0 or (m > 2.0 ** 22 and int((raw_i >= 0.999 * m).sum()) >= 3):
                raise ValueError(f"{tr.id} flat or clipped")
            if tr.stats.starttime > t0 or tr.stats.endtime < t0 + (n - 1) * P_DT:
                raise ValueError(f"{tr.id} short")
            sub.detrend("demean")
            sub.detrend("linear")
            sub.taper(0.02)
            sub.remove_response(inventory=inv, output="DISP", pre_filt=P_PRE_FILT, water_level=None)
            tr = sub[0]
            if tr.stats.channel[-1] != "Z":
                raise ValueError(f"{tr.id} not vertical")
            tr.interpolate(sampling_rate=1.0 / P_DT, method="lanczos", a=12, starttime=t0, npts=n)
            Y[i] = tr.data[:n]
        except Exception as err:                # noqa: BLE001  (a station that fails any check is left out)
            why = str(err)[:160]
        flags.append(why)
    ok = np.array([f == "" and np.isfinite(Y[i]).all() for i, f in enumerate(flags)])
    np.savez_compressed(e / "pdata.npz", y=Y, ok=ok, t0_rel=-PPRE_S + EDGE_S, dt=P_DT,
                        sid=np.array([f"{x['net']}.{x['sta']}.{x['loc']}" for x in sel]), flags=np.array(flags))
    return f"{ev['id']} {int(ok.sum())} of {len(sel)} stations ok (P band)"


def stage_pprep(raw: Path, ids=None, procs=8):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as pool:
        for r in pool.imap_unordered(pprep_event, [(ev, raw) for ev in load_events(raw, ids)]):
            if r:
                print(r, flush=True)


def psynth_event(args):
    """The P band's synthetics: the P-window store v1 as the desk uses it (``config.p_store``: the window 10 s before
    the store's first P, 5 s taper, no low-pass), nearest nodes within a layer, Z only, 5 samples/s from the
    origin; every subfault's double couple times its moment, shifted by its rupture time (0.2 s lattice), convolved
    with its source time function; the moment tensor likewise."""
    ev, raw, pstore = args
    from tsunamisim_v3.seismic import config
    from tsunamisim_v3.seismic import store as S
    e = raw / ev["id"]
    if (e / "psynth.npz").exists() or not (e / "pdata.npz").exists():
        return ev["id"], "skip"
    gp = config.p_store(pstore)
    sel = json.loads((e / "pstations.json").read_text())
    sf = read_ffm(e / "src" / "ffm.param")
    mtj = json.loads((e / "src" / "mt.json").read_text())
    m6c, clat, clon, cdep, ctime, cdur = mt_m6(mtj["properties"])
    if ctime:
        from datetime import datetime
        tc = datetime.fromisoformat(str(ctime)).timestamp() - ev["t"]
    else:
        tc = 0.0
    if abs(tc) < 5.0:                       # amendment 2
        tc = 0.5 * cdur
    n = round(PPOST_S / P_DT)
    pad = round(600 / P_DT)
    lo_d, hi_d = float(gp.depths_km[0]), float(gp.depths_km[-1])
    stf = {}
    for r in sf:
        stf.setdefault((r[8], r[9]), asym_cosine(r[8], r[9], P_DT))
    tri = triangle(cdur, P_DT)
    out = {"ffm": np.zeros((len(sel), n), np.float32), "mt": np.zeros((len(sel), n), np.float32)}
    m6s = np.stack([S.fault_m6(r[5], r[6], r[4], r[10] * 1e-7) for r in sf])
    for i, x in enumerate(sel):
        dist, az, baz = S.geometry(sf[:, 0], sf[:, 1], x["lat"], x["lon"])
        acc = {k: np.zeros(n + pad) for k in stf}
        for j, r in enumerate(sf):
            a, g = gp.g10(min(max(r[2], lo_d), hi_d), float(dist[j]))
            u = (S.g10_to_zne(m6s[j], float(az[j]), float(baz[j])) @ g)[0]
            k0 = a + round(r[7] / P_DT)
            m = min(u.size, n + pad - k0)
            if m > 0:
                acc[(r[8], r[9])][k0:k0 + m] += u[:m]
        out["ffm"][i] = sum(np.convolve(v, stf[k])[:n] for k, v in acc.items())
        d1, az1, baz1 = S.geometry(clat, clon, x["lat"], x["lon"])
        a, g = gp.g10(min(max(cdep, lo_d), hi_d), float(d1))
        u = (S.g10_to_zne(m6c, float(az1), float(baz1)) @ g)[0]
        full = np.zeros(n + 2 * pad)
        k0 = a + round(tc / P_DT) - tri.size // 2 + pad
        mlen = min(u.size, full.size - k0)
        full[k0:k0 + mlen] = u[:mlen]
        out["mt"][i] = np.convolve(full, tri)[pad:pad + n]
    np.savez_compressed(e / "psynth.npz", **out, n_subfaults=len(sf), n_above_store=int((sf[:, 2] < lo_d).sum()),
                        n_below_store=int((sf[:, 2] > hi_d).sum()), centroid_shift_s=tc, mt_duration_s=cdur)
    return ev["id"], f"{len(sel)} stations, {len(sf)} subfaults (P band)"


def stage_psynth(raw: Path, ids=None, pstore=None, procs=8):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as pool:
        for r in pool.imap_unordered(psynth_event, [(ev, raw, pstore) for ev in load_events(raw, ids)]):
            print(*r, flush=True)


def pmisfit_event(args):
    """As ``misfit_event`` for the P band (amendment 3): Z only, t_P the P store's first P at the ComCat hypocentre
    (nearest node within a layer), |tau| <= 15 s on the 0.2 s lattice."""
    ev, raw, pstore = args
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.signal import butter, sosfiltfilt

    from tsunamisim_v3.seismic import config
    from tsunamisim_v3.seismic import store as S
    e = raw / ev["id"]
    if not (e / "psynth.npz").exists():
        return []
    D = np.load(e / "pdata.npz")
    Z = np.load(e / "psynth.npz")
    sel = json.loads((e / "pstations.json").read_text())
    gp = config.p_store(pstore)
    t_end = min(PPOST_S - EDGE_S, analysis_end_s(ev))
    t0_rel = float(D["t0_rel"])
    n_pre = round(-t0_rel / P_DT)
    n_tot = round((-t0_rel + t_end) / P_DT)
    t = np.arange(n_tot) * P_DT + t0_rel
    w_end = np.clip((t_end - t) / P_CUT_TAPER_S, 0.0, 1.0)
    w_beg = np.clip((t - t0_rel) / P_CUT_TAPER_S, 0.0, 1.0)
    taper = (0.5 - 0.5 * np.cos(np.pi * w_end)) * (0.5 - 0.5 * np.cos(np.pi * w_beg))
    nz = (t >= P_NOISE_WIN[0]) & (t < P_NOISE_WIN[1])
    dep = min(max(ev["depth_km"], float(gp.depths_km[0])), float(gp.depths_km[-1]))
    q = round(P_TAU_MAX_S / P_DT)
    lags = np.arange(-q, q + 1)
    rows = []
    for i, x in enumerate(sel):
        if not D["ok"][i]:
            continue
        dist = float(S.geometry(ev["lat"], ev["lon"], x["lat"], x["lon"])[0])
        iz, ix, _ = gp.nodes(dep, dist)[0]
        tp = float(gp.window.tp_s[iz, ix])
        d = np.asarray(D["y"][i, :n_tot], np.float64) * taper
        syn = {}
        for src in ("ffm", "mt"):
            s_ = np.zeros(n_tot)
            s_[n_pre:] = np.asarray(Z[src][i, : n_tot - n_pre], np.float64)
            syn[src] = s_ * taper
        for band, (f1, f2) in P_BANDS_HZ.items():
            sos = butter(4, [f1, f2], btype="bandpass", fs=1.0 / P_DT, output="sos")
            df = sosfiltfilt(sos, d)
            noise_var = float(df[nz].var())
            sf_ = {src: sosfiltfilt(sos, v) for src, v in syn.items()}
            for wname, (a0, a1) in P_WINDOWS.items():
                wa, wb = tp + a0, min(tp + a1, t_end - P_CUT_TAPER_S)
                if wb - wa < 30.0:
                    continue
                win = (t >= wa) & (t < wb)
                nw = int(win.sum())
                ia = int(np.flatnonzero(win)[0])
                dw = df[win]
                snr = float(np.sqrt(dw.var() / max(noise_var, 1e-300)))
                rec = {"event": ev["id"], "zone": ev["zone"], "sid": str(D["sid"][i]), "chan": x["chan"],
                       "dist": round(dist, 2), "band": band, "window": wname, "n": nw, "snr": [round(snr, 2)]}
                if snr < SNR_MIN or ia - q < 0 or ia + q + nw > n_tot:
                    rows.append({**rec, "src": None})
                    continue
                for src, sv in sf_.items():
                    sw_all = sliding_window_view(sv, nw)[ia - lags]          # row j: the synthetic delayed by lags[j]
                    num = sw_all @ dw
                    ss_all = np.einsum("ij,ij->i", sw_all, sw_all)
                    den = np.sqrt(float(dw @ dw) * ss_all)
                    cc_all = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
                    j = int(np.argmax(cc_all))
                    sw, ss = sw_all[j], float(ss_all[j])
                    A = float(num[j]) / ss if ss > 0 else float("nan")
                    res = float(((dw - A * sw) ** 2).sum())
                    ne = noise_var * nw
                    rows.append({**rec, "src": src, "comps": "Z", "tau": round(float(lags[j]) * P_DT, 1),
                                 "edge": abs(int(lags[j])) == q, "cc": round(float(cc_all[j]), 5), "A": A,
                                 "E": (res - ne) / ne if ne > 0 else None, "res_frac": res / float(dw @ dw),
                                 "noise_frac": ne / float(dw @ dw)})
    return rows


def stage_pmisfit(raw: Path, ids=None, pstore=None, procs=8):
    import multiprocessing as mp
    evs = load_events(raw, ids)
    out = raw / "pmisfit.jsonl"
    with mp.get_context("fork").Pool(procs) as pool, out.open("w") as fh:
        for rows in pool.imap_unordered(pmisfit_event, [(ev, raw, pstore) for ev in evs]):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            if rows:
                print(rows[0]["event"], len(rows), "rows", flush=True)


def stage_pnoise(raw: Path):
    """The P band's pool of real pre-origin noise for ``v3_seis_lik_bench.py --pnoise-pool``: [origin - 4,320 s,
    origin - 120 s] of every good vertical at 5 samples/s (station id NET.STA)."""
    segs, sids = [], []
    for ev in load_events(raw):
        f = raw / ev["id"] / "pdata.npz"
        if not f.exists():
            continue
        D = np.load(f)
        Y, OK, SID = D["y"], D["ok"], D["sid"]             # read each array once (an npz member is read per access)
        t0 = float(D["t0_rel"])
        a, b = round((-4320 - t0) / P_DT), round((-120 - t0) / P_DT)
        for i in np.flatnonzero(OK):
            seg = np.asarray(Y[i, a:b], np.float32)
            if np.all(np.isfinite(seg)) and seg.std() > 0:
                segs.append(seg)
                sids.append(".".join(str(SID[i]).split(".")[:2]))
    np.savez(raw / "pnoise_pool.npz", noise=np.stack(segs), sid=np.array(sids))
    print(f"pnoise_pool.npz: {len(segs)} segments, {len(set(sids))} stations")


def fit_scale_mix(a: np.ndarray, M: int = 3):
    """The amplitude law of decision C1 B: sum_j w_j TN(1, sigma_j^2) (each truncated to A > 0), by maximum
    likelihood (Nelder-Mead from two starts). Returns (weights, sigmas, negative log likelihood)."""
    from scipy.optimize import minimize
    from scipy.special import log_ndtr

    def logpdf(x):
        s = np.exp(x[:M])
        w = np.exp(np.r_[0.0, x[M:]])
        w /= w.sum()
        comp = np.stack([-0.5 * ((a - 1.0) / sj) ** 2 - np.log(sj) - 0.5 * np.log(2 * np.pi) - log_ndtr(1.0 / sj)
                         for sj in s])
        return np.logaddexp.reduce(np.log(w)[:, None] + comp, axis=0), w, s

    best = None
    for init in ([np.log(0.3), np.log(1.0), np.log(5.0)][:M], [np.log(0.2), np.log(0.6), np.log(3.0)][:M]):
        r = minimize(lambda x: -logpdf(x)[0].sum(), np.r_[init, [-1.5] * (M - 1)], method="Nelder-Mead",
                     options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or r.fun < best.fun:
            best = r
    _, w, s = logpdf(best.x)
    return w, s, float(best.fun)


def mix_cdf(a, w, s):
    return sum(wi * tn_cdf(a, si) for wi, si in zip(w, s, strict=True))


def stage_plaws(raw: Path, n_boot: int = 2000):
    """The P band's laws (amendment 3): as ``stage_laws`` on pmisfit.jsonl with tau on the 0.2 s lattice, plus the
    C1 B amplitude mixture (three components) from the fitting events and its held-out coverage."""
    stage_laws(raw, raw / "plaws.json", n_boot, misfit=raw / "pmisfit.jsonl", tau_step=P_DT)
    res = json.loads((raw / "plaws.json").read_text())
    rows = [json.loads(x) for x in (raw / "pmisfit.jsonl").read_text().splitlines() if x.strip()]
    split = split_of(raw)
    rng = np.random.default_rng(1)
    for key, grp in res["groups"].items():
        band, win, src = key.split("|")
        ok = [r for r in rows if r["band"] == band and r["window"] == win and r["src"] == src and r["A"] is not None
              and np.isfinite(r["A"]) and r["A"] > 0]
        et = {ev: v["logA"] for ev, v in grp["event_terms"].items()}
        aF = np.array([np.exp(np.log(r["A"]) - et[r["event"]]) for r in ok if split.get(r["event"]) == "F"])
        H = [r for r in ok if split.get(r["event"]) == "H"]
        if aF.size < 30:
            continue
        w, s, nll = fit_scale_mix(aF, 3)
        mix = {"weights": [round(float(v), 6) for v in w], "sigmas": [round(float(v), 6) for v in s],
               "nll_per_n_F": round(nll / aF.size, 5)}
        if H:
            aH = np.array([np.exp(np.log(r["A"]) - et[r["event"]]) for r in H])
            evH = sorted({r["event"] for r in H})
            eid = np.array([evH.index(r["event"]) for r in H])
            f = mix_cdf(aH, w, s)
            for p in (0.5, 0.9):
                inside = np.abs(f - 0.5) <= p / 2
                bs = [inside[np.concatenate([np.flatnonzero(eid == k) for k in rng.integers(len(evH), size=len(evH))])]
                      .mean() for _ in range(n_boot)]
                se = float(np.std(bs))
                mix[f"A_{int(p * 100)}"] = {"share": round(float(inside.mean()), 4), "se": round(se, 4),
                                            "pass": abs(float(inside.mean()) - p) <= max(0.05, 2 * se)}
        grp["amp_mix"] = mix
    (raw / "plaws.json").write_text(json.dumps(res, indent=1))
    for k, v in res["groups"].items():
        if "amp_mix" in v:
            print(k, "amp_mix", v["amp_mix"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--raw", default=str(ROOT / "raw/v3/seiscal"))
    ap.add_argument("--events", default=None)
    ap.add_argument("--store", default="/opt/seis/wstore_v1_1")
    ap.add_argument("--ptimes", default=str(ROOT / "data/v3/seismic/wstore_v1_1_ptimes.json"))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--pstore", default="/opt/seis/pstore_v1")
    a = ap.parse_args()
    raw = Path(a.raw)
    if a.stage == "events":
        stage_events(raw)
    elif a.stage in ("src", "stations", "fetch"):
        {"src": stage_src, "stations": stage_stations, "fetch": stage_fetch}[a.stage](raw, a.events)
    elif a.stage == "prep":
        stage_prep(raw, a.events, a.procs)
    elif a.stage == "synth":
        stage_synth(raw, a.events, a.store, a.ptimes, a.procs)
    elif a.stage == "misfit":
        stage_misfit(raw, a.events, a.ptimes, a.procs)
    elif a.stage == "laws":
        stage_laws(raw)
    elif a.stage == "noise":
        stage_noise(raw)
    elif a.stage == "precursor":
        stage_precursor(raw, a.store, a.ptimes)
    elif a.stage in ("pstations", "pfetch"):
        {"pstations": stage_pstations, "pfetch": stage_pfetch}[a.stage](raw, a.events)
    elif a.stage == "pprep":
        stage_pprep(raw, a.events, a.procs)
    elif a.stage == "psynth":
        stage_psynth(raw, a.events, a.pstore, a.procs)
    elif a.stage == "pmisfit":
        stage_pmisfit(raw, a.events, a.pstore, a.procs)
    elif a.stage == "plaws":
        stage_plaws(raw)
    elif a.stage == "pnoise":
        stage_pnoise(raw)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
