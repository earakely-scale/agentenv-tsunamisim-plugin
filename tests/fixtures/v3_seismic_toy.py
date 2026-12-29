"""STAND-IN seismograms for the publishing path's tests and dry run: made-up noise and pulses in the published file
format (scripts/hub_seismic.py), and a scripted player's seismic calls added to a log. Not data, not a result: every
file says ``stand_in: true`` and a release build refuses it. The picks and the Mwp come from the desk's own tools run
on the made-up traces; the travel times are a rough table and the W-phase answer is typed in."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from tsunamisim_core import data as D
from tsunamisim_v3.seismic.tools import mwp as MWP
from tsunamisim_v3.seismic.tools import picker

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import hub_seismic as SEIS

STATIONS = REPO / "data" / "v3" / "seismic" / "stations_v1.json"
SENS = {"w": 2.0e9, "p": 6.0e8}                        # counts per m/s, a round number
RESP = {"poles": [[-0.037, 0.037], [-0.037, -0.037]], "zeros": [[0.0, 0.0], [0.0, 0.0]],   # a made-up flat response,
        "transfer": "LAPLACE (RADIANS/SECOND)", "sensitivity_freq": 0.05, "polarity": 1.0}  # so W-phase gets records
P_TABLE = ((0, 0), (5, 78), (10, 145), (20, 275), (30, 370), (40, 455), (50, 535), (60, 607), (70, 671), (80, 728),
           (90, 780))                                  # rough P times (s) by distance (deg)
NOTE = "STAND-IN: made-up seismograms for testing the viewer and the builders; not data and not a result"


def p_time(deg: float) -> float:
    return float(np.interp(deg, *zip(*P_TABLE, strict=True)))


def _noise(rng, n: int, dt: float, sd: float) -> np.ndarray:
    w = 2 * math.pi * dt / 6.0                         # a 6-s microseism peak
    r = math.exp(-dt / 12.0)
    x = lfilter([1.0], [1.0, -2 * r * math.cos(w), r * r], rng.normal(size=n + 500))[500:]
    return x / x.std() * sd


def _traces(rng, mw: float, deg: float, hours=(1.0, 1.0)) -> dict[str, np.ndarray]:
    """Ground velocity (m/s) at one station from an hour before the origin: noise, a P pulse whose double integral
    gives this Mw at this distance (so that Mwp has something to find), and a long-period wave for the W band."""
    m0, tp = 10 ** (1.5 * mw + 9.1), p_time(deg)
    dur = 2.0 * 10 ** ((mw - 6.0) / 2.0) * 2.5
    out = {}
    for b, dt in SEIS.BANDS.items():
        t = dt * np.arange(round(sum(hours) * 3600 / dt)) - hours[0] * 3600
        v = _noise(rng, t.size, dt, 2.0e-7 if b == "p" else 4.0e-8)
        if b == "p":
            u = np.interp(t, [tp, tp + dur / 2, tp + dur], [0, 2 / dur, 0], left=0, right=0)
            v += np.gradient(u, dt) * m0 / MWP.moment_factor(deg) + _burst(rng, t, tp, dur, 4e-6)
        else:
            k = (t > tp) * (t < tp + 15 * deg + 300)
            v += k * np.sin(2 * math.pi * (t - tp) / 220.0) * 1e-7 * 10 ** (mw - 8.0) * np.sqrt(np.clip(t - tp, 0, None) / 200)
        out[b] = v
    return out


def _burst(rng, t, tp, dur, amp):
    x = rng.normal(size=t.size) * amp
    return lfilter([0.3], [1, -0.7], x) * np.where(t >= tp, np.exp(-np.clip(t - tp, 0, None) / (2 * dur)), 0.0)


DARK = {-1: ("w", "p"), -2: ("p",)}                   # unmodelled channels: the farthest station's two, the next's P


def add_seismograms(season_dir: Path) -> None:
    """A ``seismic/`` folder in every event folder of a (toy) season, and the hidden fields the publish step reads
    (``<season>/seismic/<id>.json``: the release schedule, and which channels are modelled; ``DARK`` are not, so
    the published folder leaves them out)."""
    root = season_dir / "root"
    table = json.loads(STATIONS.read_text())["stations"]
    for k, ev in enumerate(json.loads((root / "events.json").read_text())):
        d = root / "events" / ev["event_id"]
        if not d.is_dir():
            continue
        rng = np.random.default_rng(100 + k)
        origin = D.iso_to_epoch(ev["origin_utc"])
        near = [(SEIS.distance_deg(ev["lat"], ev["lon"], s["lat"], s["lon"]), s) for s in table]
        near = sorted((x for x in near if 5 <= x[0] <= 90), key=lambda x: x[0])[::4]
        st, tr = [], {"w": [], "p": []}
        release, channels = {}, []
        dark = {(near[k][1]["id"], b) for k, bs in DARK.items() for b in bs}
        for deg, s in near:
            bands = {b: {"channel": c, "units": "counts", "sensitivity": SENS[b], "full_scale_counts": 2**25,
                         "response": RESP} for b, c in (("w", "LHZ"), ("p", "BHZ"))}
            st.append({"id": s["id"], "lat": s["lat"], "lon": s["lon"], "latency_s": round(float(rng.uniform(5, 30)), 1),
                       "bands": bands})
            release[s["id"]] = {"w": [10.0, st[-1]["latency_s"] + 5.0, 1.0], "p": [4.0, st[-1]["latency_s"], 0.5]}
            channels += [{"id": s["id"], "band": b, "modelled": (s["id"], b) not in dark} for b in ("w", "p")]
            for b, v in _traces(rng, float(ev["mw_final"]), deg).items():
                x = np.rint(v * SENS[b]).astype(np.int32)
                if deg == near[2][0]:
                    x[-2000:-1500] = SEIS.GAP          # one station with an outage
                tr[b].append((f"{s['id']}.{bands[b]['channel']}", origin - 3600.0, x))
        meta = {"noise_day": None, "stand_in": True, "note": NOTE, "stations": st,
                "networks": sorted({s["id"].split(".")[0] for s in st})}
        SEIS.write_event(d / "seismic", meta, tr)
        (season_dir / "seismic").mkdir(exist_ok=True)
        (season_dir / "seismic" / f"{ev['event_id']}.json").write_text(json.dumps(
            {"episode_id": ev["event_id"], "release": release, "channels": channels}))


def seismic_calls(season_dir: Path, log: dict, n_stations: int = 8) -> dict:
    """The log with a scripted player's seismic calls put in its first turns (no clock cost, so the rest still
    replays): picks at the first pages, predicted arrivals for a trial hypocentre the player types in (its second
    page: the tool refuses without one), then Mwp, then a typed-in W-phase answer."""
    log = json.loads(json.dumps(log))
    eid = log["event"]["event_id"]
    ev = D.get_event(season_dir / "root", eid)
    d = season_dir / "root" / "events" / eid / "seismic"
    origin = D.iso_to_epoch(ev["origin_utc"])
    meta, band = SEIS.read_stations(d), SEIS.read_band(d, "p")
    st = sorted(meta["stations"], key=lambda s: SEIS.distance_deg(ev["lat"], ev["lon"], s["lat"], s["lon"]))[:n_stations]
    trial = (round(float(ev["lat"]) + 0.4, 2), round(float(ev["lon"]) - 0.3, 2), 35.0)     # the player's own guess
    for k, turn in enumerate(log["turns"][:3]):
        now = D.iso_to_epoch(turn["t_utc"])
        out: list[tuple[str, dict, dict]] = []
        picks, mags, arr = [], [], {}
        for s in st:
            deg = SEIS.distance_deg(ev["lat"], ev["lon"], s["lat"], s["lon"])
            t0, x = band[f"{s['id']}.BHZ"]
            v, rel, tp = x / SENS["p"], now - s["latency_s"], origin + p_time(deg)
            dtr = SEIS.distance_deg(trial[0], trial[1], s["lat"], s["lon"])
            arr[s["id"]] = {"distance_deg": round(dtr, 2), "times": {"P": round(p_time(dtr), 1)}}
            pk = picker.pick_p(v, t0, 0.2, (tp - 30, tp + 60), rel)
            if pk is not None:
                picks.append({"station": s["id"], "time_utc": D.epoch_to_iso(pk.time), "snr": round(min(pk.snr, 999), 1)})
                mags.append(MWP.station_mwp(v, t0, 0.2, pk.time, origin + 1.8 * p_time(deg), deg, rel))
        if k == 1:
            out.append(("predicted_arrivals", {"lat": trial[0], "lon": trial[1], "depth_km": trial[2],
                                               "stations": [s["id"] for s in st]}, arr))
        if picks:
            out.append(("pick_p", {"stations": [p["station"] for p in picks]}, {"picks": picks}))
        net = MWP.network_mwp(mags)
        if net["mwp"] is not None:
            out.append(("mwp", {"stations": [p["station"] for p in picks]},
                        {"mwp": round(net["mwp"], 2), "n": net["n"], "sd": net["sd"]}))
        if k == 2:
            out.append(("wphase", {"stations": "all"},
                        {"ok": True, "mww": round(float(ev["mw_final"]) - 0.05, 2), "note": "STAND-IN: typed in",
                         "preliminary_mw": round(float(ev["mw_final"]) - 0.2, 2), "ol3": {"n_channels": len(meta["stations"])}}))
        turn["calls"] = [{"name": n, "args": a, "t_utc": turn["t_utc"], "cost_s": 0.0, "output": o}
                         for n, a, o in out] + turn["calls"]
    return log
