"""Build the SYNTHETIC test fixture under tests/fixtures/data/v1 (a made-up event; no real data).

Event 2099-01-01-synthetic: 3 zones (ZA reaches the 1 m warning, ZB only the 0.3 m advisory, ZC has no gauge data and
is unobserved), 2 gauges, 1 DART, ComCat versions (one withheld by flag, one from source "pt"), 2 bulletins, an
operator file, truth and travel times. Truth is computed here directly from the synthetic residual (it does not use
tsunamisim_core.truth). Run: .venv/bin/python tests/fixtures/make_fixture.py"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "data" / "v1"
EID = "2099-01-01-synthetic"
ORIGIN = datetime(2099, 1, 1, tzinfo=UTC).timestamp()
M = 60.0


def iso(t: float) -> str:
    return datetime.fromtimestamp(round(t), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def tide(t):
    x = (t - ORIGIN) / 3600.0
    return 0.4 * np.cos(2 * np.pi * x / 12.4206012 + 0.3) + 0.15 * np.cos(2 * np.pi * x / 23.93447213 + 1.1)


def wave(t, t_a, amp, period_min=20.0, tau_h=2.5):
    dt = t - t_a
    w = amp * np.exp(-np.clip(dt, 0, None) / (tau_h * 3600.0)) * np.sin(2 * np.pi * dt / (period_min * M))
    return np.where(dt >= 0, w, 0.0)


GAUGES = {
    "coops:9000001": {"name": "Synthetic A", "lat": 19.7, "lon": -155.1, "source": "coops", "eta": 120, "amp": 1.6,
                      "latency": 300, "nc": False, "licence": "synthetic"},
    "ioc:synb": {"name": "Synthetic B", "lat": -14.3, "lon": -170.7, "source": "ioc", "eta": 240, "amp": 0.5,
                 "latency": 360, "nc": True, "licence": "synthetic"},
}


def truth_zone(gid, g, t, r):
    eta = ORIGIN + g["eta"] * M
    onset = max(ORIGIN, eta - 30 * M)
    win = (t >= onset) & (t <= onset + 12 * 3600)
    tw, rw = t[win], r[win]
    ext = [i for i in range(1, rw.size - 1) if (rw[i] - rw[i - 1]) * (rw[i + 1] - rw[i]) < 0]
    swings = [(tw[ext[j + 1]], abs(rw[ext[j + 1]] - rw[ext[j]]) / 2) for j in range(len(ext) - 1)]
    h2 = max(s for _, s in swings)
    z = float(rw.max())
    tz = tw[np.nonzero(np.abs(rw) >= 0.1)[0][0]]
    tend = {}
    last = [tt for tt, s in swings if s >= 0.3]
    tend["0.3"] = iso(max(last) + 60 * M) if last else None
    for th, key in ((1.0, "1"), (3.0, "3")):
        hit = tw[rw >= th]
        tend[key] = iso(hit.max() + 60 * M) if hit.size else None
    return {"observed": True, "gauge": gid, "H2": round(h2, 3), "Z": round(z, 3), "T_z": iso(tz), "T_end": tend,
            "completeness": 1.0, "censored": False, "detide": "synthetic"}


def main():
    ev = ROOT / "events" / EID
    (ev / "gauges").mkdir(parents=True, exist_ok=True)
    (ev / "dart").mkdir(parents=True, exist_ok=True)
    w = lambda p, o: p.write_text(json.dumps(o, indent=1) + "\n")
    w(ROOT / "events.json", [{"event_id": EID, "name": "SYNTHETIC test event", "comcat_id": "synthetic0001",
                              "origin_utc": iso(ORIGIN), "lat": 10.0, "lon": -160.0, "depth_km": 20.0,
                              "mw_final": 8.5, "split": "dev", "place": "SYNTHETIC: made up for tests"}])
    w(ROOT / "zones.json", [
        {"zone_id": "ZA", "name": "Synthetic zone A", "region": "hawaii", "country": "USA-HAWAII", "lat": 19.7,
         "lon": -155.1, "gauges": ["coops:9000001"], "E1": 1000, "E2": 8000, "E3": 16000,
         "M_de": [0.01, 2.0, 40.0], "A_de_per_hour": [0.003, 0.1, 0.15],
         "ptwc_coast": "SYNTH A"},
        {"zone_id": "ZB", "name": "Synthetic zone B", "region": "intl", "country": "SYNTHLAND", "lat": -14.3,
         "lon": -170.7, "gauges": ["ioc:synb"], "E1": 500, "E2": 4000, "E3": 8000,
         "M_de": [0.005, 1.0, 20.0], "A_de_per_hour": [0.002, 0.05, 0.08],
         "ptwc_coast": "SYNTH B"},
        {"zone_id": "ZC", "name": "Synthetic zone C", "region": "intl", "country": "SYNTHLAND", "lat": 13.4,
         "lon": 144.7, "gauges": ["ioc:sync"], "E1": 2000, "E2": 12000, "E3": 24000,
         "M_de": [0.02, 3.0, 60.0], "A_de_per_hour": [0.006, 0.2, 0.3],
         "ptwc_coast": "SYNTH C"}])
    w(ROOT / "gauges_extra.json", [{"gauge_id": "coops:9000009", "name": "Synthetic NTWC-area gauge", "lat": 55.0,
                                    "lon": -160.0}])
    sol = lambda dt, src, prod, mag, mt, sdr=(None, None, None), **kw: {
        "release_utc": iso(ORIGIN + dt * M), "source": src, "product": prod, "origin_utc": iso(ORIGIN),
        "lat": 10.1, "lon": -160.2, "depth_km": 25.0, "mag": mag, "mag_type": mt, "strike": sdr[0], "dip": sdr[1],
        "rake": sdr[2], **kw}
    w(ev / "comcat_versions.json", [
        sol(2, "us", "origin", 7.9, "mi"),
        sol(5, "pt", "origin", 8.2, "mwp"),
        sol(20, "us", "moment-tensor", 8.5, "Mww", (200.0, 15.0, 90.0)),
        sol(40, "us", "origin", 8.6, "mww", withheld=True)])
    w(ev / "bulletins.json", [
        {"issued_utc": iso(ORIGIN + 10 * M), "center": "NTWC", "pil": "WEPA41", "headline": "SYNTHETIC statement 1",
         "text": "SYNTHETIC TEST BULLETIN 1. " * 10},
        {"issued_utc": iso(ORIGIN + 50 * M), "center": "JMA", "pil": "JMA01", "headline": "SYNTHETIC statement 2",
         "text": "SYNTHETIC TEST BULLETIN 2."}])
    w(ev / "operator.json", {"products": [
        {"issued_utc": iso(ORIGIN + 8 * M), "pil": "SYN01", "kind": "hawaii", "levels": {"ZA": 2, "ZB": 1, "ZC": 1},
         "headline": "SYNTHETIC operator warning"},
        {"issued_utc": iso(ORIGIN + 6 * 3600), "pil": "SYN02", "kind": "hawaii", "levels": {"ZA": 0, "ZB": 0, "ZC": 0},
         "headline": "SYNTHETIC operator cancellation"}]})
    t = ORIGIN - 24 * 3600 + M * np.arange(48 * 60 + 1)
    truth = {"truth_version": "synthetic", "zones": {"ZC": {"observed": False, "gauge": "ioc:sync"}}}
    for zid, (gid, g) in zip(("ZA", "ZB"), GAUGES.items()):
        r = wave(t, ORIGIN + g["eta"] * M, g["amp"])
        raw = tide(t) + 1.0 + r
        raw[100] = np.nan
        tide_agent = tide(t) + 0.02
        w(ev / "gauges" / (gid.replace(":", "_") + ".json"), {
            "gauge_id": gid, "name": g["name"], "lat": g["lat"], "lon": g["lon"], "source": g["source"],
            "sensor": "synthetic", "t0_utc": iso(t[0]), "dt_s": 60,
            "raw": [None if not math.isfinite(x) else round(float(x), 4) for x in raw],
            "tide_agent": [round(float(x), 4) for x in tide_agent], "latency_s": g["latency"],
            "licence": g["licence"], "nc": g["nc"]})
        truth["zones"][zid] = truth_zone(gid, g, t, r)
    w(ev / "truth.json", truth)
    w(ev / "travel_times.json", {
        "zones": {"ZA": iso(ORIGIN + 120 * M), "ZB": iso(ORIGIN + 240 * M), "ZC": iso(ORIGIN + 300 * M)},
        "gauges": {"coops:9000001": iso(ORIGIN + 120 * M), "ioc:synb": iso(ORIGIN + 240 * M)},
        "darts": {"99001": iso(ORIGIN + 35 * M)}})
    # DART: 3 days of 15-min samples released in 6-h batches, then event mode from origin + 30 min.
    samples = []
    trig = ORIGIN + 30 * M
    for k in range(-3 * 96, 24 * 4):
        ts = ORIGIN + k * 900.0
        if ts >= trig:
            break
        rel = (math.floor(ts / 21600.0) + 1) * 21600.0 + 180.0
        h = 5000.0 + 0.5 * math.cos(2 * math.pi * (ts - ORIGIN) / 3600.0 / 12.4206012)
        samples.append([iso(ts), round(h, 4), 15.0, iso(rel)])
    ts = trig
    while ts < ORIGIN + 4 * 3600:
        mode = 0.25 if ts < trig + 300 else 1.0
        h = 5000.0 + 0.5 * math.cos(2 * math.pi * (ts - ORIGIN) / 3600.0 / 12.4206012)
        h += float(wave(np.array([ts]), ORIGIN + 35 * M, 0.05, 15.0, 1.0)[0])
        samples.append([iso(ts), round(h, 4), mode, iso(ts + 180.0)])
        ts += 15.0 if mode == 0.25 else 60.0
    w(ev / "dart" / "99001.json", {"station": "99001", "lat": 15.0, "lon": -158.0, "samples": samples,
                                    "latency_s": 180, "trigger_utc": iso(trig), "origin_utc": iso(ORIGIN)})


if __name__ == "__main__":
    main()
