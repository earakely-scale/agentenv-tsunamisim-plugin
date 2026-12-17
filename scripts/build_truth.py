#!/usr/bin/env python3
"""Build per-event truth from the gauge files (contract section 4, `tsunamisim_core.truth`).

    python scripts/build_truth.py                       # provisional ETA -> data/v1/events/<id>/truth_prelim.json
    python scripts/build_truth.py --eta-json auto       # engine ETAs from data/v1/events/<id>/travel_times.json
    python scripts/build_truth.py --eta-json path/{event_id}/travel_times.json --events 2025-07-29-kamchatka

Without --eta-json the ETA is provisional: origin + great-circle distance / 200 m/s. With --eta-json the zone ETAs
come from the forecast engine's travel_times.json ({"zones": {zone_id: eta}, "gauges": {gauge_id: eta}}) and the
output is truth.json.

Truth tide: CO-OPS gauges use CO-OPS's official prediction (the gauge file's tide_agent). IOC gauges use a robust
harmonic fit (|resid| > 3 sigma iteratively down-weighted) on the whole downloaded window in raw/sealevel/ (truth
may use post-event data). The fitted constituents are stored in the output under "tide_models" so the truth can be
recomputed from the repository alone (when raw/ is absent the stored models are reused).

Tide QC (truth v1b-2): a working gauge records the tide. The script first fits the truth tide of every gauge record on
every event (also with --events, so the result does not depend on the subset), then rejects an observed record whose
fitted tide amplitude (TideModel.amplitude_rms) is below QC_TIDE_FRAC of the same gauge's median over the events.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tsunamisim_core import tides, truth
from tsunamisim_core.tides import TideModel

DATA = ROOT / "data" / "v1"
TRUTH_FIT_RAYLEIGH = 0.45
QC_OFFSET_M = 0.35  # reject a gauge whose 2-h running-median residual leaves zero by > 0.35 m (see truth.py)
QC_MAX_FLAGS = 16  # reject a record with more than 16 despiked samples in its 12-h window (see truth.py)
GAP_TOL_S = 360.0   # missing runs up to 6 min count as covered for the 90 % completeness rule
QC_FROZEN_TOL_M = 0.01   # frozen-gauge censor (Q7a): raw within 1 cm for >= 2 h to the window's end (truth.py)
CONTROL_OFFSET_S = 13 * 3600.0   # control window for the pre-event QC check
CONTROL_FRAC = 0.5
# Tide QC: reject an observed record whose fitted truth tide is smaller than half the same gauge's median tide over
# every event with a fitted record (at least 5). The 817 observed records with a fitted tide lie within 0.75 to 1.29 x
# their gauge's median; the stuck or drifting sensors it rejects read 0.00 to 0.38 x (docs/data-sealevel.md, QC).
QC_TIDE_FRAC = 0.5
QC_TIDE_MIN_EVENTS = 5
PROVISIONAL_SPEED = 200.0


def parse_utc(s: str) -> float:
    import datetime as dt

    return dt.datetime.strptime(s.replace("Z", ""), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.UTC).timestamp()


def load_gauge(event_id: str, gauge_id: str) -> dict | None:
    p = DATA / "events" / event_id / "gauges" / (gauge_id.replace(":", "_") + ".json")
    if not p.exists():
        return None
    g = json.loads(p.read_text())
    g["raw"] = np.array([np.nan if v is None else v for v in g["raw"]], dtype=float)
    g["tide_agent"] = np.array([np.nan if v is None else v for v in g["tide_agent"]], dtype=float)
    g["t0"] = parse_utc(g["t0_utc"])
    g["grid"] = g["t0"] + g["dt_s"] * np.arange(g["raw"].size)
    return g


def truth_tide(event: dict, g: dict, stored: dict | None):
    """Return (tide array on the gauge grid, detide label, model dict or None)."""
    if g["source"] == "coops" and np.isfinite(g["tide_agent"]).mean() > 0.9:
        return g["tide_agent"], "coops-prediction", None
    model = None
    raw_dir = ROOT / "raw" / "sealevel" / event["event_id"]
    if raw_dir.exists():
        import fetch_sealevel as fs

        if g["source"] == "ioc":
            sensors = fs.ioc_raw(event, g["gauge_id"].split(":", 1)[1])
            ts, vs = sensors.get(g["sensor"], (np.array([]), np.array([])))
        else:
            _dt, _s, ts, vs, _pt, _pv = fs.coops_series(event, g["gauge_id"].split(":", 1)[1])
        if ts.size:
            tf, vf = fs._despike_for_fit(ts, vs)
            model = tides.fit(tf, vf, robust=True, rayleigh=TRUTH_FIT_RAYLEIGH, clip_sigma=3.0)
    if model is None and stored:
        model = tides.TideModel.from_dict(stored)
    if model is None:
        return np.full(g["raw"].shape, np.nan), None, None
    return model.predict(g["grid"]), "harmonic-fit-robust-whole-window", model.to_dict()


def load_etas(spec: str | None, event_id: str) -> dict | None:
    if not spec:
        return None
    path = DATA / "events" / event_id / "travel_times.json" if spec == "auto" else Path(spec.format(event_id=event_id))
    if not path.exists():
        return None
    return json.loads(path.read_text())


def stored_models(event_id: str, eta_spec: str | None) -> dict:
    """The tide models of the previous build (used only when raw/ is absent)."""
    for name in ("truth.json" if eta_spec else "truth_prelim.json", "truth_prelim.json"):
        p = DATA / "events" / event_id / name
        if p.exists():
            return json.loads(p.read_text()).get("tide_models", {})
    return {}


def fit_all_tides(events: list[dict], gauge_ids: list[str], eta_spec: str | None) -> dict:
    """Pass 1: event_id -> gauge_id -> (tide, detide label, model dict or None) for every gauge record."""
    out = {}
    for e in events:
        prev = stored_models(e["event_id"], eta_spec)
        out[e["event_id"]] = {}
        for gid in gauge_ids:
            g = load_gauge(e["event_id"], gid)
            if g is not None:
                out[e["event_id"]][gid] = truth_tide(e, g, prev.get(gid))
    return out


def tide_scales(fits: dict) -> dict:
    """gauge_id -> (median tide amplitude over the events with a fitted record, number of those events), for gauges
    with at least QC_TIDE_MIN_EVENTS fitted records (the tide QC's reference)."""
    amps: dict[str, list[float]] = {}
    for per_gauge in fits.values():
        for gid, (_tide, _label, model) in per_gauge.items():
            if model:
                amps.setdefault(gid, []).append(TideModel.from_dict(model).amplitude_rms)
    return {gid: (float(np.median(a)), len(a)) for gid, a in amps.items() if len(a) >= QC_TIDE_MIN_EVENTS}


def process_event(event: dict, zones: list[dict], extras: list[dict], eta_spec: str | None, fits: dict,
                  scales: dict) -> dict | None:
    eid = event["event_id"]
    origin = parse_utc(event["origin_utc"])
    tt = load_etas(eta_spec, eid)
    if eta_spec and tt is None:
        print(f"{eid}: no travel_times.json, skipped", flush=True)
        return None
    out_name = "truth.json" if eta_spec else "truth_prelim.json"
    res = {"truth_version": truth.TRUTH_VERSION, "event_id": eid,
           "eta_source": f"travel_times.json ({eta_spec})" if eta_spec else
           f"provisional: origin + great-circle distance / {PROVISIONAL_SPEED:g} m/s",
           "zones": {}, "extra_gauges": {}, "despike_log": {}, "tide_models": {}}

    def one(key: str, gauge_id: str, lat: float, lon: float, eta_override: str | None):
        g = load_gauge(eid, gauge_id)
        if eta_override:
            eta = parse_utc(eta_override)
        else:
            eta = truth.provisional_eta(origin, event["lat"], event["lon"], lat, lon, PROVISIONAL_SPEED)
        if g is None:
            return {"observed": False, "gauge": gauge_id, "H2": None, "Z": None, "T_z": None,
                    "T_end": {"0.3": None, "1": None, "3": None}, "completeness": 0.0, "censored": False,
                    "detide": None, "eta": truth._iso(eta), "reason": "no gauge data for this event"}
        tide, label, model = fits[eid][gauge_id]
        if label is None:
            return {"observed": False, "gauge": gauge_id, "H2": None, "Z": None, "T_z": None,
                    "T_end": {"0.3": None, "1": None, "3": None}, "completeness": 0.0, "censored": False,
                    "detide": None, "eta": truth._iso(eta), "reason": "no tide available"}
        rec = truth.zone_truth(g["t0"], g["dt_s"], g["raw"], tide, origin, eta, gauge=gauge_id, detide=label,
                               qc_offset_m=QC_OFFSET_M, qc_max_flags=QC_MAX_FLAGS,
                               gap_tol_s=GAP_TOL_S, qc_frozen_tol_m=QC_FROZEN_TOL_M)
        log = rec.pop("_despike_log")
        if log:
            res["despike_log"][gauge_id] = log
        # QC (tide check): a working gauge records the tide. A record whose fitted tide is under half the same gauge's
        # median over the events comes from a stuck or dead sensor: a flat line with small steps (El Salvador Acajutla
        # 2014, 2020) or a slow drift (Acajutla 2012) that the truth processing would read as a small wave. Rejected,
        # not censored: nothing in the record is a sea level.
        if model and gauge_id in scales:
            amp = TideModel.from_dict(model).amplitude_rms
            ref, n_ev = scales[gauge_id]
            rec["qc_tide_ratio"] = round(amp / ref, 3)
            if rec.get("observed") and amp < QC_TIDE_FRAC * ref:
                rec.update({"observed": False, "censored": False,
                            "qc_reject": f"gauge does not record the tide: fitted tide amplitude {amp:.3f} m < "
                                         f"{QC_TIDE_FRAC:g} x this gauge's median {ref:.3f} m over {n_ev} events"})
        # QC (control window): a reading of 0.3 m or more must stand out from the same gauge's behaviour before the
        # earthquake. Re-run the identical truth processing on a pre-event window (origin - 13 h); if that "event"
        # reaches half the reading, the reading is instrument behaviour, not a tsunami (e.g. Kermadec 2021 Valparaiso,
        # a +0.75 m box that also appears 5.6 h before the quake). Rejected, not censored.
        if rec.get("observed") and (rec.get("H2") or 0) >= 0.3 and g["t0"] <= origin - 16 * 3600:
            o2 = origin - CONTROL_OFFSET_S
            ctl = truth.zone_truth(g["t0"], g["dt_s"], g["raw"], tide, o2, o2, gauge=gauge_id, detide=label,
                                   qc_offset_m=QC_OFFSET_M, qc_max_flags=QC_MAX_FLAGS, gap_tol_s=GAP_TOL_S,
                                   qc_frozen_tol_m=QC_FROZEN_TOL_M)
            ctl.pop("_despike_log", None)
            rec["qc_control_H2"] = ctl.get("H2")
            if ctl.get("observed") and (ctl.get("H2") or 0) >= CONTROL_FRAC * rec["H2"]:
                rec.update({"observed": False, "censored": False,
                            "qc_reject": f"pre-event control window H2 {ctl['H2']:.3f} m >= {CONTROL_FRAC:g} x "
                                         f"event H2 {rec['H2']:.3f} m"})
        if model:
            res["tide_models"][gauge_id] = model
        rec["dt_s"] = g["dt_s"]
        # QC: robust spread of the de-tided residual over the 24 h before the origin (noise floor of this gauge)
        pre = (g["grid"] >= origin - 86400) & (g["grid"] < origin)
        rp = (g["raw"] - tide)[pre]
        rp = rp[np.isfinite(rp)]
        rec["qc_pre_sigma"] = round(float(1.4826 * np.median(np.abs(rp - np.median(rp)))), 3) if rp.size > 60 else None
        # QC: sample-to-sample (high-frequency) noise, robust sigma of first differences / sqrt(2), pre-origin 24 h
        d = np.diff((g["raw"] - tide)[pre])
        d = d[np.isfinite(d)]
        rec["qc_hf_sigma"] = round(float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)), 3) \
            if d.size > 60 else None
        # Noise band (Q7b): a threshold whose reading lies within 3 x qc_hf_sigma of it is not scored (truth.py,
        # scoring.truth_arrays).
        rec["noise_band_m"] = None if rec["qc_hf_sigma"] is None else \
            round(truth.NOISE_BAND_K * rec["qc_hf_sigma"], 3)
        rec["threshold_scored"] = truth.threshold_scored(rec.get("H2"), rec.get("Z"), rec["qc_hf_sigma"])
        return rec

    zeta = (tt or {}).get("zones", {})
    geta = (tt or {}).get("gauges", {})
    for z in zones:
        gid = z["gauges"][0]
        res["zones"][z["zone_id"]] = one(z["zone_id"], gid, z["lat"], z["lon"], zeta.get(z["zone_id"]) or
                                         geta.get(gid))
    for x in extras:
        res["extra_gauges"][x["gauge_id"]] = one(x["gauge_id"], x["gauge_id"], x["lat"], x["lon"],
                                                 geta.get(x["gauge_id"]))
    path = DATA / "events" / eid / out_name
    path.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    zs = res["zones"]
    with_data = sum(1 for v in zs.values() if v.get("completeness", 0) > 0)
    obs = [k for k, v in zs.items() if v["observed"]]
    best = max(obs, key=lambda k: zs[k]["H2"], default=None)
    print(f"{eid}: zones_with_data={with_data} observed={len(obs)} max_H2="
          f"{zs[best]['H2'] if best else None} ({best}) despiked={sum(len(v) for v in res['despike_log'].values())}",
          flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eta-json", default=None, help="'auto' or a path (may contain {event_id}) to travel_times.json")
    ap.add_argument("--events", default="", help="comma-separated event ids (default: all)")
    args = ap.parse_args()
    all_events = json.loads((DATA / "events.json").read_text())
    events = all_events
    if args.events:
        events = [e for e in events if e["event_id"] in args.events.split(",")]
    zones = json.loads((DATA / "zones.json").read_text())
    extras = json.loads((DATA / "gauges_extra.json").read_text())
    gauge_ids = sorted({z["gauges"][0] for z in zones} | {x["gauge_id"] for x in extras})
    fits = fit_all_tides(all_events, gauge_ids, args.eta_json)
    scales = tide_scales(fits)
    for e in events:
        if not (DATA / "events" / e["event_id"] / "gauges").exists():
            print(f"{e['event_id']}: no gauge files", flush=True)
            continue
        process_event(e, zones, extras, args.eta_json, fits, scales)
    try:
        import fetch_sealevel as fs

        fs.write_manifest()
    except Exception as exc:  # noqa: BLE001
        print(f"manifest not rewritten: {exc}")


if __name__ == "__main__":
    main()
