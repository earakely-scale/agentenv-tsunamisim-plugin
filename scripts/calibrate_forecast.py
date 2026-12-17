#!/usr/bin/env python3
"""Fit the forecast engine's calibration block on DEV events only (docs/forecast-v1.md section 4).

Rows. For every dev event the uncalibrated engine (``forecast.uncalibrated_params()``) runs at the event's FINAL
solution: the events.json epicentre, depth and mw_final, plus the mechanism of the last moment tensor in
comcat_versions.json. Each zone that truth.json marks observed and not censored gives one row
{event_id, zone_id, mw, observed_H2, observed_Z, predicted_median}. Censored zones are skipped (their H2 and Z are
lower bounds only). ``calibrate()`` fits ln max(H2, f) - ln max(pred, f) = b + s_zone + beta (Mw - 8) + e, with ridge-
shrunk site factors s_zone (zones with no dev rows keep 0, i.e. the global scale), and sets zh_log_ratio = mean
ln(Z / H2) for the 1 m and 3 m warnings (decision D1: 0.3 m on H2, 1 m and 3 m on Z).

DART rows. For every DART of a dev event with at least ``--dart-min-samples`` event-mode (1-min or 15-s) samples
in [ETA, ETA + ``--dart-window-h``] (engine ETA at the final source) that were released by the episode horizon
(origin + 24 h): observed_m = max |residual| there (the same de-tided residual the agent sees, dart.residual with the
tide fitted on pre-origin samples; spikes dropped), predicted_m = the uncalibrated deep-water amplitude. Only DARTs with predicted_m >= max(obs_floor_m,
dart_min_pred_m) are kept: the same rule forecast.dart_scale applies at run time, and it keeps the 0.05 m floor in
calibrate() from squashing rows to a zero log ratio. They set log_scale_source.

Checks (printed, never fitted on):
  * in-sample residual spread on dev;
  * leave-one-event-out (LOEO) on dev: refit without each event, score its zones;
  * eval: mean ln(observed H2 / calibrated median) per eval event at the final solution. This is a report only:
    the fit never sees eval or showcase events, and nothing here should be changed after reading it.

Usage:
  .venv/bin/python scripts/calibrate_forecast.py              # fit, print checks, write forecast_params.json
  .venv/bin/python scripts/calibrate_forecast.py --dry-run    # fit and print only
  .venv/bin/python scripts/calibrate_forecast.py --json out.json
Then refresh the manifest rows: .venv/bin/python scripts/build_travel_times.py --manifest-only
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import dart as DM
from tsunamisim_core import forecast as F

DATA = ROOT / "data" / "v1"
FIT_SPLIT = "dev"
HORIZON_S = 24 * 3600.0


def load_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def final_mechanism(edir: Path) -> dict:
    """Strike/dip/rake of the last moment tensor in comcat_versions.json (None if there is none)."""
    vers = load_json(edir / "comcat_versions.json", []) or []
    mts = [v for v in vers if v.get("strike") is not None and v.get("dip") is not None and v.get("rake") is not None]
    if not mts:
        return {"strike": None, "dip": None, "rake": None, "mt_source": None, "mt_release_utc": None}
    m = mts[-1]
    return {"strike": float(m["strike"]), "dip": float(m["dip"]), "rake": float(m["rake"]),
            "mt_source": m.get("source"), "mt_release_utc": m.get("release_utc")}


def final_source(ev: dict, edir: Path) -> dict:
    mech = final_mechanism(edir)
    return {"origin_utc": ev["origin_utc"], "lat": float(ev["lat"]), "lon": float(ev["lon"]),
            "depth_km": None if ev.get("depth_km") is None else float(ev["depth_km"]), "mag": float(ev["mw_final"]),
            "strike": mech["strike"], "dip": mech["dip"], "rake": mech["rake"], "_mt_source": mech["mt_source"]}


def zone_points(zones: list[dict]) -> list[dict]:
    return [{"id": z["zone_id"], "lat": float(z["lat"]), "lon": float(z["lon"]), "kind": "zone"} for z in zones]


def event_rows(ev: dict, zones: list[dict], p0: dict) -> tuple[list[dict], dict]:
    """Zone rows for one event (observed, not censored) and a count summary."""
    edir = DATA / "events" / ev["event_id"]
    truth = load_json(edir / "truth.json")
    if truth is None:
        return [], {"truth": False}
    src = final_source(ev, edir)
    src_eng = {k: v for k, v in src.items() if not k.startswith("_")}
    fc = F.forecast(src_eng, zone_points(zones), params=p0)
    rows, n_cens, n_unobs = [], 0, 0
    for zid, t in sorted(truth["zones"].items()):
        if not t.get("observed"):
            n_unobs += 1
            continue
        if t.get("censored"):
            n_cens += 1
            continue
        if t.get("H2") is None or zid not in fc:
            continue
        rows.append({"event_id": ev["event_id"], "zone_id": zid, "mw": float(ev["mw_final"]),
                     "observed_H2": float(t["H2"]), "observed_Z": None if t.get("Z") is None else float(t["Z"]),
                     "predicted_median": float(fc[zid]["median_m"])})
    return rows, {"truth": True, "n_rows": len(rows), "n_censored_skipped": n_cens, "n_unobserved": n_unobs,
                  "source": {k: src[k] for k in ("lat", "lon", "depth_km", "mag", "strike", "dip", "rake")},
                  "mt_source": src["_mt_source"]}


def event_dart_rows(ev: dict, p0: dict, window_h: float, min_samples: int) -> tuple[list[dict], list[dict]]:
    """DART rows for one event, and every DART considered with the reason it was kept or dropped."""
    eid = ev["event_id"]
    edir = DATA / "events" / eid
    src = {k: v for k, v in final_source(ev, edir).items() if not k.startswith("_")}
    origin = F._to_epoch(ev["origin_utc"])
    # same rule as forecast.dart_scale at run time, and never below the fit floor (else the log ratio is squashed)
    floor = max(float(p0["calibration"]["obs_floor_m"]), float(p0["uncertainty"].get("dart_min_pred_m") or 0.0))
    terms = F.source_terms(src, p0)
    field = F.travel_time_field(src["lat"], src["lon"], src["mag"], params=p0)
    rows, seen = [], []
    for fp in sorted((edir / "dart").glob("*.json")) if (edir / "dart").is_dir() else []:
        rec = DM.load(eid, fp.stem, DATA)
        st, lat, lon = str(rec["station"]), float(rec["lat"]), float(rec["lon"])
        tt = F.eta_at(field, lat, lon, params=p0)
        pred = float(F.deep_amplitude(src, lat, lon, p0, terms))
        info = {"event_id": eid, "station": st, "predicted_m": round(pred, 4)}
        if tt is None:
            seen.append(dict(info, kept=False, why="no ETA"))
            continue
        eta = origin + tt
        # visibility at the episode horizon (origin + 24 h): blocks retrieved later were never seen in real time
        r = DM.residual(rec, origin + HORIZON_S, origin=origin)
        sel = (r["t"] >= eta) & (r["t"] <= eta + window_h * 3600.0) & np.isfinite(r["residual"]) & ~r["spike"]
        n_event = int(np.sum(sel & (r["mode"] <= 1.0)))
        if n_event < min_samples:
            seen.append(dict(info, kept=False, why=f"{n_event} event-mode samples in window"))
            continue
        obs = float(np.max(np.abs(r["residual"][sel])))
        info["observed_m"] = round(obs, 4)
        if pred < floor:
            seen.append(dict(info, kept=False, why=f"predicted < {floor} m"))
            continue
        rows.append({"event_id": eid, "station": st, "observed_m": obs, "predicted_m": pred})
        seen.append(dict(info, kept=True, why=""))
    return rows, seen


def y_of(obs: float, pred: float, f: float) -> float:
    return math.log(max(obs, f)) - math.log(max(pred, f))


def calibrated_median(row: dict, p: dict) -> float:
    """The calibrated engine's H2 median for a row with no DART scaling (exactly what forecast() applies)."""
    cal = p["calibration"]
    mw_term = float(cal.get("mw_slope", 0.0) or 0.0) * (float(row["mw"]) - float(cal.get("mw_ref", 8.0)))
    a = float(row["predicted_median"]) * math.exp(float(cal["log_scale_source"]) + mw_term
                                                   + float(cal["log_scale_coast"])
                                                   + float((cal.get("site_log") or {}).get(row["zone_id"], 0.0)))
    return max(a, float(p["uncertainty"]["min_amp_m"]))


def p_exceed(med: float, sigma: float, theta: float) -> float:
    return F._p_exceed(med, sigma, theta)


def summarize(rows: list[dict], p: dict | None, f: float) -> dict:
    """Mean / sd / RMS of ln(obs / pred) per event and overall; with p=None the uncalibrated median is used.
    Also the probability check: expected vs observed exceedances of H2 >= 0.3 m and Z >= 1 m, and the mean log
    score of those two binary outcomes (higher is better)."""
    by: dict[str, list[float]] = {}
    exp03 = obs03 = exp1 = obs1 = 0.0
    ll = []
    for r in rows:
        med = r["predicted_median"] if p is None else calibrated_median(r, p)
        y = y_of(r["observed_H2"], med, f)
        by.setdefault(r["event_id"], []).append(y)
        if p is not None:
            sig = float(p["uncertainty"]["sigma_ln"])
            zh = math.exp(float(p["calibration"]["zh_log_ratio"]))
            p03, p1 = p_exceed(med, sig, 0.3), p_exceed(med * zh, sig, 1.0)
            o03 = float(r["observed_H2"] >= 0.3)
            o1 = float((r["observed_Z"] if r["observed_Z"] is not None else r["observed_H2"]) >= 1.0)
            exp03 += p03
            obs03 += o03
            exp1 += p1
            obs1 += o1
            eps = 1e-6
            ll.append(o03 * math.log(max(p03, eps)) + (1 - o03) * math.log(max(1 - p03, eps)))
            ll.append(o1 * math.log(max(p1, eps)) + (1 - o1) * math.log(max(1 - p1, eps)))
    allv = [v for vs in by.values() for v in vs]
    out = {"n": len(allv), "mean": float(np.mean(allv)) if allv else None,
           "sd": float(np.std(allv, ddof=1)) if len(allv) > 1 else None,
           "rms": float(np.sqrt(np.mean(np.square(allv)))) if allv else None,
           "per_event": {e: {"n": len(v), "mean": round(float(np.mean(v)), 3),
                             "sd": round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else None,
                             "rms": round(float(np.sqrt(np.mean(np.square(v)))), 3)} for e, v in sorted(by.items())}}
    if p is not None:
        out["exceed"] = {"H2>=0.3": {"expected": round(exp03, 2), "observed": int(obs03)},
                         "Z>=1": {"expected": round(exp1, 2), "observed": int(obs1)},
                         "mean_log_score": round(float(np.mean(ll)), 4) if ll else None}
    for k in ("mean", "sd", "rms"):
        if out[k] is not None:
            out[k] = round(out[k], 4)
    return out


def fit(rows: list[dict], dart_rows: list[dict] | None, p0: dict, use_mw: bool = True) -> dict:
    rr = rows if use_mw else [{k: v for k, v in r.items() if k != "mw"} for r in rows]
    p = F.calibrate(rr, dart_rows=dart_rows or None, params=p0, write=False)
    p["_resolved"] = True
    return p


def loeo(rows: list[dict], dart_rows: list[dict], p0: dict, use_mw: bool = True, use_dart: bool = True) -> dict:
    """Leave one dev event out: refit on the others, then score the held-out event's zones (no DART scaling)."""
    f = float(p0["calibration"]["obs_floor_m"])
    held_rows = []
    per = {}
    for e in sorted({r["event_id"] for r in rows}):
        train = [r for r in rows if r["event_id"] != e]
        dtrain = [d for d in dart_rows if d["event_id"] != e] if use_dart else None
        p = fit(train, dtrain, p0, use_mw)
        test = [r for r in rows if r["event_id"] == e]
        s = summarize(test, p, f)
        per[e] = {"n": s["n"], "mean": s["mean"], "sd": s["sd"], "rms": s["rms"],
                  "exceed": s["exceed"], "mw_slope": p["calibration"]["mw_slope"],
                  "global": p["calibration"]["fitted"]["global_log_scale"]}
        for r in test:
            held_rows.append((r, p))
    ys = [y_of(r["observed_H2"], calibrated_median(r, p), f) for r, p in held_rows]
    ll = []
    for r, p in held_rows:
        med = calibrated_median(r, p)
        sig = float(p["uncertainty"]["sigma_ln"])
        zh = math.exp(float(p["calibration"]["zh_log_ratio"]))
        for prob, o in ((p_exceed(med, sig, 0.3), r["observed_H2"] >= 0.3),
                        (p_exceed(med * zh, sig, 1.0),
                         (r["observed_Z"] if r["observed_Z"] is not None else r["observed_H2"]) >= 1.0)):
            ll.append(math.log(max(prob if o else 1 - prob, 1e-6)))
    return {"per_event": per, "n": len(ys), "mean": round(float(np.mean(ys)), 4),
            "rms": round(float(np.sqrt(np.mean(np.square(ys)))), 4),
            "mean_abs_event_mean": round(float(np.mean([abs(v["mean"]) for v in per.values()])), 4),
            "mean_log_score": round(float(np.mean(ll)), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="fit and print, do not write forecast_params.json")
    ap.add_argument("--no-dart", action="store_true", help="fit without DART rows")
    ap.add_argument("--no-mw", action="store_true", help="fit without the magnitude slope")
    ap.add_argument("--dart-window-h", type=float, default=None,
                    help="default: uncertainty.dart_window_h (the run-time DART window)")
    ap.add_argument("--dart-min-samples", type=int, default=30)
    ap.add_argument("--no-eval-check", action="store_true", help="skip the eval report")
    ap.add_argument("--json", help="also write the full summary as JSON to this path")
    a = ap.parse_args()

    events = json.loads((DATA / "events.json").read_text())
    zones = json.loads((DATA / "zones.json").read_text())
    p0 = F.uncalibrated_params(F.load_params())
    f = float(p0["calibration"]["obs_floor_m"])
    dart_window_h = a.dart_window_h if a.dart_window_h is not None else float(
        p0["uncertainty"].get("dart_window_h") or 2.0)

    dev = [e for e in events if e["split"] == FIT_SPLIT]
    rows, dart_rows, dart_seen, ev_info = [], [], [], {}
    for ev in dev:
        r, info = event_rows(ev, zones, p0)
        rows += r
        ev_info[ev["event_id"]] = info
        dr, seen = event_dart_rows(ev, p0, dart_window_h, a.dart_min_samples)
        dart_rows += dr
        dart_seen += seen
    assert all(r["event_id"] in {e["event_id"] for e in dev} for r in rows + dart_rows), "non-dev row in the fit"

    use_dart = not a.no_dart
    use_mw = not a.no_mw
    p = fit(rows, dart_rows if use_dart else None, p0, use_mw)
    cal = p["calibration"]

    out = {"fit_split": FIT_SPLIT, "events": ev_info, "n_rows": len(rows), "n_dart_rows": len(dart_rows),
           "dart_rows": [dict(d, observed_m=round(d["observed_m"], 4), predicted_m=round(d["predicted_m"], 4),
                              log_ratio=round(y_of(d["observed_m"], d["predicted_m"], f), 3)) for d in dart_rows],
           "dart_considered": dart_seen,
           "params": {k: cal[k] for k in ("log_scale_source", "log_scale_coast", "zh_log_ratio", "mw_slope",
                                          "mw_ref", "fitted")},
           "sigma_ln": p["uncertainty"]["sigma_ln"], "sigma_ln_dart": p["uncertainty"]["sigma_ln_dart"],
           "n_site": len(cal["site_log"]),
           "site_log_sorted": sorted(cal["site_log"].items(), key=lambda kv: kv[1]),
           "dev_uncalibrated": summarize(rows, None, f),
           "dev_in_sample": summarize(rows, p, f)}

    # model selection on dev only: LOEO for the shipped variant and the simpler ones
    variants = {"shipped": (use_mw, use_dart), "no_mw": (False, use_dart), "no_dart": (use_mw, False),
                "global_only": None}
    out["loeo"] = {}
    for name, v in variants.items():
        if v is None:
            p_g = copy.deepcopy(p0)
            p_g["calibration"]["ridge_lambda"] = 1e9  # site factors shrunk to ~0: global scale (+ slope) only
            p_g["_resolved"] = True
            out["loeo"][name] = loeo(rows, dart_rows, p_g, use_mw, use_dart)
        else:
            out["loeo"][name] = loeo(rows, dart_rows, p0, *v)
    # LOEO reference: the uncalibrated engine with sigma 0.9 on the same rows
    out["loeo"]["uncalibrated"] = {"rms": out["dev_uncalibrated"]["rms"], "mean": out["dev_uncalibrated"]["mean"]}

    if not a.no_eval_check:
        out["eval_check"] = {}
        for ev in events:
            if ev["split"] == FIT_SPLIT:
                continue
            r, info = event_rows(ev, zones, p0)
            if not r:
                continue
            un = summarize(r, None, f)
            ca = summarize(r, p, f)
            out["eval_check"][ev["event_id"]] = {
                "split": ev["split"], "mw": ev["mw_final"], "n": ca["n"], "n_censored_skipped": info["n_censored_skipped"],
                "uncal_mean": un["mean"], "uncal_sd": un["sd"], "cal_mean": ca["mean"], "cal_sd": ca["sd"],
                "cal_rms": ca["rms"], "exceed": ca["exceed"]}

    # human-readable digest
    print(f"dev rows: {len(rows)} zone rows from {len(dev)} events, {len(dart_rows)} DART rows "
          f"({sum(i.get('n_censored_skipped', 0) for i in ev_info.values())} censored zones skipped)")
    for e, i in ev_info.items():
        print(f"  {e:32} n={i['n_rows']:3}  censored skipped={i['n_censored_skipped']}  "
              f"mt={i['source']['strike']}/{i['source']['dip']}/{i['source']['rake']} ({i['mt_source']})")
    print("DART rows:")
    for d in out["dart_rows"]:
        print(f"  {d['event_id']:32} {d['station']:6} obs={d['observed_m']:.3f} pred={d['predicted_m']:.3f} "
              f"ln={d['log_ratio']:+.2f}")
    print("fitted:", json.dumps(out["params"]), "sigma_ln", out["sigma_ln"], "sigma_ln_dart", out["sigma_ln_dart"])
    print("site factors (ln):", out["n_site"], "zones; lowest", out["site_log_sorted"][:5], "highest",
          out["site_log_sorted"][-5:])
    for k in ("dev_uncalibrated", "dev_in_sample"):
        s = out[k]
        print(f"{k}: n={s['n']} mean={s['mean']} sd={s['sd']} rms={s['rms']} {s.get('exceed', '')}")
        for e, v in s["per_event"].items():
            print(f"    {e:32} {v}")
    for name, s in out["loeo"].items():
        print(f"LOEO {name}: rms={s.get('rms')} mean={s.get('mean')} |event mean|={s.get('mean_abs_event_mean')} "
              f"log score={s.get('mean_log_score')}")
        for e, v in (s.get("per_event") or {}).items():
            print(f"    {e:32} n={v['n']} mean={v['mean']} sd={v['sd']} rms={v['rms']} mw_slope={v['mw_slope']} "
                  f"exceed={v['exceed']}")
    if "eval_check" in out:
        print("eval/showcase check (report only, not fitted on):")
        for e, v in out["eval_check"].items():
            print(f"    {e:34} {v['split']:8} Mw {v['mw']}: n={v['n']} uncal mean={v['uncal_mean']} sd={v['uncal_sd']}"
                  f" -> cal mean={v['cal_mean']} sd={v['cal_sd']} rms={v['cal_rms']} exceed={v['exceed']}")

    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=str) + "\n")
    if not a.dry_run:
        p.pop("_resolved", None)
        cal["fitted"].update({
            "script": "scripts/calibrate_forecast.py",
            "split": FIT_SPLIT,
            "source_basis": "events.json final epicentre/depth/mw_final + last comcat_versions.json moment tensor",
            "n_censored_skipped": sum(i.get("n_censored_skipped", 0) for i in ev_info.values()),
            "dart_window_h": dart_window_h if use_dart else None,
            "dart_min_samples": a.dart_min_samples if use_dart else None,
            "loeo_rms": out["loeo"]["shipped"]["rms"],
            "dev_rms_uncalibrated": out["dev_uncalibrated"]["rms"],
        })
        # p is calibrate()'s own output (write=False) plus the provenance above; written the way calibrate() writes
        dest = F.params_path()
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_text(json.dumps(p, indent=1, sort_keys=True) + "\n")
        tmp.replace(dest)
        print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
