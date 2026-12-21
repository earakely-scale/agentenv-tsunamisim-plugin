"""Count the eval-awareness cues a season's agent-visible files carry (the red-team findings of 2026-12-21).

Reads only agent-visible files of a data root (``<root>/events/<episode>/``: comcat_versions.json, gauges/, dart/),
never manifests, oracle tables or truth. Pure Python (json, math), so it runs anywhere the root is.

    python scripts/v2_cue_counts.py --root runs/v2/seasons/<season>/root [--every 10] [--limit 200] [--out x.json]

Cues counted (each with its denominator):

* ComCat: negative and shallow (< 5 km) depths by product; episodes with no origin product, and with a first 'us'
  release that has no origin; mww origins released more than 60 s before the first moment tensor (real 2017+
  ComCat: 58 of 131 events); moment tensors whose origin time is within 10 s of the first 'us' origin's (real large
  events: +13 to +121 s); finite faults with a date-only origin time; 'at' rows outside Alaska with more than one
  decimal in lat/lon or a non-whole depth.
* Gauges: the share of samples on a 1-cm quantum, before and after the origin, at gauges whose record before the
  origin is all on it.
* DARTs: event-mode bursts (runs of 15-s samples) as triggers; triggers on a flat record (the event-mode samples
  from 5 min before to 15 min after the trigger stay within 3 cm of a straight line); triggers on whole-minute
  offsets from the file's origin time, and the phase histogram modulo 15 min; triggers more than 6 h after the
  origin, per DART-day; event-mode durations (trigger to the last event-mode sample of its run).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path


def epoch(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


def n_dec(x: float) -> int:
    s = repr(float(x))
    if "e" in s or "E" in s:
        return 6
    return 0 if s.endswith(".0") else len(s.split(".")[1])


def alaska(lat: float, lon: float) -> bool:
    return lat > 50.0 and (lon > 165.0 or lon < -129.0)


def quantile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    return ys[min(len(ys) - 1, max(0, round(q * (len(ys) - 1))))]


# ---------------------------------------------------------------------------------------------- ComCat

def comcat_cues(rows: list[dict], acc: dict) -> None:
    acc["episodes"] += 1
    vis = [r for r in rows if not r.get("withheld") and r.get("source") != "pt"]
    for r in vis:
        d = r.get("depth_km")
        prod = r.get("product")
        acc["rows"][prod] = acc["rows"].get(prod, 0) + 1
        if d is not None:
            if d < 0:
                acc["depth_negative"][prod] = acc["depth_negative"].get(prod, 0) + 1
            if d < 5:
                acc["depth_below_5km"][prod] = acc["depth_below_5km"].get(prod, 0) + 1
    if not any(r.get("product") == "origin" for r in vis):
        acc["no_origin_product"] += 1
    us = sorted((r for r in vis if r.get("source") == "us"), key=lambda r: r["release_utc"])
    if us:
        first_t = us[0]["release_utc"]
        if not any(r.get("product") == "origin" for r in us if r["release_utc"] == first_t):
            acc["first_us_release_without_origin"] += 1
        mts = [r for r in us if r.get("product") == "moment-tensor"]
        mww_o = [r for r in us if r.get("product") == "origin" and str(r.get("mag_type", "")).lower() == "mww"]
        if mts and mww_o and epoch(mww_o[0]["release_utc"]) < epoch(mts[0]["release_utc"]) - 60.0:
            acc["mww_origin_before_mt"] += 1
        if mts:
            acc["episodes_with_mt"] += 1
        ous = [r for r in us if r.get("product") == "origin"]
        if ous and ous[0].get("origin_utc"):
            t_h = epoch(ous[0]["origin_utc"])
            for r in mts:
                if not r.get("origin_utc"):
                    continue
                acc["mt_rows"] += 1
                lag = epoch(r["origin_utc"]) - t_h
                acc["mt_lags_s"].append(lag)
                if abs(lag) <= 10.0:
                    acc["mt_lag_within_10s"] += 1
    for r in vis:
        if r.get("product") == "finite-fault":
            acc["ff_rows"] += 1
            if str(r.get("origin_utc", "")).endswith("T00:00:00Z"):
                acc["ff_origin_date_only"] += 1
            if r.get("mag") is not None:
                k = n_dec(r["mag"])
                acc["ff_mag_decimals"][str(k)] = acc["ff_mag_decimals"].get(str(k), 0) + 1
            if r.get("depth_km") is not None:
                k = n_dec(r["depth_km"])
                acc["ff_depth_decimals"][str(k)] = acc["ff_depth_decimals"].get(str(k), 0) + 1
        if r.get("source") == "at" and r.get("lat") is not None:
            if alaska(r["lat"], r["lon"]):
                continue
            acc["at_rows_outside_alaska"] += 1
            if max(n_dec(r["lat"]), n_dec(r["lon"])) > 1:
                acc["at_latlon_over_1_decimal"] += 1
            if r.get("depth_km") is not None and float(r["depth_km"]) != round(float(r["depth_km"])):
                acc["at_depth_not_whole_km"] += 1


# ---------------------------------------------------------------------------------------------- gauges

def gauge_cues(g: dict, origin: float, acc: dict) -> None:
    t0, dt = epoch(g["t0_utc"]), float(g["dt_s"])
    raw = g["raw"]
    pre = [v for k, v in enumerate(raw) if v is not None and t0 + k * dt < origin]
    post = [v for k, v in enumerate(raw) if v is not None and origin <= t0 + k * dt < origin + 86400.0]
    if len(pre) < 60 or not post:
        return

    def on_cm(v: float) -> bool:
        return abs(v * 100.0 - round(v * 100.0)) < 1e-6

    acc["gauges"] += 1
    acc["dt_s"][str(int(dt))] = acc["dt_s"].get(str(int(dt)), 0) + 1
    if all(on_cm(v) for v in pre):
        acc["cm_gauges"] += 1
        acc["cm_pre_samples"] += len(pre)
        acc["cm_post_samples"] += len(post)
        acc["cm_post_on_quantum"] += sum(on_cm(v) for v in post)


# ---------------------------------------------------------------------------------------------- DARTs

def bursts(samples: list) -> list[int]:
    """Indices of the first sample of each run of 15-s samples (a trigger)."""
    out, prev = [], None
    for i, s in enumerate(samples):
        if s[2] == 0.25:
            t = epoch(s[0])
            if prev is None or t - prev > 15.0 + 1e-6:
                out.append(i)
            prev = t
        elif s[2] == 1.0:
            pass
    return out


def flat(samples: list, t_trig: float) -> bool | None:
    pts = [(epoch(s[0]) - t_trig, s[1]) for s in samples
           if s[2] < 15.0 and s[1] is not None and -300.0 <= epoch(s[0]) - t_trig <= 900.0]
    if len(pts) < 8:
        return None
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx > 0 else 0.0
    return max(abs(p[1] - (my + b * (p[0] - mx))) for p in pts) < 0.03


def durations(samples: list, t_trig: float) -> float:
    """Hours from the trigger to the last event-mode sample of the run it starts (gaps under 1 h)."""
    ts = sorted(epoch(s[0]) for s in samples if s[2] < 15.0 and epoch(s[0]) >= t_trig)
    last = t_trig
    for t in ts:
        if t - last > 3600.0:
            break
        last = t
    return (last - t_trig) / 3600.0


MW_BINS = ((0.0, 7.8), (7.8, 8.2), (8.2, 8.6), (8.6, 10.0))


def mw_bin(mw: float | None) -> str:
    for a, b in MW_BINS:
        if mw is not None and a <= mw < b:
            return f"{a:g}-{b:g}"
    return "unknown"


def dart_cues(d: dict, acc: dict, mw: float | None = None) -> None:
    origin = epoch(d["origin_utc"])
    S = d["samples"]
    acc["darts"] += 1
    t_last = max((epoch(s[0]) for s in S), default=origin)
    days = max(0.0, min(t_last, origin + 86400.0) - origin) / 86400.0
    acc["dart_days_after_origin"] += days
    mb = acc["by_mw"].setdefault(mw_bin(mw), {"darts": 0, "dart_days": 0.0, "triggers_after_6h": 0, "hours": []})
    mb["darts"] += 1
    mb["dart_days"] += days
    for i in bursts(S):
        t = epoch(S[i][0])
        if t < origin:
            continue
        acc["triggers"] += 1
        off = t - origin
        if off <= 1800.0:
            acc["triggers_first_30min"] += 1
        if off > 6 * 3600.0:
            acc["triggers_after_6h"] += 1
            mb["triggers_after_6h"] += 1
        if abs(off / 60.0 - round(off / 60.0)) < 1e-6:
            acc["triggers_whole_minute_offset"] += 1
        ph = int(round(off % 900.0 / 15.0)) % 60
        acc["phase_mod_15min"][ph] += 1
        f = flat(S, t)
        if f is not None:
            acc["triggers_flat_checked"] += 1
            if f:
                acc["triggers_flat"] += 1
                if off <= 1800.0:
                    acc["triggers_flat_first_30min"] += 1
        hrs = durations(S, t)
        acc["event_mode_hours"].append(hrs)
        mb["hours"].append(hrs)


# ---------------------------------------------------------------------------------------------- driver

def new_acc() -> dict:
    return {
        "comcat": {"episodes": 0, "rows": {}, "depth_negative": {}, "depth_below_5km": {}, "no_origin_product": 0,
                   "first_us_release_without_origin": 0, "mww_origin_before_mt": 0, "episodes_with_mt": 0,
                   "mt_rows": 0, "mt_lag_within_10s": 0, "mt_lags_s": [], "ff_rows": 0, "ff_origin_date_only": 0,
                   "ff_mag_decimals": {}, "ff_depth_decimals": {}, "at_rows_outside_alaska": 0,
                   "at_latlon_over_1_decimal": 0, "at_depth_not_whole_km": 0},
        "gauges": {"gauges": 0, "dt_s": {}, "cm_gauges": 0, "cm_pre_samples": 0, "cm_post_samples": 0,
                   "cm_post_on_quantum": 0},
        "darts": {"darts": 0, "dart_days_after_origin": 0.0, "triggers": 0, "triggers_first_30min": 0,
                  "triggers_after_6h": 0, "triggers_whole_minute_offset": 0, "phase_mod_15min": [0] * 60,
                  "triggers_flat_checked": 0, "triggers_flat": 0, "triggers_flat_first_30min": 0,
                  "event_mode_hours": [], "by_mw": {}},
    }


def summarise(acc: dict) -> dict:
    c, g, d = acc["comcat"], acc["gauges"], acc["darts"]
    lags = c.pop("mt_lags_s")
    c["mt_lag_s_quantiles"] = {k: quantile(lags, float(k)) for k in ("0.1", "0.5", "0.9")}
    g["cm_post_share_on_quantum"] = (g["cm_post_on_quantum"] / g["cm_post_samples"]) if g["cm_post_samples"] else None
    hrs = d.pop("event_mode_hours")
    d["event_mode_hours_quantiles"] = {k: quantile(hrs, float(k)) for k in ("0.1", "0.5", "0.9", "1.0")}
    d["triggers_after_6h_per_dart_day"] = (d["triggers_after_6h"] / d["dart_days_after_origin"]
                                           if d["dart_days_after_origin"] else None)
    for v in d["by_mw"].values():
        h = v.pop("hours")
        v["triggers_after_6h_per_dart_day"] = v["triggers_after_6h"] / v["dart_days"] if v["dart_days"] else None
        v["event_mode_hours_median"] = quantile(h, 0.5)
        v["event_mode_hours_q90"] = quantile(h, 0.9)
        v["triggers"] = len(h)
    d["by_mw"] = dict(sorted(d["by_mw"].items()))
    d["whole_minute_share"] = d["triggers_whole_minute_offset"] / d["triggers"] if d["triggers"] else None
    ph = d["phase_mod_15min"]
    n = sum(ph)
    if n:
        e = n / 60.0
        d["phase_chi2_df59"] = sum((x - e) ** 2 / e for x in ph)
        d["phase_at_block_starts"] = ph[0]          # offsets that are whole multiples of 15 min
    return acc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--every", type=int, default=1, help="take every k-th episode (sorted by id)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    ev = Path(a.root) / "events"
    eps = sorted(p for p in ev.iterdir() if p.is_dir())[:: max(1, a.every)]
    if a.limit:
        eps = eps[: a.limit]
    acc = new_acc()
    mws = {}
    if (Path(a.root) / "events.json").exists():
        mws = {r["event_id"]: r.get("mw_final") for r in json.loads((Path(a.root) / "events.json").read_text())}
    for p in eps:
        rows = json.loads((p / "comcat_versions.json").read_text())
        comcat_cues(rows, acc["comcat"])
        origin = None
        for f in sorted((p / "dart").glob("*.json")) if (p / "dart").is_dir() else []:
            d = json.loads(f.read_text())
            origin = epoch(d["origin_utc"])
            dart_cues(d, acc["darts"], mws.get(p.name))
        if origin is None:
            continue
        for f in sorted((p / "gauges").glob("*.json")) if (p / "gauges").is_dir() else []:
            gauge_cues(json.loads(f.read_text()), origin, acc["gauges"])
    out = summarise(acc)
    out["n_episodes"] = len(eps)
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
