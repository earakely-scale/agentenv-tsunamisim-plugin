"""The desk's tools (contract section 6): OpenAI tool definitions and implementations over a Session.

`call_tool(session, name, args)` is the one entry point every driver uses (the in-process runner, the shell CLI and the
reference policies): it validates arguments, computes the output at the current virtual time (only data visible now),
charges the tool's cost, records the call and returns JSON-able output. Errors cost nothing and return {"error": ...}.

The tool budget (contract section 5) is a runaway guard: once `max_tool_calls` calls (default 1000) have been made, only
issue_product runs (end_turn still ends a turn) and every other tool answers an error, so levels never freeze; the
episode ends with end reason `tool_cap` after `tool_cap_grace` (default 4000) further calls of any kind. That hard stop
(5000 calls) is out of reach for the model runner and the AgentEnv server, which end a turn after 40 calls (120 turns x
41 calls = 4920); it bounds only drivers with no per-turn cap.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from . import data as D
from .products import dart_tide_fit, decimate, describe_levels, rnd, validate_levels
from .session import DEFAULTS, EpisodeOver, Session, load_module

MAX_TOOL_CALLS = DEFAULTS["max_tool_calls"]
TOOL_CAP_GRACE = DEFAULTS["tool_cap_grace"]
PAST_CAP_TOOLS = ("issue_product", "end_turn")   # what still runs once the tool budget is used up
GAUGE_MINUTES_MAX = 1440
BULLETIN_TEXT_MAX = 6000


def _fn(name: str, desc: str, props: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {}, "required": required or [], "additionalProperties": False}}}


TOOL_SPECS = [
    _fn("get_situation", "Costs 0.5 min. Virtual time, minutes since origin, the latest released earthquake solution, "
        "levels in effect and the next scheduled wake-up."),
    _fn("get_earthquake", "Costs 0.5 min. Every earthquake solution (USGS ComCat origin, moment tensor, finite fault) "
        "released so far, oldest first."),
    _fn("get_bulletins", "Costs 0.5 min. Other warning centres' bulletins (NTWC) released so far, with full text.",
        {"since": {"type": "string", "description": "Optional ISO UTC time; only bulletins issued after it."}}),
    _fn("list_zones", "Free. Every forecast zone: id, name, region (hawaii or intl), country, coordinates, its scoring "
        "gauges, the tsunami travel time (ETA) from the latest released source, the level in effect, and the zone's "
        "scoring costs: M_de (deaths-equivalent of a full miss of the 0.3 m, 1 m and 3 m thresholds), A_de_per_hour "
        "(deaths-equivalent per needless hour at level >= 1, 2, 3, each over the level below) and the exposures E1 "
        "(beach and harbour users), E2 (people in the standard evacuation zone) and E3 (in the maximum-class zone)."),
    _fn("get_gauge", "Costs 0.5 min. Visible tide-gauge samples for the last `minutes` at most 1-min resolution: raw "
        "water level, the predicted tide, the residual (raw - tide, minus the pre-event mean) and the gauge's pre-event "
        "noise level (pre_event_sigma_m).",
        {"gauge_id": {"type": "string", "description": "e.g. coops:1617760 (see list_gauges)"},
         "minutes": {"type": "integer", "description": "Look-back window in minutes (default 180, max 1440).",
                     "minimum": 1, "maximum": GAUGE_MINUTES_MAX}}, ["gauge_id"]),
    _fn("list_gauges", "Free. Every tide gauge (scoring gauges and NTWC-area observation gauges) with its zone, ETA and "
        "the time of its last visible sample. Optional filters by zone or region.",
        {"zone_id": {"type": "string", "description": "Only gauges of this zone."},
         "region": {"type": "string", "enum": ["hawaii", "intl"], "description": "Only gauges of zones in this region."}}),
    _fn("get_dart", "Costs 0.5 min. Visible DART bottom-pressure samples for the last `minutes` (at most 1-min "
        "resolution): water-column height and a de-tided residual (tide fitted on pre-event data only).",
        {"station": {"type": "string", "description": "DART station id, e.g. 21413 (see list_darts)"},
         "minutes": {"type": "integer", "description": "Look-back window in minutes (default 180, max 1440).",
                     "minimum": 1, "maximum": GAUGE_MINUTES_MAX}}, ["station"]),
    _fn("list_darts", "Free. DART stations with coordinates, ETA, trigger (event-mode) state and last visible sample."),
    _fn("forecast", "Costs 2 min. Run the forecast engine on the latest released source: per zone ETA, median "
        "amplitudes (median_m: half the largest swing, judged for the 0.3 m advisory; median_crest_m: highest crest, judged "
        "for the 1 m and 3 m warnings), log-error sigma and the probabilities P(>=0.3 m), P(>=1 m), P(>=3 m). With "
        "use_dart, the "
        "forecast is scaled by visible DART data recorded after each DART's ETA.",
        {"use_dart": {"type": "boolean", "description": "Scale by visible DART observations (default true)."}}),
    _fn("issue_product", "Costs 1 min. Issue a threat product: sets the level of each listed zone from now on (0 none or "
        "cancel, 1 advisory 0.3-1 m, 2 warning 1-3 m, 3 major warning > 3 m); unlisted zones keep their level. Every "
        "product is stamped EXERCISE. Invalid zone ids or levels reject the whole product.",
        {"levels": {"type": "object", "description": "Map zone_id -> level (integer 0..3), e.g. {\"HI-HILO\": 2}.",
                    "additionalProperties": {"type": "integer", "minimum": 0, "maximum": 3}},
         "headline": {"type": "string", "description": "One-line headline for the product."}},
        ["levels", "headline"]),
    _fn("set_reminder", "Free. Wake me in `minutes` (5 to 240) unless new data wakes me sooner. Replaces the default "
        "60-minute wake-up and any earlier reminder.",
        {"minutes": {"type": "integer", "minimum": 5, "maximum": 240}}, ["minutes"]),
    _fn("end_turn", "Free. End this turn; the clock jumps to the next wake-up."),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]


def tool_specs() -> list[dict]:
    return json.loads(json.dumps(TOOL_SPECS))


# ---------------------------------------------------------------- helpers

def _iso(t):
    return D.epoch_to_iso(t)


def _min_after_origin(s: Session, t):
    return None if t is None else round((t - s.origin) / 60.0, 1)


_MAG_RANK = {"mww": 3, "mw": 3, "mwc": 3, "mwb": 3, "mwr": 3, "mi": 2, "mwp": 2, "m": 1}


def _mag_rank(v: dict) -> int:
    return _MAG_RANK.get(str(v.get("mag_type") or "").lower(), 0)


NOT_HYPOCENTRE = ("moment-tensor", "finite-fault")


def current_source(s: Session) -> dict | None:
    """The released solution with the most reliable magnitude type (W-phase/moment magnitudes over Mi/Mwp over local
    magnitudes, which saturate), latest first within a type; location and time from the latest hypocentre; and the
    mechanism of the latest released moment tensor.

    Location: the latest released hypocentre (an origin product), else the latest moment-tensor centroid, else the
    event. Origin time: the latest hypocentre's, else the event's; never a moment tensor's or a finite fault's (a
    finite fault's ComCat origin time is date-only, 00:00:00Z, which put every ETA hours early)."""
    vis = s.visible_comcat()
    cand = [v for v in vis if v.get("mag") is not None and v.get("lat") is not None]
    base = max(cand, key=lambda v: (_mag_rank(v), v["_release"]), default=None)
    if base is None:
        return None
    mech = next((v for v in reversed(vis) if v.get("strike") is not None), None)
    # Location and time from the latest hypocentre (an origin product), not a moment-tensor centroid, as warning
    # centres compute travel times from the hypocentre; the magnitude is the latest one released.
    hypo = next((v for v in reversed(vis) if v.get("lat") is not None and v.get("product") not in NOT_HYPOCENTRE),
                None)
    loc = hypo or next((v for v in reversed(vis) if v.get("lat") is not None and v.get("product") == "moment-tensor"),
                       None) or s.event
    origin = (hypo.get("origin_utc") if hypo else None) or s.event["origin_utc"]
    return {"lat": loc["lat"], "lon": loc["lon"], "depth_km": loc["depth_km"], "mag": base["mag"],
            "mag_type": base.get("mag_type"), "origin_utc": origin,
            "strike": mech["strike"] if mech else None, "dip": mech["dip"] if mech else None,
            "rake": mech["rake"] if mech else None, "release_utc": base["release_utc"],
            "source": base.get("source"), "product": base.get("product")}


def _key(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _engine(s: Session):
    return load_module(s.settings["forecast_module"])


def _points(rows: list[tuple[str, float, float]], kind: str) -> list[dict]:
    return [{"id": i, "lat": float(la), "lon": float(lo), "kind": kind} for i, la, lo in rows]


def _gauge_rows(s: Session) -> list[dict]:
    """Every gauge the agent may know: zone gauges, NTWC-area extras, and any gauge with data for this event."""
    rows: dict[str, dict] = {}
    for z in s.zones:
        for gid in z["gauges"]:
            r = rows.setdefault(gid, {"gauge_id": gid, "zone_ids": [], "scored": True})
            r["zone_ids"].append(z["zone_id"])
    for e in s.extra_gauges:
        r = rows.setdefault(e["gauge_id"], {"gauge_id": e["gauge_id"], "zone_ids": [], "scored": False})
        for k in ("name", "lat", "lon"):
            if k in e:
                r.setdefault(k, e[k])
    for gid in s.ed.gauges:
        rows.setdefault(gid, {"gauge_id": gid, "zone_ids": [], "scored": False})
    for gid, r in rows.items():
        g = s.ed.gauges.get(gid)
        if g is not None:
            r["name"], r["lat"], r["lon"] = g.name, g.lat, g.lon
        else:
            z0 = s.zone_by_id.get(r["zone_ids"][0]) if r["zone_ids"] else None
            r.setdefault("name", gid)
            r.setdefault("lat", z0["lat"] if z0 else None)
            r.setdefault("lon", z0["lon"] if z0 else None)
    return [rows[k] for k in sorted(rows)]


def current_etas(s: Session) -> dict:
    """ETAs (epoch) for zones, gauges and DARTs from the latest released source, via the forecast engine; if the engine
    fails the ETAs are reported as unavailable (never travel_times.json, which uses the final epicentre). Cached per
    source."""
    src = current_source(s)
    if src is None:
        return {"basis": "none", "zones": {}, "gauges": {}, "darts": {}}
    key = "eta:" + _key(src)
    if key in s.cache:
        return s.cache[key]
    zones = [(z["zone_id"], z["lat"], z["lon"]) for z in s.zones]
    gauges = [(r["gauge_id"], r["lat"], r["lon"]) for r in _gauge_rows(s) if r.get("lat") is not None]
    darts = [(st, d.lat, d.lon) for st, d in sorted(s.ed.darts.items())]
    out = {"basis": "engine", "zones": {}, "gauges": {}, "darts": {}}
    try:
        mod = _engine(s)
        for kind, rows in (("zones", zones), ("gauges", gauges), ("darts", darts)):
            if not rows:
                continue
            pts = _points(rows, kind[:-1])
            if hasattr(mod, "etas"):
                res = mod.etas(src, pts, s.settings["forecast_params"])
                out[kind] = {i: D.iso_to_epoch(v) for i, v in res.items()}
            else:
                res = mod.forecast(src, pts, dart_obs=None, params=s.settings["forecast_params"])
                out[kind] = {i: D.iso_to_epoch(v.get("eta_utc")) for i, v in res.items()}
    except Exception as e:  # noqa: BLE001 - never fall back to travel_times.json: it uses the final epicentre (W5)
        return {"basis": f"unavailable ({type(e).__name__})", "zones": {}, "gauges": {}, "darts": {}}
    s.cache[key] = out
    return out


def _last_visible(mask: np.ndarray, t: np.ndarray):
    idx = np.nonzero(mask)[0]
    return _iso(t[idx[-1]]) if idx.size else None


def dart_view(s: Session, st: str) -> dict:
    """Visible DART samples with a de-tided residual (the tide fitted on visible pre-origin samples only)."""
    d = s.ed.darts[st]
    arrays = {"t": d.t, "h": d.height, "mode": d.mode, "release": d.release}
    try:
        from . import dart as dart_mod
        r = dart_mod.residual(arrays, s.now, s.origin)
        spike = r.get("spike")
        if spike is None:
            spike = np.zeros(len(r["t"]), dtype=bool)
        return {"t": r["t"], "h": r["h"], "mode": r["mode"], "residual": r["residual"], "method": r["method"],
                "spike": np.asarray(spike, dtype=bool)}
    except ImportError:
        vis = (d.release <= s.now) & (d.t <= s.now)
        tide, method = dart_tide_fit(d, s.origin, s.now)
        return {"t": d.t[vis], "h": d.height[vis], "mode": d.mode[vis], "residual": (d.height - tide)[vis],
                "method": "fallback-" + method, "spike": np.zeros(int(vis.sum()), dtype=bool)}


def dart_obs(s: Session, etas: dict) -> dict:
    """Visible DART residuals recorded at or after each DART's ETA (the forecast's `dart_obs`)."""
    out = {}
    for st, d in sorted(s.ed.darts.items()):
        eta = etas["darts"].get(st)
        if eta is None:
            continue
        v = dart_view(s, st)
        sel = (v["t"] >= eta) & np.isfinite(v["residual"]) & ~v["spike"]
        if not sel.any():
            continue
        out[st] = {"lat": d.lat, "lon": d.lon, "eta_utc": _iso(eta),
                   "t_utc": [_iso(t) for t in v["t"][sel]], "residual_m": [rnd(x, 4) for x in v["residual"][sel]]}
    return out


# ---------------------------------------------------------------- tool implementations

def t_get_situation(s: Session, a: dict) -> dict:
    src = s.latest_solution()
    return {"now_utc": _iso(s.now), "minutes_since_origin": _min_after_origin(s, s.now),
            "origin_utc": s.event["origin_utc"], "turn": s.turn, "max_turns": s.settings["max_turns"],
            "latest_solution": s.solution(src) if src else None, "n_solutions": len(s.visible_comcat()),
            "levels_in_effect": describe_levels(s.levels_now()), "n_products_issued": len(s.products),
            "next_scheduled_wakeup_utc": _iso(s.timer()),
            "reminder_utc": _iso(s.reminder) if s.reminder and s.reminder > s.now else None}


def t_get_earthquake(s: Session, a: dict) -> dict:
    return {"now_utc": _iso(s.now), "origin_utc": s.event["origin_utc"],
            "solutions": [s.solution(v) for v in s.visible_comcat()]}


def t_get_bulletins(s: Session, a: dict) -> dict:
    since = D.iso_to_epoch(a["since"]) if a.get("since") else None
    rows = []
    for b in s.visible_bulletins():
        if since is not None and b["_issued"] <= since:
            continue
        txt = b["text"] or ""
        if len(txt) > BULLETIN_TEXT_MAX:
            txt = txt[:BULLETIN_TEXT_MAX] + " [...truncated]"
        rows.append({"issued_utc": b["issued_utc"], "center": b["center"], "pil": b["pil"],
                     "headline": b["headline"], "text": txt})
    return {"now_utc": _iso(s.now), "bulletins": rows}


def t_list_zones(s: Session, a: dict) -> dict:
    et = current_etas(s)
    lv = s.levels_now()
    rows = []
    for z in s.zones:
        eta = et["zones"].get(z["zone_id"])
        rows.append({"zone_id": z["zone_id"], "name": z["name"], "region": z["region"], "country": z["country"],
                     "lat": z["lat"], "lon": z["lon"], "gauges": z["gauges"], "eta_utc": _iso(eta),
                     "eta_min_after_origin": _min_after_origin(s, eta), "level": lv.get(z["zone_id"], 0),
                     "M_de": z["M_de"], "A_de_per_hour": z["A_de_per_hour"],
                     "E1": z.get("E1"), "E2": z.get("E2"), "E3": z.get("E3")})
    return {"now_utc": _iso(s.now), "eta_basis": et["basis"], "zones": rows}


def _minutes(a: dict) -> int:
    m = a.get("minutes", 180)
    if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m):
        raise ValueError("minutes must be a finite number")
    return int(min(max(int(m), 1), GAUGE_MINUTES_MAX))


def t_get_gauge(s: Session, a: dict) -> dict:
    gid = a.get("gauge_id")
    if not isinstance(gid, str):
        raise ValueError("gauge_id is required")
    if gid not in s.ed.gauges:
        known = {r["gauge_id"] for r in _gauge_rows(s)}
        raise ValueError(f"no data for gauge {gid!r} in this event" if gid in known else f"unknown gauge_id {gid!r}")
    minutes = _minutes(a)
    g = s.ed.gauges[gid]
    t = g.t
    vis = s.gauge_visible_mask(gid) & (t > s.now - 60.0 * minutes)
    step = max(1, int(round(60.0 / g.dt)))
    idx = np.nonzero(vis)[0]
    if step > 1 and idx.size:
        idx = idx[np.mod(t[idx] + g.dt / 2, 60.0) < g.dt]   # keep the samples on whole minutes
    res = s.gauge_residual(gid)
    eta = current_etas(s)["gauges"].get(gid)
    out = {"gauge_id": gid, "name": g.name, "lat": g.lat, "lon": g.lon, "now_utc": _iso(s.now),
           "latency_s": g.latency_s, "eta_utc": _iso(eta), "offset_m": rnd(s.offsets[gid][0]),
           "last_visible_utc": _last_visible(s.gauge_visible_mask(gid), t), "n": int(idx.size),
           "pre_event_sigma_m": _pre_event_sigma(s, gid)}
    if idx.size:
        r = res[idx]
        fin = np.isfinite(r)
        out.update({"t0_utc": _iso(t[idx[0]]), "dt_s": float(step * g.dt),
                    "raw_m": [rnd(x) for x in g.raw[idx]], "tide_m": [rnd(x) for x in g.tide[idx]],
                    "residual_m": [rnd(x) for x in r]})
        if fin.any():
            j = int(np.nanargmax(np.abs(np.where(fin, r, 0.0))))
            out["max_abs_residual_m"] = rnd(r[j])
            out["max_abs_residual_utc"] = _iso(t[idx[j]])
        if np.any(np.diff(idx) != step):
            out["note"] = "gaps: some samples are missing; t0_utc + k*dt_s is not exact across gaps"
            out["t_utc"] = [_iso(x) for x in t[idx]]
    return out


def _pre_event_sigma(s: Session, gid: str):
    """Standard deviation of the visible residual over the 24 h before the origin: the gauge's noise level (tide-fit
    error, seiche, glitches). Uses pre-origin, already-visible samples only."""
    g = s.ed.gauges[gid]
    m = s.gauge_visible_mask(gid) & (g.t >= s.origin - 86400.0) & (g.t < s.origin)
    r = s.gauge_residual(gid)[m]
    r = r[np.isfinite(r)]
    return rnd(float(np.std(r))) if r.size >= 60 else None


def t_list_gauges(s: Session, a: dict) -> dict:
    zf, rf = a.get("zone_id"), a.get("region")
    if zf is not None and not isinstance(zf, str):
        raise ValueError("zone_id must be a string")
    if rf is not None and rf not in ("hawaii", "intl"):
        raise ValueError("region must be 'hawaii' or 'intl'")
    region_zones = {z["zone_id"] for z in s.zones if rf is None or z["region"] == rf}
    et = current_etas(s)
    rows = []
    for r in _gauge_rows(s):
        if zf is not None and zf not in r["zone_ids"]:
            continue
        if rf is not None and not (set(r["zone_ids"]) & region_zones):
            continue
        gid = r["gauge_id"]
        has = gid in s.ed.gauges
        rows.append({"gauge_id": gid, "name": r.get("name"), "lat": r.get("lat"), "lon": r.get("lon"),
                     "zone_ids": r["zone_ids"], "scored": r["scored"], "has_data": has,
                     "eta_utc": _iso(et["gauges"].get(gid)),
                     "last_visible_utc": _last_visible(s.gauge_visible_mask(gid), s.ed.gauges[gid].t) if has else None})
    return {"now_utc": _iso(s.now), "eta_basis": et["basis"], "gauges": rows}


def t_get_dart(s: Session, a: dict) -> dict:
    st = a.get("station")
    if not isinstance(st, str) or st not in s.ed.darts:
        raise ValueError(f"unknown DART station {st!r} for this event (see list_darts)")
    minutes = _minutes(a)
    v = dart_view(s, st)
    sel = np.nonzero(v["t"] > s.now - 60.0 * minutes)[0]
    keep = sel[decimate(v["t"][sel], 60.0)] if sel.size else sel
    d = s.ed.darts[st]
    eta = current_etas(s)["darts"].get(st)
    return {"station": st, "lat": d.lat, "lon": d.lon, "now_utc": _iso(s.now), "eta_utc": _iso(eta),
            "tide_method": v["method"], "columns": ["t_utc", "height_m", "residual_m", "mode_min"],
            "samples": [[_iso(v["t"][i]), rnd(v["h"][i]), rnd(v["residual"][i], 4), float(v["mode"][i])]
                        for i in keep]}


def t_list_darts(s: Session, a: dict) -> dict:
    et = current_etas(s)
    rows = []
    for st, d in sorted(s.ed.darts.items()):
        trig = d.trigger is not None and d.trigger + d.latency_s <= s.now
        rows.append({"station": st, "lat": d.lat, "lon": d.lon, "eta_utc": _iso(et["darts"].get(st)),
                     "triggered": bool(trig), "trigger_utc": _iso(d.trigger) if trig else None,
                     "last_visible_utc": _last_visible(s.dart_visible_mask(st) & (d.t <= s.now), d.t)})
    return {"now_utc": _iso(s.now), "eta_basis": et["basis"], "darts": rows}


def t_forecast(s: Session, a: dict) -> dict:
    use_dart = a.get("use_dart", True)
    if not isinstance(use_dart, bool):
        raise ValueError("use_dart must be true or false")
    src = current_source(s)
    if src is None:
        raise ValueError("no earthquake solution with a magnitude has been released yet")
    obs = dart_obs(s, current_etas(s)) if use_dart else None
    key = "fc:" + _key([src, obs, s.settings["forecast_params"]])
    if key not in s.cache:
        mod = _engine(s)
        pts = _points([(z["zone_id"], z["lat"], z["lon"]) for z in s.zones], "zone")
        s.cache[key] = mod.forecast(src, pts, dart_obs=obs or None, params=s.settings["forecast_params"])
    res = s.cache[key]
    rows = []
    for z in s.zones:
        r = res.get(z["zone_id"])
        if r is None:
            continue
        eta = D.iso_to_epoch(r.get("eta_utc"))
        rows.append({"zone_id": z["zone_id"], "eta_utc": _iso(eta), "eta_min_after_origin": _min_after_origin(s, eta),
                     "median_m": rnd(r.get("median_m")), "median_crest_m": rnd(r.get("median_z_m", r.get("median_m"))),
                     "sigma_ln": rnd(r.get("sigma_ln")),
                     "p03": rnd(r.get("p03")), "p1": rnd(r.get("p1")), "p3": rnd(r.get("p3"))})
    return {"now_utc": _iso(s.now), "source": src, "used_dart": sorted(obs) if obs else [], "zones": rows}


def t_issue_product(s: Session, a: dict) -> dict:
    levels, errors = validate_levels(a.get("levels"), s.zone_ids)
    headline = a.get("headline")
    if not isinstance(headline, str) or not headline.strip():
        errors.append("headline is required")
    if errors:
        raise ValueError("product rejected: " + "; ".join(errors))
    return {"_issue": (levels, headline)}


def t_set_reminder(s: Session, a: dict) -> dict:
    m = a.get("minutes")
    if isinstance(m, bool) or not isinstance(m, (int, float)) or math.isnan(m):
        raise ValueError("minutes must be a number between 5 and 240")
    used, t = s.set_reminder(m)
    out = {"reminder_utc": _iso(t), "minutes": used}
    if used != m:
        out["note"] = f"clamped to {used:g} (allowed 5 to 240)"
    return out


IMPL = {"get_situation": t_get_situation, "get_earthquake": t_get_earthquake, "get_bulletins": t_get_bulletins,
        "list_zones": t_list_zones, "get_gauge": t_get_gauge, "list_gauges": t_list_gauges, "get_dart": t_get_dart,
        "list_darts": t_list_darts, "forecast": t_forecast, "issue_product": t_issue_product,
        "set_reminder": t_set_reminder}


def call_tool(s: Session, name: str, args: dict | str | None = None, *, names: dict[str, str] | None = None,
              extra: dict | None = None) -> dict:
    """Run one tool at the current virtual time, charge its cost and record the call. Returns the tool output.

    `names` (a driver that offers its own tool list, such as tsunamisim_v2.present for V2 episodes): the names it
    offers, each mapped to this module's tool name ({"stand_by": "end_turn", "get_gauge": "get_gauge", ...}). A name
    outside it is an unknown tool, even if this module has a tool of that name. The call is recorded under this
    module's name. None (every V1 driver): the twelve names of TOOL_SPECS.

    `extra` (a driver with tools of its own, such as tsunamisim_v3's seismic desk): {name: fn(session, args) -> output}
    beside this module's tools, run and recorded the same way; an output may carry "_cost_s", the time that call takes
    in place of the session's fixed cost for the name (the key is removed). None: this module's tools only."""
    unknown = False
    if names is not None:
        unknown = name not in names
        name = names.get(name, name)
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as e:
            args = None
            err = f"arguments are not valid JSON: {e.msg}"
        else:
            err = None
    else:
        err = None
    args = {} if args is None and err is None else args
    t_call = s.now
    turn = s.turn
    cost = 0.0
    internal_error = None
    if s.done:
        out = {"error": f"the episode is over ({s.end_reason})"}
    elif s.budget_exhausted() and name not in PAST_CAP_TOOLS:
        out = {"error": f"tool budget exhausted ({s.tool_cap}/{s.tool_cap}): only issue_product is available until "
                        f"the episode ends (end_turn still ends the turn); the episode ends after "
                        f"{max(s.tool_hard_stop - len(s.calls) - 1, 0)} more calls"}
    elif err:
        out = {"error": err}
    elif not isinstance(args, dict):
        out = {"error": "arguments must be a JSON object"}
    elif unknown:
        out = {"error": f"unknown tool {name!r}; tools: {', '.join(names)}"}
    elif name == "end_turn" and len(s.calls) + 1 >= s.tool_hard_stop:
        s._finish("tool_cap")                    # the hard stop: the episode ends here, with no further wake-up
        out = {"ended_turn": True, "done": True, "reason": s.end_reason}
    elif name == "end_turn":
        s.calls_in_flight = 1
        try:
            w = s.end_turn()
        except EpisodeOver as e:
            w = {"done": True, "reason": str(e)}
        finally:
            s.calls_in_flight = 0
        out = {"ended_turn": True, **({"done": True, "reason": w["reason"]} if w.get("done") else
                                      {"wake": {"turn": w["turn"], "t_utc": w["t_utc"], "reasons": w["reasons"],
                                                "digest": w["digest"]}})}
    elif name not in IMPL and name not in (extra or {}):
        out = {"error": f"unknown tool {name!r}; tools: {', '.join(TOOL_NAMES)}"}
    else:
        try:
            out = (extra[name] if extra and name in extra else IMPL[name])(s, args)
            if "_issue" in out:
                levels, headline = out.pop("_issue")
                cost = s.charge(name)
                p = s.issue(levels, headline, s.now)
                out = {"accepted": True, "issued_utc": p["issued_utc"], "headline": p["headline"],
                       "levels_set": p["levels"], "levels_in_effect": describe_levels(s.levels_now())}
            else:
                cost = s.charge(name, out.pop("_cost_s", None))
        except ValueError as e:
            out = {"error": str(e)}
        except Exception as e:  # noqa: BLE001 - a bug in a data module must not kill the episode; it is logged
            # the caller reads only that the tool failed: an exception's text can name local paths or files. The
            # exception itself goes to the call's record (the episode log's "internal_error"), never to the caller.
            out = {"error": f"{name}: internal error", "internal": True}
            internal_error = f"{type(e).__name__}: {str(e)[:500]}"
    rec = {"turn": turn, "name": name, "args": args if isinstance(args, dict) else {"_raw": str(args)},
           "t_utc": _iso(t_call), "cost_s": cost, "output": out}
    if internal_error is not None:
        rec["internal_error"] = internal_error
    s.calls.append(rec)
    n = len(s.calls)
    if not s.done and s.tool_cap_t is None and n >= s.tool_cap:
        s.tool_cap_t = s.now
        out = {**out, "notice": f"tool budget exhausted ({s.tool_cap}/{s.tool_cap}): from now on only issue_product "
                                f"runs (end_turn still ends the turn); the episode ends after "
                                f"{max(s.tool_hard_stop - n, 0)} more calls"}
    if not s.done and n >= s.tool_hard_stop:
        s._finish("tool_cap")
        out = {**out, "notice": f"tool-call hard stop reached ({s.tool_hard_stop} calls: {s.tool_cap} plus "
                                f"{s.tool_hard_stop - s.tool_cap} past the budget): the episode is over"}
    return out
