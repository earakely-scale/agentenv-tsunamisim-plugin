#!/usr/bin/env python3
"""The Tier-1 prior of a zone: site factors, the NCEI historical record, and the prior-predictive gate
(docs/v2/prior.md).

Steps:
  site-factors  f_g per gauge from the hindcast gauge pairs of a grid -> data/v2/prior/site_factors_<grid>.json
                (provisional: the raw-USGS first slice; the M1 gate line replaces it)
  ncei          the NCEI tsunami events of the zone and their DART and Hawaii tide-gauge records
                -> raw/v2/ncei/*.json (pinned) and data/v2/prior/ncei_<zone>.json (distilled, committed);
                --pin rewrites the pins, otherwise the raw files must match them
  gate          the prior predictive vs the record with a Green's-function store
                -> data/v2/prior/<greens tag>_predictive_zc.json (--uncensored: <greens tag>_predictive.json)

Gate (fixed before any result). Events: NCEI tsunami events with an earthquake cause, validity 4, magnitude >= 7.5,
year >= 1952, epicentre within 100 km of a unit source. Observations: the NCEI deep-ocean (DART) maximum heights of
those events at DARTs that have a receiver within 50 km, and the NCEI tide-gauge maximum heights at the five Hawaii
zone gauges (largest record per gauge and event). For each event, ``DRAWS`` scenarios from the prior conditioned on
the event: Mw ~ N(Mw_NCEI, 0.1^2) inside the prior's range and a rupture that covers the basis column nearest the
epicentre (everything else as the prior: size, position along the rest of the rupture, rows, slip, site terms).
NCEI lists DART stations without heights for 2006 Kuril: for a selected event that is a V1 event and has no NCEI DART
height, the DART peaks come from V1's observed records instead (``v1_dart_peaks``: the largest crest of the 1-min
residual over [ETA - 10, ETA + 120] min, V1 ETA, baseline the median of the first 10 window minutes, M1's quality
rules: >= 80 % coverage, peak >= max(2 cm, 3 x pre-origin noise), roughness <= 1.2). Model values: DART = largest
crest in the first 24 h (NCEI heights) or over the same window less the same baseline (V1 peaks); Hawaii = Z of V1's
zone truth (window from the V1 ETA of the NCEI epicentre and the drawn Mw) of f_g exp(eps) x the gauge's series. PIT = share of draws below the observation
(ties half). Pass: at least 90 % of the observations have a PIT in [0.025, 0.975] (a calibrated predictive puts
95 % there) and no more PITs fall outside [0.005, 0.995] than the 99th percentile of Binomial(n, 0.01) (a calibrated
predictive puts 1 % there; "none" would fail a calibrated predictive 63 % of the time with 100 observations). Also reported: the subset without the two known non-interface events (1994 Shikotan intraslab, 2007
outer-rise normal) and the unconditional prior's expected number of events with a Hawaii maximum above 0.1, 0.3 and
1 m against the record's count.

Revision 2026-12-19 (the lead's instruction, PLAN decision 16(i); fixed before any result with it). The DART peaks
from V1's records are compared with the cleaned first-wave metric, ``published.fw_peak_clean``: the record despiked,
its baseline a line fitted to the hour before arrival, peaks |x| in the first-wave window [onset - 5, onset + 35] min
of the model series with the record aligned by up to 5 min. The window and the alignment come from a model series, so
the comparison is paired: for each draw, ``fw_peak_clean(record, the draw's first 24 h at the DART, the draw's onset
(first |x| >= 10 % of its 24-h maximum))`` gives an observed and a modelled peak, and the PIT is the share of draws
whose modelled peak is below their observed one (ties half). Draws whose aligned window is less than 80 % observed
are left out of that PIT; a draw with less than 1 mm at the DART counts as below. The row's ``obs_m`` is the median
observed peak over the draws. The selection of the records (``v1_dart_peaks``' quality rules) is unchanged, and the
earlier metric's PIT is kept in each row (``pit_raw_metric``) for comparison.

M3 zones (docs/v2/prior.md, "M3 zones"; fixed before any M3 gate result). The same gate per zone, with ``--zone`` one of
japan_trench, cascadia, aleutians, tonga_kermadec, peru_chile and ``--greens`` its store (a zone of two bases:
``<zone>_zone_pacific_4m_36h``, from scripts/v2_m3_zone_store.py). Per zone: the NCEI query boxes, raw pages under
raw/v2/ncei/<zone>/ and the non-interface list (``ZONE_NCEI``); an earthquake cause is NCEI cause code 1 or 3, and the
code-1 subset is reported. A zone with no observation is written as "not evaluable", which is not a pass.

Revision 2026-12-21, zero heights (the maintainer's decision on the M3 Aleutians fail, option A; written AFTER that
fail was seen, docs/v2/prior.md "M3 re-runs"). NCEI gives heights to 0.01 m, so an NCEI height of 0.0 m is censored:
the true height is below ``ZERO_CENSOR_M`` = 0.005 m. Its PIT is the mid-PIT of the censored interval, F(0.005) / 2,
with F(0.005) the share of draws below 0.005 m (ties half). Every zone, NCEI DART and Hawaii heights alone (V1 records
are not NCEI heights). The row keeps the uncensored PIT (``pit_uncensored``). This is the default; ``--uncensored``
reproduces the earlier rule and its output file. With the rule the output is ``<greens tag>_predictive_zc.json``, so
the earlier files stay beside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import forecast
from tsunamisim_v2 import catalogue as C
from tsunamisim_v2 import faults, greens, hindcast, prior, published
from tsunamisim_v2 import metrics as M

UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
API = "https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis"
NCEI_LICENCE = ("Public domain (U.S. Government work): NOAA National Centers for Environmental Information (NCEI), "
                "Global Historical Tsunami Database, doi:10.7289/V5PN93H7")
RAW_NCEI = ROOT / "raw" / "v2" / "ncei"
REGION = {"minLatitude": 38, "maxLatitude": 58, "minLongitude": 138, "maxLongitude": 170, "minYear": 1952}
MIN_MAG = 7.5
MAX_DIST_KM = 100.0
DART_MAX_KM = 50.0
NON_INTERFACE = {2230: "1994-10-04 Shikotan, intraslab", 3019: "2007-01-13 Kuril, outer-rise normal"}
HAWAII = {"HILO": ("HI-HILO", "coops:1617760"), "KAHULUI": ("HI-KAHULUI", "coops:1615680"),
          "HONOLULU": ("HI-HONOLULU", "coops:1612340"), "NAWILIWILI": ("HI-NAWILIWILI", "coops:1611400"),
          "KAWAIHAE": ("HI-KAWAIHAE", "coops:1617433")}
SITE_SOURCES = {"pacific_4m": "pacific_4m_sf0.985", "pacific_4m_c2": "pacific_4m_c2"}
DRAWS = 1000
MW_SD = 0.1
GATE_SEED = 20261220
UNCOND_DRAWS = 4000
PIT_BAND = (0.025, 0.975)
PIT_HARD = (0.005, 0.995)
PIT_SHARE = 0.9
ZERO_CENSOR_M = 0.005                # an NCEI 0.0 m height is below this (NCEI reports to 0.01 m); revision 2026-12-21
ONSET_FRAC = M.ONSET_FRAC            # model onset: first |x| >= 10 % of the 24-h maximum (M1's dart_compare)
MODEL_MIN_M = 1e-3                   # below this a draw's DART series counts as no signal (M1's dart_compare)

# M3 zones (docs/v2/prior.md, "M3 zones"; fixed before any M3 gate result). The gate is Kuril-Kamchatka's, unchanged,
# with per zone: the NCEI query boxes (a box only fetches candidates; the 100 km rule selects), the raw pages under
# raw/v2/ncei/<zone>/, and the known non-interface events, which only make a reported subset. Kuril-Kamchatka keeps
# its M2 constants and pinned page names. An "earthquake cause" is NCEI cause code 1 (earthquake) or 3 (earthquake and
# landslide): the docstring's and docs' words. Kuril-Kamchatka's code took code 1 only; its box has no code-3 event of
# magnitude >= 7.5 and validity 4, so its selection is the same under both readings. The 1964 Alaska event is code 3.
# The subset of code-1 events is reported beside each M3 result.
EQ_CAUSES = (1, 3)
_BOX = {"minYear": 1952}
ZONE_NCEI = {
    "kuril_kamchatka": {"regions": [REGION], "causes": (1,), "non_interface": NON_INTERFACE},
    "japan_trench": {"regions": [{"minLatitude": 32, "maxLatitude": 45, "minLongitude": 137, "maxLongitude": 148,
                                  **_BOX}],
                     "non_interface": {}},
    "cascadia": {"regions": [{"minLatitude": 37, "maxLatitude": 54, "minLongitude": -132, "maxLongitude": -118,
                              **_BOX}],
                 "non_interface": {}},
    "aleutians": {"regions": [{"minLatitude": 47, "maxLatitude": 66, "minLongitude": 168, "maxLongitude": 180, **_BOX},
                              {"minLatitude": 47, "maxLatitude": 66, "minLongitude": -180, "maxLongitude": -141,
                               **_BOX}],
                  "non_interface": {5571: "2014-06-23 Rat Islands, intermediate depth (about 105 km), intraslab",
                                    5673: "2018-01-23 Gulf of Alaska, strike-slip in the Pacific plate south of the "
                                          "trench",
                                    5755: "2020-10-19 Shumagin Islands, strike-slip within the slab",
                                    2179: "1987-11-30 Gulf of Alaska, strike-slip in the Pacific plate",
                                    2181: "1988-03-06 Gulf of Alaska, strike-slip in the Pacific plate"}},
    "tonga_kermadec": {"regions": [{"minLatitude": -41, "maxLatitude": -11, "minLongitude": 175, "maxLongitude": 180,
                                    **_BOX},
                                   {"minLatitude": -41, "maxLatitude": -11, "minLongitude": -180, "maxLongitude": -169,
                                    **_BOX}],
                       "non_interface": {4440: "2009-09-29 Samoa, outer-rise normal faulting (with an interface doublet)",
                                         2275: "1997-10-14 Tonga, 167 km deep, intraslab",
                                         3599: "2007-12-09 Kermadec, 153 km deep, intraslab",
                                         5686: "2018-08-19 Fiji, 600 km deep"}},
    "peru_chile": {"regions": [{"minLatitude": -47, "maxLatitude": 1, "minLongitude": -86, "maxLongitude": -66,
                                **_BOX}],
                   "non_interface": {2021: "1970-05-31 Ancash, Peru, normal faulting within the subducting plate"}},
}


def zone_ncei(zone: str) -> dict:
    z = dict(ZONE_NCEI[zone])
    z.setdefault("causes", EQ_CAUSES)
    z["raw"] = RAW_NCEI if zone == "kuril_kamchatka" else RAW_NCEI / zone
    z["names"] = ["events"] if zone == "kuril_kamchatka" else [f"events_{k}" for k in range(len(z["regions"]))]
    return z


def zone_basis(zone: str):
    """The zone's basis as its prior parameters name it (Kuril-Kamchatka: its default basis, as in M2)."""
    if zone == "kuril_kamchatka":
        return faults.load_basis(zone)
    return faults.load_basis(ROOT / prior.load_params(zone)["basis"])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ site factors

def region_of() -> dict[str, str]:
    out = {}
    for z in json.loads((hindcast.V1_DATA / "zones.json").read_text()):
        for g in z["gauges"]:
            out[g] = z["country"]
    return out


def step_site_factors(runs_root: Path, grids: list[str]) -> None:
    for grid in grids:
        tag = SITE_SOURCES[grid]
        pairs, src = [], {}
        for mp_ in sorted((runs_root / "v2" / "hindcast" / tag).glob("*/metrics.json")):
            m = json.loads(mp_.read_text())
            src[m["event_id"]] = hindcast.sha256_file(mp_)
            pairs += [{"event": m["event_id"], "gauge": g["gauge"], "obs": g["obs_H2"], "mod": g.get("model_H2")}
                      for g in m["gauges"] if g.get("status") == "ok"]
        if not pairs:
            raise SystemExit(f"no gauge pairs under {runs_root}/v2/hindcast/{tag}")
        tab = prior.fit_site_factors(pairs, region_of())
        tab.update({"schema": "tsunamisim-v2-site-factors/1", "grid": grid, "status": "provisional",
                    "source": {"line": "raw USGS finite-fault models, first slice (runs/v2/hindcast/" + tag + ")",
                               "metrics_sha256": src,
                               "note": "replace with the M1 gate line's all-event factors (the inverted sources, "
                                       "decision 9) when its gauge pairs are available"},
                    "rule": "log f_g = mean over the gauge's pairs (observed H2 >= 0.3 m, model > 0) of log(O/M); "
                            "region (>= 3 pairs) then global fallbacks"})
        out = prior.PRIOR_DIR / f"site_factors_{grid}.json"
        write_json(out, tab)
        log(f"site factors {grid}: {len(tab['factors'])} gauges, {tab['n_pairs']} pairs, global "
            f"{tab['fallback']['global']:.2f} -> {out.relative_to(ROOT)}")


# ------------------------------------------------------------------ NCEI

def _get(url: str, tries: int = 4) -> bytes:
    delay = 3.0
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:  # pragma: no cover - network
            log(f"attempt {attempt} failed for {url}: {e}")
            if attempt == tries:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _paged(base: str, name: str, pin: bool, pins: dict, raw: Path = RAW_NCEI) -> list[dict]:
    """All items of a paged NCEI query; the raw pages are kept under raw/v2/ncei (an M3 zone: raw/v2/ncei/<zone>) and
    pinned by SHA-256."""
    items, page = [], 1
    while True:
        url = f"{base}&itemsPerPage=200&page={page}"
        path = raw / f"{name}_p{page}.json"
        if pin or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_get(url))
        b = path.read_bytes()
        key = path.name
        if pin:
            pins[key] = {"url": url, "sha256": sha256_bytes(b), "bytes": len(b)}
        elif key not in pins or pins[key]["sha256"] != sha256_bytes(b):
            raise SystemExit(f"{path}: not pinned or sha256 mismatch (rerun with --pin to refresh)")
        d = json.loads(b)
        items += d["items"]
        if page >= int(d.get("totalPages") or 1):
            return items
        page += 1


def _epi_dist_km(basis: faults.Basis, lat: float, lon: float) -> float:
    lats = np.array([u.lat for u in basis.sources])
    lons = np.array([u.lon for u in basis.sources])
    return float(np.min(faults.gc_km(lat, lon, lats, lons)))


def v1_event_for(date: str, lat: float, lon: float) -> dict | None:
    """The V1 event of an NCEI event: same origin date, epicentre within 150 km."""
    for ev in json.loads((hindcast.V1_DATA / "events.json").read_text()):
        if ev["origin_utc"][:10] == date and float(faults.gc_km(lat, lon, ev["lat"], ev["lon"])) <= 150.0:
            return ev
    return None


def v1_dart_peaks(ev: dict) -> list[dict]:
    """Observed DART first-wave crests of a V1 event from its DART records (see the module docstring)."""
    edir = hindcast.V1_DATA / "events" / ev["event_id"]
    tt_path = edir / "travel_times.json"
    if not (edir / "dart").is_dir() or not tt_path.exists():
        return []
    tt = json.loads(tt_path.read_text()).get("darts", {})
    origin = M.iso_epoch(ev["origin_utc"])
    out = []
    for p in sorted((edir / "dart").glob("*.json")):
        rec = json.loads(p.read_text())
        eta = tt.get(str(rec["station"]))
        if eta is None or rec.get("lat") is None:
            continue
        a = max(0, int((M.iso_epoch(eta) - origin) // 60) - M.WIN_BEFORE_MIN)
        b = a + M.WIN_BEFORE_MIN + M.WIN_AFTER_MIN
        obs, sigma = M.dart_observed_series(rec, origin, b + 1)
        w = obs[a:b + 1]
        fin = np.isfinite(w)
        cov = float(fin.mean())
        if fin.sum() < 10:
            continue
        head = w[:M.WIN_BEFORE_MIN]
        base = float(np.median(head[np.isfinite(head)])) if np.isfinite(head).sum() >= 5 else \
            float(np.median(w[fin][:10]))
        x = w - base
        peak = float(np.nanmax(x))
        rough = M.window_roughness(x)
        ok = (cov >= M.MIN_COVERAGE and peak >= max(M.OBS_MIN_PEAK_M, 3.0 * (sigma or 0.0))
              and (rough is None or rough <= M.MAX_ROUGHNESS))
        out.append({"station": str(rec["station"]), "lat": rec["lat"], "lon": rec["lon"], "obs_m": round(peak, 4),
                    "window_min": [a, b], "coverage": round(cov, 3),
                    "noise_m": None if sigma is None else round(sigma, 4),
                    "roughness": None if rough is None else round(rough, 3), "usable": bool(ok),
                    "source": f"data/v1/events/{ev['event_id']}/dart/{p.name} (V1 observed record)"})
    return out


def v1_record_series(d: dict, n_min: int) -> np.ndarray:
    """The observed 1-min series (minutes since origin, ``n_min`` long) of a DART peak taken from V1's records."""
    rel = d["source"].split(" ")[0]                       # data/v1/events/<event>/dart/<station>.json
    rec = json.loads((ROOT / rel).read_text())
    eid = Path(rel).parts[3]
    ev = next(e for e in json.loads((hindcast.V1_DATA / "events.json").read_text()) if e["event_id"] == eid)
    obs, _ = M.dart_observed_series(rec, M.iso_epoch(ev["origin_utc"]), n_min)
    return obs


def clean_pair(obs: np.ndarray, mod: np.ndarray) -> tuple[float, float] | None:
    """(observed, modelled) cleaned first-wave peaks of one draw (decision 16(i), ``published.fw_peak_clean``);
    (nan, model max) when the draw has no signal at the DART; None when the aligned window is under-observed."""
    a = float(np.max(np.abs(mod)))
    if a < MODEL_MIN_M:
        return float("nan"), a
    onset = int(np.flatnonzero(np.abs(mod) >= ONSET_FRAC * a)[0])
    r = published.fw_peak_clean(obs, mod, onset)
    if r.get("fwc_ratio") is None:
        return None
    return float(r["fwc_obs_peak_m"]), float(r["fwc_model_peak_m"])


def pit_of(m: np.ndarray, x: float, censor_zero: bool) -> tuple[float, bool]:
    """PIT of observation x against draws m: the share below x, ties half. With ``censor_zero`` an x of 0.0 (an NCEI
    height that rounds to zero) is censored below ``ZERO_CENSOR_M``: the mid-PIT F(ZERO_CENSOR_M) / 2. Returns the PIT
    and whether the censored rule was used."""
    m = np.asarray(m, dtype=float)
    if censor_zero and x == 0.0:
        f = (float(np.sum(m < ZERO_CENSOR_M)) + 0.5 * float(np.sum(m == ZERO_CENSOR_M))) / m.size
        return 0.5 * f, True
    return (float(np.sum(m < x)) + 0.5 * float(np.sum(m == x))) / m.size, False


def paired_pit(pairs: list[tuple[float, float] | None]) -> dict:
    """PIT of paired (observed, modelled) peaks: the share of usable draws with model < observed (ties half; a draw
    without signal counts as below). Also the observed peaks' median and 5-95 % range and the draw counts."""
    use = [q for q in pairs if q is not None]
    if not use:
        return {"pit": None, "n_usable": 0, "n_draws": len(pairs)}
    below = [1.0 if (np.isnan(o) or m < o) else (0.5 if m == o else 0.0) for o, m in use]
    obs = np.array([o for o, _ in use if not np.isnan(o)])
    mod = np.array([m for _, m in use])
    return {"pit": float(np.mean(below)), "n_usable": len(use), "n_draws": len(pairs),
            "n_no_signal": int(sum(np.isnan(o) for o, _ in use)),
            "obs_m": None if not obs.size else float(np.median(obs)),
            "obs_q": None if not obs.size else [float(np.quantile(obs, 0.05)), float(np.quantile(obs, 0.95))],
            "model_q": {q: round(float(np.quantile(mod, float(q))), 4) for q in ("0.05", "0.5", "0.95")}}


def step_ncei(zone: str, pin: bool) -> None:
    out = prior.PRIOR_DIR / f"ncei_{zone}.json"
    pins = {} if pin else json.loads(out.read_text())["source"]["pins"]
    zs = zone_ncei(zone)
    basis = zone_basis(zone)
    events = {}
    for region, name in zip(zs["regions"], zs["names"], strict=True):
        q = "&".join(f"{k}={v}" for k, v in region.items())
        for e in _paged(f"{API}/events?{q}", name, pin, pins, zs["raw"]):
            events[e["id"]] = e
    sel = []
    for e in sorted(events.values(), key=lambda e: e["id"]):
        mag = e.get("eqMagnitude")
        if (e.get("causeCode") not in zs["causes"] or e.get("eventValidity") != 4 or mag is None or mag < MIN_MAG
                or e.get("latitude") is None):
            continue
        d = _epi_dist_km(basis, e["latitude"], e["longitude"])
        if d <= MAX_DIST_KM:
            sel.append((e, d))
    rows = []
    for e, d in sel:
        runs = _paged(f"{API}/runups?tsunamiEventId={e['id']}", f"runups_{e['id']}", pin, pins, zs["raw"])
        hi: dict[str, dict] = {}
        darts: dict[str, dict] = {}
        for r in runs:
            h = r.get("runupHt")
            if h is None:
                continue
            name = (r.get("locationName") or "").upper()
            if r.get("typeMeasurementId") == 2 and r.get("area") == "HI":
                key = name.split(",")[0].strip()
                if key in HAWAII:
                    zid, gid = HAWAII[key]
                    if zid not in hi or h > hi[zid]["obs_m"]:
                        hi[zid] = {"zone": zid, "gauge": gid, "obs_m": float(h), "ncei_runup_id": r["id"],
                                   "location": r.get("locationName")}
            elif r.get("typeMeasurementId") == 3:
                m = re.search(r"\bD?(\d{5})\b", name)
                if m:
                    st = m.group(1)
                    if st not in darts or h > darts[st]["obs_m"]:
                        darts[st] = {"station": st, "obs_m": float(h), "lat": r.get("latitude"),
                                     "lon": r.get("longitude"), "ncei_runup_id": r["id"],
                                     "location": r.get("locationName")}
        date = f"{e['year']:04d}-{e.get('month') or 0:02d}-{e.get('day') or 0:02d}"
        v1 = v1_event_for(date, e["latitude"], e["longitude"])
        v1_darts = [] if (darts or v1 is None) else [d for d in v1_dart_peaks(v1) if d["usable"]]
        rows.append({"ncei_id": e["id"], "date": date, "v1_event": None if v1 is None else v1["event_id"],
                     "darts_v1": v1_darts,
                     "mag": e["eqMagnitude"], "lat": e["latitude"], "lon": e["longitude"],
                     "location": e.get("locationName"), "dist_to_basis_km": round(d, 1),
                     "max_water_height_m": e.get("maxWaterHeight"), "n_runups": len(runs),
                     "non_interface": zs["non_interface"].get(e["id"]),
                     **({} if zone == "kuril_kamchatka" else {"cause_code": e.get("causeCode"),
                                                             "eq_depth_km": e.get("eqDepth")}),
                     "hawaii": [hi[z] for z in sorted(hi)], "darts": [darts[s] for s in sorted(darts)]})
    doc = {"schema": "tsunamisim-v2-ncei-record/1", "zone": zone,
           "source": {"api": API, "licence": NCEI_LICENCE, "pins": pins,
                      "query": {"events": REGION if zone == "kuril_kamchatka" else zs["regions"],
                                "runups": "tsunamiEventId=<id>"}},
           "selection": {"cause": "earthquake (causeCode 1)" if zs["causes"] == (1,) else
                         "earthquake (causeCode 1) or earthquake and landslide (causeCode 3)",
                         "validity": 4, "min_magnitude": MIN_MAG,
                         "min_year": REGION["minYear"], "max_dist_to_basis_km": MAX_DIST_KM,
                         "hawaii": "typeMeasurementId 2 (tide gauge), area HI, the five V1 Hawaii zone gauges",
                         "darts": "typeMeasurementId 3 (deep-ocean gauge), station number from the location name"},
           "events": rows}
    write_json(out, doc)
    nh = sum(len(r["hawaii"]) for r in rows)
    nd = sum(len(r["darts"]) for r in rows)
    log(f"ncei: {len(rows)} events, {nh} Hawaii and {nd} DART records -> {out.relative_to(ROOT)}")


# ------------------------------------------------------------------ gate

_W: dict = {}


def _eta_cache(lat: float, lon: float, mw: float) -> dict:
    key = C.field_key(lat, lon, mw)
    cache = _W.setdefault("eta", {})
    if key not in cache:
        f = forecast.travel_time_field(lat, lon, mw, use_disk=False)
        p = forecast.resolve_params(None)
        cache[key] = {zid: forecast.eta_at(f, z["lat"], z["lon"], params=p) for zid, z in _W["hawaii_pts"].items()}
        forecast._FIELDS.clear()
    return cache[key]


def _draw_event(ev: dict) -> dict:
    pr, store, params, table = _W["prior"], _W["store"], _W["params"], _W["table"]
    lo, hi = pr.p["magnitude"]["mw_min"], pr.p["magnitude"]["mw_max"]
    col = pr.column_of(ev["lat"], ev["lon"])
    darts = [d for d in ev["darts"] if d.get("receiver")]
    gauges = [h["gauge"] for h in ev["hawaii"]]
    zones = [h["zone"] for h in ev["hawaii"]]
    drows = [store.index("dart", d["receiver"]) for d in darts]
    grows = [store.index("gauge", g) for g in gauges]
    n24 = int(np.searchsorted(store.t_s, 24 * 3600.0, side="right"))
    dt = float(store.t_s[1] - store.t_s[0])
    md = np.zeros((DRAWS, len(darts)))
    mh = np.zeros((DRAWS, len(gauges)))
    v1_obs = {i: v1_record_series(d, n24) for i, d in enumerate(darts) if d.get("window_min")}
    v1_pairs: dict[int, list] = {i: [] for i in v1_obs}
    mws = np.zeros(DRAWS)
    fg = np.array([prior.site_factor(table, g) for g in gauges])
    for k in range(DRAWS):
        rng = np.random.Generator(np.random.PCG64([GATE_SEED, int(ev["ncei_id"]), k]))
        while True:
            mw = float(ev["mag"]) + MW_SD * float(rng.standard_normal())
            if lo <= mw <= hi:
                break
        sc = pr.sample(rng, mw=mw, cover_col=col)
        mws[k] = sc.mw
        eps = prior.draw_site_eps(rng, len(gauges), params)
        if drows:
            s = store.series_sparse(sc.units, sc.slip_m, "dart", drows)
            for i, d in enumerate(darts):
                if d.get("window_min"):
                    a, b = d["window_min"]
                    md[k, i] = float(np.max(s[i, a:b + 1])) - float(np.median(s[i, a:a + M.WIN_BEFORE_MIN]))
                    v1_pairs[i].append(clean_pair(v1_obs[i], np.asarray(s[i, :n24], dtype=float)))
                else:
                    md[k, i] = float(np.max(s[i, :n24]))
        if grows:
            etas = _eta_cache(ev["lat"], ev["lon"], sc.mw)
            s = store.series_sparse(sc.units, sc.slip_m, "gauge", grows) * (fg * np.exp(eps))[:, None]
            for i, z in enumerate(zones):
                eta = etas[z]
                if eta is None:
                    eta = C.truth.provisional_eta(0.0, ev["lat"], ev["lon"], _W["hawaii_pts"][z]["lat"],
                                                  _W["hawaii_pts"][z]["lon"], C.PROVISIONAL_SPEED_MS)
                mh[k, i] = C.truth_record(s[i], eta, dt)["Z"]
    rows = []
    for kind, obs_list, model in (("dart", darts, md), ("hawaii", ev["hawaii"], mh)):
        for i, o in enumerate(obs_list):
            m = model[:, i]
            x = o["obs_m"]
            ncei = not o.get("window_min")                  # an NCEI height (V1 records are not)
            pit, censored = pit_of(m, x, _W.get("censor_zero", False) and ncei)
            row = {"event": ev["date"], "ncei_id": ev["ncei_id"],
                   "kind": kind + ("_v1" if o.get("window_min") else ""),
                   "id": o.get("receiver") or o.get("zone"), "obs_m": x,
                   "model_q": {q: round(float(np.quantile(m, float(q))), 4) for q in ("0.05", "0.5", "0.95")},
                   "pit": round(pit, 4), "non_interface": bool(ev.get("non_interface")),
                   **({"cause_code": ev["cause_code"]} if "cause_code" in ev else {})}
            if censored:
                row.update({"censored_below_m": ZERO_CENSOR_M,
                            "model_p_below_censor": round(2.0 * pit, 4),
                            "pit_uncensored": round(pit_of(m, x, False)[0], 4)})
            if kind == "dart" and o.get("window_min"):
                c = paired_pit(v1_pairs[i])
                row.update({"metric": "fw_peak_clean (decision 16(i)), paired per draw", "obs_m_raw_metric": x,
                            "model_q_raw_metric": row["model_q"], "pit_raw_metric": row["pit"],
                            "obs_m": None if c["obs_m"] is None else round(c["obs_m"], 4),
                            "obs_q": None if c["obs_q"] is None else [round(v, 4) for v in c["obs_q"]],
                            "model_q": c.get("model_q"), "n_usable_draws": c["n_usable"],
                            "n_no_signal_draws": c.get("n_no_signal", 0),
                            "pit": None if c["pit"] is None or c["n_usable"] < DRAWS // 2 else round(c["pit"], 4)})
                if row["pit"] is None:
                    row["excluded"] = "fewer than half the draws give an observed aligned window"
            rows.append(row)
    return {"event": ev["date"], "ncei_id": ev["ncei_id"], "mag": ev["mag"], "col": col, "rows": rows,
            "mw_mean": round(float(mws.mean()), 3)}


def _uncond(chunk: tuple[int, int]) -> np.ndarray:
    pr, store, params, table = _W["prior"], _W["store"], _W["params"], _W["table"]
    zones = list(_W["hawaii_pts"])
    gauges = [_W["hawaii_pts"][z]["gauge"] for z in zones]
    grows = [store.index("gauge", g) for g in gauges]
    fg = np.array([prior.site_factor(table, g) for g in gauges])
    dt = float(store.t_s[1] - store.t_s[0])
    out = np.zeros(chunk[1] - chunk[0])
    for n, k in enumerate(range(*chunk)):
        sc = pr.scenario(GATE_SEED + 1, k)
        eps = C.site_eps(params, GATE_SEED + 1, k, len(gauges))
        s = store.series_sparse(sc.units, sc.slip_m, "gauge", grows) * (fg * np.exp(eps))[:, None]
        if float(np.max(np.abs(s))) < 0.05:
            out[n] = float(np.max(np.abs(s)))      # no Hawaii record reaches 0.1 m: the exact value is not needed
            continue
        etas = _eta_cache(sc.hypo_lat, sc.hypo_lon, sc.mw)
        z_ = []
        for i, z in enumerate(zones):
            eta = etas[z] if etas[z] is not None else C.truth.provisional_eta(
                0.0, sc.hypo_lat, sc.hypo_lon, _W["hawaii_pts"][z]["lat"], _W["hawaii_pts"][z]["lon"],
                C.PROVISIONAL_SPEED_MS)
            z_.append(C.truth_record(s[i], eta, dt)["Z"])
        out[n] = max(z_)
    return out


def binom_quantile(n: int, p: float, q: float) -> int:
    """The smallest k with P(Binomial(n, p) <= k) >= q."""
    c, k = 0.0, 0
    while k <= n:
        c += math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)
        if c >= q:
            return k
        k += 1
    return n


def summary(rows: list[dict], key: str = "pit") -> dict:
    p = np.array([r[key] for r in rows if r.get(key) is not None])
    if not p.size:
        return {"n": 0}
    inside = (p >= PIT_BAND[0]) & (p <= PIT_BAND[1])
    hard = (p < PIT_HARD[0]) | (p > PIT_HARD[1])
    lim = binom_quantile(int(p.size), PIT_HARD[0] + 1.0 - PIT_HARD[1], 0.99)
    return {"n": int(p.size), "share_in_band": round(float(inside.mean()), 4), "n_outside_hard": int(hard.sum()),
            "max_outside_hard": lim,
            "n_below_band": int(np.sum(p < PIT_BAND[0])), "n_above_band": int(np.sum(p > PIT_BAND[1])),
            "pit_mean": round(float(p.mean()), 4),
            "pass": bool(inside.mean() >= PIT_SHARE and int(hard.sum()) <= lim)}


def step_gate(zone: str, greens_tag: str, workers: int, censor_zero: bool = True) -> None:
    rec = json.loads((prior.PRIOR_DIR / f"ncei_{zone}.json").read_text())
    man = json.loads((greens.DATA_GREENS / f"{greens_tag}_manifest.json").read_text())
    grid = man["grid_tag"]
    receivers = json.loads((greens.DATA_GREENS / f"receivers_{grid}.json").read_text())["receivers"]
    params = prior.load_params(zone)
    bpath = ROOT / man["basis"]["path"]            # the store's own basis (the zone's, or a variant such as r14)
    if greens.sha256_file(bpath) != man["basis"]["sha256"]:
        raise SystemExit(f"{bpath} does not match the basis of {greens_tag}")
    basis = faults.load_basis(bpath)
    store = greens.GreensStore(greens.RAW_GREENS / greens_tag / "greens.npz", kinds=("dart", "gauge"))
    table = prior.load_site_table(params, grid)
    if table is None:
        raise SystemExit(f"no site factors for {grid}: run the site-factors step")
    zones = {z["zone_id"]: z for z in json.loads((hindcast.V1_DATA / "zones.json").read_text())}
    hawaii_pts = {zid: {"lat": zones[zid]["lat"], "lon": zones[zid]["lon"], "gauge": gid}
                  for zid, gid in sorted(HAWAII.values())}
    events, unmatched = [], []
    for ev in rec["events"]:
        ev = json.loads(json.dumps(ev))
        ev["darts"] = ev["darts"] + ev.get("darts_v1", [])
        for d in ev["darts"]:
            r = greens.nearest_receiver(receivers, d["station"], d["lat"], d["lon"]) if d.get("lat") is not None \
                else None
            dist = None if r is None else float(faults.gc_km(d["lat"], d["lon"], r["lat"], r["lon"]))
            if r is not None and dist <= DART_MAX_KM:
                d["receiver"], d["receiver_km"] = r["id"], round(dist, 1)
            else:
                unmatched.append({"event": ev["date"], "station": d["station"], "obs_m": d["obs_m"],
                                  "nearest_km": None if dist is None else round(dist, 1)})
        if ev["hawaii"] or any(d.get("receiver") for d in ev["darts"]):
            events.append(ev)
    path = prior.PRIOR_DIR / f"{greens_tag}_predictive{'_zc' if censor_zero else ''}.json"
    rule = ({"zero_heights": f"an NCEI 0.0 m height is censored below {ZERO_CENSOR_M} m; PIT = F({ZERO_CENSOR_M}) / 2",
             "revision": "2026-12-21, the maintainer's decision on the M3 Aleutians fail (option A), written after "
                         "that fail was seen"} if censor_zero else
            {"zero_heights": "uncensored: PIT = share of draws below the height (ties half)"})
    if not events:   # M3 rule, fixed before any M3 result: no observation, no gate result (docs/v2/prior.md)
        write_json(path, {"schema": "tsunamisim-v2-prior-predictive/1", "zone": zone, "greens_tag": greens_tag,
                          "grid": grid, "prior_version": params["prior_version"], "draws": DRAWS,
                          **({"pit_rule": rule} if censor_zero else {}),
                          "all": {"n": 0, "pass": None}, "verdict": "not evaluable",
                          "note": "no selected NCEI event has a Hawaii tide-gauge or matched DART observation, so the "
                                  "prior predictive cannot be compared with the record; by the rule fixed before the "
                                  "M3 gates this is not a pass, and the zone goes to the maintainer before any "
                                  "catalogue",
                          "n_record_events": len(rec["events"]), "unmatched_darts": unmatched})
        log(f"gate: no observations for {zone} -> not evaluable ({path.relative_to(ROOT)})")
        return
    _W.update(prior=prior.Prior(params, basis), store=store, params=params, table=table, hawaii_pts=hawaii_pts,
              censor_zero=censor_zero)
    forecast.travel_time_field(events[0]["lat"], events[0]["lon"], 8.0, use_disk=False)   # graph before the fork
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        res = sorted(pool.map(_draw_event, events), key=lambda r: r["ncei_id"])
        log(f"gate: conditional draws for {len(events)} events in {time.time() - t0:.0f} s")
        step = 250
        un = np.concatenate(pool.map(_uncond, [(a, min(UNCOND_DRAWS, a + step))
                                               for a in range(0, UNCOND_DRAWS, step)]))
    rows = [r for e in res for r in e["rows"]]
    all_ev = rec["events"]
    obs_max = [max((h["obs_m"] for h in e["hawaii"]), default=0.0) for e in all_ev]
    uncond = {}
    for x in (0.1, 0.3, 1.0):
        p = float(np.mean(un >= x))
        uncond[f"{x:g}"] = {"prior_p_event": round(p, 4), "expected_events": round(p * len(all_ev), 2),
                            "record_events": int(sum(o >= x for o in obs_max))}
    out = {"schema": "tsunamisim-v2-prior-predictive/1", "zone": zone, "greens_tag": greens_tag, "grid": grid,
           "prior_version": params["prior_version"], "site_factors": table.get("status"), "draws": DRAWS,
           "mw_sd": MW_SD, "seed": GATE_SEED,
           "criterion": f">= {PIT_SHARE:.0%} of PITs in [{PIT_BAND[0]}, {PIT_BAND[1]}] and at most the 99th "
                        f"percentile of Binomial(n, 0.01) outside [{PIT_HARD[0]}, {PIT_HARD[1]}]",
           **({"pit_rule": rule, "n_censored": sum(1 for r in rows if "censored_below_m" in r)} if censor_zero else {}),
           "all": summary(rows), "interface_only": summary([r for r in rows if not r["non_interface"]]),
           **({"cause_code_1_only": summary([r for r in rows if r.get("cause_code") == 1])}
              if any("cause_code" in r for r in rows) else {}),
           "dart": summary([r for r in rows if r["kind"].startswith("dart")]),
           "hawaii": summary([r for r in rows if r["kind"] == "hawaii"]),
           "dart_v1_metric": "published.fw_peak_clean (decision 16(i)), paired per draw; rows keep pit_raw_metric",
           "all_raw_v1_metric": summary([{**r, "pit_raw": r.get("pit_raw_metric", r["pit"])} for r in rows],
                                        key="pit_raw"),
           "unconditional_hawaii_max": {"n_record_events": len(all_ev), "draws": UNCOND_DRAWS, "by_level_m": uncond},
           "unmatched_darts": unmatched, "events": res}
    if zone != "kuril_kamchatka" or censor_zero:    # Kuril-Kamchatka's uncensored file keeps its M2 bytes
        out["verdict"] = "pass" if out["all"]["pass"] else "fail"
    write_json(path, out)
    s = out["all"]
    log(f"gate: {s['n']} observations, {100 * s['share_in_band']:.0f} % in band, {s['n_outside_hard']} outside the "
        f"hard band -> {'pass' if s['pass'] else 'FAIL'} ({path.relative_to(ROOT)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["site-factors", "ncei", "gate"])
    ap.add_argument("--zone", default="kuril_kamchatka")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--grids", default="pacific_4m,pacific_4m_c2")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--greens", default="kuril_kamchatka_pacific_4m_36h")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--uncensored", action="store_true",
                    help="the gate's rule before 2026-12-21: an NCEI 0.0 m height is not censored (the original files)")
    a = ap.parse_args()
    for s in a.steps:
        if s == "site-factors":
            step_site_factors(Path(a.runs_root), a.grids.split(","))
        elif s == "ncei":
            step_ncei(a.zone, a.pin)
        elif s == "gate":
            step_gate(a.zone, a.greens, a.workers, censor_zero=not a.uncensored)


if __name__ == "__main__":
    main()
