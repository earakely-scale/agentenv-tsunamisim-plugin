#!/usr/bin/env python3
"""Hidden final-solution error layer (decision 15; docs/v2/realworld.md, magstream section): calibrate and check it.

Released moment tensors and finite faults describe a source that differs from the true slip. The episode generator
moves the true source by one draw of a hidden error (centroid north/east/depth, strike/dip/rake, Mw) to get the
episode's "final solution" F; every released solution then scatters around F with magstream's own within-history
model. This script sets the spreads of that error from data and checks them at the tsunami level.

Stages (each deterministic given its inputs):

  fetch   For every M >= 7 event of the magstream event set (data/v2/magstream/events.json, 2014 on): the GCMT
          catalogue file of its month (NDK; monthly files to 2025-12, the quick-CMT file after that) and the USGS
          finite-fault model (complete_inversion.fsp of the latest "us" finite-fault product). Raw files go to
          raw/v2/final_error/ (git-ignored); data/v2/magstream/final_error_sources.json pins each file's URL, bytes,
          sha256, licence and citation.
  fit     Three independent solutions per event: the final USGS W-phase moment tensor (ComCat, pinned details),
          the GCMT centroid moment tensor and the USGS finite-fault model (moment centroid, dominant-segment plane,
          moment-weighted rake). Pairwise differences give the inter-catalogue spreads; the three-cornered hat
          separates each catalogue's own error variance, assuming the three errors are independent. The layer is
          the W-phase's own spread, which is a lower bound on its error against the truth (errors shared by all
          three solutions cancel in every difference). -> data/v2/magstream/final_error.json
  check   The tsunami-level check (decision 15, 3b, and its continuation 4): in the synthetic world, the DART
          first-wave log-ratio (M1's cleaned metric) of a point-source forecast from the released solution against
          the record, with and without the station discrepancy, beside M1b's cleaned spread (total, between and
          within events) and sqrt(sigma_M1b^2 - sigma_M1a^2). Needs a Green's function store; with a partial
          (dry-run) store the result is labelled as such.

Usage: .venv/bin/python -I scripts/v2_final_error.py fetch|fit|check [--store ...]
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT / "scripts"))       # check variants: v2_m1ps, v2_generate_season

from tsunamisim_v2 import ffm
from tsunamisim_v2 import magstream as MS

RAW = ROOT / "raw" / "v2" / "final_error"
DATA = ROOT / "data" / "v2" / "magstream"
EVENTS = DATA / "events.json"
SOURCES = DATA / "final_error_sources.json"
OUT = DATA / "final_error.json"
CHECK_OUT = DATA / "final_error_check.json"
VERSION = "final-error-1"
USER_AGENT = "tsunamisim-v2-research/1.0"
GCMT_MONTHLY = "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/NEW_MONTHLY/{year}/{mon}{yy}.ndk"
GCMT_QUICK = "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/NEW_QUICK/qcmt.ndk"
GCMT_MONTHLY_LAST = (2025, 12)          # later months come from the quick-CMT file
LICENCE_GCMT = ("Global CMT Project catalogue (Lamont-Doherty Earth Observatory): freely available for research use "
                "with citation; no formal licence is stated")
CITATION_GCMT = ("Dziewonski, A. M., T.-A. Chou and J. H. Woodhouse (1981), J. Geophys. Res. 86, 2825-2852, "
                 "doi:10.1029/JB086iB04p02825; Ekstrom, G., M. Nettles and A. M. Dziewonski (2012), Phys. Earth "
                 "Planet. Inter. 200-201, 1-9, doi:10.1016/j.pepi.2012.04.002")
LICENCE_USGS = "Public domain (U.S. Government work; USGS National Earthquake Information Center)"
CITATION_FFM = ("USGS NEIC finite-fault products (ComCat); method: Ji, C., D. J. Wald and D. V. Helmberger (2002), "
                "Bull. Seismol. Soc. Am. 92(4), 1192-1207")
CITATION_WPHASE = ("USGS NEIC W-phase moment tensors (ComCat); method: Kanamori, H. and L. Rivera (2008), Geophys. J. "
                   "Int. 175, 222-238; Hayes, G. P., L. Rivera and H. Kanamori (2009), Seismol. Res. Lett. 80(5), "
                   "817-822")
MATCH_DT_S = 60.0          # a GCMT entry matches a ComCat event if its reference hypocentre time is this close
MATCH_KM = 200.0           # and its reference epicentre this close
THRUST_RAKE = (45.0, 135.0)
SHALLOW_KM = 70.0
MIN_N_SUBSET = 30          # the shallow-thrust subset sets the layer if it has at least this many events
N_BOOT = 2000


def log(msg: str) -> None:
    print(f"[final-error] {msg}", flush=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def _ssl_context():
    """Certificate checks on, with certifi's CA bundle when the interpreter has none of its own."""
    import ssl

    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def http_get(url: str, tries: int = 4) -> bytes:
    ctx = _ssl_context()
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            log(f"retry {url}: {e}")
            time.sleep(2.0 * (k + 1))
    raise RuntimeError(url)


# ============================================================================================ inputs

def events() -> list[dict]:
    return json.loads(EVENTS.read_text())["events"]


def detail(ev: dict) -> dict:
    """A pinned ComCat detail (raw/v2/magstream/events), checked against its sha256."""
    p = ROOT / ev["path"]
    b = p.read_bytes()
    if sha256_bytes(b) != ev["sha256"]:
        raise SystemExit(f"{p}: sha256 differs from data/v2/magstream/events.json")
    return json.loads(b)


def _live(prods: list[dict]) -> list[dict]:
    return [p for p in prods if p.get("status", "UPDATE") != "DELETE"]


def latest_ffm(det: dict) -> tuple[dict, str] | None:
    """The latest "us" finite-fault product with an FSP file, and that file's content key."""
    ffs = [p for p in _live(det["properties"]["products"].get("finite-fault", [])) if p.get("source") == "us"]
    for p in sorted(ffs, key=lambda p: -int(p["updateTime"])):
        keys = sorted(p.get("contents", {}))
        if "complete_inversion.fsp" in keys:
            return p, "complete_inversion.fsp"
        fsp = [k for k in keys if k.endswith(".fsp") and p["code"] in k]
        fsp = fsp or [k for k in keys if k.endswith(".fsp")]
        if fsp:
            return p, fsp[0]
    return None


def month_files(evs: list[dict]) -> list[tuple[str, str]]:
    """(url, raw path) of the GCMT files covering the events."""
    out = set()
    for ev in evs:
        d = datetime.fromtimestamp(ev["origin_ms"] / 1000.0, tz=UTC)
        if (d.year, d.month) <= GCMT_MONTHLY_LAST:
            mon = calendar.month_abbr[d.month].lower()
            url = GCMT_MONTHLY.format(year=d.year, mon=mon, yy=f"{d.year % 100:02d}")
            out.add((url, f"raw/v2/final_error/gcmt/{d.year}/{mon}{d.year % 100:02d}.ndk"))
        else:
            out.add((GCMT_QUICK, "raw/v2/final_error/gcmt/qcmt.ndk"))
    return sorted(out)


# ============================================================================================ fetch

def cmd_fetch(args) -> None:
    evs = events()
    pins = json.loads(SOURCES.read_text()) if SOURCES.exists() and not args.force else {}
    have = {f["path"]: f for f in pins.get("gcmt", {}).get("files", []) + pins.get("ffm", {}).get("files", [])}
    gcmt, ffms = [], []
    for url, rel in month_files(evs):
        p = ROOT / rel
        if not (p.exists() and rel in have and sha256_bytes(p.read_bytes()) == have[rel]["sha256"]):
            if args.offline:
                raise SystemExit(f"{rel} missing (offline)")
            b = http_get(url)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            time.sleep(0.3)
            log(f"gcmt {rel} {len(b)} B")
        b = p.read_bytes()
        gcmt.append({"url": url, "path": rel, "bytes": len(b), "sha256": sha256_bytes(b),
                     "retrieved_utc": have.get(rel, {}).get("retrieved_utc")
                     or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")})
    for ev in evs:
        got = latest_ffm(detail(ev))
        if got is None:
            continue
        prod, key = got
        url = prod["contents"][key]["url"]
        rel = f"raw/v2/final_error/ffm/{ev['comcat_id']}/{prod['updateTime']}/{Path(key).name}"
        p = ROOT / rel
        if not (p.exists() and rel in have and sha256_bytes(p.read_bytes()) == have[rel]["sha256"]):
            if args.offline:
                raise SystemExit(f"{rel} missing (offline)")
            b = http_get(url)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            time.sleep(0.3)
            log(f"ffm {rel} {len(b)} B")
        b = p.read_bytes()
        ffms.append({"comcat_id": ev["comcat_id"], "product_code": prod["code"],
                     "update_time_ms": int(prod["updateTime"]), "content_key": key, "url": url, "path": rel,
                     "bytes": len(b), "sha256": sha256_bytes(b),
                     "magnitude": _fnum((prod.get("properties") or {}).get("magnitude1")
                                        or (prod.get("properties") or {}).get("derived-magnitude")),
                     "moment_dyne_cm": _fnum((prod.get("properties") or {}).get("moment1"))})
    write_json(SOURCES, {
        "version": VERSION, "events": "data/v2/magstream/events.json",
        "events_sha256": sha256_bytes(EVENTS.read_bytes()),
        "gcmt": {"files": gcmt, "licence": LICENCE_GCMT, "citation": CITATION_GCMT,
                 "note": "qcmt.ndk is the quick-CMT file, updated daily: the pinned copy is the snapshot retrieved"},
        "ffm": {"files": ffms, "licence": LICENCE_USGS, "citation": CITATION_FFM},
        "wphase": {"source": "the pinned ComCat details (data/v2/magstream/events.json)", "licence": LICENCE_USGS,
                   "citation": CITATION_WPHASE}})
    log(f"{len(gcmt)} GCMT files, {len(ffms)} finite-fault models -> {SOURCES}")


def _fnum(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ============================================================================================ fit: solutions

def mw_of_m0(m0_dyne_cm: float) -> float:
    """Mw from the scalar moment, the IASPEI/USGS convention (Mw = 2/3 (log10 M0[N m] - 9.1)), for every catalogue."""
    return (2.0 / 3.0) * (math.log10(m0_dyne_cm) - 16.1)


def parse_ndk(text: str) -> list[dict]:
    """GCMT NDK entries (5 lines each): reference hypocentre time and epicentre, centroid (time, lat, lon, depth,
    depth type), scalar moment and both nodal planes."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    out = []
    for i in range(0, len(lines) - 4, 5):
        l1, l2, l3, l4, l5 = lines[i:i + 5]
        try:
            t_ref = datetime.strptime(f"{l1[5:15]} {l1[16:26].strip()}", "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=UTC)
            c = l3.split()
            e = l5.split()
            m0 = float(e[10]) * 10.0 ** int(l4.split()[0])
            out.append({"name": l2[:16].strip(), "t_ref": t_ref.timestamp(), "lat_ref": float(l1[27:33]),
                        "lon_ref": float(l1[34:41]), "t_centroid": t_ref.timestamp() + float(c[1]),
                        "lat": float(c[3]), "lon": float(c[5]), "depth": float(c[7]), "depth_type": c[9],
                        "mw": mw_of_m0(m0), "planes": [tuple(map(float, e[11:14])), tuple(map(float, e[14:17]))]})
        except (ValueError, IndexError):
            continue
    return out


def wphase_final(det: dict) -> dict | None:
    """The final (latest) USGS W-phase moment tensor: centroid (the derived origin), Mww, both nodal planes."""
    mts = [p for p in _live(det["properties"]["products"].get("moment-tensor", []))
           if p.get("source") == "us" and str((p.get("properties") or {}).get("derived-magnitude-type")).lower() == "mww"]
    for p in sorted(mts, key=lambda p: -int(p["updateTime"])):
        q = p["properties"]
        vals = [_fnum(q.get(k)) for k in ("derived-latitude", "derived-longitude", "derived-depth",
                                          "derived-magnitude", "nodal-plane-1-strike", "nodal-plane-1-dip",
                                          "nodal-plane-1-rake", "nodal-plane-2-strike", "nodal-plane-2-dip",
                                          "nodal-plane-2-rake")]
        if any(v is None for v in vals):
            continue
        return {"lat": vals[0], "lon": vals[1], "depth": vals[2], "mw": vals[3],
                "planes": [tuple(vals[4:7]), tuple(vals[7:10])], "update_time_ms": int(p["updateTime"])}
    return None


def gcmt_match(origin_s: float, lat: float, lon: float, entries: list[dict]) -> dict | None:
    best = None
    for e in entries:
        dt = abs(e["t_ref"] - origin_s)
        near = dt <= MATCH_DT_S and _gc_km(lat, lon, e["lat_ref"], e["lon_ref"]) <= MATCH_KM
        if near and (best is None or dt < abs(best["t_ref"] - origin_s)):
            best = e
    return best


def _gc_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _circ_mean_deg(a: np.ndarray, w: np.ndarray) -> float:
    r = np.radians(a)
    return math.degrees(math.atan2(float(np.sum(w * np.sin(r))), float(np.sum(w * np.cos(r)))))


def ffm_solution(path: Path, pin: dict) -> dict | None:
    """A finite-fault model's moment centroid (slip x area weights, the rigidity taken uniform as in the synthetic
    world), the plane of its dominant segment (largest moment share) and its moment-weighted mean rake; Mw from the
    product's scalar moment."""
    subs = ffm.read_fsp(path)
    if not subs:
        return None
    w = np.array([s.slip_m * s.length_km * s.width_km for s in subs])
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    lat0, lon0 = subs[0].lat, subs[0].lon
    off = np.array([MS.offsets_km(lat0, lon0, s.lat, s.lon) for s in subs])
    lat, lon = MS.move_km(lat0, lon0, float(w @ off[:, 0]), float(w @ off[:, 1]))
    seg = np.array([s.segment for s in subs])
    top = max(set(seg.tolist()), key=lambda k: float(w[seg == k].sum()))
    m = seg == top
    strike = _circ_mean_deg(np.array([s.strike for s in subs])[m], w[m]) % 360.0
    dip = float(np.sum(w[m] * np.array([s.dip for s in subs])[m]) / w[m].sum())
    rake = _circ_mean_deg(np.array([s.rake for s in subs]), w)
    mw = mw_of_m0(pin["moment_dyne_cm"]) if pin.get("moment_dyne_cm") else pin.get("magnitude")
    if mw is None:
        return None
    return {"lat": lat, "lon": lon, "depth": float(w @ np.array([s.depth_km for s in subs])), "mw": float(mw),
            "plane": (strike, dip, rake), "n_segments": len(set(seg.tolist()))}


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def match_plane(planes: list[tuple], ref: tuple) -> tuple:
    """The nodal plane closest to a reference plane (strike and dip), as magstream matches moment tensors."""
    return min(planes, key=lambda p: abs(_wrap(p[0] - ref[0])) + abs(p[1] - ref[1]))


def solutions() -> list[dict]:
    pins = json.loads(SOURCES.read_text())
    entries: dict[str, dict] = {}
    for f in pins["gcmt"]["files"]:
        p = ROOT / f["path"]
        b = p.read_bytes()
        if sha256_bytes(b) != f["sha256"]:
            raise SystemExit(f"{p}: sha256 differs from its pin")
        for e in parse_ndk(b.decode("ascii", "replace")):
            entries.setdefault(e["name"], e)
    ffpins = {f["comcat_id"]: f for f in pins["ffm"]["files"]}
    out = []
    for ev in events():
        det = detail(ev)
        w = wphase_final(det)
        if w is None:
            continue
        rec = {"comcat_id": ev["comcat_id"], "place": ev.get("place"), "origin_s": ev["origin_ms"] / 1000.0,
               "W": w, "G": None, "F": None}
        g = gcmt_match(rec["origin_s"], ev["lat"], ev["lon"], list(entries.values()))
        if g is not None:
            rec["G"] = g
        pin = ffpins.get(ev["comcat_id"])
        if pin is not None:
            p = ROOT / pin["path"]
            if sha256_bytes(p.read_bytes()) != pin["sha256"]:
                raise SystemExit(f"{p}: sha256 differs from its pin")
            try:
                rec["F"] = ffm_solution(p, pin)
            except ValueError as e:
                rec["F_error"] = str(e)
        out.append(rec)
    return out


# ============================================================================================ fit: spreads

COORDS = ("north_km", "east_km", "depth_km", "strike", "dip", "rake", "mw")


def _point(sol: dict, plane: tuple) -> dict:
    return {"lat": sol["lat"], "lon": sol["lon"], "depth": sol["depth"], "mw": sol["mw"], "plane": plane}


def diff(a: dict, b: dict) -> dict:
    """a - b per coordinate (centroid offsets in km in b's tangent plane, angles wrapped)."""
    dn, de = MS.offsets_km(b["lat"], b["lon"], a["lat"], a["lon"])
    return {"north_km": dn, "east_km": de, "depth_km": a["depth"] - b["depth"],
            "strike": _wrap(a["plane"][0] - b["plane"][0]), "dip": a["plane"][1] - b["plane"][1],
            "rake": _wrap(a["plane"][2] - b["plane"][2]), "mw": a["mw"] - b["mw"]}


def complete_points(recs: list[dict]) -> list[dict]:
    """Events with all three solutions: each moment tensor's nodal plane matched to the finite-fault plane."""
    pts = []
    for r in recs:
        if r["G"] is None or r["F"] is None:
            continue
        ref = r["F"]["plane"]
        W = _point(r["W"], match_plane(r["W"]["planes"], ref))
        G = _point(r["G"], match_plane(r["G"]["planes"], ref))
        F = _point(r["F"], ref)
        thrust = THRUST_RAKE[0] <= W["plane"][2] <= THRUST_RAKE[1]
        pts.append({"comcat_id": r["comcat_id"], "W": W, "G": G, "F": F,
                    "shallow_thrust": bool(thrust and W["depth"] <= SHALLOW_KM),
                    "gcmt_depth_type": r["G"]["depth_type"]})
    return pts


def robust_var(x: np.ndarray) -> float:
    """(1.4826 MAD)^2 about the median: ComCat and GCMT hold a few gross outliers, and the layer is Gaussian."""
    x = np.asarray(x, float)
    return float((1.4826 * np.median(np.abs(x - np.median(x)))) ** 2) if x.size else float("nan")


def pair_vars(pts: list[dict]) -> dict:
    """Robust variance of every pair's differences per coordinate; north and east pooled into "horizontal_km"."""
    out = {}
    for a, b in (("W", "G"), ("W", "F"), ("G", "F")):
        d = [diff(p[a], p[b]) for p in pts]
        v = {k: robust_var(np.array([x[k] for x in d])) for k in COORDS}
        dn = np.array([x["north_km"] for x in d])
        de = np.array([x["east_km"] for x in d])
        v["horizontal_km"] = robust_var(np.concatenate([dn - np.median(dn), de - np.median(de)]))
        v["median"] = {k: float(np.median([x[k] for x in d])) for k in COORDS}
        out[a + b] = v
    return out


PLANE_FROM_WG = ("sd_strike", "sd_dip")
LAYER_COORDS = {"sd_horizontal_km": "horizontal_km", "sd_depth_km": "depth_km", "sd_strike": "strike",
                "sd_dip": "dip", "sd_rake": "rake", "sd_mw": "mw"}


def three_hat(v: dict) -> dict:
    """Each catalogue's own error variance from the three pairwise variances (independent errors):
    s_W^2 = (V_WG + V_WF - V_GF) / 2, and so on. A negative value means the data cannot separate that catalogue's
    error from the others' at this n."""
    out = {}
    for c in LAYER_COORDS.values():
        wg, wf, gf = v["WG"][c], v["WF"][c], v["GF"][c]
        out[c] = {"W": (wg + wf - gf) / 2.0, "G": (wg + gf - wf) / 2.0, "F": (wf + gf - wg) / 2.0}
    return out


def _sd(var: float) -> float:
    return math.sqrt(var) if var > 0 else 0.0


def population_stats(pts: list[dict], seed: int) -> dict:
    v = pair_vars(pts)
    th = three_hat(v)
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = {c: [] for c in LAYER_COORDS.values()}
    for _ in range(N_BOOT):
        idx = rng.integers(len(pts), size=len(pts))
        tb = three_hat(pair_vars([pts[i] for i in idx]))
        for c, b in boot.items():
            b.append(_sd(tb[c]["W"]))
    pairs = {k: {"sd": {c: round(_sd(x[c]), 4) for c in (*COORDS, "horizontal_km")},
                 "median": {c: round(m, 4) for c, m in x["median"].items()}} for k, x in v.items()}
    return {"n": len(pts), "pairs_robust": pairs,
            "three_cornered_hat_sd": {c: {k: round(_sd(x), 4) for k, x in th[c].items()} for c in th},
            "three_cornered_hat_var": {c: {k: round(x, 5) for k, x in th[c].items()} for c in th},
            "wphase_sd_bootstrap": {c: {"se": round(float(np.std(b, ddof=1)), 4),
                                        "q05": round(float(np.quantile(b, 0.05)), 4),
                                        "q95": round(float(np.quantile(b, 0.95)), 4)} for c, b in boot.items()}}


def cmd_fit(args) -> None:
    recs = solutions()
    pts = complete_points(recs)
    sub = [p for p in pts if p["shallow_thrust"]]
    st_all = population_stats(pts, 20261218)
    st_sub = population_stats(sub, 20261219)
    use, name = (st_sub, "shallow_thrust") if len(sub) >= MIN_N_SUBSET else (st_all, "all")
    layer = {k: round(use["three_cornered_hat_sd"][c]["W"], 4) for k, c in LAYER_COORDS.items()}
    # USGS finite-fault models take their fault plane from the W-phase nodal plane, so for strike and dip the W and F
    # errors are not independent and the three-cornered hat would understate the W-phase's: use the W-GCMT pair
    # alone, with equal error variances (sd(W - G) / sqrt 2).
    for k in PLANE_FROM_WG:
        layer[k] = round(use["pairs_robust"]["WG"]["sd"][LAYER_COORDS[k]] / math.sqrt(2.0), 4)
    n_fix = sum(p["gcmt_depth_type"].startswith("FIX") for p in (sub if name == "shallow_thrust" else pts))
    rep = {
        "version": VERSION, "decision": 15,
        "layer": layer,
        "layer_population": name,
        "lower_bound": True,
        "method": (
            "Three independent solutions per M >= 7 event (2014 on): the final USGS W-phase moment tensor, the GCMT "
            "centroid moment tensor and the USGS finite-fault model (moment centroid, dominant-segment plane, "
            "moment-weighted rake). Moment-tensor nodal planes are matched to the finite-fault plane. Pairwise "
            "differences give robust (MAD) variances V_WG, V_WF, V_GF per coordinate (north and east pooled); the "
            "three-cornered hat gives the W-phase's own error variance (V_WG + V_WF - V_GF) / 2, assuming the three "
            "solutions' errors are independent. The layer is that W-phase spread (ComCat's final solution is the "
            "W-phase one), taken from the shallow-thrust subset (rake 45-135 degrees on the matched plane, W-phase "
            f"centroid depth <= {SHALLOW_KM:.0f} km) when it has at least {MIN_N_SUBSET} events. Strike and dip "
            "are the exception: USGS finite-fault models take their plane from the W-phase nodal plane, so W and F "
            "share that error and the hat would understate it; for those two the layer is sd(W - G) / sqrt(2), the "
            "W-GCMT pair with equal error variances."),
        "lower_bound_note": (
            "Errors shared by all three solutions cancel in every difference: the 1-D Earth models, the station "
            "geometry, and the point-source or smooth-slip description of a heterogeneous rupture. The layer is "
            "therefore a lower bound on the error of ComCat's final solution against the true source. No inflation "
            "is applied: the tsunami-level check (final_error_check.json) measures what the lower bound leaves out, "
            "and the two are reported side by side rather than tuned to each other."),
        "n_events": {"with_wphase": len(recs), "with_gcmt": sum(r["G"] is not None for r in recs),
                     "with_ffm": sum(r["F"] is not None for r in recs), "complete": len(pts),
                     "shallow_thrust": len(sub), "gcmt_fixed_depth_in_layer_population": n_fix},
        "all": st_all, "shallow_thrust": st_sub,
        "inputs": {"events": "data/v2/magstream/events.json", "events_sha256": sha256_bytes(EVENTS.read_bytes()),
                   "sources": "data/v2/magstream/final_error_sources.json",
                   "sources_sha256": sha256_bytes(SOURCES.read_bytes())},
        "events": [{"comcat_id": p["comcat_id"], "shallow_thrust": p["shallow_thrust"],
                    **{f"{a}-{b}": {k: round(v, 3) for k, v in diff(p[a], p[b]).items()}
                       for a, b in (("W", "G"), ("W", "F"), ("G", "F"))}} for p in pts],
    }
    write_json(OUT, rep)
    log(f"layer ({name}, n={use['n']}): {layer} -> {OUT}")


# ============================================================================================ check (tsunami level)

# M1 on the cleaned first-wave metric (published.fw_peak_clean; post hoc, calibration only; docs/v2/hindcast.md):
# raw USGS finite faults on the megathrust events, one-way split by event; M1a's held-out DARTs with published sources
M1B_CLEAN = {"total": 0.62, "between": 0.47, "within": 0.45}
M1A_CLEAN = {"total": 0.20, "between": 0.00, "within": 0.20}
SIGMA_SRC = math.sqrt(M1B_CLEAN["total"] ** 2 - M1A_CLEAN["total"] ** 2)
SIGMA_SRC_WITHIN = math.sqrt(M1B_CLEAN["within"] ** 2 - M1A_CLEAN["within"] ** 2)
CHECK_SEED = 20261218
PEAK_MIN_M = 0.01                     # DARTs with a true first-wave peak of at least 1 cm
SNR_MIN = 10.0                        # the high-SNR subset: true first-wave peak >= 10 noise sigma
ZONE = "kuril_kamchatka"
M1_SUMMARY = ROOT / "data" / "v2" / "m1" / "residuals_m1a_summary.json"
CHECK_FORECASTS = ("released_with_layer", "released_without_layer", "true_point_source")
CHECK_WORLDS = ("no_discrepancy", "discrepancy", "discrepancy_and_noise")


def store_unit_rows(path: Path) -> dict[int, int] | None:
    with np.load(path) as z:
        if "units" not in z.files:
            return None
        units = [int(u) for u in z["units"]]
    return None if units == list(range(len(units))) else {u: j for j, u in enumerate(units)}


def median_rupture(pr, basis, mw: float, lat: float, lon: float, depth: float) -> tuple[np.ndarray, np.ndarray]:
    """The forecast source of a point solution: the prior's median rupture (Allen & Hayes length and width) on the
    basis, centred on the unit source nearest the solution's centroid, with uniform slip carrying the solution's
    moment (the prior's rigidity)."""
    from tsunamisim_v2 import faults, prior

    src = basis.sources
    d2 = (np.asarray(faults.gc_km(lat, lon, np.array([u.lat for u in src]), np.array([u.lon for u in src]))) ** 2
          + (np.array([u.depth_km for u in src]) - depth) ** 2)
    c0 = src[int(np.argmin(d2))]
    n_col = int(min(basis.n_cols, max(1, round(pr.median_length_km(mw) / pr.unit_length_km))))
    n_row = int(min(basis.n_rows, max(1, round(pr.median_width_km(mw) / pr.unit_width_km))))
    col0 = int(min(max(0, c0.col - (n_col - 1) // 2), basis.n_cols - n_col))
    row0 = int(min(max(0, c0.row - (n_row - 1) // 2), basis.n_rows - n_row))
    units = np.array([basis.index(r, c) for c in range(col0, col0 + n_col) for r in range(row0, row0 + n_row)])
    area = np.array([src[k].length_km * src[k].width_km for k in units]) * 1e6
    slip = prior.mw_to_m0(mw) / (float(pr.p["slip"]["rigidity_pa"]) * float(area.sum()))
    return units, np.full(units.size, slip)


def _series(store, unit_rows, units, slip) -> np.ndarray:
    """DART series (n_dart, minutes) of a source, dynamic part (the coseismic offset removed, as a bottom-pressure
    record has it and as the generator's discrepancy acts on it)."""
    rows = [unit_rows[int(u)] for u in units] if unit_rows is not None else [int(u) for u in units]
    eta = np.asarray(store.series_sparse(rows, slip, "dart"), np.float64)
    return eta - eta[:, :1]


def _series_kinematic(store, unit_rows, basis, sc, kin) -> np.ndarray:
    """``_series`` of a scenario with kinematic rupture timing (kinematic.py): each unit's dynamic series (its
    coseismic offset removed) delayed to its rupture onset and spread over the rise time, then summed."""
    from tsunamisim_v2 import kinematic

    if unit_rows is not None:
        raise SystemExit("kinematic truth needs a complete store (unit rows = basis indices)")
    u = [int(k) for k in sc.units]
    G = np.asarray(store.G["dart"][u], np.float64)
    G = G - G[..., :1]
    dt = float(store.t_s[1] - store.t_s[0])
    return kinematic.shifted_superposition(G, np.asarray(sc.slip_m, np.float64), kinematic.unit_onsets_s(basis, sc, kin),
                                           kin.rise_s, dt)


def fw_ratio(model: np.ndarray, obs: np.ndarray) -> float | None:
    """M1's cleaned first-wave ratio (published.fw_peak_clean) on a synthetic record: window [onset - 5, onset + 35]
    min around the model's onset (10 % of its 24-h maximum), the best shift |L| <= 5 min of the observed series, its
    baseline a line fitted to the hour before the shifted window (the window mean with fewer than 20 minutes), and
    peak |model| / peak |observed|. No despiking: a synthetic record has no spikes."""
    from tsunamisim_v2 import greens, inversion

    n_min = round(greens.COMPARE_HOURS * 60.0)
    _, on = greens.dart_window_peak(model, n_min)
    if on is None:
        return None
    w0, w1 = inversion.first_wave_window(on, n_min)
    lag, _, _ = inversion.best_shift(obs, model, w0, w1)
    o = obs[w0 + lag:w1 + lag + 1]
    m = model[w0:w1 + 1]
    p0, p1 = max(0, w0 + lag - 60), max(0, w0 + lag)
    if p1 - p0 >= 20:
        a, b = np.polyfit(np.arange(p0, p1), obs[p0:p1], 1)
        o = o - (a * np.arange(w0 + lag, w1 + lag + 1) + b)
    else:
        o = o - o.mean()
    po, pm = float(np.max(np.abs(o))), float(np.max(np.abs(m)))
    return pm / po if po > 0 and pm > 0 else None


def true_fw_peak(x: np.ndarray) -> float:
    """The true record's own first-wave peak (window around its own onset): used to select DARTs and their SNR."""
    from tsunamisim_v2 import greens, inversion

    n_min = round(greens.COMPARE_HOURS * 60.0)
    _, on = greens.dart_window_peak(x, n_min)
    if on is None:
        return 0.0
    w0, w1 = inversion.first_wave_window(on, n_min)
    return float(np.max(np.abs(x[w0:w1 + 1])))


def one_way(x: list[np.ndarray]) -> dict:
    """M1's log-ratio statistics (published.ratio_stats on the M1 branch), one array of ln(model / observed) per
    event: sigma_ln (sample form), median ratio, share within 20 %, and the one-way random-effects split by event
    (method of moments): sigma within (pooled variance about each event's mean, events with >= 2 DARTs) and sigma
    between (variance of the event means minus the within variance over the harmonic-mean DARTs per event, floored
    at 0)."""
    x = [np.asarray(v, np.float64) for v in x if len(v)]
    if not x:
        return {"n": 0}
    allx = np.concatenate(x)
    r = np.exp(allx)
    out = {"n": int(allx.size), "n_events": len(x), "median_ratio": round(float(np.median(r)), 4),
           "bias_exp_mean_ln": round(float(math.exp(allx.mean())), 4),
           "sigma_ln": round(float(allx.std(ddof=1)), 4) if allx.size > 1 else None,
           "share_within_20pct": round(float(np.mean((r >= 0.8) & (r <= 1.2))), 4)}
    ss = sum(float(np.sum((v - v.mean()) ** 2)) for v in x if v.size >= 2)
    dof = sum(v.size - 1 for v in x if v.size >= 2)
    s2w = ss / dof if dof else None
    out["sigma_within_event"] = round(math.sqrt(s2w), 4) if s2w is not None else None
    if len(x) >= 2:
        n_h = len(x) / float(sum(1.0 / v.size for v in x))
        s2b = float(np.var([v.mean() for v in x], ddof=1)) - (s2w or 0.0) / n_h
        out["sigma_between_event"] = round(math.sqrt(max(s2b, 0.0)), 4)
    return out


def _final_wphase(rows: list[dict]) -> dict | None:
    ww = [r for r in rows if r["source"] == "us" and r["product"] == "moment-tensor"
          and str(r["mag_type"]).lower() == "mww"]
    return ww[-1] if ww else None


def _rel(path: Path) -> str:
    """A path as written to a committed file: relative to the repo when inside it, else just its name."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return path.name


# ---------------------------------------------------------------- check variants (lead's decisions of 2026-12-19)
# (a) real records: each DART's record built as the season generator builds it (decision 4): a real 15-min record
#     from the real-day pool, the 1-min AR(2) noise and the seismic trigger of dartsim.emulate, the discrepancy on the
#     dynamic part; then scored exactly as M1 scores a real record (metrics.dart_compare usability, published.
#     fw_peak_clean on metrics.dart_observed_series).
# (b) forecast geometry: the released W-phase's Allen & Hayes rectangle at its centroid with its strike, dip and rake
#     (the shallower nodal plane, as M1's wphase_plane: scripts/v2_m1ps.rectangle), run directly by the solver on the
#     store's grid and settings, not projected on the truth's basis.

REAL_WORLD = "discrepancy_and_real_record"
PLANE_FORECAST = "released_wphase_plane"
N_COMPARE = 1441                      # M1's runs: 24 h at 1 min
PLANE_CACHE = ROOT / "raw" / "v2" / "check_plane"


def shallower_plane(strike: float, dip: float, rake: float) -> tuple[float, float, float]:
    """The shallower-dipping nodal plane of a double couple (M1's wphase_plane rule)."""
    a = MS.aux_plane(strike, dip, rake)
    return (strike, dip, rake) if dip <= a[1] else a


def plane_source(rel: dict) -> tuple[list, dict]:
    """M1's W-phase-plane forecast (scripts/v2_m1ps.rectangle) of a released Mww row: uniform slip on the Allen &
    Hayes median rectangle at the row's centroid, on its shallower nodal plane with that plane's rake, kept between
    5 and 60 km depth, as patches of at most 10 km."""
    import v2_m1ps as P

    st, dp, rk = shallower_plane(float(rel["strike"]), float(rel["dip"]), float(rel["rake"]))
    return P.rectangle(float(rel["mag"]), float(rel["lat"]), float(rel["lon"]), float(rel["depth_km"]), st, dp, rk)


def _plane_key(cfg_key: dict, sfs: list) -> str:
    rows = [[round(float(getattr(s, k)), 6) for k in ("lat", "lon", "depth_km", "slip_m", "rake", "strike", "dip",
                                                       "length_km", "width_km")] for s in sfs]
    return hashlib.sha256(json.dumps({"cfg": cfg_key, "sfs": rows}, sort_keys=True).encode()).hexdigest()[:24]


_PW: dict = {}


def _plane_init(cfg_dict: dict, receivers: list[dict]) -> None:
    from tsunamisim_v2 import greens

    _PW.update(cfg=greens.GreensConfig(**cfg_dict), rec=receivers, model=None)


def _plane_job(item: tuple[str, list[dict], str]) -> tuple[str, float]:
    """One direct run of a rectangle forecast: the DART receivers' 24-h series, cached as float32."""
    from tsunamisim_v2 import ffm as F
    from tsunamisim_v2 import greens, hindcast

    key, sfs, out = item
    t0 = time.time()
    cfg = _PW["cfg"]
    if _PW["model"] is None:
        _PW["model"] = greens.make_model(cfg, 1, 8)
    model = _PW["model"]
    eta0 = hindcast.initial_condition([F.Subfault(**d) for d in sfs], model.grid, cfg.hindcast_config())
    _, series, _ = greens.run_source(model, eta0, _PW["rec"], cfg.hours, cfg.out_dt_s)
    p = Path(out)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez(tmp, eta=np.asarray(series, np.float32))
    tmp.replace(p)
    return key, time.time() - t0


class PlaneRuns:
    """Direct solver runs of the W-phase-plane forecasts on the store's grid and settings (24 h), cached under
    raw/v2/check_plane/<store tag>/ by a hash of the settings and the rectangle."""

    def __init__(self, store_path: Path, store_ids: list[str]):
        from dataclasses import asdict

        from tsunamisim_v2 import greens, hindcast

        tag = store_path.parent.name
        man_path = greens.DATA_GREENS / f"{tag}_manifest.json"
        if not man_path.exists():
            raise SystemExit(f"--plane-forecast needs the store's manifest ({_rel(man_path)})")
        man = json.loads(man_path.read_text())
        c = dict(man["config"])
        c["grid_path"] = c.get("grid_path") or str(hindcast.DEFAULT_GRID)
        c["hours"] = (N_COMPARE - 1) / 60.0          # 24 h, M1's run length
        self.cfg = greens.GreensConfig(**c)
        if greens.sha256_file(self.cfg.grid_path) != man["grid_sha256"]:
            raise SystemExit(f"{self.cfg.grid_path}: not the store's grid")
        rec = json.loads((ROOT / man["receivers"]["path"]).read_text())["receivers"]
        self.receivers = [r for r in rec if r["kind"] == "dart"]
        if [r["id"] for r in self.receivers] != list(store_ids):
            raise SystemExit("the receivers file's DARTs are not the store's")
        key = asdict(self.cfg)
        key.pop("grid_path")
        self.cfg_key = {"solver": hindcast.SOLVER_VERSION, "config": key, "grid_sha256": man["grid_sha256"],
                        "receivers": greens.receivers_hash(self.receivers)}
        self.dir = PLANE_CACHE / tag
        self.manifest = {"path": _rel(man_path), "sha256": hashlib.sha256(man_path.read_bytes()).hexdigest()}
        self.timing: list[float] = []

    def path(self, sfs: list) -> Path:
        return self.dir / f"{_plane_key(self.cfg_key, sfs)}.npz"

    def run(self, todo: list[list], workers: int) -> None:
        import multiprocessing as mp
        from dataclasses import asdict

        self.dir.mkdir(parents=True, exist_ok=True)
        items, seen = [], set()
        for sfs in todo:
            p = self.path(sfs)
            if p.exists() or p.name in seen:
                continue
            seen.add(p.name)
            items.append((p.stem, [asdict(s) for s in sfs], str(p)))
        log(f"plane forecasts: {len(items)} direct runs to do of {len(todo)} ({workers} workers)")
        if not items:
            return
        t0 = time.time()
        with mp.get_context("fork").Pool(workers, initializer=_plane_init,
                                         initargs=(asdict(self.cfg), self.receivers)) as pool:
            for n, (_, dt) in enumerate(pool.imap_unordered(_plane_job, items), 1):
                self.timing.append(dt)
                if n % 25 == 0 or n == len(items):
                    log(f"plane forecasts: {n}/{len(items)} ({time.time() - t0:.0f} s wall, {dt:.0f} s per run)")

    def series(self, sfs: list) -> np.ndarray:
        with np.load(self.path(sfs)) as z:
            return np.asarray(z["eta"], np.float64)


class RealRecords:
    """The season generator's DART records (scripts/v2_generate_season.py, step 3b) on a real day of the pool, for
    the check: the generator's RealDays and position rules, dartsim.emulate with the generator's noise and seismic
    models. ``raw_root`` holds raw/v2/realdays/dart (read only)."""

    def __init__(self, raw_root: Path, store, receivers_path: Path):
        import v2_generate_season as G

        from tsunamisim_v2 import oracle as O

        inp = G.DEFAULT_INPUTS
        self.G, self.O = G, O
        self.pool = G.RealDays(inp["stations"], inp["pool"])
        dart_dir = Path(raw_root) / "raw" / "v2" / "realdays" / "dart"
        if not dart_dir.is_dir():
            raise SystemExit(f"{dart_dir}: no real-day DART files")
        self.pool.RD.FD.RAW = dart_dir
        self.noise = json.loads(Path(inp["dart_noise"]).read_text())
        self.seismic = json.loads(Path(inp["dart_seismic"]).read_text())
        rec = json.loads(Path(receivers_path).read_text())["receivers"]
        self.rmap = {"dart_ids": {rid: k for k, rid in enumerate(store.ids["dart"])}, "receivers": rec}
        self.inputs = {k: {"path": _rel(inp[k]), "sha256": hashlib.sha256(Path(inp[k]).read_bytes()).hexdigest()}
                       for k in ("stations", "pool", "dart_noise", "dart_seismic")}
        self.inputs["raw_dart_dir"] = "raw/v2/realdays/dart (" + Path(raw_root).name + ")"

    def records(self, i: int, sc, truth: np.ndarray, t_s: np.ndarray, dp) -> tuple[float, dict]:
        """(origin, {store row: (record, truth-usable dart_compare row)}) of event i: a pool block and an origin minute
        (stream [CHECK_SEED, i, 5]), every pool DART with a receiver, a day of 15-min data before the origin and a
        usable record when scored against the truth itself (M1's DART set: usable under a good model)."""
        from tsunamisim_core import dart as D1
        from tsunamisim_v2 import dartsim, faults
        from tsunamisim_v2 import discrepancy as Dz
        from tsunamisim_v2 import eventdir as E
        from tsunamisim_v2 import metrics as M

        G = self.G
        rr = np.random.Generator(np.random.PCG64([CHECK_SEED, i, 5]))
        b = int(rr.integers(len(self.pool.blocks)))
        minute = int(rr.integers(5 * 1440))
        origin = self.pool.block_start(self.pool.blocks[b]) + 60.0 * minute
        out = {}
        for meta in sorted(self.pool.darts, key=lambda m: m["station"]):
            st = meta["station"]
            pos = G.dart_position(meta, origin)
            if pos is None:
                continue
            row = self.O.dart_receiver(self.rmap, st, pos[0], pos[1])
            if row is None or row in out:
                continue
            x = truth[row]
            if float(np.max(np.abs(x[:N_COMPARE]))) < 1e-3:
                continue
            bg = self.pool.dart_background(st, origin - D1.WINDOW_BEFORE_S - dartsim.HISTORY_S - 2 * 3600.0,
                                           origin + D1.WINDOW_AFTER_S + 6 * 3600.0)
            if sum(1 for t, _ in bg if origin - D1.WINDOW_BEFORE_S <= t < origin) < 96:
                continue
            sd = int(sha256_bytes(f"check-dart|{i}|{st}".encode())[:15], 16)
            xd = Dz.apply(x, Dz.draw(np.random.Generator(np.random.PCG64(sd)), x, dp))
            dist = float(faults.gc_km(sc.hypo_lat, sc.hypo_lon, pos[0], pos[1]))
            nm = self.noise["stations"].get(st) or self.noise["pooled"]
            built = dartsim.emulate(origin, dist, sc.mw, bg, origin + t_s, xd, nm, self.seismic, sd)
            if not built["samples"]:
                continue
            rec = E.dart_doc("check", D1.iso(origin), meta, pos[0], pos[1], built, D1.LATENCY_S)
            rec["distance_km"] = dist
            ok = M.dart_compare(rec, t_s[:N_COMPARE], x[:N_COMPARE], origin)
            if ok.get("status") == "ok":
                out[row] = (rec, ok)
        return origin, out

    @staticmethod
    def score(rec: dict, f: np.ndarray, t_s: np.ndarray, origin: float) -> tuple[float | None, bool]:
        """M1's row for one forecast series: (fw_peak_clean ratio, SNR >= 10) if the record is usable under the
        forecast (metrics.dart_compare), else (None, False)."""
        from tsunamisim_v2 import metrics as M
        from tsunamisim_v2 import published

        d = M.dart_compare(rec, t_s[:N_COMPARE], f[:N_COMPARE], origin)
        if d.get("status") != "ok":
            return None, False
        obs, _ = M.dart_observed_series(rec, origin, N_COMPARE)
        r = published.fw_peak_clean(obs, f[:N_COMPARE], int(d["model_onset_min"]))
        q = r.get("fwc_ratio")
        snr = bool(q and d.get("obs_noise_m") and r["fwc_obs_peak_m"] >= SNR_MIN * d["obs_noise_m"])
        return q, snr


def cmd_check(args) -> None:
    """Check (b) of decision 15, continued: in the synthetic world, the DART first-wave log-ratio of a forecast from
    the released solution against the record, on M1's cleaned metric, in three worlds: the true series
    (no_discrepancy), the series with the generator's station discrepancy (discrepancy), and that plus white noise
    at a level drawn from M1a's held-out DARTs (discrepancy_and_noise). Targets: with the discrepancy, M1b's spread
    (raw USGS, megathrust, cleaned: total, between, within); without it, sqrt(sigma_M1b^2 - sigma_M1a^2) both cleaned.
    The forecast is a POINT source (the released W-phase's Mw and centroid through the prior's median rupture, uniform
    slip), not a finite fault as in M1b: its own shape error adds to the spread (true_point_source shows how much)."""
    from tsunamisim_v2 import discrepancy as Dz
    from tsunamisim_v2 import faults, greens, prior
    from tsunamisim_v2 import oracle as O

    store_path = Path(args.store)
    store = greens.GreensStore(store_path, kinds=("dart",))
    if abs(float(store.t_s[1] - store.t_s[0]) - 60.0) > 1e-9:
        raise SystemExit("the check needs a 1-min store (the discrepancy lives on the 1-min lattice)")
    unit_rows = store_unit_rows(store_path)
    basis = faults.load_basis(args.zone)
    pr = prior.Prior(prior.load_params(args.zone), basis)
    # optional: the truth drawn from a prior variant (its source law, and its kinematic block's rupture timing). The
    # forecasts keep the zone's prior (median rupture) and stay instantaneous
    truth_params = prior.load_params(args.truth_params) if args.truth_params else None
    pt = pr if truth_params is None else prior.Prior(truth_params, basis)
    from tsunamisim_v2 import kinematic
    ms = json.loads((DATA / "params.json").read_text())
    layer = json.loads(OUT.read_text())["layer"]
    disc_path = Path(args.discrepancy)
    dp = Dz.load_params(disc_path)["dart"]
    if not dp.on():
        raise SystemExit(f"{disc_path}: the DART discrepancy is off")
    m1_path = Path(args.m1_summary)
    noise = np.array(sorted(float(d["noise_sigma_m"]) for d in json.loads(m1_path.read_text())["darts"]))
    on_store = (lambda us: True) if unit_rows is None else (lambda us: all(int(u) in unit_rows for u in us))
    forecasts = CHECK_FORECASTS + ((PLANE_FORECAST,) if args.plane_forecast else ())
    worlds = CHECK_WORLDS + ((REAL_WORLD,) if args.realdays_root else ())
    lr = {(f, w, sub): [] for f in forecasts for w in worlds for sub in ("all", "snr_ge_10")}
    lr_mw = {(f, w, band): [] for f in forecasts for w in worlds for band in MW_BANDS}
    events_used, skipped = [], {"no_wphase": 0, "forecast_off_store": 0, "no_dart_above_1cm": 0}

    def event(i: int):
        """The truth scenario and the released solutions of synthetic event i (None: no prior draw on the store)."""
        for attempt in range(MAX_PRIOR_ATTEMPTS_CHECK):
            sc = pt.scenario(CHECK_SEED + attempt, i)
            if on_store(sc.units):
                break
        else:
            return None
        u = np.asarray(sc.units, np.int64)
        s = np.asarray(sc.slip_m, np.float64)
        geom = O.source_geometry(basis, u, s)
        scen = O.magstream_scenario(sc.mw, (sc.hypo_lat, sc.hypo_lon, sc.hypo_depth_km), geom, 0.0)
        rng = np.random.Generator(np.random.PCG64([CHECK_SEED, i, 3]))
        final, _ = MS.final_solution(scen, layer, rng)
        seed = int(sha256_bytes(f"check|{i}".encode())[:15], 16)
        rel_l = _final_wphase(MS.sample(final, ms, seed))
        rel_0 = _final_wphase(MS.sample(scen, ms, seed))
        return sc, attempt, u, s, geom, rel_l, rel_0

    planes = None
    if args.plane_forecast:
        planes = PlaneRuns(store_path, store.ids["dart"])
        todo = []
        for i in range(args.n):
            ev = event(i)
            if ev is not None and ev[5] is not None and ev[6] is not None:
                todo.append(plane_source(ev[5])[0])
        planes.run(todo, args.workers)
    real = None
    if args.realdays_root:
        man = json.loads((greens.DATA_GREENS / f"{store_path.parent.name}_manifest.json").read_text())
        real = RealRecords(Path(args.realdays_root), store, ROOT / man["receivers"]["path"])
    plane_meta = []
    for i in range(args.n):
        ev = event(i)
        if ev is None:
            continue
        sc, attempt, u, s, geom, rel_l, rel_0 = ev
        kin = None if truth_params is None else kinematic.draw(truth_params, CHECK_SEED + attempt, i, sc.m0_nm)
        truth = _series(store, unit_rows, u, s) if kin is None else _series_kinematic(store, unit_rows, basis, sc, kin)
        tpk = np.array([true_fw_peak(x) for x in truth])
        use = np.flatnonzero(tpk >= PEAK_MIN_M)
        if not use.size:
            skipped["no_dart_above_1cm"] += 1
            continue
        if rel_l is None or rel_0 is None:
            skipped["no_wphase"] += 1
            continue
        cands = {"released_with_layer": (rel_l["mag"], rel_l["lat"], rel_l["lon"], rel_l["depth_km"]),
                 "released_without_layer": (rel_0["mag"], rel_0["lat"], rel_0["lon"], rel_0["depth_km"]),
                 "true_point_source": (sc.mw, *geom["centroid"])}
        srcs = {k: median_rupture(pr, basis, *v) for k, v in cands.items()}
        if not all(on_store(us) for us, _ in srcs.values()):
            skipped["forecast_off_store"] += 1
            continue
        # the records: each DART's discrepancy and noise level from the event's own stream (shared by all forecasts)
        rd = np.random.Generator(np.random.PCG64([CHECK_SEED, i, 4]))
        obs, snr_ok = {w: [] for w in CHECK_WORLDS}, []
        for j in use:
            xd = Dz.apply(truth[j], Dz.draw(rd, truth[j], dp))
            sig = float(rd.choice(noise))
            obs["no_discrepancy"].append(truth[j])
            obs["discrepancy"].append(xd)
            obs["discrepancy_and_noise"].append(xd + rd.normal(0.0, sig, xd.size))
            snr_ok.append(tpk[j] >= SNR_MIN * sig)
        snr_ok = np.array(snr_ok)
        fser = {k: _series(store, unit_rows, us, sl) for k, (us, sl) in srcs.items()}
        if planes is not None:
            sfs, pm = plane_source(rel_l)
            x = planes.series(sfs)
            fser[PLANE_FORECAST] = x - x[:, :1]
            plane_meta.append({k: pm[k] for k in ("width_cut", "centre_moved_km")} | {"dip": pm["dip"]})
        if real is not None:
            origin, recs = real.records(i, sc, truth, store.t_s, dp)
        for k, f in fser.items():
            if real is not None:
                rows = sorted(recs)
                sv = [real.score(recs[j][0], f[j], store.t_s, origin) for j in rows]
                v = np.array([q if q else np.nan for q, _ in sv])
                ok = np.isfinite(v) & (v > 0)
                hi = np.array([b for _, b in sv], bool)
                lr[(k, REAL_WORLD, "all")].append(np.log(v[ok]))
                lr[(k, REAL_WORLD, "snr_ge_10")].append(np.log(v[ok & hi]))
                for band, (lo, hi_) in MW_BANDS.items():
                    if lo <= sc.mw < hi_:
                        lr_mw[(k, REAL_WORLD, band)].append(np.log(v[ok]))
            for w in CHECK_WORLDS:
                v = np.array([fw_ratio(f[j], o) or np.nan for j, o in zip(use, obs[w], strict=True)])
                ok = np.isfinite(v) & (v > 0)
                lr[(k, w, "all")].append(np.log(v[ok]))
                lr[(k, w, "snr_ge_10")].append(np.log(v[ok & snr_ok]))
                for band, (lo, hi) in MW_BANDS.items():
                    if lo <= sc.mw < hi:
                        lr_mw[(k, w, band)].append(np.log(v[ok]))
        events_used.append(round(float(sc.mw), 3))
    dry = unit_rows is not None
    out = {"version": VERSION, "label": ("DRY RUN, partial store: " if dry else "") + f"{store.n_src} unit sources",
           "store": _rel(store_path), "store_sha256": hashlib.sha256(store_path.read_bytes()).hexdigest(),
           "layer": layer,
           "discrepancy": {"path": _rel(disc_path), "sha256": hashlib.sha256(disc_path.read_bytes()).hexdigest(),
                           "dart": dp.to_json()},
           "noise": {"from": _rel(m1_path), "sha256": hashlib.sha256(m1_path.read_bytes()).hexdigest(),
                     "what": "white noise, sigma drawn per DART from M1a's held-out DARTs' noise sigma",
                     "sigma_m_quantiles": [round(float(q), 5) for q in np.quantile(noise, (0.1, 0.5, 0.9))]},
           "forecast": ("POINT source: the released W-phase's Mw and centroid through the prior's median rupture "
                        "(uniform slip). M1b uses USGS finite faults, so this forecast carries more shape error"),
           "metric": "M1's cleaned first-wave ratio (published.fw_peak_clean), forecast / record, dynamic part",
           "targets": {
               "with_discrepancy": {**M1B_CLEAN, "from": "M1b raw USGS, megathrust, cleaned first-wave metric"},
               "without_discrepancy": {
                   "total": round(SIGMA_SRC, 3), "within": round(SIGMA_SRC_WITHIN, 3),
                   "between": round(math.sqrt(max(0.0, M1B_CLEAN["between"] ** 2 - M1A_CLEAN["between"] ** 2)), 3),
                   "from": "sqrt(sigma_M1b^2 - sigma_M1a^2), M1b raw USGS megathrust and M1a held-out, both cleaned"},
               "note": ("M1a's 0.20 holds propagation, noise and the published sources' own error, so it is an upper "
                        "bound for propagation: the 'without' target is a lower bound for source error")},
           "n_events": len(events_used), "skipped": skipped,
           "mw": {"min": min(events_used, default=None), "median": float(np.median(events_used)) if events_used
                  else None, "max": max(events_used, default=None)},
           "dart_peak_min_m": PEAK_MIN_M, "snr_min": SNR_MIN, "spreads": {}}
    m1ps = ROOT / "data" / "v2" / "m1" / "pointsource" / "results.json"
    if m1ps.exists():
        lines = json.loads(m1ps.read_text())["lines"]
        out["targets"]["point_source_m1"] = {
            "from": _rel(m1ps), "sha256": hashlib.sha256(m1ps.read_bytes()).hexdigest(),
            "note": "M1's point-source forecasts on the real DARTs of M1b's 11 megathrust events, all usable DARTs: "
                    "slab_like against released_with_layer (the basis plane), wphase_plane against "
                    f"{PLANE_FORECAST}",
            **{k: {sub: {q: lines[f"point_source_{k}"]["all_usable"][sub][q]
                         for q in ("n", "n_events", "median_ratio", "sigma_ln", "sigma_between_event",
                                   "sigma_within_event")} for sub in ("all_darts", "snr_ge_10")}
               for k in ("slab_like", "wphase_plane")}}
    if planes is not None:
        out["plane_forecast"] = {
            "what": ("the released W-phase (with the layer): Allen & Hayes median rectangle at its centroid, on its "
                     "shallower nodal plane with that plane's rake, 5-60 km depth, patches <= 10 km, uniform slip, "
                     "mu 4e10 (scripts/v2_m1ps.rectangle, M1's wphase_plane); Okada vertical, no Kajiura, "
                     "instantaneous; a direct solver run on the store's grid and settings, 24 h"),
            "settings": planes.cfg_key, "store_manifest": planes.manifest, "cache": _rel(planes.dir),
            "n": len(plane_meta), "share_width_cut": round(float(np.mean([m["width_cut"] for m in plane_meta])), 3)
            if plane_meta else None,
            "dip_deg_quantiles": [round(float(q), 1) for q in np.quantile([m["dip"] for m in plane_meta],
                                                                          (0.1, 0.5, 0.9))] if plane_meta else None}
    if real is not None:
        out["real_record"] = {
            "what": ("the season generator's DART record (decision 4): a real day of the pool (block and minute from "
                     "stream [CHECK_SEED, i, 5]), the station's real 15-min record, dartsim.emulate (1-min AR(2) "
                     "noise, seismic trigger, event mode, V1's release), the discrepancy on the dynamic part; scored "
                     "as M1 scores a real record: metrics.dart_compare usability under the truth and under the "
                     "forecast, published.fw_peak_clean on metrics.dart_observed_series, SNR >= 10 as M1 "
                     "(fw observed peak >= 10 x pre-origin noise)"),
            "inputs": real.inputs}
    if truth_params is not None:
        tp = Path(args.truth_params)
        tp = tp if tp.suffix else prior.params_path(str(args.truth_params))
        out["truth_prior"] = {"params": _rel(tp), "sha256": hashlib.sha256(tp.read_bytes()).hexdigest(),
                               "prior_version": truth_params["prior_version"],
                               "kinematic": truth_params.get("kinematic", {}).get("enabled", False)}
    for (k, w, sub), xs in lr.items():
        out["spreads"].setdefault(k, {}).setdefault(w, {})[sub] = one_way(xs)
    out["spreads_by_mw"] = {"bands": {b: list(v) for b, v in MW_BANDS.items()}, "darts": "all"}
    for (k, w, band), xs in lr_mw.items():
        out["spreads_by_mw"].setdefault(k, {}).setdefault(w, {})[band] = one_way(xs)
    write_json(Path(args.out) if args.out else CHECK_OUT, out)
    if planes is not None and planes.timing:          # timing goes to the log, not the file (the file is a pure function)
        log(f"plane forecasts: {len(planes.timing)} direct runs, median {np.median(planes.timing):.0f} s per run")
    short = {k: {w: {sub: {q: v.get(q) for q in ("n", "sigma_ln", "sigma_between_event", "sigma_within_event",
                                                    "median_ratio")} for sub, v in d.items()}
                 for w, d in dd.items()} for k, dd in out["spreads"].items()}
    log(json.dumps({"label": out["label"], "n_events": out["n_events"], "skipped": skipped, "spreads": short}))


MAX_PRIOR_ATTEMPTS_CHECK = 2000
MW_BANDS = {"mw_lt_8": (0.0, 8.0), "mw_8_to_8.5": (8.0, 8.5), "mw_ge_8.5": (8.5, 10.0), "mw_ge_8": (8.0, 10.0)}


# ============================================================================================ CLI

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["fetch", "fit", "check"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--store", default=str(ROOT / "raw" / "v2" / "dryrun" / "greens_dry.npz"),
                    help="check: a packed Green's-function store (a dry-run sub-store is labelled as such)")
    ap.add_argument("--n", type=int, default=300, help="check: synthetic events")
    ap.add_argument("--discrepancy", default=str(ROOT / "data" / "v2" / "discrepancy" / "discrepancy.json"),
                    help="check: the station-discrepancy parameters (decision 15, continued)")
    ap.add_argument("--m1-summary", default=str(M1_SUMMARY),
                    help="check: M1's residual summary (residuals_m1a_summary.json), for the DART noise levels")
    ap.add_argument("--zone", default=ZONE, help="check: basis and prior (kuril_kamchatka_r14 for the 4' store)")
    ap.add_argument("--out", default="", help="check: output JSON (default data/v2/magstream/final_error_check.json)")
    ap.add_argument("--realdays-root", default="",
                    help="check: a checkout holding raw/v2/realdays/dart (read only): adds the real-record world")
    ap.add_argument("--plane-forecast", action="store_true",
                    help="check: adds the W-phase-plane forecast (direct solver runs, cached in raw/v2/check_plane)")
    ap.add_argument("--workers", type=int, default=6, help="check: processes for the direct runs")
    ap.add_argument("--truth-params", default="",
                    help="check: a prior params file (or name) the truth is drawn from, with its kinematic block's "
                         "rupture timing if on (default: the zone's prior, instantaneous); forecasts keep the zone's")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "fit": cmd_fit, "check": cmd_check}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
