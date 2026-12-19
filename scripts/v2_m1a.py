#!/usr/bin/env python3
"""V2 M1a (the solver test, gated) and M1b (source scatter, reported) -- docs/v2/PLAN.md decision 10,
docs/v2/hindcast.md round 4.

M1a runs the solver from published, tsunami-constrained sources (tsunamisim_v2.published) and checks DART first-wave
peaks, far-field arrivals and tide gauges. M1b measures how well raw USGS sources and our round-3 2-3-DART inversion
predict held-out DART first waves: its spread is the source-error model of the synthetic prior.

Steps (outputs under runs/v2/, git-ignored):

  fetch   re-verify only (runs read the bundled copies in data/v2/published/): download every pinned URL of
          data/v2/hindcast/published_sources.json (build User-Agent) into raw/v2/published/, check the SHA-256 of
          each file and zip member, and that the bundled copies match
  check   per source: subfaults, moment, max slip, peak uplift and subsidence (Okada on a 0.02 deg grid and the 4'
          initial condition actually used), against the paper's stated values -> runs/v2/m1/m1a_sources.json
  run     24-h 4' runs of every source (and the no-horizontal-term variant of sources that use it)
          -> runs/v2/hindcast/<tag>_pub[_hzall][_kin]/<source id>/
          ladder switches (round-4 diagnosis): --kajiura, --horizontal-all, --kinematic; --grid for 2'
  gate    the M1a gate -> runs/v2/m1/m1a.json, m1a.md (also printed); with ladder switches m1a_<tag>.json, and
          --dispersion applies the far-field dispersion phase correction to the modelled DART series (_disp)
  m1b     held-out first-wave log-ratio statistics of the raw-USGS and round-3 lines -> runs/v2/m1/m1b.json, .md
          (plus the cleaned-record metric on the same rows, post hoc, for calibration only)
  residuals  per-station residual series of the M1a baseline runs (held-out DARTs, gate gauges, far-field arrivals)
          -> runs/v2/m1/residuals_m1a.npz and data/v2/m1/residuals_m1a_summary.json (calibration, not a gate)
  all     every step in order

M1a bars (decision 10, fixed 2026-12-18 before any result): DART first-wave peaks (window onset -5..+35 min, per-DART
shift |L| <= 5 min for the window only) at least 2/3 within 20 % and median ratio in [0.8, 1.25], all DARTs pooled
(in-sample and held-out also reported apart); far-field (> 1500 km) arrivals within 3 % for at least 80 %; gauges
Aida K in [0.8, 1.25] and kappa <= 2.0 with leave-one-event-out site factors; at least 4 events.

Example (box): python -I scripts/v2_m1a.py all --workers 8 --threads 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import v2_m1 as m1

from tsunamisim_v2 import ffm, hindcast, inversion, metrics, published, sitefactor

UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
MIN_EVENTS_M1A = 4
# M1b: an event is "megathrust" when its USGS model's slip-weighted mean rake is within 30 deg of pure thrust
MEGATHRUST_RAKE_TOL = 30.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def write_json(path: Path, obj) -> None:
    m1.write_json(path, obj)


def _f(x, fmt="{:.2f}"):
    return m1._f(x, fmt)


# ------------------------------------------------------------------ fetch

def cmd_fetch() -> None:
    """Re-verify the pins against the sources. Runs never need this: they read the bundled copies in
    data/v2/published/. Downloads each pinned URL into raw/v2/published/ (a cache, never data/), checks its SHA-256,
    checks the archive members' SHA-256, and checks that every bundled copy matches its pin and the source."""
    bad = []
    for src in published.load_sources():
        for f in src["files"]:
            if "url" in f:
                p = published.cache_path(f)
                if not (p.exists() and published.sha256_file(p) == f["sha256"]):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    req = urllib.request.Request(f["url"], headers={"User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        p.write_bytes(r.read())
                    time.sleep(0.5)
                got = published.sha256_file(p)
            else:
                zp = published.cache_path(published.file_entry(src, f["from_zip"]))
                with zipfile.ZipFile(zp) as zf:
                    got = hashlib.sha256(zf.read(f["member"])).hexdigest()
            if got != f["sha256"]:
                bad.append(f"{src['id']}: {f['name']} from the source has sha256 {got}, pin {f['sha256']}")
            if f.get("bundled"):
                have = published.sha256_file(ROOT / f["path"])
                if have != f["sha256"]:
                    bad.append(f"{src['id']}: bundled {f['path']} has sha256 {have}, pin {f['sha256']}")
            log(f"fetch {src['id']}: {f['name']} {'matches' if got == f['sha256'] else 'DIFFERS'}")
    if bad:
        raise SystemExit("fetch: pins not reproduced:\n  " + "\n  ".join(bad))
    log("fetch: every pin reproduced from its source, and every bundled copy matches")


# ------------------------------------------------------------------ sources

@dataclass(frozen=True)
class Opts:
    """Solver-upgrade ladder switches (docs/v2/hindcast.md, round 4 diagnosis). The Kajiura filter lives in the
    HindcastConfig (``kajiura``, tag ``_kj``); these two are per-source choices of M1a."""
    horizontal_all: bool = False     # the horizontal-motion term on every slip source, not only where its authors used it
    kinematic: bool = False          # rupture timing: the FSP's TRUP/RISE, or the paper's rupture front (``kinematic``)
    dispersion: bool = False         # gate only: far-field dispersion phase correction of the modelled DART series

    def suffix(self) -> str:
        return ("_hzall" if self.horizontal_all else "") + ("_kin" if self.kinematic else "")


OPTS = Opts()


def run_tag(cfg: hindcast.HindcastConfig, opts: Opts = OPTS) -> str:
    return f"{cfg.tag()}_pub{opts.suffix()}"


def source_dir(src: dict, cfg: hindcast.HindcastConfig, opts: Opts = OPTS) -> Path:
    """The run directory of a source under the ladder switches, dropping the switches that do not change it (so an
    unchanged source is run once and shared): the Kajiura filter and the horizontal term touch slip sources only,
    --horizontal-all only those whose authors did not use the term, --kinematic only sources with rupture timing."""
    fsp = src["kind"] == "fsp"
    timed = fsp and (bool(src.get("kinematic")) or any(s.t_rup_s > 0 for s in published.subfaults(src)))
    eff = Opts(horizontal_all=opts.horizontal_all and fsp and not src.get("horizontal"),
               kinematic=opts.kinematic and timed)
    return m1.OUT_H / run_tag(replace(cfg, kajiura=cfg.kajiura and fsp), eff) / src["id"]


def variants() -> list[dict]:
    """Every source to run: the manifest's sources, plus a no-horizontal-term variant of those that use the term
    (sensitivity, not gated)."""
    out = []
    for s in published.load_sources():
        if s["role"] == "prospective":   # run by scripts/v2_m1p.py on its own event data, never part of M1a
            continue
        out.append(s)
        if s.get("horizontal"):
            out.append({**s, "id": s["id"] + "-vertical-only", "role": "sensitivity", "horizontal": False,
                        "selection": "the same source without the horizontal-motion term (sensitivity)"})
    return out


def source_horizontal(src: dict, opts: Opts = OPTS) -> bool:
    return src["kind"] == "fsp" and (bool(src.get("horizontal")) or opts.horizontal_all)


def source_kinematic(src: dict, sfs: list, grid, cfg: hindcast.HindcastConfig, opts: Opts = OPTS):
    """The kinematic source of a slip model, or None (static: no timing in the file or the manifest)."""
    if not opts.kinematic or src["kind"] != "fsp":
        return None, None
    cfg_h = replace(cfg, horizontal=source_horizontal(src, opts))
    if any(s.t_rup_s > 0 for s in sfs):
        return hindcast.kinematic_source(sfs, grid, cfg_h), {"timing": "fsp TRUP/RISE"}
    kin = src.get("kinematic")
    if not kin:
        return None, None
    ev = hindcast.event_record(src["event_id"])
    lat0, lon0, z0 = ev["lat"], ev["lon"], float(ev.get("depth_km") or 25.0)
    t0 = []
    for s in sfs:
        dh = _gc_km(lat0, lon0, s.lat, s.lon)
        t0.append(math.hypot(dh, s.depth_km - z0) / kin["vr_km_s"])
    rise = np.full(len(sfs), float(kin["spread_s"]))
    return (hindcast.kinematic_source(sfs, grid, cfg_h, t0_s=np.array(t0), rise_s=rise),
            {"timing": f"rupture front {kin['vr_km_s']} km/s from the hypocentre, slip spread over {kin['spread_s']} s"})


def _gc_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def source_eta0(src: dict, grid, cfg: hindcast.HindcastConfig, opts: Opts = OPTS) -> tuple[np.ndarray, dict]:
    if src["kind"] == "fsp":
        sfs = published.subfaults(src)
        eta0 = hindcast.initial_condition(sfs, grid, replace(cfg, horizontal=source_horizontal(src, opts)))
        rep = ffm.geometry_report(sfs)
        mu = (src.get("paper_values") or {}).get("rigidity_pa") or 4.0e10
        meta = {"n_subfaults": rep["n_subfaults"], "n_segments": rep["n_segments"], "max_slip_m": rep["max_slip_m"],
                "n_top_clipped": rep["n_top_clipped"], "lat_range": rep["lat_range"], "lon_range": rep["lon_range"],
                "moment_nm_mu40": rep["moment_nm_mu40"], "moment_nm_paper_mu": ffm.moment_nm(sfs, mu),
                "paper_mu_pa": mu, "mean_rake": published.mean_rake(sfs)}
    else:
        lons, lats, eta = published.read_eta_grid(published.file_path(src, src["source_file"]))
        eta0 = published.eta_on_grid(lons, lats, eta, grid)
        meta = {"eta_grid_shape": list(eta.shape), "eta_grid_max_m": float(eta.max()),
                "eta_grid_min_m": float(eta.min()), "lat_range": [float(lats[0]), float(lats[-1])],
                "lon_range": [float(lons[0]), float(lons[-1])]}
    return eta0, meta


def _fine_okada(sfs: list[ffm.Subfault], d: float = 0.02, margin: float = 0.7) -> tuple[float, float]:
    lats = np.array([s.lat for s in sfs])
    lons = np.array([s.lon % 360.0 for s in sfs])
    la = np.arange(lats.min() - margin, lats.max() + margin + d / 2, d)
    lo = np.arange(lons.min() - margin / max(0.2, math.cos(math.radians(lats.mean()))),
                   lons.max() + margin / max(0.2, math.cos(math.radians(lats.mean()))) + d / 2, d)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    _, _, uz = ffm.deformation(sfs, LA, LO)
    return float(uz.max()), float(uz.min())


def cmd_check(cfg: hindcast.HindcastConfig) -> dict:
    grid = hindcast.load_grid(cfg.grid_path, cfg.coarsen)
    out = {}
    for src in variants():
        eta0, meta = source_eta0(src, grid, cfg)
        row = {"event": src["event_id"], "role": src["role"], "kind": src["kind"], "licence_explicit": bool(src.get("licence_explicit")),
               "horizontal": bool(src.get("horizontal")), "paper": src.get("paper_values"), **meta,
               "eta0_4m_max_m": float(eta0.max()), "eta0_4m_min_m": float(eta0.min())}
        if src["kind"] == "fsp":
            mo = meta["moment_nm_paper_mu"]
            row["mw_paper_mu"] = (math.log10(mo) - 9.1) / 1.5
            if not src.get("horizontal") or src["id"].endswith("-vertical-only"):
                row["okada_002deg_max_m"], row["okada_002deg_min_m"] = _fine_okada(published.subfaults(src))
        out[src["id"]] = row
        log(f"check {src['id']}: " + ", ".join(f"{k} {_f(v, '{:.4g}') if isinstance(v, float) else v}"
                                              for k, v in row.items() if k not in ("paper", "lat_range", "lon_range")))
    write_json(m1.M1 / "m1a_sources.json", out)
    return out


# ------------------------------------------------------------------ runs

_W: dict = {}


def _init(cfg_dict: dict, opts_dict: dict) -> None:
    _W["cfg"] = hindcast.HindcastConfig(**cfg_dict)
    _W["opts"] = Opts(**opts_dict)
    _W["model"] = None


def _job(src: dict):
    t0 = time.time()
    cfg = _W["cfg"]
    if _W["model"] is None:
        _W["model"] = hindcast.make_model(cfg)
    model = _W["model"]
    opts = _W["opts"]
    eta0, meta = source_eta0(src, model.grid, cfg, opts)
    forcing, kmeta = (source_kinematic(src, published.subfaults(src), model.grid, cfg, opts)
                      if src["kind"] == "fsp" else (None, None))
    if forcing is not None:
        eta0 = forcing.initial(eta0.shape)
        meta = {**meta, "kinematic": {**kmeta, "t_end_s": forcing.t_end_s}}
    smeta = {"kind": "published", "source_id": src["id"], "citation": src["citation"], "licence": src["licence"],
             "licence_explicit": bool(src.get("licence_explicit")), "horizontal": source_horizontal(src, opts),
             "kajiura": bool(cfg.kajiura and src["kind"] == "fsp"),
             "files": [{k: f[k] for k in ("name", "sha256")} for f in src["files"] if f["name"] == src["source_file"]],
             **meta}
    out_dir = source_dir(src, cfg, opts)
    run = hindcast.run_event(src["event_id"], cfg, out_dir, eta0=eta0, source_meta=smeta, model=model, forcing=forcing)
    m = metrics.event_metrics(out_dir, hindcast.V1_DATA)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return src["id"], time.time() - t0, run["n_steps"]


def cmd_run(cfg: hindcast.HindcastConfig, workers: int, only: set[str] | None = None, opts: Opts = OPTS) -> None:
    jobs = []
    for s in variants():
        if only is not None and s["id"] not in only:
            continue
        d = source_dir(s, cfg, opts)
        if d.parent.name != run_tag(cfg, opts) and (d / "metrics.json").exists():
            log(f"run {s['id']}: unchanged by the switches, shares {d.parent.name}")
            continue
        jobs.append(s)
    if not jobs:
        return
    t0 = time.time()
    with mp.get_context("fork").Pool(min(workers, len(jobs)), initializer=_init,
                                     initargs=(asdict(cfg), asdict(opts))) as pool:
        for sid, wall, n in pool.imap_unordered(_job, jobs):
            log(f"run {sid}: {n} steps, {wall:.0f} s")
    log(f"run: {len(jobs)} runs, {time.time() - t0:.0f} s wall")


# ------------------------------------------------------------------ first-wave rows

def _dispersion_fn(run: dict, grid, lat0: float, lon0: float, lat1: float, lon1: float):
    """delay(omega) of the path from (lat0, lon0) to (lat1, lon1) on the run's grid (published.dispersion_delay)."""
    mlat, mlon, ds, th = published.great_circle_path(lat0, lon0, lat1, lon1)
    j = np.clip(np.round((mlat - grid.lat0) / grid.d).astype(int), 0, grid.ny - 1)
    i = np.clip(np.round(((mlon - grid.lon0) % 360.0) / grid.d).astype(int), 0, grid.nx - 1)
    h = -grid.z[j, i]
    dy, _ = hindcast.kaj.grid_spacing_m(grid.d, 0.0)
    dx = dy * np.cos(np.radians(mlat))
    sf = float(run["config"].get("speed_factor", 1.0))
    return lambda om: published.dispersion_delay(om, h, ds, dx, dy, th, float(run["dt_s"]), sf)


_GRIDS: dict = {}


def fw_rows(run_dir: Path, in_sample: set[str] | None, exclude: set[str] = frozenset(),
            dispersion: bool = False) -> list[dict]:
    """One row per DART the hindcast metric marks usable: the metric's fields plus the first-wave comparison
    (published.fw_peak). ``in_sample``: the DARTs the source used (None: unknown); ``exclude``: left out;
    ``dispersion``: the modelled series get the far-field dispersion phase correction first."""
    m = json.loads((run_dir / "metrics.json").read_text())
    run = json.loads((run_dir / "run.json").read_text())
    eta = hindcast.read_npz(run_dir / "series.npz")["eta"]
    if dispersion:
        gp = str(hindcast.REPO_ROOT / run["grid"]["path"])
        if gp not in _GRIDS:
            _GRIDS[gp] = hindcast.load_grid(gp, run["grid"]["coarsen"])
        grid = _GRIDS[gp]
        ev = hindcast.event_record(run["event_id"])
        sta = {s["id"]: s for s in run["stations"]}
    idx = {st["id"]: k for k, st in enumerate(run["stations"])}
    eid = run["event_id"]
    recs, origin = m1.dart_records(eid), m1.origin_of(eid)
    rows = []
    for d in m["darts"]:
        if d.get("status") != "ok" or d["station"] in exclude:
            continue
        mod = np.asarray(eta[idx[f"dart:{d['station']}"]], dtype=float)
        if dispersion:
            s = sta[f"dart:{d['station']}"]
            mod = published.apply_delay(mod, 60.0, _dispersion_fn(run, grid, ev["lat"], ev["lon"], s["lat"], s["lon"]))
        obs, _ = metrics.dart_observed_series(recs[d["station"]], origin, mod.size)
        role = "unknown" if in_sample is None else ("in-sample" if d["station"] in in_sample else "held-out")
        rows.append({"event": eid, "station": d["station"], "role": role, "distance_km": d.get("distance_km"),
                     "gate_window_ratio": d.get("peak_ratio"), "arrival_err_pct": d.get("arrival_err_pct"),
                     "xcorr": d.get("xcorr"), "obs_noise_m": d.get("obs_noise_m"),
                     **published.fw_peak(obs, mod, int(d["model_onset_min"])),
                     **published.fw_peak_clean(obs, mod, int(d["model_onset_min"]))})
    return rows


def _arrivals(rows: list[dict]) -> dict:
    far = [r for r in rows if (r.get("distance_km") or 0) > m1.FAR_FIELD_KM and r.get("arrival_err_pct") is not None]
    near = [r for r in rows if (r.get("distance_km") or 0) <= m1.FAR_FIELD_KM and r.get("arrival_err_pct") is not None]
    tol = m1.ARRIVAL_TOL_PCT
    return {"n_far": len(far), "far_within_3pct": sum(1 for r in far if abs(r["arrival_err_pct"]) <= tol),
            "far_median_err_pct": float(np.median([r["arrival_err_pct"] for r in far])) if far else None,
            "n_near": len(near), "near_within_3pct": sum(1 for r in near if abs(r["arrival_err_pct"]) <= tol)}


def _brief(s: dict) -> dict:
    return {k: s.get(k) for k in ("n", "median_ratio", "within_20pct", "share_within_20pct", "sigma_ln")}


def _dart_block(rows: list[dict]) -> dict:
    st = published.ratio_stats(rows)
    # diagnosis only (not the gate): the cleaned observed record, and the DARTs whose first wave is >= 10 noise sigmas
    st["diag_clean_obs"] = _brief(published.ratio_stats(rows, "fwc_ratio"))
    st["diag_snr_ge_10"] = _brief(published.ratio_stats(
        [r for r in rows if r.get("fw_ratio") is not None and r.get("obs_noise_m")
         and r["fw_obs_peak_m"] >= 10.0 * r["obs_noise_m"]]))
    gw = [r["gate_window_ratio"] for r in rows if r.get("fw_ratio") is not None and r.get("gate_window_ratio")]
    st["gate_window_median"] = float(np.median(gw)) if gw else None
    st["n_excluded_fw_coverage"] = sum(1 for r in rows if r.get("fw_ratio") is None)
    return st


# ------------------------------------------------------------------ M1a gate

def m1a_gate(cfg: hindcast.HindcastConfig, opts: Opts = OPTS) -> dict:
    tag = run_tag(cfg, opts)
    region = m1._region_of()
    res = {"tag": tag, "opts": asdict(opts), "kajiura": cfg.kajiura, "lines": {}}
    for line, roles in (("m1a", ("m1a",)), ("sensitivity", ("sensitivity",))):
        srcs = [s for s in variants() if s["role"] in roles and (source_dir(s, cfg, opts) / "metrics.json").exists()]
        ev_rows, all_rows, all_pairs = {}, [], []
        for s in srcs:
            rd = source_dir(s, cfg, opts)
            ins = None if s.get("in_sample_darts") is None else set(s["in_sample_darts"])
            rows = fw_rows(rd, ins, dispersion=opts.dispersion)
            pairs = m1._gauge_pairs(json.loads((rd / "metrics.json").read_text()))
            if line == "sensitivity":          # each variant against its own event's gauges only
                pairs = [{**p, "event": s["id"]} for p in pairs]
            ev_rows[s["id"]] = {"event": s["event_id"], "licence_explicit": bool(s.get("licence_explicit")),
                                "run_dir": rd.parent.name, "rows": rows, "pairs": pairs,
                                "dart_all": _dart_block(rows),
                                "dart_in_sample": _dart_block([r for r in rows if r["role"] != "held-out"]),
                                "dart_held_out": _dart_block([r for r in rows if r["role"] == "held-out"]),
                                "arrivals": _arrivals(rows)}
            all_rows += rows
            all_pairs += pairs
        if line == "m1a":
            withf = sitefactor.loeo_factors(all_pairs, region) if all_pairs else []
            for er in ev_rows.values():
                pe = [p for p in withf if p["event"] == er["event"]]
                er["gauge_loeo"] = sitefactor.gate_aida(pe, corrected=True)
                er["gauge_uncorrected"] = sitefactor.gate_aida(pe, corrected=False)
                del er["pairs"]
            res["lines"][line] = {
                "sources": list(ev_rows), "events": ev_rows, "dart_all": _dart_block(all_rows),
                "dart_in_sample": _dart_block([r for r in all_rows if r["role"] == "in-sample"]),
                "dart_unknown": _dart_block([r for r in all_rows if r["role"] == "unknown"]),
                "dart_held_out": _dart_block([r for r in all_rows if r["role"] == "held-out"]),
                "arrivals": _arrivals(all_rows),
                "gauge_loeo": sitefactor.gate_aida(withf, corrected=True) if withf else {"n": 0, "K": None,
                                                                                         "kappa": None},
                "gauge_uncorrected": sitefactor.gate_aida(withf, corrected=False) if withf else {"n": 0},
                "gauge_pairs": withf,
                "explicit_licence_only": _subset_summary([e for e in ev_rows.values() if e["licence_explicit"]]),
            }
        else:
            for er in ev_rows.values():
                del er["pairs"]
            res["lines"][line] = {"sources": list(ev_rows), "events": ev_rows}
    L = res["lines"]["m1a"]
    d, a, g = L["dart_all"], L["arrivals"], L["gauge_loeo"]
    n_ev = len({e["event"] for e in L["events"].values()})
    crit = {
        "events": {"value": n_ev, "bar": f">= {MIN_EVENTS_M1A}", "pass": n_ev >= MIN_EVENTS_M1A},
        "dart_fw_share_within_20pct": {"value": d.get("share_within_20pct"), "bar": ">= 2/3",
                                       "pass": d.get("share_within_20pct") is not None
                                       and d["share_within_20pct"] >= m1.DART_MIN_SHARE},
        "dart_fw_median_ratio": {"value": d.get("median_ratio"), "bar": "0.8-1.25",
                                 "pass": d.get("median_ratio") is not None
                                 and m1.DART_MEDIAN_BAND[0] <= d["median_ratio"] <= m1.DART_MEDIAN_BAND[1]},
        "far_field_arrivals_within_3pct": {"value": a["far_within_3pct"] / a["n_far"] if a["n_far"] else None,
                                           "bar": ">= 0.8", "pass": bool(a["n_far"])
                                           and a["far_within_3pct"] / a["n_far"] >= m1.ARRIVAL_MIN_SHARE},
        "gauge_aida_K": {"value": g.get("K"), "bar": "0.8-1.25",
                         "pass": g.get("K") is not None and m1.AIDA_K_BAND[0] <= g["K"] <= m1.AIDA_K_BAND[1]},
        "gauge_aida_kappa": {"value": g.get("kappa"), "bar": "<= 2.0",
                             "pass": g.get("kappa") is not None and g["kappa"] <= m1.AIDA_KAPPA_MAX},
    }
    res["criteria"] = crit
    res["verdict"] = "pass" if all(c["pass"] for c in crit.values()) else "fail"
    return res


def _subset_summary(evs: list[dict]) -> dict:
    rows = [r for e in evs for r in e["rows"]]
    return {"n_sources": len(evs), "dart_all": _dart_block(rows), "arrivals": _arrivals(rows)}


def m1a_markdown(res: dict) -> str:
    out = []
    L = res["lines"]["m1a"]
    out.append("| Source | Event | DARTs (in-sample / held-out / unknown) | First-wave median | Within 20% | "
               "Gate-window median | Far-field ≤ 3% | Gauges | K (LOEO) | κ (LOEO) |")
    out.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for sid, e in L["events"].items():
        d, a, g = e["dart_all"], e["arrivals"], e["gauge_loeo"]
        n_in = sum(1 for r in e["rows"] if r["role"] == "in-sample" and r.get("fw_ratio") is not None)
        n_ho = sum(1 for r in e["rows"] if r["role"] == "held-out" and r.get("fw_ratio") is not None)
        n_un = sum(1 for r in e["rows"] if r["role"] == "unknown" and r.get("fw_ratio") is not None)
        out.append(f"| {sid} | {e['event']} | {n_in} / {n_ho} / {n_un} | {_f(d.get('median_ratio'))} | "
                   f"{d.get('within_20pct', 0)}/{d['n']} | {_f(d.get('gate_window_median'))} | "
                   f"{a['far_within_3pct']}/{a['n_far']} | {g['n']} | {_f(g.get('K'))} | {_f(g.get('kappa'))} |")
    out.append("")
    out.append("| DARTs | n | Median | Within 20% | Within 50% | Bias exp(mean ln) | σ_ln | Gate-window median |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for k in ("dart_all", "dart_in_sample", "dart_held_out", "dart_unknown"):
        d = L[k]
        if not d.get("n"):
            continue
        out.append(f"| {k[5:]} | {d['n']} | {_f(d.get('median_ratio'))} | {d.get('within_20pct')} "
                   f"({_f(100 * d['share_within_20pct'], '{:.0f}')}%) | {d.get('within_50pct')} | "
                   f"{_f(d.get('bias_exp_mean_ln'))} | {_f(d.get('sigma_ln'))} | {_f(d.get('gate_window_median'))} |")
    rd = L["explicit_licence_only"]
    out.append(f"\nSources with an explicit licence only ({rd['n_sources']}, informational): first-wave median "
               f"{_f(rd['dart_all'].get('median_ratio'))}, {rd['dart_all'].get('within_20pct')}/"
               f"{rd['dart_all'].get('n')} within 20%, far field {rd['arrivals']['far_within_3pct']}/"
               f"{rd['arrivals']['n_far']}.")
    S = res["lines"]["sensitivity"]
    if S["events"]:
        out.append("\nSensitivity (not gated):\n")
        for sid, e in S["events"].items():
            d = e["dart_all"]
            out.append(f"- {sid}: first-wave median {_f(d.get('median_ratio'))}, {d.get('within_20pct')}/{d['n']} "
                       f"within 20%, far field {e['arrivals']['far_within_3pct']}/{e['arrivals']['n_far']}")
    out.append("\n### M1a gate\n")
    for k, c in res["criteria"].items():
        v = c["value"]
        out.append(f"- {k}: {_f(v, '{:.3f}') if isinstance(v, float) else v} (bar {c['bar']}) -> "
                   f"{'pass' if c['pass'] else 'FAIL'}")
    out.append(f"\n**Verdict: {res['verdict']}**")
    return "\n".join(out)


def gate_name(cfg: hindcast.HindcastConfig, opts: Opts = OPTS) -> str:
    """m1a for the baseline line, else m1a_<run tag>[_disp]."""
    base = run_tag(cfg, opts) == run_tag(hindcast.HindcastConfig(), Opts())
    return ("m1a" if base else f"m1a_{run_tag(cfg, opts)}") + ("_disp" if opts.dispersion else "")


def cmd_gate(cfg: hindcast.HindcastConfig, opts: Opts = OPTS) -> dict:
    res = m1a_gate(cfg, opts)
    name = gate_name(cfg, opts)
    write_json(m1.M1 / f"{name}.json", res)
    md = m1a_markdown(res)
    (m1.M1 / f"{name}.md").write_text(md + "\n")
    print(md)
    return res


# ------------------------------------------------------------------ M1b

def megathrust_events(events) -> dict[str, bool]:
    out = {}
    for eid in events:
        r = published.mean_rake(ffm.read_fsp(hindcast.fsp_path(eid)))
        out[eid] = abs(r - 90.0) <= MEGATHRUST_RAKE_TOL
    return out


def cmd_m1b(cfg: hindcast.HindcastConfig, inv_suffix: str = "_fw_r3b") -> dict:
    sel = json.loads((m1.M1 / "selection.json").read_text())
    mega = megathrust_events(sel["events"])
    res = {"megathrust": mega, "rake_tolerance_deg": MEGATHRUST_RAKE_TOL, "lines": {}}
    for line, tag in (("raw_usgs", cfg.tag()), ("inverted_round3", f"{cfg.tag()}_inv{inv_suffix}")):
        rows = []
        for eid, se in sel["events"].items():
            rd = m1.OUT_H / tag / eid
            if not (rd / "metrics.json").exists():
                continue
            inv = {c["station"] for c in se["inversion_darts"]}
            rows += [{**r, "megathrust": mega[eid]} for r in fw_rows(rd, inv, exclude=inv)]
        res["lines"][line] = {"tag": tag, "rows": rows,
                              "all": published.ratio_stats(rows),
                              "megathrust": published.ratio_stats([r for r in rows if r["megathrust"]]),
                              "other": published.ratio_stats([r for r in rows if not r["megathrust"]]),
                              "gate_window_all": published.ratio_stats(rows, "gate_window_ratio"),
                              # post hoc, for calibration only (lead's decision 2026-12-18): the cleaned-record
                              # first-wave metric (published.fw_peak_clean) on the same rows
                              "diag_clean_obs_post_hoc": {
                                  "all": published.ratio_stats(rows, "fwc_ratio"),
                                  "megathrust": published.ratio_stats([r for r in rows if r["megathrust"]], "fwc_ratio"),
                                  "other": published.ratio_stats([r for r in rows if not r["megathrust"]], "fwc_ratio")}}
    write_json(m1.M1 / "m1b.json", res)
    md = [("| Line | Events | n | Median | Bias exp(mean ln) | σ_ln (total) | σ between events | σ within event | "
           "Within 20% | Within 50% |"), "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for line, L in res["lines"].items():
        for grp in ("all", "megathrust", "other"):
            s = L[grp]
            if not s.get("n"):
                continue
            md.append(f"| {line} | {grp} ({s['n_events']}) | {s['n']} | {_f(s['median_ratio'])} | "
                      f"{_f(s['bias_exp_mean_ln'])} | {_f(s['sigma_ln'])} | {_f(s.get('sigma_between_event'))} | "
                      f"{_f(s.get('sigma_within_event'))} | {s['within_20pct']} ({_f(100 * s['share_within_20pct'], '{:.0f}')}%) | "
                      f"{s['within_50pct']} ({_f(100 * s['share_within_50pct'], '{:.0f}')}%) |")
    md.append("\nPost hoc, calibration only: the cleaned-record first-wave metric (spikes removed, baseline from the "
              "hour before arrival) on the same rows.\n")
    md.append(md[0])
    md.append(md[1])
    for line, L in res["lines"].items():
        for grp in ("all", "megathrust", "other"):
            s = L["diag_clean_obs_post_hoc"][grp]
            if not s.get("n"):
                continue
            md.append(f"| {line} (cleaned) | {grp} ({s['n_events']}) | {s['n']} | {_f(s['median_ratio'])} | "
                      f"{_f(s['bias_exp_mean_ln'])} | {_f(s['sigma_ln'])} | {_f(s.get('sigma_between_event'))} | "
                      f"{_f(s.get('sigma_within_event'))} | {s['within_20pct']} ({_f(100 * s['share_within_20pct'], '{:.0f}')}%) | "
                      f"{s['within_50pct']} ({_f(100 * s['share_within_50pct'], '{:.0f}')}%) |")
    md.append(f"\nOther (non-megathrust, |mean rake - 90| > {MEGATHRUST_RAKE_TOL:g} deg): "
              + ", ".join(e for e, v in mega.items() if not v))
    text = "\n".join(md)
    (m1.M1 / "m1b.md").write_text(text + "\n")
    print(text)
    return res


# ------------------------------------------------------------------ station residuals (calibration export)

RESID_NPZ = "residuals_m1a.npz"
RESID_SUMMARY = ROOT / "data" / "v2" / "m1" / "residuals_m1a_summary.json"
GAUGE_LAG_SPAN_MIN = 120


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _gauge_records(eid: str) -> dict[str, dict]:
    out = {}
    for p in sorted((hindcast.V1_DATA / "events" / eid / "gauges").glob("*.json")):
        g = json.loads(p.read_text())
        out[g["gauge_id"]] = g
    return out


def _gauge_native(g: dict, origin: float) -> tuple[np.ndarray, np.ndarray, float]:
    """A V1 gauge record on its own sampling: (minutes since the origin, raw minus V1's tide prediction, dt in s)."""
    t0 = metrics.iso_epoch(g["t0_utc"])
    dt = float(g["dt_s"])
    raw = np.array([np.nan if v is None else v for v in g["raw"]], float)
    tide = np.array([np.nan if v is None else v for v in g["tide_agent"]], float)
    return (t0 + dt * np.arange(raw.size) - origin) / 60.0, raw - tide, dt


def _series_stats(model: np.ndarray, obs: np.ndarray, res: np.ndarray, res_s: np.ndarray, dt_min: float = 1.0) -> dict:
    fin = np.isfinite(res)
    out = {"coverage": _r(fin.mean(), 3),
           "peak_obs_m": _r(np.nanmax(np.abs(obs))) if np.isfinite(obs).any() else None,
           "peak_model_m": _r(np.max(np.abs(model))),
           "rms_obs_m": _r(np.sqrt(np.nanmean(obs ** 2))) if np.isfinite(obs).any() else None,
           "rms_resid_m": _r(np.sqrt(np.nanmean(res ** 2))) if fin.any() else None,
           "rms_resid_shifted_m": _r(np.sqrt(np.nanmean(res_s ** 2))) if np.isfinite(res_s).any() else None}
    a, b = published.acf_times(res), published.acf_times(res_s)

    def sc(v):                                            # samples -> minutes
        return None if v is None else v * dt_min

    out.update({"acf_efold_min": _r(sc(a["efold"]), 2), "acf_zero_min": _r(sc(a["zero"]), 2),
                "acf_efold_shifted_min": _r(sc(b["efold"]), 2), "acf_zero_shifted_min": _r(sc(b["zero"]), 2)})
    return out


def cmd_residuals(cfg: hindcast.HindcastConfig) -> dict:
    """Per-station residual series (model - observed, cleaned records) of the M1a baseline runs, for calibrating the
    synthetic world's station-discrepancy term: held-out DARTs (first-wave window and the metric's 2-h window),
    the gate's gauges (LOEO site factor applied to the model), and every far-field arrival residual.
    -> runs/v2/m1/residuals_m1a.npz (series) and data/v2/m1/residuals_m1a_summary.json (per-series summary)."""
    region = m1._region_of()
    srcs = [s for s in variants() if s["role"] == "m1a" and (source_dir(s, cfg) / "metrics.json").exists()]
    arrays: dict[str, np.ndarray] = {}
    darts, gauges, arrivals, all_pairs, per_src = [], [], [], [], {}
    for s in srcs:
        rd = source_dir(s, cfg)
        m = json.loads((rd / "metrics.json").read_text())
        pairs = m1._gauge_pairs(m)
        all_pairs += pairs
        per_src[s["id"]] = (rd, m)
    withf = {(p["event"], p["zone"]): p for p in sitefactor.loeo_factors(all_pairs, region)}
    for s in srcs:
        rd, m = per_src[s["id"]]
        run = json.loads((rd / "run.json").read_text())
        eta = hindcast.read_npz(rd / "series.npz")["eta"]
        idx = {st["id"]: k for k, st in enumerate(run["stations"])}
        eid = run["event_id"]
        recs, origin = m1.dart_records(eid), m1.origin_of(eid)
        ins = None if s.get("in_sample_darts") is None else set(s["in_sample_darts"])
        for d in m["darts"]:
            if d.get("status") != "ok":
                continue
            role = "unknown" if ins is None else ("in-sample" if d["station"] in ins else "held-out")
            if (d.get("distance_km") or 0) > m1.FAR_FIELD_KM and d.get("arrival_err_pct") is not None:
                arrivals.append({"source": s["id"], "event": eid, "station": d["station"], "role": role,
                                 "distance_km": d.get("distance_km"), "obs_travel_min": _r(d["obs_travel_min"], 2),
                                 "dt_model_minus_obs_s": _r(-60.0 * d["lag_min"], 1),
                                 "err_pct": _r(d["arrival_err_pct"], 3), "xcorr": _r(d.get("xcorr"), 3)})
            if role != "held-out":
                continue
            mod = np.asarray(eta[idx[f"dart:{d['station']}"]], float)
            n = mod.size
            obs, sigma = metrics.dart_observed_series(recs[d["station"]], origin, n)
            onset = int(d["model_onset_min"])
            w0, w1 = d["window_min"]
            f0, f1 = inversion.first_wave_window(onset, n)
            fc = published.fw_peak_clean(obs, mod, onset)
            if d.get("lag_min") is not None:
                lag, lag_kind = round(d["lag_min"]), "arrival cross-correlation (+-20 min)"
            else:
                lag, lag_kind = int(fc["fwc_lag_min"]), "first-wave shift (+-5 min)"
            o, base = published.clean_window(obs, w0, w1)
            ws0, ws1 = max(0, w0 + lag), min(n - 1, w1 + lag)
            o_s = np.full(w1 - w0 + 1, np.nan)
            o_s[ws0 - (w0 + lag): ws1 - (w0 + lag) + 1] = published.clean_window(obs, ws0, ws1)[0]
            mw = mod[w0:w1 + 1]
            res, res_s = mw - o, mw - o_s
            key = f"dart__{s['id']}__{d['station']}"
            arrays.update({f"{key}__t_min": np.arange(w0, w1 + 1, dtype=np.int32), f"{key}__obs_clean": o,
                           f"{key}__model": mw, f"{key}__residual": res, f"{key}__residual_shifted": res_s})
            fo = o[f0 - w0:f1 - w0 + 1]
            snr = (float(np.nanmax(np.abs(fo))) / sigma) if (sigma and np.isfinite(fo).any()) else None
            darts.append({"source": s["id"], "event": eid, "station": d["station"], "role": role,
                          "distance_km": d.get("distance_km"), "sample_s": 60, "window_min": [int(w0), int(w1)],
                          "first_wave_window_min": [int(f0), int(f1)], "baseline": base,
                          "shift_min": lag, "shift_kind": lag_kind, "noise_sigma_m": _r(sigma),
                          "snr_first_wave": _r(snr, 2), "fwc_ratio": _r(fc.get("fwc_ratio"), 4),
                          **_series_stats(mw, o, res, res_s),
                          "first_wave": _series_stats(mod[f0:f1 + 1], o[f0 - w0:f1 - w0 + 1],
                                                      res[f0 - w0:f1 - w0 + 1], res_s[f0 - w0:f1 - w0 + 1])})
        grec = _gauge_records(eid)
        for g in m["gauges"]:
            p = withf.get((eid, g["zone"]))
            if (g.get("status") != "ok" or p is None or (g.get("obs_H2") or 0) < sitefactor.GATE_MIN_H2
                    or not (g.get("model_H2") or 0) > 0 or g["gauge"] not in grec):
                continue
            mod = np.asarray(eta[idx[g["gauge"]]], float)
            n = mod.size
            tm, gres, dt = _gauge_native(grec[g["gauge"]], origin)
            spm = 60.0 / dt                                   # samples per minute
            win = np.flatnonzero((tm >= g["window_s"][0] / 60.0) & (tm <= g["window_s"][1] / 60.0))
            if win.size < 10:
                continue
            j0, j1 = int(win[0]), int(win[-1])
            pre, min_pre = round(60 * spm), max(5, round(20 * spm))
            o, base = published.clean_window(gres, j0, j1, pre=pre, min_pre=min_pre)
            tw = tm[j0:j1 + 1]
            mw = p["factor"] * np.interp(tw, np.arange(n, dtype=float), mod, left=np.nan, right=np.nan)
            span = min(j1 - j0 + 1, round(GAUGE_LAG_SPAN_MIN * spm))
            lag, corr = metrics._xcorr_lag(o[:span], mw[:span], max(1, round(metrics.MAX_LAG_MIN * spm)))
            L = 0 if lag is None else round(lag)              # samples
            o_s = np.full(j1 - j0 + 1, np.nan)
            a0, a1 = max(0, j0 + L), min(gres.size - 1, j1 + L)
            if a1 > a0:
                o_s[a0 - (j0 + L): a1 - (j0 + L) + 1] = published.clean_window(gres, a0, a1, pre=pre,
                                                                                min_pre=min_pre)[0]
            res, res_s = mw - o, mw - o_s
            noise = published.despike(gres[(tm >= -1440.0) & (tm < 0.0)])
            sig = float(np.nanstd(noise)) if np.isfinite(noise).sum() >= 60 * spm else None
            key = f"gauge__{s['id']}__{g['zone']}"
            arrays.update({f"{key}__t_min": tw, f"{key}__obs_clean": o,
                           f"{key}__model": mw, f"{key}__residual": res, f"{key}__residual_shifted": res_s})
            gauges.append({"source": s["id"], "event": eid, "zone": g["zone"], "gauge": g["gauge"],
                           "sample_s": dt, "window_min": [_r(tw[0], 2), _r(tw[-1], 2)], "baseline": base,
                           "site_factor": _r(p["factor"], 4), "site_factor_level": p["factor_level"],
                           "obs_H2_m": _r(g["obs_H2"]), "model_H2_m": _r(g["model_H2"]),
                           "shift_min": _r(L / spm, 2), "shift_xcorr": _r(corr, 3), "noise_sigma_m": _r(sig),
                           "snr": _r(np.nanmax(np.abs(o)) / sig, 2) if sig and np.isfinite(o).any() else None,
                           **_series_stats(mw, o, res, res_s, dt_min=1.0 / spm)})

    def agg(rows: list[dict], key: str) -> dict:
        v = np.array([r[key] for r in rows if r.get(key) is not None], float)
        if v.size == 0:
            return {"n": 0}
        return {"n": int(v.size), "median": _r(np.median(v), 3), "p25": _r(np.percentile(v, 25), 3),
                "p75": _r(np.percentile(v, 75), 3)}

    def rel(rows: list[dict], k: str) -> list[dict]:
        return [{"x": r[k] / r["rms_obs_m"]} for r in rows if r.get(k) and r.get("rms_obs_m")]

    dt = np.array([a["dt_model_minus_obs_s"] for a in arrivals], float)
    ep = np.array([a["err_pct"] for a in arrivals], float)
    summary = {
        "schema": "tsunamisim-v2-m1a-residuals/1",
        "what": ("Per-station residuals model - observed on cleaned records (spikes removed; baseline a line fitted "
                 "to the hour before the window, else the window-start median) of the M1a baseline runs (round 4, "
                 "4' grid, the sources' own forward models: Satake with the horizontal term, all instantaneous). "
                 "DARTs: held-out only, the metric's window [onset - 10, onset + 120] min, with the first-wave "
                 "window [onset - 5, onset + 35] summarised apart. Gauges: the M1a gauge criterion's pairs "
                 "(observed H2 >= 0.3 m), truth window [T_onset, T_onset + 12 h] clipped to the 24-h run, model "
                 "multiplied by its LOEO site factor, on the gauge's own sampling (sample_s 60-360 s; the 1-min model "
                 "interpolated to the gauge's times). 'shifted': the observed series moved by shift_min (model "
                 "early by shift_min) before differencing. Times in minutes since the origin; DARTs 1-min. "
                 "Calibration data for the synthetic world's station-discrepancy term; not a gate."),
        "run_tag": run_tag(cfg), "solver_version": hindcast.SOLVER_VERSION, "series_npz": f"runs/v2/m1/{RESID_NPZ} (git-ignored; keys <kind>__<source>__<station or zone>__"
                                 "<t_min|obs_clean|model|residual|residual_shifted>)",
        "aggregate": {
            "dart_window": {k: agg(darts, k) for k in ("acf_efold_min", "acf_zero_min", "acf_efold_shifted_min",
                                                       "acf_zero_shifted_min", "snr_first_wave")},
            "dart_first_wave": {k: agg([r["first_wave"] for r in darts], k)
                                for k in ("acf_efold_min", "acf_zero_min", "acf_efold_shifted_min")},
            "dart_rms_resid_over_rms_obs": agg(rel(darts, "rms_resid_m"), "x"),
            "dart_rms_resid_shifted_over_rms_obs": agg(rel(darts, "rms_resid_shifted_m"), "x"),
            "gauge": {k: agg(gauges, k) for k in ("acf_efold_min", "acf_zero_min", "acf_efold_shifted_min",
                                                  "acf_zero_shifted_min", "snr")},
            "gauge_rms_resid_over_rms_obs": agg(rel(gauges, "rms_resid_m"), "x"),
            "gauge_rms_resid_shifted_over_rms_obs": agg(rel(gauges, "rms_resid_shifted_m"), "x"),
            "far_field_arrivals": {"n": int(dt.size), "dt_median_s": _r(np.median(dt), 1) if dt.size else None,
                                   "dt_mean_s": _r(dt.mean(), 1) if dt.size else None,
                                   "dt_std_s": _r(dt.std(ddof=1), 1) if dt.size > 1 else None,
                                   "err_pct_median": _r(np.median(ep), 3) if ep.size else None,
                                   "err_pct_std": _r(ep.std(ddof=1), 3) if ep.size > 1 else None},
        },
        "darts": darts, "gauges": gauges, "arrivals": arrivals,
    }
    np.savez_compressed(m1.M1 / RESID_NPZ, **arrays)
    RESID_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    RESID_SUMMARY.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    log(f"residuals: {len(darts)} held-out DARTs, {len(gauges)} gauges, {len(arrivals)} far-field arrivals "
        f"-> {m1.M1 / RESID_NPZ}, {RESID_SUMMARY}")
    print(json.dumps(summary["aggregate"], indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "check", "run", "gate", "m1b", "residuals", "all"))
    ap.add_argument("--grid", default=str(hindcast.DEFAULT_GRID))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--block-rows", type=int, default=0)
    ap.add_argument("--sources", default="", help="run: only these source ids (comma-separated)")
    ap.add_argument("--m1-dir", default="", help="outputs (json/md) here instead of runs/v2/m1")
    ap.add_argument("--kajiura", action="store_true", help="ladder: Kajiura filter on slip sources")
    ap.add_argument("--horizontal-all", action="store_true", help="ladder: horizontal-motion term on every slip source")
    ap.add_argument("--kinematic", action="store_true", help="ladder: rupture timing where the source gives it")
    ap.add_argument("--dispersion", action="store_true", help="gate: far-field dispersion phase correction")
    args = ap.parse_args()
    opts = Opts(horizontal_all=args.horizontal_all, kinematic=args.kinematic, dispersion=args.dispersion)
    if args.m1_dir:
        m1.M1 = Path(args.m1_dir).resolve()
    cfg = hindcast.HindcastConfig(grid_path=str(Path(args.grid).resolve()), threads=args.threads,
                                  block_rows=args.block_rows, kajiura=args.kajiura)
    if args.cmd in ("fetch", "all"):
        cmd_fetch()
    if args.cmd in ("check", "all"):
        cmd_check(cfg)
    if args.cmd in ("run", "all"):
        cmd_run(cfg, args.workers, {s for s in args.sources.split(",") if s} or None, opts)
    if args.cmd in ("gate", "all"):
        cmd_gate(cfg, opts)
    if args.cmd in ("m1b", "all"):
        cmd_m1b(cfg)
    if args.cmd == "residuals":
        cmd_residuals(cfg)


if __name__ == "__main__":
    main()
