#!/usr/bin/env python3
"""V2 M1a (the solver test, gated) and M1b (source scatter, reported) -- docs/v2/PLAN.md decision 10,
docs/v2/hindcast.md round 4.

M1a runs the solver from published, tsunami-constrained sources (tsunamisim_v2.published) and checks DART first-wave
peaks, far-field arrivals and tide gauges. M1b measures how well raw USGS sources and our round-3 2-3-DART inversion
predict held-out DART first waves: its spread is the source-error model of the synthetic prior.

Steps (outputs under runs/v2/, git-ignored):

  fetch   download every pinned file of data/v2/hindcast/published_sources.json and, if present, the local
          raw/v2/published/pending_sources.json (build User-Agent), verify SHA-256, extract zip members
  check   per source: subfaults, moment, max slip, peak uplift and subsidence (Okada on a 0.02 deg grid and the 4'
          initial condition actually used), against the paper's stated values -> runs/v2/m1/m1a_sources.json
  run     24-h 4' runs of every source (and the no-horizontal-term variant of sources that use it)
          -> runs/v2/hindcast/<tag>_pub/<source id>/
  gate    the M1a gate -> runs/v2/m1/m1a.json, m1a.md (also printed)
  m1b     held-out first-wave log-ratio statistics of the raw-USGS and round-3 lines -> runs/v2/m1/m1b.json, .md
  all     every step in order

M1a bars (decision 10, fixed 2026-12-18 before any result): DART first-wave peaks (window onset -5..+35 min, per-DART
shift |L| <= 5 min for the window only) at least 2/3 within 20 % and median ratio in [0.8, 1.25], all DARTs pooled
(in-sample and held-out also reported apart); far-field (> 1500 km) arrivals within 3 % for at least 80 %; gauges
Aida K in [0.8, 1.25] and kappa <= 2.0 with leave-one-event-out site factors; at least 4 events.

Example (box): python -I scripts/v2_m1a.py all --workers 8 --threads 8
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import urllib.request
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import v2_m1 as m1

from tsunamisim_v2 import ffm, hindcast, metrics, published, sitefactor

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
    for src in published.load_sources():
        for f in src["files"]:
            p = ROOT / f["path"]
            if p.exists() and published.sha256_file(p) == f["sha256"]:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            if "from_zip" in f:
                zp = ROOT / published.file_entry(src, f["from_zip"])["path"]
                with zipfile.ZipFile(zp) as zf:
                    p.write_bytes(zf.read(f["member"]))
            else:
                req = urllib.request.Request(f["url"], headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=120) as r:
                    p.write_bytes(r.read())
                time.sleep(0.5)
            got = published.sha256_file(p)
            if got != f["sha256"]:
                raise SystemExit(f"{p}: sha256 {got} != pin {f['sha256']}")
            log(f"fetch {src['id']}: {f['name']} ({p.stat().st_size} B) ok")
    log("fetch: all pinned files present and verified")


# ------------------------------------------------------------------ sources

def variants() -> list[dict]:
    """Every source to run: the manifests' sources, plus a no-horizontal-term variant of those that use the term
    (sensitivity, not gated)."""
    out = []
    for s in published.load_sources():
        out.append(s)
        if s.get("horizontal"):
            out.append({**s, "id": s["id"] + "-vertical-only", "role": "sensitivity", "horizontal": False,
                        "selection": "the same source without the horizontal-motion term (sensitivity)"})
    return out


def source_eta0(src: dict, grid, cfg: hindcast.HindcastConfig) -> tuple[np.ndarray, dict]:
    if src["kind"] == "fsp":
        sfs = published.subfaults(src)
        eta0 = hindcast.initial_condition(sfs, grid, replace(cfg, horizontal=bool(src.get("horizontal"))))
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
        row = {"event": src["event_id"], "role": src["role"], "kind": src["kind"], "manifest": src["manifest"],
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


def _init(cfg_dict: dict) -> None:
    _W["cfg"] = hindcast.HindcastConfig(**cfg_dict)
    _W["model"] = None


def _job(src: dict):
    t0 = time.time()
    cfg = _W["cfg"]
    if _W["model"] is None:
        _W["model"] = hindcast.make_model(cfg)
    model = _W["model"]
    eta0, meta = source_eta0(src, model.grid, cfg)
    smeta = {"kind": "published", "source_id": src["id"], "citation": src["citation"], "licence": src["licence"],
             "manifest": src["manifest"], "horizontal": bool(src.get("horizontal")),
             "files": [{k: f[k] for k in ("name", "sha256")} for f in src["files"] if f["name"] == src["source_file"]],
             **meta}
    out_dir = m1.OUT_H / f"{cfg.tag()}_pub" / src["id"]
    run = hindcast.run_event(src["event_id"], cfg, out_dir, eta0=eta0, source_meta=smeta, model=model)
    m = metrics.event_metrics(out_dir, hindcast.V1_DATA)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return src["id"], time.time() - t0, run["n_steps"]


def cmd_run(cfg: hindcast.HindcastConfig, workers: int, only: set[str] | None = None) -> None:
    jobs = [s for s in variants() if only is None or s["id"] in only]
    t0 = time.time()
    with mp.get_context("fork").Pool(min(workers, len(jobs)), initializer=_init, initargs=(asdict(cfg),)) as pool:
        for sid, wall, n in pool.imap_unordered(_job, jobs):
            log(f"run {sid}: {n} steps, {wall:.0f} s")
    log(f"run: {len(jobs)} runs, {time.time() - t0:.0f} s wall")


# ------------------------------------------------------------------ first-wave rows

def fw_rows(run_dir: Path, in_sample: set[str] | None, exclude: set[str] = frozenset()) -> list[dict]:
    """One row per DART the hindcast metric marks usable: the metric's fields plus the first-wave comparison
    (published.fw_peak). ``in_sample``: the DARTs the source used (None: unknown); ``exclude``: left out."""
    m = json.loads((run_dir / "metrics.json").read_text())
    run = json.loads((run_dir / "run.json").read_text())
    eta = hindcast.read_npz(run_dir / "series.npz")["eta"]
    idx = {st["id"]: k for k, st in enumerate(run["stations"])}
    eid = run["event_id"]
    recs, origin = m1.dart_records(eid), m1.origin_of(eid)
    rows = []
    for d in m["darts"]:
        if d.get("status") != "ok" or d["station"] in exclude:
            continue
        mod = np.asarray(eta[idx[f"dart:{d['station']}"]], dtype=float)
        obs, _ = metrics.dart_observed_series(recs[d["station"]], origin, mod.size)
        role = "unknown" if in_sample is None else ("in-sample" if d["station"] in in_sample else "held-out")
        rows.append({"event": eid, "station": d["station"], "role": role, "distance_km": d.get("distance_km"),
                     "gate_window_ratio": d.get("peak_ratio"), "arrival_err_pct": d.get("arrival_err_pct"),
                     "xcorr": d.get("xcorr"), **published.fw_peak(obs, mod, int(d["model_onset_min"]))})
    return rows


def _arrivals(rows: list[dict]) -> dict:
    far = [r for r in rows if (r.get("distance_km") or 0) > m1.FAR_FIELD_KM and r.get("arrival_err_pct") is not None]
    near = [r for r in rows if (r.get("distance_km") or 0) <= m1.FAR_FIELD_KM and r.get("arrival_err_pct") is not None]
    tol = m1.ARRIVAL_TOL_PCT
    return {"n_far": len(far), "far_within_3pct": sum(1 for r in far if abs(r["arrival_err_pct"]) <= tol),
            "far_median_err_pct": float(np.median([r["arrival_err_pct"] for r in far])) if far else None,
            "n_near": len(near), "near_within_3pct": sum(1 for r in near if abs(r["arrival_err_pct"]) <= tol)}


def _dart_block(rows: list[dict]) -> dict:
    st = published.ratio_stats(rows)
    gw = [r["gate_window_ratio"] for r in rows if r.get("fw_ratio") is not None and r.get("gate_window_ratio")]
    st["gate_window_median"] = float(np.median(gw)) if gw else None
    st["n_excluded_fw_coverage"] = sum(1 for r in rows if r.get("fw_ratio") is None)
    return st


# ------------------------------------------------------------------ M1a gate

def m1a_gate(cfg: hindcast.HindcastConfig) -> dict:
    tag = f"{cfg.tag()}_pub"
    region = m1._region_of()
    res = {"tag": tag, "lines": {}}
    for line, roles in (("m1a", ("m1a",)), ("sensitivity", ("sensitivity",))):
        srcs = [s for s in variants() if s["role"] in roles and (m1.OUT_H / tag / s["id"] / "metrics.json").exists()]
        ev_rows, all_rows, all_pairs = {}, [], []
        for s in srcs:
            rd = m1.OUT_H / tag / s["id"]
            ins = None if s.get("in_sample_darts") is None else set(s["in_sample_darts"])
            rows = fw_rows(rd, ins)
            pairs = m1._gauge_pairs(json.loads((rd / "metrics.json").read_text()))
            if line == "sensitivity":          # each variant against its own event's gauges only
                pairs = [{**p, "event": s["id"]} for p in pairs]
            ev_rows[s["id"]] = {"event": s["event_id"], "manifest": s["manifest"], "rows": rows, "pairs": pairs,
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
                "redistributable_only": _subset_summary([e for e in ev_rows.values() if e["manifest"] == "repository"]),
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
    rd = L["redistributable_only"]
    out.append(f"\nRedistributable sources only ({rd['n_sources']}): first-wave median "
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


def cmd_gate(cfg: hindcast.HindcastConfig) -> dict:
    res = m1a_gate(cfg)
    write_json(m1.M1 / "m1a.json", res)
    md = m1a_markdown(res)
    (m1.M1 / "m1a.md").write_text(md + "\n")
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
                              "gate_window_all": published.ratio_stats(rows, "gate_window_ratio")}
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
    md.append(f"\nOther (non-megathrust, |mean rake - 90| > {MEGATHRUST_RAKE_TOL:g} deg): "
              + ", ".join(e for e, v in mega.items() if not v))
    text = "\n".join(md)
    (m1.M1 / "m1b.md").write_text(text + "\n")
    print(text)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "check", "run", "gate", "m1b", "all"))
    ap.add_argument("--grid", default=str(hindcast.DEFAULT_GRID))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--block-rows", type=int, default=0)
    ap.add_argument("--sources", default="", help="run: only these source ids (comma-separated)")
    ap.add_argument("--m1-dir", default="", help="outputs (json/md) here instead of runs/v2/m1")
    args = ap.parse_args()
    if args.m1_dir:
        m1.M1 = Path(args.m1_dir).resolve()
    cfg = hindcast.HindcastConfig(grid_path=str(Path(args.grid).resolve()), threads=args.threads,
                                  block_rows=args.block_rows)
    if args.cmd in ("fetch", "all"):
        cmd_fetch()
    if args.cmd in ("check", "all"):
        cmd_check(cfg)
    if args.cmd in ("run", "all"):
        cmd_run(cfg, args.workers, {s for s in args.sources.split(",") if s} or None)
    if args.cmd in ("gate", "all"):
        cmd_gate(cfg)
    if args.cmd in ("m1b", "all"):
        cmd_m1b(cfg)


if __name__ == "__main__":
    main()
