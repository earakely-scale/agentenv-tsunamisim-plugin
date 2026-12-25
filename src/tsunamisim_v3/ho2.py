"""Held-out protocol HO-2 (docs/v3/ho2.md): behaviour model v3b-1 against the Cabinet Office survey of the
2025-12-08 off-Aomori warning (e-Stat 00100308, tables 000040419213). Fixed before the model's first run on it.

    python -m tsunamisim_v3.ho2 --design                     # model-side design numbers only (no survey outcome)
    python -m tsunamisim_v3.ho2 --run-label run0 --go <ref>  # the one clean run, after the maintainer's go

Only `extract_observed` and `run_protocol` read the test tables, and `run_protocol` refuses to run without `--go`
(a reference to the maintainer's go, recorded in the output). Calibration never reads anything here (its path guard
refuses every path containing "heldout" or "ho2"). Everything a run does is fixed in docs/v3/ho2.md: the parameters
file and its SHA-256, the scenario, the population size, the seeds, the measurement model, the four statistics,
their bars and the sensitivity list."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import zipfile
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

from scipy.stats import norm

from .behaviour import (
    DATA_DIR,
    PARAMS_PATH,
    PARAMS_V3B1_PATH,
    SCENARIO_DIR,
    Params,
    load_params,
    load_scenario,
    person_report_probs,
    simulate,
    true_edge,
)

HO2_DIR = DATA_DIR / "heldout" / "ho2"
TABLES = HO2_DIR / "estat_000040419213_tables.xlsx"
REPORT = HO2_DIR / "estat_000040419212_report.pdf"
SCENARIO = SCENARIO_DIR / "ho2_aomori2025.json"
TABLES_SHA256 = "853759bc816c5e0eaf1a84773f13d779b61e6eb51bd913ab19082e47e5869af2"
REPORT_SHA256 = "a7a21aeb65c7b5dd42e16045b4fb3c3e24c2de6b08e077d65cf9697171fe80e8"
# Frozen with the protocol (docs/v3/ho2.md; re-frozen 2026-12-24 on the refit after decision B2): the run refuses any
# other parameters or scenario file.
PARAMS_SHA256 = "39616c298bfabb8a60d44e2cef63d31c3f8221ef6179847212e3fcf27425e5e7"
SCENARIO_SHA256 = "700ca2f225b718ade2fd8903bd0e8d5c53013497a934b4c9e977c9503451720d"
GATE = ("S1_evacuated", "S2_car_share_of_evacuees", "S3_within_10_min", "S4_congestion_of_evacuees")
BARS_PTS = {"S1_evacuated": 7.0, "S2_car_share_of_evacuees": 10.0, "S3_within_10_min": 10.0,
            "S4_congestion_of_evacuees": 10.0}
PRIMARY = {"n_per_zone": 50000, "seed": 20251208, "measurement": "heaping"}
SEED_SPREAD = 5
DESIGN_BASE = 332  # in-zone respondents (SC3 codes 3-5), the base of 問3 (questionnaire and table notes)
S3_REPORTED_MAX_MIN = 10  # the first published bin, 0～10分 (answers in whole minutes)
# No-refit sensitivity runs, reported with the primary run and not gated.
NO_REFIT = {
    "visibility_0": {"params": {"v_seen_walk": 0.0}},
    "visibility_1": {"params": {"v_seen_walk": 1.0}},
    "point_queue": {"params": {"queue": "point"}},
    "order_lag_0": {"zone": {"order_lag_min": 0.0}},
    "order_lag_30": {"zone": {"order_lag_min": 30.0}},
    "all_standard_zone": {"zone": {"w_std": 1.0}},
    "advisory_response_off": {"params": {"q_info": "advisory_off"}},
    "road_load_x0.5": {"zone": {"t_clear_factor": 0.5}},
    "road_load_x2": {"zone": {"t_clear_factor": 2.0}},
}
# The scenario's M2 covariates are the reference region's (sanriku2026: the same three prefectures and screening), so
# they are 0, 0 and 1 and HO-2 tests transfer across events, not the covariates themselves.


# ---------------------------------------------------------------- model side (reads no survey outcome)


def model_stats(params: Params, scenario: Path = SCENARIO, n_per_zone: int = PRIMARY["n_per_zone"],
                seed: int = PRIMARY["seed"], measurement: str = "heaping", zone_overrides: dict | None = None) -> dict:
    """The four statistics as fractions: S1 evacuated (of in-zone respondents), S2 car (of evacuees), S3 reported
    travel time 10 minutes or less (0～10分, of evacuees who recalled; non-recall at random), S4 congestion reported
    (of all evacuees: car users above the delay threshold, others on a congested link with probability
    v_seen_walk)."""
    zones = load_scenario(scenario)
    if zone_overrides:
        zones = [replace(z, **zone_overrides) for z in zones]
    res = simulate(zones, params, n_per_zone=n_per_zone, seed=seed)
    edge = true_edge(S3_REPORTED_MAX_MIN, True, measurement)
    pr = person_report_probs(res, params, [edge])
    w = pr["w"]
    we = float(w.sum())
    nan = float("nan")
    return {"S1_evacuated": float((res.weight * res.evac).sum() / res.weight.sum()),
            "S2_car_share_of_evacuees": float((w * pr["p_car"]).sum() / we) if we > 0 else nan,
            "S3_within_10_min": float((w * pr["below"][0]).sum() / we) if we > 0 else nan,
            "S4_congestion_of_evacuees": float((w * pr["p_cong"]).sum() / we) if we > 0 else nan,
            "congestion_of_car_users": float((w * pr["p_car"] * pr["p_cong_car"]).sum() / (w * pr["p_car"]).sum())
            if we > 0 else nan,
            "true_edge_min": edge, "n_per_zone": n_per_zone, "seed": seed, "measurement": measurement,
            "scenario": Path(scenario).name}


def design(params: Params) -> dict:
    """Model-side design numbers fixed with the protocol: the model's predicted shares, the bases they imply for the
    survey (S1 x 332 evacuees; recall share not modelled, taken as HO-1's 784 / 1,012), the binomial sampling SE of
    each statistic at those bases, and each bar in SEs. Uses no survey outcome."""
    st = model_stats(params)
    n_ev = st["S1_evacuated"] * DESIGN_BASE
    bases = {"S1_evacuated": DESIGN_BASE, "S2_car_share_of_evacuees": n_ev,
             "S3_within_10_min": n_ev * 784 / 1012, "S4_congestion_of_evacuees": n_ev}
    rows = {}
    for k in GATE:
        p = st[k]
        se = 100.0 * math.sqrt(p * (1 - p) / bases[k]) if bases[k] > 0 else float("inf")
        z = BARS_PTS[k] / se
        # chance that a model exactly right in expectation still lands outside its bar (normal approximation)
        rows[k] = {"model_pts": round(100 * p, 2), "expected_base": round(bases[k], 1), "se_pts": round(se, 2),
                   "bar_pts": BARS_PTS[k], "bar_in_se": round(z, 2), "p_outside_if_right": round(2 * norm.sf(z), 4)}
    p_all = 1.0
    for r in rows.values():
        p_all *= 1.0 - r["p_outside_if_right"]
    return {"stats": st, "rows": rows, "p_fail_if_right_independent": round(1.0 - p_all, 4)}


# ---------------------------------------------------------------- test side (only after the go)


_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_sheet(path: Path, sheet: int = 1) -> dict[str, object]:
    """Cells of one worksheet as {"C70": value}, numbers as float, shared and inline strings as str (stdlib only)."""
    z = zipfile.ZipFile(path)
    strings: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            strings.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml"))
    out: dict[str, object] = {}
    for c in root.iter(f"{{{_NS['m']}}}c"):
        t, v = c.get("t"), c.find("m:v", _NS)
        if t == "s" and v is not None:
            out[c.get("r")] = strings[int(v.text)]
        elif t == "inlineStr":
            out[c.get("r")] = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
        elif v is not None and v.text is not None:
            out[c.get("r")] = float(v.text)
    return out


def _rows(cells: dict) -> dict[int, dict[str, object]]:
    rows: dict[int, dict[str, object]] = {}
    for ref, val in cells.items():
        m = re.fullmatch(r"([A-Z]+)(\d+)", ref)
        rows.setdefault(int(m.group(2)), {})[m.group(1)] = val
    return rows


def _norm(s: str) -> str:
    return re.sub(r"\s", "", str(s)).translate(str.maketrans("０１２３４５６７８９－‐～〜．", "0123456789--~~."))


def _question_counts(rows: dict, prefix: str) -> dict[str, float]:
    """The count row of the single-tabulation block whose title starts with `prefix` (e.g. "問3-4."): header row
    (C = 回答数, D.. = categories) just below the title, counts in the next row. Returns {category: count} plus
    "回答数"."""
    start = next((r for r in sorted(rows) if _norm(rows[r].get("A", "")).startswith(_norm(prefix))), None)
    if start is None:
        raise ValueError(f"question {prefix!r} not found")
    hdr = next(r for r in sorted(rows) if r > start and _norm(rows[r].get("C", "")) == "回答数")
    cnt = rows[hdr + 1]
    out = {}
    for col, label in rows[hdr].items():
        if col in ("A", "B"):
            continue
        val = cnt.get(col)
        if not isinstance(val, float):
            raise TypeError(f"{prefix}: no count under {label!r}")
        out[_norm(label)] = val
    return out


def extract_observed(path: Path = TABLES) -> dict:
    """The four observed statistics from the e-Stat single-tabulation table, with every label and base checked."""
    rows = _rows(read_sheet(path))
    q3 = _question_counts(rows, "問3.")
    mode = _question_counts(rows, "問3-3.")
    tt = _question_counts(rows, "問3-4.")
    cong = _question_counts(rows, "問3-5.")
    if q3["回答数"] != DESIGN_BASE or q3["避難した"] + q3["避難しなかった"] != q3["回答数"]:
        raise ValueError("問3 base or categories differ from the design")
    n_ev = q3["避難した"]
    for name, blk in (("問3-3", mode), ("問3-4", tt), ("問3-5", cong)):
        if blk["回答数"] != n_ev:
            raise ValueError(f"{name}: base is not the evacuees")
    first_bin = _norm("0～10分")
    if first_bin not in tt or "時間は覚えてない" not in tt:
        raise ValueError("問3-4: bins differ from the design")
    recall = tt["回答数"] - tt["時間は覚えてない"]
    obs = {"S1_evacuated": (n_ev, q3["回答数"]), "S2_car_share_of_evacuees": (mode["自動車"], n_ev),
           "S3_within_10_min": (tt[first_bin], recall), "S4_congestion_of_evacuees": (cong["渋滞が発生していた"], n_ev)}
    return {k: {"count": c, "n": n, "share": c / n} for k, (c, n) in obs.items()} | {
        "secondary": {"travel_time_bins": tt, "mode": mode, "congestion": cong}}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _variant(p: Params, scen_zone: dict, spec: dict) -> tuple[Params, dict]:
    pp, zo = {}, {}
    for k, v in spec.get("params", {}).items():
        if v == "advisory_off":
            pp["q_info"] = (0.0, 0.0, *p.q_info[2:])
        else:
            pp[k] = v
    for k, v in spec.get("zone", {}).items():
        zo[k] = scen_zone.get(k, 0.0) * float(v[1:]) if isinstance(v, str) and v.startswith("x") else v
    return replace(p, **pp), zo


def compare(stats: dict, obs: dict) -> dict:
    rows = {}
    for k in GATE:
        m, o = 100.0 * stats[k], 100.0 * obs[k]["share"]
        rows[k] = {"model_pts": round(m, 2), "observed_pts": round(o, 2), "diff_pts": round(m - o, 2),
                   "bar_pts": BARS_PTS[k], "pass": abs(m - o) <= BARS_PTS[k]}
    return {"rows": rows, "pass": all(r["pass"] for r in rows.values())}


def run_protocol(go: str, params_path: Path = PARAMS_V3B1_PATH, expected_params_sha: str = PARAMS_SHA256) -> dict:
    if not go or not go.strip():
        raise PermissionError("HO-2 runs only after the maintainer's go (pass --go with its reference)")
    if _sha(params_path) != expected_params_sha or expected_params_sha != PARAMS_SHA256:
        raise ValueError("the parameters file is not the frozen v3b-1 file named in docs/v3/ho2.md")
    if _sha(SCENARIO) != SCENARIO_SHA256:
        raise ValueError("the scenario file is not the frozen one named in docs/v3/ho2.md")
    for path, sha in ((TABLES, TABLES_SHA256), (REPORT, REPORT_SHA256)):
        if _sha(path) != sha:
            raise ValueError(f"{path} does not match its pinned SHA-256")
    p = load_params(params_path)
    scen_zone = json.loads(SCENARIO.read_text())["zones"][0]
    prim = model_stats(p, **PRIMARY)
    obs = extract_observed()
    out = {"protocol": "HO-2", "go": go, "commit": _commit(), "params": str(params_path.name),
           "inputs": {"params": _sha(params_path), "scenario": _sha(SCENARIO), "tables": _sha(TABLES)},
           "observed": obs, "primary": {"settings": PRIMARY, "stats": prim, "gate": compare(prim, obs)},
           "seed_spread": [], "no_refit": {}, "v3b0": None}
    for i in range(1, SEED_SPREAD):
        st = model_stats(p, n_per_zone=PRIMARY["n_per_zone"], seed=PRIMARY["seed"] + i)
        out["seed_spread"].append({k: round(100 * st[k], 2) for k in GATE})
    for name, spec in NO_REFIT.items():
        pv, zo = _variant(p, scen_zone, spec)
        st = model_stats(pv, zone_overrides=zo or None, **PRIMARY)
        out["no_refit"][name] = compare(st, obs)
    p0 = load_params(PARAMS_PATH)
    st0 = model_stats(p0, **PRIMARY)
    out["v3b0"] = compare(st0, obs)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Protocol HO-2")
    ap.add_argument("--design", action="store_true", help="model-side design numbers only")
    ap.add_argument("--run-label")
    ap.add_argument("--go", default="")
    ap.add_argument("--params-sha", default=PARAMS_SHA256)
    a = ap.parse_args(argv)
    if a.design:
        print(json.dumps(design(load_params(PARAMS_V3B1_PATH)), indent=1, default=float))
        return
    if not a.run_label:
        ap.error("--run-label is required for a run")
    path = HO2_DIR / f"{a.run_label}.json"
    if path.exists():
        ap.error(f"{path} exists: a run is recorded once and never overwritten")
    out = run_protocol(a.go, expected_params_sha=a.params_sha)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n")
    for k, r in out["primary"]["gate"]["rows"].items():
        print(f"{k:28s} model {r['model_pts']:6.2f}  observed {r['observed_pts']:6.2f}  diff {r['diff_pts']:+6.2f}  "
              f"bar {r['bar_pts']:4.1f}  {'pass' if r['pass'] else 'FAIL'}")
    print("HO-2 primary:", "PASS" if out["primary"]["gate"]["pass"] else "FAIL", "->", path)


if __name__ == "__main__":
    main()

