"""Held-out protocol HO-1 (docs/v3/PLAN.md): the behaviour model against the Cabinet Office survey of the 30 July
2025 Kamchatka warning. This is the only module that reads data/v3/heldout/.

    python -m tsunamisim_v3.heldout --run-label run0      # writes data/v3/heldout/<label>.json

Everything the run does is fixed in PLAN before the first run: the parameters file, the scenario, the population
size, the seeds, the measurement model, the four statistics and their bars, and the sensitivity list. A run records
the commit it was made from and the SHA-256 of every input."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

from .behaviour import BEHAVIOUR_VERSION, DATA_DIR, HELDOUT_SCENARIO, PARAMS_PATH, Params, heldout_stats, load_params

HELDOUT_PATH = DATA_DIR / "heldout" / "cao2025_kamchatka.json"
GATE = ("S1_evacuated", "S2_car_share_of_evacuees", "S3_under_15_min", "S4_congestion_of_evacuees")
PRIMARY = {"n_per_zone": 50000, "seed": 20251127, "measurement": "heaping"}
SEED_SPREAD = 5
REFIT_VARIANTS = ("face", "road_sanriku_only", "participation_sanriku_only", "participation_shingu_only",
                  "car_with_miyagi", "w0_2", "w0_10")


def load_heldout(path: Path = HELDOUT_PATH) -> dict:
    return json.loads(Path(path).read_text())


def compare(stats: dict, held: dict) -> dict:
    """Model vs observed for the four gate statistics, in percentage points."""
    rows = {}
    for k in GATE:
        obs = held["gate_statistics"][k]
        m, o = 100.0 * stats[k], 100.0 * obs["share"]
        rows[k] = {"model_pts": round(m, 2), "observed_pts": round(o, 2), "diff_pts": round(m - o, 2),
                   "bar_pts": obs["bar_points"], "pass": abs(m - o) <= obs["bar_points"]}
    return {"rows": rows, "pass": all(r["pass"] for r in rows.values())}


def secondary(stats: dict, held: dict) -> dict:
    sec = held["secondary_statistics"]
    counts = sec["evacuated_by_prefecture"]["counts"]
    by = {name: {"model_pts": round(100.0 * stats["evacuated_by_zone"][name], 2),
                 "observed_pts": round(100.0 * k / n, 2)} for name, (k, n) in counts.items()}
    return {"evacuated_by_prefecture": by,
            "congestion_of_car_users": {"model_pts": round(100.0 * stats["congestion_of_car_users"], 2),
                                        "observed_pts": round(100.0 * sec["congestion_of_car_users"]["share"], 2)}}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_protocol(params_path: Path = PARAMS_PATH) -> dict:
    held = load_heldout()
    p = load_params(params_path)
    prim = heldout_stats(p, **PRIMARY)
    out = {"protocol": "HO-1", "behaviour_version": BEHAVIOUR_VERSION, "commit": _commit(),
           "inputs": {"params": _sha(params_path), "scenario": _sha(HELDOUT_SCENARIO), "heldout": _sha(HELDOUT_PATH)},
           "primary": {"settings": PRIMARY, "stats": prim, "gate": compare(prim, held),
                       "secondary": secondary(prim, held)}}
    spread = []
    for i in range(1, SEED_SPREAD):
        st = heldout_stats(p, n_per_zone=PRIMARY["n_per_zone"], seed=PRIMARY["seed"] + i,
                           measurement=PRIMARY["measurement"])
        spread.append({k: round(100.0 * st[k], 3) for k in GATE})
    out["seed_spread"] = spread
    sens = {}
    for name in REFIT_VARIANTS:
        pv = load_params(params_path, name)
        meas = "face" if name == "face" else PRIMARY["measurement"]
        st = heldout_stats(pv, n_per_zone=PRIMARY["n_per_zone"], seed=PRIMARY["seed"], measurement=meas)
        sens[name] = compare(st, held)
    no_refit: dict[str, tuple[Params, dict | None]] = {
        "v_seen_walk_0": (replace(p, v_seen_walk=0.0), None),
        "v_seen_walk_1": (replace(p, v_seen_walk=1.0), None),
        "advisory_response_off": (replace(p, q_info=(0.0, 0.0, p.q_info[2], p.q_info[3])), None),
        "order_lag_71": (p, {"order_lag_min": 71.0}),
    }
    for name, (pv, ov) in no_refit.items():
        st = heldout_stats(pv, overrides=ov, **PRIMARY)
        sens[name] = compare(st, held)
    out["sensitivity"] = sens
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run protocol HO-1")
    ap.add_argument("--run-label", required=True)
    a = ap.parse_args(argv)
    out = run_protocol()
    path = DATA_DIR / "heldout" / f"{a.run_label}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    g = out["primary"]["gate"]
    for k, r in g["rows"].items():
        print(f"{k:28s} model {r['model_pts']:6.2f}  observed {r['observed_pts']:6.2f}  diff {r['diff_pts']:+6.2f}  "
              f"bar {r['bar_pts']:4.1f}  {'pass' if r['pass'] else 'FAIL'}")
    print("HO-1 primary:", "PASS" if g["pass"] else "FAIL", "->", path)


if __name__ == "__main__":
    main()
