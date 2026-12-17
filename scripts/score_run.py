"""Re-score every episode log in a run directory with the current truth and scorer, and print a table per
policy/model (pooled skill S = 1 - sum C / sum C_idle overall and per stratum).

  python scripts/score_run.py runs/<run> [--data-root R] [--json] [--write]

--write also writes runs/<run>/scores.json (per episode and per group)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core.logs import rescore_log
from tsunamisim_core.scoring import skill


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--data-root")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    eps = sorted((Path(a.run_dir) / "episodes").glob("*.json"))
    if not eps:
        raise SystemExit(f"no episode logs under {a.run_dir}/episodes")
    rows = []
    for p in eps:
        log = json.loads(p.read_text())
        sc = rescore_log(log, a.data_root)
        rows.append({"file": p.name, "event_id": log["event"]["event_id"], "split": log["event"]["split"],
                     "policy": log["policy"], "model": log.get("model"), "tag": log["tag"],
                     "end_reason": log.get("end_reason"), "error": log.get("error"), "C": sc["C"], "miss": sc["miss"],
                     "fa": sc["fa"], "fa_zone_hours": sc["fa_zone_hours"], "C_idle": sc["C_idle"],
                     "stratum": sc["stratum"], "has_truth": sc["has_truth"],
                     "logged_C": (log.get("score") or {}).get("C")})
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(r["model"] or r["policy"] if r["policy"] == "model" else r["tag"], []).append(r)
    summary = {g: skill(rs) for g, rs in sorted(groups.items())}
    if a.write:
        (Path(a.run_dir) / "scores.json").write_text(json.dumps({"episodes": rows, "groups": summary}, indent=1))
    if a.json:
        print(json.dumps({"episodes": rows, "groups": summary}))
        return 0
    print(f"{'event':34} {'policy/model':24} {'C':>9} {'miss':>9} {'fa':>8} {'FA zh':>7} {'C_idle':>9} stratum")
    for r in rows:
        name = r["model"] or r["tag"]
        flag = "" if r["logged_C"] is None or abs(r["logged_C"] - r["C"]) < 1e-6 else "  (rescored)"
        print(f"{r['event_id']:34} {name[:24]:24} {fmt(r['C']):>9} {fmt(r['miss']):>9} {fmt(r['fa']):>8} "
              f"{fmt(r['fa_zone_hours'], 1):>7} {fmt(r['C_idle']):>9} {r['stratum']}{flag}")
    print()
    print(f"{'policy/model':24} {'n':>3} {'C':>9} {'C_idle':>9} {'S':>7} {'S threat':>9} {'S adv':>7} "
          f"{'null FA':>8} {'FA zh':>7}")
    for g, sm in summary.items():
        o = sm["overall"]
        print(f"{g[:24]:24} {o['n']:>3} {fmt(o['C']):>9} {fmt(o['C_idle']):>9} {fmt(o['S']):>7} "
              f"{fmt(sm['threat']['S']):>9} {fmt(sm['advisory']['S']):>7} {fmt(sm['null']['fa']):>8} "
              f"{fmt(o['fa_zone_hours'], 1):>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
