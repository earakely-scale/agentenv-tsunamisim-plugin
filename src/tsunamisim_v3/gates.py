"""M3's gates for the behaviour track (docs/v3/behaviour.md, "M3 gates").

1. **Exactness.** With behaviour fixed to V1's curve (`v1fixed`) the track reproduces v1c-1 to the last digit: the
   same C, miss, fa and per-zone costs as `scoring.score_products`, on every event of data/v1 under the operator's
   products (R5), no products (R0) and a major warning everywhere from the page on (R1), and on random product lists.
2. **Monotonicity.** Under the track as configured, each JP and US zone's life-safety cost (the miss) does not rise
   when a product comes earlier, when it is higher, or when a cancellation comes later (no premature cancellation).
   Products are given per zone; each zone's cost depends only on its own products. By default JP zones run model B
   and US zones V1's inputs (decision B2); `--b-regions JP,US` runs the US zones under model B as well.

    python -m tsunamisim_v3.gates [--n 20000] [--b-regions JP] [--out data/v3/m3_gates.json]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from tsunamisim_core import data as D
from tsunamisim_core.scoring import score_products, truth_arrays

from . import behaviour as B
from . import cost as K
from .products import region_of

ROOT = Path(__file__).resolve().parents[2]
EARLIER_MIN = (3.0, 15.0, 30.0, 60.0, 120.0)  # issue minute after origin (3 = the page)
HIGHER_AT_MIN = (3.0, 30.0)
CANCEL_REL_MIN = (-30.0, 0.0, 30.0, 120.0, 360.0)  # cancellation minute relative to the zone's arrival T_z
PAGE_S = 180.0


def load_events(root: Path = ROOT) -> list[dict]:
    """Each data/v1 event with its truth, origin, page, horizon and the operator's products (R5)."""
    out = []
    for ev in json.loads((root / "data" / "v1" / "events.json").read_text()):
        eid = ev["event_id"]
        d = root / "data" / "v1" / "events" / eid
        origin = D.iso_to_epoch(ev["origin_utc"])
        op = json.loads((d / "operator.json").read_text())["products"]
        prods = [{"seq": j, "t": D.iso_to_epoch(p["issued_utc"]), "levels": p["levels"]}
                 for j, p in enumerate(op) if p.get("levels")]
        out.append({"event_id": eid, "truth": json.loads((d / "truth.json").read_text()), "origin": origin,
                    "t0": origin + PAGE_S, "horizon": origin + 24 * 3600.0, "operator": prods})
    return out


def random_products(rng: np.random.Generator, zone_ids: list[str], t0: float, horizon: float) -> list[dict]:
    """A random product list: 0-8 products at random times (some before the page, some at the same second), each
    setting random levels for a random subset of zones."""
    n = int(rng.integers(0, 9))
    out = []
    for j in range(n):
        t = float(rng.uniform(t0 - 600.0, horizon + 600.0)) if rng.random() < 0.9 else t0
        k = int(rng.integers(1, len(zone_ids) + 1))
        zs = rng.choice(zone_ids, size=k, replace=False)
        out.append({"seq": j, "t": round(t), "levels": {str(z): int(rng.integers(0, 4)) for z in zs}})
    return out


def exactness(root: Path = ROOT, n_random: int = 40, seed: int = 20261223) -> dict:
    zones = K.load_zones(root)
    zone_ids = [z["zone_id"] for z in zones]
    st = K.TrackSettings(behaviour="v1fixed")
    rng = np.random.default_rng(seed)
    n_ep, bad = 0, []
    for ev in load_events(root):
        allmax = [{"seq": 0, "t": ev["t0"], "levels": {z: 3 for z in zone_ids}}]
        cases = [("R5", ev["operator"]), ("R0", []), ("R1", allmax)]
        cases += [(f"rand{j}", random_products(rng, zone_ids, ev["t0"], ev["horizon"])) for j in range(n_random // 10)]
        for name, pr in cases:
            a = score_products(zones, ev["truth"], pr, ev["t0"], ev["horizon"])
            b = K.behaviour_track(zones, ev["truth"], pr, ev["t0"], ev["horizon"], ev["origin"], settings=st)
            n_ep += 1
            same = (a["C"] == b["C"] and a["miss"] == b["miss"] and a["fa"] == b["fa"]
                    and set(a["per_zone"]) == set(b["per_zone"])
                    and all(a["per_zone"][z][f] == b["per_zone"][z][f] for z in a["per_zone"]
                            for f in ("cost", "miss", "fa")))
            if not same:
                bad.append({"event_id": ev["event_id"], "case": name, "v1": a["C"], "track": b["C"]})
    return {"episodes": n_ep, "differ": len(bad), "examples": bad[:10], "pass": not bad}


def _b_zones(zones: list[dict], ta: dict) -> list[int]:
    return [i for i, z in enumerate(zones)
            if region_of(z) in ("JP", "US") and ta["observed"][i] and float(z.get("E3", 0)) > 0]


def _zone_miss(zones, ev, levels_by_zone: dict[str, list[tuple[float, int]]], params, st) -> dict:
    """Per-zone miss (life-safety, de) under per-zone products given as [(minute after origin, level)]."""
    prods, j = [], 0
    for zid, seq in levels_by_zone.items():
        for m, lv in seq:
            prods.append({"seq": j, "t": ev["origin"] + m * 60.0, "levels": {zid: lv}})
            j += 1
    r = K.behaviour_track(zones, ev["truth"], prods, ev["t0"], ev["horizon"], ev["origin"], params, st)
    return {zid: d["miss"] for zid, d in r["per_zone"].items()}


def _cancel_seq(level: int, rel: float | None, tz_min: float) -> list[tuple[float, int]]:
    """Level from the page, cancelled `rel` minutes after the zone's arrival (None: never)."""
    if rel is None or not np.isfinite(tz_min):
        return [(3.0, level)]
    return [(3.0, level), (max(tz_min + rel, 3.5), 0)]


def _chain(values: list[float]) -> tuple[int, float]:
    """Violations of a non-decreasing chain (best first) and the largest step down, in de."""
    worst, nv = 0.0, 0
    for a, b in itertools.pairwise(values):
        if b < a:
            nv += 1
            worst = max(worst, a - b)
    return nv, worst


def monotonicity(root: Path = ROOT, params: B.Params | None = None, n: int = 20000,
                 settings: K.TrackSettings | None = None) -> dict:
    zones = K.load_zones(root)
    zone_ids = [z["zone_id"] for z in zones]
    st = settings or K.TrackSettings(n_per_zone=n)
    p = params if params is not None else B.load_params(B.PARAMS_V3B1_PATH)
    out = {"earlier": [], "higher": [], "no_premature_cancel": []}
    for ev in load_events(root):
        ta = truth_arrays(zone_ids, ev["truth"], ev["horizon"])
        bz = _b_zones(zones, ta)
        if not bz:
            continue
        ids = [zone_ids[i] for i in bz]
        tz_min = {z: (ta["tz"][zone_ids.index(z)] - ev["origin"]) / 60.0 for z in ids}

        def record(kind: str, chain: list[dict], key: str, val, ev=ev, ids=ids) -> None:
            for z in ids:
                v = [c[z] for c in chain]
                nv, w = _chain(v)
                out[kind].append({"event_id": ev["event_id"], "zone": z, key: val, "miss": v, "violations": nv,
                                  "max_drop": w})

        # earlier: for level L, issue minutes from earliest to latest, then never (each chain must not fall)
        for lv in (2, 3):
            chain = [_zone_miss(zones, ev, {z: [(m, lv)] for z in ids}, p, st) for m in EARLIER_MIN]
            record("earlier", chain + [_zone_miss(zones, ev, {}, p, st)], "level", lv)
        # higher: at minute m, levels 3, 2, 1, then none
        for m in HIGHER_AT_MIN:
            chain = [_zone_miss(zones, ev, {z: [(m, lv)] for z in ids}, p, st) for lv in (3, 2, 1)]
            record("higher", chain + [_zone_miss(zones, ev, {}, p, st)], "at_min", m)
        # no premature cancellation: level L from the page, cancelled never, then T+360, T+120, T+30, T, T-30
        for lv in (2, 3):
            rels = [None, *sorted(CANCEL_REL_MIN, reverse=True)]
            chain = [_zone_miss(zones, ev, {z: _cancel_seq(lv, r, tz_min[z]) for z in ids}, p, st) for r in rels]
            record("no_premature_cancel", chain, "level", lv)
    summ = {}
    for k, rows in out.items():
        summ[k] = {"chains": len(rows), "violating_chains": sum(r["violations"] > 0 for r in rows),
                   "violations": sum(r["violations"] for r in rows),
                   "max_drop_de": max((r["max_drop"] for r in rows), default=0.0)}
    return {"summary": summ, "pass": all(s["violations"] == 0 for s in summ.values()), "rows": out,
            "n_per_zone": st.n_per_zone, "seed": st.seed, "miss_norm": st.miss_norm,
            "b_regions": list(st.b_regions), "behaviour_version": B.model_version(p)}


def run_inputs(params_path: Path, covariates: bool) -> dict:
    """The run's inputs for the output file: paths relative to the repository, with their SHA-256."""
    def rel(q: Path) -> str:
        q = q.resolve()
        return str(q.relative_to(ROOT)) if q.is_relative_to(ROOT) else q.name

    def sha(q: Path) -> str:
        return hashlib.sha256(q.read_bytes()).hexdigest()

    out = {"params": rel(params_path), "params_sha256": sha(params_path), "covariates": covariates}
    if covariates:
        out["exposure"] = rel(K.EXPOSURE_PATH)
        out["exposure_sha256"] = sha(K.EXPOSURE_PATH)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=K.DEFAULT_N)
    ap.add_argument("--params", default=str(B.PARAMS_V3B1_PATH))
    ap.add_argument("--miss-norm", default="attainable", choices=K.MISS_NORMS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-covariates", action="store_true", help="zones at the calibration reference (no M2)")
    ap.add_argument("--b-regions", default="JP", help="regions under model B, comma-separated (default JP)")
    ap.add_argument("--skip-exactness", action="store_true", help="monotonicity only (a sensitivity run)")
    a = ap.parse_args(argv)
    t = time.time()
    ex = None
    if not a.skip_exactness:
        ex = exactness()
        print(f"exactness: {ex['episodes']} episodes, {ex['differ']} differ ({time.time() - t:.1f} s)")
    t = time.time()
    p = B.load_params(a.params)
    regions = tuple(r.strip() for r in a.b_regions.split(",") if r.strip())
    mo = monotonicity(params=p, n=a.n, settings=K.TrackSettings(n_per_zone=a.n, miss_norm=a.miss_norm,
                                                                covariates=not a.no_covariates, b_regions=regions))
    for k, s in mo["summary"].items():
        print(f"monotonicity {k}: {s}")
    print(f"monotonicity pass={mo['pass']} ({time.time() - t:.1f} s)")
    if a.out:
        res = {"exactness": ex, "monotonicity": mo, **run_inputs(Path(a.params), not a.no_covariates)}
        Path(a.out).write_text(json.dumps(res, indent=1, default=lambda x: None if isinstance(x, float)
                                          and not math.isfinite(x) else x) + "\n")


if __name__ == "__main__":
    main()
