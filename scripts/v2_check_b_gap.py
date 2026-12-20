#!/usr/bin/env python3
"""Check (b)'s within-event DART gap: is it real? A bootstrap over events (decision 15; the maintainer's step 1 of
the within-event DART term, 2026-12-20, pre-registered in docs/v2/oracle.md before any bootstrap).

Check (b) (scripts/v2_final_error.py check, data/v2/magstream/check_variants_8m.json) found the synthetic world's
within-event DART spread of ln(forecast / record) at 0.374 on all usable DARTs, against 0.465 (basis plane,
"slab_like") and 0.483 (W-phase plane) on M1's 11 real megathrust events. The real figure rests on 97 DARTs in 11
events, so the gap needs a confidence interval before any term is added for it.

Subcommands

- ``dump``: runs check (b) exactly as v2_final_error.py does (same code, same arguments), and keeps the per-event
  arrays of ln(forecast / record) that the check pools: ``one_way`` is wrapped, and each call's input is matched by
  identity to its (forecast, world, subset) key in the check's own table. The check's JSON goes to raw/ next to the
  arrays, so its summary can be compared with the committed file. Direct solver runs are refused: the W-phase-plane
  forecasts must already be in raw/v2/check_plane.
- ``boot``: the bootstrap. Events are resampled with replacement, independently in the real set and the synthetic
  set; the statistic is the pooled within-event sigma (v2_final_error.one_way: events with >= 2 DARTs, sum of
  squares about each event's mean over sum of (n - 1)). Writes data/v2/magstream/check_b_gap.json.

The real per-DART ratios are M1's point-source scoring rows (runs/v2/m1ps/score.json of M1's run, copied once into
data/v2/m1/pointsource/dart_ratios.json): line, event, station, the cleaned first-wave ratio forecast / record, the
pre-origin noise and the observed first-wave peak (SNR >= 10 is peak >= 10 x noise, as M1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT / "scripts"))

VERSION = "v2-checkb-gap-1"
RAW = ROOT / "raw" / "v2" / "check_b_gap"
OUT = ROOT / "data" / "v2" / "magstream" / "check_b_gap.json"
REAL_ROWS = ROOT / "data" / "v2" / "m1" / "pointsource" / "dart_ratios.json"
STORE_8M = ROOT / "raw" / "v2" / "greens" / "kuril_kamchatka_pacific_4m_c2_36h" / "greens.npz"
REAL_WORLD = "discrepancy_and_real_record"
# the pairs compared: M1's real line against the check's forecast of the same geometry
PAIRS = {"basis_plane": ("slab_like", "released_with_layer"),
         "wphase_plane": ("wphase_plane", "released_wphase_plane")}
SUBSETS = ("all", "snr_ge_10")
B = 20000
BOOT_SEED = 20261220


def log(msg: str) -> None:
    print(f"[check-b-gap] {msg}", flush=True)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return p.name


# ================================================================================================ dump


def cmd_dump(a) -> None:
    import v2_final_error as FE

    captured: dict[tuple, list[np.ndarray]] = {}
    orig = FE.one_way

    def capture(xs):
        lr = sys._getframe(1).f_locals.get("lr")
        if isinstance(lr, dict):
            for key, v in lr.items():
                if v is xs:
                    captured[key] = [np.asarray(x, np.float64) for x in xs]
        return orig(xs)

    run_orig = FE.PlaneRuns.run

    def run_cached_only(self, todo, workers):
        missing = {self.path(s).name for s in todo if not self.path(s).exists()}
        if missing:
            raise SystemExit(f"{len(missing)} W-phase-plane forecasts are not in {_rel(self.dir)}: this script "
                             "does not run the solver")
        return run_orig(self, todo, workers)

    FE.one_way = capture
    FE.PlaneRuns.run = run_cached_only
    RAW.mkdir(parents=True, exist_ok=True)
    out_json = RAW / f"check_{a.tag}.json"
    ns = argparse.Namespace(store=str(a.store), n=a.n, discrepancy=str(a.discrepancy), m1_summary=str(FE.M1_SUMMARY),
                            zone=FE.ZONE, out=str(out_json), realdays_root=str(ROOT), plane_forecast=True,
                            workers=1, truth_params="")
    FE.cmd_check(ns)
    arrs = {}
    for (k, w, sub), xs in captured.items():
        name = f"{k}|{w}|{sub}"
        arrs[name + "|x"] = np.concatenate(xs) if xs else np.zeros(0)
        arrs[name + "|n"] = np.array([x.size for x in xs], np.int64)
    np.savez(RAW / f"arrays_{a.tag}.npz", **arrs)
    meta = {"tag": a.tag, "check_json": _rel(out_json), "discrepancy": _rel(Path(a.discrepancy)),
            "discrepancy_sha256": _sha(Path(a.discrepancy)),
            "discrepancy_version": json.loads(Path(a.discrepancy).read_text())["version"],
            "store_sha256": _sha(Path(a.store)), "n": a.n}
    (RAW / f"arrays_{a.tag}.json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"{len(captured)} keys captured -> {_rel(RAW / f'arrays_{a.tag}.npz')}")


# ================================================================================================ boot


def within(groups: list[np.ndarray]) -> tuple[float, int]:
    """Pooled within-event sigma (v2_final_error.one_way): events with >= 2 values."""
    ss = dof = 0.0
    for v in groups:
        if v.size >= 2:
            ss += float(np.sum((v - v.mean()) ** 2))
            dof += v.size - 1
    return (math.sqrt(ss / dof) if dof else float("nan")), int(dof)


def _suff(groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per-event sum of squares about the mean and dof (0 for single-DART events): the bootstrap's sufficient
    statistics."""
    ss = np.array([float(np.sum((v - v.mean()) ** 2)) if v.size >= 2 else 0.0 for v in groups])
    dof = np.array([v.size - 1 if v.size >= 2 else 0 for v in groups], np.float64)
    return ss, dof


def boot_within(groups: list[np.ndarray], rng: np.random.Generator, b: int) -> np.ndarray:
    ss, dof = _suff(groups)
    n = len(groups)
    idx = rng.integers(0, n, size=(b, n))
    s, d = ss[idx].sum(1), dof[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.where(d > 0, s / d, np.nan))


def jackknife_se(groups: list[np.ndarray]) -> float:
    ss, dof = _suff(groups)
    n = len(groups)
    th = np.array([math.sqrt((ss.sum() - ss[i]) / (dof.sum() - dof[i])) for i in range(n)])
    return float(math.sqrt((n - 1) / n * np.sum((th - th.mean()) ** 2)))


def _ci(x: np.ndarray, lev: float = 0.95) -> list[float]:
    x = x[np.isfinite(x)]
    q = (1 - lev) / 2
    return [round(float(np.quantile(x, q)), 4), round(float(np.quantile(x, 1 - q)), 4)]


def real_groups(rows: list[dict], line: str, sub: str) -> list[np.ndarray]:
    ev: dict[str, list[float]] = {}
    for r in rows:
        if r["line"] != line:
            continue
        if sub == "snr_ge_10" and not r["fw_obs_peak_m"] >= 10.0 * r["obs_noise_m"]:
            continue
        ev.setdefault(r["event"], []).append(math.log(r["fw_ratio"]))
    return [np.array(v) for v in ev.values()]


def syn_groups(z, key: str) -> list[np.ndarray]:
    x, n = z[key + "|x"], z[key + "|n"]
    out, i = [], 0
    for k in n:
        if k:
            out.append(np.asarray(x[i:i + k], np.float64))
        i += int(k)
    return out


def cmd_boot(a) -> None:
    real = json.loads(REAL_ROWS.read_text())
    rows = real["rows"]
    res = {"version": VERSION, "what": __doc__.splitlines()[0],
           "real": {"from": _rel(REAL_ROWS), "sha256": _sha(REAL_ROWS)},
           "bootstrap": {"B": a.b, "seed": BOOT_SEED, "unit": "event, with replacement, independently in the real "
                         "and the synthetic set", "ci": "95 % percentile", "statistic": "pooled within-event sigma "
                         "of ln(forecast / record) (v2_final_error.one_way)"},
           "rule": ("pre-registered (docs/v2/oracle.md): the gap is real only if the 95 % percentile CI of "
                    "sigma_within(real) - sigma_within(synthetic), all usable DARTs, excludes zero for BOTH pairs "
                    "(basis plane: slab_like vs released_with_layer; W-phase plane: wphase_plane vs "
                    "released_wphase_plane). Otherwise stop: no term is added"),
           "worlds": {}}
    for tag in a.tags:
        meta = json.loads((RAW / f"arrays_{tag}.json").read_text())
        z = np.load(RAW / f"arrays_{tag}.npz")
        chk = json.loads((ROOT / meta["check_json"]).read_text())
        w = {"discrepancy": meta["discrepancy"], "discrepancy_sha256": meta["discrepancy_sha256"],
             "discrepancy_version": meta["discrepancy_version"],
             "store_sha256": meta["store_sha256"], "n_draws": meta["n"], "n_events": chk["n_events"], "pairs": {}}
        rng = np.random.Generator(np.random.PCG64([BOOT_SEED, len(res["worlds"])]))
        for pair, (line, fc) in PAIRS.items():
            w["pairs"][pair] = {}
            for sub in SUBSETS:
                rg = real_groups(rows, line, sub)
                sg = syn_groups(z, f"{fc}|{REAL_WORLD}|{sub}")
                # the arrays must give the check's own numbers
                pub = chk["spreads"][fc][REAL_WORLD][sub]["sigma_within_event"]
                sw_s, dof_s = within(sg)
                if abs(round(sw_s, 4) - pub) > 1e-9:
                    raise SystemExit(f"{tag} {fc} {sub}: arrays give {sw_s:.4f}, the check {pub}")
                sw_r, dof_r = within(rg)
                br, bs = boot_within(rg, rng, a.b), boot_within(sg, rng, a.b)
                d, dv = br - bs, br ** 2 - bs ** 2
                term = np.sqrt(np.clip(dv, 0.0, None))
                se_r, se_s = jackknife_se(rg), jackknife_se(sg)
                w["pairs"][pair][sub] = {
                    "real": {"line": line, "n": int(sum(v.size for v in rg)), "n_events": len(rg), "dof": dof_r,
                             "sigma_within": round(sw_r, 4), "boot_ci": _ci(br), "jackknife_se": round(se_r, 4)},
                    "synthetic": {"forecast": fc, "n": int(sum(v.size for v in sg)), "n_events": len(sg),
                                  "dof": dof_s, "sigma_within": round(sw_s, 4), "boot_ci": _ci(bs),
                                  "jackknife_se": round(se_s, 4)},
                    "gap_sigma": round(sw_r - sw_s, 4), "gap_sigma_ci": _ci(d),
                    "gap_sigma_share_le_0": round(float(np.mean(d[np.isfinite(d)] <= 0)), 4),
                    "gap_sigma_jackknife_z": round((sw_r - sw_s) / math.hypot(se_r, se_s), 2),
                    "gap_variance": round(sw_r ** 2 - sw_s ** 2, 4), "gap_variance_ci": _ci(dv),
                    "term_quadrature": round(math.sqrt(max(sw_r ** 2 - sw_s ** 2, 0.0)), 4),
                    "term_quadrature_ci": _ci(term)}
        allp = [w["pairs"][p]["all"]["gap_sigma_ci"] for p in PAIRS]
        w["gap_real"] = bool(all(ci[0] > 0 or ci[1] < 0 for ci in allp))
        res["worlds"][tag] = w
        log(f"{tag}: " + json.dumps({p: {s: {k: v[k] for k in ("gap_sigma", "gap_sigma_ci", "term_quadrature",
                                                                   "term_quadrature_ci")}
                                         for s, v in w["pairs"][p].items()} for p in PAIRS}) +
            f" -> gap real: {w['gap_real']}")
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    log(f"wrote {_rel(OUT)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("dump")
    d.add_argument("--tag", required=True)
    d.add_argument("--store", default=str(STORE_8M))
    d.add_argument("--discrepancy", default=str(ROOT / "data" / "v2" / "discrepancy" / "discrepancy.json"))
    d.add_argument("--n", type=int, default=1000)
    b = sp.add_parser("boot")
    b.add_argument("--tags", nargs="+", required=True)
    b.add_argument("--b", type=int, default=B)
    a = ap.parse_args()
    {"dump": cmd_dump, "boot": cmd_boot}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
