#!/usr/bin/env python3
"""The gauge false-signal test's measures for one model from v2_gauge_fsig.py's <out>/<tag>/rec/<index>/<version>__<gauge>.npz
(the protocol's statistic and measures, as the baseline harness computed the baseline's).

Per record (episode x zone gauge) and minute: log10 BF(m) = log10 mean_r exp(L_r(m)). Over the records present in
every requested version: the tail rates f(c) = P(log10 BF > c), c = 1, 2, real and simulated (the draws pooled), the
mean of min(BF, 1e3) and the mean log10 BF; episode-cluster bootstrap se (B resamples of episodes, seeded) and the
paired se of real - simulated. The qualify rule: at every minute, real f(1) and f(2) <= simulated + 2 paired se.
With --wave: the mean log10 BF of the wave version (and, with --ref-tag, the reference model's on the same records:
the candidate must keep >= 90 % of it).

usage: python3 scripts/v2_gauge_fsig_analyze.py <out> --tag T [--indices FILE] [--sims sim0,sim1] [--wave] [--ref-tag v08] --res PATH
       [--B 2000]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

FSIG_SEED = 20261223
CS = (1.0, 2.0)
CAP = 1e3


def lbf_of(f: Path):
    z = np.load(f)
    L = z["L"]
    meta = json.loads(str(z["meta"]))
    if L.shape[0] == 0:
        return None, meta, z["minutes"].tolist()
    return (logsumexp(L, axis=0) - np.log(L.shape[0])) / np.log(10.0), meta, z["minutes"].tolist()


def load(out: Path, tag: str, versions: list[str], indices: list[int] | None):
    base = out / tag / "rec"
    eps = sorted(int(p.name) for p in base.iterdir() if p.is_dir()) if base.exists() else []
    if indices is not None:
        eps = [i for i in eps if i in set(indices)]
    data, minutes = {}, None
    for i in eps:
        d = {}
        for f in (base / str(i)).glob("*.npz"):
            v, g = f.stem.split("__", 1)
            if v in versions:
                d.setdefault(g, {})[v] = f
        for g, fv in d.items():
            if not all(v in fv for v in versions):
                continue
            rec = {}
            for v in versions:
                lb, meta, mins = lbf_of(fv[v])
                minutes = mins
                rec[v] = (lb, meta)
            if any(rec[v][0] is None for v in versions):
                continue
            data[(i, g)] = rec
    return data, minutes


def main() -> int:
    a = sys.argv[1:]
    out = Path(a[0])
    g = lambda f, d=None: (a[a.index(f) + 1] if f in a else d)
    tag = g("--tag")
    sims = g("--sims", "sim0,sim1").split(",")
    B = int(g("--B", 2000))
    idx = [int(x) for x in Path(g("--indices")).read_text().split()] if g("--indices") else None
    wave = "--wave" in a
    versions = ["real"] + sims + (["wave"] if wave else [])
    data, minutes = load(out, tag, versions, idx)
    ref = None
    if wave and g("--ref-tag"):
        ref, _ = load(out, g("--ref-tag"), ["wave"], idx)
        data = {k: v for k, v in data.items() if k in ref}
    keys = sorted(data)
    eps = sorted({k[0] for k in keys})
    M = len(minutes)
    E = len(eps)
    pos = {e: j for j, e in enumerate(eps)}
    n = np.zeros(E)
    stats = {}

    def add(name, j, vec):
        stats.setdefault(name, np.zeros((E, M)))[j] += vec

    for k in keys:
        j = pos[k[0]]
        n[j] += 1
        r = data[k]["real"][0]
        S = np.stack([data[k][s][0] for s in sims])
        for c in CS:
            add(f"f{int(c)}_real", j, (r > c).astype(float))
            add(f"f{int(c)}_sim", j, (S > c).mean(axis=0))
        add("capbf_real", j, np.minimum(10.0 ** r, CAP))
        add("capbf_sim", j, np.minimum(10.0 ** S, CAP).mean(axis=0))
        add("lbf_real", j, r)
        add("lbf_sim", j, S.mean(axis=0))
        if wave:
            add("lbf_wave", j, data[k]["wave"][0])
            if ref is not None:
                add("lbf_wave_ref", j, ref[k]["wave"][0])
    est = {k: v.sum(axis=0) / n.sum() for k, v in stats.items()}
    rng = np.random.default_rng([FSIG_SEED, 3])
    W = np.stack([np.bincount(rng.integers(0, E, E), minlength=E).astype(float) for _ in range(B)])   # [B, E]
    nn = W @ n
    boot = {k: (W @ v) / nn[:, None] for k, v in stats.items()}                                     # [B, M]
    se = {k: v.std(axis=0, ddof=1) for k, v in boot.items()}
    table = []
    qualify = True
    for j, m in enumerate(minutes):
        row = {"minute": m}
        for b in ("f1", "f2", "capbf", "lbf"):
            r, s_ = est[f"{b}_real"][j], est[f"{b}_sim"][j]
            dse = float((boot[f"{b}_real"][:, j] - boot[f"{b}_sim"][:, j]).std(ddof=1))
            row[b] = {"real": float(r), "real_se": float(se[f"{b}_real"][j]), "sim": float(s_),
                      "sim_se": float(se[f"{b}_sim"][j]), "diff": float(r - s_), "diff_se_paired": dse,
                      "z_paired": float((r - s_) / dse) if dse > 0 else None}
            if b in ("f1", "f2"):
                ok = bool(r - s_ <= 2.0 * dse)
                row[b]["within_2se"] = ok
                qualify = qualify and ok
        allr = np.array([data[k]["real"][0][j] for k in keys])
        alls = np.array([data[k][s][0][j] for k in keys for s in sims])
        row["lbf_quantiles_real_sim"] = {str(q): [float(np.quantile(allr, q)), float(np.quantile(alls, q))]
                                         for q in (0.5, 0.9, 0.99)}
        row["lbf_max_real_sim"] = [float(allr.max()), float(alls.max())]
        if wave:
            row["wave_mean_lbf"] = {"est": float(est["lbf_wave"][j]), "se": float(se["lbf_wave"][j])}
            if ref is not None:
                ratio = boot["lbf_wave"][:, j] / boot["lbf_wave_ref"][:, j]
                row["wave_mean_lbf"].update(ref=float(est["lbf_wave_ref"][j]), ref_se=float(se["lbf_wave_ref"][j]),
                                            ratio=float(est["lbf_wave"][j] / est["lbf_wave_ref"][j]),
                                            ratio_se=float(ratio.std(ddof=1)))
        table.append(row)
    # per gauge at the last minute (descriptive)
    jl = len(minutes) - 1
    by_g = {}
    for k in keys:
        bg = by_g.setdefault(k[1], [0, 0.0, 0])
        bg[0] += int(data[k]["real"][0][jl] > 1)
        bg[1] += float(np.mean([data[k][s][0][jl] > 1 for s in sims]))
        bg[2] += 1
    by_class = {}
    for k in keys:
        c = data[k]["real"][1].get("mix_class")
        bc = by_class.setdefault(str(c), [0, 0])
        bc[0] += int(data[k]["real"][0][jl] > 1)
        bc[1] += 1
    secs = np.array([data[k][v][1].get("seconds", np.nan) for k in keys for v in versions], float)
    orders = np.bincount([int(data[k]["real"][1].get("p", 2)) for k in keys]).tolist()
    simchk = [data[k][s][1].get("sim", {}).get("max_abs_u_minus_eps_over_sigma") for k in keys for s in sims]
    simchk = [x for x in simchk if x is not None]
    res = {"tag": tag, "episodes": E, "records": int(n.sum()), "versions": versions, "minutes": minutes, "B": B,
           "qualify_calibration": qualify, "table": table,
           "gauges_over_10pct_real_f1_last": int(sum(1 for v in by_g.values() if v[0] / v[2] > 0.10)),
           "gauges": len(by_g),
           "real_f1_last_by_class": {c: [v[0] / v[1], v[1]] for c, v in sorted(by_class.items())},
           "top_gauges_last": sorted(([gid, v[0], round(v[1], 2), v[2]] for gid, v in by_g.items()),
                                     key=lambda x: -(x[1] - x[2]))[:10],
           "ar_orders_real": orders,
           "sim_check_max_abs_u_minus_eps_over_sigma": max(simchk) if simchk else None,
           "record_seconds": {"mean": float(np.nanmean(secs)), "p90": float(np.nanquantile(secs, 0.9)),
                              "sum_h": float(np.nansum(secs) / 3600.0)}}
    Path(g("--res")).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("tag", "episodes", "records", "qualify_calibration", "gauges",
                                          "gauges_over_10pct_real_f1_last", "real_f1_last_by_class", "ar_orders_real",
                                          "sim_check_max_abs_u_minus_eps_over_sigma", "record_seconds")}))
    for row in table:
        print(row["minute"], {b: (round(row[b]["real"], 4), round(row[b]["real_se"], 4), round(row[b]["sim"], 4),
                                  round(row[b]["sim_se"], 4), round(row[b]["diff_se_paired"], 4),
                                  row[b].get("within_2se")) for b in ("f1", "f2", "capbf", "lbf")},
              row.get("wave_mean_lbf", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
