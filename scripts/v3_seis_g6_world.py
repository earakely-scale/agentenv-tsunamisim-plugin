#!/usr/bin/env python3
"""G6 on the generator's own episodes: the seismic desk's posterior from the records as a season writes them.

The likelihood bench (``v3_seis_lik_bench.py``) simulates its episodes itself; this script reads episodes that
``v3_season.py rebuild --seismic`` built (world 3 onwards: the hidden noise switch, the continuous P band) and
evaluates the episode's own ``SeismicTerm`` (``v2_generate_season.seismic_term``, the one ``label`` adds to the
joined oracle) alone: no ComCat, no gauges. Rows are staged as the bench stages them: every catalogue row at the
first saved minute, then at each saved minute the rows still within ``--prune`` nats of the best at the one before.
Per episode it writes the bench's per-episode format (``truth``, ``rows_<m>``, ``L_<m>``: the rows alive when stage m
began and their log likelihood of every sample released by minute m), so ``v3_seis_sbc.py`` (G6_phase5, design C)
and ``v3_seis_g6_rule.py`` (the rule's null) read it unchanged, plus ``stats`` (JSON: the cost of every stage, the
rows kept, and each channel's band, noise sigma and whether its samples are whole counts).

``--outc`` writes the season catalogue's source-only coastal outcomes in the bench's format (H2, Z and observed per
row and zone at the season's zones; Z is the outcome for 1 m and for 3 m, decision D1), computed as the bench's were
(``catalogue.outcomes`` on the season's Green's functions, site factors on, no site term, no zone residual, ETAs from
the forecast travel-time field): a zone-integrated catalogue (V2's) stores no outcomes in its rows. ``--cat`` writes
its Mw. Both feed those two scripts.

``--prune`` sets the staging's pruning (50 nats, G6's; 150 for G7's second run, read by ``v3_seis_sbc.py --runs150``).

usage: v3_seis_g6_world.py --season-dir DIR --indices 1500,1501,... | --start a --stop b --out-dir DIR [--workers k]
                           [--prune 150]
       v3_seis_g6_world.py --season-dir DIR --outc OUT.npz --cat CAT.npz [--workers k]
       v3_seis_g6_world.py --summary DIR --out JSON     (decisiveness, cost and the channels' sigma of a finished run)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v2_generate_season as G
from v3_seis_g6_rule import TABLES

from tsunamisim_v2.oracle import SBC_CHECK_MIN

PRUNE_NATS = 50.0
DIAG_MIN = (2, 3, 4, 5, 6)
MINUTES = tuple(sorted({2, 3, *DIAG_MIN, *TABLES["min4+"], *SBC_CHECK_MIN}))
_W: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def channel_stats(seis) -> list[dict]:
    out = []
    for ch in seis.channels:
        y = np.asarray(ch.y, np.float64)
        f = np.isfinite(y)
        out.append({"store": ch.store, "sigma": float(ch.model["sigma"]), "p": int(ch.model["p"]),
                    "whole_counts": bool(np.all(y[f] == np.rint(y[f]))), "samples": int(f.sum())})
    return out


def clip_check(cfg, seis, eid: str, truth: int, minutes) -> dict:
    """World 6 (option B, b2): at every minute, the truth row's interval of A at its true shift (``SeismicTerm.
    clip_intervals``) holds the station's drawn A (hidden fields), lo exp(-a) < A <= hi exp(-a) with the event
    amplitude a, and the truth is never 'bad'. Counts the groups with a full scale, those that clipped, their clipped
    samples (and how many of them have an assumed full scale), the violations and the (group, minute) pairs where
    the interval is not (0, inf)."""
    from tsunamisim_v3.seismic import world as SW

    out = {"groups": 0, "clipped_groups": 0, "clipped_samples": 0, "clipped_channels": 0,
           "clipped_channels_fs_assumed": 0, "clipped_samples_fs_assumed": 0, "violations": 0, "bad": 0,
           "cut": 0}
    if not any(ch.fs is not None for ch in seis.channels):
        return out
    fields = json.loads((cfg.dir / SW.FIELDS_DIR / f"{eid}.json").read_text())
    ev_a, ev_t = float(fields["event"]["log_a"]), float(fields["event"]["tau_s"])
    draw: dict = {}
    for c in fields["channels"]:
        if c["modelled"]:
            g = draw.setdefault((c["id"], SW.KEY_OF[c["band"]]), {"A": float(c["A"]), "tau": float(c["tau_s"]),
                                                                  "n": 0, "ch": 0, "na": 0, "cha": 0})
            n = int(c.get("n_clip", 0))
            g["n"] += n
            g["ch"] += int(n > 0)
            g["na"] += n if c.get("fs_assumed") else 0
            g["cha"] += int(n > 0 and bool(c.get("fs_assumed")))
    iv = seis.clip_intervals(np.array([truth]), 60.0 * np.asarray(minutes, np.float64))
    E = math.exp(-ev_a)
    for (sid, key), (shifts, lo, hi, bad) in iv.items():
        g = draw[(sid, key)]
        out["groups"] += 1
        out["clipped_groups"] += int(g["n"] > 0)
        out["clipped_samples"] += g["n"]
        out["clipped_channels"] += g["ch"]
        out["clipped_samples_fs_assumed"] += g["na"]
        out["clipped_channels_fs_assumed"] += g["cha"]
        j = np.flatnonzero(shifts == round((g["tau"] + ev_t) / seis.responses[key].dt))
        if j.size != 1:
            out["violations"] += 1
            continue
        lo_, hi_, bad_ = lo[0, j[0]], hi[0, j[0]], bad[0, j[0]]
        out["bad"] += int(bad_.sum())
        out["violations"] += int(np.sum(~((lo_ * E < g["A"]) & (g["A"] <= hi_ * E))))
        out["cut"] += int(np.sum((lo_ > 0.0) | np.isfinite(hi_)))
    return out


def episode(cfg, ph, index: int, out_dir: Path, minutes=MINUTES, prune: float = PRUNE_NATS) -> dict:
    eid = G.episode_id(cfg.season, cfg.seed, index)
    row = json.loads((cfg.dir / "manifest.d" / f"{eid}.json").read_text())
    truth = G.quake_row(cfg, index, ph.cat.n)
    if row["scenario"].get("row") is not None and int(row["scenario"]["row"]) != truth:
        raise SystemExit(f"episode {index}: the manifest's row is not the draw's")
    ed = G.load_event(cfg.dir / "root", row["event_row"])
    t0 = time.perf_counter()
    seis = G.seismic_term(cfg, ph, ed, eid, float(ed.origin))
    t_build = time.perf_counter() - t0
    alive = np.arange(ph.cat.n, dtype=np.int64)
    arrays: dict[str, np.ndarray] = {"truth": np.array(truth)}
    stages = []
    for m in minutes:
        ts = time.perf_counter()
        L = seis.loglik(alive, np.array([60.0 * m]), 0)[:, 0] if alive.size > 1 else np.zeros(alive.size)
        kept = alive[L >= L.max() - prune]
        w = np.exp(L - L.max())
        w /= w.sum()
        arrays[f"rows_{m}"], arrays[f"L_{m}"] = alive, L
        stages.append({"min": m, "rows": int(alive.size), "kept": int(kept.size), "ess": float(1.0 / (w @ w)),
                       "truth_kept": bool(truth in set(kept.tolist())), "s": round(time.perf_counter() - ts, 3),
                       "stations_with_signal": seis.stats.get("stations_with_signal") if alive.size > 1 else None})
        alive = kept
    stats = {"index": index, "build_s": round(t_build, 3), "stages": stages, "channels": channel_stats(seis),
             "prune_nats": prune, "version": seis.version, "clip": clip_check(cfg, seis, eid, truth, minutes)}
    arrays["stats"] = np.array(json.dumps(stats))
    tmp = out_dir / f"ep_{index}.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.replace(out_dir / f"ep_{index}.npz")
    return stats


def _job(index: int):
    try:
        st = episode(_W["cfg"], _W["ph"], index, _W["out"], prune=_W.get("prune", PRUNE_NATS))
        return index, round(st["build_s"] + sum(s["s"] for s in st["stages"]), 1), None
    except Exception as e:                                    # noqa: BLE001 (reported per episode, then raised)
        return index, None, f"{type(e).__name__}: {e}"


def run(a) -> None:
    sd = Path(a.season_dir)
    cfg = G.season_config(sd)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx = [int(x) for x in a.indices.split(",")] if a.indices else list(range(a.start, a.stop))
    todo = [i for i in idx if not (out / f"ep_{i}.npz").exists()]
    ph = G.Physics(cfg)
    G.seismic_setup(cfg, ph)
    _W.update(cfg=cfg, ph=ph, out=out, prune=float(a.prune))
    log(f"g6-world: {len(todo)} of {len(idx)} episodes, minutes {list(MINUTES)}, pruning at {a.prune} nats")
    t0 = time.time()
    failed = {}
    if a.workers <= 1:
        res = map(_job, todo)
    else:
        pool = G._context().Pool(a.workers)
        res = pool.imap_unordered(_job, todo)
    for k, (i, s, err) in enumerate(res, 1):
        if err:
            failed[i] = err
        log(f"episode {i}: {err or f'{s} s'} ({k} of {len(todo)}, {time.time() - t0:.0f} s)")
    if failed:
        raise SystemExit(f"failed: {failed}")


def _etas_job(item):
    from tsunamisim_core import forecast
    from tsunamisim_v2 import catalogue as C
    cat, zones = _W["ph"].cat, _W["ph"].zones
    res = [(k, C.zone_etas(float(cat.hypo[k, 0]), float(cat.hypo[k, 1]), float(cat.mw[k]), zones)) for k in item[1]]
    forecast._FIELDS.clear()
    return res


def _outc_job(span):
    from tsunamisim_v2 import catalogue as C
    a, b = span
    ph = _W["ph"]
    cat = ph.cat
    lo, hi = int(cat.indptr[a]), int(cat.indptr[b])
    sub = {"mw": np.asarray(cat.mw[a:b]), "indptr": np.asarray(cat.indptr[a:b + 1]) - lo,
           "units": np.asarray(cat.units[lo:hi]), "slip_m": np.asarray(cat.slip[lo:hi])}
    o = C.outcomes(ph.store, ph.zones, sub, _W["etas"][a:b], np.zeros((b - a, len(ph.zones))), ph.site_table)
    return a, {k: o[k] for k in ("H2", "Z", "observed")}


def outcomes(a) -> None:
    from tsunamisim_v2 import catalogue as C
    cfg = G.season_config(Path(a.season_dir))
    ph = G.Physics(cfg)
    cat = ph.cat
    _W["ph"] = ph
    t0 = time.time()
    groups: dict = {}
    for k in range(cat.n):
        groups.setdefault(C.field_key(float(cat.hypo[k, 0]), float(cat.hypo[k, 1]), float(cat.mw[k])), []).append(k)
    etas = np.zeros((cat.n, len(ph.zones)))
    items = sorted(groups.items(), key=lambda kv: kv[1][0])
    with G._context().Pool(a.workers) as pool:
        for res in pool.imap_unordered(_etas_job, items, chunksize=8):
            for k, e in res:
                etas[k] = e
    log(f"etas: {len(groups)} travel-time fields in {time.time() - t0:.0f} s")
    _W["etas"] = etas
    spans = [(s, min(cat.n, s + 100)) for s in range(0, cat.n, 100)]
    acc = {}
    with G._context().Pool(a.workers) as pool:
        for s, o in pool.imap_unordered(_outc_job, spans):
            acc[s] = o
    res = {k: np.concatenate([acc[s][k] for s, _ in spans]) for k in ("H2", "Z", "observed")}
    log(f"outcomes in {time.time() - t0:.0f} s")
    np.savez(a.outc, H2=res["H2"].astype(np.float64), Z=res["Z"].astype(np.float64), observed=res["observed"],
             eta=etas, zone_ids=np.array([z["zone_id"] for z in ph.zones]))
    np.savez(a.cat, mw=np.asarray(cat.mw, np.float64))
    print(json.dumps({"rows": int(cat.n), "zones": len(ph.zones),
                      "observed_per_row_mean": round(float(res["observed"].sum(1).mean()), 2),
                      "h2_above_0_3_share": round(float((res["H2"] > 0.3).mean()), 4),
                      "z_above_1_share": round(float((res["Z"] > 1.0).mean()), 4)}))


def summary(a) -> None:
    files = sorted(Path(a.summary).glob("ep_*.npz"), key=lambda f: int(f.stem.split("_")[-1]))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    S = [json.loads(str(np.load(f)["stats"])) for f in files]
    E = len(S)
    dec = {}
    for m in DIAG_MIN:
        st = [next(s for s in x["stages"] if s["min"] == m) for x in S]
        dec[str(m)] = {"more_than_one_row_kept": sum(s["kept"] > 1 for s in st),
                       "ess_above_1_05": sum(s["ess"] > 1.05 for s in st),
                       "truth_pruned": sum(not s["truth_kept"] for s in st),
                       "rows_kept_median": float(np.median([s["kept"] for s in st])),
                       "rows_kept_q90": float(np.quantile([s["kept"] for s in st], 0.9))}
    cost = np.array([x["build_s"] + sum(s["s"] for s in x["stages"]) for x in S])
    build = np.array([x["build_s"] for x in S])
    first = {str(m): float(np.mean([next(s["s"] for s in x["stages"] if s["min"] == m) for x in S])) for m in (2, 3, 4)}
    sig = {}
    for band in sorted({c["store"] for x in S for c in x["channels"]}):
        v = np.array([c["sigma"] for x in S for c in x["channels"] if c["store"] == band])
        whole = all(c["whole_counts"] for x in S for c in x["channels"] if c["store"] == band)
        sig[band] = {"channels": int(v.size), "min": float(v.min()), "q01": float(np.quantile(v, 0.01)),
                     "q05": float(np.quantile(v, 0.05)), "median": float(np.median(v)),
                     "below_1": int((v < 1).sum()), "below_2": int((v < 2).sum()), "below_3": int((v < 3).sum()),
                     "below_3_share": round(float((v < 3).mean()), 4), "whole_counts": whole,
                     # the rounding's variance against the innovation's: (1/12) / sigma^2
                     "rounding_var_share_max": float(1.0 / 12.0 / v.min() ** 2),
                     "rounding_var_share_median": float(1.0 / 12.0 / np.median(v) ** 2)}
    clip = {k: int(sum(x.get("clip", {}).get(k, 0) for x in S)) for k in
            ("groups", "clipped_groups", "clipped_samples", "clipped_channels", "clipped_channels_fs_assumed",
             "clipped_samples_fs_assumed", "violations", "bad", "cut")}
    clip["episodes_with_clipping"] = int(sum(x.get("clip", {}).get("clipped_groups", 0) > 0 for x in S))
    out = {"episodes": E, "prune_nats": S[0]["prune_nats"] if S else None, "decisiveness": dec, "clip": clip,
           "cost_s": {"mean": float(cost.mean()), "median": float(np.median(cost)), "q90": float(np.quantile(cost, 0.9)),
                      "max": float(cost.max()), "build_mean": float(build.mean()), "stage_mean_s": first},
           "channel_sigma": sig, "version": S[0]["version"] if S else None}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season-dir", default="")
    ap.add_argument("--indices", default="")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--prune", type=float, default=PRUNE_NATS, help="the staging's pruning (nats; G7: 150)")
    ap.add_argument("--outc", default="")
    ap.add_argument("--cat", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.summary:
        summary(a)
    elif a.outc:
        outcomes(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
