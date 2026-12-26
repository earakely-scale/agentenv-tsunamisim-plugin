#!/usr/bin/env python3
"""Mwp and the P picker on the P-window store (docs/v3/seismic_tools.md, 3.1): records with known point sources are
made from the store's vertical traces, with and without real noise, and the tools' errors are measured.

Sources: three mechanisms (a 20-degree thrust, rake 90; a vertical strike-slip, rake 0; a 45-degree normal fault,
rake -90; strike 0) at depths on the store's nodes, Mw 6.5-9.0, a triangular moment rate starting at the origin with
the GCMT half-duration 1.05e-8 M0^(1/3) (dyne cm), as the W-phase round trip uses. Receivers: every 5 degrees of
distance from 5 to 90 on the store's nodes (no interpolation) at eight azimuths, 22.5-337.5 every 45 (none on a
nodal plane of the three mechanisms).

A record is the store's vertical displacement for a step moment at the node (``store.PWindow`` applied, as the
world's synthesis applies it: the pre-P numerical part removed, zero before P - 60 s), times M0, convolved with the
moment rate, differenced to ground velocity (m/s), on the store's 5 samples/s lattice, from P - 420 s (zeros before
the store's window) to the window's end at P + 600 s. With noise, a real P-band record (scripts/v3_fetch_seisnoise.py
extract: counts at 5 samples/s) divided by its channel's sensitivity is added: draw c takes station c mod N of the
day's N stations and its segment c div N from D 00:00 on (one record's length each); a segment with a gap is skipped.

Measured, per record: the picker (tools.picker.pick_p, defaults; search window iasp91 P +- 30 s, the time the agent
would predict) against the store's own P (the node's first arrival in the store's model) and iasp91's first P (P,
or the upgoing p where iasp91 has no P: 5 degrees from 60 km); Mwp (tools.mwp.station_mwp) with the store's P and,
separately, with the pick as the onset, the window ending at iasp91's first S (S or s) or P + 120 s; with noise, the
picker on the noise segment alone (false triggers). Per source: the network Mwp of stations at 15-90 degrees
(PTWC's teleseismic use) and at 5-90 degrees, with and without the Whitmore correction, against the true Mw.
``--cut-pre S`` zeroes the synthetic before the store's P - S, to
see what the store's pre-P numerical content does to the picks.

usage:
  v3_seis_pcheck.py NPY_DIR META_DIR OUT_JSON [--noise P_NPZ --day-json DAY_JSON --book BOOK_JSON]
                     [--depths 5,15,25,40,60] [--mw 6.5,7.0,7.5,8.0,8.5,9.0] [--rows ROWS_JSONL]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MECHS = {"thrust": (0.0, 20.0, 90.0), "strikeslip": (0.0, 90.0, 0.0), "normal": (0.0, 45.0, -90.0)}
DISTS = tuple(float(d) for d in range(5, 91, 5))
AZS = tuple(22.5 + 45.0 * k for k in range(8))   # off the mechanisms' nodal planes
PRE_S = 420.0              # record start before the store's P (Mwp: 60 s SNR lead + 300 s baseline + 60 s gap)
SEARCH_S = 30.0            # picker search window: iasp91 P +- this
NOISE_OFFSET_S = 3600.0    # noise segments start this long after the day's span start (D - 1 h): D 00:00
INT_GAP = np.iinfo(np.int32).min
TELE = (15.0, 90.0)
QUANT = (0.05, 0.25, 0.5, 0.75, 0.95)


def m0_of(mw: float) -> float:
    return 10 ** (1.5 * mw + 9.1)


def half_duration(m0: float) -> float:
    return 1.05e-8 * (m0 * 1e7) ** (1.0 / 3.0)


def triangle_rate(h: float, dt: float) -> np.ndarray:
    """A triangular moment rate of half-duration h on [0, 2h], sampled every dt, summing to 1 (unit moment)."""
    n = max(1, math.ceil(2 * h / dt))
    t = dt * np.arange(n + 1)
    r = np.clip(1.0 - np.abs(t - h) / h, 0.0, None) if h > 0 else np.array([1.0])
    return r / r.sum()


def vertical_step(g10: np.ndarray, m6: np.ndarray, az: float) -> np.ndarray:
    """Up displacement for a step moment m6 [N m] from a node's elastic10 traces g10 [10, n] (store.py's formula)."""
    from tsunamisim_v3.seismic import store as S

    f = S.mt_weights(m6, az)
    return -(f[0] * g10[5] + f[1] * g10[6] + f[2] * g10[7] + f[5] * g10[9])


def record(gstep: np.ndarray, i_first: int, dt: float, t0: float, tp: float, m0: float, h: float):
    """(t_start, velocity) from P - PRE_S to the end of the node's trace (gstep the up displacement per N m from
    lattice sample i_first)."""
    u = m0 * np.convolve(gstep, triangle_rate(h, dt))[: gstep.size]
    k_start = math.floor((tp - PRE_S - t0) / dt)
    pad = max(0, i_first - k_start)
    u = np.concatenate([np.zeros(pad), u])
    k0 = i_first - pad
    v = np.concatenate([[0.0], np.diff(u) / dt])
    return t0 + k0 * dt, v


def stats(a) -> dict:
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else None,
            **{f"p{round(q * 100):02d}": float(np.quantile(a, q)) for q in QUANT},
            "abs_p95": float(np.quantile(np.abs(a), 0.95)), "max_abs": float(np.abs(a).max())}


class Noise:
    """Real P-band noise in m/s: gap-free stretches of a day's P-band records (scripts/v3_fetch_seisnoise.py extract:
    RAW/noise/<D>_p.npz, int32 counts at 5 samples/s from the day's span start D - 1 h) divided by the channel's
    sensitivity (the station book's epoch of the channel the day's summary <D>.json names)."""

    def __init__(self, npz: Path, day_json: Path, book: Path):
        z = np.load(npz, allow_pickle=False)
        ids, t0, fs, data = z["ids"].tolist(), float(z["t0"]), float(z["fs"]), z["data"]
        if abs(fs - 5.0) > 1e-9:
            raise ValueError(f"P-band noise at {fs} samples/s")
        st = json.loads(Path(day_json).read_text())["stations"]
        eps = {}
        for e in json.loads(Path(book).read_text())["epochs"]:
            eps.setdefault((e["net"], e["sta"], e["loc"], e["cha"]), []).append(e)
        tmid = t0 + 3600.0 + 43200.0
        self.traces = []
        for i, sid in enumerate(ids):
            p = st.get(sid, {}).get("p")
            if not p:
                continue
            net, sta = sid.split(".")
            cand = [e for e in eps.get((net, sta, p["loc"], p["cha"]), [])
                    if e["start"] <= tmid and (e["end"] is None or tmid < e["end"])]
            if not cand or not cand[0].get("sensitivity"):
                continue
            x = data[i].astype(np.float64)
            x[data[i] == INT_GAP] = np.nan
            self.traces.append((f"{sid}.{p['loc']}.{p['cha']}", x / float(cand[0]["sensitivity"])))
        self.source = {"file": Path(npz).name, "sha256": hashlib.sha256(Path(npz).read_bytes()).hexdigest(),
                       "stations": len(self.traces), "span_start": t0}
        self.count = 0

    def take(self, n: int, dt: float) -> tuple[str, np.ndarray]:
        """The next gap-free n-sample segment: draw c goes to station c mod N, segment c div N; a segment holding a
        gap is skipped (the next draw is taken)."""
        for _ in range(4 * len(self.traces)):
            c = self.count
            self.count += 1
            sid, x = self.traces[c % len(self.traces)]
            j = c // len(self.traces)
            a = round(NOISE_OFFSET_S / dt) + j * n
            seg = x[a:a + n]
            if seg.size == n and np.all(np.isfinite(seg)):
                return f"{sid}#{j}", seg - seg.mean()
        raise RuntimeError("no gap-free noise segment left")


class PStore:
    """The P-window store v1 (bucket v3seis/pstore_v1/, built by the P-store stream): per source depth,
    ``pz_dDDDDDm.npy`` float32 [n_dist, 4, n] (depth in metres; the four vertical elastic10 traces G5, G6, G7, G9,
    down, for a step moment, m per N m) and the build's sidecar ``pz_dDDDDDm.json`` (distances, each node's trace
    start ``t0_s`` and the store model's first P ``p_begin_s``, s after the origin; the npy's SHA-256). Each node's
    trace is samples t0_s + k dt of the 5 samples/s lattice from the origin. Only the depths asked for are read; each
    file is checked against the sidecar's SHA-256. ``node_trace`` gives the trace as elastic10 [10, n] (zeros in the
    horizontal slots) with ``store.PWindow`` applied, as the world's synthesis applies it."""

    def __init__(self, npy_dir: Path, meta_dir: Path, depths_km: list[float], dt: float = 0.2):
        from tsunamisim_v3.seismic import store as S

        self.dt, self.t0 = dt, 0.0
        self.depths_km = np.asarray(depths_km, float)
        self.arr, self.side, self.files = [], [], []
        for z in depths_km:
            name = f"pz_d{round(z * 1000):05d}m"
            side = json.loads((Path(meta_dir) / f"{name}.json").read_text())
            raw = (Path(npy_dir) / f"{name}.npy").read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != side["sha256"]:
                raise ValueError(f"{name}.npy: sha256 {sha} is not the sidecar's {side['sha256']}")
            a = np.load(Path(npy_dir) / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if a.shape[0] != len(side["distances_deg"]) or a.shape[1] != 4:
                raise ValueError(f"{name}.npy: shape {a.shape}")
            self.arr.append(a)
            self.side.append(side)
            self.files.append({"file": f"{name}.npy", "sha256": sha, "bytes": len(raw), "shape": list(a.shape)})
        self.dists = np.asarray(self.side[0]["distances_deg"], float)
        for sd in self.side:
            if not np.array_equal(np.asarray(sd["distances_deg"], float), self.dists):
                raise ValueError("depth files on different distance grids")
        tp = np.array([sd["p_begin_s"] for sd in self.side], float)
        self.window = S.PWindow(tp_s=tp)

    def node_index(self, dist: float) -> int:
        i = int(np.argmin(np.abs(self.dists - dist)))
        if abs(self.dists[i] - dist) > 1e-6:
            raise ValueError(f"{dist} degrees is not a node")
        return i

    def tp(self, iz: int, ix: int) -> float:
        return float(self.side[iz]["p_begin_s"][ix])

    def node_trace(self, iz: int, ix: int) -> tuple[int, np.ndarray]:
        t0n = float(self.side[iz]["t0_s"][ix])
        i0 = round(t0n / self.dt)
        if abs(i0 * self.dt - t0n) > 1e-6:
            raise ValueError(f"node ({iz}, {ix}) starts off the lattice: {t0n}")
        g4 = np.asarray(self.arr[iz][ix], np.float64)
        g = np.zeros((10, g4.shape[-1]))
        g[[5, 6, 7, 9]] = g4
        return self.window.apply(iz, ix, g, i0, self.dt, self.t0)

    def describe(self) -> dict:
        return {"layout": "pz_dDDDDDm.npy [n_dist, 4, n] + sidecar json (t0_s, p_begin_s)", "dt": self.dt,
                "distances": [float(self.dists[0]), float(self.dists[-1]), int(self.dists.size)],
                "files": self.files, "window": self.window.to_json()}


def run(store, depths, mws, noise: Noise | None, cut_pre: float | None = None, threshold: float | None = None):
    from tsunamisim_v3.seismic import store as S
    from tsunamisim_v3.seismic.tools import arrivals, mwp, picker

    dt, t0 = store.dt, store.t0
    kw = {} if threshold is None else {"threshold": threshold}
    rows = []
    for z in depths:
        iz = int(np.argmin(np.abs(store.depths_km - z)))
        assert abs(store.depths_km[iz] - z) < 1e-6, f"depth {z} is not a node"
        for dist in DISTS:
            ix = store.node_index(dist)
            tp = store.tp(iz, ix)
            tt = arrivals.travel_times(dist, z, ("P", "p", "S", "s"))
            p_phase = min((ph for ph in ("P", "p") if ph in tt), key=lambda ph: tt[ph])
            tt = {"P": tt[p_phase], "S": min(tt[ph] for ph in ("S", "s") if ph in tt), "p_phase": p_phase}
            i_first, g = store.node_trace(iz, ix)
            for mech, (strike, dip, rake) in MECHS.items():
                m6 = S.fault_m6(strike, dip, rake, 1.0)
                for az in AZS:
                    gstep = vertical_step(g, m6, az)
                    for mw in mws:
                        m0, h = m0_of(mw), half_duration(m0_of(mw))
                        ts, v = record(gstep, i_first, dt, t0, tp, m0, h)
                        tt_rec = ts + dt * np.arange(v.size)
                        pre = np.abs(v[(tt_rec >= tp - 60.0) & (tt_rec < tp - 5.0)])
                        post = np.abs(v[(tt_rec >= tp) & (tt_rec < tp + 20.0)])
                        pre_ratio = float(pre.max() / post.max()) if pre.size and post.size and post.max() > 0 \
                            else None
                        if cut_pre is not None:
                            v = np.where(tt_rec < tp - cut_pre, 0.0, v)
                        search = (tt["P"] - SEARCH_S, tt["P"] + SEARCH_S)
                        nid, pk_noise = None, None
                        if noise is not None:
                            nid, seg = noise.take(v.size, dt)
                            v = v + seg
                            pn = picker.pick_p(seg, ts, dt, search, **kw)
                            pk_noise = None if pn is None else pn.time - tp
                        pk = picker.pick_p(v, ts, dt, search, **kw)
                        s_time = tt.get("S")
                        m_true = mwp.station_mwp(v, ts, dt, tp, s_time, dist)
                        m_pick = mwp.station_mwp(v, ts, dt, pk.time, s_time, dist) if pk else None
                        rows.append({"depth_km": z, "dist_deg": dist, "az": az, "mech": mech, "mw": mw,
                                     "half_duration_s": h, "tp_store": tp, "tp_iasp91": tt["P"],
                                     "p_phase": tt["p_phase"],
                                     "ts_iasp91": s_time, "noise": nid, "pre_p_ratio": pre_ratio,
                                     "noise_alone_pick_minus_store_p": pk_noise,
                                     "pick": None if pk is None else pk.to_dict(),
                                     "mwp_true_onset": m_true.to_dict(),
                                     "mwp_pick_onset": None if m_pick is None else m_pick.to_dict()})
    return rows


def summarise(rows) -> dict:
    from tsunamisim_v3.seismic.tools import mwp

    out = {"picker": {}, "mwp_station": {}, "mwp_network": []}
    bands = {"05-15": (5, 15), "15-30": (15, 30), "30-90": (30, 90)}
    for name, (a, b) in bands.items():
        sel = [r for r in rows if a <= r["dist_deg"] < b or (b == 90 and r["dist_deg"] == 90)]
        picked = [r for r in sel if r["pick"]]
        out["picker"][name] = {
            "records": len(sel), "picked": len(picked),
            "pick_minus_store_p": stats([r["pick"]["time"] - r["tp_store"] for r in picked]),
            "pick_minus_iasp91_p": stats([r["pick"]["time"] - r["tp_iasp91"] for r in picked]),
            "store_minus_iasp91_p": stats([r["tp_store"] - r["tp_iasp91"] for r in sel]),
            "within_1s_of_store_p": sum(abs(r["pick"]["time"] - r["tp_store"]) <= 1.0 for r in picked),
            "by_mw": {f"{mw:.1f}": {"records": sum(r["mw"] == mw for r in sel),
                                    "picked": sum(r["mw"] == mw for r in picked),
                                    "within_1s": sum(r["mw"] == mw and abs(r["pick"]["time"] - r["tp_store"]) <= 1
                                                     for r in picked)}
                      for mw in sorted({r["mw"] for r in sel})}}
        out["picker"][name]["pre_p_ratio_noise_free"] = stats([r["pre_p_ratio"] for r in sel])
        if any(r["noise"] for r in sel):
            out["picker"][name]["noise_alone_picked"] = sum(r["noise_alone_pick_minus_store_p"] is not None
                                                            for r in sel)
        st = {}
        for mw in sorted({r["mw"] for r in sel}):
            ok = [r for r in sel if r["mw"] == mw and r["mwp_true_onset"]["ok"]]
            st[f"{mw:.1f}"] = {"accepted": len(ok), "of": sum(r["mw"] == mw for r in sel),
                               "mwp_minus_mw": stats([r["mwp_true_onset"]["mwp"] - mw for r in ok])}
        out["mwp_station"][name] = st
    keys = sorted({(r["depth_km"], r["mech"], r["mw"]) for r in rows})
    for z, mech, mw in keys:
        sel = [r for r in rows if (r["depth_km"], r["mech"], r["mw"]) == (z, mech, mw)]
        ent = {"depth_km": z, "mech": mech, "mw": mw}
        for lab, lo in (("tele", TELE[0]), ("all", 5.0)):
            for onset in ("true_onset", "pick_onset"):
                st = [mwp.StationMwp(**r[f"mwp_{onset}"]) for r in sel
                      if r["dist_deg"] >= lo and r[f"mwp_{onset}"] is not None]
                nw = mwp.network_mwp(st, whitmore=True)
                ent[f"{lab}_{onset}"] = {"n": nw["n"], "mwp_mean": nw["mwp_mean"], "mwp_whitmore": nw["mwp"],
                                         "sd": nw["sd"]}
        out["mwp_network"].append(ent)
    net = out["mwp_network"]
    out["mwp_network_by_mw"] = {
        f"{mw:.1f}": {f"{lab}_{onset}_{kind}": stats([e[f"{lab}_{onset}"][kind] - mw for e in net if e["mw"] == mw
                                                      and e[f"{lab}_{onset}"][kind] is not None])
                      for lab in ("tele", "all") for onset in ("true_onset", "pick_onset")
                      for kind in ("mwp_mean", "mwp_whitmore")}
        for mw in sorted({e["mw"] for e in net})}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npy_dir", help="the P store's pz_dDDDDDm.npy files")
    ap.add_argument("meta_dir", help="their sidecars pz_dDDDDDm.json")
    ap.add_argument("out")
    ap.add_argument("--noise", help="a real day's P-band noise, RAW/noise/<D>_p.npz")
    ap.add_argument("--day-json", help="that day's summary, RAW/noise/<D>.json")
    ap.add_argument("--book", help="the station book, RAW/book.json")
    ap.add_argument("--depths", default="5,15,25,40,60")
    ap.add_argument("--mw", default="6.5,7.0,7.5,8.0,8.5,9.0")
    ap.add_argument("--rows", help="also write every record's result here (JSON lines)")
    ap.add_argument("--cut-pre", type=float, help="zero the synthetic before the store's P minus this (s): a test "
                    "of what the store's pre-P numerical content does")
    ap.add_argument("--threshold", type=float, help="the picker's STA/LTA threshold (default: the tool's)")
    a = ap.parse_args()
    depths = [float(x) for x in a.depths.split(",")]
    store = PStore(Path(a.npy_dir), Path(a.meta_dir), depths)
    noise = Noise(Path(a.noise), Path(a.day_json), Path(a.book)) if a.noise else None
    rows = run(store, depths, [float(x) for x in a.mw.split(",")], noise, a.cut_pre, a.threshold)
    if a.rows:
        Path(a.rows).write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = {"store": store.describe(), "noise": None if noise is None else noise.source,
           "settings": {"mechs": MECHS, "dists": DISTS, "azimuths": AZS, "pre_s": PRE_S, "search_s": SEARCH_S,
                        "depths_km": a.depths, "mw": a.mw, "cut_pre_s": a.cut_pre,
                        "threshold": a.threshold},
           "summary": summarise(rows)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"]["mwp_network_by_mw"], indent=0)[:3000])


if __name__ == "__main__":
    main()
