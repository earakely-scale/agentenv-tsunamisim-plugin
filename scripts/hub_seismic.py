"""Seismograms in the published dataset and the replay Space: the file format of an event folder's ``seismic/``, its
checks, the terms per network, the size estimate and the display block. Nothing here uploads anything.

    .venv/bin/python scripts/hub_seismic.py sizes [--episodes 10000] [--measured <season dir>]
    .venv/bin/python scripts/hub_seismic.py check <event folder>/seismic

**Format** (``tsunamisim-seismic/3``; docs/hub.md, "Seismograms"). Three files under ``root/events/<id>/seismic/``:

- ``stations.json``: ``format``, ``noise_day``, ``bands`` (sampling interval per band), ``networks`` and one entry per
  station (position, latency, and per band its channel, units, sensitivity, response and ``full_scale_counts``, the
  digitizer's range: a sample at +-full scale is clipped). ``stand_in: true`` marks made-up
  data: a release build refuses it.
- ``w.npz`` (1 sample/s) and ``p.npz`` (5 samples/s), deflated (``numpy.savez_compressed``): ``ids``
  (network.station.channel), ``t0`` (epoch seconds of each trace's first sample), ``ptr`` (trace k is samples ptr[k]
  to ptr[k+1]), ``order`` (uint8 per trace) and ``z``: the int32 samples, stored exactly as the byte planes of the
  zigzagged residuals of a fixed predictor (``encode``): per trace the difference of order 1, 2, 3 or 4, modulo
  2**32 and restarting at the trace's first sample, whichever has the smallest sum of absolute residuals (FLAC's
  fixed predictors). A gap is the value ``GAP``. About 135 GB for five seasons of 2,000 episodes.

Format 2 (``tsunamisim-seismic/2``, world 5 pilots; never published) had no ``full_scale_counts`` and never
clipped. Format 1 (``tsunamisim-seismic/1``, the first pilot builds; never published) also had no ``order``: ``z`` was
the first differences of all the traces' samples in one run. The readers take all three; ``write_event`` writes
format 3.

Every key is on an allow-list: a file with any other key stops the build, so a private draw, seed or catalogue row
cannot be published by accident.

**Unmodelled channels** (``strip_channels``). The channels an episode does not model (the hidden fields' channels
with ``modelled`` false: the stations nearest the source and those beyond the stores' reach) carry noise and no
signal. The desk serves them as no data (``tsunamisim_v3.seismic.desk``, v3-desk-5), and the publish step strips
them from the files the same way, so the published folder is what the generator writes for a station without that
channel (``world.write_files``)."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "tsunamisim-seismic/3"                   # 3: full_scale_counts per band (clipping); 2: per-trace fixed
FORMAT_2 = "tsunamisim-seismic/2"                 # predictor, ``order``; 1: one first difference
FORMAT_1 = "tsunamisim-seismic/1"
_K2 = frozenset({"ids", "t0", "ptr", "order", "z"})
NPZ_KEYS_OF = {FORMAT_1: frozenset({"ids", "t0", "ptr", "z"}), FORMAT_2: _K2, FORMAT: _K2}
ORDERS = (1, 2, 3, 4)                              # the fixed predictors' orders
FILES = ("stations.json", "w.npz", "p.npz")
BANDS = {"w": 1.0, "p": 0.2}                       # sampling interval, s
GAP = np.int32(-2_147_483_648)
TOP_KEYS = {"format", "noise_day", "bands", "networks", "stations", "stand_in", "note"}
STATION_KEYS = {"id", "lat", "lon", "elevation_m", "latency_s", "bands"}
BAND_KEYS_2 = {"channel", "units", "sensitivity", "lowpass_hz", "response"}
BAND_KEYS = BAND_KEYS_2 | {"full_scale_counts"}
NPZ_KEYS = NPZ_KEYS_OF[FORMAT]
NETWORKS = ROOT / "hub" / "v3" / "networks.json"
TOOLS = ("predicted_arrivals", "pick_p", "mwp", "wphase")          # the seismic tools' names (seismic_tools.md, 10)
SHOWN = 12                                         # stations in the replay's record section
WINDOW = {"w": (-600.0, 3600.0, 10.0), "p": (-60.0, 1500.0, 2.0)}  # from, to, bin (s after the origin)


# ---------------------------------------------------------------- samples

def _planes(zz: np.ndarray) -> np.ndarray:
    return np.asarray(zz, "<u4").view(np.uint8).reshape(-1, 4).T.reshape(-1).copy()


def _unplanes(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.uint8)
    if z.size % 4:
        raise ValueError("encoded samples: the length is not a multiple of 4")
    return z.reshape(4, -1).T.copy().view("<u4").reshape(-1)


def _zig(d: np.ndarray) -> np.ndarray:
    return ((d << np.uint32(1)) ^ (d.view("<i4") >> 31).view("<u4")).astype("<u4")


def _unzig(zz: np.ndarray) -> np.ndarray:
    return (zz >> np.uint32(1)) ^ (np.uint32(0) - (zz & np.uint32(1)))


def residuals(u: np.ndarray, k: int) -> np.ndarray:
    """The order-k fixed predictor's residuals of one trace (uint32): its k-th difference modulo 2**32, each
    difference taken with a 0 before the first sample, so the trace stands alone and k running sums give it back."""
    r = np.asarray(u, "<u4")
    for _ in range(k):
        r = np.diff(r, prepend=np.uint32(0)).astype("<u4")
    return r


def best_order(u: np.ndarray) -> int:
    """The order in ``ORDERS`` whose residuals (as int32) have the smallest sum of absolute values; the lowest on a
    tie."""
    cost = [int(np.abs(residuals(u, k).view("<i4").astype(np.int64)).sum()) for k in ORDERS]
    return ORDERS[int(np.argmin(cost))]


def _ptr_of(n: int, ptr) -> np.ndarray:
    return np.array([0, n], np.int64) if ptr is None else np.asarray(ptr, np.int64)


def encode(x: np.ndarray, ptr=None) -> tuple[np.ndarray, np.ndarray]:
    """int32 samples (trace k is ``x[ptr[k]:ptr[k + 1]]``; one trace without ``ptr``) as (``z``, ``order``): the
    byte planes (uint8) of each trace's zigzagged fixed-predictor residuals (``residuals``, ``best_order``) and the
    order per trace (uint8). Exact: ``decode(z, ptr, order)`` gives ``x`` back bit for bit."""
    u = np.asarray(x, dtype="<i4").view("<u4")
    ptr = _ptr_of(u.size, ptr)
    if ptr[0] != 0 or ptr[-1] != u.size or np.any(np.diff(ptr) < 0):
        raise ValueError("the trace pointers do not fit the samples")
    zz = np.empty_like(u)
    order = np.zeros(len(ptr) - 1, np.uint8)
    for t, (a, b) in enumerate(itertools.pairwise(ptr)):
        order[t] = k = best_order(u[a:b])
        zz[a:b] = _zig(residuals(u[a:b], k))
    return _planes(zz), order


def decode(z: np.ndarray, ptr=None, order=None) -> np.ndarray:
    """The int32 samples of ``encode``'s (z, order) with the traces' ``ptr``. Without ``order`` it is format 1's:
    one run of first differences over every trace."""
    d = _unzig(_unplanes(z))
    if order is None:
        return np.cumsum(d, dtype=np.uint32).view(np.int32)
    ptr = _ptr_of(d.size, ptr)
    order = np.asarray(order)
    if len(order) != len(ptr) - 1 or ptr[0] != 0 or ptr[-1] != d.size or np.any(np.diff(ptr) < 0):
        raise ValueError("the trace pointers or orders do not fit the samples")
    if not np.isin(order, ORDERS).all():
        raise ValueError(f"a predictor order outside {ORDERS}")
    out = np.empty_like(d)
    for (a, b), k in zip(itertools.pairwise(ptr), order, strict=True):
        r = d[a:b]
        for _ in range(int(k)):
            r = np.cumsum(r, dtype=np.uint32)
        out[a:b] = r
    return out.view(np.int32)


def write_event(dest: Path, meta: dict, traces: dict[str, list[tuple[str, float, np.ndarray]]]) -> None:
    """Write an event's three files: ``traces[band]`` is a list of (channel id, epoch of the first sample, int32)."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "stations.json").write_text(json.dumps({"format": FORMAT, "bands": BANDS, **meta}, indent=1) + "\n")
    for b in BANDS:
        tr = traces.get(b) or []
        ptr = np.concatenate([[0], np.cumsum([len(x) for _i, _t, x in tr])]).astype(np.int64)
        flat = np.concatenate([np.asarray(x, np.int32) for _i, _t, x in tr]) if tr else np.zeros(0, np.int32)
        z, order = encode(flat, ptr)
        np.savez_compressed(dest / f"{b}.npz", ids=np.array([i for i, _t, _x in tr], dtype=np.str_),
                            t0=np.array([t for _i, t, _x in tr], np.float64), ptr=ptr, order=order, z=z)


def read_stations(d: Path) -> dict:
    """stations.json, checked against the allow-list."""
    m = json.loads((d / "stations.json").read_text())

    def only(keys, allowed, where):
        extra = sorted(set(keys) - allowed)
        if extra:
            raise SystemExit(f"{where}: keys outside the published format: {extra} (scripts/hub_seismic.py)")

    only(m, TOP_KEYS, "stations.json")
    if m.get("format") not in NPZ_KEYS_OF:
        raise SystemExit(f"stations.json: format {m.get('format')!r}, not {FORMAT} (or {FORMAT_2}, {FORMAT_1})")
    keys = BAND_KEYS if m["format"] == FORMAT else BAND_KEYS_2
    for s in m["stations"]:
        only(s, STATION_KEYS, f"stations.json {s.get('id')}")
        only(s["bands"], set(BANDS), f"stations.json {s['id']} bands")
        for b in s["bands"].values():
            only(b, keys, f"stations.json {s['id']} band")
            if m["format"] == FORMAT:
                fs = b.get("full_scale_counts")
                if not (isinstance(fs, int) and 0 < fs < -int(GAP)):
                    raise SystemExit(f"stations.json {s['id']} band: full_scale_counts {fs!r} is not a count in "
                                     f"(0, 2**31)")
    nets = sorted({s["id"].split(".")[0] for s in m["stations"]})
    if sorted(m["networks"]) != nets:
        raise SystemExit(f"stations.json: networks {m['networks']} differ from the stations' {nets}")
    return m


def read_band(d: Path, band: str, fmt: str | None = None) -> dict[str, tuple[float, np.ndarray]]:
    """{channel id: (epoch of the first sample, float samples in counts, NaN in gaps)}. The arrays must be one
    format's (``fmt``, stations.json's, when given)."""
    with np.load(d / f"{band}.npz", allow_pickle=False) as f:
        keys = set(f.files)
        want = NPZ_KEYS_OF.get(fmt) if fmt is not None else None
        if (keys != want) if want is not None else keys not in NPZ_KEYS_OF.values():
            raise SystemExit(f"{band}.npz: arrays {sorted(keys)}, the format has {sorted(want or NPZ_KEYS)}")
        ids, t0, ptr, z = [str(i) for i in f["ids"]], f["t0"], np.asarray(f["ptr"], np.int64), f["z"]
        order = f["order"] if "order" in keys else None
    if (len(ptr) != len(ids) + 1 or len(t0) != len(ids) or ptr[0] != 0 or 4 * ptr[-1] != z.size
            or np.any(np.diff(ptr) < 0) or (order is not None and len(order) != len(ids))):
        raise SystemExit(f"{band}.npz: the trace pointers do not fit the samples")
    try:
        x = decode(z, ptr, order)
    except ValueError as e:
        raise SystemExit(f"{band}.npz: {e}") from None
    out = {}
    for k, i in enumerate(ids):
        seg = x[ptr[k]:ptr[k + 1]]
        v = seg.astype(float)
        v[seg == GAP] = np.nan
        out[i] = (float(t0[k]), v)
    return out


def strip_channels(src: Path, dest: Path, dark, release: dict) -> dict:
    """An event's seismic folder (format 3) without its ``dark`` (station, band) channels, written to ``dest``: what
    ``world.write_files`` writes for the same episode without those channels. The band leaves the station's entry,
    ``latency_s`` becomes the remaining bands' smallest stream delay (``release``, the hidden fields' schedule; to
    0.1 s) and goes when no band remains, and the trace leaves its band's file. The other traces' encoded samples
    are copied as they are (each trace's residuals stand alone). Returns ``check_event`` of ``dest``."""
    from tsunamisim_v3.seismic.desk import served_station

    src, dest = Path(src), Path(dest)
    if src.resolve() == dest.resolve():
        raise SystemExit("strip_channels: the destination is the source")
    m = read_stations(src)
    if m["format"] != FORMAT:
        raise SystemExit(f"strip_channels: format {m['format']!r}, only {FORMAT} is published")
    listed = {s["id"]: s for s in m["stations"]}
    dark = {(str(a), str(b)) for a, b in dark}
    for sid, b in sorted(dark):
        if sid not in listed or b not in listed[sid]["bands"]:
            raise SystemExit(f"strip_channels: {sid} {b} is not a listed station's band")
    meta = {k: v for k, v in m.items() if k not in ("format", "bands")}
    meta["stations"] = [served_station(s, {b for (i, b) in dark if i == s["id"]}, release) for s in m["stations"]]
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "stations.json").write_text(json.dumps({"format": FORMAT, "bands": BANDS, **meta}, indent=1) + "\n")
    for band in BANDS:
        drop = {f"{sid}.{listed[sid]['bands'][b]['channel']}" for sid, b in dark if b == band}
        with np.load(src / f"{band}.npz", allow_pickle=False) as f:
            if set(f.files) != NPZ_KEYS:
                raise SystemExit(f"{band}.npz: arrays {sorted(f.files)}, the format has {sorted(NPZ_KEYS)}")
            ids, t0, ptr = [str(i) for i in f["ids"]], f["t0"], np.asarray(f["ptr"], np.int64)
            order, zz = f["order"], _unplanes(f["z"])
        if len(ptr) != len(ids) + 1 or ptr[0] != 0 or ptr[-1] != zz.size or len(order) != len(ids):
            raise SystemExit(f"{band}.npz: the trace pointers do not fit the samples")
        if drop - set(ids):
            raise SystemExit(f"{band}.npz: no trace for {sorted(drop - set(ids))[:5]}")
        keep = [k for k, i in enumerate(ids) if i not in drop]
        z = np.concatenate([zz[ptr[k]:ptr[k + 1]] for k in keep]) if keep else np.zeros(0, "<u4")
        np.savez_compressed(dest / f"{band}.npz", ids=np.array([ids[k] for k in keep], dtype=np.str_),
                            t0=np.array([float(t0[k]) for k in keep], np.float64),
                            ptr=np.concatenate([[0], np.cumsum([ptr[k + 1] - ptr[k] for k in keep])]).astype(np.int64),
                            order=np.array([order[k] for k in keep], np.uint8), z=_planes(z))
    return check_event(dest)


def check_event(d: Path) -> dict:
    """The format's checks on one event: allow-listed keys, every channel belongs to a listed station, and (format 3)
    no sample past its channel's full scale."""
    names = sorted(p.name for p in d.iterdir())
    if names != sorted(FILES):
        raise SystemExit(f"{d.name}: files {names}, the format has {sorted(FILES)}")
    m = read_stations(d)
    n = {}
    for b in BANDS:
        tr = read_band(d, b, m["format"])
        want = {f"{s['id']}.{s['bands'][b]['channel']}" for s in m["stations"] if b in s["bands"]}
        if set(tr) != want:
            raise SystemExit(f"{b}.npz: channels differ from stations.json: {sorted(set(tr) ^ want)[:5]}")
        n[b] = {"traces": len(tr), "samples": int(sum(v.size for _t, v in tr.values()))}
        if m["format"] == FORMAT:
            fs = {f"{s['id']}.{s['bands'][b]['channel']}": s["bands"][b]["full_scale_counts"]
                  for s in m["stations"] if b in s["bands"]}
            over = [i for i, (_t, v) in tr.items() if np.nanmax(np.abs(v), initial=0.0) > fs[i]]
            if over:
                raise SystemExit(f"{b}.npz: samples past full scale in {over[:5]}")
            n[b]["clipped"] = int(sum(np.count_nonzero(np.abs(v) == fs[i]) for i, (_t, v) in tr.items()))
    return {"stations": len(m["stations"]), "stand_in": bool(m.get("stand_in")), **n}


# ---------------------------------------------------------------- terms

def network_terms(path: Path = NETWORKS) -> dict[str, dict]:
    return {n["code"]: n for n in json.loads(path.read_text())["networks"]}


def licence_row(stations_json: Path, nets: dict[str, dict] | None = None) -> dict:
    """{source, source_url, licence, nc, removal_note?} of an event's seismic files, from its networks."""
    from hub_seasons import REMOVAL_NOTE

    nets = network_terms() if nets is None else nets
    m = read_stations(stations_json.parent)
    if m.get("stand_in"):
        return {"source": "STAND-IN: made-up seismograms, not data of any network", "source_url": None,
                "licence": "Apache-2.0 (made up)", "nc": False}
    missing = [c for c in m["networks"] if c not in nets]
    if missing:
        raise SystemExit(f"no terms for the seismic network(s) {missing} (add them to hub/v3/networks.json)")
    by: dict[str, list[str]] = {}
    for c in m["networks"]:
        by.setdefault(nets[c]["licence"], []).append(c)
    return {"source": ("Background noise recorded by the seismic networks "
                       + ", ".join(f"{c} (doi:{nets[c]['doi']})" for c in m["networks"])
                       + ", with simulated TsunamiSimEnv ground motion added; citations in hub/v3/networks.json"),
            "source_url": "https://www.fdsn.org/networks/", "licence": "; ".join(f"{lic} ({', '.join(cs)})" for lic, cs in sorted(by.items())),
            "nc": False, **({"removal_note": REMOVAL_NOTE} if any(nets[c].get("removal_note") for c in m["networks"])
                            else {})}


# ---------------------------------------------------------------- sizes

def sizes(episodes: int, bytes_per_sample=(1.3, 1.7), stations: int = 137) -> dict:
    """The dataset-size options in GB (docs/hub.md, "Seismograms: sizes"). Samples per station: the W band from an
    hour before the origin to two hours after it; the P band the hour before and either to 20 minutes after the
    origin, or only from a minute before the first P for 15 minutes."""
    w = 3 * 3600
    p_full, p_cut = 5 * (3600 + 1200), 5 * 900
    out = {}
    for name, n, eps in (("A: every episode, both bands", w + p_full, episodes),
                         ("B: every episode, W and a 15-minute P window", w + p_cut, episodes),
                         ("C: both bands for a tenth of the episodes", w + p_full, episodes // 10),
                         ("D: no seismograms", 0, 0)):
        gb = [stations * n * b * eps / 1e9 for b in bytes_per_sample]
        out[name] = {"episodes": eps, "MB_per_episode": [round(g * 1e3 / eps, 1) if eps else 0 for g in gb],
                     "GB": [round(g, 1) for g in gb]}
    return out


def measured(season_dir: Path) -> dict:
    """The mean size of the event folders' seismic files in a generated season."""
    tot = [sum(p.stat().st_size for p in d.iterdir()) for d in sorted((season_dir / "root" / "events").glob("*/seismic"))]
    return {"episodes": len(tot), "MB_per_episode": round(float(np.mean(tot)) / 1e6, 3) if tot else None}


# ---------------------------------------------------------------- the replay's display block

def _envelope(t0: float, x: np.ndarray, dt: float, origin: float, win) -> list:
    """[min, max] per bin over the window (counts); infinite where a bin has no sample."""
    a, b, w = win
    n = round((b - a) / w)
    t = t0 - origin + dt * np.arange(x.size)
    k = np.floor((t - a) / w).astype(int)
    ok = (k >= 0) & (k < n) & np.isfinite(x)
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, k[ok], x[ok])
    np.maximum.at(hi, k[ok], x[ok])
    return [lo, hi]


def distance_deg(lat1, lon1, lat2, lon2) -> float:
    a, b, c, d = np.radians([lat1, lon1, lat2, lon2])
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return float(np.degrees(2 * np.arcsin(np.sqrt(min(1.0, h)))))


def waves_block(d: Path, lat: float, lon: float, origin: float, first: list[str] = ()) -> dict:
    """The seismograms a replay shows: every station's position and latency, and an envelope of each band at up to
    ``SHOWN`` stations: those in ``first`` (the ones a player used), then an even spread over distance."""
    m = read_stations(d)
    st = sorted(({"id": s["id"], "lat": s["lat"], "lon": s["lon"], "latency_s": s.get("latency_s") or 0,
                  "deg": round(distance_deg(lat, lon, s["lat"], s["lon"]), 1)} for s in m["stations"]),
                key=lambda s: s["deg"])
    ids = [s["id"] for s in st]
    pick = [i for i in dict.fromkeys(first) if i in ids][:SHOWN]
    rest = [i for i in ids if i not in pick]
    need = min(SHOWN - len(pick), len(rest))
    if need > 0:
        pick += [rest[int(j)] for j in np.linspace(0, len(rest) - 1, need).round()]
    show = [i for i in ids if i in set(pick)]
    chan = {s["id"]: s["bands"] for s in m["stations"]}
    out = {"stand_in": bool(m.get("stand_in")), "stations": st, "bands": {}}
    for b, dt in BANDS.items():
        tr, rows = read_band(d, b), []
        for i in show:
            if b not in chan[i]:
                continue
            t0, x = tr[f"{i}.{chan[i][b]['channel']}"]
            x = x - np.nanmedian(x) if np.any(np.isfinite(x)) else x
            lo, hi = _envelope(t0, x, dt, origin, WINDOW[b])
            ok = np.isfinite(lo)
            peak = float(max(np.abs(lo[ok]).max(), np.abs(hi[ok]).max())) if ok.any() else 0.0
            sc = 100.0 / peak if peak else 0.0
            rows.append({"id": i, "peak_counts": round(peak),
                         "lo": [round(float(v) * sc) if g else None for v, g in zip(lo, ok, strict=True)],
                         "hi": [round(float(v) * sc) if g else None for v, g in zip(hi, ok, strict=True)]})
        out["bands"][b] = {"t0": WINDOW[b][0], "dt": WINDOW[b][2], "traces": rows}
    return out


def calls_block(log: dict, origin: float, solutions: list[dict], mw_true: float | None) -> dict:
    """What a player did with the seismograms, from the log's tool calls, and every magnitude against time. A call's
    time is the log's (``t_utc``); the outputs read are the tools' own (src/tsunamisim_v3/seismic/tools; docs/hub.md,
    "Seismograms: what the replay reads"): pick_p ``{"station", "time_utc", "snr"}`` or ``{"picks": [...]}``; mwp
    ``{"mwp", "n"}``; wphase ``{"mww", "preliminary_mw", "ol2" | "ol3": {"n_channels"}}``; predicted_arrivals
    ``{station: {"times": {"P": seconds after the origin}}}``."""
    from tsunamisim_core import data as D

    picks, mags, pred, n = [], [], {}, 0
    for t in log.get("turns", []):
        for c in t.get("calls") or []:
            out = c.get("output")
            if c["name"] not in TOOLS or not isinstance(out, dict) or "error" in out:
                continue
            n += 1
            at = round(D.iso_to_epoch(c.get("t_utc") or t["t_utc"]) - origin)
            if c["name"] == "pick_p":
                for p in out.get("picks") or [out]:
                    if p.get("time_utc"):
                        picks.append({"id": p["station"], "at": at, "snr": p.get("snr"),
                                      "t": round(D.iso_to_epoch(p["time_utc"]) - origin, 1)})
            elif c["name"] == "predicted_arrivals":
                for sid, a in out.items():
                    if isinstance(a, dict) and (a.get("times") or {}).get("P") is not None:
                        pred[sid] = round(float(a["times"]["P"]), 1)
            elif c["name"] == "mwp" and out.get("mwp") is not None:
                mags.append({"t": at, "mw": round(float(out["mwp"]), 2), "kind": "Mwp", "by": "player",
                             "n": out.get("n")})
            elif c["name"] == "wphase":
                for k, kind in (("preliminary_mw", "W-phase preliminary"), ("mww", "Mww")):
                    if out.get(k) is not None:
                        mags.append({"t": at, "mw": round(float(out[k]), 2), "kind": kind, "by": "player",
                                     "n": ((out.get("ol3") or out.get("ol2") or {}).get("n_channels") if k == "mww"
                                           else out.get("preliminary_nstations"))})
    mags += solutions
    return {"n_calls": n, "picks": picks, "predicted_p": pred, "mw_true": mw_true,
            "magnitudes": sorted(mags, key=lambda m: m["t"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sizes")
    p.add_argument("--episodes", type=int, default=10_000)
    p.add_argument("--measured", help="a generated season's folder: also print its measured size per episode")
    p = sub.add_parser("check")
    p.add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(json.dumps(check_event(Path(a.dir))))
        return 0
    out = {"estimate": sizes(a.episodes)}
    if a.measured:
        out["measured"] = measured(Path(a.measured))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
