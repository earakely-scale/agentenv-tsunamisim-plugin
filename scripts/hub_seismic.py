"""Seismograms in the published dataset and the replay Space: the file format of an event folder's ``seismic/``, its
checks, the terms per network, the size estimate and the display block. Nothing here uploads anything.

    .venv/bin/python scripts/hub_seismic.py sizes [--episodes 10000] [--measured <season dir>]
    .venv/bin/python scripts/hub_seismic.py check <event folder>/seismic

**Format** (``tsunamisim-seismic/1``; docs/hub.md, "Seismograms"). Three files under ``root/events/<id>/seismic/``:

- ``stations.json``: ``format``, ``noise_day``, ``bands`` (sampling interval per band), ``networks`` and one entry per
  station (position, latency, and per band its channel, units, sensitivity and response). ``stand_in: true`` marks made-up
  data: a release build refuses it.
- ``w.npz`` (1 sample/s) and ``p.npz`` (5 samples/s): ``ids`` (network.station.channel), ``t0`` (epoch seconds of each
  trace's first sample), ``ptr`` (trace k is samples ptr[k] to ptr[k+1]) and ``z``: the int32 samples, stored as the
  byte planes of their zigzagged first differences (``encode``), which compresses about a quarter better than the
  byte planes of the samples. A gap is the value ``GAP``.

Every key is on an allow-list: a file with any other key stops the build, so a private draw, seed or catalogue row
cannot be published by accident."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "tsunamisim-seismic/1"
FILES = ("stations.json", "w.npz", "p.npz")
BANDS = {"w": 1.0, "p": 0.2}                       # sampling interval, s
GAP = np.int32(-2_147_483_648)
TOP_KEYS = {"format", "noise_day", "bands", "networks", "stations", "stand_in", "note"}
STATION_KEYS = {"id", "lat", "lon", "elevation_m", "latency_s", "bands"}
BAND_KEYS = {"channel", "units", "sensitivity", "lowpass_hz", "response"}
NPZ_KEYS = {"ids", "t0", "ptr", "z"}
NETWORKS = ROOT / "hub" / "v3" / "networks.json"
TOOLS = ("predicted_arrivals", "pick_p", "mwp", "wphase")          # the seismic tools' names (seismic_tools.md, 10)
SHOWN = 12                                         # stations in the replay's record section
WINDOW = {"w": (-600.0, 3600.0, 10.0), "p": (-60.0, 1500.0, 2.0)}  # from, to, bin (s after the origin)


# ---------------------------------------------------------------- samples

def encode(x: np.ndarray) -> np.ndarray:
    """int32 samples as the byte planes (uint8) of their zigzagged first differences, modulo 2**32: exact."""
    u = np.asarray(x, dtype="<i4").view("<u4")
    d = np.diff(u, prepend=np.uint32(0)).astype("<u4")
    s = d.view("<i4")
    zz = ((d << np.uint32(1)) ^ (s >> 31).view("<u4")).astype("<u4")
    return zz.view(np.uint8).reshape(-1, 4).T.reshape(-1).copy()


def decode(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.uint8)
    if z.size % 4:
        raise ValueError("encoded samples: the length is not a multiple of 4")
    zz = z.reshape(4, -1).T.copy().view("<u4").reshape(-1)
    d = (zz >> np.uint32(1)) ^ (np.uint32(0) - (zz & np.uint32(1)))
    return np.cumsum(d, dtype=np.uint32).view(np.int32)


def write_event(dest: Path, meta: dict, traces: dict[str, list[tuple[str, float, np.ndarray]]]) -> None:
    """Write an event's three files: ``traces[band]`` is a list of (channel id, epoch of the first sample, int32)."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "stations.json").write_text(json.dumps({"format": FORMAT, "bands": BANDS, **meta}, indent=1) + "\n")
    for b in BANDS:
        tr = traces.get(b) or []
        ptr = np.concatenate([[0], np.cumsum([len(x) for _i, _t, x in tr])]).astype(np.int64)
        flat = np.concatenate([np.asarray(x, np.int32) for _i, _t, x in tr]) if tr else np.zeros(0, np.int32)
        np.savez_compressed(dest / f"{b}.npz", ids=np.array([i for i, _t, _x in tr], dtype=np.str_),
                            t0=np.array([t for _i, t, _x in tr], np.float64), ptr=ptr, z=encode(flat))


def read_stations(d: Path) -> dict:
    """stations.json, checked against the allow-list."""
    m = json.loads((d / "stations.json").read_text())

    def only(keys, allowed, where):
        extra = sorted(set(keys) - allowed)
        if extra:
            raise SystemExit(f"{where}: keys outside the published format: {extra} (scripts/hub_seismic.py)")

    only(m, TOP_KEYS, "stations.json")
    if m.get("format") != FORMAT:
        raise SystemExit(f"stations.json: format {m.get('format')!r}, not {FORMAT}")
    for s in m["stations"]:
        only(s, STATION_KEYS, f"stations.json {s.get('id')}")
        only(s["bands"], set(BANDS), f"stations.json {s['id']} bands")
        for b in s["bands"].values():
            only(b, BAND_KEYS, f"stations.json {s['id']} band")
    nets = sorted({s["id"].split(".")[0] for s in m["stations"]})
    if sorted(m["networks"]) != nets:
        raise SystemExit(f"stations.json: networks {m['networks']} differ from the stations' {nets}")
    return m


def read_band(d: Path, band: str) -> dict[str, tuple[float, np.ndarray]]:
    """{channel id: (epoch of the first sample, float samples in counts, NaN in gaps)}."""
    with np.load(d / f"{band}.npz", allow_pickle=False) as f:
        if set(f.files) != NPZ_KEYS:
            raise SystemExit(f"{band}.npz: arrays {sorted(f.files)}, the format has {sorted(NPZ_KEYS)}")
        ids, t0, ptr, x = [str(i) for i in f["ids"]], f["t0"], f["ptr"], decode(f["z"])
    if len(ptr) != len(ids) + 1 or len(t0) != len(ids) or ptr[0] != 0 or ptr[-1] != x.size or np.any(np.diff(ptr) < 0):
        raise SystemExit(f"{band}.npz: the trace pointers do not fit the samples")
    out = {}
    for k, i in enumerate(ids):
        seg = x[ptr[k]:ptr[k + 1]]
        v = seg.astype(float)
        v[seg == GAP] = np.nan
        out[i] = (float(t0[k]), v)
    return out


def check_event(d: Path) -> dict:
    """The format's checks on one event: allow-listed keys, every channel belongs to a listed station."""
    names = sorted(p.name for p in d.iterdir())
    if names != sorted(FILES):
        raise SystemExit(f"{d.name}: files {names}, the format has {sorted(FILES)}")
    m = read_stations(d)
    n = {}
    for b in BANDS:
        tr = read_band(d, b)
        want = {f"{s['id']}.{s['bands'][b]['channel']}" for s in m["stations"] if b in s["bands"]}
        if set(tr) != want:
            raise SystemExit(f"{b}.npz: channels differ from stations.json: {sorted(set(tr) ^ want)[:5]}")
        n[b] = {"traces": len(tr), "samples": int(sum(v.size for _t, v in tr.values()))}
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
