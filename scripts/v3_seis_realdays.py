"""The real days held (docs/v3/seismic_tools.md, 5.7) cut to the fixed station set, for the seismic desk's records
on real noise (docs/v3/seismic_likelihood.md, "Phase 5").

Per real day and band, the extracted noise file (``<day>_w.npz``: 1 sample/s, ``<day>_p.npz``: 5 samples/s; ids,
t0 = D - 1 h, fs, int32 counts [station, sample] with INT32_MIN for a gap), checked against its pinned SHA-256
(data/v3/seismic/noise_full.json, noise_pilot.json), becomes an uncompressed int32 array over the 144 stations of
data/v3/seismic/stations_v1.json in their order (a station without data that day is all gaps), memory-mappable.
``index.json`` holds the days, t0, the rates, and per day, station and band the channel the extraction used (loc,
cha from the day's summary) with its response's key (``instrument.key``): the epoch open at the day's noon in the
station book. ``responses.json`` holds each key's response (``instrument.Response.to_json``) and rate.

usage: v3_seis_realdays.py --raw DIR --sum DIR --book book.json --out DIR [--workers 8]"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from tsunamisim_v3.seismic import instrument as I

ROOT = Path(__file__).resolve().parents[1]
BANDS = {"w": 1.0, "p": 5.0}
GAP = np.iinfo(np.int32).min


def pins() -> dict:
    out = {}
    for name in ("noise_pilot.json", "noise_full.json"):
        for f in json.loads((ROOT / "data/v3/seismic" / name).read_text())["files"]:
            out[Path(f["key"]).name] = f["sha256"]
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def cut(args) -> dict:
    raw, out, day, band, ids, want = args
    src = Path(raw) / f"{day}_{band}.npz"
    got = sha256(src)
    if got != want:
        raise RuntimeError(f"{src.name}: sha256 {got} is not the pinned {want}")
    z = np.load(src, allow_pickle=False)
    row = {str(s): k for k, s in enumerate(z["ids"])}
    data = z["data"]
    arr = np.full((len(ids), data.shape[1]), GAP, np.int32)
    for j, sid in enumerate(ids):
        if sid in row:
            arr[j] = data[row[sid]]
    dst = Path(out) / f"{day}_{band}.npy"
    np.save(str(dst) + ".tmp.npy", arr)
    os.replace(str(dst) + ".tmp.npy", dst)
    return {"day": day, "band": band, "t0": float(z["t0"]), "fs": float(z["fs"]), "n": int(arr.shape[1]),
            "stations_with_data": int(np.any(arr != GAP, axis=1).sum()), "sha256": got}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--sum", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    ids = [s["id"] for s in json.loads((ROOT / "data/v3/seismic/stations_v1.json").read_text())["stations"]]
    pin = pins()
    days = sorted({f.name.split("_")[0] for f in Path(a.raw).glob("*_w.npz")}
                  & {f.stem for f in Path(a.sum).glob("*.json")})
    jobs = [(a.raw, a.out, d, b, ids, pin[f"{d}_{b}.npz"]) for d in days for b in BANDS]
    with mp.get_context("fork").Pool(a.workers) as pool:
        done = pool.map(cut, jobs, chunksize=1)
    book = I.book_index(json.loads(Path(a.book).read_text())["epochs"])
    chan, resp = {}, {}
    for d in days:
        sm = json.loads((Path(a.sum) / f"{d}.json").read_text())
        noon = float(sm["span"][0]) + 3600.0 + 43200.0
        chan[d] = {}
        for sid in ids:
            st = sm["stations"].get(sid)
            if st is None:
                continue
            chan[d][sid] = {}
            for b, fs in BANDS.items():
                c = st.get(b)
                if not c:
                    continue
                r = I.Response.from_epoch(I.channel_epoch(book, sid, c["loc"], c["cha"], noon))
                k = I.key(r, fs)
                resp[k] = {"fs": fs, **r.to_json()}
                chan[d][sid][b] = [c["loc"], c["cha"], k]
    t0 = {r["day"]: r["t0"] for r in done if r["band"] == "w"}
    index = {"version": I.INSTRUMENT_VERSION, "stations": ids, "days": days, "t0": t0,
             "fs": BANDS, "n": {b: sorted({r["n"] for r in done if r["band"] == b}) for b in BANDS},
             "files": done, "channels": chan}
    (Path(a.out) / "index.json").write_text(json.dumps(index, indent=0))
    (Path(a.out) / "responses.json").write_text(json.dumps(resp, indent=0, sort_keys=True))
    per = [sum(1 for s in chan[d].values() if "w" in s) for d in days]
    print(f"{len(days)} days, {len(resp)} responses; stations with a W channel per day {min(per)}-{max(per)}")


if __name__ == "__main__":
    main()
