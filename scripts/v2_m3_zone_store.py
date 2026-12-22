#!/usr/bin/env python3
"""The Green's-function store of an M3 zone made of two bases (docs/v2/greens.md, "M3 zones of two bases").

The Aleutians (aleutians_r12, then aleutians_kodiak_pws_r30) and Cascadia (cascadia_r20, then cascadia_north_r18) are
each two bases joined end to end (docs/v2/faults.md). Their zone basis, ``data/v2/faults/<zone>_zone.json``, is the
two parts' unit sources concatenated in that order (``faults.ZoneBasis``). This step stacks the two parts' packed
stores in the same order into one pack, so every reader of a store (prior gate, catalogue, season) takes the zone as one
basis and one store:

  raw/v2/greens/<zone>_zone_pacific_4m_36h/greens.npz       G_<kind> = [part 1's G_<kind>; part 2's], same t_s and ids
  data/v2/greens/<zone>_zone_pacific_4m_36h_manifest.json   the parts' pack sha256s, offsets, the new pack's sha256

The part packs are read only. Each must match the pack sha256 of its committed manifest; both must have the same
receivers (ids per kind, receivers file sha256) and the same time axis. Check after writing: the new pack is read
back and every unit row of every kind is compared with its part's, byte for byte.

  .venv/bin/python -I scripts/v2_m3_zone_store.py --zone aleutians
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v2 import faults, greens, hindcast

SUFFIX = "pacific_4m_36h"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def merge(zone: str, check_sha: bool = True) -> dict:
    zpath = faults.basis_path(faults.zone_basis_name(zone))
    zdoc = json.loads(zpath.read_text())
    zb = faults.load_basis(zpath)                         # checks the parts' basis sha256s
    tag = f"{faults.zone_basis_name(zone)}_{SUFFIX}"
    out_path = greens.RAW_GREENS / tag / "greens.npz"
    parts, arrays = [], []
    for part in zdoc["parts"]:
        ptag = f"{part['name']}_{SUFFIX}"
        man = json.loads((greens.DATA_GREENS / f"{ptag}_manifest.json").read_text())
        if man["basis"]["sha256"] != part["sha256"]:
            raise SystemExit(f"{ptag}: its basis sha256 is not the zone file's")
        ppath = greens.RAW_GREENS / ptag / "greens.npz"
        if check_sha:
            t0 = time.time()
            got = greens.sha256_file(ppath)
            if got != man["pack"]["sha256"]:
                raise SystemExit(f"{ppath}: sha256 {got} != manifest {man['pack']['sha256']}")
            log(f"{ptag}: pack sha256 matches ({time.time() - t0:.0f} s)")
        a = hindcast.read_npz(ppath)
        if a["G_dart"].shape[0] != part["n_sources"]:
            raise SystemExit(f"{ptag}: {a['G_dart'].shape[0]} units, the zone file says {part['n_sources']}")
        parts.append({"tag": ptag, "pack_sha256": man["pack"]["sha256"], "pack_bytes": man["pack"]["bytes"],
                      "n_units": part["n_sources"], "unit_offset": part["unit_offset"],
                      "receivers_sha256": man["receivers"]["sha256"], "grid_sha256": man["grid_sha256"],
                      "solver_version": man["solver_version"], "integrity_pass": man["integrity"]["pass"]})
        arrays.append(a)
    a0, a1 = arrays
    for k in ("t_s", *[f"ids_{kind}" for kind in greens.KINDS]):
        if not np.array_equal(a0[k], a1[k]):
            raise SystemExit(f"the parts differ in {k}")
    if len({p["receivers_sha256"] for p in parts}) != 1 or len({p["grid_sha256"] for p in parts}) != 1:
        raise SystemExit("the parts were run with different receivers files or grids")
    merged = {}
    for kind in greens.KINDS:
        merged[f"G_{kind}"] = np.concatenate([a0[f"G_{kind}"], a1[f"G_{kind}"]], axis=0)
        merged[f"ids_{kind}"] = a0[f"ids_{kind}"]
    merged["t_s"] = a0["t_s"]
    if merged["G_dart"].shape[0] != zb.n:
        raise SystemExit("the merged store and the zone basis differ in unit count")
    t0 = time.time()
    tmp = out_path.with_name(out_path.name + ".tmp")
    hindcast._write_npz(tmp, merged)
    tmp.replace(out_path)
    log(f"{tag}: written in {time.time() - t0:.0f} s")
    back = hindcast.read_npz(out_path)
    ok = all(np.array_equal(back[f"G_{kind}"][:len(a0["G_dart"])], a0[f"G_{kind}"]) and
             np.array_equal(back[f"G_{kind}"][len(a0["G_dart"]):], a1[f"G_{kind}"]) for kind in greens.KINDS)
    ok = ok and all(np.array_equal(back[k], merged[k]) for k in back if not k.startswith("G_"))
    if not ok:
        raise SystemExit("read-back check failed")
    p0 = json.loads((greens.DATA_GREENS / f"{parts[0]['tag']}_manifest.json").read_text())
    man = {"schema": "tsunamisim-v2-greens-manifest/1", "greens_version": p0["greens_version"],
           "solver_version": p0["solver_version"], "grid_tag": p0["grid_tag"], "grid_sha256": p0["grid_sha256"],
           "zone": zone, "zone_of_parts": True,
           "basis": {"path": str(zpath.relative_to(ROOT)), "sha256": greens.sha256_file(zpath)},
           "receivers": p0["receivers"], "config": {**p0["config"], "basis": faults.zone_basis_name(zone)},
           "parts": parts,
           "pack": {"path": str(out_path.relative_to(ROOT)), "sha256": greens.sha256_file(out_path),
                    "bytes": out_path.stat().st_size, "n_units": zb.n},
           "check": {"parts_pack_sha256": bool(check_sha), "same_receivers_and_t_s": True,
                     "read_back_rows_identical": True},
           "note": "the parts' packs stacked in along-strike order (scripts/v2_m3_zone_store.py); each part passed "
                   "its own superposition and integrity gates (data/v2/greens/<part>_pacific_4m_36h_gate.json and "
                   "_manifest.json); no new unit run"}
    mp = greens.DATA_GREENS / f"{tag}_manifest.json"
    mp.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    log(f"{tag}: {zb.n} units, pack {man['pack']['sha256'][:12]}..., manifest {mp.relative_to(ROOT)}")
    return man


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", required=True, choices=sorted(faults.ZONE_PARTS))
    ap.add_argument("--no-sha", action="store_true", help="skip hashing the part packs (tests only)")
    a = ap.parse_args()
    merge(a.zone, check_sha=not a.no_sha)


if __name__ == "__main__":
    main()
