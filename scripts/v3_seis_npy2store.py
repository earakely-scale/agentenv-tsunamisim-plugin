#!/usr/bin/env python3
"""Rebuild a fomosto W-phase store from its exported per-depth arrays, for the round trip's Pyrocko records
(docs/v3/seismic_tools.md, 4.1).

The store builds export every depth of a fomosto elastic10 store to gf_dDDDkm.npy, float32 [ndistances, 10, 7200],
each trace equal to Store.get at its node, starting at sample 0 and 7,200 samples long (the export's sidecar
gf_dDDDkm.json records that check). This puts those arrays back into a store with the build's own config: the same
traces at the same nodes, so Pyrocko's engine gives what it gives on the original store. It checks each array's
SHA-256 against its sidecar, then reads every node back with Store.get and compares it exactly.

A separate program, run with the Python of a Pyrocko installation (GPL-3), like v3_seis_rt_pyrocko.py.

usage: python v3_seis_npy2store.py META_DIR NPY_DIR STORE_DIR
  META_DIR  the build's store directory without traces (config, extra/qssp, phases/)
  NPY_DIR   gf_dDDDkm.npy and gf_dDDDkm.json for every depth of the config

Licence: this file is Apache-2.0, like the rest of this repository. It imports Pyrocko (GPL-3.0-or-later), which is not
included here: install it separately, under its own licence. The program the two form
together is under GPL-3.0. See NOTICE.
"""

import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
from pyrocko import gf
from pyrocko.fomosto import qssp  # noqa: F401  (registers the QSSP config type for extra/qssp)
from pyrocko.guts import load


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    meta, npy, store_dir = sys.argv[1:4]
    cfg = load(filename=os.path.join(meta, "config"))
    assert cfg.component_scheme == "elastic10" and cfg.ncomponents == 10, cfg.component_scheme
    extra = {}
    if os.path.exists(os.path.join(meta, "extra", "qssp")):
        extra["qssp"] = load(filename=os.path.join(meta, "extra", "qssp"))
    gf.Store.create(store_dir, config=cfg, extra=extra)
    if os.path.isdir(os.path.join(meta, "phases")):
        shutil.copytree(os.path.join(meta, "phases"), os.path.join(store_dir, "phases"), dirs_exist_ok=True)
    depths, dists = cfg.coords[0], cfg.coords[1]
    files = {}
    for sz in depths:
        dkm = round(float(sz) / 1e3)
        base = os.path.join(npy, f"gf_d{dkm:03d}km")
        with open(base + ".json") as f:
            side = json.load(f)
        h = sha256(base + ".npy")
        assert h == side["sha256"], (base, h, side["sha256"])
        assert side["n_traces_not_full"] == 0 and side["n_nodes_differing_from_store_get"] == 0, side
        files[sz] = (base + ".npy", h)
    t0 = time.time()
    store = gf.Store(store_dir, "w")
    for sz in depths:
        a = np.load(files[sz][0], mmap_mode="r")
        assert a.shape == (len(dists), 10, a.shape[2]) and a.dtype == np.float32, a.shape
        for ix, x in enumerate(dists):
            for ig in range(10):
                store.put((sz, x, ig), gf.GFTrace(data=np.array(a[ix, ig]), itmin=0, deltat=cfg.deltat))
    store.close()
    store = gf.Store(store_dir)
    nbad = 0
    for sz in depths:
        a = np.load(files[sz][0], mmap_mode="r")
        for ix, x in enumerate(dists):
            for ig in range(10):
                tr = store.get((sz, x, ig), interpolation="off")
                if tr.itmin != 0 or not np.array_equal(np.asarray(tr.data, np.float32), a[ix, ig]):
                    nbad += 1
    print(json.dumps({"store": cfg.id, "depths_km": [round(float(d) / 1e3) for d in depths],
                      "ndistances": len(dists), "arrays": {round(float(d) / 1e3): files[d][1] for d in depths},
                      "nodes_differing": nbad, "seconds": round(time.time() - t0, 1)}))
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
