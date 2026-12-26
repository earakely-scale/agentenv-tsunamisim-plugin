#!/usr/bin/env python3
"""Synthetic records for the W-phase tool's round trip, from Pyrocko's engine on a fomosto W-phase store
(docs/v3/seismic_tools.md, 5).

A separate program, run with the Python of a Pyrocko installation (GPL-3; Pyrocko 2026.11.20 on the compute boxes):
it is the only file of the round trip that imports Pyrocko, which is the independent synthesis path (Pyrocko's own
elastic10 weights and interpolation, not this repository's generator). For every case of CASES (JSON list from
``v3_seis_roundtrip.py cases``) it computes the vertical displacement (m, up) at every station of STATIONS within
the store's distance range, for a double-couple point source with a triangular moment-rate function that starts at
the origin time (anchor -1), and writes OUT/<case id>.npz: ids, lat, lon, tmin (epoch s), dt, data [n, nt].

usage: python v3_seis_rt_pyrocko.py STORE_DIR CASES_JSON STATIONS_JSON OUT_DIR [CASE_FILTER]

Licence: this file is Apache-2.0, like the rest of this repository. It imports Pyrocko (GPL-3.0-or-later), which is not
included here: install it separately, under its own licence. The program the two form
together is under GPL-3.0. See NOTICE.
"""

import json
import os
import sys

import numpy as np
from pyrocko import gf
from pyrocko import moment_tensor as pmt


def main():
    store_dir, cases_path, sta_path, out = sys.argv[1:5]
    only = sys.argv[5] if len(sys.argv) > 5 else None
    os.makedirs(out, exist_ok=True)
    store = gf.Store(store_dir)
    cfg = store.config
    depths_km = {round(float(d) / 1e3) for d in cfg.coords[0]}
    engine = gf.LocalEngine(store_dirs=[store_dir])
    with open(sta_path) as f:
        stations = json.load(f)
    with open(cases_path) as f:
        cases = json.load(f)
    for case in cases:
        if only and only not in case["id"]:
            continue
        if round(case["depth_km"]) not in depths_km or abs(case["depth_km"] - round(case["depth_km"])) > 1e-9:
            continue          # sources only at the store's depth nodes: no depth interpolation in the reference
        path = os.path.join(out, case["id"] + ".npz")
        if os.path.exists(path):
            continue
        m0 = case["m0"]
        src = gf.DCSource(lat=case["lat"], lon=case["lon"], depth=case["depth_km"] * 1e3, strike=case["strike"],
                          dip=case["dip"], rake=case["rake"], magnitude=pmt.moment_to_magnitude(m0),
                          time=case["origin_time"],
                          stf=gf.TriangularSTF(duration=2.0 * case["half_duration"], anchor=-1.0))
        targets, keep = [], []
        for s in stations:
            t = gf.Target(codes=(s["net"], s["sta"], s["loc"], "Z"), lat=s["lat"], lon=s["lon"], store_id=cfg.id,
                          quantity="displacement", interpolation="multilinear")
            d = t.distance_to(src)          # m, as the engine measures it (it picks the nodes by this)
            if cfg.distance_min <= d <= cfg.distance_max - cfg.distance_delta:
                targets.append(t)
                keep.append(s)
        resp = engine.process(src, targets)
        trs = {tr.nslc_id[:3]: tr for tr in resp.pyrocko_traces()}
        tmin = min(tr.tmin for tr in trs.values())
        tmax = max(tr.tmax for tr in trs.values())
        dt = cfg.deltat
        nt = round(float((tmax - tmin) / dt)) + 1
        data = np.zeros((len(keep), nt))
        for i, s in enumerate(keep):
            tr = trs[(s["net"], s["sta"], s["loc"])]
            i0 = round(float((tr.tmin - tmin) / dt))
            y = tr.get_ydata().astype(np.float64)
            data[i, i0:i0 + y.size] = y
            data[i, i0 + y.size:] = y[-1]      # hold the last value (the static offset) to the common end
        mt = pmt.MomentTensor(strike=case["strike"], dip=case["dip"], rake=case["rake"], scalar_moment=m0)
        np.savez(path, ids=np.array([f"{s['net']}.{s['sta']}.{s['loc']}" for s in keep]),
                 lat=np.array([s["lat"] for s in keep]), lon=np.array([s["lon"] for s in keep]),
                 tmin=tmin, dt=dt, data=data, m6_use=np.array(mt.m6_up_south_east()), m0=pmt.magnitude_to_moment(
                     src.magnitude), store_id=cfg.id)
        print(case["id"], len(keep), nt, flush=True)


if __name__ == "__main__":
    main()
