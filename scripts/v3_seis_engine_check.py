"""Check the generator's seismic synthesis (``tsunamisim_v3.seismic``) against Pyrocko's engine on a fomosto store
(docs/v3/seismic_likelihood.md, "Checks against Pyrocko").

Run on a box with Pyrocko and a fomosto build of the W-phase store (season-3..11: /opt/seis/wbuild/wstore_v1_kKK):

1. ``store.fault_m6`` against ``pyrocko.moment_tensor.MomentTensor(strike, dip, rake)``;
2. one patch: ``synth.build_responses`` + ``patch_synthetic`` (the patch's double couple, moment mu L W, rotated to
   Z/N/E) against ``LocalEngine.process`` of a ``DCSource`` with the same moment, for Z, N, E at random stations;
3. a row: three patches with onsets on the onset lattice and no rise time, ``synth.row_synthetic`` against the sum of
   the engine's traces of three ``DCSource`` with ``time`` = onset (whole seconds: exact shifts on the store's
   lattice);
4. the same row with a rise time: ``kinematic.lag_weights`` against Pyrocko's ``BoxcarSTF`` (a realism comparison:
   the two discretise the boxcar differently);
5. the distance definitions: the generator's spherical distance (``store.geometry``) against the engine's (WGS84)
   for real-zone-like pairs, and how often they pick different store nodes.

The engine picks nodes by its own (ellipsoidal) distance; checks 2-4 give the generator that distance (and the
engine's azimuths) so that they compare the same nodes. The tables come from the fomosto store itself (``Store.get``
at the nodes), wrapped as a ``store.GFStore``.

usage: python scripts/v3_seis_engine_check.py STORE_BUILD_DIR OUT_JSON [N_CASES=12]

Licence: this file is Apache-2.0, like the rest of this repository. It imports Pyrocko (GPL-3.0-or-later), which is not
included here: install it separately, under its own licence. The program the two form
together is under GPL-3.0. See NOTICE.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np
from pyrocko import gf, orthodrome
from pyrocko import moment_tensor as pmt

from tsunamisim_v3.seismic import store as S
from tsunamisim_v3.seismic import synth as Y

MU = 4e10


@dataclass
class Src:
    lat: float
    lon: float
    depth_km: float
    strike: float
    dip: float
    rake: float
    length_km: float = 25.0
    width_km: float = 25.0


@dataclass
class Basis:
    sources: list

    @property
    def n(self) -> int:
        return len(self.sources)


def table_store(st: gf.Store) -> S.GFStore:
    cfg = st.config
    depths = np.asarray(cfg.coords[0]) / 1000.0
    dists_m = np.asarray(cfg.coords[1])
    deg = cfg.distance_delta / 0.1
    cache: dict[int, np.ndarray] = {}

    def tables(iz):
        if iz not in cache:
            a = np.zeros((dists_m.size, 10, int(cfg.sample_rate * 7200)), np.float32)
            for ix, x in enumerate(dists_m):
                for ig in range(10):
                    tr = st.get((float(depths[iz] * 1000.0), float(x), ig), interpolation="off")
                    a[ix, ig, tr.itmin:tr.itmin + tr.data.size] = tr.data[:a.shape[-1] - tr.itmin]
            cache[iz] = a
        return cache[iz]
    gs = S.GFStore(name=cfg.id, depths_km=depths, dist0_deg=float(dists_m[0] / deg), ddist_deg=0.1,
                   n_dist=int(dists_m.size), dt=1.0 / cfg.sample_rate, n_t=7200, tables=tables)
    return gs


def engine_traces(eng, cfg, srcs, lat, lon, n_t):
    tg = [gf.Target(codes=("", "X", "", c), lat=float(lat), lon=float(lon), store_id=cfg.id,
                    quantity="displacement", interpolation="nearest_neighbor") for c in "ZNE"]
    out = np.zeros((3, n_t))
    for src in srcs:
        for tr in eng.process(src, tg).pyrocko_traces():
            i0 = round(tr.tmin / tr.deltat)
            y = tr.get_ydata().astype(np.float64)
            c = "ZNE".index(tr.channel)
            a, b = max(0, i0), min(n_t, i0 + y.size)
            out[c, a:b] += y[a - i0:b - i0]
    return out, tg[0]


def rel(a, b):
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-300))


def main():
    sd, outp = sys.argv[1], sys.argv[2]
    ncase = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    st = gf.Store(sd)
    cfg = st.config
    gs = table_store(st)
    eng = gf.LocalEngine(store_dirs=[sd])
    rng = np.random.default_rng(7)
    res = {"store": cfg.id, "checks": {}}

    # 1. moment tensors
    worst = 0.0
    for _ in range(200):
        s, d, r = rng.uniform(0, 360), rng.uniform(1, 89), rng.uniform(-180, 180)
        worst = max(worst, float(np.abs(S.fault_m6(s, d, r, 1.0) - pmt.MomentTensor(strike=s, dip=d, rake=r,
                                                                                    scalar_moment=1.0).m6()).max()))
    res["checks"]["fault_m6_vs_pyrocko_max_abs"] = worst

    # 2-4. one patch, a row, a row with rise time
    w2 = w3 = 0.0
    w4 = []
    n_t = 7200
    for k in range(ncase):
        z = float(gs.depths_km[int(rng.integers(gs.depths_km.size))])
        srcs = [Src(0.0, 0.0, z, float(rng.uniform(0, 360)), float(rng.uniform(8, 60)), float(rng.uniform(60, 120)))
                for _ in range(3)]
        az = float(rng.uniform(0, 360))
        dist = float(rng.uniform(6, 88))
        lat, lon = orthodrome.azidist_to_latlon(0.0, 0.0, az, dist)
        sta = Y.Station(f"X.S{k}", float(lat), float(lon))
        basis = Basis(srcs)
        dummy = gf.DCSource(lat=0.0, lon=0.0, depth=z * 1000.0)
        tg0 = gf.Target(lat=float(lat), lon=float(lon), store_id=cfg.id)
        d_eng = tg0.distance_to(dummy) / (cfg.distance_delta / 0.1)
        azi, baz = orthodrome.azibazi(0.0, 0.0, float(lat), float(lon))

        def geom(unit, station, d_eng=d_eng, azi=azi, baz=baz):
            return d_eng, azi, baz
        R = Y.build_responses(gs, basis, [sta], MU, geom=geom)
        m0 = MU * 25e3 * 25e3
        slip = np.array([1.0, 0.6, 1.7])
        onsets = np.array([0.0, 7.0, 19.0])
        dcs = [gf.DCSource(lat=0.0, lon=0.0, depth=z * 1000.0, strike=s.strike, dip=s.dip, rake=s.rake,
                           magnitude=pmt.moment_to_magnitude(m0 * w), time=float(t))
               for s, w, t in zip(srcs, slip, onsets, strict=True)]
        e1, _ = engine_traces(eng, cfg, dcs[:1], lat, lon, n_t)
        g1 = Y.patch_synthetic(R, 0, 0, 0.0, (0, n_t)) * slip[0]
        w2 = max(w2, rel(g1, e1))
        e3, _ = engine_traces(eng, cfg, dcs, lat, lon, n_t)
        g3 = Y.row_synthetic(R, [0, 1, 2], slip, onsets, 0.0)[0]
        w3 = max(w3, rel(g3, e3))
        rise = float(rng.uniform(2, 12))
        dcr = [gf.DCSource(lat=0.0, lon=0.0, depth=z * 1000.0, strike=s.strike, dip=s.dip, rake=s.rake,
                           magnitude=pmt.moment_to_magnitude(m0 * w), time=float(t),
                           stf=gf.BoxcarSTF(duration=rise, anchor=-1.0))
               for s, w, t in zip(srcs, slip, onsets, strict=True)]
        e4, _ = engine_traces(eng, cfg, dcr, lat, lon, n_t)
        g4 = Y.row_synthetic(R, [0, 1, 2], slip, onsets, rise)[0]
        w4.append({"rise_s": round(rise, 2), "dist_deg": round(dist, 2), "rel_max": rel(g4, e4),
                   "rel_rms": float(np.sqrt(np.mean((g4 - e4) ** 2) / np.mean(e4 ** 2)))})
    res["checks"]["patch_vs_engine_rel_max"] = w2
    res["checks"]["row_onsets_vs_engine_rel_max"] = w3
    res["checks"]["row_rise_vs_engine_boxcar"] = w4

    # 5. distances: spherical (generator) vs WGS84 (engine)
    dd, node_diff = [], 0
    for _ in range(2000):
        la1, lo1 = rng.uniform(-60, 60), rng.uniform(-180, 180)
        az = rng.uniform(0, 360)
        dist = rng.uniform(5.5, 89.5)
        la2, lo2 = orthodrome.azidist_to_latlon(la1, lo1, az, dist)
        d_s = float(S.geometry(la1, lo1, la2, lo2)[0])
        a = gf.DCSource(lat=float(la1), lon=float(lo1))
        d_e = gf.Target(lat=float(la2), lon=float(lo2)).distance_to(a) / (cfg.distance_delta / 0.1)
        dd.append(d_e - d_s)
        node_diff += round((d_s - 5.0) / 0.1) != round((d_e - 5.0) / 0.1)
    dd = np.array(dd)
    res["checks"]["dist_wgs84_minus_sphere_deg"] = {"mean": float(dd.mean()), "max_abs": float(np.abs(dd).max()),
                                                    "node_differs_frac": node_diff / dd.size}
    print(json.dumps(res, indent=1))
    with open(outp, "w") as f:
        json.dump(res, f, indent=1)
    if worst > 1e-9 or w2 > 1e-6 or w3 > 1e-6:
        raise SystemExit("engine check failed")


if __name__ == "__main__":
    main()
