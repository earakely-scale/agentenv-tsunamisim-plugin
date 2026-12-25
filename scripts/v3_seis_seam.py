"""Depth seams of the W-phase store (docs/v3/seismic_likelihood.md, "Store v1.1"): how much the W-band synthetics
change from one 1 km depth node to the next, for every neighbouring pair, so that a seam (the model's Moho at 18 km,
`pstore.md`; the 30/31 km rebuild boundary) can be compared with ordinary neighbours.

For each depth pair (d, d + 1): a thrust (strike 0, dip 15, rake 90) and a vertical strike-slip (0, 90, 0) at
azimuths 0, 45, 90 and 135 deg, distances 5-90 deg every 1 deg, components Z, R, T; the nodes' traces (no window)
band-passed 1-10 mHz (4-pole Butterworth, zero phase) and cut to the W window [t_P, t_P + 15 s/deg x distance]
(t_P from the first-P table). Per trace: the correlation and the rms ratio (d + 1 over d). Prints and writes per pair
the median and 5 % correlation and the 5/50/95 % rms ratio.

usage: python scripts/v3_seis_seam.py STORE_DIR PTIMES_JSON OUT_JSON"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsunamisim_v3.seismic import store as S

MECHS = {"thrust": (0.0, 15.0, 90.0), "strike_slip": (0.0, 90.0, 0.0)}
AZS = (0.0, 45.0, 90.0, 135.0)
DISTS = np.arange(5.0, 90.5, 1.0)


def main():
    root, ptp, out = sys.argv[1], sys.argv[2], sys.argv[3]
    gf = S.GFStore.from_dir(root)
    tp = np.asarray(json.loads(Path(ptp).read_text())["tp_s"])
    ix = np.rint((DISTS - gf.dist0_deg) / gf.ddist_deg).astype(int)
    sos = butter(4, [1e-3, 1e-2], btype="bandpass", fs=1.0 / gf.dt, output="sos")
    rows = []
    prev = None
    for iz in range(gf.n_depth):
        g = sosfiltfilt(sos, np.asarray(gf.tables(iz)[ix], np.float64), axis=-1)       # [dist, 10, n]
        # synthetics [mech, az, dist, comp(Z,R,T), n]
        syn = np.empty((len(MECHS), len(AZS), DISTS.size, 3, g.shape[-1]))
        for a, m in enumerate(MECHS.values()):
            for b, az in enumerate(AZS):
                M = S.g10_to_rtd(S.mt_weights(S.fault_m6(*m), az))                       # [3 (r, t, down), 10]
                x = np.einsum("cj,djn->dcn", M, g)
                syn[a, b, :, 0] = -x[:, 2]
                syn[a, b, :, 1] = x[:, 0]
                syn[a, b, :, 2] = x[:, 1]
        if prev is not None:
            cc, rr = [], []
            for k, d in enumerate(DISTS):
                t0 = tp[iz - 1, ix[k]]
                w = slice(int(t0 / gf.dt), int((t0 + 15.0 * d) / gf.dt))
                p, q = prev[:, :, k, :, w], syn[:, :, k, :, w]
                num = (p * q).sum(-1)
                n1, n2 = np.sqrt((p * p).sum(-1)), np.sqrt((q * q).sum(-1))
                ok = n1 > 1e-12 * n1.max()
                cc.append((num / np.maximum(n1 * n2, 1e-300))[ok])
                rr.append((n2 / np.maximum(n1, 1e-300))[ok])
            cc, rr = np.concatenate(cc), np.concatenate(rr)
            r = {"pair_km": [float(gf.depths_km[iz - 1]), float(gf.depths_km[iz])],
                 "cc_median": float(np.median(cc)), "cc_p05": float(np.quantile(cc, 0.05)), "cc_min": float(cc.min()),
                 "rms_p05": float(np.quantile(rr, 0.05)), "rms_median": float(np.median(rr)),
                 "rms_p95": float(np.quantile(rr, 0.95))}
            rows.append(r)
            print(json.dumps(r), flush=True)
        prev = syn
    Path(out).write_text(json.dumps({"store": gf.meta.get("version"), "band_hz": [1e-3, 1e-2], "pairs": rows}, indent=1))


if __name__ == "__main__":
    main()
