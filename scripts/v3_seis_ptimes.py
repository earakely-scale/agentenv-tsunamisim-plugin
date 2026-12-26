"""The first-P table of the W-phase store v1 for the pre-P window (``tsunamisim_v3.seismic.store.PWindow``;
docs/v3/seismic_likelihood.md, "The P window").

Run on a box with Pyrocko and one of the store's fomosto builds (season-3..11: /opt/seis/wbuild/wstore_v1_kKK).
Copies the build's config (same earth model, receiver depth and phase definitions) with the source depths of store v1
(4..80 km every 1 km) and only the ``begin`` phase (the store's first arrival: p, P, diffracted P), lets fomosto
tabulate it (``fomosto ttt``) and writes the time at every node [depth, distance] in seconds.

usage: python scripts/v3_seis_ptimes.py STORE_BUILD_DIR WORK_DIR OUT_JSON

Licence: this file is Apache-2.0, like the rest of this repository. It imports Pyrocko (GPL-3.0-or-later), which is not
included here: install it separately, under its own licence. The program the two form
together is under GPL-3.0. See NOTICE.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from pyrocko import gf

DEPTHS_KM = np.arange(4, 81)              # store v1
D0_DEG, DD_DEG, N_DIST = 5.0, 0.1, 851


def main():
    src, work, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cfg = gf.Store(str(src)).config
    cfg = cfg.clone() if hasattr(cfg, "clone") else cfg
    cfg.id = "wstore_v1_ptimes"
    cfg.source_depth_min = float(DEPTHS_KM[0] * 1000.0)
    cfg.source_depth_max = float(DEPTHS_KM[-1] * 1000.0)
    cfg.source_depth_delta = 1000.0
    cfg.tabulated_phases = [p for p in cfg.tabulated_phases if p.id == "begin"]
    work.mkdir(parents=True, exist_ok=True)
    sd = work / cfg.id
    if not (sd / "config").exists():
        gf.store.Store.create(str(sd), config=cfg)
    subprocess.run([str(Path(sys.executable).parent / "fomosto"), "ttt", str(sd), "--force"], check=True)
    st = gf.Store(str(sd))
    km = 111194.92664455873                      # the store's metres per degree (distance_delta / 0.1)
    assert abs(st.config.distance_delta - DD_DEG * km) < 1e-3
    tp = np.zeros((DEPTHS_KM.size, N_DIST))
    for iz, z in enumerate(DEPTHS_KM):
        for ix in range(N_DIST):
            tp[iz, ix] = st.t("begin", (float(z) * 1000.0, (D0_DEG + DD_DEG * ix) * km))
    if not np.all(np.isfinite(tp)) or np.any(np.diff(tp, axis=1) < -1e-6):
        raise SystemExit("first-P table not finite or not increasing with distance")
    model = st.config.earthmodel_1d
    doc = {"version": "wstore_v1_ptimes_1", "phase": "begin", "definition": st.config.tabulated_phases[0].definition,
           "receiver_depth_m": st.config.receiver_depth, "source_depths_km": DEPTHS_KM.tolist(),
           "distances_deg": [D0_DEG, DD_DEG, N_DIST], "units": "s after the origin",
           "earthmodel_sha256": hashlib.sha256(str(model).encode()).hexdigest(),
           "from_build": src.name, "tp_s": np.round(tp, 3).tolist()}
    out.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {out}: tp at 5 deg {tp[:, 0].min():.1f}..{tp[:, 0].max():.1f} s, at 90 deg "
          f"{tp[:, -1].min():.1f}..{tp[:, -1].max():.1f} s")


if __name__ == "__main__":
    main()
