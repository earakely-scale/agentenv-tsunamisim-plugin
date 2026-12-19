"""SYNTHETIC toy inputs for the V2 season tests: a 6-unit Green's-function store on the real receiver ids, an oracle
catalogue whose outcomes come from that store (catalogue.outcomes), and an in-memory real-day pool (tide + noise)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

from tsunamisim_core import data as D
from tsunamisim_v2 import catalogue as C
from tsunamisim_v2 import hindcast, prior
from tsunamisim_v2 import oracle as O

REPO = Path(__file__).resolve().parents[2]
RECEIVERS = REPO / "data" / "v2" / "greens" / "receivers_pacific_4m_c2.json"
N_SRC = 6
N_T = 36 * 60 + 1
DART_STATIONS = ("21401", "21413", "21416")
GAUGES_WITH_DATA = ("coops:1617760", "coops:1615680", "coops:1612340", "coops:1611400", "ioc:mala", "ioc:petr")
BLOCK = {"block_id": "rd-toy", "start_utc": "2020-03-01T00:00:00Z",
         "days": ["2020-03-01", "2020-03-02", "2020-03-03", "2020-03-04", "2020-03-05"]}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def receivers() -> list[dict]:
    return json.loads(RECEIVERS.read_text())["receivers"]


def _wave(t, t_arr, period=1200.0, decay=6 * 3600.0):
    x = np.where(t >= t_arr, np.sin(2 * np.pi * (t - t_arr) / period) * np.exp(-(t - t_arr) / decay), 0.0)
    return x


def make_store(path: Path) -> tuple[Path, list[dict]]:
    rec = receivers()
    gauges = [r for r in rec if r["kind"] == "gauge"]
    zones = [r for r in rec if r["kind"] == "zone"]
    darts = []
    for st in DART_STATIONS:
        darts.append(next(r for r in rec if r["kind"] == "dart" and r.get("station") == st))
    t = 60.0 * np.arange(N_T)
    rng = np.random.default_rng(42)
    Gg = np.zeros((N_SRC, len(gauges), N_T), np.float32)
    for j in range(len(gauges)):
        arr = 3600.0 + 60.0 * (7 * j % 300)
        Gg[:, j] = (rng.uniform(0.02, 0.25, (N_SRC, 1)) * _wave(t, arr)[None, :]).astype(np.float32)
    Gd = np.zeros((N_SRC, len(darts), N_T), np.float32)
    for j in range(len(darts)):
        Gd[:, j] = (rng.uniform(0.002, 0.02, (N_SRC, 1)) * _wave(t, 1200.0 + 900.0 * j, period=900.0)[None, :])
    Gd[0, 0, :] += 0.05            # a coseismic uplift at the first DART (a bottom sensor rides it out)
    Gz = np.zeros((N_SRC, len(zones), N_T), np.float32)
    arrays = {"G_dart": Gd, "G_gauge": Gg, "G_zone": Gz, "t_s": t,
              "ids_dart": np.array([r["id"] for r in darts]), "ids_gauge": np.array([r["id"] for r in gauges]),
              "ids_zone": np.array([r["id"] for r in zones])}
    path.parent.mkdir(parents=True, exist_ok=True)
    hindcast._write_npz(path, arrays)
    return path, darts


def make_catalogue(store_path: Path, path: Path, n: int = 10, zone_disc: Path | None = None) -> O.Catalogue:
    """The toy catalogue; with ``zone_disc`` (discrepancy params) every row carries its own zone discrepancy
    (``zonedisc``), its perturbed zone series written beside ``path``."""
    from tsunamisim_v2 import discrepancy as Dz
    from tsunamisim_v2 import greens
    from tsunamisim_v2 import zonedisc as ZD

    store = greens.GreensStore(store_path)
    zones = C.zone_table(store.ids)
    params = prior.load_params("kuril_kamchatka")
    table = prior.load_site_table(params, "pacific_4m_c2")
    rng = np.random.default_rng(7)
    units, slips, ptr = [], [], [0]
    for _ in range(n):
        u = np.sort(rng.choice(N_SRC, size=int(rng.integers(1, N_SRC + 1)), replace=False))
        units.append(u.astype(np.int64))
        slips.append(rng.uniform(1.0, 12.0, u.size))
        ptr.append(ptr[-1] + u.size)
    sc = {"mw": rng.uniform(7.6, 9.1, n), "indptr": np.asarray(ptr), "units": np.concatenate(units),
          "slip_m": np.concatenate(slips)}
    gauge_ids = [z["gauge"] for z in zones]
    extras = [g["gauge_id"] for g in json.loads((REPO / "data" / "v1" / "gauges_extra.json").read_text())]
    gauge_ids += [g for g in extras if g not in gauge_ids]
    eps = np.stack([C.site_eps(params, 99, i, len(gauge_ids)) for i in range(n)])
    etas = np.tile(np.array([3600.0 + 60.0 * (7 * store.ids["gauge"].index(z["gauge"]) % 300) for z in zones]),
                   (n, 1))
    sc["index"] = np.arange(100, 100 + n)
    meta = {"toy": True}
    if zone_disc is None:
        out = C.outcomes(store, zones, sc, etas, eps[:, :len(zones)], table)
    else:
        disc = Dz.load_params(zone_disc)
        series = path.with_name(path.stem + "_zone_series.npy")
        out, zser, zinfo = ZD.outcomes(store, zones, sc, etas, eps[:, :len(zones)], table, disc["gauge"], 99)
        np.save(series, zser)
        np.savez(ZD.rows_path(series), **zinfo)
        meta["zone_disc"] = ZD.meta(disc, "toy", 99, zones, series.name, n)
    cat = O.Catalogue(tag="toy-catalogue-xq7", index=np.arange(100, 100 + n), mw=sc["mw"],
                      hypo=np.column_stack([rng.uniform(44, 54, n), rng.uniform(148, 162, n), rng.uniform(10, 40, n)]),
                      centroid=np.column_stack([rng.uniform(44, 54, n), rng.uniform(148, 162, n),
                                                rng.uniform(10, 40, n)]),
                      mech=np.column_stack([rng.uniform(200, 230, n), rng.uniform(12, 25, n), rng.uniform(85, 95, n)]),
                      indptr=sc["indptr"], units=sc["units"], slip=sc["slip_m"], n_src=N_SRC,
                      zone_ids=[z["zone_id"] for z in zones], observed=out["observed"], Y=C.Y(out).astype(float),
                      T_z=out["T_z"].astype(float), T_end=out["T_end"].astype(float), gauge_ids=gauge_ids, eps=eps,
                      censored=out["censored"], meta=meta)
    O.write_catalogue(path, cat)
    return cat


class ToyPool:
    """The generator's real-day interface on made-up records: tides plus AR noise, a gap, deterministic."""

    def __init__(self, darts: list[dict]):
        self.blocks = [BLOCK]
        self.darts = [{"station": r["station"], "name": f"toy {r['station']}", "owner": "toy", "licence": "toy",
                       "nc": False, "deployments": [], "current": {"lat": r["lat"], "lon": r["lon"]}} for r in darts]
        self.gauge_calls = {}

    def block_start(self, b: dict) -> float:
        return D.iso_to_epoch(b["start_utc"])

    def gauge(self, block: dict, gauge_id: str, origin: float) -> dict | None:
        if gauge_id not in GAUGES_WITH_DATA:
            return None
        dt = 360.0 if gauge_id == "coops:1611400" else 60.0
        t0 = math.floor((origin - 24 * 3600.0) / dt) * dt
        grid = t0 + dt * np.arange(int((origin + 36 * 3600.0 - t0) // dt) + 1)
        rng = np.random.default_rng(int(hashlib.sha256(f"{gauge_id}|{int(origin)}".encode()).hexdigest()[:12], 16))
        tide = 0.4 * np.sin(2 * np.pi * grid / 44712.0) + 0.15 * np.sin(2 * np.pi * grid / 86164.0)
        noise = np.cumsum(rng.normal(0, 0.002, grid.size)) * 0.1 + rng.normal(0, 0.004, grid.size)
        raw = 1.2 + tide + noise
        raw[200:230] = np.nan
        rec = {"gauge_id": gauge_id, "name": f"toy {gauge_id}", "lat": 20.0, "lon": -155.0, "source":
               gauge_id.split(":")[0], "sensor": "1-min", "t0_utc": D.epoch_to_iso(t0), "dt_s": dt, "raw": raw,
               "tide_agent": 1.2 + tide, "tide_agent_method": "toy", "latency_s": 300.0, "licence": "toy", "nc": False,
               "_grid": grid}
        self.gauge_calls[(gauge_id, origin)] = rec
        return rec

    def dart_background(self, station: str, t0: float, t1: float) -> list[tuple[float, float]]:
        t = np.arange(math.ceil(t0 / 900.0) * 900.0, t1 + 1.0, 900.0)
        rng = np.random.default_rng(int(station))
        h = 5000.0 + 0.3 * np.sin(2 * np.pi * t / 44712.0) + rng.normal(0, 0.001, t.size)
        return [(float(a), float(round(b, 3))) for a, b in zip(t, h, strict=True)]


def season_config(gen, tmp: Path, cat_path: Path, store_path: Path, seed: int = 987654321987, out: str = "",
                  **kw):
    return gen.SeasonConfig(season="toy", seed=seed, n=6, catalogue=str(cat_path), store=str(store_path),
                            mode="catalogue", dry_run=True, out=out or str(tmp / "season"), **kw)
