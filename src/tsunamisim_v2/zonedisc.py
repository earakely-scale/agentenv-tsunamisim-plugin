"""Catalogue rows that carry their own zone discrepancy (docs/v2/oracle.md, "Experiment: catalogue-truth
convergence").

In catalogue-truth mode the truth must be a deterministic function of the catalogue row, so the oracle can enumerate
it. With the station discrepancy on (``discrepancy.py``), the zone series are perturbed, and the zone outcomes depend
on that perturbation. So a row here is (source, site terms, one discrepancy draw per zone station):

- The draw of zone station s in row i is ``discrepancy.draw`` (gauge class) on the row's unperturbed zone series,
  from the seed (catalogue seed, catalogue index of i, s) (``row_seed``). It does not depend on which other rows a
  catalogue holds, so row i is the same in a 10k catalogue and in the 40k catalogue whose first rows it shares.
- The row's outcomes are V1's truth of its perturbed series (``outcomes``). A zone whose truth point is a gauge
  shares that gauge's draw, as in continuous mode: the gauge's record is the truth.
- The world's zone gauge records carry the truth row's draws (``scripts/v2_generate_season.py``).
- The oracle reads a zone gauge with each row's own perturbed series (``oracle.zone_gauge_loglik``), a plain AR
  likelihood with nothing left to integrate, and integrates the other stations' per-episode discrepancy exactly.

The perturbed series of every row are kept on disk (float32 [n, zones, SERIES_MIN], lattice minutes 0..1440, the
24-h horizon), written once when the catalogue is built: the oracle needs them for every row in every episode.

numpy only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import discrepancy as Dz

VERSION = "v2-zonedisc-1"
SERIES_MIN = 1441             # lattice minutes 0..1440 of the perturbed zone series kept on disk


def station_id(z: dict) -> str:
    """The discrepancy station of a zone: its truth gauge, else its zone point."""
    return z["gauge"] if z["gauge"] else f"zone:{z['zone_id']}"


def row_seed(cat_seed: int, cat_index: int, sid: str) -> int:
    return int.from_bytes(hashlib.sha256(f"zonedisc|{int(cat_seed)}|{int(cat_index)}|{sid}".encode()).digest()[:8],
                          "little")


def zone_series(store, zones: list[dict], units, slip) -> np.ndarray:
    """[Z, K] float64: the unperturbed zone series of one source (``greens.GreensStore.series_sparse``, so the bytes
    are those of ``catalogue.outcomes`` and of the episode generator)."""
    out = np.zeros((len(zones), store.t_s.size))
    for i, z in enumerate(zones):
        out[i] = store.series_sparse(units, slip, z["kind"], [z["row"]])[0]
    return out


def row_draws(x: np.ndarray, zones: list[dict], p: Dz.ClassParams, cat_seed: int, cat_index: int) -> dict:
    """{station id: discrepancy draw} of one row from its unperturbed zone series x [Z, K] ({} when p is off)."""
    out: dict[str, dict] = {}
    if not p.on():
        return out
    for i, z in enumerate(zones):
        sid = station_id(z)
        if sid not in out:
            rng = np.random.Generator(np.random.PCG64(row_seed(cat_seed, cat_index, sid)))
            out[sid] = Dz.draw(rng, x[i], p)
    return out


def perturbed(x: np.ndarray, zones: list[dict], draws: dict) -> np.ndarray:
    """[Z, K]: each zone's series with its station's draw (``discrepancy.apply``)."""
    return np.stack([Dz.apply(x[i], draws.get(station_id(z))) for i, z in enumerate(zones)])


def outcomes(store, zones: list[dict], sc: dict, etas: np.ndarray, eps: np.ndarray, table: dict | None,
             p: Dz.ClassParams, cat_seed: int, series_min: int = SERIES_MIN) -> tuple[dict, np.ndarray, dict]:
    """``catalogue.outcomes`` on the perturbed zone series of the rows of ``sc`` (with "index", the catalogue
    indices that seed the draws). Returns the outcome arrays, the perturbed unscaled series [n, Z, series_min]
    float32, the draws' shifts and arrivals (tau, T [n, Z]) and each kept series' first non-zero minute (first
    [n, Z], series_min if none)."""
    from . import catalogue as C
    from . import prior

    n, nz = len(sc["mw"]), len(zones)
    out = {"H2": np.zeros((n, nz), np.float32), "Z": np.zeros((n, nz), np.float32),
           "T_z": np.zeros((n, nz), np.float32), "T_end": np.full((n, nz, 3), np.nan, np.float32),
           "eta": np.asarray(etas, np.float32), "eps": np.asarray(eps, np.float32),
           "observed": np.zeros((n, nz), bool), "censored": np.zeros((n, nz), bool),
           "peak": np.zeros((n, nz), np.float32)}
    series = np.zeros((n, nz, series_min), np.float32)
    tau = np.zeros((n, nz), np.int16)
    T = np.zeros((n, nz), np.int32)
    first = np.full((n, nz), series_min, np.int32)
    fg = np.array([prior.site_factor(table, z["gauge"]) if z["gauge"] else 1.0 for z in zones])
    dt = float(store.t_s[1] - store.t_s[0])
    for k in range(n):
        u, s = C.scenario_slip(sc, k)
        x = zone_series(store, zones, u, s)
        d = row_draws(x, zones, p, cat_seed, int(sc["index"][k]))
        xp = perturbed(x, zones, d)
        series[k] = xp[:, :series_min]
        nzk = series[k] != 0.0
        first[k] = np.where(nzk.any(axis=1), np.argmax(nzk, axis=1), series_min)
        for i, z in enumerate(zones):
            di = d.get(station_id(z))
            if di is not None:
                tau[k, i], T[k, i] = di["tau"], di["T"]
        X = xp * (fg * np.exp(np.asarray(eps[k], np.float64)))[:, None]
        for i in range(nz):
            r = C.truth_record(X[i], float(etas[k, i]), dt)
            out["H2"][k, i], out["Z"][k, i], out["T_z"][k, i] = r["H2"], r["Z"], r["T_z"]
            out["T_end"][k, i] = r["T_end"]
            out["observed"][k, i], out["censored"][k, i] = r["observed"], r["censored"]
            out["peak"][k, i] = float(np.max(np.abs(X[i])))
    return out, series, {"tau": tau, "T": T, "first": first}


def meta(disc: dict, params_sha256: str, cat_seed: int, zones: list[dict], series_file: str, n: int,
         series_min: int = SERIES_MIN) -> dict:
    """The catalogue's record of its zone discrepancy (``Catalogue.meta["zone_disc"]``)."""
    return {"version": VERSION, "discrepancy_version": disc["version"], "discrepancy_sha256": params_sha256,
            "gauge_params": disc["gauge"].to_json(), "seed": int(cat_seed),
            "stations": [station_id(z) for z in zones], "series_file": series_file, "series_min": int(series_min),
            "series_shape": [int(n), len(zones), int(series_min)], "series_dtype": "float32"}


def rows_path(series_path: str | Path) -> Path:
    """The series' per-row side file: tau, T and first [n, Z] (``outcomes``)."""
    p = Path(series_path)
    return p.with_name(p.stem + "_rows.npz")


class ZoneSeries:
    """The catalogue's perturbed zone series (a read-only memory map, ``series`` [n, Z, series_min]) and its rows'
    first non-zero minutes (``first`` [n, Z]), which let the oracle skip rows with no signal yet."""

    def __init__(self, cat_path: str | Path, zd: dict):
        p = Path(cat_path).parent / zd["series_file"]
        self.series = np.load(p, mmap_mode="r")
        if list(self.series.shape) != list(zd["series_shape"]) or self.series.dtype != np.float32:
            raise ValueError(f"{p}: shape {self.series.shape} {self.series.dtype}, the catalogue says "
                             f"{zd['series_shape']} float32")
        with np.load(rows_path(p)) as z:
            self.first = np.asarray(z["first"], np.int64)
            self.tau = np.asarray(z["tau"], np.int64)
        self.stations = list(zd["stations"])
        self.series_min = int(zd["series_min"])


def params_from_meta(zd: dict) -> Dz.ClassParams:
    g = zd["gauge_params"]
    return Dz.ClassParams(**{k: (int(v) if k == "tau_cap" else float(v)) for k, v in g.items()})


# ------------------------------------------------------------------ the catalogue build, in worker processes

_W: dict = {}


def _init(store_path: str, zones: list[dict], table: dict | None, p_json: dict, cat_seed: int, series_path: str,
          series_min: int) -> None:
    from . import greens

    _W.update(store=greens.GreensStore(store_path, kinds=("gauge", "zone")), zones=zones, table=table,
              p=Dz.ClassParams(**{k: (int(v) if k == "tau_cap" else float(v)) for k, v in p_json.items()}),
              cat_seed=cat_seed, series=np.load(series_path, mmap_mode="r+"), series_min=series_min)


def _job(args) -> tuple[int, dict, dict]:
    a, sc, etas, eps = args
    out, series, info = outcomes(_W["store"], _W["zones"], sc, etas, eps, _W["table"], _W["p"], _W["cat_seed"],
                                 _W["series_min"])
    _W["series"][a:a + series.shape[0]] = series
    _W["series"].flush()
    return a, out, info


def build(store_path: str | Path, zones: list[dict], sc: dict, etas: np.ndarray, eps: np.ndarray,
          table: dict | None, p: Dz.ClassParams, cat_seed: int, series_path: str | Path, workers: int = 1,
          rows_per_job: int = 250, series_min: int = SERIES_MIN, log=None) -> tuple[dict, dict]:
    """Outcomes of every row of ``sc`` (CSR slip, "index") with its zone discrepancy, the perturbed series written to
    ``series_path`` (.npy, float32 [n, Z, series_min]). Rows are split into jobs of ``rows_per_job``; the result does
    not depend on ``workers``."""
    import concurrent.futures as cf
    import multiprocessing as mp
    import time

    from . import catalogue as C

    n, nz = len(sc["mw"]), len(zones)
    arr = np.lib.format.open_memmap(str(series_path), mode="w+", dtype=np.float32, shape=(n, nz, series_min))
    del arr
    jobs = []
    for a in range(0, n, rows_per_job):
        b = min(n, a + rows_per_job)
        units, slips, ptr = [], [], [0]
        for k in range(a, b):
            u, s = C.scenario_slip(sc, k)
            units.append(np.asarray(u, np.int64))
            slips.append(np.asarray(s, np.float64))
            ptr.append(ptr[-1] + len(u))
        sub = {"mw": np.asarray(sc["mw"])[a:b], "index": np.asarray(sc["index"])[a:b], "indptr": np.asarray(ptr),
               "units": np.concatenate(units), "slip_m": np.concatenate(slips)}
        jobs.append((a, sub, np.asarray(etas)[a:b], np.asarray(eps)[a:b]))
    parts: dict[int, tuple[dict, dict]] = {}
    initargs = (str(store_path), zones, table, p.to_json(), int(cat_seed), str(series_path), int(series_min))
    t0 = time.time()
    if workers <= 1:
        _init(*initargs)
        for j in jobs:
            a, out, info = _job(j)
            parts[a] = (out, info)
        _W.clear()
    else:
        with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                    initargs=initargs) as ex:
            for k, (a, out, info) in enumerate(ex.map(_job, jobs), 1):
                parts[a] = (out, info)
                if log and (k % 10 == 0 or k == len(jobs)):
                    el = time.time() - t0
                    log(f"zone discrepancy: {k}/{len(jobs)} jobs, {el:.0f} s, ~{el / k * (len(jobs) - k):.0f} s left")
    keys = sorted(parts)
    out = {f: np.concatenate([parts[a][0][f] for a in keys]) for f in parts[keys[0]][0]}
    info = {f: np.concatenate([parts[a][1][f] for a in keys]) for f in parts[keys[0]][1]}
    return out, info


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

