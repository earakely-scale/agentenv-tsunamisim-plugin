"""The behaviour-driven cost (V3 M3; docs/v3/behaviour.md, "Cost"): V1's scorer with its two behavioural inputs
replaced, reported next to v1c-1 and never instead of it (PLAN: the behaviour track stays secondary).

V1's cost per zone z, threshold k and scored minute t (src/tsunamisim_core/scoring.py, v1c-1) is

    c = M_zk m_zk(t) 1(Y_zk >= th_k) 1(l_z(t) < k) + (A_zk / 60) 1(not ok_zk(t)) 1(l_z(t) >= k),

summed over scored zone-thresholds. The track keeps every mask, the miss density m (BETA of a full miss before
arrival through V1's time-to-safety curve F, 1 - BETA spread over the post-arrival window) and the coefficients M, and
replaces two factors:

- **Exposure** e_zk(t) replaces 1(l_z(t) < k). Before arrival it is the exposed share at the arrival time T_z,
  constant over the pre-arrival minutes (so V1's page normalisation, sum of m over the grid, still scales it); after
  arrival it is the exposed share at minute t. Exposed = at home or en route (people queued in cars count as
  exposed). k = 2 uses the standard zone (where a 1-3 m crest floods); k = 3 the whole maximum-class zone. Normalised
  ("attainable", the default) as (x - x_best) / (x_none - x_best), clipped to [0, 1], where x_none is the exposure
  with no product and x_best with a major warning from the page on; or ("plan", PLAN's formula) as x / x_none.
- **Evacuation burden** replaces (A_zk / 60) 1(l >= k): evacuees away from home (en route or at safety) times D2's
  2.77e-6 de per evacuee-hour times (1 + shadow ratio), charged while the evacuation is needless, i.e. where V1
  charges false alarms (not ok_zk): the standard zone's evacuees under k = 2, the extended zone's under k = 3.

**Lethality (M4, pluggable).** Before V3 M4 the life-safety term is the M-based miss above. When M4 supplies flooded
cells for a zone (`cells`: population, stratum, first-flooding time, flow depth and speed) and a depth-mortality
function (`lethality`, L(D, U) in [0, 1]; its form is a pending M4 decision), the zone's k = 2 and k = 3 life-safety
terms are replaced by PLAN's sum over cells of P_cell x_stratum(T_cell) L(D_cell, U_cell), in deaths (= de), with x
the absolute exposed share (home or en route, queued cars included). The evacuation burden is unchanged.

Model B applies to the zones whose region is in `TrackSettings.b_regions`, by default JP only. Threshold k = 1
(beach and harbour users, D2's E1) and every other zone keep V1's inputs: the behaviour model is calibrated on
residents of Japanese hazard zones only, and US zones keep V1's inputs until Hawaii DOT's data can calibrate the US
shadow load (decision B2 of 2026-12-24; `b_regions=("JP", "US")` runs them under model B as a sensitivity). With
`behaviour="v1fixed"` every zone keeps V1's inputs, and the track reproduces v1c-1 exactly (same arrays, same
arithmetic; tests/test_v3_cost.py).

Shadow ratio [A]: JP 1.0 (decision D2's S = 2: as many people again outside the zone move or lose time); US 11.5 (the
Honolulu AAR's quote of HDOT's initial finding, 92% of vehicle trips unnecessary; uncalibrated until the HDOT study,
decision 8; used only when US zones run under model B). Queue vehicle-hours are reported, not charged separately
(decision 10, A: the person-hours in a queue are already evacuee-hours).
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from tsunamisim_core.products import level_matrix
from tsunamisim_core.scoring import (
    BETA,
    NDIGITS,
    THETA,
    _terms,
    cost_arrays,
    minute_grid,
    score_products,
    stratum,
    truth_arrays,
)

from . import behaviour as B
from .products import behaviour_products, level_changes, public_timeline, region_of

COST_VERSION = "v3c-1"
EXPOSURE_PATH = Path(__file__).resolve().parents[2] / "data" / "v3" / "exposure_v3e1.json"
EVAC_DE_PER_HOUR = 2.77e-6  # decision D2, docs/weights-d2.md section 4.1
SHADOW_RATIO = {"JP": 1.0, "US": 11.5}
MISS_NORMS = ("attainable", "plan")
BEHAVIOURS = ("B", "v1fixed")
DEFAULT_SEED = 20261223
DEFAULT_N = 20000


@dataclass(frozen=True)
class TrackSettings:
    behaviour: str = "B"
    miss_norm: str = "attainable"
    n_per_zone: int = DEFAULT_N
    seed: int = DEFAULT_SEED
    beta: float = BETA
    shadow_ratio: tuple[tuple[str, float], ...] = tuple(SHADOW_RATIO.items())
    evac_de_per_hour: float = EVAC_DE_PER_HOUR
    occupancy: float = 1.5  # [A] persons per evacuating car (queue vehicle-hours, reported only)
    covariates: bool = True  # M2 zone covariates from data/v3/exposure_v3e1.json (False: the calibration reference)
    b_regions: tuple[str, ...] = ("JP",)  # regions under model B; US keeps V1's inputs (decision B2, 2026-12-24)

    def __post_init__(self):
        if self.behaviour not in BEHAVIOURS:
            raise ValueError(f"behaviour must be one of {BEHAVIOURS}")
        if self.miss_norm not in MISS_NORMS:
            raise ValueError(f"miss_norm must be one of {MISS_NORMS}")
        if not set(self.b_regions) <= {"JP", "US"}:
            raise ValueError("b_regions must be drawn from ('JP', 'US'): the model has no grammar for other regions")


@dataclass(frozen=True)
class Cell:
    """A flooded land cell of a zone (V3 M4's output): residents, which stratum they live in ("std", the standard
    zone, or "ext", the extended maximum-class zone), the first flooding time (minutes after origin), and the maximum
    flow depth (m) and speed (m/s) there."""

    population: float
    t_flood_min: float
    depth_m: float
    speed_ms: float = 0.0
    stratum: str = "std"

    def __post_init__(self):
        if self.stratum not in ("std", "ext"):
            raise ValueError("stratum must be 'std' or 'ext'")
        if self.population < 0 or self.depth_m < 0 or self.speed_ms < 0:
            raise ValueError("population, depth and speed must be >= 0")


# L(depth_m, speed_ms) -> mortality in [0, 1], vectorised over cells; the function is M4's decision.
Lethality = Callable[[np.ndarray, np.ndarray], np.ndarray]


def cell_deaths(cells: list[Cell], lethality: Lethality, exposed: Callable[[str, np.ndarray], np.ndarray]) -> float:
    """Expected deaths over a zone's flooded cells: sum P x_stratum(T) L(D, U). `exposed(stratum, t_min)` gives the
    absolute exposed share of a stratum at the given times."""
    if not cells:
        return 0.0
    total = 0.0
    for st in ("std", "ext"):
        cs = [c for c in cells if c.stratum == st]
        if not cs:
            continue
        pop = np.array([c.population for c in cs], dtype=float)
        t = np.array([c.t_flood_min for c in cs], dtype=float)
        lv = np.asarray(lethality(np.array([c.depth_m for c in cs], dtype=float),
                                  np.array([c.speed_ms for c in cs], dtype=float)), dtype=float)
        if np.any(lv < 0) or np.any(lv > 1) or not np.all(np.isfinite(lv)):
            raise ValueError("lethality must return values in [0, 1]")
        total += float(np.sum(pop * exposed(st, t) * lv))
    return total


def _r(x: float) -> float:
    return round(float(x), NDIGITS)


def counts_on_grid(t_event: np.ndarray, t_min: np.ndarray) -> np.ndarray:
    """Number of finite event times <= each grid time (NaN never happens)."""
    s = np.sort(t_event[np.isfinite(t_event)])
    return np.searchsorted(s, t_min, side="right").astype(float)


def zone_exposure(res: B.SimResult, zone_index: int, t_min: np.ndarray) -> dict:
    """Per stratum (standard, extended): the share exposed (home or en route, i.e. not at safety) and the share away
    (en route or at safety) at each grid time (minutes after origin), and the stratum sizes in the sample."""
    sel = res.zone == zone_index
    std = res.std[sel] if res.std is not None else np.ones(int(sel.sum()), dtype=bool)
    out = {}
    for name, m in (("std", std), ("ext", ~std)):
        n = int(m.sum())
        if n == 0:
            out[name] = {"n": 0, "exposed": np.ones_like(t_min), "away": np.zeros_like(t_min)}
            continue
        dep = res.t_depart[sel][m]
        arr = res.t_arrive[sel][m]
        ret = res.t_return[sel][m]
        n_dep, n_arr, n_ret = (counts_on_grid(a, t_min) for a in (dep, arr, ret))
        out[name] = {"n": n, "exposed": 1.0 - (n_arr - n_ret) / n, "away": (n_dep - n_ret) / n}
    return out


def _x_k(ex: dict, w_std: float) -> dict:
    """Exposed share for k = 2 (standard zone) and k = 3 (maximum-class zone: E-weighted mix of the strata)."""
    x2 = ex["std"]["exposed"]
    x3 = w_std * ex["std"]["exposed"] + (1.0 - w_std) * ex["ext"]["exposed"]
    return {2: x2, 3: x3}


def _norm(x, x_none, x_best, how: str):
    if how == "plan":
        return np.where(x_none > 0, x / np.maximum(x_none, 1e-15), 0.0)
    den = x_none - x_best
    r = np.where(den > 1e-9, (x - x_best) / np.where(den > 1e-9, den, 1.0), np.where(x > x_best + 1e-9, 1.0, 0.0))
    return np.clip(r, 0.0, 1.0)


@functools.lru_cache(maxsize=4)
def _zone_covariates(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text())["covariates"] if p.exists() else {}


def behaviour_zone(zone: dict, changes: list[tuple[float, int]], covariates: bool = True) -> B.Zone:
    """The behaviour model's Zone for a zones.json row and its level change points (minutes after origin), with the
    zone's M2 covariates (car use, distance to safety, road load) when `covariates` and the zone is covered."""
    region = region_of(zone)
    e2, e3 = float(zone.get("E2", 0)), float(zone.get("E3", 0))
    w_std = e2 / e3 if e3 > 0 else 1.0
    pub = public_timeline(changes, region)
    cov = _zone_covariates(str(EXPOSURE_PATH)).get(zone["zone_id"], {}) if covariates else {}
    return B.Zone(name=zone["zone_id"], weight=1.0, products=behaviour_products(pub), region=region,
                  w_std=min(max(w_std, 0.0), 1.0), car_shift=float(cov.get("car_shift", 0.0)),
                  dist_shift=float(cov.get("dist_shift", 0.0)), t_clear_factor=float(cov.get("t_clear_factor", 1.0)))


def behaviour_track(zones: list[dict], truth: dict | None, products: list[dict], t_start: float, horizon: float,
                    origin: float, params: B.Params | None = None, settings: TrackSettings = TrackSettings(),
                    grid: np.ndarray | None = None, cells: dict[str, list[Cell]] | None = None,
                    lethality: Lethality | None = None) -> dict:
    """The behaviour-track cost of a product list. `zones` are zones.json rows (M_de, A_de_per_hour, E1-E3, country);
    `products` V1 product dicts (epoch `t`); times in epoch seconds. Returns totals and breakdowns in de, like
    scoring.score_levels, plus behaviour diagnostics per zone. `cells` (zone_id -> flooded cells) with `lethality`
    replace the M-based life-safety terms (k = 2, 3) of the zones they cover (model B only)."""
    if (cells is None) != (lethality is None):
        raise ValueError("cells and lethality are given together")
    s = settings
    zone_ids = [z["zone_id"] for z in zones]
    grid = minute_grid(t_start, horizon) if grid is None else grid
    levels = level_matrix(products, zone_ids, grid)
    M, A = cost_arrays(zone_ids, zones)
    ta = truth_arrays(zone_ids, truth, horizon)
    m, ok = _terms(ta, grid, s.beta)
    kk = np.arange(1, 4)[None, :, None]
    below = levels[:, None, :] < kk
    scored = ta["scored"][:, :, None]
    e = below.astype(float)
    b = (~ok) & (~below) & scored
    b = b.astype(float)
    fa_rate = np.broadcast_to(A[:, :, None] / 60.0, b.shape).copy()
    diag: dict[str, dict] = {}
    deaths = np.zeros(len(zone_ids))  # cell-based life-safety (M4), per zone
    if s.behaviour == "B":
        p = params if params is not None else B.load_params(B.PARAMS_V3B1_PATH)
        shadow = dict(s.shadow_ratio)
        t_min = (grid - origin) / 60.0
        t_page = (t_start - origin) / 60.0
        for i, z in enumerate(zones):
            region = region_of(z)
            if region not in s.b_regions or not ta["observed"][i] or float(z.get("E3", 0)) <= 0:
                continue
            ch = level_changes(products, z["zone_id"], origin, t_from=t_start, t_until=horizon)
            bz = behaviour_zone(z, ch, s.covariates)
            tz = ta["tz"][i]
            tz_min = (tz - origin) / 60.0 if np.isfinite(tz) else math.inf
            times = np.append(t_min, tz_min if np.isfinite(tz_min) else 0.0)
            sims = {"agent": bz, "none": replace(bz, products=())}
            if s.miss_norm == "attainable":
                sims["best"] = replace(bz, products=((t_page, 3),))
            ex, x = {}, {}
            for key, zz in sims.items():
                r = B.simulate([zz], p, n_per_zone=s.n_per_zone, seed=s.seed, zone_seeds=[i])
                ex[key] = zone_exposure(r, 0, times)
                x[key] = _x_k(ex[key], bz.w_std)
                if key == "agent":
                    ag = r
            exposed_T = {}
            for k in (2, 3):
                xb = x["best"][k] if "best" in x else np.zeros_like(times)
                nrm = _norm(x["agent"][k], x["none"][k], xb, s.miss_norm)
                pre = float(nrm[-1]) if np.isfinite(tz_min) else 1.0
                e[i, k - 1, :] = np.where(t_min < tz_min, pre, nrm[:-1])
                exposed_T[k] = round(float(x["agent"][k][-1]), 6) if np.isfinite(tz_min) else None
                away = ex["agent"]["std" if k == 2 else "ext"]["away"][:-1]
                pop = float(z["E2"]) if k == 2 else float(z["E3"]) - float(z["E2"])
                fa_rate[i, k - 1, :] = s.evac_de_per_hour * (1.0 + shadow.get(region, 1.0)) / 60.0
                b[i, k - 1, :] = ((~ok[i, k - 1]) & ta["scored"][i, k - 1]) * away * pop
            zc = (cells or {}).get(z["zone_id"])
            if zc:
                res_ag = ag

                def _exposed(st: str, t: np.ndarray, _r=res_ag) -> np.ndarray:
                    return zone_exposure(_r, 0, t)[st]["exposed"]

                deaths[i] = cell_deaths(zc, lethality, _exposed)
                e[i, 1:, :] = 0.0
            # Evacuee-hours within the episode: a return after its end (or none, under a warning still in force at
            # the end) counts up to the end.
            away_min = np.minimum(ag.t_return, float(t_min[-1])) - ag.t_depart
            evac_h = float(np.where(ag.evac, np.maximum(away_min, 0.0), 0.0).sum() / 60.0)
            n, e3 = int(ag.evac.size), float(z["E3"])
            diag[z["zone_id"]] = {
                "region": region, "w_std": round(bz.w_std, 6), "products": [list(c) for c in ch],
                "evacuated_share": round(float(ag.evac.mean()), 6), "exposed_at_T": exposed_T,
                "evacuee_hours": round(evac_h / n * e3, 3),
                "queue_vehicle_hours": round(float(ag.queue_vehicle_hours[0]) / n * e3 / s.occupancy, 3),
            }
            if zc:
                diag[z["zone_id"]]["cell_deaths"] = _r(deaths[i])
    miss = M[:, :, None] * m * ta["reached"][:, :, None] * e * scored
    fa = fa_rate * b
    miss_z, fa_z = miss.sum(axis=(1, 2)) + deaths, fa.sum(axis=(1, 2))
    miss_k, fa_k = miss.sum(axis=(0, 2)), fa.sum(axis=(0, 2))
    per_zone = {}
    for i, zid in enumerate(zone_ids):
        if not ta["observed"][i]:
            continue
        per_zone[zid] = {"cost": _r(miss_z[i] + fa_z[i]), "miss": _r(miss_z[i]), "fa": _r(fa_z[i]),
                         "behaviour": "B" if zid in diag else "v1fixed"}
    per_threshold = {f"{THETA[k]:g}": {"miss": _r(miss_k[k]), "fa": _r(fa_k[k])} for k in range(3)}
    life = float(miss.sum() + deaths.sum())
    C = life + float(fa.sum())
    return {"cost_version": COST_VERSION, "behaviour": s.behaviour, "miss_norm": s.miss_norm, "units": "de",
            "C": _r(C), "miss": _r(life), "fa": _r(fa.sum()), "life_safety": _r(life),
            "cell_deaths": _r(deaths.sum()) if cells is not None else None,
            "n_minutes": int(grid.size), "per_zone": per_zone, "per_threshold": per_threshold, "zones_B": diag,
            "behaviour_version": B.model_version(p) if s.behaviour == "B" else None,
            "b_regions": list(s.b_regions) if s.behaviour == "B" else [], "seed": s.seed,
            "n_per_zone": s.n_per_zone}


def score_products_v3(zones: list[dict], truth: dict | None, products: list[dict], t_start: float, horizon: float,
                      origin: float, params: B.Params | None = None, settings: TrackSettings = TrackSettings(),
                      cells: dict[str, list[Cell]] | None = None, lethality: Lethality | None = None) -> dict:
    """V1's score (v1c-1, unchanged, the primary score) with the behaviour track next to it under
    `behaviour_track`, including the track's idle cost and skill."""
    res = score_products(zones, truth, products, t_start, horizon)
    tr = behaviour_track(zones, truth, products, t_start, horizon, origin, params, settings, cells=cells,
                         lethality=lethality)
    idle = behaviour_track(zones, truth, [], t_start, horizon, origin, params, settings, cells=cells,
                           lethality=lethality)
    tr["C_idle"] = idle["C"]
    tr["S_event"] = round(1.0 - tr["C"] / idle["C"], 6) if idle["C"] > 0 else None
    tr["stratum"] = stratum(truth)
    res["behaviour_track"] = tr
    return res


def load_zones(root: Path | None = None) -> list[dict]:
    import json

    root = root or Path(__file__).resolve().parents[2]
    return json.loads((root / "data" / "v1" / "zones.json").read_text())
