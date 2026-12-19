"""V3 public-behaviour model, prototype of option B in docs/v3/PLAN.md.

A seeded, vectorised population model: in-zone residents of one or more zones respond to a timeline of tsunami
products (advisory, warning, major warning, downgrades, all-clear) and to municipal evacuation orders. Same zones,
parameters, population size and seed give the same arrays.

Per person i of zone z (times in minutes after origin):

1. Cues. Product k (time t_k, level L_k) reaches i at t_k + d_i (d_i ~ Exp(tau_rx), one latency per person) if
   v_i < reach[L_k], or if i already holds a product (downgrades and the all-clear reach everyone informed). Each
   upgrade to level >= 2 is followed after `order_lag_min` by a municipal order, which reaches i if v_i < cover[L];
   the next product below level 2 lifts it. Because reach and cover share v_i, order receipt implies information.
2. Decision. After each receipt the cue strength is q = max(q_info[level held], q_order if an order is held,
   q_shake if the zone felt shaking), shifted on the logit scale by gamma_fa x prior false alarms. Person i decides
   at the first receipt with q > u_i, u_i ~ U(0, 1) (a latent threshold, so a stronger cue never lowers response).
3. Departure after a Burr XII delay. If at departure q <= u_i (a cancellation or downgrade has arrived), i stands
   down.
4. Mode: car with probability expit(a + b ln d_i), d_i ~ lognormal distance to safety (km).
5. Travel: walking 60 d / v_walk; car 60 d / v_car plus the delay of a point queue on i's road link. The queue is
   fluid: each departer adds its car probability (not a sampled car) of work, so the queue is smooth in parameters.
6. Return at the earlier of arrival + dwell (lognormal) and the first receipt after arrival with q <= u_i, plus an
   Exp(tau_return) lag.

Survey statistics (`survey_stats`) average over each person's mode probability and apply a measurement model:
reported durations are the true value plus logistic noise, heaped to the nearest 5 minutes ("heaping", primary) or
rounded to the minute ("face"); congestion is reported when a delay exceeds a logistic threshold around w0.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

BEHAVIOUR_VERSION = "v3b-0"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "v3"
PARAMS_PATH = DATA_DIR / "behaviour_params.json"
SCENARIO_DIR = DATA_DIR / "scenarios"
HELDOUT_SCENARIO = SCENARIO_DIR / "kamchatka2025.json"
MEASUREMENTS = ("heaping", "face")


@dataclass(frozen=True)
class Zone:
    """One in-zone population and the product timeline it saw. `products` is a sorted tuple of (minute, level) with
    level 0 none or cleared, 1 advisory, 2 warning, 3 major warning."""

    name: str
    weight: float
    products: tuple[tuple[float, int], ...]
    order_lag_min: float = 10.0
    eta_min: float = math.inf
    shaking: bool = False
    region: str = "JP"
    prior_false_alarms: int = 0

    def __post_init__(self):
        ts = [t for t, _ in self.products]
        if ts != sorted(ts):
            raise ValueError(f"zone {self.name}: products must be sorted by time")
        if any(lv not in (0, 1, 2, 3) for _, lv in self.products):
            raise ValueError(f"zone {self.name}: levels must be 0..3")


def zones_from_json(obj: dict) -> list[Zone]:
    out = []
    for z in obj["zones"]:
        out.append(Zone(name=z["name"], weight=float(z["weight"]),
                        products=tuple((float(t), int(lv)) for t, lv in z["products"]),
                        order_lag_min=float(z.get("order_lag_min", 10.0)), eta_min=float(z.get("eta_min", math.inf)),
                        shaking=bool(z.get("shaking", False)), region=z.get("region", "JP"),
                        prior_false_alarms=int(z.get("prior_false_alarms", 0))))
    return out


def load_scenario(path: str | Path) -> list[Zone]:
    return zones_from_json(json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class Params:
    """Model parameters. Defaults are placeholders; calibrated values live in data/v3/behaviour_params.json. Index
    0..3 of the per-level tuples is the product level. [A] marks an assumption, [C] a calibrated value."""

    reach: tuple[float, float, float, float] = (0.0, 0.856, 0.856, 0.984)  # [C] sanriku2026 / chile2010; adv = warn [A]
    cover: tuple[float, float, float, float] = (0.0, 0.0, 0.567, 0.849)  # [C] sanriku2026 / chile2010; adv 0 [A]
    # [C] warning; advisory = K_ADV x warning and major = warning are assumptions [A]
    q_info: tuple[float, float, float, float] = (0.0, 0.06, 0.12, 0.12)
    q_order: float = 0.41  # [C]
    q_shake: float = 0.0  # [A] not identifiable from the tuning data
    gamma_fa: float = 0.0  # [A] logit shift per prior false alarm; swept, not fitted
    tau_rx_min: float = 10.0  # [A] mean receipt latency
    dep_c: float = 3.8  # [C] Burr XII shape c, miyagi2025 Q6: F(x) = 1 - (1 + (x / scale)^c)^-k
    dep_k: float = 0.47  # [C] Burr XII shape k
    dep_scale_min: float = 14.7  # [C] Burr XII scale
    dist_mu: float = 0.4  # [C] ln km
    dist_sigma: float = 1.0  # [C]
    mode_a: float = 0.0  # [C] car logit intercept
    mode_b: float = 1.5  # [C] car logit slope on ln d
    v_walk_kmh: float = 4.32  # [A] 1.2 m/s
    v_car_kmh: float = 30.0  # [A] free-flow evacuation speed
    t_clear_min: float = 60.0  # [C] minutes to clear the whole zone through its links if everyone drove
    sigma_link: float = 0.5  # [C] lognormal spread of link clearance times
    n_links: int = 50  # [A]
    w0_min: float = 5.0  # [A] delay above which congestion is reported
    s_w_min: float = 1.0  # [A] logistic spread of that threshold
    s_report_min: float = 1.0  # [A] logistic noise of reported durations before heaping
    v_seen_walk: float = 0.5  # [A] chance a non-car evacuee on a congested link reports congestion (bounds 0 and 1)
    load_mult: dict = field(default_factory=lambda: {"JP": 1.0, "US": 12.5})  # [C] US: honolulu2025 HDOT 92%
    reach_adv_us: float = 0.5  # [A] no WEA for US advisories
    dwell_median_min: float = 240.0  # [A] read from shingu2025 Fig. 7
    dwell_sigma: float = 0.6  # [A]
    tau_return_min: float = 30.0  # [A]

    def to_json(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_json(cls, d: dict) -> Params:
        names = {f.name for f in fields(cls)}
        kw = {}
        for k, v in d.items():
            if k not in names:
                continue
            kw[k] = tuple(v) if isinstance(v, list) else v
        return cls(**kw)


def load_params(path: str | Path = PARAMS_PATH, variant: str | None = None) -> Params:
    """The calibrated parameters (primary fit, or a named sensitivity variant)."""
    d = json.loads(Path(path).read_text())
    if variant is None or variant == "primary":
        return Params.from_json(d["params"])
    return Params.from_json(d["variants"][variant]["params"])


@dataclass
class SimResult:
    """Per-person arrays (all zones concatenated). Times are minutes after origin; NaN where not applicable."""

    zone_names: list[str]
    zone_weights: np.ndarray
    zone: np.ndarray  # int zone index
    weight: np.ndarray  # zone weight / persons simulated in the zone
    evac: np.ndarray  # bool: departed
    t_decide: np.ndarray
    t_depart: np.ndarray
    p_car: np.ndarray  # car probability given distance
    car: np.ndarray  # bool: sampled mode (for agent-level outputs)
    walk_min: np.ndarray  # walking time if walking
    car_free_min: np.ndarray  # free-flow car time if driving
    link_delay_min: np.ndarray  # queue delay on the person's link at departure
    t_arrive: np.ndarray  # with the sampled mode
    t_return: np.ndarray
    stood_down: np.ndarray  # bool: decided, then stood down before departure
    queue_vehicle_hours: np.ndarray  # per zone, expected vehicle-hours of queueing


def _link_factors(sigma: float, n_links: int) -> np.ndarray:
    """Deterministic lognormal quantiles with mean 1 (relative clearance time of each link)."""
    z = norm.ppf((np.arange(n_links) + 0.5) / n_links)
    h = np.exp(sigma * z)
    return h / h.mean()


def _events(z: Zone) -> list[tuple[float, str, int]]:
    """Global event list (base time, kind, level), sorted; every person sees it shifted by its own latency. Orders
    that would be issued after the level has dropped below 2 are dropped."""
    ev: list[tuple[float, str, int]] = []
    prev = 0
    prods = list(z.products)
    for k, (t, lv) in enumerate(prods):
        ev.append((t, "product", lv))
        if lv >= 2 and lv > prev:
            t_order = t + z.order_lag_min
            lifted = any(t2 <= t_order and lv2 < 2 for t2, lv2 in prods[k + 1:])
            if not lifted:
                ev.append((t_order, "order", lv))
        prev = lv
    ev.sort(key=lambda e: (e[0], 0 if e[1] == "product" else 1))
    return ev


def _adjust(q: np.ndarray, shift: float) -> np.ndarray:
    if shift == 0.0:
        return q
    with np.errstate(divide="ignore"):
        return np.where(q > 0, expit(logit(np.clip(q, 1e-12, 1 - 1e-12)) + shift), 0.0)


def _simulate_zone(z: Zone, p: Params, n: int, rng: np.random.Generator) -> dict:
    # Common random numbers: the draws do not depend on the parameters (transforms are applied afterwards).
    U = rng.random((9, n))
    Zn = rng.standard_normal((2, n))
    v, u, ud, udep, um, ulink, _, _, uret = U
    delta = -p.tau_rx_min * np.log1p(-ud)
    dep_delay = p.dep_scale_min * np.expm1(-np.log1p(-udep) / p.dep_k) ** (1.0 / p.dep_c)
    lnd = p.dist_mu + p.dist_sigma * Zn[0]
    dwell = p.dwell_median_min * np.exp(p.dwell_sigma * Zn[1])
    ret_lag = -p.tau_return_min * np.log1p(-uret)
    link = np.minimum((ulink * p.n_links).astype(np.int64), p.n_links - 1)

    reach = np.array(p.reach, dtype=float)
    if z.region == "US":
        reach[1] = p.reach_adv_us
    q_info = np.array(p.q_info, dtype=float)
    shift = p.gamma_fa * z.prior_false_alarms
    q_shake = p.q_shake if z.shaking else 0.0

    ev = _events(z)
    E = len(ev)
    T = np.array([e[0] for e in ev], dtype=float)
    q_after = np.zeros((E, n))
    level = np.zeros(n, dtype=np.int64)
    informed = np.zeros(n, dtype=bool)
    order_on = np.zeros(n, dtype=bool)
    for e, (_, kind, lv) in enumerate(ev):
        if kind == "product":
            got = informed | (v < reach[max(lv, 1)]) if lv >= 1 else informed.copy()
            level = np.where(got, lv, level)
            informed |= got & (lv >= 1)
            if lv < 2:
                order_on &= ~got
        else:
            order_on |= v < p.cover[lv]
        q = np.maximum(q_info[level], np.where(order_on, p.q_order, 0.0))
        q_after[e] = np.maximum(_adjust(q, shift), q_shake)

    # Decision: shaking at t = 0, then the first receipt with q > u.
    decided_shake = u < q_shake
    above = q_after > u[None, :]
    any_above = above.any(axis=0)
    first = np.argmax(above, axis=0) if E else np.zeros(n, dtype=np.int64)
    t_first = T[first] + delta if E else np.full(n, np.nan)
    t_decide = np.where(decided_shake, 0.0, np.where(any_above, t_first, np.nan))
    decided = decided_shake | any_above

    t_dep_try = t_decide + dep_delay
    idx = np.searchsorted(T, np.nan_to_num(t_dep_try - delta, nan=-np.inf), side="right") - 1
    q_dep = np.where(idx >= 0, q_after[np.maximum(idx, 0), np.arange(n)], q_shake) if E else np.full(n, q_shake)
    evac = decided & (q_dep > u)
    stood_down = decided & ~evac
    t_depart = np.where(evac, t_dep_try, np.nan)

    p_car = expit(p.mode_a + p.mode_b * lnd)
    car = um < p_car
    d_km = np.exp(lnd)
    walk_min = 60.0 * d_km / p.v_walk_kmh
    car_free_min = 60.0 * d_km / p.v_car_kmh

    # Fluid point queues, one per link, on a 1-minute grid. Work per vehicle: T_j * J / n minutes.
    link_delay = np.full(n, np.nan)
    qvh = 0.0
    if evac.any():
        h = _link_factors(p.sigma_link, p.n_links)
        work = p.t_clear_min * h * p.load_mult.get(z.region, 1.0) * p.n_links / n
        b = np.floor(t_depart[evac]).astype(np.int64)
        b0 = int(b.min())
        nb = int(b.max()) - b0 + 1
        load = np.zeros((p.n_links, nb))
        np.add.at(load, (link[evac], b - b0), p_car[evac])
        arrivals = load * work[:, None]
        W = np.zeros(p.n_links)
        W_mid = np.zeros((p.n_links, nb))
        for t in range(nb):
            a = arrivals[:, t]
            W_mid[:, t] = np.maximum(0.0, W + 0.5 * (a - 1.0))
            W = np.maximum(0.0, W + a - 1.0)
        link_delay[evac] = W_mid[link[evac], b - b0]
        # Expected vehicle-hours in queue: (people per simulated person / occupancy) is left to the caller; here per
        # simulated person, so multiply by the zone's persons-per-sample.
        qvh = float((p_car[evac] * link_delay[evac]).sum() / 60.0)

    travel = np.where(car, car_free_min + np.nan_to_num(link_delay), walk_min)
    t_arrive = np.where(evac, t_depart + travel, np.nan)

    # Return: earlier of dwell and (first receipt after arrival with q <= u) + lag.
    t_ret_dwell = t_arrive + dwell
    recv = T[:, None] + delta[None, :]
    stand = (recv > t_arrive[None, :]) & (q_after <= u[None, :])
    has_stand = stand.any(axis=0)
    t_stand = (np.where(has_stand, recv[np.argmax(stand, axis=0), np.arange(n)] + ret_lag, np.inf) if E
               else np.full(n, np.inf))
    t_return = np.where(evac, np.minimum(t_ret_dwell, t_stand), np.nan)

    return {"evac": evac, "t_decide": t_decide, "t_depart": t_depart, "p_car": p_car, "car": car & evac,
            "walk_min": walk_min, "car_free_min": car_free_min, "link_delay_min": link_delay, "t_arrive": t_arrive,
            "t_return": t_return, "stood_down": stood_down, "qvh": qvh}


def simulate(zones: list[Zone], params: Params, n_per_zone: int = 20000, seed: int = 0) -> SimResult:
    """Simulate every zone with its own child seed (SeedSequence([seed, zone index]))."""
    parts = []
    for i, z in enumerate(zones):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), i])))
        parts.append(_simulate_zone(z, params, n_per_zone, rng))
    cat = {k: np.concatenate([d[k] for d in parts]) for k in parts[0] if k != "qvh"}
    w = np.array([z.weight for z in zones], dtype=float)
    zi = np.repeat(np.arange(len(zones)), n_per_zone)
    return SimResult(zone_names=[z.name for z in zones], zone_weights=w, zone=zi, weight=w[zi] / n_per_zone,
                     evac=cat["evac"], t_decide=cat["t_decide"], t_depart=cat["t_depart"], p_car=cat["p_car"],
                     car=cat["car"], walk_min=cat["walk_min"], car_free_min=cat["car_free_min"],
                     link_delay_min=cat["link_delay_min"], t_arrive=cat["t_arrive"], t_return=cat["t_return"],
                     stood_down=cat["stood_down"], queue_vehicle_hours=np.array([d["qvh"] for d in parts]))


# ---------------------------------------------------------------- measurement model and survey statistics


def true_edge(b: float, inclusive: bool, measurement: str = "heaping") -> float:
    """The true-duration edge behind a reported upper bound b (minutes). Heaping: answers are rounded to the nearest
    5 minutes, so 'at most b' means true < b + 2.5 and 'under b' means true < b - 2.5 (b a multiple of 5). Face:
    rounding to the minute, b + 0.5 and b - 0.5."""
    if measurement not in MEASUREMENTS:
        raise ValueError(f"measurement must be one of {MEASUREMENTS}")
    half = 2.5 if measurement == "heaping" else 0.5
    return b + half if inclusive else b - half


def p_report_below(true_min: np.ndarray, edge: float, s_report: float) -> np.ndarray:
    """P(reported duration falls below the edge) with logistic reporting noise of scale s_report."""
    if not np.isfinite(edge):
        return np.ones_like(true_min, dtype=float)
    if s_report <= 0:
        return (true_min < edge).astype(float)
    return expit((edge - true_min) / s_report)


def person_report_probs(res: SimResult, params: Params, edges: list[float]) -> dict:
    """Per evacuee: car probability, congestion-report probability and P(travel below each true edge), averaged over
    mode. Returns arrays over evacuees plus their weights."""
    m = res.evac
    pc = res.p_car[m]
    W = res.link_delay_min[m]
    p_cong_link = expit((W - params.w0_min) / params.s_w_min) if params.s_w_min > 0 else (W > params.w0_min) * 1.0
    p_cong = pc * p_cong_link + (1 - pc) * params.v_seen_walk * p_cong_link
    below = []
    for e in edges:
        pw = p_report_below(res.walk_min[m], e, params.s_report_min)
        pk = p_report_below(res.car_free_min[m] + W, e, params.s_report_min)
        below.append(pc * pk + (1 - pc) * pw)
    return {"w": res.weight[m], "p_car": pc, "p_cong": p_cong, "p_cong_car": p_cong_link, "below": below,
            "zone": res.zone[m]}


def survey_stats(res: SimResult, params: Params, measurement: str = "heaping") -> dict:
    """The four held-out statistics, as fractions: S1 evacuated (of all in-zone persons), S2 car share of evacuees,
    S3 travel under 15 minutes (of evacuees; non-recall assumed at random), S4 congestion reported (of evacuees).
    Also per-zone S1 and the congestion share among car users."""
    pr = person_report_probs(res, params, [true_edge(15, False, measurement)])
    w = pr["w"]
    we = w.sum()
    s1 = float((res.weight * res.evac).sum() / res.weight.sum())
    out = {"S1_evacuated": s1,
           "S2_car_share_of_evacuees": float((w * pr["p_car"]).sum() / we) if we > 0 else float("nan"),
           "S3_under_15_min": float((w * pr["below"][0]).sum() / we) if we > 0 else float("nan"),
           "S4_congestion_of_evacuees": float((w * pr["p_cong"]).sum() / we) if we > 0 else float("nan"),
           "congestion_of_car_users": float((w * pr["p_car"] * pr["p_cong_car"]).sum() / (w * pr["p_car"]).sum())
           if we > 0 else float("nan"),
           "evacuated_by_zone": {}}
    for i, name in enumerate(res.zone_names):
        sel = res.zone == i
        out["evacuated_by_zone"][name] = float(res.evac[sel].mean())
    return out


def heldout_stats(params: Params | None = None, scenario: str | Path = HELDOUT_SCENARIO, n_per_zone: int = 50000,
                  seed: int = 20251127, measurement: str = "heaping", overrides: dict | None = None) -> dict:
    """The held-out statistics for a Kamchatka-2025-like warning: the scenario's zones (event facts and design weights
    only), the calibrated parameters (or `params`), and the measurement model. `overrides` replaces zone fields
    (e.g. {"order_lag_min": 71.0}) for sensitivity runs. Reads no survey outcome."""
    p = params if params is not None else load_params()
    zones = load_scenario(scenario)
    if overrides:
        zones = [replace(z, **overrides) for z in zones]
    res = simulate(zones, p, n_per_zone=n_per_zone, seed=seed)
    st = survey_stats(res, p, measurement)
    st["scenario"] = Path(scenario).name
    st["n_per_zone"] = n_per_zone
    st["seed"] = seed
    st["measurement"] = measurement
    return st


# ---------------------------------------------------------------- behaviour -> cost (prototype of PLAN "Cost")


def zone_states(res: SimResult, zone_index: int, t_grid: np.ndarray) -> dict:
    """Fractions of the zone's in-zone population at each minute: `home` (not left, or returned), `en_route`, `safe`."""
    sel = res.zone == zone_index
    dep = res.t_depart[sel]
    arr = res.t_arrive[sel]
    ret = res.t_return[sel]
    t = np.asarray(t_grid, dtype=float)[:, None]
    left = np.nan_to_num(dep, nan=np.inf)[None, :] <= t
    arrived = np.nan_to_num(arr, nan=np.inf)[None, :] <= t
    back = np.nan_to_num(ret, nan=np.inf)[None, :] <= t
    en_route = (left & ~arrived).mean(axis=1)
    safe = (arrived & ~back).mean(axis=1)
    return {"home": 1.0 - en_route - safe, "en_route": en_route, "safe": safe}


def cost_terms(res: SimResult, zone_index: int, eta_min: float, population: float,
               de_per_evacuee_hour: float = 2.77e-6, occupancy: float = 1.5) -> dict:
    """Behaviour-driven inputs of the V3 cost for one zone: the fraction of the in-zone population not yet safe at the
    first-wave time (home or en route; multiplies the flow-depth lethality in V3), evacuee-hours away from home over
    the episode, their cost in deaths-equivalent at decision D2's 2.77e-6 de per evacuee-hour, and expected vehicle
    hours of queueing (population scaled; `occupancy` persons per car)."""
    st = zone_states(res, zone_index, np.array([eta_min]))
    sel = res.zone == zone_index
    n = int(sel.sum())
    dep = res.t_depart[sel]
    ret = res.t_return[sel]
    away_h = np.nansum(np.where(np.isfinite(ret), ret - dep, 0.0)) / 60.0 / n * population
    return {"exposed_at_eta": float(st["home"][0] + st["en_route"][0]), "en_route_at_eta": float(st["en_route"][0]),
            "evacuee_hours": float(away_h), "evacuation_de": float(away_h * de_per_evacuee_hour),
            "queue_vehicle_hours": float(res.queue_vehicle_hours[zone_index] / n * population / occupancy)}
