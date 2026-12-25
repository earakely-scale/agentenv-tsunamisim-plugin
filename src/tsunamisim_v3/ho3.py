"""Held-out protocol HO-3 (docs/v3/ho3.md, DRAFT): the model side only.

HO-3 may be a future event (option A), so its predictions are fixed as a function of the scenario: the rules below
turn the event's public facts (JMA products by forecast region, felt shaking, local time, the surveyed prefectures)
into model zones, and the frozen parameters give S1 to S4 before the survey is read. `--design` writes the prediction
grid for typical scenarios (data/v3/ho3_design.json). Nothing here reads a survey; there is no run function until the
maintainer chooses the survey and freezes the protocol.

    python -m tsunamisim_v3.ho3 --design
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.special import logit

from .behaviour import DATA_DIR, PARAMS_V3B1_PATH, Params, Zone, load_params, person_report_probs, simulate, true_edge

DESIGN_PATH = DATA_DIR / "ho3_design.json"
EXPOSURE = DATA_DIR / "exposure_v3e1.json"
ZONES_V1 = DATA_DIR.parent / "v1" / "zones.json"
CENSUS_T18 = DATA_DIR / "sources" / "m2" / "census2020_t18.xlsx"
PRIMARY = {"n_per_zone": 50000, "seed": 20270101, "measurement": "heaping"}
BARS_PTS = {"S1_evacuated": 7.0, "S2_car_share_of_evacuees": 10.0, "S3_short_trip": 10.0,
            "S4_congestion_of_evacuees": 10.0}
ORDER_LAG_MIN = 10.0  # [A] as v3b-1 (decision B10), unless the municipalities' order times are published
SHAKING_MIN_INTENSITY = 4  # felt shaking: JMA intensity 4 or more in the surveyed municipalities [A]
NE_PREFS = ("01", "02", "03", "04")  # zone group NE (candidate C5 only)
SANRIKU_PREFS = ("01", "02", "03")
REGION_ZONE = {"JP-HOKKAIDO-E": "JP-HOKKAIDO-E", "JP-SANRIKU": "JP-SANRIKU", "JP-BOSO": "JP-BOSO", "JP-KII": "JP-KII"}
W_STD_DEFAULT = 0.318486  # Sanriku's zone mix [A] where no V1 zone applies

# Typical timelines (minutes after origin; level 1 advisory, 2 warning, 3 major warning, 0 cleared)
TIMELINES = {
    "near-field warning (warning at 3 min)": ((3.0, 2), (180.0, 1), (600.0, 0)),
    "near-field advisory then warning (Aomori 2025-like)": ((2.0, 1), (8.0, 2), (210.0, 1), (425.0, 0)),
    "far-field advisory then warning after an hour (Kamchatka 2025-like)": ((12.0, 1), (75.0, 2), (740.0, 1),
                                                                             (1925.0, 0)),
    "near-field major warning": ((3.0, 3), (120.0, 2), (360.0, 1), (900.0, 0)),
}


def _zone_facts(region: str) -> dict:
    """w_std from the V1 zone's E2 / E3 and covariates from exposure v3e-1 for a V1 zone region; the reference
    (sanriku2026) otherwise."""
    if region == "sanriku2026":
        return {"w_std": W_STD_DEFAULT, "car_shift": 0.0, "dist_shift": 0.0, "t_clear_factor": 1.0}
    zones = json.loads(ZONES_V1.read_text())
    zz = zones["zones"] if isinstance(zones, dict) else zones
    z = next(x for x in zz if x["zone_id"] == REGION_ZONE[region])
    cov = json.loads(EXPOSURE.read_text())["covariates"][region]
    return {"w_std": round(z["E2"] / z["E3"], 6), **{k: float(cov[k]) for k in ("car_shift", "dist_shift",
                                                                                   "t_clear_factor")}}


def prefecture_car_shift(pref: str, census_t18: Path = CENSUS_T18) -> float:
    """[A] For a prefecture outside exposure v3e-1's regions: logit of its census car-commuting share minus the logit
    of the mean of Sanriku's three prefectures' shares (as the seen Kamchatka scenario)."""
    from .exposure import census_car_share

    cs = census_car_share(census_t18)
    ref = sum(cs[p + "000"] for p in SANRIKU_PREFS) / len(SANRIKU_PREFS)
    return float(logit(cs[pref + "000"]) - logit(ref))


def zone_from_spec(spec: dict) -> Zone:
    """One model zone from an event spec: {"name", "weight", "products": [[min, level], ...], "max_intensity" (JMA, in
    the surveyed municipalities), "region" (a V1 zone id or "sanriku2026") or "pref" (two-digit code),
    optional "order_times": [[min, level], ...]}. Rules fixed in docs/v3/ho3.md."""
    if "region" in spec:
        facts = _zone_facts(spec["region"])
        pref_group = "NE" if spec["region"] in ("JP-HOKKAIDO-E", "JP-SANRIKU", "sanriku2026") else "other"
    else:
        facts = {"w_std": W_STD_DEFAULT, "car_shift": round(prefecture_car_shift(spec["pref"]), 4),
                 "dist_shift": 0.0, "t_clear_factor": 1.0}
        pref_group = "NE" if spec["pref"] in NE_PREFS else "other"
    ot = spec.get("order_times")
    return Zone(name=spec["name"], weight=float(spec.get("weight", 1.0)),
                products=tuple((float(t), int(lv)) for t, lv in spec["products"]), order_lag_min=ORDER_LAG_MIN,
                shaking=int(spec.get("max_intensity", 0)) >= SHAKING_MIN_INTENSITY, region="JP",
                order_times=None if ot is None else tuple((float(t), int(lv)) for t, lv in ot), group=pref_group,
                **facts)


def model_stats(zones: list[Zone], params: Params, n_per_zone: int = PRIMARY["n_per_zone"],
                seed: int = PRIMARY["seed"], s3_bin_max_min: float = 10, s3_inclusive: bool = True,
                s4_of: str = "all") -> dict:
    """S1 to S4 as fractions: S1 of in-zone respondents; S2 car, S3 reported trip within the survey's first bin (true
    edge under heaping), S4 congestion of all evacuees (or of car users, s4_of="car"), each of evacuees."""
    res = simulate(zones, params, n_per_zone=n_per_zone, seed=seed)
    edge = true_edge(s3_bin_max_min, s3_inclusive, PRIMARY["measurement"])
    pr = person_report_probs(res, params, [edge])
    w = pr["w"]
    we = float(w.sum())
    car = float((w * pr["p_car"]).sum() / we)
    s4 = (float((w * pr["p_car"] * pr["p_cong_car"]).sum() / (w * pr["p_car"]).sum()) if s4_of == "car"
          else float((w * pr["p_cong"]).sum() / we))
    return {"S1_evacuated": float((res.weight * res.evac).sum() / res.weight.sum()),
            "S2_car_share_of_evacuees": car, "S3_short_trip": float((w * pr["below"][0]).sum() / we),
            "S4_congestion_of_evacuees": s4, "s3_true_edge_min": edge}


# Grid prefectures: the tuning prefectures plus Pacific, Sea of Japan and Kyushu coasts (codes as the census)
DESIGN_PREFS = {"01": "Hokkaido", "02": "Aomori", "03": "Iwate", "04": "Miyagi", "07": "Fukushima", "14": "Kanagawa",
                "15": "Niigata", "16": "Toyama", "22": "Shizuoka", "24": "Mie", "30": "Wakayama", "39": "Kochi",
                "45": "Miyazaki", "47": "Okinawa"}


def design(params_path: Path = PARAMS_V3B1_PATH, n_per_zone: int = 30000) -> dict:
    """Prediction grid: timeline x prefecture under the primary rule (HO-1 and HO-2's: Sanriku's zone mix, census car
    shift by prefecture, distance and road at the reference), and timeline x V1 zone with exposure v3e-1's
    covariates as a sensitivity. Felt shaking and time of day have no term in v3b-1: the same numbers either way
    (checked on every row)."""
    p = load_params(params_path)
    rows = []
    specs = [("primary", {"pref": k, "name": v}) for k, v in DESIGN_PREFS.items()]
    specs += [("sensitivity: V1 zone covariates", {"region": r, "name": r})
              for r in ("JP-HOKKAIDO-E", "JP-SANRIKU", "JP-BOSO", "JP-KII")]
    for tl_name, products in TIMELINES.items():
        for rule, base in specs:
            st = {}
            for intensity in (5, 0):
                z = zone_from_spec({**base, "products": products, "max_intensity": intensity})
                st[intensity] = model_stats([z], p, n_per_zone=n_per_zone, seed=PRIMARY["seed"])
            if any(abs(st[5][k] - st[0][k]) > 1e-12 for k in st[0]):
                raise AssertionError("felt shaking changed a prediction: the model has a shaking term")
            rows.append({"timeline": tl_name, "rule": rule, "zone": base["name"],
                         **{k: round(100 * v, 1) for k, v in st[0].items() if k != "s3_true_edge_min"},
                         "w_std": z.w_std, "car_shift": z.car_shift, "dist_shift": z.dist_shift,
                         "t_clear_factor": z.t_clear_factor, "group": z.group})
    return {"params": str(params_path.relative_to(DATA_DIR.parents[1])), "n_per_zone": n_per_zone,
            "seed": PRIMARY["seed"], "measurement": PRIMARY["measurement"],
            "s3": "reported trip of 10 minutes or less (true edge 12.5 minutes)", "s4": "congestion of all evacuees",
            "timelines": {k: [list(x) for x in v] for k, v in TIMELINES.items()},
            "status": "DRAFT, not frozen (docs/v3/ho3.md)", "rows": rows}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--design", action="store_true")
    ap.add_argument("--params", type=Path, default=PARAMS_V3B1_PATH)
    a = ap.parse_args(argv)
    if not a.design:
        ap.error("only --design exists until the survey is chosen and the protocol frozen")
    d = design(a.params)
    DESIGN_PATH.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    for r in d["rows"]:
        print(f"{r['timeline'][:40]:40s} {r['zone']:14s} {r['rule'][:11]:11s} "
              f"S1 {r['S1_evacuated']:5.1f} S2 {r['S2_car_share_of_evacuees']:5.1f} S3 {r['S3_short_trip']:5.1f} "
              f"S4 {r['S4_congestion_of_evacuees']:5.1f}")


if __name__ == "__main__":
    main()

