"""Decision D2: derive the cost weights from measured costs in person units (deaths-equivalent, de), write them into
data/v1/zones.json, and re-score saved episode logs (indicative). Adopted on 2026-12-17 (docs/weights-d2.md, section
"Decisions"); the scorer reads only zones.json, never this script.

  .venv/bin/python scripts/derive_weights.py              # print the derivation
  .venv/bin/python scripts/derive_weights.py --write-zones   # write each zone's E1, E2, E3, M_de, A_de_per_hour into
                                                          # data/v1/zones.json and update its manifest row
  .venv/bin/python scripts/derive_weights.py --rescore    # also re-score runs/{refs,terra,claude}-v1 (truth and zones
                                                          # read from git commit 44a3fb9, not from the working tree)
  .venv/bin/python scripts/derive_weights.py --rescore --write   # also write hub/weights/d2_proposal.json

To change the weights, edit one entry of INPUTS (or one row of ZONES), run again with --write-zones, and bump
scoring.SCORING_VERSION. Every input carries a central value, a low-high range, a unit, a tag (M measured, D derived,
A assumed) and a source. The derivation and its citations are in docs/weights-d2.md.

Research quantities, per zone z and threshold k (k = 1 advisory on H2 >= 0.3 m, 2 warning on Z >= 1 m, 3 major
warning on Z >= 3 m), each an increment over level k - 1:
    A_zk  de per zone-hour of a needless level >= k      = A_k (per person-hour) x its exposure
    M_zk  de of a full miss of threshold k, per event    = M_k (per person)      x its exposure
The adopted scorer (src/tsunamisim_core/scoring.py, SCORING_VERSION v1c-1) charges M_zk per unit of the normalised miss
density (a share beta before arrival through F, 1 - beta spread over the scored minutes of [T_z, T_end(k)], so a zone
never warned pays exactly M_zk) and A_zk per needless zone-hour, with M_zk and A_zk read from zones.json (`M_de`,
`A_de_per_hour`). The draft also mapped the same costs onto the V1 placeholder scorer (P_z w_k (1 - a_k) per unit of
the old miss density, which sums to 1 over the hour before arrival and then adds 1 per hour from T_z to T_end(k), and
P_z w_k a_k per needless zone-hour). Two forms of the proposal, kept for the record:
  "normalised" (adopted): P_z w_k = A_zk + M_zk and a_k = A_zk / (A_zk + M_zk).
  "current" (drop-in constants for the V1 scorer): P_z w_k (1 - a_k) = M_zk / (1 + hbar_k), so that a zone never
      warned pays M_zk on average; then a_k = A_zk / (A_zk + M_zk / (1 + hbar_k)).
The V1 scorer had one P_z per zone and one a_k per threshold, so P_z there is the standard-zone exposure E2 and the
other thresholds use median exposure ratios; the "per-threshold" variants keep each threshold on its own exposure (the
adopted form).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import scoring as S
from tsunamisim_core.data import iso_to_epoch
from tsunamisim_core.logs import products_from_log
from tsunamisim_core.products import level_matrix

TRUTH_COMMIT = "44a3fb9"
RUNS = ("refs-v1", "terra-v1", "claude-v1")
OUT_JSON = ROOT / "hub" / "weights" / "d2_proposal.json"
ZONES_JSON = ROOT / "data" / "v1" / "zones.json"
ZONES_MANIFEST = ROOT / "data" / "v1" / "manifest.d" / "sealevel.json"
ZONE_COST_FIELDS = ("E1", "E2", "E3", "M_de", "A_de_per_hour")
MC_N, MC_SEED = 20000, 20261217
Z90 = 1.6449  # lo and hi are read as the 5th and 95th percentiles of a split lognormal around the central value


def I(v, lo, hi, unit, tag, src, mc=True):
    return {"v": v, "lo": lo, "hi": hi, "unit": unit, "tag": tag, "src": src, "mc": mc}


# ============================================================================ INPUTS (edit here)
# Memo A = false-alarm costs, memo B = miss harm, memo C = exposure (research memos of 2026-12-17; full citations in
# docs/weights-d2.md, short ones here).
INPUTS = {
    # ---- units
    "vsl_usd": I(14.2e6, 6.3e6, 20.7e6, "2025 US$ per statistical life", "A",
                 "US DOT VSL guidance, base year 2025 ($14.2M); lo/hi = HHS 2025 low/high (ASPE Standard RIA Values "
                 "2025, Table 1 p.2). One value for every zone (D2). Held fixed in the Monte Carlo.", mc=False),
    # ---- false alarm, warning and major warning (memo A)
    "vot_usd_per_h": I(34.55, 20.3, 85.6, "2025 US$ per evacuee-hour", "D",
                       "central = mean of HHS 2025 unpaid time $19.75/h and fully loaded wage 2 x $23.79/h (p.4), "
                       "x1.03 to 2025$; lo = unpaid only; hi = Wood et al. 2017 business disruption $122M / "
                       "(159,271 employees x 12 work-hours) x1.34 (memo A 3.1)"),
    "harm_de_per_evacuee_h": I(3.4e-7, 1.3e-7, 1.6e-6, "de per evacuee-hour", "D",
                               "Japan 2025: 1 death + 1 serious + 18 minor injuries + 12 heatstroke = 1.28 de over "
                               "0.47M evacuees (FDMA 12th report 2(1); FDMA White Paper R7) = 2.7e-6 per evacuee, "
                               "spread over 8 h (memo A 3.2, 4)"),
    "shadow_warning": I(2.0, 1.0, 5.0, "evacuation-cost multiplier", "A",
                        "people moving from outside the zone: Honolulu 2025 AAR Finding 8 p.11 (92% of Oahu vehicle "
                        "trips unnecessary); Hawaii top-down/bottom-up cost ratio 2.2 (memo A 3.1)"),
    "shadow_major": I(1.5, 1.0, 2.0, "evacuation-cost multiplier", "A", "memo A 3.4: more of the trips are needed"),
    # ---- false alarm, advisory (memo A)
    "beach_loss_usd_per_user_h": I(14.5, 7.5, 89.5, "2025 US$ per displaced beach/harbour user-hour", "D",
                                   "Parsons et al. (Univ. Delaware WP 08-10; MRE 24(3) 2009): $28/trip (2001$) over "
                                   "3.5 h; lo $20 (2008$) over 4 h; hi $180 per displaced trip (2008$) over 3 h "
                                   "(memo A 3.3)"),
    # ---- miss harm per exposed person, per event (memo B)
    "c1": I(0.70, 0.50, 0.90, "share of beach/harbour users an advisory clears", "A", "memo B 3; no measurement"),
    "D1": I(3.2e-6, 1.0e-6, 1.0e-5, "deaths per unprotected beach/harbour user per event", "D",
            "Peru 2022: 2 deaths (INDECI via Padilla et al. 2024, NHESS 24:3095, p.3096) / 2e5-2e6 beach users "
            "(assumed); n = 1 (memo B 2)"),
    "I1": I(1.5, 1.2, 3.0, "de per death (injuries added)", "A", "memo B 4"),
    "c2": I(0.35, 0.25, 0.60, "share of the footprint population a warning moves", "A",
            "CAO 2010 survey 37.5%; Miyagi 2025 25.5%; CAO 2026 Iwate 26-40% (memo B 3)"),
    "D2": I(4.0e-3, 1.0e-3, 1.5e-2, "deaths per unprotected person in a 1-3 m footprint", "D",
            "Koshimura et al. 2009 Table 3; Suppasri et al. 2016 Table 4 (memo B 1)"),
    "I2": I(1.3, 1.2, 1.5, "de per death", "A", "Hilo 1960: 282 seriously injured / 61 deaths (USGS Circ. 1187)"),
    "w3_person": I(0.014, 0.003, 0.096, "de avoided per person in a >= 3 m footprint by a major warning", "D",
                   "memo B 5: 1.2 x [0.7 x 0.4 x 0.03 + 0.3 x 0.1 x 0.10]"),
    # ---- bridge from evacuation-zone population to the population a wave actually floods (memo B 5)
    "N2_median_zone": I(1000.0, 100.0, 10000.0, "people in the flooded footprint of a 1-3 m wave, median zone", "A",
                        "memo B 5 (N2 = 1e2-1e4, central 1e3); phi2 = N2 / median standard-zone exposure"),
    "N3_median_zone": I(3600.0, 1000.0, 30000.0, "people in the flooded footprint of a >= 3 m wave, median zone",
                        "D", "memo B 5: per-zone w3 ~ 50 de after its Hilo 1946 check / 0.014 de per person; lo near "
                        "the Japan 1960 check, hi capped at about 0.55 of the median max-class exposure"),
    # ---- presence (memo A 3.6, memo C 4c-4e)
    "tau_adv": I(0.525, 0.525, 0.525, "24-h mean of the advisory exposure / daytime value", "A",
                 "memo A 3.6: 1.0 by day (07-19 h), 0.05 at night", mc=False),
    "tau_res": I(1.1, 1.1, 1.1, "24-h mean of people present / residents (+ visitors)", "A",
                 "memo C 4d: day 1.2 x night", mc=False),
    "visitor_extreme_ratio": I(1.26, 1.26, 1.26, "hotel visitors in extreme zone / standard zone", "M",
                               "Oahu, Wood et al. 2018 IJDRR 28:271 (abstract); applied to every Hawaii zone (A)",
                               mc=False),
    # ---- the scorer's post-arrival term
    "hbar_h": I((5.65, 6.17, 2.77), None, None, "mean hours from T_z to T_end(k), per threshold", "M",
                "truth.json at 44a3fb9, dev split: n = 38, 10, 1 zone-events (recomputed by --rescore)", mc=False),
    "beta": I(0.5, 0.3, 0.8, "share of a full miss only a product issued before arrival can avoid", "A",
              "memo B 0.2 (Hilo 1960 largest wave about 1 h after the first; California 2010 largest surge 5 h after "
              "onset; Crescent City 2011 flooding about 20 h after onset). Normalised form only.", mc=False),
}
# Zones evacuated whole for any warning (single-zone jurisdictions). Central proposal: none (tiered everywhere).
SINGLE_ZONE_PREFIXES: tuple[str, ...] = ()
PLACEHOLDER = {"W": [1.0, 1.0, 1.0], "ALPHA": [0.05, 0.005, 0.001]}

# Memo C, section 5 (residents; the 100-km extent rule). Columns: zone, P_inund (max-class) central, lo, hi,
# P_inund type, P_warn (standard zone), P_warn type, P_adv daytime central, lo, hi, Hawaii visitors in the standard
# zone, confidence. Ranges: "x/1.5" rows use central / 1.5 .. central x 1.5, "x/2" rows / 2 .. x 2.
ZONES = [
    ("HI-HILO", 8534, 8534, 8715, "O", 2026, "O-D", 2100, 1200, 5300, 4400, "High"),
    ("HI-KAWAIHAE", 3700, 556, 7400, "M+O-lb", 581, "O-D", 2700, 1500, 7000, 11800, "Low"),
    ("HI-KAHULUI", 38003, 38003, 38003, "O", 14239, "O", 6100, 3500, 16000, 22900, "High"),
    ("HI-HONOLULU", 200000, 181985, 209176, "O", 65000, "O-D", 35000, 20000, 90000, 49100, "High"),
    ("HI-NAWILIWILI", 12020, 12020, 12020, "O", 2583, "O", 3200, 1900, 8300, 12500, "High"),
    ("AS-PAGOPAGO", 10440, 10440, 10955, "O", 6298, "O", 1500, 880, 4000, 0, "High"),
    ("GU-APRA", 10000, 1826, 10000, "M+O-scen", 3500, "D", 5700, 3200, 15000, 0, "Low"),
    ("JP-HOKKAIDO-E", 58000, 58000 / 1.5, 58000 * 1.5, "M", 19000, "D", 4100, 2400, 11000, 0, "Low"),
    ("JP-SANRIKU", 313985, 305000, 350000, "Meas", 100000, "D", 20000, 11000, 51000, 0, "Medium"),
    ("JP-BOSO", 1200000, 1200000 / 1.5, 1200000 * 1.5, "M", 380000, "D", 140000, 80000, 360000, 0, "Low"),
    ("JP-KII", 310000, 310000 / 1.5, 310000 * 1.5, "M", 100000, "D", 19000, 11000, 49000, 0, "Low"),
    ("RU-KAMCHATKA", 20000, 20000 / 1.5, 20000 * 1.5, "M", 6700, "D", 6900, 3900, 18000, 0, "Low"),
    ("RU-KURILS", 2200, 2200 / 2, 2200 * 2, "M", 740, "D", 230, 130, 590, 0, "Very low"),
    ("PH-MINDANAO", 1200000, 1200000 / 1.5, 1200000 * 1.5, "M", 400000, "D", 95000, 54000, 240000, 0, "Low"),
    ("ID-SULAWESI-N", 260000, 260000 / 1.5, 260000 * 1.5, "M", 86000, "D", 31000, 18000, 80000, 0, "Low"),
    ("PG-MANUS", 34000, 34000 / 1.5, 34000 * 1.5, "M", 11000, "D", 1800, 1000, 4700, 0, "Low"),
    ("SB-HONIARA", 69000, 69000 / 1.5, 69000 * 1.5, "M", 23000, "D", 8100, 4600, 21000, 0, "Low"),
    ("VU-EFATE", 29000, 29000 / 1.5, 29000 * 1.5, "M", 9700, "D", 3500, 2000, 9100, 0, "Low"),
    ("NC-LOYALTY", 2000, 2000 / 2, 2000 * 2, "M", 650, "D", 250, 140, 630, 0, "Very low"),
    ("FJ-SUVA", 110000, 110000 / 1.5, 110000 * 1.5, "M", 35000, "D", 12000, 6700, 30000, 0, "Low"),
    ("TO-TONGATAPU", 49000, 49000 / 1.5, 49000 * 1.5, "M", 16000, "D", 2900, 1700, 7500, 0, "Low"),
    ("WS-APIA", 49000, 49000 / 1.5, 49000 * 1.5, "M", 16000, "D", 6900, 3900, 18000, 0, "Low"),
    ("CK-RAROTONGA", 5300, 5300 / 2, 5300 * 2, "M", 1700, "D", 350, 200, 900, 0, "Very low"),
    ("PF-TAHITI", 55000, 55000 / 1.5, 55000 * 1.5, "M", 18000, "D", 7800, 4500, 20000, 0, "Low"),
    ("PF-MARQUESAS", 420, 420 / 2, 420 * 2, "M", 140, "D", 170, 98, 440, 0, "Very low"),
    ("NZ-EAST", 30000, 15000, 45000, "O", 9900, "D", 1700, 950, 4300, 0, "Medium"),
    ("NZ-KERMADEC", 0, 0, 0, "P", 0, "-", 0, 0, 0, 0, "Placeholder"),
    ("CL-IQUIQUE", 59314, 49000, 74000, "O", 20000, "D", 11000, 6100, 27000, 0, "Med-High"),
    ("CL-ANTOFAGASTA", 25000, 25000 / 1.5, 25000 * 1.5, "M", 8100, "D", 14000, 7800, 35000, 0, "Low"),
    ("CL-COQUIMBO", 47000, 24169, 47000 * 1.5, "M+O-lb", 16000, "D", 15000, 8700, 39000, 0, "Low-Med"),
    ("CL-VALPARAISO", 42000, 36699, 42000 * 1.5, "M+O-lb", 14000, "D", 26000, 15000, 66000, 0, "Low-Med"),
    ("CL-TALCAHUANO", 140000, 66635, 140000 * 1.5, "M+O-lb", 47000, "D", 23000, 13000, 58000, 0, "Low-Med"),
    ("CL-RAPANUI", 330, 330 / 2, 330 * 2, "M", 110, "D", 230, 130, 580, 0, "Very low"),
    ("PE-CALLAO", 256406, 256406, 256406 * 1.5, "O", 85000, "D", 130000, 72000, 330000, 0, "Med-High"),
    ("EC-LIBERTAD", 190000, 190000 / 1.5, 190000 * 1.5, "M", 64000, "D", 17000, 9500, 43000, 0, "Low"),
    ("EC-GALAPAGOS", 14000, 14000 / 1.5, 14000 * 1.5, "M", 4700, "D", 1100, 610, 2800, 0, "Low"),
    ("CO-TUMACO", 150000, 150000 / 1.5, 150000 * 1.5, "M", 50000, "D", 5800, 3300, 15000, 0, "Low"),
    ("MX-GUERRERO", 32000, 32000 / 1.5, 32000 * 1.5, "M", 11000, "D", 9000, 5100, 23000, 0, "Low"),
    ("MX-MANZANILLO", 120000, 120000 / 1.5, 120000 * 1.5, "M", 39000, "D", 8000, 4600, 21000, 0, "Low"),
    ("SV-ACAJUTLA", 56000, 56000 / 1.5, 56000 * 1.5, "M", 18000, "D", 6100, 3500, 16000, 0, "Low"),
    ("CR-QUEPOS", 68000, 68000 / 1.5, 68000 * 1.5, "M", 23000, "D", 5700, 3300, 15000, 0, "Low"),
    ("MH-MAJURO", 25000, 20000, 25000, "M-atoll", 8400, "D", 880, 500, 2300, 0, "Medium"),
    ("KI-TARAWA", 91000, 66000, 91000, "M-atoll", 30000, "D", 3100, 1800, 8100, 0, "Medium"),
    ("KI-KIRITIMATI", 6800, 4600, 6800, "M-atoll", 2200, "D", 230, 130, 600, 0, "Medium"),
    ("FM-POHNPEI", 8800, 8800 / 1.5, 8800 * 1.5, "M", 2900, "D", 1400, 800, 3600, 0, "Low"),
    ("PW-MALAKAL", 7100, 7100 / 1.5, 7100 * 1.5, "M", 2300, "D", 610, 350, 1600, 0, "Low"),
]
ZCOLS = ("zone_id", "P_inund", "P_inund_lo", "P_inund_hi", "P_inund_type", "P_warn", "P_warn_type", "P_adv",
         "P_adv_lo", "P_adv_hi", "visitors_std", "confidence")
# ============================================================================ end of inputs


def central(inp: dict) -> dict:
    return {k: v["v"] for k, v in inp.items()}


def exposures(x: dict, zones=ZONES) -> dict:
    """People exposed per zone (24-h means): E1 advisory (beach/harbour/boats), E2 standard zone (residents +
    visitors), E3 max-class zone, E3x = E3 - E2 (people only a major warning moves)."""
    rows = [dict(zip(ZCOLS, r)) for r in zones]
    ids = [r["zone_id"] for r in rows]
    e1 = np.array([r["P_adv"] for r in rows], float) * x["tau_adv"]
    e2 = np.array([r["P_warn"] + r["visitors_std"] for r in rows], float) * x["tau_res"]
    e3 = np.array([r["P_inund"] + r["visitors_std"] * x["visitor_extreme_ratio"] for r in rows], float) * x["tau_res"]
    e3 = np.maximum(e3, e2)
    return {"ids": ids, "E1": e1, "E2": e2, "E3": e3, "E3x": e3 - e2, "rows": rows}


def per_person(x: dict, ex: dict) -> dict:
    """Per-person rates. A_k: de per exposed person per hour of a needless level k (increment over k - 1), on E1, E2,
    E3 - E2. M_k: de of a full miss of threshold k per exposed person, per event, on E1, E2, E3. mu_k = M_k / (1 +
    hbar_k), the current scorer's coefficient of m that makes a never-warned zone pay M_k on average."""
    pos = ex["E2"] > 0
    phi2 = min(x["N2_median_zone"] / float(np.median(ex["E2"][pos])), 1.0)
    phi3 = min(x["N3_median_zone"] / float(np.median(ex["E3"][pos])), 1.0)
    evac_h = x["vot_usd_per_h"] / x["vsl_usd"] + x["harm_de_per_evacuee_h"]
    A = np.array([x["beach_loss_usd_per_user_h"] / x["vsl_usd"], evac_h * x["shadow_warning"],
                  evac_h * x["shadow_major"]])
    m2_fp = min(x["c2"], 1.0) * x["D2"] * x["I2"]
    M = np.array([min(x["c1"], 1.0) * x["D1"] * x["I1"], m2_fp * phi2, x["w3_person"] * phi3])
    hb = np.array(x["hbar_h"], float)
    return {"A": A, "M": M, "mu": M / (1.0 + hb), "phi2": phi2, "phi3": phi3, "m2_footprint": m2_fp,
            "evac_de_per_h": evac_h}


def per_threshold_coeffs(pp: dict, ex: dict, miss: str = "M", single_zone=SINGLE_ZONE_PREFIXES):
    """Per zone-threshold coefficients [Z,3]: the miss coefficient (pp[miss] x exposure) and AF (de per zone-hour)."""
    e1, e2, e3, e3x = ex["E1"], ex["E2"], ex["E3"], ex["E3x"]
    single = np.array([any(z.startswith(p) for p in single_zone) for z in ex["ids"]])
    fa2 = np.where(single, e3, e2)      # single-zone jurisdictions empty the whole max-class zone for any warning
    fa3 = np.where(single, 0.0, e3x)
    m = pp[miss]
    MC = np.stack([m[0] * e1, m[1] * e2, m[2] * e3], axis=1)
    AF = np.stack([pp["A"][0] * e1, pp["A"][1] * fa2, pp["A"][2] * fa3], axis=1)
    return MC, AF


def scorer_constants(pp: dict, ex: dict, form: str) -> dict:
    """(P_z, w_k, a_k) with P_z = E2 and per-E2-person w_k, a_k from the median exposure ratios over zones with E2 > 0.
    form "normalised": miss coefficient M (needs the scorer change); "current": mu = M / (1 + hbar)."""
    pos = ex["E2"] > 0
    r1 = float(np.median(ex["E1"][pos] / ex["E2"][pos]))
    r3 = float(np.median(ex["E3"][pos] / ex["E2"][pos]))
    r3x = float(np.median(ex["E3x"][pos] / ex["E2"][pos]))
    miss = (pp["M"] if form == "normalised" else pp["mu"]) * np.array([r1, 1.0, r3])
    af = pp["A"] * np.array([r1, 1.0, r3x])
    w = miss + af
    return {"W_de_per_person": w, "ALPHA": af / w, "W_norm": w / w[1], "P": ex["E2"], "r1": r1, "r3": r3, "r3x": r3x}


def miss_equiv_hours(alpha, form: str, hbar=None) -> np.ndarray:
    """Zone-hours of needless level k that cost as much as one zone never warned of threshold k."""
    alpha = np.asarray(alpha, float)
    f = (1.0 - alpha) / alpha
    return f if form == "normalised" else f * (1.0 + np.asarray(hbar, float))


def _sample(inp: dict, rng: np.random.Generator, n: int) -> dict:
    out = {}
    for k, s in inp.items():
        v = s["v"]
        if not s["mc"] or s["lo"] is None:
            out[k] = v if isinstance(v, tuple) else np.full(n, v, float)
            continue
        z = rng.standard_normal(n)
        sl = np.log(v / s["lo"]) / Z90 if s["lo"] < v else 0.0
        sh = np.log(s["hi"] / v) / Z90 if s["hi"] > v else 0.0
        out[k] = v * np.exp(np.where(z < 0, z * sl, z * sh))
    return out


def monte_carlo(inp: dict, n: int = MC_N, seed: int = MC_SEED) -> dict:
    """Propagate the input ranges (exposures at central values; VSL, presence factors, hbar fixed). Percentiles of
    a_k, w_k / w_2 and the miss-equivalent hours in both forms, and of the factor by which the k = 2 ratio A / M moves
    against its central value (used for the FA-ratio sensitivity)."""
    rng = np.random.default_rng(seed)
    xs = _sample(inp, rng, n)
    ex = exposures(central(inp))
    pp0 = per_person(central(inp), ex)
    q0 = pp0["A"][1] / pp0["M"][1]
    out = {}
    for form in ("normalised", "current"):
        acc = {k: np.empty(n) for k in ("a1", "a2", "a3", "w1/w2", "w3/w2", "miss_h1", "miss_h2", "miss_h3")}
        for i in range(n):
            x = {k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in xs.items()}
            c = scorer_constants(per_person(x, ex), ex, form)
            a, w = c["ALPHA"], c["W_norm"]
            mh = miss_equiv_hours(a, form, x["hbar_h"])
            acc["a1"][i], acc["a2"][i], acc["a3"][i] = a
            acc["w1/w2"][i], acc["w3/w2"][i] = w[0], w[2]
            acc["miss_h1"][i], acc["miss_h2"][i], acc["miss_h3"][i] = mh
        out[form] = {k: _pct(v) for k, v in acc.items()}
    q = np.empty(n)
    for i in range(n):
        x = {k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in xs.items()}
        pp = per_person(x, ex)
        q[i] = (pp["A"][1] / pp["M"][1]) / q0
    out["A2/M2 factor"] = _pct(q)
    out["n"], out["seed"] = n, seed
    return out


def _pct(v: np.ndarray) -> dict:
    return {"p05": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}


def one_at_a_time(inp: dict, form: str = "normalised") -> dict:
    """Each input with a range at its lo and hi end, all others central: a_k and w3/w2 (exposures fixed)."""
    ex = exposures(central(inp))
    out = {}
    for k, s in inp.items():
        if s["lo"] is None or (s["lo"] == s["v"] == s["hi"]) or k == "beta":
            continue
        res = {}
        for end in ("lo", "hi"):
            x = central(inp) | {k: s[end]}
            c = scorer_constants(per_person(x, ex), ex, form)
            res[end] = {"ALPHA": _r(c["ALPHA"], 3), "w3/w2": float(f"{c['W_norm'][2]:.3g}"),
                        "w1/w2": float(f"{c['W_norm'][0]:.3g}")}
        out[k] = res
    return out


# ============================================================================ indicative re-scoring

def git_json(path: str, commit: str = TRUTH_COMMIT):
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{path}"], capture_output=True, check=True)
    return json.loads(r.stdout)


def placeholder_density(m_pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    """The V1 scorer's miss density: F(L) - F(L - 1) before arrival (sums to 1 with a full hour of lead), then 1/60 per
    scored minute of [T_z, T_end(k)]."""
    return m_pre + np.where(post, 1.0 / 60.0, 0.0)


def normalised_density(m_pre: np.ndarray, post: np.ndarray, beta: float) -> np.ndarray:
    """The adopted miss density (scoring._terms): beta x the pre-arrival density plus (1 - beta) spread evenly over the
    scored post-arrival minutes of the window, so a never-warned zone pays 1."""
    n_post = post.sum(axis=2, keepdims=True)
    return beta * m_pre + (1.0 - beta) * np.where(post, 1.0 / np.maximum(n_post, 1), 0.0)


def score_general(ta: dict, m: np.ndarray, ok: np.ndarray, levels: np.ndarray, MC: np.ndarray, AF: np.ndarray):
    """The scorer's sum with per zone-threshold coefficients: MC x miss density, AF / 60 per needless minute."""
    below = levels[:, None, :] < np.arange(1, 4)[None, :, None]
    sc = ta["scored"][:, :, None]
    miss = MC[:, :, None] * m * ta["reached"][:, :, None] * below * sc
    fa = (AF[:, :, None] / 60.0) * ((~ok) & (~below) & sc)
    return (float(miss.sum()), float(fa.sum()), miss.sum(axis=(0, 2)), fa.sum(axis=(0, 2)), fa.sum(axis=(1, 2)))


def hbar_from_truth(events: list[dict], truths: dict, split: str | None = "dev") -> list:
    out = []
    for k, key in enumerate(S.TEND_KEYS):
        hs = []
        for e in events:
            if split is not None and e["split"] != split:
                continue
            hz = iso_to_epoch(e["origin_utc"]) + 24 * 3600
            for z in truths[e["event_id"]]["zones"].values():
                y = (z.get("H2") if k == 0 else z.get("Z")) or 0.0
                if not z.get("observed") or y < S.THETA[k]:
                    continue
                te = iso_to_epoch(S._tend_key(z.get("T_end") or {}, key))
                te = hz if te is None else min(te, hz)
                if z.get("censored") and z.get("t_lost"):
                    te = min(te, iso_to_epoch(z["t_lost"]) + 3600)
                hs.append(max(te - iso_to_epoch(z["T_z"]), 0.0) / 3600)
        out.append({"n": len(hs), "mean_h": round(float(np.mean(hs)), 2) if hs else None})
    return out


def rescore(variants: dict, diag: str) -> dict:
    """Re-score every episode of RUNS under each variant {name: (MC [Z,3], AF [Z,3], beta or None)}; beta None uses
    the V1 scorer's miss density. Truth, zones and events come from git commit TRUTH_COMMIT. Checks: the placeholder
    variant against the C logged by the V1 scorer, and this script's sum with the coefficients shipped in
    data/v1/zones.json against scoring.score_levels."""
    zones = git_json("data/v1/zones.json")
    zone_ids = [z["zone_id"] for z in zones]
    if zone_ids != [r[0] for r in ZONES]:
        raise SystemExit("zone order in ZONES differs from zones.json at the truth commit")
    shipped = json.loads(ZONES_JSON.read_text())
    if [z["zone_id"] for z in shipped] != zone_ids:
        raise SystemExit("zone order in data/v1/zones.json differs from the truth commit")
    M_file, A_file = S.cost_arrays(zone_ids, shipped)
    events = git_json("data/v1/events.json")
    truths = {e["event_id"]: git_json(f"data/v1/events/{e['event_id']}/truth.json") for e in events}
    split_of = {e["event_id"]: e["split"] for e in events}
    cache, rows, checks_logged, checks_scorer = {}, [], [], []
    for run in RUNS:
        for p in sorted((ROOT / "runs" / run / "episodes").glob("*.json")):
            log = json.loads(p.read_text())
            eid = log["event"]["event_id"]
            t0, hz = iso_to_epoch(log["t_start_utc"]), iso_to_epoch(log["horizon_utc"])
            if (eid, t0, hz) not in cache:
                grid = S.minute_grid(t0, hz)
                ta = S.truth_arrays(zone_ids, truths[eid], hz)
                m_pre, post, ok = S._densities(ta, grid)
                cache[(eid, t0, hz)] = (grid, ta, (m_pre, post), placeholder_density(m_pre, post), ok, {})
            grid, ta, parts, m, ok, mb = cache[(eid, t0, hz)]
            lv = level_matrix(products_from_log(log), zone_ids, grid)
            idle = np.zeros_like(lv)
            row = {"run": run, "event_id": eid, "split": split_of[eid], "player": log["tag"],
                   "stratum": S.stratum(truths[eid])}
            for name, (MC, AF, beta) in variants.items():
                if beta is None:
                    dens = m
                else:
                    if beta not in mb:
                        mb[beta] = normalised_density(*parts, beta)
                    dens = mb[beta]
                c_miss, c_fa, mk, fk, fz = score_general(ta, dens, ok, lv, MC, AF)
                i_miss, _, ik, _, _ = score_general(ta, dens, ok, idle, MC, AF)
                row[name] = {"C": c_miss + c_fa, "miss": c_miss, "fa": c_fa, "C_idle": i_miss,
                             "miss_k": mk.tolist(), "fa_k": fk.tolist(), "idle_k": ik.tolist()}
                if name == diag:
                    row[name]["fa_z"] = dict(zip(zone_ids, fz.tolist()))
            if S.BETA not in mb:
                mb[S.BETA] = normalised_density(*parts, S.BETA)
            c_file = sum(score_general(ta, mb[S.BETA], ok, lv, M_file, A_file)[:2])
            checks_scorer.append(abs(c_file - S.score_levels(zone_ids, truths[eid], grid, lv, shipped, hz)["C"]))
            logged = (log.get("score") or {}).get("C")
            if logged is not None:
                checks_logged.append(abs(row["placeholder"]["C"] - logged))
            rows.append(row)
    players = sorted({r["player"] for r in rows})
    summary, idle_k, top_fa = {}, {}, {}
    for name in variants:
        for split in ("eval", "dev"):
            for player in players:
                rs = [r for r in rows if r["split"] == split and r["player"] == player]
                c = sum(r[name]["C"] for r in rs)
                ci = sum(r[name]["C_idle"] for r in rs)
                fa = sum(r[name]["fa"] for r in rs)
                summary.setdefault(name, {}).setdefault(split, {})[player] = {
                    "n": len(rs), "S": (1 - c / ci) if ci > 0 else None, "C": c, "C_idle": ci, "FA": fa,
                    "fa_share_of_C": (fa / c) if c > 0 else None}
            r0 = [r for r in rows if r["split"] == split and r["player"] == "R0"]
            idle_k.setdefault(name, {})[split] = np.sum([r[name]["idle_k"] for r in r0], axis=0).tolist()
    for split in ("eval", "dev"):
        for player in players:
            acc: dict[str, float] = {}
            for r in rows:
                if r["split"] == split and r["player"] == player:
                    for z, v in r[diag]["fa_z"].items():
                        acc[z] = acc.get(z, 0.0) + v
            top_fa.setdefault(split, {})[player] = sorted(((z, v) for z, v in acc.items() if v > 0),
                                                         key=lambda t: -t[1])[:5]
    return {"rows": rows, "summary": summary, "idle_by_threshold": idle_k, "top_fa_zones": top_fa, "diag": diag,
            "max_abs_check_placeholder_vs_logged": max(checks_logged),
            "max_abs_check_shipped_vs_scorer": max(checks_scorer), "hbar_dev": hbar_from_truth(events, truths, "dev"),
            "hbar_all": hbar_from_truth(events, truths, None)}


# ============================================================================ zones.json (the adopted weights)

def zone_cost_fields(b: dict) -> dict[str, dict]:
    """Per zone, the fields the scorer and the agent read: E1, E2, E3 (people, 24-h means) and the adopted
    coefficients M_de [3] (de per full miss of each threshold) and A_de_per_hour [3] (de per needless zone-hour at level
    >= k, over k - 1), to 4 significant digits."""
    Mn, AFn = per_threshold_coeffs(b["pp"], b["ex"], "M")
    out = {}
    for i, zid in enumerate(b["ex"]["ids"]):
        out[zid] = {"E1": round(float(b["ex"]["E1"][i])), "E2": round(float(b["ex"]["E2"][i])),
                    "E3": round(float(b["ex"]["E3"][i])), "M_de": _r(Mn[i]), "A_de_per_hour": _r(AFn[i])}
    return out


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_zones(b: dict, path: Path = ZONES_JSON, manifest: Path = ZONES_MANIFEST) -> dict[str, dict]:
    """Write the cost fields into zones.json, after `gauges`, in place of the V1 `population` (and of any earlier cost
    fields), keeping every other field and the zone order; then update zones.json's manifest row (sha256, bytes).
    Deterministic: the same inputs give the same bytes."""
    if b["x"]["beta"] != S.BETA:
        raise SystemExit(f"INPUTS beta {b['x']['beta']} != scoring.BETA {S.BETA}: change both together")
    zones = json.loads(path.read_text())
    ids = [z["zone_id"] for z in zones]
    if ids != [r[0] for r in ZONES]:
        raise SystemExit(f"zone order in ZONES differs from {path}")
    fields = zone_cost_fields(b)
    new = []
    for z in zones:
        out = {}
        for k, v in z.items():
            if k in ZONE_COST_FIELDS or k == "population":
                continue
            out[k] = v
            if k == "gauges":
                out.update(fields[z["zone_id"]])
        new.append(out)
    path.write_text(json.dumps(new, indent=1) + "\n")
    rel = str(path.relative_to(ROOT))
    rows = json.loads(manifest.read_text())
    hit = [r for r in rows if r["path"] == rel]
    if len(hit) != 1:
        raise SystemExit(f"{manifest}: expected one row for {rel}, found {len(hit)}")
    hit[0].update(sha256=_sha256(path), bytes=path.stat().st_size)
    manifest.write_text(json.dumps(rows, indent=1) + "\n")
    return fields


# ============================================================================ main

def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def build(inp: dict = INPUTS) -> dict:
    x = central(inp)
    ex = exposures(x)
    pp = per_person(x, ex)
    return {"x": x, "ex": ex, "pp": pp, "norm": scorer_constants(pp, ex, "normalised"),
            "cur": scorer_constants(pp, ex, "current")}


def variants_for(b: dict, mc: dict) -> dict:
    """name -> (miss coefficient [Z,3], AF [Z,3], beta or None)."""
    nz = len(ZONES)
    pw, pa = np.array(PLACEHOLDER["W"]), np.array(PLACEHOLDER["ALPHA"])
    ones = np.ones((nz, 1))
    beta = b["x"]["beta"]

    def consts(c):
        P = c["P"][:, None]
        return P * c["W_de_per_person"] * (1 - c["ALPHA"]), P * c["W_de_per_person"] * c["ALPHA"]

    def equal_p(c):
        return ones * c["W_norm"] * (1 - c["ALPHA"]), ones * c["W_norm"] * c["ALPHA"]

    Mn, AFn = per_threshold_coeffs(b["pp"], b["ex"], "M")
    Mc, AFc = per_threshold_coeffs(b["pp"], b["ex"], "mu")
    lo, hi = mc["A2/M2 factor"]["p05"], mc["A2/M2 factor"]["p95"]
    return {
        "placeholder": (ones * pw * (1 - pa), ones * pw * pa, None),
        "placeholder_a_x10": (ones * pw * (1 - 10 * pa), ones * pw * 10 * pa, None),
        # recommended structure: normalised miss term (scorer change)
        "normalised_per_threshold": (Mn, AFn, beta),
        "normalised_constants": (*consts(b["norm"]), beta),
        "normalised_equal_P": (*equal_p(b["norm"]), beta),
        # drop-in constants for today's scorer
        "current_constants": (*consts(b["cur"]), None),
        "current_per_threshold": (Mc, AFc, None),
        "current_equal_P": (*equal_p(b["cur"]), None),
        # sensitivities of the recommended variant
        "sens_FA_ratio_p05": (Mn, AFn * lo, beta),
        "sens_FA_ratio_p95": (Mn, AFn * hi, beta),
        "sens_beta_0.3": (Mn, AFn, 0.3),
        "sens_beta_0.8": (Mn, AFn, 0.8),
        "sens_single_zone_JP_CL": (*per_threshold_coeffs(b["pp"], b["ex"], "M", ("JP-", "CL-")), beta),
        "sens_current_no_hbar_division": (b["pp"]["M"][None, :] * np.stack([b["ex"]["E1"], b["ex"]["E2"],
                                                                            b["ex"]["E3"]], axis=1), AFc, None),
    }


def _r(v, sig=4):
    return [float(f"{x:.{sig}g}") for x in np.atleast_1d(v)]


def proposal_json(b: dict, mc: dict, rs: dict | None) -> dict:
    x, ex, pp, norm, cur = b["x"], b["ex"], b["pp"], b["norm"], b["cur"]
    Mn, AFn = per_threshold_coeffs(pp, ex, "M")
    zones = {}
    for i, zid in enumerate(ex["ids"]):
        r = ex["rows"][i]
        zones[zid] = {
            "E1_advisory": round(float(ex["E1"][i])), "E2_standard_zone": round(float(ex["E2"][i])),
            "E3_max_class": round(float(ex["E3"][i])), "P_z": round(float(ex["E2"][i])),
            "M_de_full_miss": _r(Mn[i]), "A_de_per_needless_hour": _r(AFn[i]),
            "inputs": {"P_inund": [r["P_inund"], round(r["P_inund_lo"]), round(r["P_inund_hi"]), r["P_inund_type"]],
                       "P_warn": [r["P_warn"], r["P_warn_type"]], "P_adv_day": [r["P_adv"], r["P_adv_lo"],
                                                                                r["P_adv_hi"]],
                       "visitors_std": r["visitors_std"], "confidence": r["confidence"]}}

    def form(c, name):
        return {"W_de_per_person": _r(c["W_de_per_person"]), "W_normalised_w2_eq_1": _r(c["W_norm"]),
                "ALPHA": _r(c["ALPHA"]), "population": "P_z = E2_standard_zone (zones block)",
                "median_ratios": {"E1/E2": round(c["r1"], 4), "E3/E2": round(c["r3"], 4),
                                  "(E3-E2)/E2": round(c["r3x"], 4)},
                "miss_equivalent_zone_hours": _r(miss_equiv_hours(c["ALPHA"], name, x["hbar_h"]), 3),
                "monte_carlo_5_50_95": {k: {kk: float(f"{vv:.3g}") for kk, vv in v.items()}
                                        for k, v in mc[name].items()}}

    out = {
        "schema": "tsunamisim-weights-proposal/1", "decision": "D2",
        "status": ("ADOPTED 2026-12-17: the normalised, per-threshold form (beta 0.5), as the project's own best "
                   "recommendation; outside review is welcome and post-hoc. The scorer (SCORING_VERSION v1c-1) reads "
                   "each zone's M_de and A_de_per_hour from data/v1/zones.json, written by --write-zones; it never "
                   "reads this file. The indicative re-scoring below predates the adoption (placeholder-era logs)."),
        "generated_by": "scripts/derive_weights.py", "doc": "docs/weights-d2.md",
        "units": "deaths-equivalent (de); money converted at one VSL", "vsl_usd": x["vsl_usd"],
        "inputs": {k: {kk: vv for kk, vv in s.items() if kk != "mc"} | {"varied_in_monte_carlo": s["mc"]}
                   for k, s in INPUTS.items()},
        "placeholders_v1": PLACEHOLDER,
        "per_person": {"A_de_per_person_hour": _r(pp["A"]), "M_de_per_person_event": _r(pp["M"]),
                       "mu_current_scorer": _r(pp["mu"]), "phi2": round(pp["phi2"], 4),
                       "phi3": round(pp["phi3"], 4),
                       "bases": {"A": ["E1", "E2 (E3 in single-zone jurisdictions)", "E3 - E2"],
                                 "M": ["E1", "E2", "E3"]}},
        "proposal_normalised": form(norm, "normalised") | {
            "needs_scorer_change": True, "beta": x["beta"],
            "miss_density": "beta x (F(L) - F(L-1)) before T_z + (1 - beta) / N_post(z,k) per scored minute of "
                            "[T_z, T_end(k)]"},
        "proposal_current_scorer": form(cur, "current") | {"needs_scorer_change": False, "hbar_h": x["hbar_h"]},
        "zones": zones,
        "monte_carlo": {"n": mc["n"], "seed": mc["seed"], "A2/M2 factor": mc["A2/M2 factor"]},
        "one_at_a_time_normalised": one_at_a_time(INPUTS, "normalised"),
    }
    if rs is not None:
        out["indicative_rescoring"] = {
            "label": "INDICATIVE: the agents were told the V1 placeholder costs; told other costs they would act "
                     "differently", "truth_commit": TRUTH_COMMIT, "runs": list(RUNS),
            "max_abs_check_placeholder_vs_logged": rs["max_abs_check_placeholder_vs_logged"],
            "max_abs_check_shipped_vs_scorer": rs["max_abs_check_shipped_vs_scorer"],
            "hbar_recomputed": {"dev": rs["hbar_dev"],
                                                                                "all": rs["hbar_all"]},
            "idle_cost_by_threshold": {n: {s: _r(v) for s, v in d.items()} for n, d in rs["idle_by_threshold"].items()},
            "top_false_alarm_zones": {"variant": rs["diag"], "by_split": {
                s: {p: [[z, float(f"{v:.3g}")] for z, v in lst] for p, lst in d.items()}
                for s, d in rs["top_fa_zones"].items()}},
            "summary": {n: {sp: {p: {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in d.items()}
                                 for p, d in s.items()} for sp, s in vv.items()} for n, vv in rs["summary"].items()}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rescore", action="store_true", help="re-score runs/{refs,terra,claude}-v1 (indicative)")
    ap.add_argument("--write", action="store_true", help="write hub/weights/d2_proposal.json")
    ap.add_argument("--write-zones", action="store_true",
                    help="write E1-E3, M_de and A_de_per_hour into data/v1/zones.json and update its manifest row")
    a = ap.parse_args(argv)
    b = build()
    x, ex, pp = b["x"], b["ex"], b["pp"]
    mc = monte_carlo(INPUTS)
    pos = ex["E2"] > 0
    print(f"VSL ${x['vsl_usd'] / 1e6:.1f}M; hbar {x['hbar_h']} h; beta {x['beta']}")
    print(f"phi2 = {pp['phi2']:.4f}, phi3 = {pp['phi3']:.4f}; median E1 = {np.median(ex['E1'][pos]):.0f}, "
          f"median E2 = {np.median(ex['E2'][pos]):.0f}, median E3 = {np.median(ex['E3'][pos]):.0f}; "
          f"sum E2 = {ex['E2'].sum():.0f}, sum E3 = {ex['E3'].sum():.0f}")
    print("per person: A (de/person-h) =", _r(pp["A"], 3), " M (de/person/event) =", _r(pp["M"], 3),
          " mu =", _r(pp["mu"], 3), f" evac de/h = {pp['evac_de_per_h']:.3g}, m2 footprint = {pp['m2_footprint']:.3g}")
    for name in ("normalised", "current"):
        c = b["norm" if name == "normalised" else "cur"]
        print(f"{name}: W (de/person) = {_r(c['W_de_per_person'], 3)}  W/w2 = {_r(c['W_norm'], 3)}  "
              f"ALPHA = {_r(c['ALPHA'], 3)}  miss = zone-hours {_r(miss_equiv_hours(c['ALPHA'], name, x['hbar_h']), 3)}"
              f"  (ratios E1/E2 {c['r1']:.3f}, E3/E2 {c['r3']:.3f}, (E3-E2)/E2 {c['r3x']:.3f})")
        for k, v in mc[name].items():
            print(f"    MC {k:9} {v['p05']:.3g} / {v['p50']:.3g} / {v['p95']:.3g}")
    print("placeholders: miss = zone-hours (current scorer)",
          _r(miss_equiv_hours(PLACEHOLDER["ALPHA"], "current", x["hbar_h"]), 4))
    print(f"MC A2/M2 factor {mc['A2/M2 factor']}")
    print("one at a time (normalised form; input at lo -> hi): ALPHA, w3/w2")
    for k, r in one_at_a_time(INPUTS, "normalised").items():
        print(f"  {k:26} lo {r['lo']['ALPHA']} {r['lo']['w3/w2']:<7}  hi {r['hi']['ALPHA']} {r['hi']['w3/w2']}")
    if a.write_zones:
        f = write_zones(b)
        M = np.array([v["M_de"] for v in f.values()])
        A = np.array([v["A_de_per_hour"] for v in f.values()])
        print(f"\nwrote {ZONES_JSON.relative_to(ROOT)} ({len(f)} zones) and its manifest row")
        for k in range(3):
            print(f"  k={k + 1}: M_de min/median/max {M[:, k].min():.4g} / {np.median(M[:, k]):.4g} / {M[:, k].max():.4g}"
                  f"   A_de_per_hour {A[:, k].min():.4g} / {np.median(A[:, k]):.4g} / {A[:, k].max():.4g}")
        print("  zones with zero exposure:", [z for z, v in f.items() if not any(v["M_de"]) and not any(v["A_de_per_hour"])])
    rs = None
    if a.rescore:
        rs = rescore(variants_for(b, mc), "normalised_per_threshold")
        print(f"\nre-score checks: placeholder vs logged C max |diff| = {rs['max_abs_check_placeholder_vs_logged']:.2e}; "
              f"zones.json coefficients vs scoring.score_levels max |diff| = {rs['max_abs_check_shipped_vs_scorer']:.2e}"
              f"; hbar dev recomputed {rs['hbar_dev']}; all events {rs['hbar_all']}")
        players = sorted({r["player"] for r in rs["rows"]})
        for name, by in rs["summary"].items():
            print(f"\n{name}   idle cost by threshold: eval {_r(rs['idle_by_threshold'][name]['eval'], 3)}, "
                  f"dev {_r(rs['idle_by_threshold'][name]['dev'], 3)}")
            print(f"  {'player':18} {'eval S':>9} {'dev S':>9} {'eval C':>10} {'eval FA':>10} {'dev C':>10} "
                  f"{'dev FA':>10}")
            for p in players:
                e, d = by["eval"][p], by["dev"][p]
                print(f"  {p:18} {fmt(e['S']):>9} {fmt(d['S']):>9} {e['C']:>10.4g} {e['FA']:>10.4g} {d['C']:>10.4g} "
                      f"{d['FA']:>10.4g}")
        print(f"\ntop false-alarm zones ({rs['diag']}):")
        for split, d in rs["top_fa_zones"].items():
            for p, lst in d.items():
                print(f"  {split} {p:18} " + ", ".join(f"{z} {v:.3g}" for z, v in lst))
    if a.write:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(proposal_json(b, mc, rs), indent=1) + "\n")
        print(f"\nwrote {OUT_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
