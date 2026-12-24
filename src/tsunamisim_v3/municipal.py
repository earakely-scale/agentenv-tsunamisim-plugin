"""Municipal evacuation orders (V3 M1; docs/v3/behaviour.md, "Municipal orders").

In Japan the public product is followed by the municipality's own 避難指示 (evacuation order) for a pre-set area that
depends on the product level; in the US by the county's evacuation of its tsunami zones. The order is a separate,
stronger cue (sanriku2026: 40% of order recipients evacuated against 12% of warning-only recipients) and reaches
people through sirens, municipal radio, area mail, TV and apps. This module holds the order rules; behaviour.py
applies them person by person.

**Strata.** Each zone's in-zone population has two strata, as in decision D2's exposures: the standard zone (E2: the
area a warning empties) and the extended, maximum-class zone (E3 - E2: the people only a major warning moves). In
Japan the hazard-map zone that defines "in zone" in every tuning and test survey is the maximum-class zone, so a
survey's in-zone sample is both strata, a share w_std = E2 / E3 of it in the standard zone.

**Which areas an order covers, by level** [D], from the Cabinet Office's municipal questionnaire after the 2025
Kamchatka warning (council material 「カムチャツカ半島東方沖を震源とする地震を踏まえた避難情報と鉄道事業者の対応等」,
p. 1; 248 municipalities; pinned as data/v3/sources/m1/cao/cao_dai2kai_shiryo2.pdf; FDMA reports under
data/v3/sources/m1/fdma/):

| Level | Order area pre-set (municipalities) | Covers the standard zone | Covers the extended zone |
|---|---|---|---|
| major | whole municipality 13, hazard-map zone 121, other 45, not set 69 | all | all |
| warning | whole 8, hazard-map zone 93, other (3 m area, coast) 83, not set 64 | all | (8 + 93) / 184 = 0.549 |
| advisory | whole 3, hazard-map zone 25, seaward of embankments 88, other 21, not set 111 | (3 + 25) / 248 = 0.113 | 0.113 |

Assumptions: "not set" municipalities issue like those that set an area [A]; "other" at warning means the 3 m area,
not the maximum-class zone [A]; at advisory "seaward", "other" and "not set" cover no residents [A] ("other" lists
"沿岸部、海や川付近の地域"; sensitivity: the standard zone).

**Receipt.** A person in a covered area receives the order with probability g_L (sirens, radio, mail and TV do not
reach everyone). g_2 is set so that the in-zone order receipt matches sanriku2026's 56.7%: g_2 = 0.567 / (w_std + (1 -
w_std) 0.549). g_3 is chile2010's 84.9%: that sample was drawn from order areas, so it measures receipt given cover
(marked uncalibrated: the 2010 major warning is today's warning band). g_1 = g_2 [A].

**Issue lag** (product -> order): 10 minutes [A], unchanged from v3b-0. No source gives municipal issue times: FDMA's
situation reports are cumulative snapshots (309,863 people under orders at 10:30, 906,414 at 11:30, 1,905,596 at
12:30, 1,996,154 in 219 municipalities at 14:15, 2,011,038 at 17:00, for a 09:40 warning) that include reporting
delay, and the L-Alert registration delay alone is 15 minutes or less for only 91 of 241 municipalities. Known single
times: Hamamatsu 09:40 (0 min, city record), Shingu 10:51 (71 min, Hasegawa and Takabatake 2026).

**Lifting lags** [M], from the same council material, p. 4 (L-Alert lifting times; FIFO within bins, uniform within a
bin, 60 to 120 min for the open bin [A], "lifted before the cancellation" as 0 [A]):
- warning ends (downgrade below 2): 115 municipalities lifted their orders: within 15 min 75, 15-30 15, 30-60 11, 60+
  8, earlier by their own judgement 6; 20 others narrowed the order to the advisory area: 13, 3, 1, 3.
- advisory cancelled: 36 municipalities lifted their remaining orders: 34, 1, 1, 0.
A municipality keeps an order through a downgrade to advisory where its advisory area covers the person (the same
0.113 as at issue); everyone else's order lifts after a lag drawn from the first distribution.

**Also measured, not used in the model:** the L-Alert registration delay after an order (241 municipalities: within
15 min 91, 15-30 42, 30-60 45, 60+ 63), which delays orders reaching TV and apps; and 7 of the 219 municipalities of
FDMA's 14:15 report ordered under an advisory only (Okayama 89,531 people, Tokushima 30,923, Kagoshima 24,320, Kochi
11,387, Miyazaki 3,248, Hyogo 8; Ehime and Okinawa without counts), consistent with the 0.113.

**US** [A]: Hawaii's counties evacuate the tsunami evacuation zone for a warning and the extreme zone for the largest
threats; the same area table is used with the warning's extended-zone share 0 (the extreme zone is not evacuated for an
ordinary warning) and the Japanese receipt and lags. Uncalibrated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MUNICIPAL_VERSION = "v3m-1"
N_QUESTIONNAIRE = 248

# Pre-set order areas by level (CAO municipal questionnaire, 2025 Kamchatka, p. 1).
PRESET = {
    3: {"whole": 13, "hazard_map": 121, "other": 45, "not_set": 69},
    2: {"whole": 8, "hazard_map": 93, "other": 83, "not_set": 64},
    1: {"whole": 3, "hazard_map": 25, "seaward": 88, "other": 21, "not_set": 111},
}
# Lifting lags (L-Alert, p. 4): counts in bins [0,15], (15,30], (30,60], (60, ...), plus "earlier" (before the
# product's end, by the municipality's own judgement).
LIFT_BIN_EDGES = (0.0, 15.0, 30.0, 60.0, 120.0)  # [A] the open bin is read as 60-120 min
LIFT_WARNING_END = {"bins": (75, 15, 11, 8), "earlier": 6, "n": 115}
NARROW_AT_DOWNGRADE = {"bins": (13, 3, 1, 3), "earlier": 0, "n": 20}
LIFT_ADVISORY_END = {"bins": (34, 1, 1, 0), "earlier": 0, "n": 36}
# Order registration in L-Alert after issue (p. 5), reported only.
LALERT_ISSUE = {"bins": (91, 42, 45, 63), "n": 241}
# FDMA situation reports, 2025-07-30 (JST): people under 避難指示 (warning at 09:40, advisory at 08:37).
FDMA_SNAPSHOTS = {"10:30": 309863, "11:30": 906414, "12:30": 1905596, "14:15": 1996154, "17:00": 2011038}
FDMA_REPORT6 = {"municipalities": 219, "cities": 115, "towns": 90, "villages": 14, "households": 966063,
                "people": 1996154}


def _share(level: int, keys: tuple[str, ...], among_set: bool = False) -> float:
    d = PRESET[level]
    num = sum(d.get(k, 0) for k in keys)
    den = sum(v for k, v in d.items() if k != "not_set") if among_set else sum(d.values())
    return num / den


AREA_STD = (0.0, _share(1, ("whole", "hazard_map")), 1.0, 1.0)
AREA_EXT = (0.0, _share(1, ("whole", "hazard_map")), _share(2, ("whole", "hazard_map"), among_set=True), 1.0)
AREA_EXT_US = (0.0, _share(1, ("whole", "hazard_map")), 0.0, 1.0)  # [A] the extreme zone only at level 3


@dataclass(frozen=True)
class OrderRules:
    """The order rules of one region. `area_std[L]`, `area_ext[L]`: chance that a person's municipality covers the
    stratum with an order at level L (nested across levels by one uniform per person)."""

    area_std: tuple[float, float, float, float] = AREA_STD
    area_ext: tuple[float, float, float, float] = AREA_EXT
    issue_lag_min: float = 10.0  # [A]

    def area(self, std: np.ndarray, level: int) -> np.ndarray:
        """Per-person covered share at `level` for persons flagged standard (True) or extended (False)."""
        return np.where(std, self.area_std[level], self.area_ext[level])


RULES = {"JP": OrderRules(), "US": OrderRules(area_ext=AREA_EXT_US), "INTL": OrderRules()}


def receipt_given_cover(cover_in_zone: float, w_std: float, level: int = 2, rules: OrderRules = RULES["JP"]) -> float:
    """g_L such that the in-zone order receipt (a mix of a share w_std standard and 1 - w_std extended) equals
    `cover_in_zone`: cover = g (w_std a_std + (1 - w_std) a_ext)."""
    mix = w_std * rules.area_std[level] + (1.0 - w_std) * rules.area_ext[level]
    if mix <= 0:
        raise ValueError("no order area at this level")
    return cover_in_zone / mix


def lag_quantile(u: np.ndarray, dist: dict) -> np.ndarray:
    """Lag (minutes) at uniform u from a binned distribution: 'earlier' first (lag 0), then uniform within the bins."""
    counts = np.array([dist.get("earlier", 0), *dist["bins"]], dtype=float)
    cdf = np.concatenate([[0.0], np.cumsum(counts) / counts.sum()])
    lo = np.array([0.0, *LIFT_BIN_EDGES[:-1]])
    hi = np.array([0.0, *LIFT_BIN_EDGES[1:]])
    j = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, counts.size - 1)
    width = np.maximum(cdf[j + 1] - cdf[j], 1e-12)
    frac = np.clip((u - cdf[j]) / width, 0.0, 1.0)
    return lo[j] + frac * (hi[j] - lo[j])


def lag_mean(dist: dict) -> float:
    counts = np.array([dist.get("earlier", 0), *dist["bins"]], dtype=float)
    mids = np.array([0.0, *((np.array(LIFT_BIN_EDGES[:-1]) + np.array(LIFT_BIN_EDGES[1:])) / 2.0)])
    return float((counts * mids).sum() / counts.sum())
