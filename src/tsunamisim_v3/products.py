"""Public tsunami products per zone from the agent's levels (V3 M1; docs/v3/behaviour.md, "Products").

The agent sets a level per zone (0 none, 1 advisory, 2 warning, 3 major warning; V1's ladder). The public never sees
that level directly: it sees the national product it maps to, in the national grammar, through the channels that
product uses. This module turns a zone's level history into that public product timeline.

Grammars (sources pinned under data/v3/sources/m1/grammar/, listed in data/v3/manifest.json):

- **JP** (JMA, since 2013-03-07; JMA "津波警報・注意報、津波情報、津波予報について"): level 1 津波注意報 (advisory,
  forecast band "1m": 0.2 m <= H <= 1 m), 2 津波警報 (warning, "3m": 1 < H <= 3 m), 3 大津波警報 (major warning, "5m",
  "10m" or "10m超"). For an earthquake near Japan of magnitude above 8, the first warning and major warning give the
  height in words, 「高い」 and 「巨大」, until the magnitude is fixed; the advisory has no word form.
- **US** (NWS; weather.gov "Tsunami Alerts"): level 1 Tsunami Advisory (stay out of the water, away from beaches and
  harbours), 2 Tsunami Warning (evacuation recommended), 3 Tsunami Warning with the extreme evacuation zone [A]: the US
  has no third tier, and Hawaii's counties evacuate a second, extreme zone for the largest threats. The Tsunami Watch
  ("a tsunami is possible; be prepared") is not on the agent's ladder and is not produced.
- **INTL**: every other zone. No grammar is modelled and the behaviour model is not calibrated there (the cost falls
  back to V1's curve; docs/v3/behaviour.md, decision B5).

**Cell broadcast (the WEA rule).**
- JP: 緊急速報メール carries the issue of a 津波警報 or 大津波警報 (JMA press release 2021-10-12: it continues for
  "津波警報等（大津波警報、津波警報）"). The carriers do not send advisories, updates (including warning <-> major) or
  cancellations (KDDI au, "緊急速報メール 津波警報": 「大津波警報・津波警報の更新・解除および津波注意報については
  お知らせしません」). So a JP product is cell-broadcast exactly when the zone goes from below 2 to 2 or more.
- US: the NWS sends Wireless Emergency Alerts for tsunami warnings only (weather.gov/wrn/wea: "Warnings for
  Tsunamis"). A WEA goes out when the zone goes from below 2 to 2 or more; a 2 -> 3 change is the same warning [A].

**Area to leave** (`evac_area`), which municipal.py turns into evacuation orders: JP, from the Cabinet Office guideline
(避難情報に関するガイドライン, 2021, 4.5.2, quoted in the Cabinet Office council material on the 2025 Kamchatka
response): advisory -> seaward of the coastal embankments (fishers, port workers, beach users), warning -> the area a
3 m tsunami floods, major -> the maximum-class inundation zone. US: advisory -> beaches and harbours, warning -> the
tsunami evacuation zone, level 3 -> the extreme tsunami evacuation zone [A].

Only `level`, `t_min` and `cell_broadcast` reach the behaviour model; names, bands and word forms are what a resident
would hear, kept for the record and for future use.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

GRAMMAR_VERSION = "v3p-1"
REGIONS = ("JP", "US", "INTL")
REGION_BY_COUNTRY = {"JAPAN": "JP", "USA-HAWAII": "US", "GUAM": "US", "AMERICAN SAMOA": "US"}

JP_NAMES = {0: "解除", 1: "津波注意報", 2: "津波警報", 3: "大津波警報"}
US_NAMES = {0: "Cancellation", 1: "Tsunami Advisory", 2: "Tsunami Warning", 3: "Tsunami Warning"}
INTL_NAMES = {0: "none", 1: "advisory", 2: "warning", 3: "major warning"}
# JMA's numeric bands: (upper edge in m, label). Advisory 0.2-1 m, warning 1-3 m, major 3-5, 5-10, > 10 m.
JP_BANDS = ((1.0, "1m"), (3.0, "3m"), (5.0, "5m"), (10.0, "10m"), (math.inf, "10m超"))
JP_DEFAULT_BAND = {1: "1m", 2: "3m", 3: "5m"}  # [A] when no forecast height is given (major: the lowest band)
JP_WORD_FORM = {2: "高い", 3: "巨大"}  # first warning / major warning of an M > 8 near Japan
EVAC_AREA = {0: "none", 1: "seaward", 2: "standard", 3: "max_class"}
KINDS = ("issue", "upgrade", "downgrade", "cancel")


def region_of(zone: dict) -> str:
    """JP, US or INTL from a zones.json row (its `country`)."""
    return REGION_BY_COUNTRY.get(str(zone.get("country", "")).upper(), "INTL")


@dataclass(frozen=True)
class PublicProduct:
    """One public product for one zone. `t_min` is minutes after origin; `level` is the agent's level from then on."""

    t_min: float
    level: int
    region: str
    kind: str
    name: str
    height_band: str | None
    cell_broadcast: bool
    evac_area: str

    def to_json(self) -> dict:
        return asdict(self)


def jp_band(level: int, forecast_m: float | None = None) -> str | None:
    """JMA height band for a level. A forecast outside the level's range is clipped into it (the level rules)."""
    if level <= 0:
        return None
    if forecast_m is None or not math.isfinite(forecast_m):
        return JP_DEFAULT_BAND[level]
    lo, hi = {1: (0.0, 1.0), 2: (1.0 + 1e-9, 3.0), 3: (3.0 + 1e-9, math.inf)}[level]
    h = min(max(float(forecast_m), lo), hi)
    for edge, label in JP_BANDS:
        if h <= edge:
            return label
    return JP_BANDS[-1][1]


def _kind(prev: int, lv: int) -> str:
    if lv == 0:
        return "cancel"
    if prev == 0:
        return "issue"
    return "upgrade" if lv > prev else "downgrade"


def cell_broadcast(region: str, prev: int, lv: int) -> bool:
    """The WEA rule: JP and US cell-broadcast only the issue of a warning-level product (below 2 -> 2 or more)."""
    if region not in ("JP", "US"):
        return False
    return prev < 2 <= lv


def public_timeline(changes: list[tuple[float, int]], region: str, forecast_m: dict[float, float] | None = None,
                    word_form_first: bool = False) -> list[PublicProduct]:
    """Public products for a zone from its level change points [(t_min, level), ...] (sorted; repeats dropped).

    `forecast_m` optionally maps a change time to a forecast height (JP bands). `word_form_first` applies JMA's rule
    for an earthquake near Japan above magnitude 8: the first warning-level product gives the height in words."""
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}")
    out: list[PublicProduct] = []
    prev = 0
    worded = False
    for t, lv in changes:
        lv = int(lv)
        if lv not in (0, 1, 2, 3):
            raise ValueError(f"level must be 0..3, got {lv}")
        if lv == prev:
            continue
        kind = _kind(prev, lv)
        if region == "JP":
            name = JP_NAMES[lv]
            band = jp_band(lv, (forecast_m or {}).get(t))
            if word_form_first and not worded and lv >= 2:
                band = JP_WORD_FORM[lv]
                worded = True
        elif region == "US":
            name, band = US_NAMES[lv], None
        else:
            name, band = INTL_NAMES[lv], None
        out.append(PublicProduct(t_min=float(t), level=lv, region=region, kind=kind, name=name, height_band=band,
                                 cell_broadcast=cell_broadcast(region, prev, lv), evac_area=EVAC_AREA[lv]))
        prev = lv
    return out


def level_changes(products: list[dict], zone_id: str, origin: float, t_from: float | None = None,
                  t_until: float | None = None) -> list[tuple[float, int]]:
    """A zone's level change points [(minutes after origin, level)] from V1 product dicts (`t` epoch seconds, `seq`,
    `levels`), with V1's semantics (scoring.level_matrix): products in (t, seq) order, each counting from its issue
    time. Products before `t_from` count from `t_from`; products at or after `t_until` are dropped."""
    pts: list[tuple[float, int]] = []
    for p in sorted(products, key=lambda p: (p["t"], p.get("seq", 0))):
        if zone_id not in p["levels"] or (t_until is not None and p["t"] >= t_until):
            continue
        t = p["t"] if t_from is None else max(p["t"], t_from)
        tm = (t - origin) / 60.0
        if pts and abs(pts[-1][0] - tm) < 1e-9:
            pts[-1] = (tm, int(p["levels"][zone_id]))  # same time: the later product wins
        else:
            pts.append((tm, int(p["levels"][zone_id])))
    out: list[tuple[float, int]] = []
    cur = 0
    for tm, lv in pts:
        if lv != cur:
            out.append((tm, lv))
            cur = lv
    return out


def behaviour_products(public: list[PublicProduct]) -> tuple[tuple[float, int], ...]:
    """The (minute, level) tuple the behaviour model's Zone takes."""
    return tuple((p.t_min, p.level) for p in public)
