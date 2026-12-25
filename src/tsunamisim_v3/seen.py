"""The surveys of HO-1 and HO-2 as labelled tuning data (docs/v3/behaviour.md, "After HO-2").

Both held-out tests ran once and failed (HO-1 on 2026-12-23, HO-2 on 2026-12-24). Their surveys are now seen: the
maintainer's decision of 2026-12-24 allows them as openly labelled tuning and diagnostic data, never as a clean test.
This module extracts the statistics the v3b-2 work uses from the pinned held-out tables into
data/v3/tuning/seen_aomori2025.json and seen_kamchatka_cao2025.json, with every label and base checked, and writes
the two scenarios data/v3/scenarios/seen_*.json. The held-out files, runs and protocols are not changed. Calibration
code reads only the outputs: its path guard still refuses data/v3/heldout/ and HO-1's and HO-2's frozen scenarios
(hence "kamchatka_cao2025", which avoids the guard's "kamchatka2025" token by name, not by exception).

    python -m tsunamisim_v3.seen --build
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scipy.special import logit

from .behaviour import DATA_DIR, SCENARIO_DIR
from .ho2 import TABLES as HO2_TABLES
from .ho2 import TABLES_SHA256 as HO2_TABLES_SHA256
from .ho2 import _norm, _question_counts, _rows, read_sheet

TUNING_DIR = DATA_DIR / "tuning"
HO1_TABLES = DATA_DIR / "heldout" / "estat_000040371420_tanjun_shukei.xlsx"
HO1_TABLES_SHA256 = "4f9c26411311937886b90bafd34b76a3d4d3efd9ffd37bab08ed606f794b2666"
HO1_JSON = DATA_DIR / "heldout" / "cao2025_kamchatka.json"
HO1_SCENARIO = SCENARIO_DIR / "kamchatka2025.json"
HO2_SCENARIO = SCENARIO_DIR / "ho2_aomori2025.json"
CENSUS_T18 = DATA_DIR / "sources" / "m2" / "census2020_t18.xlsx"
OUT_AOM = TUNING_DIR / "seen_aomori2025.json"
OUT_KAM = TUNING_DIR / "seen_kamchatka_cao2025.json"
SCEN_AOM = SCENARIO_DIR / "seen_aomori2025.json"
SCEN_KAM = SCENARIO_DIR / "seen_kamchatka_cao2025.json"
ROLE = ("SEEN tuning data (docs/v3/behaviour.md, 'After HO-2'): this survey was a held-out test ({ho}, failed run 0 "
        "on {date}); since the maintainer's decision of 2026-12-24 it is tuning and diagnostic data only and never a "
        "clean test.")
LICENCE = ("e-Stat terms of use (Government of Japan Standard Terms of Use 2.0, compatible with CC BY 4.0; numeric "
           "data and simple tables are outside copyright). Attribution: {attr}. Numbers extracted from the pinned "
           "table; edited (selected items).")
PREFS = {"Hokkaido": "01", "Miyagi": "04", "Kanagawa": "14", "Shizuoka": "22"}
NE_PREFS = ("01", "02", "03", "04")  # candidate C5: the north-east Pacific coast struck in 2011
SANRIKU_PREFS = ("01", "02", "03")
W_STD_SANRIKU = 0.318486  # JP-SANRIKU E2 / E3 (v3b1_facts.json) [A]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check(path: Path, sha: str) -> None:
    if sha256(path) != sha:
        raise ValueError(f"{path} differs from its pinned SHA-256")


# ---------------------------------------------------------------- HO-2's survey (off Aomori, 2025-12-08)


def build_aomori() -> dict:
    _check(HO2_TABLES, HO2_TABLES_SHA256)
    rows = _rows(read_sheet(HO2_TABLES))
    warn = _question_counts(rows, "問1.")
    order = _question_counts(rows, "問2")
    q3 = _question_counts(rows, "問3.")
    dep = _question_counts(rows, "問3-1.")
    start = _question_counts(rows, "問3-2.")
    mode = _question_counts(rows, "問3-3.")
    tt = _question_counts(rows, "問3-4.")
    cong = _question_counts(rows, "問3-5.")
    base = q3["回答数"]
    if base != 332 or warn["回答数"] != base or order["回答数"] != base:
        raise ValueError("HO-2 tables: in-zone base is not 332")
    n_ev = q3["避難した"]
    for name, blk in (("問3-1", dep), ("問3-2", start), ("問3-3", mode), ("問3-4", tt), ("問3-5", cong)):
        if blk["回答数"] != n_ev:
            raise ValueError(f"{name}: base is not the evacuees")
    labels = ["0~10分", "11~20分", "21~30分", "31~40分", "41~50分", "51~60分", "61~120分", "121~180分", "181~240分",
              "241分以上"]
    edges = [(0, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 120), (121, 180), (181, 240), (241, None)]
    bins = []
    for lab, (lo, hi) in zip(labels, edges, strict=True):
        bins.append({"label": lab, "lo": lo, "hi": hi, "hi_inclusive": hi is not None, "count": tt[_norm(lab)]})
    n_recall = tt["回答数"] - tt["時間は覚えてない"]
    if sum(b["count"] for b in bins) != n_recall:
        raise ValueError("問3-4: bins do not add up")
    dep_bins = {k: v for k, v in dep.items() if k != "回答数"}
    return {
        "id": "seen_aomori2025",
        "role": ROLE.format(ho="HO-2, docs/v3/ho2.md", date="2026-12-24"),
        "event": {"name": "2025-12-08 off Aomori Mw 7.6 (us6000rtdt), origin 23:15 JST, near field",
                  "products": "advisory 23:17, warning 23:23 (Hokkaido Pacific central, Aomori Pacific, Iwate); "
                              "advisory 02:45; cleared 06:20 (JMA 202512 tokushuu 1-1)",
                  "shaking": True, "shaking_note": "JMA intensity 6+ at Hachinohe", "local_time": "23:15, December"},
        "survey": {"publisher": "Cabinet Office (Disaster Management), Japan; e-Stat 00100308",
                   "method": "web panel, fieldwork 2026-02-06 to 02-12, n = 3,500 residents of Hokkaido, Aomori and "
                             "Iwate",
                   "zone": "in zone: in the home municipality at the 23:23 warning and at home, work or a visited place "
                           "inside the hazard-map inundation zone (base 332 of 1,386)",
                   "n_in_zone": base},
        "source_file": "data/v3/heldout/ho2/estat_000040419213_tables.xlsx",
        "source_sha256": HO2_TABLES_SHA256,
        "licence": LICENCE.format(attr="内閣府（防災担当）「青森県東方沖を震源とする地震に関する住民調査」(e-Stat 00100308)"),
        "items": {
            "received_warning": {"ja": "問1 津波警報の情報を入手した (any time)", "n": base,
                                 "count": base - warn["入手しなかった"]},
            "received_order": {"ja": "問2 避難指示の情報を入手した", "n": base, "count": order["入手した"]},
            "evacuated": {"ja": "問3 避難した", "n": base, "count": n_ev},
            "mode": {"ja": "問3-3 避難手段", "n": n_ev, "counts": {"walk": mode["徒歩"], "car": mode["自動車"],
                                                              "motorbike_or_bicycle": mode["オートバイ・自転車"],
                                                              "other": mode["その他"]},
                     "car_count": mode["自動車"]},
            "travel_time": {"ja": "問3-4 避難先にたどり着くまでの時間 (「時間は覚えてない」を除く)", "n": n_recall,
                            "not_remembered": tt["時間は覚えてない"], "bins": bins},
            "congestion_all": {"ja": "問3-5 渋滞が発生していた (all evacuees)", "n": n_ev,
                               "count": cong["渋滞が発生していた"]},
            "departure_clock": {"ja": "問3-1 避難開始時刻", "n": n_ev, "counts": dep_bins},
            "start_place": {"ja": "問3-2 避難を始めた場所", "n": n_ev,
                            "counts": {k: v for k, v in start.items() if k != "回答数"}},
        },
    }


# ---------------------------------------------------------------- HO-1's survey (Kamchatka, 2025-07-30)


def _ho1_block(rows: dict, prefix: str) -> dict[str, float]:
    """A single-tabulation block of the HO-1 table: title in column A, then '全体' and coded rows (A code, B label,
    C count)."""
    start = next((r for r in sorted(rows) if _norm(rows[r].get("A", "")).startswith(_norm(prefix))), None)
    if start is None:
        raise ValueError(f"question {prefix!r} not found")
    out = {}
    for r in sorted(x for x in rows if x > start):
        a, b, c = rows[r].get("A"), rows[r].get("B"), rows[r].get("C")
        coded = isinstance(a, float) or (isinstance(a, str) and a.strip().isdigit())
        if a == "全体" and isinstance(c, float):
            out["回答数"] = c
        elif coded and isinstance(b, str) and isinstance(c, float):
            out[_norm(b)] = c
        elif "回答数" in out and not (a is None or a == "" or coded):
            break
    return out


def build_kamchatka() -> dict:
    _check(HO1_TABLES, HO1_TABLES_SHA256)
    rows = _rows(read_sheet(HO1_TABLES))
    warn = _ho1_block(rows, "問３．")
    order = _ho1_block(rows, "問４．")
    q5 = _ho1_block(rows, "問５．")
    start = _ho1_block(rows, "附問５－１．")
    mode = _ho1_block(rows, "附問５－２．")
    tt = _ho1_block(rows, "避難先までかかった時間")
    cong = _ho1_block(rows, "附問５－４．")
    base = q5["回答数"]
    if base != 4300 or warn["回答数"] != base or order["回答数"] != base:
        raise ValueError("HO-1 table: base is not 4,300")
    n_ev = q5["避難した"]
    if mode["回答数"] != n_ev or cong["回答数"] != n_ev or start["回答数"] != n_ev:
        raise ValueError("HO-1 table: evacuee items have another base")
    heldout = json.loads(HO1_JSON.read_text())
    sec = heldout["secondary_statistics"]
    by_pref = {k: {"count": v[0], "n": v[1]} for k, v in sec["evacuated_by_prefecture"]["counts"].items()}
    if sum(v["count"] for v in by_pref.values()) != n_ev or sum(v["n"] for v in by_pref.values()) != base:
        raise ValueError("HO-1: prefecture counts do not add up")
    car_cong = sec["congestion_of_car_users"]
    labels = [("15分未満", None, 15), ("15分～30分未満", 15, 30), ("30分～45分未満", 30, 45), ("45分～60分未満", 45, 60),
              ("60分～90分未満", 60, 90), ("90分以上", 90, None)]
    bins = [{"label": lab, "lo": lo, "hi": hi, "hi_inclusive": False, "count": tt[_norm(lab)]} for lab, lo, hi in labels]
    if sum(b["count"] for b in bins) != tt["回答数"]:
        raise ValueError("附問5-3: bins do not add up")
    return {
        "id": "seen_kamchatka_cao2025",
        "role": ROLE.format(ho="HO-1, docs/v3/heldout.md", date="2026-12-23"),
        "event": {"name": "2025-07-30 Kamchatka Mw 8.8, origin 08:24:52 JST, far field (no felt shaking in Japan)",
                  "products": "advisory 08:37 (not Kanagawa), warning 09:40, advisory 18:30 or 20:45, cleared "
                              "2025-07-31 10:45 or 16:30 (data/v3/scenarios/kamchatka2025.json)",
                  "shaking": False, "local_time": "08:25, weekday, July"},
        "survey": {"publisher": "Cabinet Office (Disaster Management), Japan; e-Stat",
                   "method": heldout["survey"]["method"] + ", " + heldout["survey"]["period"],
                   "zone": heldout["survey"]["conditions"], "n_in_zone": base},
        "source_file": "data/v3/heldout/estat_000040371420_tanjun_shukei.xlsx",
        "source_sha256": HO1_TABLES_SHA256,
        "source_file_secondary": "data/v3/heldout/cao2025_kamchatka.json (secondary_statistics, from "
                                 + sec["evacuated_by_prefecture"]["source"][:120] + "...)",
        "licence": LICENCE.format(attr="内閣府（防災担当）「カムチャツカ半島付近の地震に伴う津波に関する住民調査」"),
        "items": {
            "received_warning": {"ja": "問3 津波警報を入手した (直後 + しばらく経ってから)", "n": base,
                                 "count": base - warn["津波警報がでていることは知らなかった"]},
            "received_order": {"ja": "問4 避難指示の情報を入手した", "n": base, "count": order["入手した"]},
            "evacuated": {"ja": "問5 避難した", "n": base, "count": n_ev},
            "evacuated_by_prefecture": {"source": "secondary (Cabinet Office 2025-12-01 material, p. 8)",
                                        "rows": by_pref},
            "mode": {"ja": "附問5-2 避難手段 (複数回答)", "n": n_ev, "car_count": mode["自動車"],
                     "counts": {"walk": mode["徒歩"], "car": mode["自動車"],
                                "motorbike_or_bicycle": mode["オートバイ・自転車"],
                                "car_then_walk": mode[_norm("最初は自動車だったが、途中で道路に乗り捨てて、徒歩で避難した")]}},
            "travel_time": {"ja": "附問5-3 避難先までかかった時間 (open answer, binned by the publisher)",
                            "n": tt["回答数"], "not_remembered": n_ev - tt["回答数"], "bins": bins},
            "congestion_all": {"ja": "附問5-4 渋滞が発生していた (all evacuees)", "n": n_ev,
                               "count": cong["渋滞が発生していた"]},
            "congestion_car": {"source": "secondary (same material, p. 9)", "n": car_cong["n"],
                               "count": car_cong["count"]},
            "start_place": {"ja": "附問5-1 避難を始めた場所", "n": n_ev,
                            "counts": {k: v for k, v in start.items() if k != "回答数"}},
        },
    }


# ---------------------------------------------------------------- scenarios


def car_shifts(census_t18: Path = CENSUS_T18) -> dict[str, float]:
    """[A] Car shift per Kamchatka prefecture: logit of its census car-commuting share minus the logit of the mean of
    Sanriku's three prefectures' shares (the survey screens prefectures, not municipalities, so no in-zone weights)."""
    from .exposure import census_car_share

    cs = census_car_share(census_t18)
    ref = sum(cs[p + "000"] for p in SANRIKU_PREFS) / len(SANRIKU_PREFS)
    return {name: round(float(logit(cs[code + "000"]) - logit(ref)), 4) for name, code in PREFS.items()}


def build_scenarios() -> tuple[dict, dict]:
    aom = json.loads(HO2_SCENARIO.read_text())
    aom["id"] = "seen_aomori2025"
    aom["role"] = ("tuning scenario of the seen off-Aomori 2025 survey: a relabelled copy of HO-2's scenario "
                   "(data/v3/scenarios/ho2_aomori2025.json, SHA-256 " + sha256(HO2_SCENARIO)[:12] + "), zone group "
                   "added for candidate C5")
    for z in aom["zones"]:
        z["group"] = "NE"
    kam = json.loads(HO1_SCENARIO.read_text())
    shifts = car_shifts()
    kam["id"] = "seen_kamchatka_cao2025"
    kam["role"] = ("tuning scenario of the seen Kamchatka 2025 survey: HO-1's zones (data/v3/scenarios/kamchatka2025."
                   "json, SHA-256 " + sha256(HO1_SCENARIO)[:12] + ") with the v3b-1 facts the v3b-2 work assumes")
    kam["assumptions_v3b2"] = {
        "w_std": f"{W_STD_SANRIKU} [A]: Sanriku's zone mix for every prefecture (no strata in the sources)",
        "car_shift": "[A] logit of the prefecture's census car-commuting share (2020 table 18, all municipalities) "
                     "minus the logit of the mean of Hokkaido's, Aomori's and Iwate's shares",
        "dist_shift, t_clear_factor": "0 and 1 [A]: the hazard tiles of exposure v3e-1 do not cover these coasts",
        "group": "NE for Hokkaido and Miyagi, other for Kanagawa and Shizuoka (candidate C5)",
    }
    for z in kam["zones"]:
        code = PREFS[z["name"]]
        z["w_std"] = W_STD_SANRIKU
        z["car_shift"] = shifts[z["name"]]
        z["group"] = "NE" if code in NE_PREFS else "other"
    return aom, kam


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if not a.build:
        ap.error("nothing to do (use --build)")
    _write(OUT_AOM, build_aomori())
    _write(OUT_KAM, build_kamchatka())
    sa, sk = build_scenarios()
    _write(SCEN_AOM, sa)
    _write(SCEN_KAM, sk)
    for p in (OUT_AOM, OUT_KAM, SCEN_AOM, SCEN_KAM):
        print(p.relative_to(DATA_DIR.parents[1]), sha256(p))


if __name__ == "__main__":
    main()

