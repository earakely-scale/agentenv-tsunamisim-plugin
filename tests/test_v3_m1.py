"""V3 M1 and M2 model pieces: warning grammars (products.py), municipal order rules (municipal.py), the v3b-1 order
rule and the CTM queue in behaviour.py, and v3b-0's arrays staying bit-identical."""

import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_core.products import level_matrix
from tsunamisim_core.scoring import minute_grid
from tsunamisim_v3 import behaviour as B
from tsunamisim_v3 import municipal as M
from tsunamisim_v3 import products as P

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ products.py


def test_region_of_zones():
    zones = json.loads((ROOT / "data" / "v1" / "zones.json").read_text())
    regions = {z["zone_id"]: P.region_of(z) for z in zones}
    assert regions["JP-SANRIKU"] == "JP" and regions["HI-HONOLULU"] == "US" and regions["GU-APRA"] == "US"
    assert regions["AS-PAGOPAGO"] == "US"
    assert sum(r == "JP" for r in regions.values()) == 4
    assert sum(r == "US" for r in regions.values()) == 7


def test_jp_grammar_names_bands_and_word_form():
    tl = P.public_timeline([(3.0, 1), (10.0, 2), (40.0, 3), (300.0, 2), (600.0, 0)], "JP",
                           forecast_m={40.0: 7.5})
    assert [p.name for p in tl] == ["津波注意報", "津波警報", "大津波警報", "津波警報", "解除"]
    assert [p.kind for p in tl] == ["issue", "upgrade", "upgrade", "downgrade", "cancel"]
    assert [p.height_band for p in tl] == ["1m", "3m", "10m", "3m", None]
    assert [p.evac_area for p in tl] == ["seaward", "standard", "max_class", "standard", "none"]
    worded = P.public_timeline([(3.0, 3), (30.0, 2)], "JP", word_form_first=True)
    assert worded[0].height_band == "巨大" and worded[1].height_band == "3m"
    assert P.public_timeline([(3.0, 1)], "JP", word_form_first=True)[0].height_band == "1m"  # no word form
    assert P.jp_band(3, 12.0) == "10m超" and P.jp_band(3, 1.0) == "5m" and P.jp_band(2, 0.1) == "3m"


def test_cell_broadcast_only_on_issue_of_a_warning():
    jp = P.public_timeline([(3.0, 1), (10.0, 2), (40.0, 3), (300.0, 1), (310.0, 2), (600.0, 0)], "JP")
    assert [p.cell_broadcast for p in jp] == [False, True, False, False, True, False]
    us = P.public_timeline([(3.0, 3), (30.0, 2), (60.0, 0)], "US")
    assert [p.cell_broadcast for p in us] == [True, False, False]
    assert [p.name for p in us] == ["Tsunami Warning", "Tsunami Warning", "Cancellation"]
    assert us[0].evac_area == "max_class"
    intl = P.public_timeline([(3.0, 3)], "INTL")
    assert not intl[0].cell_broadcast
    with pytest.raises(ValueError):
        P.public_timeline([(3.0, 4)], "JP")


def test_level_changes_follow_v1_level_matrix():
    """The zone's level at every scored minute from level_changes equals V1's level_matrix."""
    rng = np.random.default_rng(3)
    origin = 1_000_000_000.0
    t0, hz = origin + 180.0, origin + 6 * 3600.0
    grid = minute_grid(t0, hz)
    zids = ["A", "B", "C"]
    for _ in range(200):
        prods = []
        for j in range(int(rng.integers(0, 7))):
            t = float(rng.choice([t0 - 300.0, t0, float(rng.uniform(t0, hz + 300.0))]))
            ks = rng.choice(zids, size=int(rng.integers(1, 4)), replace=False)
            prods.append({"seq": j, "t": round(t), "levels": {str(k): int(rng.integers(0, 4)) for k in ks}})
        lm = level_matrix(prods, zids, grid)
        for i, z in enumerate(zids):
            ch = P.level_changes(prods, z, origin, t_from=t0, t_until=hz)
            lv = np.zeros(grid.size, dtype=int)
            for tm, level in ch:
                lv[grid >= origin + tm * 60.0 - 1e-6] = level
            assert np.array_equal(lv, lm[i]), (prods, z, ch)
            assert all(a[1] != b[1] for a, b in zip([(0, 0), *ch], ch, strict=False))


# ------------------------------------------------------------------ municipal.py


def test_municipal_counts_and_shares():
    for lv, d in M.PRESET.items():
        assert sum(d.values()) == M.N_QUESTIONNAIRE, lv
    assert M.AREA_STD[1] == pytest.approx(28 / 248)
    assert M.AREA_EXT[2] == pytest.approx(101 / 184)
    assert M.AREA_STD[2] == M.AREA_STD[3] == M.AREA_EXT[3] == 1.0
    for d in (M.LIFT_WARNING_END, M.NARROW_AT_DOWNGRADE, M.LIFT_ADVISORY_END):
        assert sum(d["bins"]) + d.get("earlier", 0) == d["n"]
    assert sum(M.LALERT_ISSUE["bins"]) == M.LALERT_ISSUE["n"]
    r6 = M.FDMA_REPORT6
    assert r6["municipalities"] == r6["cities"] + r6["towns"] + r6["villages"] == 219
    assert r6["people"] == 1996154


def test_lag_quantiles_are_monotone_and_match_the_bins():
    u = np.linspace(0, 1, 10001)
    for d in (M.LIFT_WARNING_END, M.NARROW_AT_DOWNGRADE, M.LIFT_ADVISORY_END):
        q = M.lag_quantile(u, d)
        assert np.all(np.diff(q) >= -1e-12)
        assert q.min() >= 0.0 and q.max() <= M.LIFT_BIN_EDGES[-1]
        share_le15 = (d.get("earlier", 0) + d["bins"][0]) / d["n"]
        assert np.mean(q <= 15.0) == pytest.approx(share_le15, abs=2e-3)
    assert np.mean(M.lag_quantile(u, M.LIFT_WARNING_END) == 0.0) == pytest.approx(6 / 115, abs=2e-3)


def test_receipt_given_cover_preserves_the_in_zone_cover():
    for w in (0.2, 0.33, 0.7, 1.0):
        for lv in (2, 3):
            g = M.receipt_given_cover(0.5, w, lv)
            mix = w * M.RULES["JP"].area_std[lv] + (1 - w) * M.RULES["JP"].area_ext[lv]
            assert g * mix == pytest.approx(0.5)
    with pytest.raises(ValueError):
        M.receipt_given_cover(0.5, 0.0, 2, M.RULES["US"])  # US extended zone: no order at level 2


# ------------------------------------------------------------------ behaviour.py, v3b-1 pieces


def _digest(res: B.SimResult) -> str:
    h = hashlib.sha256()
    for f in ("evac", "t_decide", "t_depart", "p_car", "car", "link_delay_min", "t_arrive", "t_return",
              "stood_down", "queue_vehicle_hours"):
        a = np.asarray(getattr(res, f), dtype=float)
        h.update(f.encode())
        h.update(np.nan_to_num(np.round(a, 6), nan=-1e9, posinf=1e18).tobytes())
    return h.hexdigest()


# Digests of v3b-0's arrays from the committed v3b-0 code (origin/v3-start aa913bcf), n = 5000, seed 11.
V3B0_DIGESTS = {
    "sanriku2026": "403b44d970d713b03d324b19aefca20514752b121278dd1bde51288a87ce7427",
    "shingu2025": "2e414db94c85ecdd1e330f37ef23f717718824a587b3d843f8c3ac89d5e2b64e",
    "kamchatka2025": "0bbf515c3f89488b3c0788e88b7295556bfa66b8912b25583fbc7330d84c5796",
}


@pytest.mark.parametrize("scenario", sorted(V3B0_DIGESTS))
def test_v3b0_arrays_unchanged(scenario):
    p = B.load_params(B.PARAMS_PATH)
    res = B.simulate(B.load_scenario(B.SCENARIO_DIR / f"{scenario}.json"), p, 5000, 11)
    assert _digest(res) == V3B0_DIGESTS[scenario]


def _zone(**kw):
    base = {"name": "z", "weight": 1.0, "products": ((10.0, 2), (400.0, 0)), "region": "JP", "w_std": 0.33}
    base.update(kw)
    return B.Zone(**base)


def test_municipal_rule_keeps_the_average_in_zone_order_receipt():
    p0 = B.load_params(B.PARAMS_PATH)
    g2 = M.receipt_given_cover(p0.cover[2], 0.33, 2)
    p1 = replace(p0, order_rule="municipal-1", order_receipt=(0.0, g2, g2, p0.cover[3]))
    r = B.simulate([_zone()], p1, 40000, 5)
    assert r.order_held.mean() == pytest.approx(p0.cover[2], abs=0.01)
    assert r.order_held[r.std].mean() == pytest.approx(g2, abs=0.012)
    assert r.order_held[~r.std].mean() == pytest.approx(g2 * M.AREA_EXT[2], abs=0.012)
    assert r.std.mean() == pytest.approx(0.33, abs=0.01)


def test_municipal_orders_need_information_even_for_us_advisories():
    """Order receipt implies information: under a US advisory (reach 0.5) the receipt is capped at reach."""
    p0 = B.load_params(B.PARAMS_PATH)
    p1 = replace(p0, order_rule="municipal-1", order_receipt=(0.0, 0.9, 0.9, 0.9))
    r = B.simulate([_zone(products=((10.0, 1),), region="US", w_std=1.0)], p1, 40000, 5)
    assert r.order_held.mean() <= p0.reach_adv_us * M.AREA_STD[1] + 0.01


def test_municipal_lifts_follow_downgrades_and_known_order_times():
    z = _zone(products=((10.0, 3), (200.0, 1), (500.0, 0)))
    ev = B._events_municipal(z, 4)
    kinds = [(round(t, 3), k) for t, k, _, _ in ev]
    assert (10.0 + z.order_lag_min, "order") in kinds
    lifts = [t for t, k, _, pl in ev if k == "lift" and pl[1] == 200.0]
    assert len(lifts) == 4 and min(lifts) >= 200.0 and max(lifts) <= 200.0 + M.LIFT_BIN_EDGES[-1]
    known = _zone(order_times=((146.0, 2),))
    ev2 = B._events_municipal(known, 4)
    assert [t for t, k, _, _ in ev2 if k == "order"] == [146.0]


def test_ctm_with_one_cell_and_ample_storage_is_close_to_the_point_queue():
    p0 = B.load_params(B.PARAMS_PATH)
    zs = B.load_scenario(B.SCENARIO_DIR / "sanriku2026.json")
    a = B.simulate(zs, p0, 20000, 7)
    b = B.simulate(zs, replace(p0, queue="ctm", ctm_cells=1, ctm_storage=1e6), 20000, 7)
    ok = a.evac & a.car
    da, db = a.link_delay_min[ok], b.link_delay_min[ok]
    assert np.array_equal(a.evac, b.evac)
    assert db.mean() == pytest.approx(da.mean(), rel=0.1, abs=0.5)


def test_ctm_under_heavy_load_is_bounded_by_its_exit():
    """With the exit binding (US shadow load), the CTM's delays stay those of a 1-unit-per-minute exit: close to the
    point queue, and no evacuee leaves after the link has cleared (the cumulative-curve times cannot run away)."""
    p0 = replace(B.load_params(B.PARAMS_PATH), order_rule="v3b-0")
    z = B.Zone(name="X", weight=1.0, products=((3.0, 2),), region="US", w_std=1.0, t_clear_factor=2.3)
    a = B.simulate([z], p0, 20000, 0)
    b = B.simulate([z], replace(p0, queue="ctm"), 20000, 0)
    ok = a.evac & a.car
    da, db = a.link_delay_min[ok], b.link_delay_min[ok]
    assert db.mean() == pytest.approx(da.mean(), rel=0.05)
    assert db.max() <= 1.05 * da.max()


def test_ctm_tighter_storage_never_shortens_mean_delay():
    p0 = replace(B.load_params(B.PARAMS_PATH), queue="ctm")
    zs = B.load_scenario(B.SCENARIO_DIR / "sanriku2026.json")
    means = []
    for s in (1e6, 1.0, 0.25, 0.05):
        r = B.simulate(zs, replace(p0, ctm_storage=s), 20000, 7)
        means.append(float(np.nanmean(r.link_delay_min[r.evac & r.car])))
    assert all(b >= a - 0.05 for a, b in itertools.pairwise(means)), means


def test_zone_covariates_apply_under_every_rule():
    p0 = B.load_params(B.PARAMS_PATH)
    base = B.simulate([_zone()], p0, 20000, 3)
    shifted = B.simulate([_zone(car_shift=1.0)], p0, 20000, 3)
    far = B.simulate([_zone(dist_shift=0.5)], p0, 20000, 3)
    slow = B.simulate([_zone(t_clear_factor=3.0)], p0, 20000, 3)
    assert shifted.p_car.mean() > base.p_car.mean()
    assert np.array_equal(shifted.evac, base.evac)
    assert np.median(far.walk_min) > np.median(base.walk_min)
    car = base.evac & base.car
    assert np.nanmean(slow.link_delay_min[car]) > np.nanmean(base.link_delay_min[car])


def test_warning_hold_keeps_evacuees_away_while_their_warning_is_in_force():
    """Decision B2: under "warning-hold" nobody who holds a warning returns before receiving the downgrade that ends
    it, and with no downgrade nobody returns; departures and arrivals are those of the dwell rule."""
    p0 = replace(B.load_params(B.PARAMS_PATH), order_rule="municipal-1", order_receipt=(0.0, 0.3, 0.3, 0.5))
    ph = replace(p0, return_rule="warning-hold")
    z = _zone(products=((10.0, 2), (300.0, 1), (900.0, 0)), w_std=1.0)
    a = B.simulate([z], p0, 20000, 11)
    h = B.simulate([z], ph, 20000, 11)
    ev = h.evac
    assert np.array_equal(a.evac, h.evac) and np.array_equal(a.t_arrive, h.t_arrive, equal_nan=True)
    assert (a.t_return[ev] < 300.0).mean() > 0.1  # the dwell rule sends people home during the warning
    assert (h.t_return[ev] > 300.0).all()  # everyone informed held the warning from minute 10
    assert (h.t_return[ev] >= a.t_return[ev] - 1e-9).all()
    held = B.simulate([_zone(products=((10.0, 2),), w_std=1.0)], ph, 20000, 11)
    assert held.evac.any() and np.isinf(held.t_return[held.evac]).all()
    with pytest.raises(ValueError):
        B.simulate([z], replace(p0, return_rule="fatigue"), 100, 0)
