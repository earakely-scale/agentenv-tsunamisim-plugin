"""v3b-2 work: the seen surveys as labelled tuning data, the candidates' terms, and the leave-one-survey-out harness."""

import builtins
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from tsunamisim_v3 import behaviour as B
from tsunamisim_v3 import calibrate as C
from tsunamisim_v3 import loso as L
from tsunamisim_v3 import seen as S

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- seen surveys


def test_seen_files_rebuild_from_the_pinned_tables():
    assert json.loads(S.OUT_AOM.read_text()) == json.loads(json.dumps(S.build_aomori(), ensure_ascii=False))
    assert json.loads(S.OUT_KAM.read_text()) == json.loads(json.dumps(S.build_kamchatka(), ensure_ascii=False))
    sa, sk = S.build_scenarios()
    assert json.loads(S.SCEN_AOM.read_text()) == sa
    assert json.loads(S.SCEN_KAM.read_text()) == sk


def test_seen_statistics_match_the_failed_runs():
    a = json.loads(S.OUT_AOM.read_text())["items"]
    assert (a["evacuated"]["count"], a["evacuated"]["n"]) == (114, 332)
    assert a["mode"]["car_count"] == 89 and a["congestion_all"]["count"] == 44
    assert a["travel_time"]["n"] == 91 and a["travel_time"]["bins"][0]["count"] == 50
    k = json.loads(S.OUT_KAM.read_text())["items"]
    assert (k["evacuated"]["count"], k["evacuated"]["n"]) == (1012, 4300)
    assert k["mode"]["car_count"] == 560 and k["congestion_all"]["count"] == 316
    assert k["travel_time"]["bins"][0]["count"] == 486 and k["travel_time"]["n"] == 784
    assert k["received_order"]["count"] == 2667 and a["received_order"]["count"] == 220
    for d in (json.loads(S.OUT_AOM.read_text()), json.loads(S.OUT_KAM.read_text())):
        assert d["role"].startswith("SEEN tuning data") and "never a" in d["role"]


def test_frozen_held_out_files_are_untouched():
    from tsunamisim_v3 import ho2
    assert C.sha256(ho2.SCENARIO) == ho2.SCENARIO_SHA256
    assert C.sha256(ho2.TABLES) == ho2.TABLES_SHA256
    assert C.sha256(S.HO1_TABLES) == S.HO1_TABLES_SHA256


def test_guard_refuses_held_out_frozen_and_ho3_paths():
    for rel in ("data/v3/heldout/cao2025_kamchatka.json", "data/v3/scenarios/kamchatka2025.json",
                "data/v3/scenarios/ho2_aomori2025.json", "data/v3/ho3/anything.json", "data/v3/tuning/ho3_x.json"):
        with pytest.raises(PermissionError):
            C.read_json(ROOT / rel)
    C.read_json(S.OUT_KAM)  # the seen copies are readable
    C.read_json(S.SCEN_KAM)


def test_loso_never_opens_held_out_or_ho3_material(monkeypatch):
    opened = []
    real_open, real_text = builtins.open, Path.read_text

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)

    def spy_text(self, *a, **k):
        opened.append(str(self))
        return real_text(self, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(Path, "read_text", spy_text)
    sv = L.load_surveys()
    L.fit("C5", ["sanriku2026", "seen_aomori2025", "shingu2025"], n=1500, maxiter=2, surveys=sv)
    assert opened
    bad = ("heldout", "ho2_", "/ho2/", "ho3", "kamchatka2025.json")
    assert not [s for s in opened if any(b in s for b in bad)], opened


# ---------------------------------------------------------------- candidate terms


def _zone(**kw):
    return B.Zone(name="z", weight=1.0, products=((3.0, 2), (240.0, 1), (1440.0, 0)), w_std=0.32, **kw)


def _s1(p, **kw):
    return float(B.simulate([_zone(**kw)], p, n_per_zone=20000, seed=3).evac.mean())


def test_candidate_terms_default_to_v3b1():
    p = B.load_params(B.PARAMS_V3B1_PATH)
    assert (p.beta_shake, p.beta_other, p.t_access_min) == (0.0, 0.0, 0.0)
    r0 = B.simulate([_zone(shaking=True, group="other")], p, n_per_zone=5000, seed=1)
    r1 = B.simulate([_zone(shaking=True, group="other")],
                    replace(p, beta_shake=0.0, beta_other=0.0, t_access_min=0.0), n_per_zone=5000, seed=1)
    assert (r0.evac == r1.evac).all()


def test_beta_shake_and_beta_other_act_only_where_they_apply():
    p = B.load_params(B.PARAMS_V3B1_PATH)
    base = _s1(p)
    assert _s1(replace(p, beta_shake=0.5)) == base  # no shaking felt
    assert _s1(replace(p, beta_shake=0.5), shaking=True) > _s1(p, shaking=True) + 0.03
    assert _s1(replace(p, beta_other=-0.5), group="NE") == base
    assert _s1(replace(p, beta_other=-0.5), group="other") < base - 0.03


def test_access_offset_lengthens_reported_trips():
    p = B.load_params(B.PARAMS_V3B1_PATH)
    res = B.simulate([_zone()], p, n_per_zone=5000, seed=2)
    e = B.true_edge(10, True)
    lo = B.person_report_probs(res, replace(p, t_access_min=5.0), [e])
    hi = B.person_report_probs(res, p, [e])
    assert (lo["w"] * lo["below"][0]).sum() < (hi["w"] * hi["below"][0]).sum()


# ---------------------------------------------------------------- harness


def test_surveys_assemble_their_statistics():
    sv = L.load_surveys()
    assert set(sv) == set(L.SURVEYS)
    k = sv["seen_kamchatka_cao2025"]
    assert sum(c for _, c, _ in k.s1_cells) == 1012 and sum(n for _, _, n in k.s1_cells) == 4300
    assert [z.group for z in k.zones] == ["NE", "NE", "other", "other"] and not k.shaking
    assert {kind: (c, n) for kind, c, n in k.cong} == {"car": (202, 560), "noncar": (114, 452)}
    assert sv["seen_aomori2025"].shaking and sv["sanriku2026"].shaking and not sv["shingu2025"].shaking
    assert sv["sanriku2026"].s3[1] == 90 and sv["seen_aomori2025"].s3 == (50, 91)
    assert L.S3_EDGE == 12.5
    assert L.sanriku_ratio(C.read_json(L.TUNING_DIR / "sanriku2026.json")) == pytest.approx(0.2953, abs=1e-3)


def test_compare_detects_only_improvements_beyond_noise():
    def cells(preds):
        out = [{"survey": f"s{i}", "stat": "S1", "pred": p, "obs": 30.0, "se": 2.0, "bar": 7.0, "n": 300}
               for i, p in enumerate(preds)]
        L.score(out)
        return out

    tau = {"S1": 0.0, "S2": 0.0, "S3": 0.0, "S4": 0.0}
    ref = cells([38.0, 39.0, 37.0])
    assert L.compare(ref, cells([31.0, 30.0, 29.0]), tau)["clear"]
    # a reference about right: a candidate that happens to land closer is within noise
    assert not L.compare(cells([31.0, 29.0, 30.5]), cells([30.5, 29.5, 30.2]), tau)["clear"]
    assert not L.compare(ref, cells([31.0, 30.0, 29.0]), {**tau, "S1": 20.0})["clear"]  # large between-event SD
    assert not L.compare(cells([30.0, 30.0, 30.0]), cells([33.0, 34.0, 32.0]), tau)["clear"]


def test_pass_probability_bounds():
    shares = {"S1": 0.3, "S2": 0.7, "S3": 0.6, "S4": 0.35}
    zero = {s: 0.0 for s in L.STATS}
    big = L.pass_probability({}, 0.3, 0.7, tau_only=zero, shares=shares, bases=(100000,))
    assert big[100000]["p_all"] == pytest.approx(1.0, abs=1e-3)
    small = L.pass_probability({}, 0.3, 0.7, tau_only=zero, shares=shares, bases=(332,))
    assert 0.6 < small[332]["p_all"] < 0.95
    errs = {s: [(15.0, 2.0), (16.0, 2.0)] for s in L.STATS}
    assert L.pass_probability(errs, 0.3, 0.7, shares=shares, bases=(332,))[332]["p_all"] < 0.05
    assert math.isfinite(L.dl_tau_points([(121, 464), (114, 332)]))
