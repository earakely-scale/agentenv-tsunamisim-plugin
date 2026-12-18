"""V2 M1 tide-gauge site factors fitted leave-one-event-out, and Aida K / kappa on the held-out events."""

import math
import random

import pytest

from tsunamisim_v2 import sitefactor

TRUE = {"g:hilo": 2.0, "g:kahului": 1.5, "g:valpo": 0.5, "g:coquimbo": 0.8}
REGION = {"g:hilo": "USA-HAWAII", "g:kahului": "USA-HAWAII", "g:valpo": "CHILE", "g:coquimbo": "CHILE",
          "g:lonely": "TONGA"}


def pairs_exact():
    """Every gauge in several events, observed = true site factor x modelled amplitude."""
    out = []
    for k, ev in enumerate(("e1", "e2", "e3", "e4")):
        for g, f in TRUE.items():
            mod = 0.7 + 0.15 * k + 0.05 * len(g)
            out.append({"event": ev, "gauge": g, "obs": f * mod, "mod": mod})
    return out


def test_loeo_recovers_exact_site_factors_and_aida_is_perfect():
    res = sitefactor.loeo_factors(pairs_exact(), REGION)
    for p in res:
        assert p["factor_level"] == "gauge" and p["factor_n"] == 3
        assert p["factor"] == pytest.approx(TRUE[p["gauge"]], rel=1e-12)
    a = sitefactor.gate_aida(res)
    assert a["K"] == pytest.approx(1.0) and a["kappa"] == pytest.approx(1.0)
    raw = sitefactor.gate_aida(res, corrected=False)
    assert raw["K"] != pytest.approx(1.0) and raw["kappa"] > 1.3


def test_held_out_event_never_enters_its_own_factor():
    base = sitefactor.loeo_factors(pairs_exact(), REGION)
    changed = [dict(p, obs=p["obs"] * 10.0) if p["event"] == "e2" else p for p in pairs_exact()]
    res = sitefactor.loeo_factors(changed, REGION)
    for a, b in zip(base, res, strict=True):
        if a["event"] == "e2":
            assert a["factor"] == pytest.approx(b["factor"], rel=1e-12)   # unchanged for e2 itself
        else:
            assert a["factor"] != pytest.approx(b["factor"], rel=1e-3)    # but the other events see it


def test_fallbacks_region_then_global_and_fit_floor():
    pairs = pairs_exact()
    # a Hawaii gauge seen in only one event: region factor (geometric mean of the other Hawaii gauges' pairs)
    pairs.append({"event": "e1", "gauge": "g:new-hawaii", "obs": 1.0, "mod": 0.5})
    region = dict(REGION, **{"g:new-hawaii": "USA-HAWAII"})
    # a gauge with no regional company: global factor
    pairs.append({"event": "e3", "gauge": "g:lonely", "obs": 0.9, "mod": 0.9})
    # small observed amplitudes never enter a fit (but are still corrected)
    pairs.append({"event": "e4", "gauge": "g:hilo", "obs": 0.1, "mod": 1.0})
    res = sitefactor.loeo_factors(pairs, region)
    by = {(p["event"], p["gauge"]): p for p in res}
    p = by[("e1", "g:new-hawaii")]
    assert p["factor_level"] == "region" and p["factor_n"] == 6           # e2-e4 at hilo and kahului
    assert p["factor"] == pytest.approx(math.sqrt(2.0 * 1.5), rel=1e-12)
    p = by[("e3", "g:lonely")]
    assert p["factor_level"] == "global"
    assert p["factor_n"] == sum(1 for q in pairs if q["event"] != "e3" and q["obs"] >= sitefactor.FIT_MIN_H2)
    assert by[("e1", "g:hilo")]["factor"] == pytest.approx(2.0, rel=1e-12)  # the 0.1 m pair is not in the fit
    assert by[("e4", "g:hilo")]["mod_corr"] == pytest.approx(2.0, rel=1e-12)


def test_aida_drops_non_positive_pairs():
    a = sitefactor.aida([1.0, 2.0, 0.5], [1.0, 0.0, 0.5])
    assert a["n"] == 2 and a["n_dropped"] == 1 and a["K"] == pytest.approx(1.0)


def test_site_term_spread_exact_and_unbiased():
    pairs = [{"gauge": "A", "obs": 1.0, "mod": 1.0}, {"gauge": "A", "obs": math.e, "mod": 1.0},
             {"gauge": "B", "obs": 0.5, "mod": 1.0},                       # one pair: no spread information
             {"gauge": "A", "obs": 0.1, "mod": 1.0}]                       # below the floor: ignored
    st = sitefactor.site_term_spread(pairs)
    assert st["sigma_log"] == pytest.approx(math.sqrt(0.5)) and st["dof"] == 1 and st["n_gauges"] == 1
    assert st["loeo_sigma"] == pytest.approx(1.0)                          # n/(n-1) = 2 times the deviations
    rng = random.Random(5)
    big = []
    for g in range(400):
        f = math.exp(rng.gauss(0.0, 1.0))
        for e in range(rng.choice((2, 2, 3, 5))):
            big.append({"gauge": f"g{g}", "obs": 1.0, "mod": 1.0 / (f * math.exp(rng.gauss(0.0, 0.4)))})
    st = sitefactor.site_term_spread(big)
    assert st["sigma_log"] == pytest.approx(0.4, rel=0.06)                 # the fixed factor f drops out
    assert st["loeo_sigma"] > 1.15 * st["sigma_log"]   # LOEO: E r^2 = n/(n-1) sigma^2, so its raw spread overstates


def test_site_term_spread_twoway_separates_event_effects():
    rng = random.Random(11)
    events = {f"e{e}": rng.gauss(0.0, 0.6) for e in range(12)}            # event-wide (source) errors
    pairs = []
    for g in range(60):
        f = rng.gauss(0.0, 1.0)
        for e in rng.sample(sorted(events), rng.choice((2, 3, 4, 6))):
            x = f + events[e] + rng.gauss(0.0, 0.3)
            pairs.append({"gauge": f"g{g}", "event": e, "obs": 1.0, "mod": math.exp(-x)})
    two = sitefactor.site_term_spread_twoway(pairs)
    one = sitefactor.site_term_spread(pairs)
    assert two["sigma_eps"] == pytest.approx(0.3, rel=0.12)
    assert two["event_sd"] == pytest.approx(0.6, rel=0.35)
    assert one["sigma_log"] > 0.5                                          # one-way: event errors included
