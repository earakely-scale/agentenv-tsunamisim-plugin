"""The Tier-2 gate's power analysis of V2's calibration rule G2 (scripts/v2_tier2_gate.py)."""

import importlib.util
import math
from pathlib import Path

spec = importlib.util.spec_from_file_location("v2_tier2_gate",
                                              Path(__file__).resolve().parents[1] / "scripts" / "v2_tier2_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def test_g2_readings_match_the_analytic_rates_and_trade_as_expected():
    r = gate.v2rule_modes_power([75], draws=40_000)["75"]
    # per zone: the product over zones and deciles of P(|N(0, se)| <= max(0.03, 3 se))
    f = math.sqrt(gate.SBC_N0 / 75)
    exact = 1.0
    for v in gate.SBC_DECILE_SE.values():
        for s in v:
            s = max(s, 1e-4) * f
            t = max(gate.SBC_TOL, 3 * s)
            exact *= 2 * gate._phi(t / s) - 1
    assert abs(r["p_pass_calibrated"]["per_zone"] - exact) < 0.01
    # the pooled table agrees with the analytic pooled rule
    assert abs(r["p_pass_calibrated"]["pooled"] - gate.v2rule_power([75])["75"]["p_pass_calibrated"]) < 0.01
    # the proposal adds a per-zone condition, so it never passes more often than the pooled table alone
    assert r["p_pass_calibrated"]["proposal"] <= r["p_pass_calibrated"]["pooled"]
    # a miss in one zone: judged per zone it is seen far more often than diluted in the five zones' table
    assert r["power_one_zone_0.10"]["per_zone"] > 2 * r["power_one_zone_0.10"]["pooled"]
