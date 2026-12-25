"""HO-3 draft (docs/v3/ho3.md): the scenario rule and the model side only; no survey is read."""

import pytest

from tsunamisim_v3 import ho3
from tsunamisim_v3.behaviour import PARAMS_V3B1_PATH, load_params


def test_primary_zone_rule_matches_ho1_ho2_reference():
    z = ho3.zone_from_spec({"name": "Miyagi", "pref": "04", "products": [[3, 2], [180, 1], [600, 0]],
                            "max_intensity": 5})
    assert z.w_std == pytest.approx(ho3.W_STD_DEFAULT)
    assert (z.dist_shift, z.t_clear_factor) == (0.0, 1.0)
    assert z.car_shift == pytest.approx(-0.3903, abs=1e-4)  # as the seen Kamchatka scenario's Miyagi zone
    assert z.group == "NE" and z.shaking and z.order_lag_min == ho3.ORDER_LAG_MIN
    z2 = ho3.zone_from_spec({"name": "Kanagawa", "pref": "14", "products": [[3, 2]], "max_intensity": 3})
    assert z2.group == "other" and not z2.shaking


def test_v3b1_predictions_ignore_shaking():
    p = load_params(PARAMS_V3B1_PATH)
    base = {"name": "Iwate", "pref": "03", "products": [[3, 2], [180, 1], [600, 0]]}
    a = ho3.model_stats([ho3.zone_from_spec({**base, "max_intensity": 5})], p, n_per_zone=3000, seed=1)
    b = ho3.model_stats([ho3.zone_from_spec({**base, "max_intensity": 0})], p, n_per_zone=3000, seed=1)
    assert a == b
    assert 0 < a["S1_evacuated"] < 1 and a["s3_true_edge_min"] == pytest.approx(12.5)
