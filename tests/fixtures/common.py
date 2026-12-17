"""Shared helpers for the core tests: the SYNTHETIC fixture's data root and the stub forecast engine."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))

FIXTURE_ROOT = HERE / "data" / "v1"
STUB_FORECAST = str(HERE / "stub_forecast.py")
EID = "2099-01-01-synthetic"
# The fixture's tests were written for the truth-based horizon and the 5-min merge window; the shipped defaults are
# the fixed 24 h horizon and a 10-min merge (tests/test_session.py::test_fixed_horizon_default covers those).
SETTINGS = {"forecast_module": STUB_FORECAST, "horizon_mode": "truth", "merge_s": 300}


def session(**over):
    from tsunamisim_core.session import Session

    return Session(EID, FIXTURE_ROOT, {**SETTINGS, **over})
