"""M3 priors: the zone files of two bases, the zone draw, and the zone parameter files (docs/v2/prior.md, "M3 zones")."""
import json
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_v2 import faults, prior

ROOT = Path(__file__).resolve().parents[1]
M3 = ("japan_trench", "cascadia", "aleutians", "tonga_kermadec", "peru_chile")
FAMILY_KEYS = ("magnitude", "slip", "hypocentre", "site_term", "source_error")


def test_zone_files_match_their_parts():
    for zone, parts in faults.ZONE_PARTS.items():
        doc = json.loads(faults.basis_path(faults.zone_basis_name(zone)).read_text())
        assert doc == faults.zone_doc(zone)                      # committed file = rebuilt from the parts
        zb = faults.load_basis(faults.zone_basis_name(zone))
        bs = [faults.load_basis(p) for p in parts]
        assert zb.n == sum(b.n for b in bs) and zb.n_cols == sum(b.n_cols for b in bs)
        assert [u.index for u in zb.sources] == list(range(zb.n))
        assert sorted(g for c in zb.columns for g in c) == list(range(zb.n))
        assert zb.rows_of(0) == bs[0].n_rows and zb.rows_of(zb.n_cols - 1) == bs[1].n_rows
        along = [zb.sources[c[0]].along_km for c in zb.columns]
        assert np.all(np.diff(along) > 0)
        assert abs(zb.col_length_km.sum() - (along[-1] + 0.5 * zb.col_length_km[-1])) < 1e-3


def test_zone_params_are_the_family():
    kk = json.loads((ROOT / "data/v2/prior/kuril_kamchatka_r14.json").read_text())
    for z in M3:
        p = prior.load_params(z)
        assert p["zone"] == z and p["prior_version"].endswith("-0.1")
        for k in FAMILY_KEYS:
            assert p[k] == kk[k], (z, k)
        rs = {k: v for k, v in p["rupture_size"].items() if k != "zone_of_two_bases"}
        assert rs == kk["rupture_size"]
        assert (ROOT / p["basis"]).exists()
        assert ("zone_of_two_bases" in p["rupture_size"]) == (z in faults.ZONE_PARTS)


def test_zone_starts_on_equal_columns_is_the_single_basis_rule():
    pr = prior.Prior.__new__(prior.Prior)
    K, ell = 40, 25.0
    pr.col_length = np.full(K, ell)
    pr.col_cum = np.concatenate([[0.0], np.cumsum(pr.col_length)])
    pr._starts_cache = {}
    for L in (10.0, 30.0, 61.0, 333.0, 980.0, 999.0, 1200.0):
        valid, _ = pr.zone_starts(L)
        n = int(min(K, max(1, round(L / ell))))
        assert valid == [(c0, n) for c0 in range(K - n + 1)], L


@pytest.mark.parametrize("zone", sorted(faults.ZONE_PARTS))
def test_zone_draws(zone):
    zb = faults.load_basis(faults.zone_basis_name(zone))
    params = prior.load_params(zone)
    pr = prior.Prior(params, zb)
    mu = params["slip"]["rigidity_pa"]
    j = zb.parts[0][1].n_cols
    span = 0
    for i in range(300):
        s = pr.scenario(20261219, i)
        assert s == pr.scenario(20261219, i)
        cols = sorted({zb.sources[u].col for u in s.units})
        assert cols == list(range(s.col0, s.col0 + s.n_col))
        for c in cols:                                       # contiguous rows inside each column
            rows = sorted(zb.sources[u].row for u in s.units if zb.sources[u].col == c)
            assert rows == list(range(rows[0], rows[0] + len(rows)))
            assert len(rows) == min(s.n_row, zb.rows_of(c))
        span += cols[0] < j <= cols[-1]
        m0 = sum(mu * zb.sources[u].length_km * zb.sources[u].width_km * 1e6 * x for u, x in zip(s.units, s.slip_m))
        assert abs(m0 / s.m0_nm - 1.0) < 1e-6
        assert s.hypo_unit in s.units
    assert span > 0
    for c in (0, j - 1, j, zb.n_cols - 1):                   # the gate's conditioning on a column
        sc = pr.sample(np.random.Generator(np.random.PCG64([7, c])), mw=8.9, cover_col=c)
        assert sc.col0 <= c < sc.col0 + sc.n_col


def test_kuril_draws_unchanged_by_zone_code():
    kk = prior.Prior(prior.load_params("kuril_kamchatka_r14"), faults.load_basis("kuril_kamchatka_r14"))
    assert not kk.zone_mode
    s = kk.scenario(20261219, 0)
    assert s.n_col * s.n_row == len(s.units)


def test_zero_heights_are_censored_below_half_a_centimetre():
    """Revision 2026-12-21 (docs/v2/prior.md, "M3 re-runs"): an NCEI 0.0 m height is censored below 0.005 m, PIT =
    F(0.005) / 2; a positive height keeps the share-below rule; --uncensored keeps the earlier rule."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("v2_prior", ROOT / "scripts" / "v2_prior.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.ZERO_CENSOR_M == 0.005
    draws = np.array([0.001, 0.002, 0.004, 0.005, 0.006, 0.01, 0.02, 0.03])
    assert m.pit_of(draws, 0.0, True) == ((3 + 0.5) / 8 / 2, True)           # F(0.005) with the tie halved, / 2
    assert m.pit_of(draws, 0.0, False) == (0.0, False)                         # the earlier rule: PIT 0
    assert m.pit_of(draws, 0.01, True) == ((5 + 0.5) / 8, False)               # a positive height is not censored
    assert m.pit_of(np.full(10, 0.001), 0.0, True) == (0.5, True)             # all draws below: the mid-PIT is 0.5
    assert m.pit_of(np.full(10, 0.02), 0.0, True) == (0.0, True)              # all draws above: still 0
    # only the Aleutians and Tonga-Kermadec records hold zero heights; the passing zones' gates cannot change
    zeros = {}
    for z in ("kuril_kamchatka",) + M3:
        rec = json.loads((ROOT / f"data/v2/prior/ncei_{z}.json").read_text())
        zeros[z] = sum(o["obs_m"] == 0.0 for e in rec["events"] for k in ("darts", "hawaii") for o in e[k])
    assert zeros == {"kuril_kamchatka": 0, "japan_trench": 0, "cascadia": 0, "aleutians": 5, "tonga_kermadec": 2,
                     "peru_chile": 0}
