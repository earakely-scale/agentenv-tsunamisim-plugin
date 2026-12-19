"""V2 fault basis (Kuril-Kamchatka unit sources on Slab2): the committed basis, its gate, geometry and determinism."""

import itertools
import json

import numpy as np
import pytest

from tsunamisim_v2 import faults


@pytest.fixture(scope="module")
def basis():
    return faults.load_basis("kuril_kamchatka")


def test_committed_basis_shape_and_index(basis):
    assert basis.n == basis.n_rows * basis.n_cols == 602
    assert (basis.n_rows, basis.n_cols) == (7, 86)
    for k, u in enumerate(basis.sources):
        assert u.index == k == basis.index(u.row, u.col)     # column-major: row fastest


def test_committed_gate_passes():
    chk = json.loads((faults.REPO_ROOT / "data" / "v2" / "faults" / "kuril_kamchatka_check.json").read_text())
    assert chk["pass"] is True
    assert chk["worst_km"] <= 2.0


def test_sources_are_about_25_km_and_span_5_to_60_km(basis):
    L = np.array([u.length_km for u in basis.sources])
    W = np.array([u.width_km for u in basis.sources])
    assert 22 < np.median(L) < 28 and 22 < np.median(W) < 28
    tops = np.array([min(c[2] for c in u.corners) for u in basis.sources])
    bots = np.array([max(c[2] for c in u.corners) for u in basis.sources])
    assert tops.min() >= 5.0 - 1e-6
    assert abs(bots.max() - 60.0) < 0.5
    for u in basis.sources:
        zs = [c[2] for c in u.corners]
        assert min(zs) - 1e-6 <= u.depth_km <= max(zs) + 1e-6
        assert 0.0 < u.dip < 60.0 and u.rake == 90.0


def test_rows_go_down_dip_and_columns_along_strike(basis):
    for c in range(basis.n_cols):
        d = [basis.sources[basis.index(r, c)].depth_km for r in range(basis.n_rows)]
        assert all(b > a for a, b in itertools.pairwise(d))
    lat0 = [basis.sources[basis.index(3, c)].lat for c in range(basis.n_cols)]
    assert lat0[0] < 42.5 and lat0[-1] > 54.0      # Hokkaido to the Commander Islands


def test_corners_match_the_rectangle(basis):
    for u in basis.sources:
        tl, tr, br, bl = (np.array(c) for c in u.corners)
        top = float(faults.gc_km(tl[0], tl[1], tr[0], tr[1]))
        bot = float(faults.gc_km(bl[0], bl[1], br[0], br[1]))
        assert abs(0.5 * (top + bot) - u.length_km) < 1.6


def test_subfaults(basis):
    sl = np.arange(basis.n, dtype=float)
    sf = faults.subfaults(basis, sl)
    assert len(sf) == basis.n and sf[5].slip_m == 5.0 and sf[5].lat == basis.sources[5].lat
    assert all(s.slip_m == 1.0 for s in faults.subfaults(basis.sources[:3]))


def test_rebuild_from_slab2_is_byte_identical(tmp_path):
    cfg = faults.KURIL_KAMCHATKA
    try:
        faults.verify_slab_pins(cfg)
    except (FileNotFoundError, OSError):
        pytest.skip("Slab2 files not under raw/v2/slab2")
    slab = faults.load_slab(cfg, "dep")
    b = faults.build_basis(slab, cfg)
    out = tmp_path / "b.json"
    faults.write_basis(b, out)
    assert out.read_bytes() == faults.basis_path(cfg.zone).read_bytes()
