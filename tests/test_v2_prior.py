"""V2 Tier-1 prior: magnitude law, rupture size, slip field, hypocentre, determinism, site term."""

import math

import numpy as np
import pytest

from tsunamisim_v2 import faults, prior


@pytest.fixture(scope="module")
def pr():
    return prior.Prior(prior.load_params("kuril_kamchatka"), faults.load_basis("kuril_kamchatka"))


def test_params_are_versioned_in_one_file():
    p = prior.load_params("kuril_kamchatka")
    assert p["prior_version"].startswith("v2-prior-kk-")
    assert p["magnitude"]["mw_min"] == 7.5 and p["magnitude"]["mw_max"] == 9.3
    assert p["site_term"]["sigma_ln"] == 0.38
    assert abs(math.log10(p["magnitude"]["corner_moment_nm"]) - (1.5 * 9.58 + 9.05)) < 1e-12
    assert "source_error" in p


def test_bessel_k1_against_tabulated_values():
    x = np.array([0.1, 0.5, 1.0, 2.0, 2.5, 5.0])
    ref = np.array([9.853844780870606, 1.656441120003301, 0.601907230197235, 0.139865881816522,
                    0.073890816347848, 0.004044613445452])
    assert np.max(np.abs(prior.bessel_k1(x) / ref - 1)) < 1e-6
    assert prior.von_karman_h1(np.array([0.0]))[0] == 1.0


def test_tapered_gr_cdf_and_inverse(pr):
    mw = np.linspace(7.5, 9.3, 50)
    c = pr.mw_cdf(mw)
    assert c[0] == 0.0 and abs(c[-1] - 1.0) < 1e-12 and np.all(np.diff(c) > 0)
    for u in (0.01, 0.3, 0.77, 0.999):
        assert abs(float(pr.mw_cdf(pr.mw_from_u(u))) - u) < 1e-9
    # density integrates to 1 and matches the CDF's derivative
    g = np.linspace(7.5, 9.3, 20001)
    assert abs(np.trapezoid(pr.mw_pdf(g), g) - 1.0) < 1e-4
    k = 7000
    assert abs((pr.mw_cdf(g[k + 1]) - pr.mw_cdf(g[k - 1])) / (g[k + 1] - g[k - 1]) - pr.mw_pdf(g[k])) < 1e-3
    # the taper: the corner moment pulls the tail below a pure power law
    assert pr.survival(prior.mw_to_m0(9.0)) < (pr.m_t / prior.mw_to_m0(9.0)) ** pr.beta


def test_sampled_magnitudes_follow_the_law(pr):
    mw = np.array([pr.scenario(7, i).mw for i in range(3000)])
    assert mw.min() >= 7.5 and mw.max() <= 9.3
    srt = np.sort(mw)
    ks = np.max(np.abs(pr.mw_cdf(srt) - np.arange(1, srt.size + 1) / srt.size))
    assert ks < 1.63 / math.sqrt(srt.size)          # Kolmogorov-Smirnov at 1 %


def test_allen_hayes_medians(pr):
    assert abs(pr.median_length_km(8.0) - 10 ** (-2.90 + 0.63 * 8.0)) < 1e-9
    assert abs(pr.median_width_km(8.0) - 10 ** (-1.91 + 0.48 * 8.0)) < 1e-9
    assert pr.median_width_km(9.2) == 10 ** 2.29                  # saturated above the hinge
    assert abs(pr.median_width_km(8.75) - 10 ** 2.29) < 0.2       # continuous at the hinge


def test_scenario_is_deterministic_and_matches_its_moment(pr):
    a, b = pr.scenario(11, 3), pr.scenario(11, 3)
    assert a == b
    assert pr.scenario(11, 4) != a and pr.scenario(12, 3) != a
    mu = pr.p["slip"]["rigidity_pa"]
    for i in range(40):
        s = pr.scenario(5, i)
        assert len(s.units) == s.n_col * s.n_row and len(set(s.units)) == len(s.units)
        assert all(x > 0 for x in s.slip_m)
        m0 = mu * float(np.sum(pr.area_m2[s.units] * np.array(s.slip_m)))
        assert abs(prior.m0_to_mw(m0) - s.mw) < 1e-5
        assert s.hypo_unit in s.units
        rows = {pr.basis.sources[u].row for u in s.units}
        cols = {pr.basis.sources[u].col for u in s.units}
        assert rows == set(range(s.row0, s.row0 + s.n_row)) and cols == set(range(s.col0, s.col0 + s.n_col))


def test_conditioning_on_magnitude_and_column(pr):
    rng = np.random.Generator(np.random.PCG64(3))
    for _ in range(30):
        s = pr.sample(rng, mw=8.6, cover_col=40)
        assert s.mw == 8.6 and s.col0 <= 40 < s.col0 + s.n_col
    lat, lon = pr.basis.sources[pr.basis.index(3, 17)].lat, pr.basis.sources[pr.basis.index(3, 17)].lon
    assert pr.column_of(lat, lon) == 17


def test_slip_field_is_lognormal_and_tapered(pr):
    """Over many Mw 9.1 ruptures (the full width), log slip is roughly normal with the field's CV, and the bottom row
    carries less slip than the rows above it (the down-dip taper)."""
    rng = np.random.Generator(np.random.PCG64(9))
    cv, bottom, upper = [], [], []
    for _ in range(60):
        s = pr.sample(rng, mw=9.1)
        x = np.array(s.slip_m)
        r = np.array([pr.basis.sources[u].row for u in s.units])
        cv.append(x.std() / x.mean())
        bottom.append(x[r == r.max()].mean())
        upper.append(x[r < r.max()].mean())
    assert 0.3 < np.median(cv) < 1.0
    assert np.mean(bottom) < np.mean(upper)


def test_site_term_api(tmp_path):
    tab = prior.fit_site_factors(
        [{"gauge": "a", "obs": 1.0, "mod": 0.5}, {"gauge": "a", "obs": 2.0, "mod": 0.5},
         {"gauge": "b", "obs": 0.6, "mod": 0.3}, {"gauge": "b", "obs": 0.1, "mod": 0.3},   # 0.1 m: not a fit pair
         {"gauge": "c", "obs": 0.9, "mod": 0.3}],
        {"a": "R1", "b": "R1", "c": "R1", "d": "R1", "e": "R2"})
    assert abs(prior.site_factor(tab, "a") - math.sqrt(2.0 * 4.0)) < 1e-12
    assert abs(prior.site_factor(tab, "b") - 2.0) < 1e-12
    reg = math.exp((math.log(2) + math.log(4) + math.log(2) + math.log(3)) / 4)
    assert abs(prior.site_factor(tab, "d") - reg) < 1e-12          # region fallback (4 pairs)
    assert abs(prior.site_factor(tab, "e") - reg) < 1e-12          # no region factor: global (same pairs)
    assert prior.site_factor(None, "x") == 1.0
    p = prior.load_params("kuril_kamchatka")
    eps = prior.draw_site_eps(np.random.Generator(np.random.PCG64(1)), 20000, p)
    assert abs(eps.std() - 0.38) < 0.01 and abs(eps.mean()) < 0.01
    assert abs(prior.site_scale(tab, "b", 0.1) - 2.0 * math.exp(0.1)) < 1e-12
    assert prior.site_table_path(p, "pacific_4m").name == "site_factors_pacific_4m.json"


class _Fixed:
    """A generator stub: standard normals from a list, in order."""

    def __init__(self, vals):
        self.vals = list(vals)

    def standard_normal(self, n):
        out, self.vals = np.array(self.vals[:n], float), self.vals[n:]
        return out


def test_site_term_is_truncated_at_8_sd_by_redrawing():
    """v2-oracle-0.9.3: eps ~ N(0, sigma^2) truncated to +-8 sigma. With no draw beyond, the draw and the generator's
    stream are the plain normal's (every season built before); a value beyond is redrawn, from ``redraw`` if given."""
    for seed in range(3):
        a, b = np.random.default_rng(seed), np.random.default_rng(seed)
        assert np.array_equal(prior.truncated_standard_normal(a, 5000), b.standard_normal(5000))
        assert a.random() == b.random()
    z = prior.truncated_standard_normal(_Fixed([0.5, 9.0, -8.5, 1.0, 12.0, 2.0, -3.0]), 4)
    assert z.tolist() == [0.5, -3.0, 2.0, 1.0]           # 9, -8.5 redrawn as 12, 2; then 12 as -3
    z = prior.truncated_standard_normal(_Fixed([8.0, -9.0, 7.0]), 2, redraw=_Fixed([20.0, 0.25]))
    assert z.tolist() == [8.0, 0.25]                     # 8 itself is in the support
    sig = 0.38
    e = np.array([-8.0 * sig, -1.0, 0.0, 0.7, 8.0 * sig, 8.0 * sig + 1e-9, -3.1])
    lp = prior.site_logpdf(e, sig)
    want = -0.5 * (e / sig) ** 2 - math.log(sig * math.sqrt(2 * math.pi)) - prior.SITE_LOG_MASS
    assert np.allclose(lp[:5], want[:5], rtol=0, atol=1e-14) and np.isneginf(lp[5:]).all()
    assert -1.3e-15 < prior.SITE_LOG_MASS < -1.2e-15


def test_zone_prior_draws_follow_the_truncated_site_term(monkeypatch):
    """The zone engine's prior draws (``zoneint.prior_series``) redraw an eps beyond the support from a fifth child
    stream: shown with the support shrunk to +-0.3 sd, the other draws (shift, chains, residual) do not move."""
    from tsunamisim_v2 import discrepancy as Dz
    from tsunamisim_v2 import zoneint as ZI

    x = np.zeros(400)
    x[100:300] = np.sin(np.linspace(0, 6 * np.pi, 200)) * np.linspace(1, 0.2, 200)
    p = Dz.ClassParams(s_tau=1.0, c0=0.1, c1=0.1, e0=0.2, e1=0.2, rho=0.5, kappa0=0.2, kappa1=0.2)
    ss = np.random.SeedSequence([1, 2, 3])
    a, ia = ZI.prior_series(ss, x, p, 64, 1.3, 0.38)
    monkeypatch.setattr(prior, "SITE_TRUNC_SD", 0.3)
    b, ib = ZI.prior_series(ss, x, p, 64, 1.3, 0.38)
    assert np.all(np.abs(ib["eps"]) <= 0.3 * 0.38 + 1e-15) and np.array_equal(ia["tau"], ib["tau"])
    keep = np.abs(ia["eps"]) <= 0.3 * 0.38
    assert 0 < keep.sum() < keep.size and np.array_equal(ia["eps"][keep], ib["eps"][keep])
    assert np.array_equal(a[keep], b[keep])
    r = np.exp(ib["eps"] - ia["eps"])[~keep]                                 # the rest: only the scale moves
    assert np.allclose(b[~keep], a[~keep] * r[:, None], rtol=1e-12, atol=1e-15)


def _script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, faults.REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_criterion_and_ncei_record():
    import json

    m = _script("v2_prior")
    assert [m.binom_quantile(n, 0.01, 0.99) for n in (10, 50, 100)] == [1, 3, 4]
    rows = [{"pit": p} for p in np.linspace(0.03, 0.97, 95)] + [{"pit": 0.01}] * 3 + [{"pit": 0.999}] * 2
    s = m.summary(rows)
    assert s["n"] == 100 and s["share_in_band"] == 0.95 and s["n_outside_hard"] == 2 and s["pass"]
    s = m.summary(rows + [{"pit": 0.0}] * 4)
    assert not s["pass"]                          # 6 outside [0.005, 0.995] > 4
    rec = json.loads((prior.PRIOR_DIR / "ncei_kuril_kamchatka.json").read_text())
    ids = [e["ncei_id"] for e in rec["events"]]
    assert len(ids) == len(set(ids)) and {1829, 3016, 3019, 6044} <= set(ids)
    assert all(e["dist_to_basis_km"] <= 100 and e["mag"] >= 7.5 for e in rec["events"])
    # the 2006 DART peaks come from V1's records, reproducibly
    e06 = next(e for e in rec["events"] if e["ncei_id"] == 3016)
    v1 = m.v1_event_for(e06["date"], e06["lat"], e06["lon"])
    assert v1["event_id"] == "2006-11-15-kuril"
    assert [d for d in m.v1_dart_peaks(v1) if d["usable"]] == e06["darts_v1"] and len(e06["darts_v1"]) >= 5


def test_v1_dart_peaks_use_the_cleaned_first_wave_metric():
    """Decision 16(i) in the prior gate: a spike and a residual-tide ramp in the record do not reach the observed peak;
    the PIT is paired per draw; a draw without signal counts as below; an unobserved window is left out."""
    import json

    m = _script("v2_prior")
    n = 1441
    t = np.arange(n, dtype=float)
    pulse = np.where((t >= 300) & (t < 330), np.sin(np.pi * (t - 300) / 30.0), 0.0)
    obs = 0.05 * pulse + 0.0002 * (t - 300)              # 5 cm wave on a 1.2 cm/h ramp
    obs[200] += 0.3                                       # a one-minute glitch an hour and a half before arrival
    o, md = m.clean_pair(obs, 0.04 * pulse)
    assert abs(o - 0.05) < 0.003 and abs(md - 0.04) < 1e-9
    o0, m0 = m.clean_pair(obs, np.zeros(n))
    assert np.isnan(o0) and m0 == 0.0
    gap = obs.copy()
    gap[280:340] = np.nan
    assert m.clean_pair(gap, 0.04 * pulse) is None
    c = m.paired_pit([(0.05, 0.04), (0.05, 0.06), (0.05, 0.05), (float("nan"), 0.0), None])
    assert c["pit"] == (1 + 0 + 0.5 + 1) / 4 and c["n_usable"] == 4 and c["n_no_signal"] == 1 and c["obs_m"] == 0.05
    # the observed series of a V1-record peak is read from its record, on minutes since the origin
    rec = json.loads((prior.PRIOR_DIR / "ncei_kuril_kamchatka.json").read_text())
    d = next(e for e in rec["events"] if e["ncei_id"] == 3016)["darts_v1"][0]
    x = m.v1_record_series(d, n)
    w0, w1 = d["window_min"]
    assert x.shape == (n,) and np.isfinite(x[w0:w1 + 1]).mean() >= d["coverage"]


def test_depth_weight_variant_moves_moment_up_dip_only_when_asked():
    """``slip.depth_weight`` (sensitivity variants only): absent or with boost 0 the draw is the default's exactly;
    with a boost the moment is unchanged and moves towards the basis's top."""
    import copy

    from tsunamisim_v2 import faults, prior

    basis = faults.load_basis("kuril_kamchatka")
    p0 = prior.load_params("kuril_kamchatka")
    assert "depth_weight" not in p0["slip"]
    pz, pb = copy.deepcopy(p0), copy.deepcopy(p0)
    pz["slip"]["depth_weight"] = {"boost": 0.0, "scale_km": 10.0}
    pb["slip"]["depth_weight"] = {"boost": 3.0, "scale_km": 10.0}
    a, z, b = (prior.Prior(p, basis) for p in (p0, pz, pb))
    area = np.array([u.length_km * u.width_km for u in basis.sources]) * 1e6
    depth = np.array([u.depth_km for u in basis.sources])
    for i in range(5):
        sa, sz, sb = (x.scenario(99, i, mw=8.9) for x in (a, z, b))
        assert sa.slip_m == sz.slip_m and sa.units == sb.units
        ma = np.array(sa.slip_m) * area[sa.units]
        mb = np.array(sb.slip_m) * area[sb.units]
        assert abs(mb.sum() / ma.sum() - 1.0) < 1e-5
        zd = depth[sa.units]
        assert (mb * zd).sum() / mb.sum() < (ma * zd).sum() / ma.sum()


def test_r14_params_are_the_zone_params_on_the_r14_basis():
    """``kuril_kamchatka_r14.json`` (v2-prior-kk-0.2) differs from v0.1 only in its version, basis and notes, so a
    draw on the r14 basis is the same with either file (the M2 box chain read v0.1 on the r14 basis), and the
    depth-weight calibration left it without ``slip.depth_weight``."""
    import copy

    from tsunamisim_v2 import faults, prior

    p1 = prior.load_params("kuril_kamchatka")
    p2 = prior.load_params("kuril_kamchatka_r14")
    assert p2["prior_version"] == "v2-prior-kk-0.2" and p2["basis"].endswith("kuril_kamchatka_r14.json")
    assert "depth_weight" not in p2["slip"] and "depth_weight_calibration.json" in p2["slip"]["depth_weight_note"]
    a, b = copy.deepcopy(p1), copy.deepcopy(p2)
    for d in (a, b):
        for k in ("prior_version", "basis", "notes"):
            d.pop(k)
        d["slip"].pop("depth_weight_note", None)
    assert a == b
    basis = faults.load_basis("kuril_kamchatka_r14")
    x, y = prior.Prior(p1, basis), prior.Prior(p2, basis)
    for i in range(3):
        assert x.scenario(20261219, i) == y.scenario(20261219, i)
