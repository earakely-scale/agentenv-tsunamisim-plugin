"""The eval set's key (``tsunamisim_v2.evalkey``, evalkey-1) and the main set's cut (``v3_select_tasks.cut_selection``,
v3-tasksel-2): the labels' seeds and own top-up streams, the averaging, the check on the halves, and the cut's counts.
The readers (score-logs, the grader, the Space) are tested on the toy seasons in test_v2_score_logs.py and
test_hub_v3.py."""

from __future__ import annotations

import hashlib
import json
import types

import numpy as np
import pytest
from fixtures import v2_season_toy as T

from tsunamisim_v2 import evalkey as EK
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG
from tsunamisim_v2 import zoneint as ZI

Z, TN = 3, 30


def _result(rng, scale: float = 1.0, ess=None, t0: float = 1.0e9, zones=("a", "b", "c"), meta=None) -> O.OracleResult:
    tb = {k: np.clip(rng.uniform(0.0, 0.6, (Z, 3, TN)) * scale, 0.0, 1.0).astype(np.float32) for k in O.TABLE_KEYS}
    tb["p_se"] = rng.uniform(0.0, 0.05, (Z, 3, TN)).astype(np.float32)
    tb["ess"] = np.linspace(50.0, 200.0, TN) if ess is None else ess
    m = {"oracle_version": "v2-oracle-test", "episode_id": "v2-unit-000000000000", "seed": int(rng.integers(1 << 40)),
         "seconds": float(rng.uniform(10, 20)), "zone_engine": {"topups": 1, "draws": int(rng.integers(100, 200))},
         "streams": [], "mode": "catalogue"}
    return O.OracleResult(tables=tb, t_grid=t0 + 60.0 * np.arange(TN), origin=t0 - 180.0, horizon=t0 + 60.0 * TN,
                          zone_ids=list(zones), meta={**m, **(meta or {})})


def _weights() -> O.Weights:
    return O.Weights(M=np.array([[1.0, 2.0, 4.0], [0.5, 1.0, 3.0], [2.0, 2.0, 2.0]]),
                     A=np.array([[6.0, 3.0, 3.0], [1.0, 1.0, 1.0], [12.0, 6.0, 6.0]]))


# ---------------------------------------------------------------- seeds and streams

def test_each_label_has_its_own_seed_and_top_up_streams_from_the_master_seed():
    gen = T.load_script("v2_generate_season")
    c, t = EK.label_seeds(12345, "m3xx", 700, 0)
    assert c == gen.seed_of("evalkey-1-label", 12345, "m3xx", 700, 0)      # the generator's derivation
    assert t == gen.seed_of("evalkey-1-topup", 12345, "m3xx", 700, 0)
    assert EK.episode_seed("m3xx", c, 700) == gen.seed_of("oracle-int-evalkey-1", "m3xx", c, 700)
    seeds = {EK.label_seeds(12345, "m3xx", 700, j) for j in range(EK.N_LABELS)}
    assert len(seeds) == EK.N_LABELS and len({x for pair in seeds for x in pair}) == 2 * EK.N_LABELS
    assert EK.label_seeds(12345, "m3xx", 700, 3) == EK.label_seeds(12345, "m3xx", 700, 3)
    assert EK.label_seeds(12346, "m3xx", 700, 3) != EK.label_seeds(12345, "m3xx", 700, 3)
    assert EK.label_seeds(12345, "m3xx", 701, 3) != EK.label_seeds(12345, "m3xx", 700, 3)
    with pytest.raises(ValueError, match="outside"):
        EK.label_seeds(12345, "m3xx", 700, EK.N_LABELS)
    assert EK.HALVES == ((0, 1, 2, 3), (4, 5, 6, 7)) and set(sum(EK.HALVES, ())) == set(range(EK.N_LABELS))


def test_own_top_up_streams_leave_the_packed_draws_alone():
    rng = EK.own_topup_rng(ZI.prior_rng, 99)
    assert rng(7, 3, 1).entropy == ZI.prior_rng(7, 3, 1).entropy                  # packed draws: the catalogue's
    assert rng(7, 3, 1, 0).entropy == ZI.prior_rng(7, 3, 1, 0).entropy
    own, cat = rng(7, 3, 1, extra=1), ZI.prior_rng(7, 3, 1, extra=1)
    assert own.entropy == [ZI.PRIOR_SEED_TAG, 7, 3, 1, 1, 99] and own.entropy != cat.entropy
    draw = [np.random.default_rng(s).random(4) for s in (own, cat, EK.own_topup_rng(ZI.prior_rng, 100)(7, 3, 1, 1))]
    assert not np.allclose(draw[0], draw[1]) and not np.allclose(draw[0], draw[2])


def test_label_streams_swap_the_episode_seed_and_the_top_ups_for_one_labelling_then_restore():
    gen = T.load_script("v2_generate_season")
    fake = types.SimpleNamespace(seed_of=gen.seed_of)
    rng0 = ZI.prior_rng
    c, t = EK.label_seeds(5, "m3xx", 42, 6)
    with EK.label_streams(fake, "m3xx", 42, 5, 6):
        assert fake.seed_of("oracle-int", "m3xx", 111, 42) == EK.episode_seed("m3xx", c, 42)
        assert fake.seed_of("other", 1, 2) == gen.seed_of("other", 1, 2)              # anything else unchanged
        assert ZI.prior_rng(1, 2, 0, 1).entropy[-1] == t and ZI.prior_rng(1, 2, 0).entropy == rng0(1, 2, 0).entropy
        with pytest.raises(ValueError, match="another task"):
            fake.seed_of("oracle-int", "m3xx", 111, 43)
    assert fake.seed_of is gen.seed_of and ZI.prior_rng is rng0


# ---------------------------------------------------------------- averaging

def test_the_key_is_the_mean_of_the_labels_tables_and_keeps_no_seed():
    rng = np.random.default_rng(1)
    ms = [_result(rng) for _ in range(EK.N_LABELS)]
    key = EK.average(ms, [f"{j:064x}" for j in range(EK.N_LABELS)])
    for k in O.TABLE_KEYS:
        want = np.mean([m.tables[k].astype(np.float64) for m in ms], axis=0)
        assert key.tables[k].dtype == np.float32 and np.allclose(key.tables[k], want, atol=1e-7)
    se = np.sqrt(np.sum([m.tables["p_se"].astype(np.float64) ** 2 for m in ms], axis=0)) / EK.N_LABELS
    assert np.allclose(key.tables["p_se"], se, atol=1e-7)
    assert np.array_equal(key.tables["ess"], ms[0].tables["ess"]) and np.array_equal(key.t_grid, ms[0].t_grid)
    assert EK.is_key(key) and key.meta["label_version"] == "evalkey-1" and key.meta["n_labels"] == EK.N_LABELS
    assert "seed" not in key.meta and "seed" not in key.meta["members_differ"]
    assert {"seconds", "zone_engine"} <= set(key.meta["members_differ"])
    assert key.meta["oracle_version"] == "v2-oracle-test" and key.meta["episode_id"] == ms[0].meta["episode_id"]
    assert [m["sha256"] for m in key.meta["members"]] == [f"{j:064x}" for j in range(EK.N_LABELS)]
    assert all(str(m.meta["seed"]) not in json.dumps(key.meta) for m in ms)
    # the expected costs are linear in the tables: the key's are the mean of the labels' (before float32 storage)
    w = _weights()
    assert np.allclose(key.ec(w), np.mean([m.ec(w) for m in ms], axis=0), rtol=1e-6, atol=1e-6)
    # written and read back, it is still the key
    assert not EK.is_key(ms[0])


def test_labels_of_different_tasks_or_a_key_are_not_averaged():
    rng = np.random.default_rng(2)
    base = _result(rng)
    with pytest.raises(ValueError, match="at least two"):
        EK.average([base])
    for other, what in ((_result(rng, ess=np.full(TN, 7.0)), "ess"), (_result(rng, t0=2.0e9), "minutes"),
                        (_result(rng, zones=("a", "c", "b")), "zones"),
                        (_result(rng, meta={"episode_id": "v2-unit-111111111111"}), "episode"),
                        (_result(rng, meta={"oracle_version": "v2-oracle-other"}), "oracle version")):
        with pytest.raises(ValueError, match=what):
            EK.average([base, other])
    key = EK.average([base, _result(rng)])
    with pytest.raises(ValueError, match="already a key"):
        EK.average([base, key])


def test_a_file_in_the_key_folder_must_be_a_complete_key(tmp_path):
    rng = np.random.default_rng(3)
    eid = "v2-unit-000000000000"
    assert EK.read_key(tmp_path, eid) is None
    (tmp_path / EK.DIR).mkdir()
    O.write_result(EK.key_path(tmp_path, eid), _result(rng))
    with pytest.raises(ValueError, match="not a complete evalkey-1 key"):
        EK.read_key(tmp_path, eid)
    O.write_result(EK.key_path(tmp_path, eid), EK.average([_result(rng), _result(rng)]))
    assert EK.read_key(tmp_path, eid) == EK.key_path(tmp_path, eid)


# ---------------------------------------------------------------- the check on the halves

def _ec(rng, scale: float) -> np.ndarray:
    """EC [Z, 4, T] with a clear Bayes level per zone-minute, idle's cost ``scale`` times larger where it matters."""
    ec = rng.uniform(0.0, 0.01, (Z, 4, TN))
    ec[:, 0, 10:] += scale * np.linspace(0.0, 0.2, TN - 10)            # idle gets dear after minute 10
    return ec


def test_the_check_passes_two_equal_halves_and_fails_where_they_disagree():
    rng = np.random.default_rng(4)
    ec = _ec(rng, 1.0)
    k = 1
    zero = np.zeros((Z, TN), np.int8)
    r3 = EK.bayes_full(ec, k)
    ok = EK.check(ec, ec.copy(), ec, k, zero, r3, "main")
    assert ok["pass"] and ok["fail"] == [] and set(ok["policies"]) == set(EK.POLICIES)
    assert ok["cross"]["H1_under_H2"] == pytest.approx(1.0) and ok["r_idle"]["gap"] == 0.0
    assert ok["r_idle"]["key"] == pytest.approx(EK.scored(ec, zero, k)["R_idle"]) and ok["r_idle"]["key"] >= 0.7
    # R2 = idle: its score is 0 under both halves (R_idle >= 1), so it passes; the Bayes variants score below 1
    assert ok["policies"]["R2"]["H1"] == pytest.approx(RG.task_score(ok["r_idle"]["key"], ok["r_idle"]["key"])["score"])
    # a second half where idle costs half as much: R_idle and the scores move apart
    ec2 = ec.copy()
    ec2[:, 0, :] = ec[:, 0, :] * 0.5 + ec[:, 1:, :].min(axis=1) * 0.5
    bad = EK.check(ec, ec2, (ec + ec2) / 2, k, zero, r3, "main")
    assert not bad["pass"] and "r_idle" in bad["fail"]
    gap = abs(EK.scored(ec, zero, k)["R_idle"] - EK.scored(ec2, zero, k)["R_idle"])
    assert bad["r_idle"]["gap"] == pytest.approx(gap) and bad["r_idle"]["tol"] == pytest.approx(
        0.25 * EK.scored((ec + ec2) / 2, zero, k)["R_idle"])


def test_quiet_picks_are_judged_on_an_absolute_r_idle_gap_and_keep_their_type():
    rng = np.random.default_rng(5)
    base = rng.uniform(0.0, 0.01, (Z, 4, TN))
    zero = np.zeros((Z, TN), np.int8)

    def with_idle(extra: float) -> np.ndarray:
        e = base.copy()
        e[0, 0, 5] = e[0, 1:, 5].min() + extra                          # idle costs ``extra`` more at one zone-minute
        return e

    e1, e2 = with_idle(0.05), with_idle(0.25)
    q = EK.check(e1, e2, (e1 + e2) / 2, 0, zero, zero, "quiet")
    assert q["r_idle"]["tol"] == 0.25 and q["r_idle"]["gap"] == pytest.approx(0.20, abs=0.02)
    assert q["r_idle"]["pass"] and q["type"]["pass"]
    e3 = with_idle(0.40)
    assert not EK.check(e1, e3, (e1 + e3) / 2, 0, zero, zero, "quiet")["r_idle"]["pass"]
    # as a main pick the same key fails its type (R_idle under 0.7) and the relative gap
    m = EK.check(e1, e2, (e1 + e2) / 2, 0, zero, zero, "main")
    assert not m["type"]["pass"] and "type" in m["fail"]
    e4 = with_idle(0.9)
    assert not EK.check(e4, e4, e4, 0, zero, zero, "quiet")["type"]["pass"]        # a quiet pick at R_idle >= 0.7
    with pytest.raises(ValueError, match="task set"):
        EK.check(e1, e2, e1, 0, zero, zero, "dropped")


def test_the_bayes_variants_are_check_3s():
    full = np.array([[0, 1, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]], np.int8)
    v = EK.variants(full, 1)
    assert v["bayes_lower"].tolist() == [[0, 0, 1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    assert v["bayes_higher"].tolist() == [[0, 2, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]]
    assert v["bayes_late10"].tolist() == [[0] * 11 + [1, 2, 3, 3]]


# ---------------------------------------------------------------- the main set's cut

def _first_selection() -> dict:
    sel = T.load_script("v3_select_tasks")
    r_idle = {"sa": {f"v2-sa-{i:012x}": r for i, r in enumerate([0.1, 0.2, 0.75, 2.9, 3.0, 5.0, 40.0, 0.05])},
              "sb": {f"v2-sb-{i:012x}": r for i, r in enumerate([1.5, 2.99, 3.01, 0.3, 12.0])}}
    return sel, sel.select(r_idle, 11, {s: {e: i for i, e in enumerate(v)} for s, v in r_idle.items()})


def test_the_cut_drops_main_tasks_under_3_and_keeps_every_quiet_task():
    sel, first = _first_selection()
    b = json.dumps(first).encode()
    cut = sel.cut_selection(first, hashlib.sha256(b).hexdigest())
    assert cut["selection_version"] == "v3-tasksel-2" and cut["parent"] == {
        "selection_version": "v3-tasksel-1", "sha256": hashlib.sha256(b).hexdigest()}
    assert cut["seed"] == first["seed"] and cut["score_version"] == RG.SCORE_VERSION
    for s in ("sa", "sb"):
        old = {t["episode_id"]: t for t in first["tasks"][s]}
        for t in cut["tasks"][s]:
            o = old[t["episode_id"]]
            assert t["R_idle"] == o["R_idle"]
            if o["set"] == "main":
                assert t["set"] == ("main" if o["R_idle"] >= 3.0 else "dropped") and t.get("cut", False) == (
                    o["R_idle"] < 3.0)
            else:
                assert t["set"] == o["set"] and "cut" not in t                # quiet stay quiet, dropped stay dropped
    assert [t["R_idle"] for t in cut["tasks"]["sa"] if t["set"] == "main"] == [3.0, 5.0, 40.0]
    assert [t["R_idle"] for t in cut["tasks"]["sb"] if t["set"] == "main"] == [3.01, 12.0]
    assert cut["n_main"] == 5 and cut["n_quiet"] == first["n_quiet"] and cut["n_cut"] == first["n_main"] - 5
    assert cut["n_final"] == 5 + first["n_quiet"]
    x = {s["season"]: s for s in cut["seasons"]}
    assert x["sa"]["n_main_first"] == 5 and x["sa"]["n_cut"] == 2 and x["sa"]["n_main"] == 3
    assert sel.training_ids(cut, "sa") == [t["episode_id"] for t in cut["tasks"]["sa"]
                                           if t["set"] in ("main", "quiet")]
    with pytest.raises(ValueError, match="applies to a v3-tasksel-1"):
        sel.cut_selection(cut, "0" * 64)
    with pytest.raises(ValueError, match="below"):
        sel.cut_selection(first, "0" * 64, cutoff=0.5)


def test_the_cut_writes_a_new_file_and_never_replaces_one(tmp_path, monkeypatch):
    sel, first = _first_selection()
    src = tmp_path / "first.json"
    src.write_text(json.dumps(first))
    out = tmp_path / "second.json"
    monkeypatch.setattr("sys.argv", ["v3_select_tasks.py", "--cut", str(src), "--out", str(out),
                                     "--tasks-out", str(tmp_path / "tasks")])
    assert sel.main() == 0
    got = json.loads(out.read_text())
    assert got["parent"]["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert (tmp_path / "tasks" / "sa.txt").read_text().split() == sel.training_ids(got, "sa")
    with pytest.raises(SystemExit, match="exists"):
        sel.main()
