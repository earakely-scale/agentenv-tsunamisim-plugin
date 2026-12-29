"""V3 seismic desk: the world's published files and hidden fields (tsunamisim_v3.seismic.world).

Leaks closed here (docs/v3/release-checklist.md, "Leaks to close"): every zone lists the same stations in the same
order, with no band where a station has no record (1); the event's seismic folder is the published format
(scripts/hub_seismic.py's write_event) and nothing else is added to the event folder (6); the release schedule (the
drawn packet phases, measured from the origin) is session-only, in the hidden fields, as is the switch from the real
record to the noise model (2a B); the written records start and end on whole 10 minutes of the data clock, the start
from the hidden switch and the end the same length after the origin for both bands and every zone (2, 2b A). Quiet
channels (option B: flat before the switch, or a noise sd below 3 counts) are left out of the files and the
likelihood by one rule that reads only the record before the switch, in the generator and the oracle alike."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import hub_seismic as HS

from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import realnoise as RN
from tsunamisim_v3.seismic import synth as Y
from tsunamisim_v3.seismic import world as SW

DAY = "2024-03-01"
NETS = ("AU", "G", "IU")
STATIONS = sorted((Y.Station(f"{NETS[i % 3]}.S{i:02d}", -30.0 + 7 * i, 120.0 + 9 * i) for i in range(9)),
                  key=lambda s: s.sid)
NO_P = {STATIONS[2].sid}                             # a station with no P-band channel that day


class FakeDays:
    def __init__(self):
        self.days = {DAY}
        pz = {"poles": [[-0.037, 0.037], [-0.037, -0.037]], "zeros": [[0.0, 0.0], [0.0, 0.0]],
              "transfer": "LAPLACE (RADIANS/SECOND)", "sensitivity_freq": 0.05, "polarity": 1.0}
        self.resp = {"rw": {"input_units": "M/S", "sensitivity": 6.3e8, **pz},
                     "rp": {"input_units": "M/S", "sensitivity": 1.2e9, **pz}}

    def channel(self, day, sid, band):
        if band == "p" and sid in NO_P:
            return None
        return ("00", "LHZ" if band == "w" else "BHZ", "rw" if band == "w" else "rp")


def setup_of(modelled: list[int]):
    return SimpleNamespace(stations=STATIONS, rd=FakeDays(), modelled=modelled)


def drawn(rng, st_i: int, key: str, s: int, sw: int, npost_s: float = 900.0) -> SW.Drawn:
    dt = SW.BAND_DT[SW.BAND_OF[key]]
    npre, npost = round(SW.NPRE_S / dt), round(npost_s / dt)
    y = np.round(rng.normal(0, 300, npre + npost))
    y[npre + 50:npre + 60] = np.nan
    lat = RN.StreamLatency(float(rng.choice([1.0, 4.0, 8.0])), float(rng.uniform(2, 30)), float(rng.uniform(0, 1)))
    return SW.Drawn(sid=STATIONS[st_i].sid, key=key, s=s, first=-npre, y=y, lat=lat,
                    model={"phi": [0.5], "sigma": 300.0, "mean": 0.0}, k_switch=npre - round(sw / dt), fs=2.0**23)


def episode(rng, modelled: list[int], sw: int = 1234) -> dict:
    """Records for the modelled stations (s >= 0) and for the others (s = -1, noise only), as draw_episode's."""
    ch = []
    for i in range(len(STATIONS)):
        s = modelled.index(i) if i in modelled else -1
        ch.append(drawn(rng, i, "lh", s, sw))
        if STATIONS[i].sid not in NO_P:
            ch.append(drawn(rng, i, "pw", s, sw))
    return {"day": DAY, "u": 5000, "switch_s": sw, "event": (0.01, -2), "channels": ch, "dropped": []}


ORIGINS = (1_700_000_040.0, 1_700_000_457.0, 1_700_003_600.0)


@pytest.mark.parametrize("origin", ORIGINS)
def test_every_zone_lists_the_same_stations_in_the_published_format(tmp_path, origin):
    """Two zones (different modelled stations) write the same station list, in the station set's order; the folder
    passes the format's checks and holds only its three files; nothing else is added to the event folder."""
    rng = np.random.default_rng(3)
    lists = []
    for z, modelled in enumerate(([0, 1, 2, 3, 4], [4, 5, 6, 7, 8])):
        edir = tmp_path / f"zone{z}" / "events" / "ev"
        ep = episode(rng, modelled)
        files = SW.write_files(edir, origin, ep, setup_of(modelled), HS.write_event)
        assert sorted(p.name for p in edir.iterdir()) == ["seismic"]
        assert sorted(p.name for p in (edir / "seismic").iterdir()) == sorted(HS.FILES)
        assert sorted(files) == sorted(f"events/ev/seismic/{n}" for n in HS.FILES)
        chk = HS.check_event(edir / "seismic")
        assert chk["stations"] == len(STATIONS)
        m = json.loads((edir / "seismic" / "stations.json").read_text())
        lists.append([(s["id"], s["lat"], s["lon"], sorted(s["bands"])) for s in m["stations"]])
        assert m["networks"] == sorted(NETS)
        for s in m["stations"]:
            assert sorted(s["bands"]) == (["w"] if s["id"] in NO_P else ["p", "w"])
    assert lists[0] == lists[1]
    assert [x[0] for x in lists[0]] == [s.sid for s in STATIONS]


@pytest.mark.parametrize("origin,sw", [(o, sw) for o in ORIGINS for sw in (600, 1234, 3600)])
def test_records_start_and_end_on_whole_ten_minutes(tmp_path, origin, sw):
    """Every written trace starts at the last whole 10 minutes at or before switch - 1 h (the switch hidden) and
    ends on a whole 10 minutes the same for both bands; the samples are the drawn record's there (int32 counts in the
    file, gaps marked)."""
    rng = np.random.default_rng(5)
    edir = tmp_path / "events" / "ev"
    ep = episode(rng, [0, 1, 2], sw)
    SW.write_files(edir, origin, ep, setup_of([0, 1, 2]), HS.write_event)
    start = np.floor((origin - sw - 3600.0) / 600.0) * 600.0
    assert origin - sw - 4200.0 < start <= origin - sw - 3600.0
    ends = set()
    by = {(c.sid, SW.BAND_OF[c.key]): c for c in ep["channels"]}
    m = json.loads((edir / "seismic" / "stations.json").read_text())
    cha = {(s["id"], b): s["bands"][b]["channel"] for s in m["stations"] for b in s["bands"]}
    for band in ("w", "p"):
        tr = HS.read_band(edir / "seismic", band)
        assert tr and {t0 for t0, _x in tr.values()} == {start}
        for (sid, b), c in by.items():
            if b != band:
                continue
            t0, x = tr[f"{sid}.{cha[sid, b]}"]
            end = t0 + x.size * c.dt
            ends.add(round(end, 6))
            assert end % 600.0 == pytest.approx(0.0, abs=1e-6) and end <= origin + (c.first + c.y.size) * c.dt
            assert end > origin + (c.first + c.y.size) * c.dt - 600.0
            i0 = round((t0 - origin) / c.dt) - c.first
            want = c.y[i0:i0 + x.size]
            assert np.array_equal(np.isnan(want), np.isnan(x))                 # read_band: gaps back as NaN
            assert np.array_equal(np.asarray(x)[np.isfinite(want)], np.rint(want[np.isfinite(want)]))
    assert len(ends) == 1                                                       # one end for both bands


def test_shown_window_refuses_a_record_too_short():
    with pytest.raises(ValueError):
        SW.shown_window(1_700_000_040.0, -round(3000 / 1.0), 5000, 1.0, 600)


def test_record_start_does_not_give_the_origin():
    """Over the switch's range the record's start leaves the origin spread over 60 minutes (it is tied to the hidden
    switch, not to the origin), at every origin second."""
    origin = 1_700_000_457.0
    lead = [origin - (SW.shown_window(origin, -round(SW.NPRE_S), round(SW.NPRE_S) + 1000, 1.0, sw)[0]
                      - round(SW.NPRE_S) + origin) for sw in range(600, 3601, 7)]
    assert min(lead) < 4800.0 and max(lead) > 7200.0                            # origin - start spans 40-60 min


def test_release_schedule_is_hidden_and_read_back(tmp_path, monkeypatch):
    """The release schedule goes in the hidden fields only; the oracle's channels read it from there and release
    each written sample when the world does (stream_release on the drawn latency)."""
    origin = ORIGINS[1]
    rng = np.random.default_rng(7)
    modelled = [1, 3, 5]
    ep = episode(rng, modelled)
    edir = tmp_path / "events" / "ev"
    SW.write_files(edir, origin, ep, setup_of(modelled), HS.write_event)
    fields = json.loads(json.dumps(SW.hidden_fields(ep, "ev", [1, 2], [0.0, 3.0], 4.0, None)))
    assert fields["switch_s"] == ep["switch_s"]
    assert "switch" not in (edir / "seismic" / "stations.json").read_text()
    assert fields["release"] == {c.sid: {b: [cc.lat.span_s, cc.lat.delay_s, cc.lat.phase_s]
                                         for cc in ep["channels"] if cc.sid == c.sid
                                         for b in [SW.BAND_OF[cc.key]]} for c in ep["channels"]}
    assert "release" not in (edir / "seismic" / "stations.json").read_text()
    Rs_ep = {key: SimpleNamespace(stations=[STATIONS[i] for i in modelled
                                            if key == "lh" or STATIONS[i].sid not in NO_P], dt=SW.BAND_DT[b])
             for key, b in SW.BAND_OF.items()}
    monkeypatch.setattr(SW, "day_responses", lambda Rs, F, rd, day: (Rs_ep, None))
    setup = SimpleNamespace(Rs=None, F=None, rd=None)
    chans, _ = SW.read_channels(edir, origin, fields, setup, HS.read_band)
    by = {(c.sid, c.key): c for c in ep["channels"]}
    assert sorted((c.sid, c.store) for c in chans) == sorted(k for k, c in by.items() if c.s >= 0)
    for ch in chans:
        c = by[ch.sid, ch.store]
        n0 = round(ch.t0 / ch.dt)
        t = (n0 + np.arange(ch.y.size)) * ch.dt
        np.testing.assert_array_equal(ch.release, SW.stream_release(c.lat, t))
        assert ch.k0 >= round(3600.0 / ch.dt)
        assert ch.k_switch == ch.k0 - round(ep["switch_s"] / ch.dt)             # the switch, from the hidden fields
        assert ch.k_noise == ch.k_switch and ch.k_switch >= round(3600.0 / ch.dt)  # the fit window is shown
        want = c.y[n0 - c.first:n0 - c.first + ch.y.size]
        np.testing.assert_array_equal(np.isnan(ch.y), np.isnan(want))
        assert ch.model == c.model
        assert ch.fs == c.fs == 2.0**23                                         # the published full scale


def test_counts_refuse_overflow_and_mark_gaps():
    x = SW.to_counts(np.array([1.4, np.nan, -2.6]))
    assert x.dtype == np.int32 and x.tolist() == [1, int(HS.GAP), -3]
    with pytest.raises(ValueError):
        SW.to_counts(np.array([3.0e9]))
    with pytest.raises(ValueError):
        SW.to_counts(np.array([-2.0 ** 31]))


def test_station_set_is_one_list_for_every_zone():
    """The station set every zone writes is the whole fixed set, sorted by id (data/v3/seismic/stations_v1.json)."""
    st = SW.load_station_set(ROOT / "data" / "v3" / "seismic" / "stations_v1.json")
    assert len(st) == 144 and [s.sid for s in st] == sorted(s.sid for s in st)


def test_band_entry_publishes_the_channels_response():
    resp = {"input_units": "M/S", "sensitivity": 6.3e8, "poles": [[-0.037, 0.037]], "zeros": [[0.0, 0.0]],
            "transfer": "LAPLACE (RADIANS/SECOND)", "sensitivity_freq": 0.05, "polarity": -1.0, "fs": 1.0}
    e = SW._band_entry("LHZ", resp, "w", 8388608.0)
    assert e == {"channel": "LHZ", "units": "m/s", "sensitivity": 6.3e8, "lowpass_hz": SW.config.W_LOWPASS_HZ,
                 "full_scale_counts": 8388608,
                 "response": {"poles": [[-0.037, 0.037]], "zeros": [[0.0, 0.0]], "transfer": "LAPLACE (RADIANS/SECOND)",
                              "sensitivity_freq": 0.05, "polarity": -1.0}}


# ============================================================================ option B: quiet channels


def _pre(rng, n, sd, dt=1.0):
    """A record of n samples (whole counts) with the switch at its end, every sample released before the origin."""
    y = np.round(rng.normal(0.0, sd, n)) if sd > 0 else np.full(n, 1234.0)
    return y, np.full(n, -5.0), n


def test_quiet_rule_flat_low_sd_and_kept():
    """Flat in the fit window -> "flat"; an innovation sd below 3 counts -> "sd"; otherwise kept. The flat test
    ignores gaps and samples released after the origin."""
    rng = np.random.default_rng(11)
    y, rel, k0 = _pre(rng, 5000, 40.0)
    m = N.fit_at_origin(y, rel, k0, 1.0)
    assert N.quiet_reason(m, y, rel, k0, 1.0, 3.0) is None
    assert N.quiet_reason({**m, "sigma": 2.999}, y, rel, k0, 1.0, 3.0) == "sd"
    assert N.quiet_reason({**m, "sigma": 3.0}, y, rel, k0, 1.0, 3.0) is None
    f, rel, k0 = _pre(rng, 5000, 0.0)
    f[100:120] = np.nan                                   # gaps
    f[-30:] = 99.0
    rel = rel.copy()
    rel[-30:] = 2.0                                       # released after the origin: not in the fit window
    mf = N.fit_at_origin(f, rel, k0, 1.0)
    assert N.quiet_reason(mf, f, rel, k0, 1.0, 3.0) == "flat"
    q, rel_q, _ = _pre(rng, 5000, 0.45)                   # nearly flat: a few distinct values, sd well below 1
    mq = N.fit_at_origin(q, rel_q, k0, 1.0)
    assert 1 < np.unique(q).size < 10 and N.quiet_reason(mq, q, rel_q, k0, 1.0, 3.0) == "sd"


def test_quiet_rule_reads_only_the_record_before_the_switch():
    """The answer is the same whatever the samples after the switch hold (signal or noise), and samples before the
    fit window do not count either."""
    rng = np.random.default_rng(12)
    pre, rel_pre, k0 = _pre(rng, 4000, 2.0)
    m = N.fit_at_origin(pre, rel_pre, k0, 1.0)
    want = N.quiet_reason(m, pre, rel_pre, k0, 1.0, 3.0)
    assert want == "sd"
    for post in (np.zeros(500), rng.normal(0, 1e5, 500), np.full(500, np.nan)):
        y = np.concatenate([pre, post])
        rel = np.concatenate([rel_pre, np.full(500, 60.0)])
        assert N.quiet_reason(m, y, rel, k0, 1.0, 3.0) == want
    early = np.concatenate([rng.normal(0, 1e4, 3000), pre])  # before the window (FIT_S = 3600 s at 1 s)
    assert N.quiet_reason(m, early, np.full(early.size, -5.0), early.size, 1.0, 3.0) == want


class FarDays:
    """Real-day arrays for draw_far: per station a noisy, flat or quiet record over the drawn span."""

    def __init__(self, kinds, n_by_band, rng):
        self.days = {DAY}
        self.row = {STATIONS[i].sid: i for i in range(len(kinds))}
        self.arr = {}
        for band, n in n_by_band.items():
            a = np.zeros((len(kinds), n), np.int32)
            for i, k in enumerate(kinds):
                a[i] = {"noisy": np.round(rng.normal(0, 200, n)), "flat": np.full(n, 77.0),
                        "quiet": np.round(rng.normal(0, 0.4, n)), "loud": np.round(rng.normal(0, 4e4, n))}[k]
            self.arr[band] = a

    def array(self, day, band):
        return self.arr[band]

    def channel(self, day, sid, band):
        return ("00", "LHZ" if band == "w" else "BHZ", "r")


def _far_setup(kinds, post_s=300.0):
    rng = np.random.default_rng(21)
    n_by_band = {b: round((SW.NPRE_S + post_s) / dt) for b, dt in SW.BAND_DT.items()}
    rd = FarDays(kinds, n_by_band, rng)
    lat = {n: {b: {"pairs": [[1.0, 4.0]]} for b in ("w", "p")} for n in NETS}
    setup = SimpleNamespace(stations=STATIONS[:len(kinds)], rd=rd, modelled=[], latency=lat,
                            fs_of=lambda day, sid, band: (2.0**23, False))
    ends = {k: round(post_s / SW.BAND_DT[b]) for k, b in SW.BAND_OF.items()}
    return setup, ends


def test_generator_leaves_quiet_channels_out_and_draws_the_rest_as_before(monkeypatch):
    """draw_far leaves the flat and the low-sd stations' channels out (both bands), and (world 6) the one whose noise
    could reach the clip margin, lists them with the reason, and the kept channels are exactly those drawn with the
    rules off: the left-out channels' draws are still made."""
    kinds = ["noisy", "flat", "quiet", "noisy", "loud"]
    setup, ends = _far_setup(kinds)
    u, sw = SW.U_MIN_S, 1800
    out, dropped, quiet, loud = SW.draw_far(setup, DAY, u, sw, np.random.default_rng(5), ends)
    assert dropped == []
    assert sorted((q["id"], q["reason"]) for q in quiet) == sorted(
        [(f"{STATIONS[1].sid}.{b}", "flat") for b in ("w", "p")] + [(f"{STATIONS[2].sid}.{b}", "sd") for b in ("w", "p")])
    assert all(q["sd"] < 3.0 for q in quiet)
    assert sorted((q["id"], q["reason"]) for q in loud) == [(f"{STATIONS[4].sid}.{b}", "noise") for b in ("p", "w")]
    assert sorted((c.sid, c.key) for c in out) == sorted((STATIONS[i].sid, k) for i in (0, 3) for k in ("lh", "pw"))
    assert all(c.fs == 2.0**23 and c.n_clip == 0 for c in out)
    monkeypatch.setattr(SW, "quiet_of", lambda *a, **k: None)
    monkeypatch.setattr(SW, "loud_of", lambda *a, **k: None)
    off, _, quiet_off, loud_off = SW.draw_far(setup, DAY, u, sw, np.random.default_rng(5), ends)
    assert quiet_off == [] and loud_off == [] and len(off) == 10
    by_off = {(c.sid, c.key): c for c in off}
    for c in out:
        np.testing.assert_array_equal(c.y, by_off[c.sid, c.key].y)
        assert c.model == by_off[c.sid, c.key].model


def test_oracle_refuses_records_holding_a_quiet_channel(tmp_path, monkeypatch):
    """read_channels applies the same rule to the records it reads: a written channel whose model's sd is below
    3 counts (or whose record before the switch is flat) stops the oracle."""
    origin = ORIGINS[1]
    modelled = [1, 3, 5]
    Rs_ep = {key: SimpleNamespace(stations=[STATIONS[i] for i in modelled
                                            if key == "lh" or STATIONS[i].sid not in NO_P], dt=SW.BAND_DT[b])
             for key, b in SW.BAND_OF.items()}
    monkeypatch.setattr(SW, "day_responses", lambda Rs, F, rd, day: (Rs_ep, None))
    setup = SimpleNamespace(Rs=None, F=None, rd=None)
    for spoil in ("sd", "flat"):
        ep = episode(np.random.default_rng(8), modelled)
        c = next(c for c in ep["channels"] if c.s >= 0 and c.key == "lh")
        if spoil == "sd":
            c.model = {**c.model, "sigma": 2.5}
        else:
            c.y[:c.k_switch] = 5.0
        edir = tmp_path / spoil / "events" / "ev"
        SW.write_files(edir, origin, ep, setup_of(modelled), HS.write_event)
        fields = json.loads(json.dumps(SW.hidden_fields(ep, "ev", [1, 2], [0.0, 3.0], 4.0, None)))
        with pytest.raises(ValueError, match=f"quiet rule leaves out \\({spoil}\\)"):
            SW.read_channels(edir, origin, fields, setup, HS.read_band)


def test_hidden_fields_list_the_quiet_channels():
    ep = episode(np.random.default_rng(9), [0, 1])
    ep["quiet"] = [{"id": f"{STATIONS[4].sid}.p", "reason": "sd", "sd": 0.4}]
    f = SW.hidden_fields(ep, "ev", [1], [0.0], 4.0, None)
    assert f["quiet"] == ep["quiet"] and f["version"] == SW.WORLD_VERSION == "v3seis-world-7"
    assert SW.config.QUIET_SD_COUNTS == 3.0 and SW.config.describe()["quiet_sd_counts"] == 3.0


# ============================================================================ world 6: full scale, clipping, loud channels


def test_loud_rule_offset_record_noise_and_kept():
    """noise.loud_reason (world.loud_of): "offset" when the mean is at or past the clip level, "record" when a real
    sample before the switch is, "noise" when 10 stationary sds plus twice the fit window's largest deviation plus 1
    reach the margin (full scale / 16); otherwise kept. It reads only the record before the switch."""
    rng = np.random.default_rng(13)
    fs = 2.0**23
    lev = fs - SW.LK.clip_margin(fs)
    n = 5000
    base = {"phi": [0.5], "sigma": 300.0, "mean": 1000.0}
    y = 1000.0 + np.round(rng.normal(0, 340, n))
    rel = np.full(n, -5.0)
    assert SW.loud_of(base, y, rel, n, 1.0, fs) is None
    assert SW.loud_of({**base, "mean": lev}, y, rel, n, 1.0, fs) == "offset"
    assert SW.loud_of({**base, "mean": -lev - 1.0}, y, rel, n, 1.0, fs) == "offset"
    early = y.copy()
    early[10] = -lev                                         # before the fit window, but before the switch
    assert SW.loud_of(base, early, rel, n, 1.0, fs) == "record"
    big = {**base, "sigma": fs / 16 / 10 / 1.1547}           # 10 marginal sds (AR(1), phi 0.5) = the margin
    assert SW.loud_of(big, y, rel, n, 1.0, fs) == "noise"
    wild = y.copy()
    wild[-20] = 1000.0 + fs / 32                             # twice the deviation reaches the margin
    assert SW.loud_of(base, wild, rel, n, 1.0, fs) == "noise"
    post = np.r_[y, np.full(300, lev + 5.0)]                 # samples after the switch are never read
    assert SW.loud_of(base, post, np.r_[rel, np.full(300, 10.0)], n, 1.0, fs) is None
    assert SW.config.LOUD_SD == 10.0 and SW.config.describe()["clip"]["margin_div"] == 16


def test_oracle_refuses_records_holding_a_loud_channel(tmp_path, monkeypatch):
    """read_channels applies the loud rule to the records it reads, with the published full scale: a written channel
    whose model's mean is at the clip level, or whose record before the switch reaches it, stops the oracle."""
    origin = ORIGINS[1]
    modelled = [1, 3, 5]
    Rs_ep = {key: SimpleNamespace(stations=[STATIONS[i] for i in modelled
                                            if key == "lh" or STATIONS[i].sid not in NO_P], dt=SW.BAND_DT[b])
             for key, b in SW.BAND_OF.items()}
    monkeypatch.setattr(SW, "day_responses", lambda Rs, F, rd, day: (Rs_ep, None))
    setup = SimpleNamespace(Rs=None, F=None, rd=None)
    lev = 2.0**23 - SW.LK.clip_margin(2.0**23)
    for spoil in ("offset", "record"):
        ep = episode(np.random.default_rng(8), modelled)
        c = next(c for c in ep["channels"] if c.s >= 0 and c.key == "lh")
        if spoil == "offset":
            c.model = {**c.model, "mean": lev}
        else:
            c.y[c.k_switch - 5] = lev + 3.0
        edir = tmp_path / spoil / "events" / "ev"
        SW.write_files(edir, origin, ep, setup_of(modelled), HS.write_event)
        fields = json.loads(json.dumps(SW.hidden_fields(ep, "ev", [1, 2], [0.0, 3.0], 4.0, None)))
        with pytest.raises(ValueError, match=f"loud rule leaves out \\({spoil}\\)"):
            SW.read_channels(edir, origin, fields, setup, HS.read_band)


def test_clipped_samples_are_published_at_full_scale_and_read_back(tmp_path, monkeypatch):
    """Format 3: a channel's clipped samples are written as +-full_scale_counts, the band entry carries the full
    scale, the format's check counts them and refuses a sample past it, and the oracle reads them back as its
    channel's clipped samples (Channel.fs)."""
    origin = ORIGINS[0]
    modelled = [1, 3, 5]
    ep = episode(np.random.default_rng(12), modelled)
    c = next(c for c in ep["channels"] if c.s >= 0 and c.key == "pw")
    fs = c.fs
    k = c.k_switch + np.array([400, 401, 402, 900])
    c.y[k] = [fs, fs, -fs, fs]
    c.n_clip = 4
    edir = tmp_path / "events" / "ev"
    SW.write_files(edir, origin, ep, setup_of(modelled), HS.write_event)
    m = json.loads((edir / "seismic" / "stations.json").read_text())
    assert m["format"] == HS.FORMAT == SW.FORMAT == "tsunamisim-seismic/3"
    assert all(e["full_scale_counts"] == 2**23 for s in m["stations"] for e in s["bands"].values())
    assert HS.check_event(edir / "seismic")["p"]["clipped"] == 4
    Rs_ep = {key: SimpleNamespace(stations=[STATIONS[i] for i in modelled
                                            if key == "lh" or STATIONS[i].sid not in NO_P], dt=SW.BAND_DT[b])
             for key, b in SW.BAND_OF.items()}
    monkeypatch.setattr(SW, "day_responses", lambda Rs, F, rd, day: (Rs_ep, None))
    fields = json.loads(json.dumps(SW.hidden_fields(ep, "ev", [1, 2], [0.0, 3.0], 4.0, None)))
    assert next(x for x in fields["channels"] if x["id"] == c.sid and x["band"] == "p")["n_clip"] == 4
    chans, _ = SW.read_channels(edir, origin, fields, SimpleNamespace(Rs=None, F=None, rd=None), HS.read_band)
    ch = next(x for x in chans if x.sid == c.sid and x.store == "pw")
    assert ch.fs == fs and int(np.sum(np.abs(ch.y[ch.k_switch:]) == fs)) == 4
    c.y[k[0]] = fs + 1.0                                     # past full scale: the format's check stops it
    SW.write_files(tmp_path / "bad" / "events" / "ev", origin, ep, setup_of(modelled), HS.write_event)
    with pytest.raises(SystemExit, match="past full scale"):
        HS.check_event(tmp_path / "bad" / "events" / "ev" / "seismic")


# ============================================================================ the publish strip (option A, v3-desk-5)

MARK = 1_234_567                                     # every unmodelled sample, so a leak shows in any file


def _dark_episode(tmp_path, modelled, seed=11):
    from tsunamisim_v3.seismic import desk as DK

    origin = ORIGINS[1]
    ep = episode(np.random.default_rng(seed), modelled)
    for c in ep["channels"]:
        if c.s < 0:
            c.y[np.isfinite(c.y)] = MARK
    full = tmp_path / "full" / "events" / "ev"
    SW.write_files(full, origin, ep, setup_of(modelled), HS.write_event)
    fields = json.loads(json.dumps(SW.hidden_fields(ep, "ev", [1, 2], [0.0, 3.0], 4.0, None)))
    return origin, ep, full, fields, DK.dark_channels(fields)


def test_the_strip_writes_what_the_generator_writes_without_the_unmodelled_channels(tmp_path):
    """Stripping the unmodelled channels gives, byte for byte, the files of the same episode drawn without them (a
    station without that channel: an outage); none of their samples is left in any file."""
    modelled = [1, 3, 5, 6]
    origin, ep, full, fields, dark = _dark_episode(tmp_path, modelled)
    assert dark == {(c.sid, SW.BAND_OF[c.key]) for c in ep["channels"] if c.s < 0} and len(dark) > 5
    pub = tmp_path / "pub" / "seismic"
    chk = HS.strip_channels(full / "seismic", pub, dark, fields["release"])
    out = tmp_path / "out" / "events" / "ev"
    SW.write_files(out, origin, {**ep, "channels": [c for c in ep["channels"] if c.s >= 0]}, setup_of(modelled),
                   HS.write_event)
    for n in HS.FILES:
        assert (pub / n).read_bytes() == (out / "seismic" / n).read_bytes(), n
    assert chk == HS.check_event(out / "seismic") and chk["stations"] == len(STATIONS)
    for band in ("w", "p"):
        assert MARK in np.concatenate([x for _t, x in HS.read_band(full / "seismic", band).values()])
        assert MARK not in np.concatenate([x for _t, x in HS.read_band(pub, band).values()])
    m = json.loads((pub / "stations.json").read_text())
    assert [s["id"] for s in m["stations"]] == [s.sid for s in STATIONS]
    assert all(("latency_s" in s) == bool(s["bands"]) for s in m["stations"])


def test_the_strip_with_nothing_dark_copies_the_files(tmp_path):
    _origin, _ep, full, fields, _dark = _dark_episode(tmp_path, [0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert _dark == set()
    HS.strip_channels(full / "seismic", tmp_path / "same", set(), fields["release"])
    for n in HS.FILES:
        assert (tmp_path / "same" / n).read_bytes() == (full / "seismic" / n).read_bytes()


def test_the_strip_refuses_a_channel_not_listed(tmp_path):
    _origin, _ep, full, fields, dark = _dark_episode(tmp_path, [1, 3])
    with pytest.raises(SystemExit, match="not a listed station"):
        HS.strip_channels(full / "seismic", tmp_path / "x", dark | {("XX.NONE", "w")}, fields["release"])
    with pytest.raises(SystemExit, match="not a listed station"):
        HS.strip_channels(full / "seismic", tmp_path / "y", {(next(iter(NO_P)), "p")}, fields["release"])
    with pytest.raises(SystemExit, match="destination is the source"):
        HS.strip_channels(full / "seismic", full / "seismic", dark, fields["release"])


def test_the_oracles_channels_are_the_same_from_the_published_files(tmp_path, monkeypatch):
    """The oracle reads the modelled channels only, so its inputs (and so its seismic term) are the same from the
    season's files and from the published, stripped ones."""
    modelled = [1, 3, 5]
    origin, ep, full, fields, dark = _dark_episode(tmp_path, modelled)
    pub = tmp_path / "pub" / "events" / "ev"
    HS.strip_channels(full / "seismic", pub / "seismic", dark, fields["release"])
    Rs_ep = {key: SimpleNamespace(stations=[STATIONS[i] for i in modelled
                                            if key == "lh" or STATIONS[i].sid not in NO_P], dt=SW.BAND_DT[b])
             for key, b in SW.BAND_OF.items()}
    monkeypatch.setattr(SW, "day_responses", lambda Rs, F, rd, day: (Rs_ep, None))
    setup = SimpleNamespace(Rs=None, F=None, rd=None)
    a, _ = SW.read_channels(full, origin, fields, setup, HS.read_band)
    b, _ = SW.read_channels(pub, origin, fields, setup, HS.read_band)
    assert len(a) == len(b) == sum(c.s >= 0 for c in ep["channels"])
    for x, y in zip(a, b, strict=True):
        for k, v in vars(x).items():
            w = getattr(y, k)
            assert np.array_equal(v, w, equal_nan=True) if isinstance(v, np.ndarray) else v == w, k


# ============================================================================ world 7: rupture speeds x 1.13

KIN6 = ROOT / "data" / "v2" / "prior" / "kuril_kamchatka_kinematic.json"
KIN7 = ROOT / "data" / "v3" / "seismic" / "kinematic_v3w7.json"


def test_world7_kinematics_are_world6s_with_both_speed_ranges_times_1_13():
    import v2_generate_season as G

    k6, k7 = json.loads(KIN6.read_text())["kinematic"], json.loads(KIN7.read_text())["kinematic"]
    for key in ("v_r_km_s", "v_shallow_km_s"):
        assert k7[key] == [round(1.13 * v, 9) for v in k6[key]]
    assert {k: v for k, v in k7.items() if k not in ("v_r_km_s", "v_shallow_km_s", "sources", "status")} == \
        {k: v for k, v in k6.items() if k not in ("v_r_km_s", "v_shallow_km_s", "sources", "status")}
    assert G.seis_kinematic() == k7 and G.SEIS_KINEMATIC == KIN7
    assert "doi:10.1002/2015JB012426" in k7["sources"]["v_r_km_s"]


def test_world7_timing_pairs_with_world6_row_by_row():
    """The same draws: each row's speeds are world 6's times 1.13 (to the 6-decimal rounding), its rise time is world
    6's, and its unit onsets are world 6's divided by 1.13 before the onset lattice."""
    from tsunamisim_v2 import faults, kinematic, prior

    params = prior.load_params("kuril_kamchatka")
    basis = faults.load_basis("kuril_kamchatka")
    pr = prior.Prior(params, basis)
    seed, idx = 4242, list(range(12))
    scs = [pr.scenario(seed, i) for i in idx]
    ip = np.concatenate([[0], np.cumsum([len(s.units) for s in scs])])
    cat = SimpleNamespace(n=len(scs), indptr=ip, index=np.array(idx),
                          scenario_slip=lambda i: (list(scs[i].units), list(scs[i].slip_m)))
    k6, k7 = json.loads(KIN6.read_text()), json.loads(KIN7.read_text())
    t6 = SW.catalogue_timing(cat, params, basis, k6, seed)
    t7 = SW.catalogue_timing(cat, params, basis, k7, seed)
    assert np.allclose(t7["v_r_km_s"], 1.13 * t6["v_r_km_s"], rtol=0, atol=1.2e-6)
    assert np.allclose(t7["v_shallow_km_s"], 1.13 * t6["v_shallow_km_s"], rtol=0, atol=1.2e-6)
    assert np.array_equal(t7["rise_s"], t6["rise_s"])
    for i, sc in enumerate(scs):
        a = kinematic.unit_onsets_s(basis, sc, kinematic.draw(k6, seed, i, sc.m0_nm))
        b = kinematic.unit_onsets_s(basis, sc, kinematic.draw(k7, seed, i, sc.m0_nm))
        assert np.allclose(b, a / 1.13, rtol=1e-5, atol=1e-9)
    dt = Y.ONSET_DT_S
    assert np.all(np.abs(t7["onset_s"] - t6["onset_s"] / 1.13) <= dt / 2 + dt / (2 * 1.13) + 1e-9)
    assert t7["onset_s"].max() < t6["onset_s"].max()
