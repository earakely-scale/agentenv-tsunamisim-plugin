"""V3 seismic desk: the world's published files and hidden fields (tsunamisim_v3.seismic.world).

Leaks closed here (docs/v3/release-checklist.md, "Leaks to close"): every zone lists the same stations in the same
order, with no band where a station has no record (1); the event's seismic folder is the published format
(scripts/hub_seismic.py's write_event) and nothing else is added to the event folder (6); the release schedule (the
drawn packet phases, measured from the origin) is session-only, in the hidden fields, as is the switch from the real
record to the noise model (2a B); the written records start and end on whole 10 minutes of the data clock, the start
from the hidden switch and the end the same length after the origin for both bands and every zone (2, 2b A)."""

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
                    model={"phi": [0.5], "sigma": 1.0, "mean": 0.0}, k_switch=npre - round(sw / dt))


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
    e = SW._band_entry("LHZ", resp, "w")
    assert e == {"channel": "LHZ", "units": "m/s", "sensitivity": 6.3e8, "lowpass_hz": SW.config.W_LOWPASS_HZ,
                 "response": {"poles": [[-0.037, 0.037]], "zeros": [[0.0, 0.0]], "transfer": "LAPLACE (RADIANS/SECOND)",
                              "sensitivity_freq": 0.05, "polarity": -1.0}}
