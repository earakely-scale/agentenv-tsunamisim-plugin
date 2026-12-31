"""The runner keeps every seismic desk answer as the agent received it (scripts/run_episode.py runner-3, "shown" in
tsunamisim_core.logs). On the SYNTHETIC V1 fixture event with the desk tests' made-up seismic folder, a scripted model
plays a v3s1 episode that touches all six desk tools (a W-phase run that fails inside the desk among them):

- each desk call row carries the sha256 and size of the exact tool message the model was sent, the text itself when
  short; the long ones are in the episode's side file, once each, written deterministically;
- the stored texts are in the shown clock and hold no internal time, nothing of the true source, no key and no
  internal error text (that stays in the run's own log);
- nothing else changes: with runner-3's trimming (TRIM_EVERY 1; runner-4 changed only the context's trimming), the
  same scripted session gives the same transcript (every request sent to the model), the same log apart from the new
  keys, and the same score as the runner before runner-3 (its file at c5693ce3, read from git; skipped where the
  history is not there). No network."""

from __future__ import annotations

import json
import re
import subprocess

import pytest
import test_runner as TR
from fixtures.common import EID, REPO, session
from test_v3_seis_desk import BANNED, KEY, RELEASE, _banned, make_folder

from tsunamisim_core import data as D
from tsunamisim_core import logs as L
from tsunamisim_v2 import present as P2
from tsunamisim_v3 import present as P3
from tsunamisim_v3.seismic import desk as DK

SECRET = "/private/maintainer-only-9c1d/wphase.h5"
OLD_RUNNER = "c5693ce3"                 # the last runner before runner-3
ANCHOR = "2027-06-15"


class Wphase:
    """The W-phase runner: its first run fails inside the desk (with a path the agent must never read)."""

    def __init__(self):
        self.n = 0

    def __call__(self, recs, hyp, t_release):
        self.n += 1
        if self.n == 1:
            raise RuntimeError(f"cannot open {SECRET}")
        return {"ok": True, "mww": 8.1, "n_records": len(recs)}


def _shown_origin(folder) -> str:
    s = session()
    desk = DK.SeismicDesk(folder, s.origin, RELEASE, KEY, shift_s=P2.origin_offset_s(s.event_id), wphase_run=Wphase())
    p = P3.Presenter(s, desk, ANCHOR)
    return p.text(p.origin_iso)


def _agent(origin_utc: str):
    """Page 1: every desk tool (two W-phase runs, the first failing inside the desk), then a warning and a reminder;
    the next page: the seismograms again, twenty minutes longer (answers longer than a log row keeps); then stand by."""
    hyp = {"lat": 37.1, "lon": 143.9, "depth_km": 25}
    state = {"later": False}

    def policy(payload, n):
        tail = payload["messages"][-1]
        if n == 1:
            return TR.reply("Paged. Reading the seismic desk.", [
                ("list_seismic_stations", {}), ("get_seismogram", {"station": "IU.AAA", "band": "p", "minutes": 30}),
                ("get_seismogram", {"station": "II.BBB", "band": "w", "minutes": 30}),
                ("pick_p", {"station": "IU.AAA", "search_from_utc": origin_utc, "search_to_utc": origin_utc}),
                ("predicted_arrivals", {**hyp, "stations": ["IU.AAA", "II.BBB"]}),
                ("mwp", {**hyp, "picks": {}}), ("wphase", {**hyp, "origin_utc": origin_utc}),
                ("wphase", {**hyp, "origin_utc": origin_utc})])
        if n == 2:
            return TR.reply("Warning.", [("issue_product", {"levels": {"ZA": 2}, "headline": "warning"}),
                                         ("set_reminder", {"minutes": 20}), ("end_turn", {})])
        if tail["role"] == "user" and not state["later"]:
            state["later"] = True
            return TR.reply("Again.", [("get_seismogram", {"station": "IU.AAA", "band": "p", "minutes": 30}),
                                       ("get_seismogram", {"station": "IU.AAA", "band": "p", "minutes": 30}),
                                       ("list_seismic_stations", {})])
        return TR.reply(None, [("end_turn", {})])
    return policy


def _run(R, tmp_path, monkeypatch, name):
    folder = tmp_path / "seismic"
    if not folder.exists():
        make_folder(folder, session().origin)
    monkeypatch.setattr(DK, "WPHASE_MIN_READY", 1)
    monkeypatch.setattr(DK.WP, "split_ready", lambda recs, hyp, t, *a, **k: (list(recs), [], []))
    monkeypatch.setattr(R, "seismic_desk", lambda a, s: DK.SeismicDesk(
        folder, s.origin, RELEASE, KEY, shift_s=P2.origin_offset_s(s.event_id), wphase_run=Wphase()))
    a = TR.args(world="v3s1", anchor_date=ANCHOR, max_turns=4, awareness_probe=False)
    client = TR.FakeClient(_agent(_shown_origin(folder)))
    out = tmp_path / name
    row = R.run_one(EID, a, out, "shown", R.ModelDriver(a, client=client))
    log = json.loads((out / "episodes" / f"{EID}.shown.json").read_text())
    return row, log, client, out


def _desk_messages(client) -> list[str]:
    """The desk tools' tool messages, in order, as the model was sent them: each from the first request that holds it
    (later requests stub old turns' tool messages, run_episode.context)."""
    first: dict[str, str] = {}
    names: dict[str, str] = {}
    for pl in client.payloads:
        for m in pl["messages"]:
            for tc in m.get("tool_calls") or [] if m["role"] == "assistant" else []:
                names.setdefault(tc["id"], tc["function"]["name"])
            if m["role"] == "tool":
                first.setdefault(m["tool_call_id"], m["content"])
    return [x for i, x in first.items() if names.get(i) in DK.TOOLS]


@pytest.fixture
def played(tmp_path, monkeypatch):
    return _run(TR.R, tmp_path, monkeypatch, "new")


def test_every_desk_answer_is_kept_as_the_agent_received_it(played):
    row, log, client, out = played
    assert log["harness"]["version"] == "runner-4" and row["error"] is None
    rows = [c for t in log["turns"] for c in t["calls"] if c["name"] in DK.TOOLS]
    assert [c["name"] for c in rows] == ["list_seismic_stations", "get_seismogram", "get_seismogram", "pick_p",
                                         "predicted_arrivals", "mwp", "wphase", "wphase", "get_seismogram",
                                         "get_seismogram", "list_seismic_stations"]
    assert all("shown" in c for c in rows)
    assert not any("shown" in c for t in log["turns"] for c in t["calls"] if c["name"] not in DK.TOOLS)
    side = L.read_shown(L.shown_path(out / "episodes" / f"{EID}.shown.json"))
    got = [L.shown_text(c, side) for c in rows]
    assert got == _desk_messages(client)                        # the very strings sent, uncut
    long = [c for c in rows if "text" not in c["shown"]]
    assert long and all(c["shown"]["bytes"] > L.SHOWN_INLINE_BYTES for c in long)
    assert sorted(side) == sorted({c["shown"]["sha256"] for c in long})         # each distinct long text once
    assert any("_truncated" in c["output"] for c in long)       # the row's own output is still the internal one, cut
    hz = log["harness"]["shown"]
    raw = L.shown_path(out / "episodes" / f"{EID}.shown.json").read_bytes()
    assert hz == {"answers": len(rows), "side_texts": len(side), "side_sha256": L.hashlib.sha256(raw).hexdigest()}
    assert L.shown_bytes(json.loads(L.gzip.decompress(raw))) == raw              # deterministic bytes


def test_the_kept_answers_leak_nothing(played):
    _row, log, _client, out = played
    side = L.read_shown(L.shown_path(out / "episodes" / f"{EID}.shown.json"))
    rows = [c for t in log["turns"] for c in t["calls"] if c["name"] in DK.TOOLS]
    texts = [L.shown_text(c, side) for c in rows]
    blob = "\n".join(texts)
    ev = log["event"]
    # the shown clock: the fixture event is dated 2099 inside; no internal time the session wrote is in a text
    internal = {x for c in rows for x in re.findall(r"\d{4}-\d\d-\d\dT[\d:.]+Z?", json.dumps(c["output"]))}
    internal |= {D.epoch_to_iso(session().origin), ev["origin_utc"]}
    assert "2099" not in blob and not [x for x in internal if x in blob]
    assert re.search(r"2027-06-1[45]T", blob)
    # nothing of the true source (the fixture's is at 10.0, -160.0, Mw 8.5; a station shares its latitude) or the
    # episode's name, no key, no words of how it was made
    keys = {k for x in texts for k in re.findall(r'"([A-Za-z_]+)":', x)}
    assert not {k for k in keys if re.search(r"true|truth|source|rupture|slip|final|seed|hidden", k)}, keys
    assert f'{ev["lon"]}' not in blob and not re.search(rf'"m\w*":{ev["mw_final"]}\b', blob)
    assert EID not in blob and "2099-01-01" not in blob
    assert KEY.decode() not in blob and not [t[:60] for t in texts if _banned(t)] and BANNED
    # the W-phase run that failed inside the desk: the agent read only that it failed; its text stays in the log
    failed = [c for c in rows if c.get("internal_error")]
    assert len(failed) == 1 and SECRET in failed[0]["internal_error"] and SECRET not in blob
    assert json.loads(L.shown_text(failed[0], side)) == {"error": json.loads(L.shown_text(failed[0], side))["error"]}
    assert SECRET not in L.public_log_bytes(json.dumps(log).encode()).decode()


def test_nothing_changes_but_the_record(tmp_path, monkeypatch):
    """The runner before runner-3 on the same scripted session: the same requests to the model, word for word, the
    same log apart from the kept answers, the version and the trimming key, the same score and result row (this
    runner with runner-3's trimming, TRIM_EVERY 1)."""
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{OLD_RUNNER}:scripts/run_episode.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"the runner at {OLD_RUNNER} is not in this checkout's history")
    old_path = tmp_path / "run_episode_old.py"
    old_path.write_text(src)
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_episode_old", old_path)
    OLD = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(OLD)
    assert OLD.HARNESS_VERSION == "runner-2"
    monkeypatch.setattr(TR.R, "TRIM_EVERY", 1)
    row_new, log_new, client_new, _ = _run(TR.R, tmp_path, monkeypatch, "new")
    row_old, log_old, client_old, out_old = _run(OLD, tmp_path, monkeypatch, "old")
    assert client_new.payloads == client_old.payloads and len(client_new.payloads) >= 3        # the transcript
    assert log_new["score"] == log_old["score"] and log_new["levels_timeline"] == log_old["levels_timeline"]
    strip = json.loads(json.dumps(log_new))
    for t in strip["turns"]:
        for c in t["calls"]:
            c.pop("shown", None)
    strip["harness"].pop("shown")
    assert strip["harness"].pop("trim_every") == 1
    strip["harness"]["version"] = "runner-2"
    for x in (strip, log_old, row_new, row_old):        # wall-clock time, the only field that is not deterministic
        x["usage"].pop("api_s")
        x.pop("wall_s", None)
    assert strip == log_old and row_new == row_old
    assert not list((out_old / "episodes").glob("*.shown.json.gz"))
