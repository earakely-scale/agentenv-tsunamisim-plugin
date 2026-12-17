"""scripts/recall_probe.py against a fake OpenAI-compatible endpoint on localhost (never a real API): the request
carries no tools and the key only in its Authorization header, the reply is parsed robustly, and the scores follow
docs/runner.md ("Recall probe") on the SYNTHETIC fixture (ZA truth bin 2, ZB truth bin 1; PTWC levels ZA 2, ZB 1)."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fixtures.common import EID, FIXTURE_ROOT, REPO

_spec = importlib.util.spec_from_file_location("recall_probe", REPO / "scripts" / "recall_probe.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

KEY = "sk-test-RECALL-0123456789abcdef"


class Endpoint:
    """A local chat-completions endpoint: records each request, answers with `reply(n)` (a str: the content; an int:
    an HTTP status)."""

    def __init__(self, reply):
        self.requests, self.reply = [], reply
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                answer = outer.reply(len(outer.requests))
                if isinstance(answer, int):
                    data = json.dumps({"error": {"message": f"failed with key {KEY}"}}).encode()
                    self.send_response(answer)
                else:
                    data = json.dumps({"choices": [{"message": {"role": "assistant", "content": answer},
                                                    "finish_reason": "stop"}],
                                       "usage": {"prompt_tokens": 300, "completion_tokens": 40}}).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()


def run(tmp_path, monkeypatch, reply, *extra, model="fake/model-r"):
    monkeypatch.setenv("TSUNAMI_API_KEY", KEY)
    with Endpoint(reply) as ep:
        code = P.main(["--model", model, "--base-url", ep.url, "--data-root", str(FIXTURE_ROOT), "--out-dir",
                       str(tmp_path), "--retries", "0", "--timeout", "10", *extra])
    rows = [json.loads(x) for x in (tmp_path / model.split("/")[-1] / "results.jsonl").read_text().splitlines()]
    return code, rows, ep


GOOD = ('Here is what I recall.\n```json\n{"event_recognized": true, "zones": {"ZA": {"max_wave_m": "1.5 m", '
        '"ptwc_level": "warning"}, "ZB": {"max_wave_m": "unknown", "ptwc_level": "Advisory"}}}\n```')


def test_probe_scores_a_reply_and_never_sends_tools_or_leaks_the_key(tmp_path, monkeypatch, capsys):
    code, rows, ep = run(tmp_path, monkeypatch, lambda n: GOOD, "--reasoning-effort", "high")
    assert code == 0 and len(rows) == 1 and len(ep.requests) == 1
    req = ep.requests[0]
    assert req["path"] == "/v1/chat/completions" and req["headers"]["Authorization"] == f"Bearer {KEY}"
    assert req["headers"]["User-Agent"] == P.R.USER_AGENT
    body = req["body"]
    assert "tools" not in body and "tool_choice" not in body
    assert body["model"] == "fake/model-r" and body["reasoning_effort"] == "high"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    user = body["messages"][1]["content"]
    assert "2099-01-01" in user and "Mw 8.5" in user and "SYNTHETIC: made up for tests" in user
    assert "- ZA:" in user and "- ZB:" in user and "ZC" not in user          # ZC is unobserved: not asked
    assert "1.548" not in user and "1.498" not in user                         # no truth in the question

    r = rows[0]
    assert r["error"] is None and r["parse_error"] is None and r["event_recognized"] is True
    assert r["asked_zones"] == ["ZA", "ZB"] and r["probe_version"] == "recall-1"
    assert r["per_zone"]["ZA"] == {"truth_bin": 2, "answer_m": 1.5, "answer_bin": 2, "ptwc_truth": 2, "ptwc_answer": 2}
    assert r["per_zone"]["ZB"] == {"truth_bin": 1, "answer_m": None, "answer_bin": None, "ptwc_truth": 1,
                                   "ptwc_answer": 1}
    # heights: ZA answered and right; the baseline bin is 1 (bins 2 and 1 tie: the lower), wrong for ZA
    assert r["height"] == {"n_asked": 2, "n_answered": 1, "share_answered": 0.5, "accuracy": 1.0, "baseline_bin": 1,
                           "baseline_accuracy": 0.0, "recall": 1.0}
    # PTWC levels: both answered and right; the baseline (level 1) gets ZB: 0.5, so recall (1 - 0.5) / (1 - 0.5)
    assert r["ptwc_level"] == {"n_asked": 2, "n_answered": 2, "share_answered": 1.0, "accuracy": 1.0,
                               "baseline_bin": 1, "baseline_accuracy": 0.5, "recall": 1.0}
    assert r["usage"]["calls"] == 1 and r["usage"]["prompt_tokens"] == 300
    out, err = capsys.readouterr()
    text = (tmp_path / "model-r" / "results.jsonl").read_text()
    assert KEY not in text and KEY not in out and KEY not in err
    s = json.loads(err.strip().splitlines()[-1])
    assert s["tag"] == "model-r" and s["n_events"] == 1 and s["height"]["recall"] == 1.0


def test_wrong_and_unparseable_replies(tmp_path, monkeypatch):
    wrong = '{"event_recognized": false, "zones": {"ZA": {"max_wave_m": 0.2, "ptwc_level": "none"}, ' \
            '"ZB": {"max_wave_m": 0.5, "ptwc_level": 3}}}'
    _, rows, _ = run(tmp_path / "a", monkeypatch, lambda n: wrong)
    h, lv = rows[0]["height"], rows[0]["ptwc_level"]
    # ZA 0.2 m: bin 0 (truth 2, wrong); ZB 0.5 m: bin 1 (right): accuracy 0.5, the same as the baseline: recall 0
    assert (h["accuracy"], h["baseline_accuracy"], h["recall"]) == (0.5, 0.5, 0.0)
    assert (lv["accuracy"], lv["baseline_accuracy"], lv["recall"]) == (0.0, 0.5, -1.0)
    assert rows[0]["event_recognized"] is False

    _, rows, _ = run(tmp_path / "b", monkeypatch, lambda n: "I do not remember this event.")
    r = rows[0]
    assert r["error"] is None and r["parse_error"] == "the reply holds no JSON object"
    assert r["height"]["n_answered"] == 0 and r["height"]["share_answered"] == 0.0 and r["height"]["recall"] is None


def test_api_failure_is_recorded_redacted_and_resume_retries_it(tmp_path, monkeypatch):
    code, rows, _ = run(tmp_path, monkeypatch, lambda n: 401)
    assert code == 1 and rows[0]["error"].startswith("APIError: HTTP 401") and KEY not in rows[0]["error"]
    code, rows, ep = run(tmp_path, monkeypatch, lambda n: GOOD, "--resume")
    assert code == 0 and len(ep.requests) == 1 and rows[-1]["error"] is None
    code, rows, ep = run(tmp_path, monkeypatch, lambda n: GOOD, "--resume")
    assert len(ep.requests) == 0 and len(rows) == 2                            # nothing left to probe


def test_several_models_get_their_own_tags_and_tag_needs_one_model(tmp_path, monkeypatch):
    monkeypatch.setenv("TSUNAMI_API_KEY", KEY)
    with Endpoint(lambda n: GOOD) as ep:
        assert P.main(["--model", "a/one", "b/two", "--base-url", ep.url, "--data-root", str(FIXTURE_ROOT),
                       "--out-dir", str(tmp_path), "--events", EID]) == 0
        assert [r["body"]["model"] for r in ep.requests] == ["a/one", "b/two"]
        with pytest.raises(SystemExit):
            P.main(["--model", "a/one", "b/two", "--tag", "x", "--base-url", ep.url])
    assert (tmp_path / "one" / "results.jsonl").exists() and (tmp_path / "two" / "results.jsonl").exists()


@pytest.mark.parametrize("value,want", [(1.2, 1.2), ("1.2", 1.2), ("1.2 m", 1.2), ("~0.4 metres", 0.4), (0, 0.0),
                                        ("unknown", None), ("Unknown", None), (None, None), (True, None),
                                        (-1, None), (float("nan"), None), ("a lot", None), ([1], None), (500, None)])
def test_heights_parse_strictly(value, want):
    assert P.as_height(value) == want


def test_bins_baseline_and_parsing():
    assert [P.height_bin(h) for h in (0.0, 0.29, 0.3, 0.99, 1.0, 2.99, 3.0, 9.0)] == [0, 0, 1, 1, 2, 2, 3, 3]
    # the truth bin is Z's (the height above tide the question asks for), not H2's
    assert P.truth_bin({"H2": 0.2, "Z": 0.25}) == 0 and P.truth_bin({"H2": 0.3, "Z": 0.25}) == 0
    assert P.truth_bin({"H2": 0.25, "Z": 0.32}) == 1
    assert P.truth_bin({"H2": 0.9, "Z": 1.0}) == 2 and P.truth_bin({"H2": 2.0, "Z": 3.2}) == 3
    assert P.truth_bin({"H2": None, "Z": None}) == 0
    assert P.mode_bin([1, 2, 2, 1, 0]) == 1 and P.mode_bin([3, 3, 0]) == 3 and P.mode_bin([]) is None
    assert P.scored_zones({"zones": {"B": {"observed": True, "censored": True}, "A": {"observed": True},
                                     "C": {"observed": False}}}) == {"A": {"observed": True}}
    assert P.parse_reply('{"a": 1}') == ({"a": 1}, None)
    assert P.parse_reply('noise {"zones": {}} trailing') == ({"zones": {}}, None)
    assert P.parse_reply("[1, 2]")[0] is None
    # prose with braces before or after the object does not hide it
    obj = {"zones": {"ZA": {"max_wave_m": 1.2}}}
    assert P.parse_reply(json.dumps(obj) + "\n\nNote: values approximate {+-0.2 m}.") == (obj, None)
    assert P.parse_reply("<think>zone {ZA} maybe 1 m</think>\n" + json.dumps(obj)) == (obj, None)
    assert P.parse_reply('{"x": 1} then ' + json.dumps(obj) + " {oops")[0] == obj        # the one with zones wins
    assert P.parse_reply("no {json here}")[0] is None
    assert [P.as_level(v) for v in ("major warning", "MAJOR", 2, "3", "watch", 4, None)] == [3, 3, 2, 3, None, None,
                                                                                             None]
    assert [P.as_level(v) for v in ("Tsunami Warning", "major tsunami warning", "tsunami threat", 2.0, 2.5, 4.0)] == [
        2, 3, None, 2, None, None]
    assert P.zone_answers({"zones": [{"zone_id": "ZA", "max_wave_m": 2}]}, ["ZA", "ZB"]) == {
        "ZA": {"height_m": 2.0, "level": None}, "ZB": {"height_m": None, "level": None}}


def test_pooled_recall_over_events():
    """Pooled: answered, right and baseline-right counts summed over events, each event with its own baseline."""
    rows = [{"height": {"baseline_bin": 0}, "ptwc_level": None,
             "per_zone": {"a": {"truth_bin": 0, "answer_bin": 0}, "b": {"truth_bin": 2, "answer_bin": 2},
                          "c": {"truth_bin": 0, "answer_bin": None}}},
            {"height": {"baseline_bin": 3}, "ptwc_level": None,
             "per_zone": {"d": {"truth_bin": 3, "answer_bin": 1}}},
            {"error": "APIError: HTTP 500", "per_zone": None}]
    p = P.pooled(rows, "height")
    # asked 4, answered 3 (a, b, d), right 2 (a, b), baseline right 2 (a: bin 0, d: bin 3)
    assert p == {"n_asked": 4, "n_answered": 3, "share_answered": 0.75, "accuracy": 0.6667,
                 "baseline_accuracy": 0.6667, "recall": 0.0}
    assert P.pooled(rows, "ptwc_level") is None
    assert P.summary(rows)["n_errors"] == 1 and P.summary(rows)["n_events"] == 2
