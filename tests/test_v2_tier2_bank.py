"""The Tier-2 bank's queue and S3 signing (scripts/v2_tier2_bank.py), without the network."""

import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("v2_tier2_bank", ROOT / "scripts" / "v2_tier2_bank.py")
bank = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bank)


def test_sigv4_matches_the_s3_documentation_example():
    # "Example: GET Object" in the S3 API reference (Signature Version 4, header authorization)
    # the documentation's published example key, split so that secret scanners do not flag it
    creds = {"key": "AKIA" + "IOSFODNN7EXAMPLE", "secret": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "token": ""}
    h = bank.sigv4("GET", "examplebucket.s3.amazonaws.com", "/test.txt", {}, {"Range": "bytes=0-9"},
                   bank.EMPTY_SHA256, creds, region="us-east-1",
                   now=dt.datetime(2013, 5, 24, tzinfo=dt.UTC))
    assert "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date," in h["authorization"]
    assert h["authorization"].endswith("Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41")


class FakeS3:
    """Objects in a dict, with S3's conditional create and listing (LastModified from a settable clock)."""

    def __init__(self):
        self.obj, self.now = {}, 1000.0

    def put(self, key, data, if_none_match=False):
        if if_none_match and key in self.obj:
            return 412
        b = data.read_bytes() if isinstance(data, Path) else (data.encode() if isinstance(data, str) else data)
        self.obj[key] = (b, self.now)
        return 200

    def get_bytes(self, key):
        return self.obj[key][0] if key in self.obj else None

    def list(self, prefix):
        return [(k, t, len(b)) for k, (b, t) in sorted(self.obj.items()) if k.startswith(prefix)]


def test_attempts_claim_once_and_requeue_on_give_back_or_stale_heartbeat():
    s3 = FakeS3()
    q = bank.Queue(s3, "qt")
    st = q.state()
    assert bank.Queue.next_attempt("b01-x-000", st, s3.now) == 1
    assert q.claim("b01-x-000", 1, {"iid": "i-a"})
    assert not q.claim("b01-x-000", 1, {"iid": "i-b"})           # the other box loses the race
    st = q.state()
    assert bank.Queue.next_attempt("b01-x-000", st, s3.now) is None  # held by a live box
    # a spot notice gives it back: attempt 2 is free at once
    s3.put(q.key("rel", "b01-x-000.a1.reclaim"), "{}")
    assert bank.Queue.next_attempt("b01-x-000", q.state(), s3.now) == 2
    assert q.claim("b01-x-000", 2, {"iid": "i-b"})
    # a box that vanishes without a notice: its attempt is free once the heartbeat is stale
    s3.put(q.key("hb", "b01-x-000.a2"), "{}")
    assert bank.Queue.next_attempt("b01-x-000", q.state(), s3.now + bank.STALE_S - 1) is None
    assert bank.Queue.next_attempt("b01-x-000", q.state(), s3.now + bank.STALE_S + 1) == 3
    # done is final
    s3.put(q.key("done", "b01-x-000"), "{}")
    assert bank.Queue.next_attempt("b01-x-000", q.state(), s3.now + 10 * bank.STALE_S) is None


def test_two_failures_give_a_task_up():
    s3 = FakeS3()
    q = bank.Queue(s3, "qt")
    for k in (1, 2):
        assert q.claim("t", k, {})
        s3.put(q.key("rel", f"t.a{k}.failed"), "{}")
    assert bank.Queue.next_attempt("t", q.state(), s3.now) is None
    q2 = bank.Queue(s3, "qt2")
    assert q2.claim("t", 1, {})
    s3.put(q2.key("rel", "t.a1.failed"), "{}")
    assert q2.claim("t", 2, {})
    s3.put(q2.key("rel", "t.a2.reclaim"), "{}")                   # a reclaim is not a failure
    assert bank.Queue.next_attempt("t", q2.state(), s3.now) == 3


def test_worker_claims_in_order_within_cores_blocks_and_life(tmp_path, monkeypatch):
    s3 = FakeS3()
    tasks = [{"id": f"b{b:02d}-s-{i:03d}", "season": "s", "index": i, "block": b, "threads": th, "est_core_h": e}
             for b, i, th, e in [(1, 0, 8, 60.0), (1, 1, 8, 60.0), (1, 2, 4, 10.0), (2, 3, 4, 10.0),
                                 (2, 4, 4, 10.0), (3, 5, 4, 10.0), (1, 6, 8, 400.0)]]
    s3.put("tier2/bank1/qt/tasks.json", json.dumps({"tasks": tasks, "lists": {}}))
    monkeypatch.setattr(bank, "T2", tmp_path)
    started = []
    w = bank.Worker(s3, "qt", "i-a", deadline=1e18, cores=24)
    w.tasks = tasks
    w.start = lambda t, k: (started.append(t["id"]),
                            w.active.__setitem__(t["id"], {"threads": int(t["threads"]), "k": k}))
    w.claim_more()
    # 8 + 8 + 4 + 4 = 24 cores; block 3 is two blocks past the lowest pending block, so it waits
    assert started == ["b01-s-000", "b01-s-001", "b01-s-002", "b02-s-003"]
    # a task whose expected wall time does not fit the box's remaining life is left for a fresh box
    w2 = bank.Worker(s3, "qt", "i-b", deadline=bank.time.time() + 3600.0 * 20, cores=8)
    w2.tasks = [tasks[-1]]
    w2.start = lambda t, k: started.append(t["id"])
    w2.claim_more()
    assert "b01-s-006" not in started
    # the control object may widen the window past the lowest unfinished block, never past its highest open block
    s3.put("tier2/bank1/qt/ctl/maxblock", json.dumps({"block": 3, "window": 2}))
    w3 = bank.Worker(s3, "qt", "i-c", deadline=1e18, cores=40)
    w3.tasks = tasks
    got = []
    w3.start = lambda t, k: (got.append(t["id"]), w3.active.__setitem__(t["id"], {"threads": int(t["threads"]), "k": k}))
    w3.check_ctl()
    assert w3.window == 2 and w3.maxblock == 3
    w3.claim_more()
    assert "b03-s-005" in got
    # a hyperthreaded box (cores > CORES) expects each run to take longer, so a task near its life is left
    t20 = {"id": "x", "threads": 4, "est_core_h": 40.0}   # 10 h * 1.15 = 11.5 h expected; * 1.25 + 0.25 = 14.6 h
    deadline = bank.time.time() + 3600.0 * 16
    assert bank.Worker(s3, "qt", "i-d", deadline=deadline, cores=32).fits_life(t20)
    assert not bank.Worker(s3, "qt", "i-e", deadline=deadline, cores=64).fits_life(t20)


def test_put_sends_content_md5():
    sent = {}

    class Rec(bank.S3):
        def __init__(self):
            pass

        def _req(self, method, key, query=None, headers=None, body=None, length=None, out=None, tries=5):
            sent.update(headers)
            return 200, {}, b""

    Rec().put("tier2/bank1/x", b"abc")
    import base64
    assert sent["content-md5"] == base64.b64encode(hashlib.md5(b"abc").digest()).decode()


def test_blocks_are_balanced_in_index_order_largest_first():
    lists = {s: {"episodes": [{"index": i, "mw": 7.5 + ((i * 7 + k) % 10) / 10} for i in range(12)]}
             for k, s in enumerate(["sa", "sb", "sc", "sd", "se"])}
    tasks = bank.make_tasks(lists, per_block=5, n_blocks=2)
    assert len(tasks) == 50
    for b in (1, 2):
        blk = [t for t in tasks if t["block"] == b]
        assert len(blk) == 25
        assert {(t["season"]) for t in blk} == set(lists)
        assert all(sum(1 for t in blk if t["season"] == s) == 5 for s in lists)
        assert sorted(t["index"] for t in blk if t["season"] == "sa") == list(range(5 * (b - 1), 5 * b))
        mws = [lists[t["season"]]["episodes"][t["index"]]["mw"] for t in blk]
        assert mws == sorted(mws, reverse=True)
    assert [t["block"] for t in tasks] == sorted(t["block"] for t in tasks)
    assert bank.threads_for(bank.est_core_h(7.5)) == 4 and bank.threads_for(bank.est_core_h(8.5)) == 8


def test_town_task_runs_the_town_case_and_post(tmp_path, monkeypatch):
    s3 = FakeS3()
    t = {"id": "t-hilo-alu-09912", "kind": "town", "town": "hilo", "row": 9912, "block": 1, "threads": 16,
         "est_core_h": 12.3, "catalogue": "cat.npz", "basis": "aleutians_zone",
         "town_topo": "runs/v3/towns/hilo/topo_hilo_town.tt3", "extra": ["--town-third"]}
    s3.put("tier2/bank1/towns1/q/tasks.json", json.dumps({"tasks": [t], "lists": {}}))
    monkeypatch.setattr(bank, "T2", tmp_path)
    monkeypatch.setattr(bank, "REPO", tmp_path / "repo")
    cmds = []

    class P:
        pid = 1

        def __init__(self, args, **kw):
            cmds.append(args[-1])

    monkeypatch.setattr(bank.subprocess, "Popen", P)
    w = bank.Worker(s3, "towns1/q", "i-a", deadline=1e18, cores=32)
    w.T = {"tasks": [t], "lists": {}}
    w.heartbeat = lambda tid: None
    w.start(t, 0)
    c = cmds[0]
    assert "--cat-row 9912 --catalogue raw/v2/catalogue/cat.npz --basis aleutians_zone --town hilo" in c
    assert "--town-topo runs/v3/towns/hilo/topo_hilo_town.tt3 --town-third" in c
    assert "--bank" not in c and "--episodes" not in c
    assert c.endswith("scripts/v3_towns.py post --run runs/v2/tier2/pilot/t-hilo-alu-09912.a0")
    assert bank.t_kind(w.T, t["id"]) == "town" and bank.t_kind({"tasks": [{"id": "b"}]}, "b") == ""
