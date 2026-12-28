#!/usr/bin/env python3
"""Tier-2 bank on spot boxes: a work queue kept in the transfer bucket, and the worker each box runs.

Standard library only, so that a fresh box can run it with the system Python before anything is installed.

The queue lives under one prefix (``tier2/bank1/<queue>/``); nothing in it is ever deleted or overwritten except the
heartbeats and the box logs:

    tasks.json                 the tasks in claim order, the runtime's and the episode lists' pinned SHA-256s
    claim/<task>.a<k>          attempt k of a task, created only if absent (If-None-Match: *), so one box wins it
    hb/<task>.a<k>             the attempt's heartbeat, rewritten every few minutes
    rel/<task>.a<k>.<why>      the attempt given back: reclaim (spot notice), life (the box's end), failed, kill
    done/<task>                the task finished: created once, after its results are stored and checked
    fail/<task>                the task failed twice and is not tried again
    res/<task>/a<k>/...        case.json, cost.json, series.npz, run.log.gz, pipe.log.gz (town tasks, kind "town":
                               also fields.npz, fields.json, timing.csv)
    ctl/stop                   no new claims anywhere (the money stop); ctl/kill: stop every run and give it back
    ctl/maxblock               the highest block a box may start, and how many blocks past the lowest unfinished
                               one it may reach (JSON {"block": n, "window": w}; w defaults to 1)
    ctl/deadline-<iid>         a later end for one box (JSON {"deadline": epoch s}); only ever extends it
    ctl/interrupt-<iid>        treated exactly like a spot interruption notice (the requeue test)
    log/<iid>.log              the box's log: task names, attempts, timings and states only

An attempt is free to take when the task has no done/ or fail/ object and its latest attempt was given back or its
heartbeat is older than ``STALE_S``. A reclaimed run starts again from zero: the solver is deterministic, so a task's
result does not depend on how often it was interrupted (restarts from a checkpoint change the time steps).

Each box: user data schedules ``shutdown -h +LIFE`` (shutdown behaviour terminate), then runs ``bootstrap``, which
fetches and checks the runtime, and starts ``worker`` as a systemd unit whose exit shuts the box down. The worker
claims tasks while cores are free and the box's remaining life covers the task's expected wall time, runs the pilot's
``case``, ``run`` and ``collect`` stages, stores the results, and exits when nothing is left that it can take.

The bucket name comes from the environment (``T2_BUCKET``); it is never written to the repository or to the logs.
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import gzip
import hashlib
import hmac
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

REGION = os.environ.get("AWS_REGION", "us-west-2")
ROOT_PREFIX = "tier2/bank1/"
IMDS = "169.254.169.254"
STALE_S = 15 * 60          # a heartbeat older than this frees its attempt
HB_S = 120                 # heartbeat period
POLL_S = 60                # how often a box looks for work
CORES = 32                 # c7i.16xlarge: 32 physical cores; step 1 measured the box full at 1-8 threads per run
MAX_FAILS = 2              # failed attempts before a task is given up
WALL_FACTOR = 1.15         # expected wall = est_core_h / threads * this (the box full)
LIFE_MARGIN = 1.25         # claim only if expected wall * this + 0.25 h fits the box's remaining life
HT_WALL = 1.3              # a box run with both hyperthreads of every core (cores > CORES): each run is slower
                           # (16 x 4 threads took 1.56 x the wall of 8 x 4 on step 1's box, 1.28 x the throughput)
T2 = Path("/opt/tsunamisim/t2")
REPO = T2 / "repo"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


# --------------------------------------------------------------------------------------------- SigV4 S3 client

def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def sigv4(method: str, host: str, path: str, query: dict, headers: dict, payload_hash: str, creds: dict,
          region: str = REGION, service: str = "s3", now: _dt.datetime | None = None) -> dict:
    """The request's headers with AWS Signature Version 4 (header form). ``headers`` are signed as given."""
    t = now or _dt.datetime.now(_dt.UTC)
    amzdate, day = t.strftime("%Y%m%dT%H%M%SZ"), t.strftime("%Y%m%d")
    h = {k.lower(): " ".join(str(v).split()) for k, v in headers.items()}
    h.update({"host": host, "x-amz-date": amzdate, "x-amz-content-sha256": payload_hash})
    if creds.get("token"):
        h["x-amz-security-token"] = creds["token"]
    signed = sorted(h)
    q = "&".join(f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(str(v), safe='-_.~')}"
                 for k, v in sorted(query.items()))
    creq = "\n".join([method, urllib.parse.quote(path, safe="/-_.~"), q, "".join(f"{k}:{h[k]}\n" for k in signed),
                      ";".join(signed), payload_hash])
    scope = f"{day}/{region}/{service}/aws4_request"
    sts = "\n".join(["AWS4-HMAC-SHA256", amzdate, scope, hashlib.sha256(creq.encode()).hexdigest()])
    k = _hmac(_hmac(_hmac(_hmac(("AWS4" + creds["secret"]).encode(), day), region), service), "aws4_request")
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    h["authorization"] = (f"AWS4-HMAC-SHA256 Credential={creds['key']}/{scope},SignedHeaders={';'.join(signed)},"
                          f"Signature={sig}")
    return h


class Creds:
    """Credentials from the environment (a laptop), else from the instance profile through IMDSv2 (a box)."""

    def __init__(self):
        self._c, self._exp = None, 0.0

    def get(self) -> dict:
        if os.environ.get("AWS_ACCESS_KEY_ID"):
            return {"key": os.environ["AWS_ACCESS_KEY_ID"], "secret": os.environ["AWS_SECRET_ACCESS_KEY"],
                    "token": os.environ.get("AWS_SESSION_TOKEN", "")}
        if self._c is None or time.time() > self._exp - 600:
            role = imds("/latest/meta-data/iam/security-credentials/").strip().splitlines()[0]
            d = json.loads(imds(f"/latest/meta-data/iam/security-credentials/{role}"))
            exp = _dt.datetime.strptime(d["Expiration"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.UTC)
            self._c = {"key": d["AccessKeyId"], "secret": d["SecretAccessKey"], "token": d["Token"]}
            self._exp = exp.timestamp()
        return self._c


def imds(path: str, timeout: float = 3.0) -> str | None:
    """GET an instance metadata path with an IMDSv2 token; None on 404."""
    c = http.client.HTTPConnection(IMDS, timeout=timeout)
    c.request("PUT", "/latest/api/token", headers={"X-aws-ec2-metadata-token-ttl-seconds": "300"})
    r = c.getresponse()
    tok = r.read().decode()
    c.request("GET", path, headers={"X-aws-ec2-metadata-token": tok})
    r = c.getresponse()
    body = r.read().decode()
    if r.status == 404:
        return None
    if r.status != 200:
        raise OSError(f"IMDS {path}: HTTP {r.status}")
    return body


class S3:
    def __init__(self, bucket: str, region: str = REGION):
        if "." in bucket:
            raise ValueError("bucket names with dots are not supported (virtual-hosted TLS)")
        self.bucket, self.region = bucket, region
        self.host = f"{bucket}.s3.{region}.amazonaws.com"
        self.creds = Creds()

    def _req(self, method: str, key: str, query: dict | None = None, headers: dict | None = None,
             body=None, length: int | None = None, out=None, tries: int = 5):
        path = "/" + key
        for i in range(tries):
            try:
                h = sigv4(method, self.host, path, query or {}, headers or {}, "UNSIGNED-PAYLOAD", self.creds.get(),
                          self.region)
                if length is not None:
                    h["content-length"] = str(length)
                c = http.client.HTTPSConnection(self.host, timeout=300)
                url = urllib.parse.quote(path, safe="/-_.~")
                if query:
                    url += "?" + urllib.parse.urlencode(sorted(query.items()), quote_via=urllib.parse.quote)
                if hasattr(body, "seek"):
                    body.seek(0)
                c.request(method, url, body=body, headers=h)
                r = c.getresponse()
                if out is not None and r.status == 200:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        out.write(b)
                    data = b""
                else:
                    data = r.read()
                c.close()
                if r.status >= 500 or r.status == 429:
                    raise OSError(f"HTTP {r.status}")
                return r.status, dict(r.getheaders()), data
            except (OSError, http.client.HTTPException):
                if i == tries - 1:
                    raise
                time.sleep(min(60, 2 ** i + 1))
                if out is not None:
                    out.seek(0)
                    out.truncate()
        raise AssertionError("unreachable")

    def put(self, key: str, data: bytes | str | Path, if_none_match: bool = False) -> int:
        """PUT an object (bytes or a file), with Content-MD5 so S3 rejects a damaged upload. Returns the HTTP status:
        200, or 412/409 when ``if_none_match`` and the key exists (or is being created by another request)."""
        if isinstance(data, str) and not isinstance(data, Path):
            data = data.encode()
        h = {}
        if isinstance(data, Path):
            md5 = hashlib.md5()
            with open(data, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    md5.update(b)
            n = data.stat().st_size
        else:
            md5, n = hashlib.md5(data), len(data)
        h["content-md5"] = base64.b64encode(md5.digest()).decode()
        if if_none_match:
            h["if-none-match"] = "*"
        if isinstance(data, Path):
            with open(data, "rb") as f:
                st, _, body = self._req("PUT", key, headers=h, body=f, length=n)
        else:
            st, _, body = self._req("PUT", key, headers=h, body=data, length=n)
        if st not in (200, 409, 412) or (st != 200 and not if_none_match):
            raise OSError(f"PUT {key}: HTTP {st} {body[:200]!r}")
        return st

    def get_bytes(self, key: str) -> bytes | None:
        st, _, body = self._req("GET", key)
        if st == 404:
            return None
        if st != 200:
            raise OSError(f"GET {key}: HTTP {st} {body[:200]!r}")
        return body

    def get_file(self, key: str, dest: Path, sha256: str | None = None) -> str:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        with open(tmp, "w+b") as f:
            st, _, body = self._req("GET", key, out=f)
        if st != 200:
            tmp.unlink(missing_ok=True)
            raise OSError(f"GET {key}: HTTP {st} {body[:200]!r}")
        got = sha256_file(tmp)
        if sha256 and got != sha256:
            tmp.unlink(missing_ok=True)
            raise OSError(f"GET {key}: sha256 does not match its pin")
        tmp.replace(dest)
        return got

    def list(self, prefix: str) -> list[tuple[str, float, int]]:
        """(key, last-modified epoch s, size) for every key under the prefix."""
        out, token = [], None
        ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
        while True:
            q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if token:
                q["continuation-token"] = token
            st, _, body = self._req("GET", "", query=q)
            if st != 200:
                raise OSError(f"LIST {prefix}: HTTP {st} {body[:200]!r}")
            x = ET.fromstring(body)
            for c in x.findall(f"{ns}Contents"):
                lm = _dt.datetime.strptime(c.find(f"{ns}LastModified").text[:19], "%Y-%m-%dT%H:%M:%S")
                out.append((c.find(f"{ns}Key").text, lm.replace(tzinfo=_dt.UTC).timestamp(),
                            int(c.find(f"{ns}Size").text)))
            if x.findtext(f"{ns}IsTruncated") == "true":
                token = x.findtext(f"{ns}NextContinuationToken")
            else:
                return out


def t_kind(T: dict, tid: str) -> str:
    """A task's kind: "town" for V3 town runs, "" for the bank's episodes."""
    return next((t.get("kind", "") for t in T["tasks"] if t["id"] == tid), "")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------ queue

class Queue:
    def __init__(self, s3, queue: str):
        self.s3, self.p = s3, f"{ROOT_PREFIX}{queue.strip('/')}/"

    def key(self, *parts: str) -> str:
        return self.p + "/".join(parts)

    def tasks(self) -> dict:
        return json.loads(self.s3.get_bytes(self.key("tasks.json")))

    def state(self) -> dict:
        """What the bucket says of every task: attempts claimed, given back, heartbeats, done, failed."""
        st = {"claim": {}, "hb": {}, "rel": {}, "done": set(), "fail": set()}
        for k, t, _ in self.s3.list(self.p + "claim/"):
            tid, a = k.rsplit("/", 1)[1].rsplit(".a", 1)
            st["claim"].setdefault(tid, {})[int(a)] = t
        for k, t, _ in self.s3.list(self.p + "hb/"):
            tid, a = k.rsplit("/", 1)[1].rsplit(".a", 1)
            st["hb"][(tid, int(a))] = t
        for k, t, _ in self.s3.list(self.p + "rel/"):
            name = k.rsplit("/", 1)[1]
            tid, rest = name.rsplit(".a", 1)
            a, why = rest.split(".", 1)
            st["rel"].setdefault(tid, {})[int(a)] = why
        st["done"] = {k.rsplit("/", 1)[1] for k, _, _ in self.s3.list(self.p + "done/")}
        st["fail"] = {k.rsplit("/", 1)[1] for k, _, _ in self.s3.list(self.p + "fail/")}
        return st

    @staticmethod
    def next_attempt(tid: str, st: dict, now: float, stale_s: float = STALE_S) -> int | None:
        """The attempt number a box may claim for this task now, or None (done, failed, or held by a live box)."""
        if tid in st["done"] or tid in st["fail"]:
            return None
        claims = st["claim"].get(tid, {})
        if not claims:
            return 1
        k = max(claims)
        rel = st["rel"].get(tid, {})
        if sum(1 for w in rel.values() if w == "failed") >= MAX_FAILS:
            return None
        if k in rel:
            return k + 1
        last = max(claims[k], st["hb"].get((tid, k), 0.0))
        return k + 1 if now - last > stale_s else None

    def claim(self, tid: str, k: int, body: dict) -> bool:
        return self.s3.put(self.key("claim", f"{tid}.a{k}"), json.dumps(body), if_none_match=True) == 200

    def ctl(self, name: str):
        b = self.s3.get_bytes(self.key("ctl", name))
        return None if b is None else (json.loads(b) if b.strip().startswith(b"{") else b.decode())


# ----------------------------------------------------------------------------------------------------- worker

class Worker:
    def __init__(self, s3, queue: str, iid: str, deadline: float, cores: int = CORES, dry: bool = False):
        self.q, self.s3, self.iid, self.deadline, self.cores, self.dry = Queue(s3, queue), s3, iid, deadline, cores, dry
        self.active: dict[str, dict] = {}
        self.logf = T2 / "bank.log"
        self.stop_reason = None
        self.last_hb = self.last_log = self.last_ctl = 0.0
        self.no_claims = False
        self.maxblock = None
        self.window = 1

    def log(self, msg: str) -> None:
        line = f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {self.iid} {msg}"
        print(line, flush=True)
        with open(self.logf, "a") as f:
            f.write(line + "\n")

    def push_log(self) -> None:
        try:
            self.s3.put(self.q.key("log", f"{self.iid}.log"), self.logf.read_bytes())
        except OSError as e:
            print("log upload failed:", e, flush=True)
        self.last_log = time.time()

    # -- setup: the pinned episode lists
    def setup(self) -> None:
        self.T = self.q.tasks()
        self.tasks = self.T["tasks"]
        ldir = REPO / "runs" / "v2" / "tier2" / "lists"
        for season, li in self.T["lists"].items():
            dest = ldir / f"{season}.json"
            self.s3.get_file(li["key"], dest, sha256=li["sha256"])
            d = json.loads(dest.read_text())
            if d.get("catalogue") and d["catalogue"] != li["catalogue"]:
                raise SystemExit(f"{season}: the list's catalogue is not the pinned one")
        self.log(f"setup: {len(self.tasks)} tasks, {len(self.T['lists'])} lists checked against their pins")

    # -- interruption: a real spot notice, or the test's control object
    def interrupted(self) -> str | None:
        try:
            if imds("/latest/meta-data/spot/instance-action", timeout=1.0) is not None:
                return "reclaim"
        except OSError:
            pass
        return None

    def check_ctl(self) -> None:
        self.last_ctl = time.time()
        if self.q.ctl(f"interrupt-{self.iid}") is not None:
            self.stop_reason = "reclaim"
        if self.q.ctl("kill") is not None:
            self.stop_reason = "kill"
        self.no_claims = self.q.ctl("stop") is not None
        mb = self.q.ctl("maxblock")
        self.maxblock = None if mb is None else int(mb["block"])
        self.window = 1 if mb is None else max(1, int(mb.get("window", 1)))
        d = self.q.ctl(f"deadline-{self.iid}")
        if d is not None and float(d["deadline"]) > self.deadline:
            self.deadline = float(d["deadline"])
            mins = max(1, int((self.deadline - time.time()) / 60))
            subprocess.run(["sudo", "-n", "/sbin/shutdown", "-h", f"+{mins}", "t2 max life (extended)"], check=False)
            self.log(f"life extended: shutdown in {mins} min")

    # -- running a task
    def free_cores(self) -> int:
        return self.cores - sum(r["threads"] for r in self.active.values())

    def fits_life(self, t: dict) -> bool:
        wall_h = float(t["est_core_h"]) / int(t["threads"]) * WALL_FACTOR * (HT_WALL if self.cores > CORES else 1.0)
        return time.time() + 3600.0 * (wall_h * LIFE_MARGIN + 0.25) < self.deadline

    def start(self, t: dict, k: int) -> None:
        tid, th = t["id"], int(t["threads"])
        name = f"{tid}.a{k}"
        py = f"{T2}/venv/bin/python -I scripts/v2_tier2_pilot.py"
        post = ""
        if t.get("kind") == "town":            # V3 towns (docs/v3/towns.md): a catalogue row with the town nest
            case = (f"{py} case --name {name} --cat-row {int(t['row'])} --catalogue raw/v2/catalogue/{t['catalogue']} "
                    f"--basis {t['basis']} --town {t['town']} --town-topo {t['town_topo']} "
                    + " ".join(t.get("extra", [])))
            post = f" && {T2}/venv/bin/python -I scripts/v3_towns.py post --run runs/v2/tier2/pilot/{name}"
        else:
            li = self.T["lists"][t["season"]]
            case = (f"{py} case --name {name} --episodes runs/v2/tier2/lists/{t['season']}.json "
                    f"--catalogue raw/v2/catalogue/{li['catalogue']} --basis {li['basis']} --index {int(t['index'])} "
                    "--bank " + " ".join(t.get("extra", [])))
        cmd = f"{case} && {py} run --name {name} --threads {th} && {py} collect --name {name}{post}"
        plog = REPO / "runs" / "v2" / "tier2" / "pilot" / f"{name}.pipe.log"
        plog.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, T2_EXE=str(T2 / "build/swe515lf/xgeoclaw"), T2_TREE=str(T2 / "clawpack-v5.15.0-lf"),
                   CLAW=str(T2 / "clawpack-v5.15.0"), CLAW_PYTHON=str(T2 / "venv/bin/python"),
                   LD_LIBRARY_PATH=str(T2 / "rtlib"))
        f = open(plog, "w")  # noqa: SIM115 (open for the life of the run; closed in finish/give_back)
        p = subprocess.Popen(["bash", "-c", "true" if self.dry else cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
        self.active[tid] = {"p": p, "k": k, "threads": th, "t0": time.time(), "name": name, "plog": plog, "f": f}
        self.log(f"start {name} threads {th}")
        self.heartbeat(tid)

    def heartbeat(self, tid: str) -> None:
        r = self.active[tid]
        body = {"iid": self.iid, "t": time.time(), "wall_s": round(time.time() - r["t0"])}
        try:
            self.s3.put(self.q.key("hb", f"{tid}.a{r['k']}"), json.dumps(body))
        except OSError as e:
            self.log(f"heartbeat {r['name']} failed: {e}")

    def give_back(self, tid: str, why: str) -> None:
        r = self.active.pop(tid)
        if r["p"].poll() is None:
            try:
                os.killpg(r["p"].pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            r["p"].wait()
        r["f"].close()
        try:
            self.s3.put(self.q.key("rel", f"{tid}.a{r['k']}.{why}"), json.dumps({"iid": self.iid, "t": time.time()}))
        except OSError as e:
            self.log(f"give back {r['name']} failed: {e}")
        self.log(f"gave back {r['name']} ({why}) after {round((time.time() - r['t0']) / 60, 1)} min")
        shutil.rmtree(REPO / "runs" / "v2" / "tier2" / "pilot" / r["name"], ignore_errors=True)

    def finish(self, tid: str) -> None:
        if self.stop_reason:                       # killed by the box's own stop: given back, not failed
            self.give_back(tid, self.stop_reason)
            return
        r = self.active[tid]
        r["f"].close()
        d = REPO / "runs" / "v2" / "tier2" / "pilot" / r["name"]
        ok = r["p"].returncode == 0
        files = {}
        if ok and not self.dry:
            cost = json.loads((d / "cost.json").read_text())
            ok = bool(cost.get("notes", {}).get("complete"))
        if not ok:
            self.log(f"{r['name']} failed (rc {r['p'].returncode})")
            tail = r["plog"].read_bytes()[-20000:]
            try:
                self.s3.put(self.q.key("res", tid, f"a{r['k']}", "pipe.failed.log.gz"), gzip.compress(tail))
            except OSError:
                pass
            self.give_back(tid, "failed")
            st = self.q.state()
            if sum(1 for w in st["rel"].get(tid, {}).values() if w == "failed") >= MAX_FAILS:
                self.s3.put(self.q.key("fail", tid), json.dumps({"iid": self.iid, "t": time.time()}),
                            if_none_match=True)
                self.log(f"{tid} given up after {MAX_FAILS} failures")
            return
        up = {}
        if not self.dry:
            for n in ("case.json", "cost.json", "series.npz") + (
                    ("fields.npz", "fields.json") if t_kind(self.T, tid) == "town" else ()):
                up[n] = d / n
            if t_kind(self.T, tid) == "town":
                up["timing.csv"] = d / "_output" / "timing.csv"
            for n, src in (("run.log.gz", d / "run.log"), ("pipe.log.gz", r["plog"])):
                gz = d / n
                gz.write_bytes(gzip.compress(src.read_bytes()))
                up[n] = gz
        for n, p in up.items():
            self.s3.put(self.q.key("res", tid, f"a{r['k']}", n), p)
            files[n] = sha256_file(p)
        body = {"iid": self.iid, "attempt": r["k"], "t": time.time(), "wall_s": round(time.time() - r["t0"]),
                "files": files}
        st = self.s3.put(self.q.key("done", tid), json.dumps(body), if_none_match=True)
        self.active.pop(tid)
        self.log(f"done {r['name']} in {round((time.time() - r['t0']) / 3600, 2)} h"
                 + ("" if st == 200 else " (already done by another attempt)"))
        shutil.rmtree(d, ignore_errors=True)

    def claim_more(self) -> None:
        if self.no_claims or self.stop_reason:
            return
        st, now = self.q.state(), time.time()
        free = self.free_cores()
        pending = [t for t in self.tasks if t["id"] not in st["done"] and t["id"] not in st["fail"]]
        if not pending:
            return
        lo = min(int(t["block"]) for t in pending)
        for t in pending:
            if free <= 0:
                break
            b = int(t["block"])
            if b > lo + self.window or (self.maxblock is not None and b > self.maxblock):
                break
            if t["id"] in self.active or int(t["threads"]) > free or not self.fits_life(t):
                continue
            k = Queue.next_attempt(t["id"], st, now)
            if k is None:
                continue
            if self.q.claim(t["id"], k, {"iid": self.iid, "t": now}):
                self.start(t, k)
                free = self.free_cores()

    def stop_all(self, why: str) -> None:
        for tid in list(self.active):
            self.give_back(tid, why)

    def run(self) -> int:
        def on_term(signum, frame):
            self.stop_reason = self.stop_reason or "life"
        signal.signal(signal.SIGTERM, on_term)
        self.setup()
        self.check_ctl()
        last_poll = 0.0
        while True:
            now = time.time()
            why = self.stop_reason or self.interrupted()
            if not why and now > self.deadline - 300:
                why = "life"
            if why:
                self.log(f"stopping: {why}")
                self.stop_all(why)
                self.push_log()
                return 0
            for tid, r in list(self.active.items()):
                if r["p"].poll() is not None and not self.stop_reason:
                    self.finish(tid)
                    last_poll = 0.0
            if now - self.last_hb > HB_S:
                for tid in self.active:
                    self.heartbeat(tid)
                self.last_hb = now
            if now - self.last_ctl > 30:
                self.check_ctl()
            if now - last_poll > POLL_S:
                self.claim_more()
                last_poll = time.time()
                if not self.active:
                    self.log("nothing left to take; exiting")
                    self.push_log()
                    return 0
            if now - self.last_log > 300:
                self.push_log()
            time.sleep(5)


# -------------------------------------------------------------------------------------------------- bootstrap

def bootstrap(s3, queue: str) -> None:
    """On a fresh box (as root): fetch the runtime the queue pins, check it, unpack it, start the worker."""
    q = Queue(s3, queue)
    T = q.tasks()
    rt = T["runtime"]
    dl = Path("/opt/t2dl")
    T2.mkdir(parents=True, exist_ok=True)
    for name in ("rt1.tar", "cat.tar", "code.tar"):
        p = dl / name
        s3.get_file(rt[name]["key"], p, sha256=rt[name]["sha256"])
        dest = T2 if name == "rt1.tar" else REPO
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(p), "-C", str(dest)], check=True)   # pinned above; keeps its symlinks
        p.unlink()
    shim = T2 / "pyshim"
    if not shim.exists():
        shim.symlink_to(T2 / "pyshim515")
    subprocess.run(["chown", "-R", "ubuntu:ubuntu", str(T2)], check=True)
    exe = T2 / "build/swe515lf/xgeoclaw"
    if sha256_file(exe) != rt["exe_sha256"]:
        raise SystemExit("solver executable does not match its pin")


# ---------------------------------------------------------------------------------------------------- the queue

def est_core_h(mw: float) -> float:
    """Expected core-hours of one bank episode, for scheduling and the cost ledger only (never for results): the cost
    runs of 2026-12-25/26 (7.8-72 core-h, flat above Mw 8.3), plus 20 % for T2-12 B's refinement, kept on the high
    side."""
    return round(1.2 * min(80.0, max(8.0, 10.0 + 100.0 * (float(mw) - 7.5))), 1)


def threads_for(core_h: float) -> int:
    return 8 if core_h >= 40.0 else 4


def make_tasks(lists: dict[str, dict], per_block: int = 5, n_blocks: int = 15, extra: list | None = None) -> list:
    """The bank's claim order, fixed in docs/v2/tier2.md before any gate result: block b holds episodes
    per_block*(b-1) .. per_block*b - 1 of every season (index order); inside a block the largest earthquakes first,
    so that the longest runs start first. ``lists``: season -> its episode list (already checked against its pin)."""
    tasks = []
    for b in range(1, n_blocks + 1):
        blk = []
        for season in sorted(lists):
            eps = {int(e["index"]): e for e in lists[season]["episodes"]}
            for i in range(per_block * (b - 1), per_block * b):
                e = eps[i]
                c = est_core_h(e["mw"])
                blk.append({"id": f"b{b:02d}-{season}-{i:03d}", "season": season, "index": i, "block": b,
                            "threads": threads_for(c), "est_core_h": c, "extra": list(extra or []), "_mw": e["mw"]})
        blk.sort(key=lambda t: (-t["_mw"], t["season"], t["index"]))
        for t in blk:
            t.pop("_mw")
        tasks.extend(blk)
    return tasks


def iid_now() -> str:
    return imds("/latest/meta-data/instance-id").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bucket", default=os.environ.get("T2_BUCKET"))
    ap.add_argument("--queue", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap")
    w = sub.add_parser("worker")
    w.add_argument("--deadline", type=float, required=True, help="epoch s at which the box ends (its max life)")
    w.add_argument("--cores", type=int, default=CORES)
    w.add_argument("--dry", action="store_true", help="claim and complete tasks without running them (tests)")
    sub.add_parser("status")
    pl = sub.add_parser("put-log", help="store a local log file as log/<name> in the queue (a box's boot log)")
    pl.add_argument("path")
    pl.add_argument("name")
    a = ap.parse_args()
    if not a.bucket:
        raise SystemExit("set T2_BUCKET or --bucket")
    s3 = S3(a.bucket)
    if a.cmd == "bootstrap":
        bootstrap(s3, a.queue)
    elif a.cmd == "worker":
        sys.exit(Worker(s3, a.queue, iid_now(), a.deadline, a.cores, a.dry).run())
    elif a.cmd == "put-log":
        Queue(s3, a.queue).s3.put(Queue(s3, a.queue).key("log", a.name), Path(a.path))
    elif a.cmd == "status":
        q = Queue(s3, a.queue)
        T, st, now = q.tasks(), q.state(), time.time()
        n = len(T["tasks"])
        running = sum(1 for t in T["tasks"] if t["id"] not in st["done"] and t["id"] in st["claim"]
                      and Queue.next_attempt(t["id"], st, now) is None)
        print(json.dumps({"tasks": n, "done": len(st["done"]), "failed": len(st["fail"]), "running": running,
                          "given_back": sum(len(v) for v in st["rel"].values())}))


if __name__ == "__main__":
    main()
