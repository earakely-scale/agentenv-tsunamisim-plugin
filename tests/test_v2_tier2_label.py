"""The Tier-2 label job's guards (scripts/v2_tier2_label.py), without a box: one BLAS thread in every process, the
workers fitted to memory, and the projection that decides whether the run goes on."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "scripts" / "v2_tier2_label.py"
_saved = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                         "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}
_spec = importlib.util.spec_from_file_location("v2_tier2_label", JOB)
job = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(job)
for _k, _v in _saved.items():          # importing the job pins this process too: undo it for the other tests
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v


def test_the_blas_pin_comes_before_anything_that_can_load_numpy():
    # spot-81 (2026-12-30) set OMP_NUM_THREADS inside each forked worker, after the parent had loaded numpy: every
    # worker kept the parent's 64-thread OpenBLAS pool
    tree = ast.parse(JOB.read_text())
    body = tree.body[1:]
    pin = next(i for i, n in enumerate(body) if isinstance(n, ast.For) and "os.environ[" in ast.unparse(n))
    assert "'1'" in ast.unparse(body[pin]) or '"1"' in ast.unparse(body[pin])
    first = next(i for i, n in enumerate(body) if isinstance(n, (ast.Import, ast.ImportFrom))
                 and not (isinstance(n, ast.Import) and [a.name for a in n.names] == ["os"]))
    assert pin < first
    assert {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"} <= set(job.BLAS_ENV)
    for n in tree.body:                # numpy, scipy and the oracle's code load only inside functions
        if isinstance(n, ast.Import):
            assert not any(a.name.split(".")[0] in ("numpy", "scipy", "tsunamisim_v2", "tsunamisim_core")
                           for a in n.names)
        if isinstance(n, ast.ImportFrom):
            assert (n.module or "").split(".")[0] not in ("numpy", "scipy", "tsunamisim_v2", "tsunamisim_core")


def test_the_pin_holds_in_a_forked_worker_of_a_fresh_interpreter():
    # as on the box: a fresh interpreter without the variables, the job loaded, numpy imported, then a fork
    code = textwrap.dedent(f"""
        import importlib.util, json, os
        assert "OPENBLAS_NUM_THREADS" not in os.environ and "OMP_NUM_THREADS" not in os.environ
        sp = importlib.util.spec_from_file_location("j", {str(JOB)!r})
        j = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(j)
        import numpy
        numpy.ones((64, 64)) @ numpy.ones((64, 64))
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.write(w, json.dumps([j.blas_threads(), os.environ.get("OPENBLAS_NUM_THREADS")]).encode())
            os._exit(0)
        os.waitpid(pid, 0)
        print(json.dumps({{"parent": j.blas_threads(), "child": json.loads(os.read(r, 1000))}}))
    """)
    env = {k: v for k, v in os.environ.items() if k not in job.BLAS_ENV}
    out = json.loads(subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True,
                                    check=True).stdout)
    assert out["child"][1] == "1"
    if sys.platform.startswith("linux"):           # numpy's own OpenBLAS (macOS wheels use Accelerate: None)
        assert out["parent"] == 1 and out["child"][0] == 1
    else:
        assert out["parent"] in (None, 1) and out["child"][0] in (None, 1)


def test_workers_fit_memory_with_15_percent_free():
    # spot-81's peak (3.42 GB a worker, 14.6 GB shared): 57 workers on a 250 GB box, 25 (not 60) on spot-81's 123 GB
    for total, want in ((250.0, 57), (123.11, 25)):
        w = job.fit_workers(total, 3.42, 14.6)
        assert w == want
        assert w * 3.42 + 14.6 + 2.0 <= 0.85 * total
        assert (w + 1) * 3.42 + 14.6 + 2.0 > 0.85 * total
    assert job.fit_workers(1000.0, 3.42, 14.6) == 60


def test_lpt_hours():
    assert job.lpt_hours([], [3600.0] * 4, 2) == 2.0
    assert job.lpt_hours([7200.0], [3600.0, 3600.0], 2) == 2.0
    assert job.lpt_hours([0.0, 0.0], [10800.0, 3600.0, 3600.0, 3600.0], 2) == 3.0


def test_ratio_is_total_over_total_with_lower_bounds_and_a_spread():
    fin = [{"t1": 1000.0, "t2": 1000.0 * r, "elapsed": 1000.0 * r} for r in (1.0, 2.0, 3.0)]
    e = job.ratio_estimate(fin)
    assert e["R"] == 2.0 and e["R_hi"] >= 2.0 and e["n_done"] == 3
    long_ = {"t1": 4000.0, "t2": None, "elapsed": 1000.0}          # unfinished, below R x t1: counted at R x t1
    assert job.ratio_estimate(fin + [long_])["R"] == 2.0
    slow = {"t1": 1000.0, "t2": None, "elapsed": 5000.0}           # unfinished, already past: its time counts
    e2 = job.ratio_estimate(fin + [slow])
    assert e2["R"] == (6000.0 + 5000.0) / 4000.0 and e2["R_hi"] >= 5.0
    w = job.ratio_estimate([{"t1": 100.0, "t2": 100.0, "elapsed": 100.0},
                            {"t1": 10000.0, "t2": 30000.0, "elapsed": 30000.0}])
    assert abs(w["R"] - 30100.0 / 10100.0) < 1e-4                   # not the mean of the ratios (2.0)
    assert job.ratio_estimate([long_])["R"] is None


def test_projection_against_the_line():
    b = {"spent_before": 478.33, "rate_high": 1.625, "rate_launch": 1.42, "overhead_h": 0.75, "launch_margin_h": 0.1}
    p = job.projection(2.0, [(3600.0, 1800.0)], [3600.0] * 56, 57, 1.0, b)
    assert p["left_h"] == 2.0 and abs(p["end_h"] - 3.85) < 1e-9
    assert p["all_in_high"] == round(478.33 + 3.85 * 1.625, 2)
    assert job.projection(4.0, [], [36000.0] * 57, 57, 2.0, b)["all_in_high"] > 520.0
