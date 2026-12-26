"""Run ga-wphase offline on one job directory: ``python -I wphase_runner.py JOB/job.json``.

A separate program, started by ``wphase.run_job`` with the interpreter of a ga-wphase installation (commit
82d01638); it is the only file here that imports ga-wphase. Reads job.json (written by ``wphase.make_job``),
calls ``wphase.runwphase`` with local miniSEED and StationXML (no FDSN client, no network), and writes ga-wphase's
own JSON result (less its wall-clock CreationTime) to JOB/result.json. Plots and maps are off.

Licence: this file is Apache-2.0, like the rest of this repository. It imports ga-wphase (GPL-2.0-or-later), which is not
included here: install it separately, under its own licence. The program the two form
together is under GPL-3.0. See NOTICE.
"""

import json
import os
import sys


def main(job_path: str) -> int:
    job_dir = os.path.dirname(os.path.abspath(job_path))
    with open(job_path) as f:
        job = json.load(f)
    os.environ["WPHASE_GREENS_FUNCTIONS"] = job["greens_functions"]
    os.environ["WPHASE_OUTPUT_DIR"] = job_dir
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    import obspy
    from wphase import runwphase
    from wphase.psi.model import Event

    ev = job["event"]
    p = job["params"]
    event = Event(id=ev["id"], latitude=ev["latitude"], longitude=ev["longitude"], depth=ev["depth"],
                  time=obspy.UTCDateTime(ev["time"]))
    out_dir = os.path.join(job_dir, "wphase")
    os.makedirs(out_dir, exist_ok=True)
    result = runwphase(
        output_dir=out_dir, output_dir_can_exist=True, eqinfo=event,
        waveforms=obspy.read(os.path.join(job_dir, job["waveforms"])),
        inventory=obspy.read_inventory(os.path.join(job_dir, job["inventory"])),
        greens_functions_dir=job["greens_functions"], n_workers_in_pool=job["n_workers"],
        processing_level=p["processing_level"], wp_tw_factor=p["wp_tw_factor"], dist_range=p["dist_range"],
        use_only_z_components=p["use_only_z_components"], make_maps=False, make_plots=False, raise_errors=False)
    # The wall-clock CreationTime is the only field that differs between runs of the same job (measured: a rerun is
    # otherwise byte-identical); dropping it makes result.json a fixed function of the job.
    out = json.loads(result.json(sort_keys=True))
    out.pop("CreationTime", None)
    with open(os.path.join(job_dir, "result.json"), "w") as f:
        f.write(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
