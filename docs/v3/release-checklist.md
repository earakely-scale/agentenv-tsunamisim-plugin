# Release checklist, 0.3.0

The steps in order. Each has a command, a check, a way back and the person who approves it. **M** is the maintainer;
**R** is whoever runs the release. If a check fails, stop at that step. Steps 1 to 10 change nothing outside this
machine and the release branch. Steps 11 to 14 are public, and each needs the maintainer's yes at that moment.

`PY` is `.venv/bin/python`. `RUNS` is the folder that holds `runs/`. `SECURE` is a folder outside the repository that only
you can read. `REPO` is `earakely-scale/TsunamiSimEnv-AgentEnv`, the id of both the dataset and the Space.

| Step | What | Approves |
|---|---|---|
| 1 | The science is in | M |
| 2 | No leak in what the agent sees | M |
| 3 | Model round | M (money) |
| 4 | Branch and version | R |
| 5 | Config values | M (seismogram option) |
| 6 | Draft build and results | R |
| 7 | Sentences | M |
| 8 | Final builds | R |
| 9 | Validate | R |
| 10 | Scan and commit | R |
| 11 | Merge and tag the repository | M |
| 12 | Push the dataset | M |
| 13 | Push the Space | M |
| 14 | Look at it as a stranger | M |

## 1. The science is in

```bash
for S in m2r3 m3jt2 m3ca2 m3al2 m3pc2; do $PY - "$RUNS/runs/v2/seasons/$S" <<'EOF'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); r = json.loads((d / "report.json").read_text()); b = json.loads((d / "sbc.json").read_text())
print(d.name, r["label"], r.get("n_rows"), "headroom", r["gate"]["pass"], "calibration", b["reliability"]["pass"])
EOF
done
```

**Check:** five lines, label `season`, 2,000 or more episodes, headroom `True`. Calibration under the 2026-12-26 rule is `True`, or the
maintainer has decided in writing to release with the miss stated. Also in and written up: the gauge fix's gate on 500 episodes
per season, G6's re-run, the nonlinear check. The Mwp check and decisiveness on the other four zones are in, or known-gaps says
they were not measured.
**Way back:** none needed; nothing is changed.

**Then the task selection** ([`model-runs.md`](model-runs.md), "The main score"). Every season's play rows are on the
current code (each row's `score_version` is `v3-score-1`) and the calibration gates have run. Record the quiet draw's seed in the
notes first, then:

```bash
$PY scripts/v3_select_tasks.py --seasons $(for S in m2r3 m3jt2 m3ca2 m3al2 m3pc2; do echo $RUNS/runs/v2/seasons/$S; done) \
    --seed <N> --out $RUNS/runs/selection.json --tasks-out $RUNS/runs/tasks
```

**Check:** the counts it logs per season (labelled, main, quiet, shortfall, unlabelled); `MAIN_SET_COUNTS` in known-gaps says them,
a shortfall included. The file stays hidden: it is in no season root and no bundle, and only its rule and counts are published.
**Way back:** delete the file; nothing else is changed.

## 2. No leak in what the agent sees

```bash
$PY -m pytest -q tests/test_v2_present.py tests/test_v3_seis_tools.py tests/test_agentenv_v2.py
$PY scripts/run_episode.py --policy R3 --data-root $RUNS/runs/v2/seasons/m2r3/root --events <one id> --run leakcheck
```

**Check:** the tests pass with the seismic tools in the session. The maintainer reads the prompt, every tool description, every
seismic tool's output and every error of one full episode, and finds nothing that says or hints that the event is simulated, a test
or scored. The list to go through is in "Leaks to close" below.
**Way back:** fix the text, raise the prompt or presentation version, repeat.

## 3. Model round

See [`model-runs.md`](model-runs.md). `$PY scripts/v3_model_round.py plan --selection $RUNS/runs/selection.json`, then `run ... --selection $RUNS/runs/selection.json --go`: the round plays main-set tasks and one quiet task, never a dropped one.
**Check:** `plan` prints the main and quiet tasks each model plays; `status` shows spending under the cap and at least two complete pairs; `score-logs ... --selection` prints no WARNING.
**Way back:** stop it with Ctrl-C; the ledger keeps what was spent, and the runs are not published until step 12.

## 4. Branch and version

```bash
git fetch origin && git switch -c release/0.3.0 origin/v3-start
sed -i.bak 's/^version = "0.2.0"/version = "0.3.0"/' pyproject.toml && rm pyproject.toml.bak
uv build --wheel -o build/dist && uv venv --python 3.11 build/wheelcheck
uv pip install --python build/wheelcheck/bin/python build/dist/agentenv_tsunamisim-0.3.0-*.whl
(cd build && wheelcheck/bin/python -I -c "import tsunamisim_v2.oracle, tsunamisim_v3.seismic.lik; print('ok')")
```

**Check:** `ok`. **Way back:** `git switch -` and delete the branch.

## 5. Config values

`build/values-config.json`: `{"RUN_MODEL_1": "claude-opus-5-6", "RUN_MODEL_2": "gpt-6.1-terra", "SEISMOGRAMS_PUBLISHED": "<all, models, none or a count>", "TASK_SELECTION_FILE": "runs/selection.json"}`

```bash
HP="$PY scripts/hub_placeholders.py --registry hub/v3/placeholders.json"
$HP fill build/values-config.json --write && $HP left --stage config
TSUNAMISIM_RUNS=$RUNS/runs $PY scripts/hub_seasons.py check-config hub/v3/release.json
```

Then make each season's `model_runs` in `hub/v3/release.json` what `v3_model_round.py status` printed, if it differs.
**Check:** `left` prints `{}`; every season has `dir_exists: true`. **Way back:** `git checkout hub/v3/release.json`.

## 6. Draft build and results

```bash
TSUNAMISIM_RUNS=$RUNS/runs $PY scripts/hub_dataset.py --config hub/v3/release.json --out build/hf-dataset --allow-placeholders
$HP suggest --dataset build/hf-dataset --out build/values.json
```

**Check:** `problems` is empty, and each value agrees with the source it names. **Way back:** delete `build/`.

## 7. Sentences

Write the values under `to_do` into `build/values.json` (`needs_a_person` in the list says which, `how` says from what). State
failures as failures. Then:

```bash
$HP fill build/values.json --write && $HP left && $HP check
```

**Check:** `left` prints `{}`, `check` lists no problem, and the maintainer has read README.md, `docs/v3/known-gaps.md`,
`docs/CONTRACT-v3.md` and the card once as a reader would. Set the date in CHANGELOG.md.
**Way back:** `git checkout README.md docs hub/v3`.

## 8. Final builds

```bash
rm -rf build/hf-dataset build/hf-space
TSUNAMISIM_RUNS=$RUNS/runs $PY scripts/hub_dataset.py --config hub/v3/release.json --out build/hf-dataset
TSUNAMISIM_RUNS=$RUNS/runs $PY scripts/hub_space.py --config hub/v3/release.json --out build/hf-space
```

**Check:** both finish without `--allow-placeholders`; `placeholders_left` is `[]`; `fidelity_differ` is `{}`. The builders
stop on a placeholder in any release file, stand-in seismograms, a dry-run season, a run with a warning, or a seismic key
outside the format. If the size changed after the values were filled, correct `DATASET_GB`. **Way back:** delete `build/`.

## 9. Validate

```bash
$PY -m pytest tests -q --ignore=tests/test_collector.py
S=m2r3; $PY scripts/hub_seasons.py unpack --dataset build/hf-dataset --season $S --dest build/rt/$S
$PY scripts/run_episode.py --policy R3 --data-root build/rt/$S/root --events <three ids> --run rt --runs-dir build/rt/runs
$PY scripts/v2_season_report.py score-logs --season $S --out build/rt/$S --runs build/rt/runs/rt \
    --selection build/rt/$S/selection.json
(cd build/hf-space && python3 -m http.server 8000 --bind 127.0.0.1)
```

**Check:** the tests pass; R3's score and regret from the unpacked season equal its published row; in a browser at 1400 and 390 pixels, one
replay per season opens with an empty console, the SIMULATED banner, its seismograms, picks and magnitudes, and no STAND-IN
or DRY RUN label anywhere: `$PY scripts/hub_seasons.py labels --dataset build/hf-dataset --space build/hf-space` exits 0,
with every archive opened. It allows only the exact strings of `LABEL_ALLOWED` in `scripts/hub_seasons.py`, each in its
own file with its reason beside it: the status lines of three V2 research records published as written
(`data/v2/prior/kinematic_directivity_8m.json`, `data/v2/prior/sensitivity_8m.json`,
`data/v2/magstream/final_error_check.json`) and the viewer's two banners in `app.js`, shown only for a DRY RUN season
or stand-in seismograms, which a release build refuses. Any other hit fails.
**Way back:** back to the step that made the error.

## 10. Scan and commit

```bash
$PY scripts/hub_seasons.py expand build/hf-dataset --out build/scan/dataset
$PY scripts/hub_seasons.py expand build/hf-space --out build/scan/space
$PY scripts/hub_seasons.py private-names build/hf-dataset
umask 077; mkdir -p $SECURE
for S in m2r3 m3jt2 m3ca2 m3al2 m3pc2; do
  $PY -I -c "import json,sys; sys.stdout.write(str(json.load(open(sys.argv[1]))['season']['seed']))" \
      $RUNS/runs/v2/seasons/$S/manifest.json > $SECURE/$S.seed
  grep -c -F -f $SECURE/$S.seed $RUNS/runs/v2/seasons/$S/manifest.json
  grep -r -a -l -F -f $SECURE/$S.seed build/scan build/hf-dataset build/hf-space | wc -l
done
grep -r -a -l -F -e "$(dirname "$HOME")/" -e /private/ build/scan build/hf-dataset build/hf-space | wc -l
git add README.md CHANGELOG.md docs hub/v3 pyproject.toml && git diff --cached > build/staged.diff && grep -c -F -f <(cat $SECURE/*.seed) build/staged.diff
```

**Check:** `private_names` is empty; per season the first count is above 0 (the needle works) and the second is 0; the other
counts are 0. The seismograms are compressed: `expand` opens the archives and the arrays, and the format's allow-list covers
their keys. Also scan for the bucket name, the account number and the key file, as in the V2 checklist. Then
`git commit -m "Release 0.3.0"` and `git push -u origin release/0.3.0`. `expand` needs as much free disk as the unpacked
dataset. **Way back:** `git revert` the commit; delete `$SECURE` when the release is done.

## 11. Merge and tag the repository (public)

```bash
gh pr create --base main --head release/0.3.0 --title "Release 0.3.0" --body-file CHANGELOG.md
gh pr merge --merge                                   # the maintainer, after reading it
git fetch origin && git tag v0.3.0 origin/main && git push origin v0.3.0
```

**Check:** the README on GitHub renders with no placeholder. **Way back:** `git revert -m 1 <merge>` in a new PR; delete the tag
with `git push origin :v0.3.0`.

## 12. Push the dataset (public)

First keep a name for what is there now, so that it can be put back:

```bash
hf repos tag create $REPO v0.2.0 --repo-type dataset
hf upload $REPO build/hf-dataset . --repo-type dataset --delete "*" --commit-message "TsunamiSimEnv 0.3.0"
hf repos tag create $REPO v0.3.0 --repo-type dataset
```

Over about 50 GB one commit may fail. Then use `hf upload-large-folder $REPO build/hf-dataset --repo-type dataset`, which can
be resumed but deletes nothing, and remove the old season folders with `hf repos delete-files`.

**Check:** the page shows the new card, the three configs load in the viewer, and `hf download $REPO manifest.json --repo-type dataset`
equals the local file. The old season names are gone from the file list.
**Way back:** `hf download $REPO --repo-type dataset --revision v0.2.0 --local-dir build/old`, then upload `build/old` with
`--delete "*"`. The old files stay in the repository's history under the tag either way.

## 13. Push the Space (public)

```bash
hf repos tag create $REPO v0.2.0 --repo-type space
hf upload $REPO build/hf-space . --repo-type space --delete "*" --commit-message "TsunamiSimEnv 0.3.0 replays"
```

**Check:** the default replay opens with an empty console, and its links reach the dataset and the repository.
**Way back:** as step 12, with `--repo-type space`. Do steps 12 and 13 within the hour: in between, the Space shows replays of
seasons the dataset no longer has.

## 14. Look at it as a stranger

On another machine or in a clean folder: clone the repository, follow the README's quick start with one season, and play R3 on
three episodes. **Check:** it works as written. **Way back:** fix the README in a PR.

## Leaks to close before step 2

Found while preparing the release, for the owners of the seismic tools, the generator and the prompt:

1. **The bands' drafted text** says the W band "carries the earthquake's signal below about 10 mHz only ... above 10 mHz
   the channel is the station's recorded noise". No real channel is like that; it says the signal was added. Say instead: "Use the
   long-period channel below 10 mHz only." That is true and is what an operator would be told.
2. **"Differ from any one Earth model's prediction"** in the same draft reads as a description of a generator. Say: "Amplitudes and times
   at single stations are often off by tens of percent and some seconds."
3. **The record changes at the origin.** The noise becomes stationary and loses its glitches exactly there, and the P band's
   signal window starts to the sample. An agent that plots an hour before and after can see it. This is a known limit; the
   tools should not point to it.
4. **The set of stations in an episode depends on its zone** (stations 5 to 90 degrees from every source), which gives
   away the source region before any location is released. Offer the same list whatever the zone, with a plain "no data" where
   there is none.
5. **Docstrings and names.** Tool descriptions must not name design notes, stores, rows or gates. The picker's docstring on `v3-start`
   still says "virtual time" (fixed on `v3-seis-tools`).
6. **Identical processing time** for every W-phase run. Vary it as a real program's would, as part of the season's draw.
7. **The current prompt and presentation do not mention the seismic tools.** They need a new version, checked by the same word list
   as the rest.
