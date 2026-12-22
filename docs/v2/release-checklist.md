# V2 release checklist (M5: V2 replaces V1)

What to do, in order, to release V2: fill the placeholders, build the dataset and the Space from the release
config, validate them, scan them, and push the repository, the dataset and the Space. Everything up to step 9 runs
offline and writes only under `build/`; steps 10 to 12 are the maintainer's, and they are the only network writes.

Conventions: `S` is one release season's name; `RUNS` is the folder that holds `runs/` (the seasons and the model
runs); the builders get `TSUNAMISIM_RUNS=$RUNS/runs`, under which the config's `runs/...` paths resolve (`runs/x` is
read as `$TSUNAMISIM_RUNS/x`; leave it unset to use the repository's own `runs/`); `SECURE` is a folder outside the
repository, readable only by you (`umask 077`), for the seed needle files. Commands run from the repository root
with `.venv/bin/python` (README, "Quick start").

The placeholders are listed once, in `hub/v2/placeholders.json`: what each is, how to get it, and the files it is in.
Placeholders of stage `config` name the seasons and the model runs; `results` and `versions` are numbers and words
that only a finished build can give. Never type a number by hand that a file can give: `hub_placeholders.py suggest`
reads them from the draft build.

## 0. Before you start

Each item must be true. If one is not, stop.

- [ ] **Five seasons**, generated, merged and played (`docs/v2/oracle.md`, "Commands"), one per source zone in the
      release: Kuril-Kamchatka (`m2r2`), Japan Trench and Cascadia (train), Peru-Chile and Aleutians (held out).
      Tonga-Kermadec is deferred (its prior gate failed; `docs/v2/PLAN.md`, "the M3 prior gates"); its entry in
      `hub/v2/release.json` has `"include": false` and the reason, and a zone is turned on or off with that one key.
      Each season directory has `root/`, `oracle/` (or `refined/`), `rows/`, `report.json` and `sbc.json`, and none
      is a dry run (`report.json` `label` is `season`).
- [ ] **Gates.** For every season: `report.json` `gate.pass` is true (ρ(R3) ≥ 0.25), and `sbc.json`
      `reliability.pass` is true, or the maintainer has decided what the release says about a miss. For V2
      (2026-12-22): three seasons miss the SBC gate, and they are released with the miss disclosed and fixed in a
      follow-up (`docs/v2/oracle.md`, "The release seasons: the SBC gate and late p − hit"); a judged decile outside
      ±0.06 would have gone back to the maintainer first.
- [ ] **The oracle's cost check** (`report.json` `cost_calibration.bayes`) is understood and the maintainer has
      decided what the release says about it (it is not honest on m2r1; `docs/v2/oracle.md`).
- [ ] **The magnitude-stream re-test** on M ≥ 7 events after 2026-12-01 is done (PLAN decision 12).
- [ ] **Model runs** on the seasons whose entry in `hub/v2/release.json` lists `model_runs` (for V2, `m2r2` only:
      five episodes per model, `pick --strata` with two threat, two advisory and one null; the maintainer's decision
      of 2026-12-22), with the current prompt and presentation (`p6-v2t1` and
      `tsunamisim_v2.present.PRESENT_VERSION` as of the release: `score-logs` warns on another prompt, the Space
      builder on another prompt or presentation), each run folder named `runs/<S>-<tag>`, each scored:
      ```bash
      EV=$(.venv/bin/python scripts/v2_season_report.py pick --season S --n <N>)
      .venv/bin/python scripts/run_episode.py --model <model> --base-url https://<endpoint>/v1 --reasoning-effort high \
          --data-root runs/v2/seasons/S/root --events "$EV" --run S-<tag> --tag <tag> --parallel 8 --resume \
          --progress --awareness-probe
      .venv/bin/python scripts/v2_season_report.py score-logs --season S --runs runs/S-<tag> --tag <tag>
      .venv/bin/python scripts/v2_season_report.py report --season S
      ```
      `score-logs` prints no WARNING line for these runs (a release build refuses a run with warnings), and every
      episode asked the awareness probe (`--awareness-probe`; a release build refuses a run without it).
- [ ] **The tests pass** on the release commit: `.venv/bin/python -m pytest tests -q --ignore=tests/test_collector.py`.

## 1. Branch

```bash
git switch main && git pull && git switch -c release/v2
```

## 2. Fill the config placeholders

Write the season names and the model tags into a values file outside the repository, for example
`build/values-config.json` (the Kuril-Kamchatka season, `m2r2`, is already written in the config):

```json
{"SEASON_JAPAN_TRENCH": "<name>", "SEASON_CASCADIA": "<name>", "SEASON_PERU_CHILE": "<name>",
 "SEASON_ALEUTIANS": "<name>", "RUN_MODEL_1": "<tag>", "RUN_MODEL_2": "<tag>"}
```

```bash
.venv/bin/python scripts/hub_placeholders.py fill build/values-config.json            # what it would change
.venv/bin/python scripts/hub_placeholders.py fill build/values-config.json --write
.venv/bin/python scripts/hub_placeholders.py left --stage config                      # must print {} (exit 0)
TSUNAMISIM_RUNS=$RUNS/runs .venv/bin/python scripts/hub_seasons.py check-config hub/v2/release.json
```

`check-config` must show every season with `dir_exists: true` and its episode count. `"episodes": "all"` publishes
every episode of a season; to publish fewer, set it to a number (the first N in play order) or to `"models"` (only
the episodes some model run of the season played). The choice is the maintainer's (`docs/hub.md`, "V2: sizes").

## 3. Bump the version

Set `version` in `pyproject.toml` to `0.2.0` (the maintainer's decision; `hub_placeholders.py suggest` lists any
other value under `problems`), then check the wheel:

```bash
uv build --wheel -o build/dist
uv venv --python 3.11 build/wheelcheck && uv pip install --python build/wheelcheck/bin/python build/dist/*.whl
(cd build && wheelcheck/bin/python -I -c "import tsunamisim_v2.present, tsunamisim_v2.oracle, tsunamisim_v2.regret; print('ok')")
```

## 4. Draft builds

```bash
TSUNAMISIM_RUNS=$RUNS/runs .venv/bin/python scripts/hub_dataset.py --config hub/v2/release.json --out build/hf-dataset \
    --allow-placeholders
```

The build stops if a season is a dry run, if a model run has a warning, or if a published task would show the agent
an id or a word that says simulated or exercise. Read its JSON summary: `data_check` must have no missing,
mismatched or unlisted file.

## 5. Fill the results and versions

```bash
.venv/bin/python scripts/hub_placeholders.py suggest --dataset build/hf-dataset --out build/values.json
```

Open `build/values.json`. `values` holds what the files give, `sources` where each came from, `to_do` what is left,
`problems` what stops the release (for example published logs played with another presentation than the code's:
re-run those episodes). Check each value against its source. Then add the values only a person can write, in plain words and with nothing
the files do not show:

- `TIER1_READING`: what the Tier-1 table says (the README's "How to read this").
- `MODEL_RUN_DATES`: when the model runs were played.
- `MAGSTREAM_RETEST`: the re-test's result.
- `EC_HONESTY_STATUS`: the suggested numbers, with the sentence the maintainer decided on.
- `RELEASE_DATE`: the day you push.

```bash
.venv/bin/python scripts/hub_placeholders.py fill build/values.json --write
.venv/bin/python scripts/hub_placeholders.py left        # must print {} (exit 0)
.venv/bin/python scripts/hub_placeholders.py check       # must list no problems (exit 0)
```

Read the filled README.md, `docs/CONTRACT-v2.md` and `hub/v2/dataset/README.md` once, as a reader would.

## 6. Final builds

```bash
rm -rf build/hf-dataset build/hf-space
TSUNAMISIM_RUNS=$RUNS/runs .venv/bin/python scripts/hub_dataset.py --config hub/v2/release.json --out build/hf-dataset
TSUNAMISIM_RUNS=$RUNS/runs .venv/bin/python scripts/hub_space.py --config hub/v2/release.json --out build/hf-space
```

Neither takes `--allow-placeholders` now; both refuse a config or card with a placeholder left. The dataset build's
summary must show `placeholders_left: []`; the Space build's `fidelity_differ` must be `{}`.

## 7. Validate

```bash
.venv/bin/python -m pytest tests -q --ignore=tests/test_collector.py
.venv/bin/python - <<'EOF'
import json, pathlib
d = pathlib.Path("build/hf-dataset")
lb = json.loads((d / "leaderboard.json").read_text())
assert all(r["label"] != "DRY RUN" for r in lb["rows"]), "a DRY RUN row"
# models on one train season (2026-12-22 decision): the pooled-train model rows say so; no other warning passes
OK = ("", "played 1 of the 3 train seasons")
assert all((r["warnings"] or "") in OK for r in lb["rows"] if r["track"] == "tier1"), "a row with warnings"
for f in sorted(pathlib.Path("build/hf-space/data/replays").glob("v2-*.json")):
    r = json.loads(f.read_text())
    av = r["agent_view"]
    assert r["simulated"] and not r.get("warnings"), f
    assert av["fidelity"]["differ"] == 0 and av["matches_log_present"] is True, f
print("ok")
EOF
```

**Round trip** (one season, one model): the published files alone reproduce the published score.

```bash
rm -rf build/rt && .venv/bin/python scripts/hub_seasons.py unpack --dataset build/hf-dataset --season S --dest build/rt/S
M=build/hf-dataset/seasons/S/models/<label>
mkdir -p build/rt/run/episodes && cp $M/results.jsonl build/rt/run/
for f in $M/episodes/*.json.gz; do gunzip -c $f > build/rt/run/episodes/$(basename $f .gz); done
.venv/bin/python scripts/v2_season_report.py score-logs --season S --out build/rt/S --runs build/rt/run --label "<label>"
.venv/bin/python -c "
import json; a = json.load(open('$M/score.json')); b = json.load(open('build/rt/S/models/<label as file name>.json'))
print([k for k in a if a[k] != b[k]])"                      # must print ['run']
```

**The Space**, in a browser:

```bash
cd build/hf-space && python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/`, a simulated replay of each season (`?event=<id>&player=<tag>&t=3600`) and a real one.
Check: the SIMULATED banner on every simulated replay and none on real ones; "What the agent saw" fills as the
replay plays; the posterior chart and the regret column; the browser console is empty. Stop the server.

## 8. Scan

Every count must be 0. Expand every archive first, so grep sees every byte:

```bash
.venv/bin/python scripts/hub_seasons.py expand build/hf-dataset --out build/scan/dataset
.venv/bin/python scripts/hub_seasons.py expand build/hf-space --out build/scan/space
.venv/bin/python scripts/hub_seasons.py private-names build/hf-dataset          # {"private_names": []}
```

**Season seeds.** For each release season, write its seed to a needle file without printing it, check the needle
finds the seed where it is (a positive control), then scan:

```bash
umask 077; mkdir -p $SECURE
.venv/bin/python -I -c "import json,sys; sys.stdout.write(str(json.load(open('$RUNS/runs/v2/seasons/S/manifest.json'))['season']['seed']))" > $SECURE/S.seed
grep -c -F -f $SECURE/S.seed $RUNS/runs/v2/seasons/S/manifest.json             # > 0: the needle works
grep -r -a -l -F -f $SECURE/S.seed build/scan build/hf-dataset build/hf-space | wc -l   # 0
```

**Personal paths and secrets.** `HOMES` is the folder that holds home directories on this machine (the parent of
`$HOME`); `/private/` catches macOS temporary folders:

```bash
HOMES="$(dirname "$HOME")/"
grep -r -a -l -F -e "$HOMES" -e /private/ build/scan build/hf-dataset build/hf-space | wc -l   # 0
grep -r -a -l -F -f <your API key file> build/scan build/hf-dataset build/hf-space | wc -l            # 0
```

Add any other name that must not be published (a person's name, a host, a bucket) as one more `grep -i -E` line.

## 9. Commit the repository

```bash
git add README.md docs/CONTRACT-v2.md hub/v2/ pyproject.toml
git diff --cached > build/staged.diff
grep -c -F -f $SECURE/S.seed build/staged.diff                    # 0 for every season
grep -c -F -e "$HOMES" -e /private/ build/staged.diff               # 0
git commit -m "V2 release: fill the placeholders, version <version>"
```

## 10. Push the repository (maintainer)

```bash
git push -u origin release/v2
gh pr create --fill          # review, then merge to main
git tag v<version> && git push origin v<version>     # after the merge
```

## 11. Push the dataset (maintainer)

The V2 dataset replaces V1's contents: V1's top-level `results/`, `runs/`, `tasks/` and `data/` move under `real/`,
so the old paths must go. One commit that uploads the build and deletes every remote file not in it:

```bash
hf upload earakely-scale/TsunamiSimEnv-AgentEnv build/hf-dataset . --repo-type dataset --delete "*" \
    --commit-message "TsunamiSimEnv V2: simulated seasons and the real-event track"
```

If the build is too large for one commit, delete the old V1 paths first (`hf repos delete-files`), then use
`hf upload-large-folder earakely-scale/TsunamiSimEnv-AgentEnv build/hf-dataset --repo-type dataset`.
Then open the dataset page: the card renders, the `leaderboard`, `seasons` and `real_results` configs load in the
viewer, and the file count is under the Hub's advice (about 100,000).

## 12. Push the Space (maintainer)

The Space and the dataset share the id `earakely-scale/TsunamiSimEnv-AgentEnv`.

```bash
hf upload earakely-scale/TsunamiSimEnv-AgentEnv build/hf-space . --repo-type space --delete "*" \
    --commit-message "TsunamiSimEnv V2 replays"
```

Open the Space: the default view loads, a simulated replay shows the banner, the agent's view and the posterior,
and the browser console is empty.

## After the release

- Tier 2 (PLAN M4) ships as an update: its seasons are new entries in `hub/v2/release.json` with their own truth
  version; the builders, the dataset's `seasons` config and the Space's replay schema take them without change.
- The AgentEnv server serves both tracks (`docs/agentenv.md`, "V2 episodes"); a season's tasks are built with
  `scripts/desk_tasks.py --data-root <season>/root`.
- Tonga-Kermadec joins in an update once its prior passes the revisit: its season gets a name and
  `"include": true`.
