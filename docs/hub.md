# The Hugging Face Space and dataset

Two builders turn run folders (`runs/<run>/results.jsonl` and `runs/<run>/episodes/<event_id>.<tag>.json`, the
episode logs of `src/tsunamisim_core/logs.py`) into folders ready to upload. Neither uploads anything; `build/` is
git-ignored.

A log is published without its private keys (`logs.PRIVATE_CALL_KEYS`: a call's `internal_error`, the exception
behind an "internal error", which can name local paths): the V1 and V2/V3 dataset builders copy each log through
`logs.public_log_bytes` (a log with no private key keeps its bytes) and the Space builders read logs through
`logs.public_log`. `tests/test_hub.py` and `tests/test_hub_v2.py` check that a path in one reaches no built file
(as built, 2026-12-28).

```bash
# the viewer Space: build/hf-space/
.venv/bin/python scripts/hub_space.py runs/refs runs/<model-run> [...]
# the dataset: build/hf-dataset/
.venv/bin/python scripts/hub_dataset.py runs/refs runs/<model-run> [...]
```

Both take any number of run folders; when the same (event, tag) is in several, the last folder given wins. Options:
`--out`, `--data-root`, `--label TAG=Name` (display names; models are otherwise named from their model id, e.g.
`openai/gpt-6.1-terra` with effort `high` becomes "GPT-6.1 Terra (high)"). `hub_space.py` also has `--rescore`
(score every log again with the current truth), `--no-isochrones` and `--default-event` (default
`2025-07-29-kamchatka`). `hub_dataset.py` also has `--gzip auto|all|none`, `--note TEXT` (a paragraph under the
leaderboard), `--card-only` and `--no-data`.

## The Space (`scripts/hub_space.py`)

Output: `index.html`, `style.css`, `app.js` (copied from `hub/space/`), `data/land.json` (Natural Earth coastlines),
`data/index.json`, `data/replays/<event_id>__<tag>.json` and `README.md` with the Space front matter (`sdk: static`,
title TsunamiSimEnv, `license: cc-by-nc-4.0`, `short_description` under 60 characters).

`data/index.json`:

```json
{"title": "TsunamiSimEnv", "default": {"event": "2025-07-29-kamchatka", "player": "R5"},
 "events": [{"id": "...", "label": "Kamchatka, M8.8 · 2025-07-29 (eval)", "split": "eval"}],
 "runs": [{"event": "...", "tag": "R5", "name": "...", "kind": "reference", "file": "...__R5.json", "run": "refs",
           "C": 35.59, "S": 0.835}],
 "runs_from": ["refs"]}
```

Events are ordered eval, showcase, dev (chronological within each); players models first, then R5, R3, R2, R1, R0,
clairvoyant. The default player is the model with the highest pooled S over the eval events it played (all its
events if none are eval; ties to the lower C) that has a replay of the default event, else R5. The viewer opens the
default unless the URL says otherwise: `?event=<id>&player=<tag>&t=<seconds after origin>`.

A replay (`schema: tsunamisim-replay/1`; times are seconds after the origin):

| Key | What |
|---|---|
| `event` | id, name, place, origin_utc, lat, lon, mw (final), split, task_id |
| `player` | tag, name, kind (`model` or `reference`), policy, model, end_reason, n_turns, n_tool_calls, error |
| `t_start`, `t_page`, `t_end` | 0, the page (180), the horizon (86400) |
| `zones` | every zone: id, name, lat, lon, region, country, gauge, eta (engine ETA from the final epicentre, `travel_times.json`) and `truth`. Observed zones: H2, Z, the truth level, T_z, T_end per threshold, censored, completeness. Unobserved zones: the reason (QC reject or completeness), no values |
| `levels` | per zone with any level > 0, the change points `[[t, level], ...]` from `levels_timeline` |
| `series` | per observed zone: `{gauge, name, detide, t0: 0, dt: 120, scale: 0.01, resid: [cm or null]}` |
| `isochrones` | `[{t: 3600 k, lines: [[[lon, lat], ...], ...]}]`, longitudes 0-360 |
| `log` | `[{t, kind, title, detail}]`, kind `wake`, `text` (a model's own words), `tool`, `product` |
| `score` | C, miss, fa, fa_zone_hours, C_idle, S (per event), stratum, per-zone cost |
| `compare` | every player on the event: tag, name, kind, C, miss, fa, fa_zone_hours, S, n_products, end_reason |

Choices:

- **Truth level (decision D1):** 3 if Z ≥ 3 m, 2 if Z ≥ 1 m, 1 if H2 ≥ 0.3 m, else 0. It colours the outer ring on
  the map once the wave has arrived (t ≥ T_z).
- **Gauge series:** the truth residual (`tsunamisim_core.truth.residual`: de-tided, despiked, de-meaned) of each
  observed zone's gauge, with the truth tide: CO-OPS's prediction for CO-OPS gauges, the whole-window harmonic fit
  stored in `truth.json` (`tide_models`) for the others, and the agent's pre-event tide only when no fit is stored
  (`detide` says which). Origin to the horizon in 2-min bins (or the gauge's step if longer); each bin holds the
  finite sample of largest magnitude, so crests and troughs survive the thinning; values in whole centimetres.
- **Isochrones:** `forecast.travel_time_field(lat, lon, mw_final)` at the final epicentre (the field
  `travel_times.json` comes from), contoured every hour to the horizon by marching squares inside 85-305° E,
  70° S-70° N; cells with a land (non-finite) corner are skipped, so lines break at coasts. Douglas-Peucker at
  0.15°, coordinates to 0.1°.
- **Desk log:** wake-up digests (without the turn and levels lines; the map shows the levels), a model's assistant
  text, every tool call but `end_turn` and accepted `issue_product` (those appear as products) with a short title
  (`get_gauge(ioc:rbct, 60 min)`) and a one-line result (for a forecast: the source, DARTs used and the three largest
  medians). When the log kept only a 4 KB preview of an output, the summary reads what it can from the preview and
  says so. Products show their headline without the EXERCISE stamp and the levels they set.
- **Size:** each replay must stay under 400 KB; if one does not, tool details are cut to 120 characters, then tool and
  wake details dropped, then every other isochrone. With `runs/refs-pre` the largest replay is 209 KB (median 138 KB,
  108 replays, 15 MB in all) and nothing is cut.
- **Level band:** the chart shades the player's level with alpha `55` (`33` read as grey).

Viewer changes in `hub/space/app.js` and `index.html`: the default from `index.json`, events grouped by split, the
level band alpha, centimetre series (`scale`), the chart title with the truth level, censoring, the player's cost at
the zone and the reason a zone is not scored, an early end (`tool_cap`, `turn_cap`) or error in the score card, an
inline favicon, and no version in the title.

## The dataset (`scripts/hub_dataset.py`)

| Path | What |
|---|---|
| `README.md` | the card: `hub/dataset/README.md` with its `<!-- block -->` markers filled, after generated YAML (licence `cc-by-nc-4.0`, pretty_name, tags, task_categories, configs) |
| `leaderboard.csv`, `leaderboard.json` | per split and player: n_events, pooled S, C, C_idle, miss, fa, fa_zone_hours, S_threat, S_advisory, n_null, fa_null, runs (`tsunamisim_core.scoring.skill`) |
| `results/<split>.jsonl` | one row per episode with fixed columns (`hub_dataset.RESULT_COLUMNS`), so the Hub's viewer infers one schema; `log` is the episode log's path in the dataset |
| `runs/<run>/` | `results.jsonl` (the rows that run won) and the episode logs those rows point at, gzipped (mtime 0) when the run's logs total more than 8 MB |
| `tasks/<event_id>.json` | task id, event id, split, origin, page and horizon times, settings, zones, tool definitions, system prompt and page message, read from a fresh `Session` at the page. A check refuses any truth or final-solution key (H2, Z, T_z, T_end, observed, mw_final, comcat_id, epicentre) |
| `data/` | a copy of `data/v1` and `data/manifest.json`, the rows of `data/v1/manifest.d/*.json` merged and sorted, each with a `dataset_path`; the build checks every row's bytes and sha256 and lists files with no row |
| `data/LICENSE`, `NOTICE` | copied from the repository's `data/LICENSE` and `NOTICE` when present |

Configs: `leaderboard` (default, split `all`) and `results` (splits `eval`, `dev`, `showcase`, those that have rows).
The card's leaderboard tables, events table, tools table (from `tools.TOOL_SPECS` and `session.COSTS_S`), file list,
licence counts and the eval stratum counts in the known gaps are generated, so they follow the runs given.

With `runs/refs-pre` (before calibration): 108 rows, 18 tasks, 1615 manifest rows with no missing or mismatched file
(`data/v1/events.json` has no row), 74 MB in all (71 MB of it `data/`). Pooled S, eval: clairvoyant 1.000, R5 0.826,
R3 0.119, R2 0.090, R0 0.000, R1 -1.234; dev: R5 0.640, R3 0.560, R2 0.195, R1 0.072.

## Licences

IOC SLSMF sea level is CC BY-NC 4.0, and the truth files, the replays' gauge series and the episode logs carry values
derived from it, so both the Space and the dataset are published as `cc-by-nc-4.0`; the public-domain files keep
their terms (per file in the manifest) and the code is Apache-2.0 in the GitHub repository. Both say the work is an
EXERCISE, not for operational use, and not endorsed by NOAA, IOC, USGS or NDBC.

## Checking a build

```bash
.venv/bin/python -m pytest tests/test_hub.py -q          # the builders on the SYNTHETIC fixture
cd build/hf-space && python -m http.server 8000          # then open http://127.0.0.1:8000/
```

Load the default view and a few `?event=...&player=...&t=...` views and check the browser console is empty.

## Publishing (the orchestrator's step)

```bash
hf upload earakely-scale/TsunamiSimEnv-AgentEnv build/hf-space . --repo-type space
hf upload earakely-scale/TsunamiSimEnv-AgentEnv build/hf-dataset . --repo-type dataset
```

The Space and the dataset share the id `earakely-scale/TsunamiSimEnv-AgentEnv`. The links in the Space README, the
viewer footer and the card assume it.

## V2

With `--config`, both builders build the V2 release: the simulated seasons (Tier 1) and the real-event track, from a
config file instead of run folders. The V1 commands above still build the real-event track alone.

```bash
# a local dry run: the laptop's m2r1 episodes and two fixture model runs, labelled DRY RUN everywhere
TSUNAMISIM_RUNS=<the runs/ folder> .venv/bin/python scripts/hub_dataset.py --config hub/v2/dryrun.json \
    --out build/hf-dataset --allow-placeholders
TSUNAMISIM_RUNS=<the runs/ folder> .venv/bin/python scripts/hub_space.py --config hub/v2/dryrun.json \
    --out build/hf-space --allow-placeholders
# the release (docs/v2/release-checklist.md): hub/v2/release.json, with every placeholder filled
```

**The config** (`hub/v2/release.json`, `hub/v2/dryrun.json`; read by `scripts/hub_seasons.py load_config`):

| Key | What |
|---|---|
| `release` | true for the release: the builders refuse a DRY RUN season, a model run with a warning (`score-logs`: a log not played with the season's world and its current versions, a round of mixed desk versions, a label minute left out other than v3s1's, no events.json hash, a cost that differs on rescore), a model run that did not ask the awareness probe on every episode (`run_episode.py --awareness-probe`), a log without the season's world and versions or without a presentation record (Space), and a replay that differs from its log (Space) |
| `dry_run` | true labels every season DRY RUN in every file |
| `seasons` | the list of seasons, in display order: `name`, `zone`, `role` (`train` or `held-out`), `dir` (default `runs/v2/seasons/<name>`), `episodes` (`all`, `played`, `available`, `models` or a count: the first N in play order), `report` and `sbc` (default `<dir>/report.json`, else `data/v2/seasons/<name>/`), `model_runs` (`[{dir, tag?, label?}]`), `episodes_per_shard` (default 100), `note` (a line for the seasons tables), `include` (default true) |
| `seasons[].include: false` | the zone is not in this build: the entry needs only `zone`, `role` and `deferred` (the reason, one sentence). It is not built and its placeholders do not count; the card, the README, the contract and `leaderboard.json` (`deferred`) list it as not in the release, with the reason. Turning a zone on or off is this one key |
| `real_track` | `runs`: the real-event run folders (as for V1); `data_root` (default `data/v1`); `ptwc` (V3, default false): each real replay of an event with an R5 log carries PTWC's real warnings on the seven US zones (`docs/v3/model-runs.md`, "PTWC's real warnings") |
| `space` | `simulated_episodes` (default: every published episode with a model log), `real_events` (default: all), `default` (`{event, player}`), `real_track` (default true), `allow_replay_differences` (a dry run only: why its replays may differ from their logs; a release, or a build that is not a dry run, refuses it) |
| `labels` | display names, as `--label` |
| `selection` | the hidden task selection (`scripts/v3_select_tasks.py`), read at build time: the leaderboard's score pools its main set and scores the quiet tasks apart, `rows.jsonl` and each model's `score.json` carry every task's set, `leaderboard.json` its rule and counts (never its seed or task list), and `unpack` writes the sets back as `selection.json` beside the root. A release whose play rows carry the score refuses to build without it |

Paths starting with `runs/` resolve under `$TSUNAMISIM_RUNS` when it is set: `runs/x` is read as `$TSUNAMISIM_RUNS/x`. A config with a placeholder left is
refused unless `--allow-placeholders` (a draft). `.venv/bin/python scripts/hub_seasons.py check-config <config>`
prints what each season would publish.

**The private files are never read.** A generated season directory holds `season.json`, `manifest.json` and
`manifest.d/`, which carry the private season seed. `scripts/hub_seasons.py` reads a season only through an
allow-list and refuses any path that names a private file; the builders score and replay from a staged public view
(the files the public gets after `unpack`), and `season_index.json` replaces the manifest. `tests/test_hub_v2.py`
builds a toy season whose seed is known, runs both builders and scans every output byte, archives opened, for it.

### The V2 dataset (`scripts/hub_dataset_v2.py`)

The layout is in the card (`hub/v2/dataset/README.md`, "What is inside"). Per season: `root/events.json`,
`zones.json`, `gauges_extra.json` and the event folders in `root/events-NNNNN.tar.gz`; the oracle tables in
`oracle/oracle-NNNNN.tar`; `files.jsonl.gz` (one row per shard member: path, shard, sha256, bytes, source, licence,
`nc`); `rows.jsonl` (the references' play rows; the `seasons` config); `season_index.json`, `report.json`,
`sbc.json`; `tasks/` (the system prompt, tools and each episode's first page as the agent sees them, checked for
ids and for words that say simulated or exercise); `models/<label>/` (the logs, gzipped, `results.jsonl` and
`score.json` from `score-logs` on the public view). The real-event track goes under `real/` (the V1 builder's output),
the pinned `data/v2` inputs under `data/v2/`, and `manifest.json` has one row per file (a shard is one row).

**Seasons with the seismic desk.** A season with seismograms (the config's `seismic`) is shown as the agent of world
v3s1 sees it (`hub_seasons.world_of`, `view_presenter`): prompt p7-v3s1 and `tsunamisim_v3.present`'s tools and
pages, the desk's six tools included; other seasons as v2t1. The card's tools table is made from the same schemas
(`agent_tools`, with the session's and the desk's request times), and the README's table of the seismic tools is
`seismic_tools_md()`. `tests/test_hub_v3.py` keeps the card, `tasks/` and the Space's `data/prompts.json` equal to
the tools a v3s1 agent is given.

**Which logs a season takes.** The season's world fixes the versions every model log must carry
(`v2_season_report.world_expect`): on a v2t1 season, world v2t1 and its current prompt, as before; on a v3s1 season,
one exact set: world v3s1, prompt p7-v3s1, presentation v3-present-3, desk v3-desk-6 and runner log `runner-4`, with
every seismic desk answer kept as the agent received it (`docs/runner.md`, Outputs). Any other combination is a
warning from `score-logs` (and the Space's `log_issues`), which a release refuses: a V2-world log on a v3s1 season
and the reverse, a pilot round of desk-5 or earlier, another prompt or presentation, a log of an older runner or
without its side file, and a round whose logs carry more than one desk version. The dataset publishes each side file
beside its log (`models/<label>/episodes/<event_id>.<tag>.shown.json.gz`, byte for byte). A v3s1 log on a v3s1 season starts at minute 3 on a label from minute 2, as every session
does; that cut is a note, not a warning. Any other cut stays a warning.

Shards are deterministic: tar members sorted, mtime 0, uid and gid 0, mode 0644, no user names; gzip with mtime 0
and no file name. Same inputs, same bytes.

**Licences** (`hub/v2/licences.json`): first matching rule wins. Gauge and DART files take the licence, `nc` and
owner their own records carry (a simulated signal on a real day's CO-OPS, IOC or NDBC record); the truth, the oracle
tables, the logs and the dataset's own derived files are CC BY-NC 4.0 (derived in part from IOC data); simulated
metadata (events, solutions) and TsunamiSimEnv parameters are Apache-2.0; public-domain inputs keep their terms. A
file with no explicit licence, or bundled against its source's terms, gets the source's terms quoted and a removal
note. A file no rule matches stops the build.

**V2: sizes.** Measured on six m2r1 episodes: about 0.7 MB of gzipped event folder and 0.2 MB of oracle tables per
episode (catalogue mode), so about 1.8 GB for a 2,000-episode season and about 9 GB for five, in about 40 shard files
per season. Refined or continuous-mode tables may be larger. The real-event track adds about 110 MB and `data/v2`
about 20 MB.

### The V2 Space (`scripts/hub_space_v2.py`)

Viewer: `hub/v2/space/` (`index.html`, `style.css`, `app.js`), V1's viewer extended. `data/index.json` lists events
with `track` (`simulated` or `real`) and `season`; `data/prompts.json` holds each season's system prompt and tools as
the agent saw them, in the season's world as in the dataset's `tasks/`. A simulated replay
(`schema: tsunamisim-replay/2`, `simulated: true`) adds to V1's keys:

| Key | What |
|---|---|
| `season` | name, zone, role, label (`season` or `DRY RUN`) |
| `agent_view` | the pages and console results as the agent saw them, rebuilt by playing the log's calls again through a fresh session and the presentation of the log's world (`tsunamisim_v2.present`, or for a v3s1 log `tsunamisim_v3.present`, with V3's clock and origin offset): per page the turn, `t`, the displayed time, the page text, the requests (name, arguments, result cut to 700 characters) and the agent's notes; `fidelity` (calls whose re-run output differs from the log; `desk_from_log`, the seismic desk's answers, which are the log's own and never run again; `desk_full`, those shown exactly as the agent received them (a log of runner-3 or later), each checked against what the presentation gives for the log's output when that output is not cut; a long one is named by `full` (sha256, bytes) on the request and written once as `data/shown/<sha256>.txt`, which the viewer fetches only when the request is opened; `desk_cut_in_log`, those the log keeps only the first 4 kB of, in internal times, marked `cut_in_log` on the request: a log before runner-3, which only a dry run takes), `matches_log_present` (the rebuilt presentation record against the log's `harness.present`; null for a log played before the layer), `present_differs` (the same, apart from version strings). A replay whose outputs or presentation record differ from its log stops the build, unless a dry run's `space.allow_replay_differences` says why |
| `oracle` | P(Y ≥ 0.3, 1, 3 m) per zone in integer percent at 5-min steps (zones whose largest probability reaches 5%), the Bayes action's level changes, the oracle version and mode |
| `regret` | R, R(idle), R / R(idle), the main score (`score`, v3-score-1) and the same value before the floor at 0 (`score_raw`, 1 − R / max(R(idle), 1)), the policy's and the Bayes action's expected cost, R per zone, over the log's scored minutes as `score-logs` takes them (`regret.log_cut`): for a v3s1 log on a label from minute 2, minute 2 is left out of these, of `oracle` and of `compare`; logs whose minutes match neither way stop the build, as do an episode's logs whose minutes differ from each other |
| `compare` | every reference (R0-R3, the Bayes action) and every model on the episode, with R, the score and the value before the floor at 0, C, miss, fa and S; a reference's R is play's less its idle regret over the minutes the logs leave out, as in `score-logs` |
| `warnings` | why the log is not current (an old prompt, no presentation record); a release build refuses any |

The viewer shows a SIMULATED banner (and DRY RUN when labelled), the agent's console beside the desk log (the log's
own words), the posterior chart with the Bayes action's and the player's levels as strips, regret in the score card
and the comparison table, and the prompt. Real-event replays render as in V1. A simulated replay may be up to 800 KB
(twice V1's limit); past it, console results are cut, then tool details dropped, then the posterior thinned to
10-min steps, then every other isochrone.

### Placeholders

Every non-final value in the release files (README, `docs/CONTRACT-v2.md`, the card, the release config) is a
placeholder, listed once in `hub/v2/placeholders.json` with what it is, how to get it and where it is.
`scripts/hub_placeholders.py check` compares the list with the files; `suggest --dataset <draft build>` computes the
values the published files give, each with its source; `fill <values.json> --write` writes them in; `left` lists
what remains. The builders refuse a release config or card with a placeholder left.

## Release 0.3.0: a release folder and a seismic desk

The builders and the config are those of "V2" above, with these additions. The release's files are in `hub/v3/`.

```bash
# a dry run on STAND-IN data (made-up tides, waves and seismograms, and a scripted player), labelled as such everywhere
.venv/bin/python scripts/hub_standin.py                     # writes build/standin
.venv/bin/python scripts/hub_dataset.py --config hub/v3/dryrun.json --out build/dry-dataset --allow-placeholders --no-data
.venv/bin/python scripts/hub_space.py --config hub/v3/dryrun.json --out build/dry-space --allow-placeholders
# the release (docs/v3/release-checklist.md): hub/v3/release.json, with every placeholder filled
```

| Config key | What |
|---|---|
| `hub` | the release folder: `dataset/README.md` (the card), `licences.json`, `space/` (the viewer and its README), `placeholders.json`. Without it, `hub/v2` |
| `seasons[].seismic` | whose seismograms are published: `all`, `models` (the episodes some model played), `none`, or a count (the first N in play order). Left out, a season with seismograms stops the build |
| `seasons[].seismic_per_shard` | episodes per seismogram archive (default 50) |

A release build stops while any placeholder is left in **any** file of the folder's list, the README, the contract and
the known gaps included, and it refuses seismograms marked `stand_in`. `docs/v3/known-gaps.md` is copied into the card.

### Seismograms

An event folder's `seismic/` holds three files, format `tsunamisim-seismic/2` (`scripts/hub_seismic.py`):

| File | What |
|---|---|
| `stations.json` | the noise day, the networks and, per station, its id, position, release delay and, per band, its channel, units, sensitivity and response (poles, zeros, transfer, the sensitivity's frequency, polarity) |
| `w.npz` | the long-period band, 1 sample/s |
| `p.npz` | the P band, 5 samples/s, vertical |

Each `.npz` has `ids`, `t0` (epoch seconds of each trace's first sample), `ptr` (trace k is samples `ptr[k]` to
`ptr[k+1]`), `order` and `z`: whole counts, stored losslessly as the byte planes of each trace's fixed-predictor
residuals, deflated. Per trace the residual is the difference of order `order[k]` (1 to 4, FLAC's fixed predictors,
whichever leaves the smallest sum of absolute residuals), modulo 2³², zigzagged; `order[k]` running sums give the
trace back bit for bit. `read_band` gives them back; a gap is NaN. The pilot builds' format 1 (one run of first
differences over all traces, no `order`) still reads. Every key and array is on an allow-list, so a private draw, the
true row or a seed cannot be published by accident. The archives are `seasons/<season>/seismic/seismic-NNNNN.tar`,
apart from the event archives, so everything else can be downloaded without them. `hub_seasons.py unpack` puts them
back if they are there.

**Unmodelled channels are left out.** The stations nearest the source and those beyond about 90 degrees carry noise
and no signal (the hidden fields mark their channels `modelled: false`). The desk serves them as no data (v3-desk-5),
and the build publishes the same view: `stage_public` writes each published episode's `seismic/` through
`hub_seismic.strip_channels`, which removes those bands from `stations.json` (a station's `latency_s` becomes its
remaining bands' delay, and goes when none remains) and their traces from `w.npz` and `p.npz`. The result is byte for
byte what the generator writes for a station without those channels, so a dark station looks like a real outage.
Every station is still listed. The season's own files are not changed, and the oracle reads modelled channels only.

**Clocks.** The files are in internal time, as every other file of a season is: the times the generator and the
oracle use, with the episode's real date and its whole-minute origin. A player never opens them: during play the
desk serves them through its tools on the shown clock (`tsunamisim_v3.seismic.desk`, `shift_s`), the files' times
plus the episode's origin offset (`tsunamisim_v2.present.origin_offset_s`, 0-59 whole seconds) with dates moved as
every displayed date is, each trace cropped to whole 10 minutes of that clock. The public dataset publishes the
files as they are (internal time); a replay that shows them next to a log's displayed times must add the log's
`harness.present.origin_offset_s` and `offset_days`.

The terms of an episode's files come from its networks (`hub/v3/networks.json`); a network without an entry stops the
build.

### Seismograms: sizes

**Measured (format 2, decided 2026-12-27: every episode's seismograms are published):** 13.5 MB per episode on five
pilot episodes (format 1: 14.3 MB), so about 135 GB for five seasons of 2,000 episodes; reading both bands takes
about 0.09 s per episode. `docs/v3/seismic_likelihood.md`, "Size", has the options measured.

The first estimates, before the P band was continuous: `scripts/hub_seismic.py sizes`: 137 stations with data in an average episode, 1.3 to 1.7 bytes per sample (real noise
from the pool measured about 1.5), 10,000 episodes. Everything else in the dataset is about 9 GB.

| Option | MB per episode | Total |
|---|---:|---:|
| A. every episode, both bands | 6.2 to 8.1 | 62 to 81 GB |
| B. every episode, the P band only for 15 minutes around the first P | 2.7 to 3.6 | 27 to 36 GB |
| C. both bands for a tenth of the episodes | 6.2 to 8.1 | 6 to 8 GB |
| D. none | 0 | 0 |

These are estimates. `hub_seismic.py sizes --measured <season>` gives a generated season's real size. An episode
without its seismograms can be scored and replayed from its log but not played on the full desk, and they cannot be
made again without the private draws. Under C the dataset's seasons are playable in full only for that tenth.

### Seismograms: what the replay reads

`data/seismic/<event>.json` holds the traces once per event: up to twelve stations by distance (those the players
picked first), as minimum and maximum per bin (10 s for the W band, 2 s for the P band). A replay's `seismic` block has
`waves` (that file's path), `stand_in`, and what the player did, read from its log: `picks`, predicted arrivals (`predicted_p`) and
`magnitudes` (Mwp, W-phase and the released solutions) at the time each was available. The viewer draws a trace only as
far as its samples had reached the desk. `?band=w` and `?span=hour` open those views.
