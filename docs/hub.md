# The Hugging Face Space and dataset

Two builders turn run folders (`runs/<run>/results.jsonl` and `runs/<run>/episodes/<event_id>.<tag>.json`, the
episode logs of `src/tsunamisim_core/logs.py`) into folders ready to upload. Neither uploads anything; `build/` is
git-ignored.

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
hf upload earakely-scale/TsunamiSimEnv build/hf-space . --repo-type space
hf upload earakely-scale/TsunamiSimEnv-AgentEnv build/hf-dataset . --repo-type dataset
```

The links in the Space README, the viewer footer and the card assume these two repo ids.
