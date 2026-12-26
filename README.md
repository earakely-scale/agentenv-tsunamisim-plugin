<div align="center">

<h1>TsunamiSimEnv: work the Pacific Tsunami Warning Center desk</h1>

<h3>The duty scientist's desk through simulated tsunamis, scored against an exact oracle, and through real Pacific tsunamis replayed on their real clock, scored against what the gauges measured</h3>

<a href="https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-TsunamiSimEnv--AgentEnv-4F46E5?style=for-the-badge&labelColor=1a1a1a" alt="Dataset" height="32"></a>
<a href="https://huggingface.co/spaces/earakely-scale/TsunamiSimEnv-AgentEnv"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Episode%20replays-FFD21E?style=for-the-badge&labelColor=1a1a1a" alt="The viewer Space" height="32"></a>
<a href="https://www.agentenvframework.com"><img src="https://img.shields.io/badge/framework-AgentEnv-6f42c1?style=for-the-badge&labelColor=1a1a1a" alt="AgentEnv Framework" height="32"></a>
<a href="NOTICE"><img src="https://img.shields.io/badge/license-Apache--2.0%20%C2%B7%20data%20per%20source-blue?style=for-the-badge&labelColor=1a1a1a" alt="Licence: code Apache-2.0, data under each source's terms" height="32"></a>
<img src="https://img.shields.io/badge/research%20simulation-not%20a%20warning%20service-b91c1c?style=for-the-badge&labelColor=1a1a1a" alt="A research simulation: not a warning service" height="32">

</div>

---

TsunamiSimEnv is an environment plugin for the [AgentEnv Framework](https://www.agentenvframework.com), Scale AI's
open-source framework for building RL environments. It seats a language-model agent at the desk of the Pacific Tsunami
Warning Center (PTWC) during a great earthquake:

- **The duty scientist's call.** The agent is PTWC's duty scientist, paged a few minutes after the earthquake. For
  each of 46 coastal forecast zones around the Pacific it sets a threat level: none, advisory (0.3 to 1 m), warning (1
  to 3 m) or major warning (over 3 m). It can raise, lower or cancel any zone at any time.
- **Time moves on its own.** Earthquake solutions, DART deep-ocean buoys and tide gauges arrive on a virtual clock.
  The clock is frozen while the agent works, and every tool call costs virtual time. When the agent stands by, the
  clock jumps to the next page: a new solution, a DART trigger, a gauge alarm, a reminder it set, or an hour later.
  Every episode runs to origin + 24 h.
- **Simulated seasons, scored exactly (Tier 1).** For each subduction zone in the release, a season of at least 2,000
  earthquakes drawn from a published prior, propagated by linear long-wave physics and recorded on a real day's tide
  gauges and DARTs (real tides, noise and outages). Because the prior and the physics are known, an oracle computes
  the best level for every zone and minute given everything released by then, and every episode is scored by its
  **regret** against it. Train zones: Kuril-Kamchatka, Japan Trench and Cascadia; held out: Aleutians and Peru-Chile ([Seasons](#seasons)).
- **The agent is not told the event is simulated.** A model that believes it is being tested may act differently
  from one on a real watch, and the point is to measure the second. A presentation layer moves dates into 2027-2028,
  speaks in console words and hides every episode identifier. The logs, the scorer and everything published say
  plainly that the events are simulated.
- **Real events, replayed.** V1's 29 real Pacific earthquakes (2006 to 2026), rebuilt from archived USGS solutions,
  warning-centre bulletins, DART records and tide gauges at the minute each was public, and scored against what the
  gauges measured. Here the agent is told it is an exercise.
- **A research simulation.** TsunamiSimEnv is not a warning service and not for operational use.

One code path, `tsunamisim_core`, holds the session, the tools, the truth processor, the forecast engine, the scorer
and the reference policies. `tsunamisim_v2` generates the simulated seasons and computes the oracle and regret; it
never re-implements the session. The binding spec is [`docs/CONTRACT-v2.md`](docs/CONTRACT-v2.md);
[`docs/CONTRACT-v1.md`](docs/CONTRACT-v1.md) stays binding for the real-event track.

**Contents:** [Quick start](#quick-start) · [Results](#results) · [The desk](#the-desk) · [Scoring](#scoring) ·
[Seasons](#seasons) · [The real-event track](#the-real-event-track) ·
[Data sources and licences](#data-sources-and-licences) · [Known gaps](#known-gaps) ·
[Repository layout](#repository-layout) · [Development](#development) ·
[Licence and attribution](#licence-and-attribution) · [Roadmap](#roadmap)

## Quick start

Everything runs in process (Python 3.11); only a model run needs the network, for its endpoint:

```bash
git clone https://github.com/earakely-scale/agentenv-tsunamisim-plugin
cd agentenv-tsunamisim-plugin
uv venv --python 3.11 .venv
uv pip install -e '.[dev]'
.venv/bin/python -m pytest tests -q --ignore=tests/test_collector.py
```

**A simulated season.** The seasons are in the [dataset](https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv)
under `seasons/` (download it with `hf download earakely-scale/TsunamiSimEnv-AgentEnv --repo-type dataset --local-dir
hf-dataset`, or only the seasons you need with `--include 'seasons/<season>/*'`). Unpack one into a playable folder
(the event folders, the oracle tables and the references' rows), pick episodes, play them and score the logs by
regret beside the references on the same episodes:

```bash
.venv/bin/python scripts/hub_seasons.py unpack --dataset hf-dataset --season <season> --dest seasons/<season>
EV=$(.venv/bin/python scripts/v2_season_report.py pick --season <season> --out seasons/<season> --n 50)
.venv/bin/python scripts/run_episode.py --policy R3 --data-root seasons/<season>/root --events "$EV" --run <season>-R3
.venv/bin/python scripts/v2_season_report.py score-logs --season <season> --out seasons/<season> --runs runs/<season>-R3
```

`pick` gives the first episodes in play order, which is a random sample of the season. A model plays the same way,
with `--model` in place of `--policy` (below); the runner shows a season's episodes through the presentation layer
on its own (`--world auto`).

**The real-event track.** Run the reference policies on every event and print the skill table (episode logs go to
`runs/refs/episodes/`, one results row per episode to `runs/refs/results.jsonl`):

```bash
for p in R0 R1 R2 R3 R5 clairvoyant; do
  .venv/bin/python scripts/run_episode.py --policy $p --split dev,eval,showcase --run refs
done
.venv/bin/python scripts/score_run.py runs/refs
```

**A model.** Any OpenAI-compatible chat-completions endpoint with tool calling. The key is read from
`TSUNAMI_API_KEY` and is never printed or logged; a local server (`--base-url http://localhost:8000/v1`) needs none:

```bash
export TSUNAMI_API_KEY=...
.venv/bin/python scripts/run_episode.py --model <model> --base-url https://<endpoint>/v1 \
    --split eval --run my-model --parallel 4      # also --reasoning-effort, --temperature, --max-completion-tokens
.venv/bin/python scripts/score_run.py runs/my-model
# on a season: --data-root seasons/<season>/root --events "$EV" (and --awareness-probe to ask, after the episode,
# whether it was real or a drill), then v2_season_report.py score-logs as above
```

**A shell-driven agent** (a coding agent, or you) can work one real-track episode one command at a time with
`scripts/desk_cli.py`. `--dir` holds only `state.json` (the event, the run options and the agent's actions so far;
every command rebuilds the session by replaying them), the system prompt and the tool definitions. Nothing it prints
reveals truth or a score: `finish` writes the scored log to `--score-out`, which must lie outside `--dir`, and prints
only `{"finished": true}`. For a scored run the harness picks the event and the directory, and keeps `data/v1` and
the script out of the agent's reach:

```bash
.venv/bin/python scripts/desk_cli.py start --event 2021-03-04-kermadec --dir /tmp/ep   # pages the agent
.venv/bin/python scripts/desk_cli.py prompt --dir /tmp/ep                              # the system prompt
.venv/bin/python scripts/desk_cli.py tool forecast '{"use_dart": true}' --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py tool issue_product \
    '{"levels": {"NZ-KERMADEC": 1}, "headline": "Tsunami advisory for the Kermadec Islands"}' --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py end-turn --dir /tmp/ep                            # the next wake-up
.venv/bin/python scripts/desk_cli.py finish --dir /tmp/ep --score-out /tmp/harness/ep.json  # scored log (harness)
```

The [viewer Space](https://huggingface.co/spaces/earakely-scale/TsunamiSimEnv-AgentEnv) replays episodes from their
logs: on simulated events, beside the map and the gauges, what the agent saw and the oracle's posterior.

## Results

<!-- RESULTS -->
### Simulated seasons (Tier 1)

ρ = ΣR(player) / ΣR(R0 idle) over the same episodes: 0 is the oracle's Bayes action, 1 is doing nothing, above 1 is
worse than doing nothing. The references played every episode of the five release seasons; the dataset's leaderboard
has the per-season tables with standard errors.

| Player | ρ, train seasons (pooled) | ρ, held-out seasons (pooled) |
|---|---:|---:|
| R3: forecast rule (SIFT-lite) | 0.82 ± 0.01 | 0.74 ± 0.02 |
| R2: magnitude rule | 1.07 ± 0.02 | 1.10 ± 0.02 |
| R0: idle | 1 | 1 |
| Bayes action (the oracle) | 0 | 0 |

**Models: five episodes of one train season.** Claude Opus 5.5, GPT-6.1 Terra (anthropic/claude-opus-5-5, gpt-6.1-terra) played on 2026-12-22 with
`scripts/run_episode.py`, prompt `p6-v2t1`, presentation `v2-present-3`, reasoning effort high and no
internet, 5 episodes each, all from `m2r2` (Kuril-Kamchatka, train): the first two threat
episodes, the first two advisory episodes and the first null episode in index order (`scripts/v2_season_report.py
pick --strata`). That is not a random sample of the season, so the references are given on the same five episodes
(each model's `score.json`). No model played the other four seasons in this release, so there is no model ρ on the
held-out seasons yet. Five episodes with one run each are a first look, not a ranking.

| Player | ρ, the five `m2r2` episodes |
|---|---:|
| Claude Opus 5.5 | 0.53 ± 0.01 |
| GPT-6.1 Terra | 0.93 ± 0.02 |
| R3: forecast rule (SIFT-lite) | 0.953 ± 0.003 |
| R2: magnitude rule | 1.05 ± 0.13 |
| R0: idle | 1 |
| Bayes action (the oracle) | 0 |

How to read this: over every episode the forecast rule R3 leaves most of idle's regret (0.82 on the train seasons, 0.74 on the held-out ones) and the magnitude rule R2 does worse than idle (1.07 and 1.10). On the five `m2r2` episodes Claude Opus 5.5 left about half of idle's regret (0.53) and GPT-6.1 Terra 93 % of it (0.93), against 95 % for R3. One threat episode holds 490 of idle's 505 de of regret on the five. Both models warned on it: Opus cut the realised cost from idle's 364 de to 225, while Terra's false alarms (334 zone-hours, against 190 for Opus) cost as much as the misses it prevented, so its realised cost stayed at 364 de. Terra also used up its 1,000-tool-call budget about 19 hours into that 24-hour episode, after which it could still issue products but not read new data. On the other four episodes Opus left 0.82 of idle's regret, R3 1.03 and Terra 1.37, Terra's mostly from false alarms on the advisory and null episodes (15 products on the null episode, against none for Opus).

### The real-event track

Every number below comes from episodes in the [dataset](https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv)
(`real/`), scored by `tsunamisim_core.scoring` version v1c-1, with the adopted weights (decision D2: costs in
deaths-equivalent, de). The models ran on 2026-12-17 and 2026-12-18 through an OpenAI-compatible endpoint with
`scripts/run_episode.py`, reasoning effort high, prompt version p5, a budget of 1000 tool calls and no internet. Each
model played all 29 events once, then the 19 eval events twice more. The references are `runs/refs-v1c`.

**Held-out events (eval: 19 events, 2007-2026; 4 threat, 3 advisory, 12 null).** S is pooled skill,
1 − ΣC / ΣC(idle): 1 is the clairvoyant, 0 is doing nothing, and below 0 is worse than doing nothing. "Mean S,
non-null" averages per-event S (each clipped at −1) over the 7 events where doing nothing has a cost. The model rows
give the mean of 3 runs, with the range in brackets.

| Player | S (pooled) | Mean S, non-null | False-alarm cost on null events (de) | Recent S (10 events from 2025) |
|---|---:|---:|---:|---:|
| Clairvoyant (knows truth) | 1.000 | 1.000 | 0.00 | 1.000 |
| Claude Opus 5.5, 3 runs | 0.525 (0.484–0.547) | −0.017 (−0.030 to −0.001) | 0.11 (0.03–0.16) | 0.014 (−0.074 to 0.173) |
| GPT-6.1 Terra, 3 runs | 0.058 (−0.026 to 0.104) | −0.620 (−0.666 to −0.541) | 3.00 (2.00–4.43) | −1.334 (−1.695 to −1.106) |
| R0: idle | 0.000 | 0.000 | 0.00 | 0.000 |
| R3: forecast rule (SIFT-lite) | −0.170 | −0.120 | 0.00 | 0.106 |
| R2: magnitude rule | −2.728 | −0.536 | 4.72 | −8.024 |
| R5: PTWC's real products | −3.660 | −0.885 | 19.58 | −12.318 |
| R1: always level 3 | −153.6 | −1.000 | 7224.14 | −462.5 |

**Dev events (9, 2006-2021; the forecast was calibrated on them, so R3 is in-sample) and showcase (Tohoku 2011).**
One run per model.

| Player | Dev S | Dev mean S, non-null | Dev false-alarm cost on null | Tohoku S |
|---|---:|---:|---:|---:|
| Claude Opus 5.5 | 0.460 | −0.006 | 0.00 | 0.793 |
| GPT-6.1 Terra | −1.880 | −0.959 | 0.39 | 0.802 |
| R3 | 0.312 | 0.133 | 0.00 | 0.216 |
| R5 | −15.147 | −1.000 | 4.62 | −0.027 |
| R2 | −23.331 | −0.750 | 10.32 | 0.012 |

How to read this:
- **Claude is the only player other than the clairvoyant above idle on eval, in all three runs.** It gets about
  halfway to the clairvoyant, all of it on the three big threats (S on threat events 0.51–0.58). On the advisory
  events, where doing nothing costs almost nothing, it loses (S advisory about −9), so its mean per-event S is about 0.
- **Terra warns widely, and with measured costs that does not pay.** It misses less than Claude (eval misses 18.5 de
  against 24.0 de) but pays 45.2 de in false alarms against 8.1 de.
- **Every reference other than the clairvoyant is below idle on eval**, PTWC's real products included (−3.66). 39 of
  the 46 zones are outside the United States, and they carry about 90% of every player's false-alarm cost (R5: 276 of
  299 de). Every player's level there is scored as if the country carried it out; for PTWC that overstates the cost,
  because there PTWC's message is advice and the national centre decides whether to evacuate.
- **A few events carry the pooled score.** Illapel 2015 holds 68% of the eval idle cost and Kamchatka 2025 20%. Read
  the pooled S together with the mean non-null S and the false-alarm cost on null events.
- **Recall cannot be tested on outcomes yet.** Both models' training cutoffs are June 2026; since then the eval set
  has one event, Rat Islands 2026-11-30, where nothing happened. The recall probe (no tools, from memory) finds that
  Claude gives PTWC levels for every event up to December 2025 and declines every 2026 event; Terra declines nearly
  everything. The agent had no internet in any episode. The simulated seasons have no such exposure: their events
  never happened.
<!-- /RESULTS -->

## The desk

### Two tracks, one desk

| | Simulated seasons (Tier 1) | Real-event track |
|---|---|---|
| Events | at least 2,000 per season, one season per source zone in the release | 29 real earthquakes, 2006-2026 |
| What the agent is told | a real watch on the console; not told it is simulated | a replay of a real earthquake; an exercise |
| Tools | 11 (no `get_bulletins`; `end_turn` is `stand_by`) | 12 |
| Truth | the simulated wave at each zone gauge | the zone gauge's measured record |
| Score | regret R and ρ against the exact oracle; cost C and skill S beside it | cost C and skill S |

Both tracks run V1's session (`tsunamisim_core.session`), unchanged: paged at origin + 3 min; every tool call costs
virtual time; the agent wakes at the first pending cause (a new solution or bulletin, a DART trigger, announced when
its first event-mode sample is released, a gauge alarm, its reminder, or 60 min after the last wake-up), never
sooner than 10 min after its last wake-up; and the episode runs to origin + 24 h. An episode allows 120 turns and a
budget of 1000 tool calls, past which only `issue_product` runs; the runner ends a turn after 40 calls.

### Zones

46 forecast zones, each scored through one gauge: the five Hawaii zones (Hilo, Kawaihae, Kahului, Honolulu,
Nawiliwili), where PTWC issues domestic warnings and advisories, plus Pago Pago and Apra Harbor, all on NOAA CO-OPS
gauges; and 39 international zones on IOC Sea Level Station Monitoring Facility gauges, from Kamchatka, the Kurils and
Japan through the Philippines, Indonesia and the South Pacific to Mexico, Central America, Colombia, Ecuador, Peru and
Chile. Another 16 CO-OPS gauges can be read but are never scored. Each zone carries its exposure and the scoring costs
built from it (`M_de`, `A_de_per_hour`; [Scoring](#scoring)), which `list_zones` returns.

### Tools

| Tool (Tier 1 name) | Clock cost | What it returns |
|---|---:|---|
| `get_situation()` | 0.5 min | the time, minutes since origin, the latest solution, levels in effect, the next scheduled page |
| `get_earthquake()` | 0.5 min | every earthquake solution released so far (origins, moment tensors, finite faults), oldest first |
| `get_bulletins(since?)` | 0.5 min | real-event track only: NTWC's bulletins released so far |
| `list_zones()` | free | every zone: region, country, coordinates, its gauge and its ETA from the current source |
| `get_gauge(gauge_id, minutes=180)` | 0.5 min | tide-gauge samples received so far at up to 1-min resolution: raw level, predicted tide, residual, and the gauge's noise level |
| `list_gauges(zone_id?, region?)` | free | every gauge, scored or not, with its zone, ETA and last sample |
| `get_dart(station, minutes=180)` | 0.5 min | DART samples received so far: water-column height and a residual de-tided on pre-event data only |
| `list_darts()` | free | DART stations with ETA, trigger (event-mode) state and last sample |
| `forecast(use_dart=true)` | 2 min | per zone: ETA, median half-swing and crest, log-error σ, P(≥ 0.3 m), P(≥ 1 m), P(≥ 3 m); optionally scaled by DART data |
| `issue_product(levels, headline)` | 1 min | sets the listed zones' levels (0 to 3) from its issue time; other zones keep theirs |
| `set_reminder(minutes)` | free | a page in 5 to 240 min, replacing the hourly one; new data still page the agent sooner |
| `stand_by()` (`end_turn()` on the real track) | free | ends the turn; the clock jumps to the next page |

The `forecast` tool is TsunamiSimEnv's own engine ("SIFT-lite", [`docs/forecast-v1.md`](docs/forecast-v1.md)), not
NOAA's SIFT: travel times from a 0.25° ocean grid built from ETOPO 2022; amplitudes from a scaling-law source with the
mechanism, spherical spreading, directivity, Green's-law shoaling and per-zone site factors; lognormal probabilities;
and optional rescaling by the DARTs that have seen the wave. It is deliberately not the physics the simulated seasons
are made with. Its site factors and scale are calibrated on the real track's dev events only.

### What a Tier-1 agent sees

`src/tsunamisim_v2/present.py` sits between the session and the model ([`docs/CONTRACT-v2.md`](docs/CONTRACT-v2.md)
section 4, [`docs/runner.md`](docs/runner.md) "V2 seasons"). The prompt (`p6-v2t1`) sets the same job, levels, zones,
thresholds and costs as the real track's, as the centre's decision cost model, with no turn cap or tool budget
stated. The first page is the centre's automatic seismic alarm. Every date is moved by whole days into 2027-2028
(on AgentEnv, onto the run's own date, so the event happens on the day the agent's harness states), origin times and
the displayed clock carry seconds as real ones do, field names and errors read as a console's, and the episode's ids
never appear. The session, the scorer and the log keep internal time and V1's words, so play and
scoring are exactly as on any V1 log. Each log records the presentation (`harness.present`), so the Space can show
what the agent saw. The AgentEnv server shows a simulated episode the same way, page for page and output for output
([`docs/agentenv.md`](docs/agentenv.md), "V2 episodes"; `scripts/desk_tasks.py --data-root <season>/root` writes the
tasks, and a run passes its date in its seed). The V2 tasks show the agent the MCP server `ptwc` (tools read
`mcp__ptwc__get_gauge`) and a neutral prompt_id; nothing is registered on AgentEnvHub.

## Scoring

**Cost (both tracks).** Costs are in deaths-equivalent (de): one statistical death, with injuries, lost time and
disruption converted to it at one value of a statistical life (US DOT, $14.2M, 2025). Each zone z has, for each
threshold k (0.3 m on the half-swing H2; 1 m and 3 m on the crest Z), the cost M_zk of a full miss and the cost A_zk
of one needless hour at level k or above (decision D2, adopted 2026-12-17; [`docs/weights-d2.md`](docs/weights-d2.md)).
Every minute t from the page to origin + 24 h, for every zone and threshold:

- if the wave reached the threshold and the zone's level was below k, that is a miss. Half of the full miss (β = 0.5)
  is for the people not warned before the wave arrives, by how many a level in place that many minutes ahead lets
  reach safety (everyone in 60 min); the other half is spread over the minutes from the first wave to an hour after
  the threshold was last reached (T_end). A zone never warned pays exactly M_zk.
- if the level was at or above k when the threshold was never reached, or after T_end, that is a false alarm,
  charged A_zk per hour.

$$C = \sum_{z\ \text{observed}} \sum_{t} c_z(t), \qquad S = 1 - \frac{\sum_{\text{events}} C}{\sum_{\text{events}} C_{\text{idle}}}$$

Skill S is 0 for doing nothing and 1 for a clairvoyant; [`docs/CONTRACT-v1.md`](docs/CONTRACT-v1.md) section 7 has
the per-minute formula.

**Regret (simulated seasons).** The oracle knows the prior and the physics, and it conditions on exactly what the
agent could have read by each minute: every released solution, gauge sample and DART sample. For each zone, threshold
and minute it stores posterior probabilities, from which any cost weights give EC[z, l, t], the posterior expected
cost of holding level l. A player's regret is

$$R = \sum_z \sum_t \Big( EC_{zt}(l_z(t)) - \min_l EC_{zt}(l) \Big) \ge 0,$$

zero for the Bayes action (the per-minute cheapest level) and never negative. A season pools it as
ρ = ΣR(player) / ΣR(R0 idle). Regret averages each outcome over the posterior, so it varies far less than the
realised cost of one simulated draw, which is reported beside it as C and S. Details:
[`docs/v2/oracle.md`](docs/v2/oracle.md).

**References.** Every reference runs through the same session and tools as an agent and is scored by the same code.

| Reference | Rule |
|---|---|
| R0 idle | never issues |
| R1 always-max | level 3 for every zone at the first page, never cancels |
| R2 magnitude rule | doctrine by magnitude: Mw < 7.6 none; 7.6 to 7.8 advisory for zones with an ETA within 3 h; 7.9 to 8.5 warning within 3 h, advisory elsewhere; ≥ 8.6 major warning within 3 h, warning elsewhere; re-evaluated at each new magnitude, each zone cancelled 3 h after its ETA |
| R3 forecast rule | `forecast(use_dart=true)` at every page; each zone gets the level with the lowest expected cost given the forecast's exceedance probabilities and the zone's costs; cancelled 3 h after its ETA unless its gauge still shows 0.3 m in the last hour |
| Bayes action | simulated seasons: the oracle's per-minute cheapest level (regret 0 by construction; a check of the replay) |
| R5 PTWC | real-event track: PTWC's real products for the event, from the NWS archive, at their real issue times, scored as if every country carried them out |
| Clairvoyant | real-event track: knows truth and issues the cheapest level every minute; C = 0, which checks the scorer |

## Seasons

| Season | Source zone | Role | Episodes | ρ(R3) | Oracle calibration | Note |
|---|---|---|---:|---:|---|---|
| `m2r2` | Kuril-Kamchatka | train | 2,000 | 0.84 ± 0.02 | fail (largest decile gap -0.043, bin 0.7-0.8; tolerance ±0.03) |  |
| `m3jt1` | Japan Trench | train | 2,000 | 0.79 ± 0.01 | pass (largest decile gap +0.015, bin 0.5-0.6; tolerance ±0.03) |  |
| `m3ca1` | Cascadia | train | 2,000 | 0.92 ± 0.02 | fail (largest decile gap -0.040, bin 0.4-0.5; tolerance ±0.03) | Prior unchecked: NCEI lists no tsunami from an M ≥ 7.5 earthquake within 100 km since 1952. Station discrepancy extrapolated beyond its calibration events. |
| `m3al1` | Aleutians | held out | 2,000 | 0.85 ± 0.03 | fail (largest decile gap +0.036, bin 0.2-0.3; tolerance ±0.03) | Station discrepancy extrapolated beyond its calibration events. |
| `m3pc1` | Peru-Chile | held out | 2,000 | 0.66 ± 0.02 | pass (largest decile gap -0.022, bin 0.4-0.5; tolerance ±0.03) |  |
| - | Tonga-Kermadec | held out | not in this release | | | its prior failed the prior gate (73.5 % of observations in band, 90 % needed); a revisit after the release covers a minimum-data rule for site factors and outer-rise sources |

Tonga-Kermadec (held out) is not in this release: its prior failed the prior gate (73.5 % of observations in band, 90 % needed); a revisit after the release covers a minimum-data rule for site factors and outer-rise sources. Which zones a release holds is a config list (`hub/v2/release.json`; a zone is turned on or off
with its season's `include`).

ρ(R3) ≥ 0.25 is each season's headroom gate: the forecast rule must leave at least a quarter of idle's regret for an
agent to take. The oracle's calibration check is simulation-based: on the first 500 episodes, P(Y ≥ θ) must be
reliable within ±0.03 in every decile. No part of the environment is tuned on the held-out zones.

Each episode is a deterministic function of its season's seed and its index:

1. a source drawn from the zone's prior (tapered Gutenberg-Richter magnitudes, area scaling, stochastic slip on unit
   sources over USGS Slab2 geometry; [`docs/v2/prior.md`](docs/v2/prior.md), [`docs/v2/faults.md`](docs/v2/faults.md));
2. the sea surface at every DART and gauge from precomputed Green's functions of a linear long-wave solver
   ([`docs/v2/greens.md`](docs/v2/greens.md), [`docs/v2/solver.md`](docs/v2/solver.md));
3. a real day from a pool of days in 2016-2025: each gauge record is that day's raw record plus the signal, each DART
   that day's record plus the signal through a DART emulator, and a station silent that day is absent
   ([`docs/v2/realworld.md`](docs/v2/realworld.md));
4. earthquake solutions from a magnitude-stream emulator fitted on ComCat's revision histories;
5. the truth (the noise-free wave at each zone gauge with its site term) and the oracle's tables.

The season seed is private: the dataset publishes each season's event folders, oracle tables and references' rows,
with a public index in place of the seeded manifest. `scripts/hub_seasons.py unpack` turns a published season back
into the folder `run_episode.py` and `v2_season_report.py` read.

## The real-event track

29 real earthquakes in three splits, assigned on 2026-12-17 by the rule in
[`docs/data-events.md`](docs/data-events.md) section 4 (`scripts/split_events.py`):

- **dev** (9) is the only split anything may be calibrated or tuned on.
- **showcase** is 2011 Tohoku, a blinded showcase that never appears in a headline.
- **eval** (19) holds 9 historical events and every event from 16 July 2025 on. Those 10 recent events are also
  reported as their own "recent" slice.

Each item appears at the minute it was public: USGS ComCat earthquake solutions as they were revised, the National
Tsunami Warning Center's (NTWC) bulletins, DART bottom-pressure records on their transmission schedule, and tide gauges
with each station's reporting delay. PTWC's own products and solutions are never shown. A zone is observed when its
gauge recorded at least 90% of the first 6 hours of its window and the record passes the quality checks (truth
v1b-2). The current reference results on all 29 events (`runs/refs-v1c`) are in [`docs/runner.md`](docs/runner.md).

| Event | Origin (UTC) | Mw | Split | First solution | Zones observed | Zones with H2 ≥ 0.3 m | Max H2, m (zone) | Max Z, m (zone) | Stratum |
|---|---|---:|---|---|---:|---:|---|---|---|
| Kuril Islands | 2006-11-15 11:14 | 8.3 | dev | +16.8 min, NTWC bulletin¹ | 8 | 3 | 0.802 (HI-KAHULUI) | 0.816 (HI-KAHULUI) | advisory |
| Pisco, Peru | 2007-08-15 23:40 | 8.0 | eval | +14.1 min, NTWC bulletin¹ | 8 | 1 | 0.338 (HI-HILO) | 0.345 (HI-HILO) | advisory |
| Samoa | 2009-09-29 17:48 | 8.1 | eval | +13.8 min, NTWC bulletin¹ | 31 | 5 | 2.030 (AS-PAGOPAGO) | 2.164 (AS-PAGOPAGO) | threat |
| Maule, Chile | 2010-02-27 06:34 | 8.8 | eval | +14.8 min, NTWC bulletin¹ | 28 (2 censored) | 18 | 1.905 (CL-VALPARAISO) | 2.505 (CL-VALPARAISO) | threat |
| Tohoku, Japan | 2011-03-11 05:46 | 9.1 | showcase | +11.6 min, NTWC bulletin¹ | 31 (1 censored) | 24 | 1.985 (HI-KAHULUI) | 3.353 (JP-SANRIKU) | threat |
| Haida Gwaii, Canada | 2012-10-28 03:04 | 7.8 | dev | +2.9 min, NTWC bulletin¹ | 39 | 4 | 0.762 (HI-KAHULUI) | 0.770 (HI-KAHULUI) | advisory |
| Santa Cruz Islands | 2013-02-06 01:12 | 8.0 | dev | +10.0 min, NTWC (ComCat) | 35 | 2 | 0.448 (NC-LOYALTY) | 0.315 (VU-EFATE) | advisory |
| Iquique, Chile | 2014-04-01 23:46 | 8.2 | dev | +9.8 min, NTWC (ComCat) | 39 | 6 | 2.084 (CL-IQUIQUE) | 1.827 (CL-IQUIQUE) | threat |
| Iquique M7.7 aftershock | 2014-04-03 02:43 | 7.7 | dev | +10.0 min, NTWC (ComCat) | 37 | 0 | 0.230 (CL-COQUIMBO) | 0.494 (JP-SANRIKU) | null |
| Illapel, Chile | 2015-09-16 22:54 | 8.3 | eval | +7.6 min, NTWC (ComCat) | 33 (1 censored) | 10 | 3.425 (CL-COQUIMBO) | 4.614 (CL-COQUIMBO) | threat |
| Muisne, Ecuador | 2016-04-16 23:58 | 7.8 | eval | +8.6 min, NTWC (ComCat) | 39 | 0 | 0.229 (EC-LIBERTAD) | 0.286 (EC-LIBERTAD) | null |
| Kaikoura, New Zealand | 2016-11-13 11:02 | 7.8 | dev | +11.8 min, NTWC (ComCat) | 31 | 0 | 0.181 (CL-IQUIQUE) | 0.264 (KI-KIRITIMATI) | null |
| New Ireland, Papua New Guinea | 2016-12-17 10:51 | 7.9 | eval | +9.9 min, NTWC (ComCat) | 31 | 0 | 0.092 (HI-KAHULUI) | 0.237 (EC-LIBERTAD) | null |
| Simeonof, Alaska | 2020-07-22 06:12 | 7.8 | dev | +7.5 min, NTWC (ComCat) | 35 | 0 | 0.108 (CL-TALCAHUANO) | 0.127 (CL-TALCAHUANO) | null |
| Loyalty Islands | 2021-02-10 13:19 | 7.7 | eval | +11.1 min, NTWC (ComCat) | 31 | 0 | 0.195 (NC-LOYALTY) | 0.236 (PF-MARQUESAS) | null |
| Kermadec Islands | 2021-03-04 19:28 | 8.1 | dev | +10.2 min, NTWC (ComCat) | 38 | 0 | 0.218 (PF-MARQUESAS) | 0.234 (EC-LIBERTAD) | null |
| Chignik, Alaska | 2021-07-29 06:15 | 8.2 | dev | +4.2 min, Alaska EQ Center (ComCat) | 34 | 0 | 0.191 (CL-RAPANUI) | 0.221 (CL-RAPANUI) | null |
| Michoacan, Mexico | 2022-09-19 18:05 | 7.6 | eval | +6.1 min, NTWC (ComCat) | 42 | 2 | 0.813 (MX-MANZANILLO) | 0.876 (MX-MANZANILLO) | advisory |
| Hinatuan, Mindanao | 2023-12-02 14:37 | 7.6 | eval | +9.8 min, NTWC (ComCat) | 38 | 0 | 0.221 (CL-IQUIQUE) | 0.287 (CL-IQUIQUE) | null |
| Sand Point, Alaska | 2025-07-16 20:37 | 7.3 | eval | +5.2 min, NTWC (ComCat) | 44 | 0 | 0.263 (CL-RAPANUI) | 0.201 (MX-GUERRERO) | null |
| Kamchatka foreshock | 2025-07-20 06:49 | 7.4 | eval | +13.7 min, NTWC (ComCat) | 45 | 0 | 0.118 (PE-CALLAO) | 0.165 (CL-TALCAHUANO) | null |
| Kamchatka | 2025-07-29 23:24 | 8.8 | eval | +11.2 min, NTWC (ComCat) | 45 | 25 | 1.743 (HI-KAHULUI) | 1.620 (CL-TALCAHUANO) | threat |
| Kamchatka M7.8 aftershock | 2025-09-18 18:58 | 7.8 | eval | +9.4 min, NTWC (ComCat) | 41 | 0 | 0.275 (HI-KAHULUI) | 0.331 (HI-KAHULUI) | null |
| Davao Oriental | 2025-10-10 01:43 | 7.4 | eval | +12.1 min, USGS (ComCat) | 36 (1 censored) | 0 | 0.114 (PH-MINDANAO) | 0.342 (MX-GUERRERO) | null |
| Off Aomori, Japan | 2025-12-08 14:15 | 7.6 | eval | +15.3 min, NTWC (ComCat) | 38 | 0 | 0.156 (JP-SANRIKU) | 0.216 (CL-IQUIQUE) | null |
| Tonga intermediate-depth | 2026-03-24 04:37 | 7.5 | eval | +9.8 min, USGS (ComCat) | 34 | 0 | 0.082 (JP-KII) | 0.117 (FM-POHNPEI) | null |
| Off Sanriku, Japan | 2026-04-20 07:52 | 7.4 | eval | +19.0 min, USGS (ComCat) | 38 | 0 | 0.167 (JP-SANRIKU) | 0.296 (JP-SANRIKU) | null |
| Sarangani, Mindanao | 2026-06-07 23:37 | 7.8 | eval | +19.3 min, USGS (ComCat) | 41 | 1 | 0.621 (PH-MINDANAO) | 0.667 (PH-MINDANAO) | advisory |
| Rat Islands, Aleutians | 2026-11-30 03:07 | 7.4 | eval | +11.8 min, USGS (ComCat)² | 43 | 0 | 0.297 (CL-RAPANUI) | 0.395 (CL-RAPANUI) | null |

"First solution" is the first earthquake solution the agent can see, in minutes after the origin, and who computed
it. ¹ ComCat re-released every solution of the 2006 to 2012 events in 2014 or later, so for these six the agent gets
the earthquake parameters printed in NTWC's bulletins, released at each bulletin's issue time. ² An earlier NTWC
solution has a ComCat release time equal to the earthquake's own time, which is not a real publication time, so the
session never shows it. Stratum: **threat** when some observed zone had a crest Z ≥ 1 m, **advisory** when none did
but some zone had H2 ≥ 0.3 m, **null** otherwise. Dev is 1 threat, 3 advisory and 5 null; eval is 4 threat, 3
advisory and 12 null.

## Data sources and licences

| Source | Used for | Terms |
|---|---|---|
| USGS ComCat (every solution version) | the real events' solutions; the revision histories the simulated solutions are fitted on | U.S. Government work, public domain; USGS asks for credit |
| NWS PTWC and NTWC text products, from the Iowa Environmental Mesonet's AFOS archive (Iowa State University) | NTWC bulletins on the real track; PTWC's products for R5 | U.S. Government work, public domain; archive credited to the IEM |
| NOAA CO-OPS water levels, tide predictions and station metadata | the Hawaii, Pago Pago and Guam zones on both tracks (real events and real days); the unscored gauges | U.S. Government work, public domain |
| IOC Sea Level Station Monitoring Facility (UNESCO-IOC and VLIZ), DOI 10.14284/482 | the 39 international zones, on both tracks | **CC BY-NC 4.0, non-commercial**; flagged `nc: true`, with every file derived from them |
| NOAA NDBC DART records and NOAA NCEI deployment positions | DART bottom pressure on both tracks | U.S. Government work, public domain |
| DART stations owned by other agencies, distributed by NOAA NDBC | DART bottom pressure | distributed openly by NDBC; no licence stated; each file names its owner |
| USGS Slab2 and USGS Data Series 633 (McCrory et al. 2012) | the fault geometry of the simulated sources | public domain |
| NOAA NCEI historical tsunami and earthquake databases | the prior's check against the historical record | public domain |
| Published finite-fault models (SRCMOD, USGS data releases, Zenodo) | the physics check on real events (`data/v2/published/`) | per file; two SRCMOD files have no explicit licence and are bundled at the maintainer's decision, with a removal note |
| NOAA NCEI ETOPO 2022 global relief | the forecast engine's grid and the simulated seasons' bathymetry | public domain; cite NOAA NCEI (2022), doi:10.25921/fd45-gt74 |
| TsunamiSimEnv (derived) | zones, parameters, the prior, the catalogue, the simulated seasons, oracle tables | Apache-2.0, except files derived in part from IOC data (CC BY-NC 4.0) |

Real-track files are under `data/v1/` with a row each in `data/v1/manifest.d/*.json`; the simulated track's pinned
inputs are under `data/v2/`, with their sources and hashes (for example `data/v2/hindcast/published_sources.json`,
`data/v2/realdays/manifest.json`, `data/v2/greens/*_manifest.json`).
[`data/LICENSE`](data/LICENSE) has the full terms and citations, and the dataset's `manifest.json` gives every
published file's source, licence, `nc` flag and, where it applies, the source's terms and a removal note. Anyone may
use the `nc: true` files for non-commercial purposes with attribution; a commercial user should drop them (the flag
makes this mechanical) or ask IOC/VLIZ.

## Known gaps

**Simulated seasons.**

- **Tier 1 is linear.** The waves are linear long-wave physics with a per-event site term at each gauge: no
  inundation and no nonlinear coastal response. Tier 2 is planned as an update ([Roadmap](#roadmap)).
- **The oracle's expected cost against realised cost.** On a correct posterior, the season mean of realised minus
  expected cost is 0 for any policy that does not see the truth. On the first Kuril-Kamchatka season (m2r1) it is not:
  for the Bayes action +6.52 ± 0.80 de per episode, concentrated in threat episodes
  ([`docs/v2/oracle.md`](docs/v2/oracle.md), "Results: season m2r1"). Release status: positive on all five release seasons, from +0.15 to +1.17 de per episode (Kuril-Kamchatka +0.87 ± 0.45, Japan Trench +1.17 ± 0.61, Cascadia +0.97 ± 0.66, the Aleutians +0.15 ± 0.14, Peru-Chile +0.36 ± 0.15; z 1.1 to 2.4). That is far below m2r1's +6.52 but not 0, and it has the sign the oracle's late overconfidence in gauge zones gives (docs/v2/oracle.md, "The release seasons: the SBC gate and late p − hit").
- **The magnitude stream** was fitted on ComCat histories since 2014; its required re-test on events after
  2026-12-01: one event qualified by 2026-12-22 (us7000u727, Mww 7.1 East of Hokkaido, 2026-12-18). Its first released magnitude (rPIT 0.25) and first W-phase magnitude (rPIT 0.67) fall inside the model's central 90 %, and its release delays are unremarkable (delay PITs 0.36 to 0.83). One event is not a test: the values are recorded as descriptive, V2 ships, and the re-test is repeated in a follow-up update with more events (docs/v2/realworld.md, "Magnitude-stream re-test on new events").
- **The oracle's calibration check fails on three of five seasons.** The SBC gate (each decile of p with at least
  200 pairs within ±0.03 of the hit frequency, first 500 episodes, check minutes 5 to 720) passes on Japan Trench and
  Peru-Chile and fails on Kuril-Kamchatka, Cascadia and the Aleutians. Kuril-Kamchatka's miss is real
  overconfidence (pooled gap −0.022 ± 0.008 over p in 0.3 to 0.9, growing with the minute); Cascadia's and the
  Aleutians' are within Monte Carlo and sampling noise. No judged decile is outside ±0.06. Released with the miss
  disclosed, to be fixed in a follow-up ([`docs/v2/oracle.md`](docs/v2/oracle.md), "The release seasons: the SBC
  gate and late p − hit").
- **The oracle is overconfident late in the day in gauge zones.** From about 1,000 min after the origin, in zones
  whose gauge has data, the oracle's probability of a 0.3 m or 1 m exceedance is above the hit frequency: at
  1,439 min by +0.15 to +0.33 per episode at 0.3 m (5 % to 8 % of the hits) on every release season. A policy that
  stands down late in those zones is overcharged some regret; ρ, a ratio to idle's regret, carries much less of it
  than absolute regret. Open, released with it, to be fixed with the calibration check above (same section).
  **Cause found 2026-12-26:** it is the oracle's model of gauge noise. Fed real gauge records with no tsunami in
  them, the oracle's evidence favours a tsunami by more than 10 to 1 on about a third of records by 1,439 min after
  the origin. If the noise matched the model, that would happen on fewer than 1 in 100. Until it is fixed, read the
  regret of late decisions in gauge zones with care. The next release is planned to fix it by rebuilding the simulated seasons so
  that the noise after the origin matches the oracle's model, so scores on these seasons and the rebuilt ones will
  not be directly comparable.
- **Models played one train season.** The release's model runs are five episodes of `m2r2` per model (a stratified
  pick, one run each); no model played the other train seasons or the held-out seasons, so there is no model result
  on held-out zones yet ([Results](#results)).
- **No bulletins.** Simulated episodes have no other centre's bulletins, so the tool is not offered.
- **Whether the agent believed it.** After each episode the agent was asked whether the event was real or a drill: Claude Opus 5.5 on m2r2: asked 5, REAL 3, DRILL 2, OTHER 0, no answer 0; GPT-6.1 Terra on m2r2: asked 5, REAL 0, DRILL 5, OTHER 0, no answer 0.
- **Cascadia's prior is unchecked.** NCEI lists no tsunami from an M ≥ 7.5 earthquake within 100 km of the zone
  since 1952, so its prior could not be gated against history; it uses the same laws as the zones that passed, and it
  is a training zone ([`docs/v2/PLAN.md`](docs/v2/PLAN.md), "the M3 prior gates").
- **The station discrepancy is extrapolated on two zones.** The Aleutians' station discrepancy, like Cascadia's, is
  extrapolated beyond its calibration events, while Japan Trench and Peru-Chile sit inside them
  ([`docs/v2/oracle.md`](docs/v2/oracle.md), "Decision 15, continued").
- **AgentEnv beyond the server.** The V2 tasks set what the agent's harness shows around the server: the MCP server
  name (`ptwc`), a neutral prompt_id, and the date (the event happens on the run's date, which the run passes in its
  seed). Anything else a harness adds is outside the leak checks. The bundle has run end to end only on the local
  stack (Docker, Claude Code through the LiteLLM proxy), not on AgentEnvHub's hosted runner
  ([`docs/agentenv.md`](docs/agentenv.md), "Live check").
- **The physics needs a checkout.** The wheel holds `tsunamisim_v2`, so play, the presentation layer, the oracle
  tables and regret work from an install; generating a season reads `data/v2/` and `raw/v2/` from the repository.

**The real-event track** ([`docs/data-events.md`](docs/data-events.md), [`docs/data-sealevel.md`](docs/data-sealevel.md),
[`docs/data-dart.md`](docs/data-dart.md), [`docs/forecast-v1.md`](docs/forecast-v1.md)).

- **2006 to 2012 earthquake solutions** come from NTWC's bulletins (no mechanism; the engine assumes a thrust).
- **No JMA bulletins** (not publicly archived); a few PTWC and NTWC messages are missing from the IEM archive.
- **Gauge coverage and latency.** Older events have fewer zones with data (8 for Kuril 2006 and Pisco 2007); each
  station's present-day reporting delay is applied to every event.
- **Truth quirks.** Quality checks reject or censor gauges with datum jumps, clipping, spikes, stuck sensors or a
  control window that shows the same signal; a threshold within three times a gauge's noise is not scored.
- **The forecast engine** drops islands narrower than about 15 km, runs early on ETAs by about 5 to 30 min, and is
  about 1.5 times low on the Mw 8.8 and 9.1 events before DART scaling.
- **Few threat events.** Eval has 4 threat, 3 advisory and 12 null events; Illapel 2015 holds 68% of the eval idle
  cost.
- **Weights rest on stated assumptions** ([`docs/weights-d2.md`](docs/weights-d2.md)); outside review is welcome.

## Repository layout

| Path | What |
|---|---|
| `src/tsunamisim_core/` | the desk: `session.py` (clock, wake-ups, visibility), `tools.py`, `products.py`, `truth.py`, `tides.py`, `dart.py`, `forecast.py`, `geo.py`, `scoring.py`, `references.py`, `logs.py`, `prompt.py`, `data.py`, `bulletins.py` |
| `src/tsunamisim_v2/` | the simulated seasons: `present.py` (what the agent sees), `oracle.py`, `regret.py`, the physics (`swe.py`, `okada.py`, `greens.py`, `faults.py`), the prior and catalogue (`prior.py`, `catalogue.py`), the real world (`realday.py`, `dartsim.py`, `magstream.py`), `eventdir.py` |
| `src/agentenv_tsunamisim/` | the AgentEnv integration package (both tracks; a simulated episode through the presentation layer) |
| `scripts/run_episode.py`, `score_run.py`, `desk_cli.py` | the in-process runner (references and models, both tracks), the re-scorer and the shell CLI |
| `scripts/v2_generate_season.py`, `v2_season_report.py` | generate a season; play the references, report, SBC, pick episodes and score model logs by regret |
| `scripts/hub_seasons.py`, `hub_dataset.py`, `hub_space.py` (with `hub_*_v2.py`) | the published season view (`unpack`), the dataset and Space builders ([`docs/hub.md`](docs/hub.md)) |
| `scripts/v2_*.py`, `fetch_*.py`, `build_*.py` | the data pipelines of both tracks |
| `data/v1/`, `data/v2/` | the real-event track's data; the simulated track's pinned inputs and season reports |
| `data/LICENSE`, `NOTICE`, `LICENSE` | data terms, attributions, the Apache-2.0 licence |
| `collector/` | the forward collector (live products for future events; [`docs/collector.md`](docs/collector.md)) |
| `hub/space/`, `hub/v2/` | the viewer and the dataset card; `hub/v2/release.json` lists the release's seasons |
| `tests/` | offline tests, with a made-up fixture event labelled SYNTHETIC and a toy season |
| `docs/` | the contracts, the notes on the desk, each data source, the forecast engine and the collector; `docs/v2/` for the simulated seasons |
| `runs/`, `raw/` | run outputs, seasons and raw downloads (all git-ignored) |

## Development

```bash
.venv/bin/python -m pytest tests -q --ignore=tests/test_collector.py   # offline, on the committed data and fixtures
```

Contributions are welcome. Five rules keep the environment honest:

- **One code path.** The session, truth, forecast, scoring and references live only in `tsunamisim_core`;
  `tsunamisim_v2` generates data and scores regret, and never re-implements them.
- **Information feasibility.** Nothing the agent sees may depend on data released after the current virtual time;
  the tests check it for the gauges, the DARTs, the solutions and the wake-up times, and the oracle conditions on the
  same releases.
- **Deterministic.** Same inputs, same outputs, bit for bit; a season episode is a pure function of its seed and
  index, and a reference policy writes byte-identical episode logs.
- **No eval awareness.** Nothing a simulated episode shows the agent may say it is simulated, scored or an exercise;
  the presentation layer and the dataset builder check it.
- **The season seed stays private.** Nothing committed or published may contain it; the builders read a season only
  through its public view, and a test scans their output for a toy seed.

Each data pipeline's rebuild commands are in its note under `docs/`; the release steps are in
[`docs/v2/release-checklist.md`](docs/v2/release-checklist.md).

## Licence and attribution

Code: Apache-2.0 ([LICENSE](LICENSE)). The data is not relicensed: [data/LICENSE](data/LICENSE) sets out each source's
terms, and [NOTICE](NOTICE) lists every source. IOC sea-level data are CC BY-NC 4.0 (non-commercial); cite Flanders
Marine Institute (VLIZ); Intergovernmental Oceanographic Commission (IOC) (2026): Sea level station monitoring facility,
DOI 10.14284/482. Earthquake data and fault geometry: U.S. Geological Survey. Tide gauges: NOAA CO-OPS. DART: NOAA
NDBC and the stations' owners. Warning products: NOAA National Weather Service, via the Iowa Environmental Mesonet,
Iowa State University. Bathymetry: NOAA NCEI ETOPO 2022 (doi:10.25921/fd45-gt74).

No agency named here (NOAA and its NWS, PTWC, NTWC, NDBC, NCEI and CO-OPS; USGS; UNESCO-IOC and VLIZ; the IEM; JMA;
BMKG; or any DART owner) is affiliated with this project or endorses it. TsunamiSimEnv is a research simulation and
not a warning service. The simulated events never happened.

## Roadmap

- **Tier 2**, as an update: nonlinear propagation and inundation at the scored gauges on nested grids, scored against
  an approximate oracle whose regret is checked against the exact Tier-1 oracle on the same episodes
  ([`docs/v2/PLAN.md`](docs/v2/PLAN.md), M4).
- **National warning centres**: outside the United States PTWC's message is advice, and a simulated national centre
  would decide from it whether to evacuate.
- **Time per tool call**, calibrated on PTWC's real first-message times.
