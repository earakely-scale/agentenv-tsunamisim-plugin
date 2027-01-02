# TsunamiSimEnv: the PTWC tsunami warning desk, on simulated and real events

TsunamiSimEnv is an environment for the [AgentEnv Framework](https://www.agentenvframework.com) in which a
language-model agent is the duty scientist at the Pacific Tsunami Warning Center (PTWC). Seismograms, earthquake
solutions, DART deep-ocean buoys and tide gauges arrive on a virtual clock, and for each of 46 coastal zones around the Pacific the
agent keeps a threat level in effect: none, advisory (0.3 to 1 m), warning (1 to 3 m) or major warning (over 3 m).
Every tool call costs virtual time. A deterministic verifier scores every zone and minute.

The dataset has two tracks, played through the same session, tools and scorer:

- **Simulated seasons**, in `seasons/`, one per source zone, {{N_EPISODES_TOTAL}} episodes in all. <!-- zones -->
  Each episode's earthquake is drawn from a published prior for its zone. Its seismograms are computed for a fixed set
  of 144 real stations and added to those stations' real background noise; its tsunami is propagated by linear
  long-wave physics on that zone's fault basis and added to a real day's gauge and DART records. Because the prior,
  the physics and the noise are known, the best possible level at every minute, given everything released by then, can
  be computed. Every episode gets a **score** from 0 to 1 against it: 1 is that best possible play, 0 is doing
  nothing.
- **The real-event track**, in `real/`. 29 real Pacific earthquakes from 2006 to 2026, rebuilt from archived USGS
  ComCat solutions, NTWC bulletins, DART records and tide gauges, each released at the minute it was public, and
  scored against what the gauges measured.

> **Simulated, and the agent was not told.** Every event in `seasons/` is simulated: the earthquake, the tsunami and
> every seismogram, solution and gauge signal of it never happened. The agents whose runs are published here were **not told**
> that these events were simulated. The reason is eval awareness: a model that believes it is in a test may act
> differently from one that believes it is on a real watch, and the point is to measure the second. So nothing the
> agent saw says simulated, exercise, scored or capped, and nothing names the episode. Dates are moved by whole days
> into 2027-2028 (on AgentEnv, onto the run's own date, the date the agent's harness states), origin times are off the
> whole minute, and the console speaks in operational words (`stand_by` to wait). `seasons/<season>/tasks/` shows
> exactly what the agent saw. The episode logs, the scorer and this dataset keep internal times and say plainly that
> the events are simulated. On the real-event track the agent is told it is working a replay of a real earthquake.

TsunamiSimEnv is a research simulation. It is not a warning service and not for operational use.

**Contents:** [Leaderboard](#leaderboard) · [The desk](#the-desk) · [Scoring](#scoring) · [Seasons](#seasons) ·
[What is inside](#what-is-inside) · [Data sources and licences](#data-sources-and-licences) ·
[Known gaps](#known-gaps) · [Citation](#citation)

## Leaderboard

Model runs: {{MODELS_LIST}}, run on {{MODEL_RUN_DATES}} with `scripts/run_episode.py`, prompt `{{PROMPT_VERSION}}`,
presentation `{{PRESENT_VERSION}}`, {{N_MODEL_EPISODES}} episodes per model. Every model played the same episodes:
{{MODEL_COVERAGE}} Compare a model with the references on those same episodes (each model's `score.json`, and the
model's own rows below). Every number in the tables is computed by the builder from the files in this dataset.

### Simulated seasons: the score

Each task (one episode) gets a score between 0 and 1 when it ends:

score = clip(1 − R / max(R_idle, 1), 0, 1)

R is the player's regret on the task and R_idle the regret of doing nothing, both in deaths-equivalent
([Scoring](#scoring)). In words: the score is the share of doing nothing's loss that the player avoided.

- **1 is the oracle.** Regret measures how much more a player's levels are expected to cost than the cheapest levels
  given everything released by each minute. The oracle holds those levels, so its regret is 0 and it scores 1. Regret
  is never negative, so no player scores above the oracle, even one whose levels happen to cost less on the day.
- **0 is doing nothing.** On a task where doing nothing loses 1 de or more, doing nothing scores 0. Where it loses
  less, the divisor stays at 1, so a small slip on a quiet day costs little, and doing nothing scores 1 − R_idle.
- **The clip.** A player worse than doing nothing scores 0, however much worse. Beside the score, the tables and the
  files show the same value before the floor at 0, 1 − R / max(R_idle, 1), and how many tasks fall below 0; that
  value and the regret show by how much.

The headline is the mean score over the **main set**: the tasks where doing nothing loses at least 3 de, that is
R_idle ≥ 3. **The tasks were selected.** Tasks outside the main set are left out of the headline. Below an R_idle of
3, a second oracle label of the same task can move a score by about 0.1, so the tasks from 0.7 to 3 are in neither
set. **Quiet tasks**, where doing nothing would score more than 0.3 (R_idle < 0.7), are drawn at random so that calm
days stay in the mix: in each season, one for every 19 of its tasks with R_idle ≥ 0.7. They are scored in their own
table, never in the headline. The selection read each task's idle regret from the oracle's final tables and nothing
else: no model result and no outcome. The oracle's calibration checks ran before the selection, on the episodes they
name, whatever their idle regret. Nothing the agent sees says that tasks were selected or which are quiet. Each
task's set is in `seasons/<season>/rows.jsonl`.

"Do nothing", "Always max" and "R3" are those references' scores on the same tasks as the player. The SE is the
standard error of the mean over tasks. rho, S and C follow, on the same tasks ([Scoring](#scoring)). "pooled train"
and "pooled held-out" pool every task of the seasons of that role.

<!-- leaderboard_tier1 -->

How to read this: {{RESULTS_READING}} On the main set of the held-out seasons, which no part of the environment was
tuned on, the forecast rule R3 scores {{SCORE_HELDOUT_R3}}.

The tasks of each season:

<!-- task_selection -->

### The real-event track: skill S

The real-event track keeps its own score, against what the gauges measured, and is not part of the score above.
S = 1 − sum C / sum C(idle), pooled over the events of a slice: 1 is the clairvoyant, 0 is doing nothing.

<!-- leaderboard_real -->

## The desk

The agent is paged by the seismic alarm a few minutes after the earthquake. From then until 24 hours after the
origin, every seismogram, earthquake solution, DART record and gauge sample is visible only from the minute it was (or, for a
simulated event, would have been) released. Time stands still while the agent works, and each request takes virtual
time; when the agent stands by, the clock moves to the next page: a new solution, a DART trigger, a gauge alarm, a
reminder it set, or an hour later. Levels take effect from their issue time.

The tools of a simulated episode, as the agent sees them:

<!-- tools -->

The seismic tools work on the station records that have reached the desk: predicted arrival times, P picks, Mwp and a
W-phase inversion (Geoscience Australia's ga-wphase). On the real-event track the agent has no seismic tools; it has
`get_bulletins` (the National Tsunami Warning Center's bulletins, as broadcast), and ends a turn with `end_turn`. The
other tools are the same, with the same costs. The `forecast`
tool is the environment's own fast engine (0.25° travel times and a scaling-law source), not the physics that made the
simulated waves.

## Scoring

**Cost.** Per zone z, threshold k (0.3 m on the half-swing H2, 1 m and 3 m on the crest Z) and scored minute t, a
level below a threshold the zone reached pays part of the full miss M_zk (half for the people not warned before the
first wave, by the lead time they had; half spread from the first wave to an hour after the last), and a level at or
above a threshold the zone did not reach pays A_zk per hour. M and A are in deaths-equivalent (de), from measured
costs of needless warnings and missed threats and the people exposed in each zone (decision D2). The same cost
function (`tsunamisim_core.scoring`, version v1c-1) scores both tracks.

**Regret (simulated seasons).** The oracle knows the prior and the physics, and it sees exactly what the agent could
see. At every scored minute it gives, per zone and level, the posterior expected cost EC of holding that level given
everything released by that minute. Its tables store posterior probabilities, not actions, so the weights can change
without new physics. A player's regret is

R = sum over zones and minutes of [ EC(level held) − min over levels of EC ] ≥ 0,

which is zero for the Bayes action. Regret averages each outcome over the posterior, so it varies far less than the
realised cost of a single draw, which is reported beside it as S.

**The score (simulated seasons)** turns each task's regret into a number from 0 to 1, against doing nothing's:
clip(1 − R / max(R_idle, 1), 0, 1), averaged over the main set ([Leaderboard](#leaderboard)). With the seismic desk
the oracle's tables start at minute 2 and a session at minute 3, so minute 2 is left out of both R and R_idle. As
secondary measures, a set of tasks pools regret as rho = sum R(player) / sum R(R0 idle) (0 is the Bayes action, 1 is
doing nothing, with the delta-method standard error of a ratio of sums), and the realised cost gives S. Because the
main set was chosen on each task's whole-day idle regret, on average its tasks turned out more dangerous than the
oracle expected in the first minutes, and the tasks left out quieter; see [Known gaps](#known-gaps).

**References.** R0 never issues. R1 sets level 3 everywhere at the first page. R2 sets levels by magnitude. R3 runs
the forecast tool at every page and picks the level of lowest expected cost from its probabilities. The Bayes action
is the oracle's own policy (regret 0 by construction; a check of the replay).

**How certain the reference is.** The oracle usually identifies the source by about minute 4 after the origin, from the
seismograms, because they come from one Earth model and a finite list of scenarios. A real warning centre stays
uncertain for longer. So most of what an agent can lose to the oracle on the seismic desk is lost in the first
minutes; see [Known gaps](#known-gaps).

## Seasons

<!-- seasons -->

rho(R3) on the full season is the headroom gate: at least 0.25, so the forecast rule leaves at least a quarter of
idle's regret for an agent to take. The oracle's calibration check asks, on the first 500 episodes, that events given
probability p happen a share p of the time, within the larger of 0.03 and three standard errors per decile:
{{SBC_STATUS}} Scores on these seasons are not comparable with scores on any other simulated seasons.

### Seismograms

<!-- seismograms -->

{{SEISMOGRAMS_SENTENCE}} The whole dataset is {{DATASET_GB}} GB, of which the seismograms are {{SEISMOGRAM_GB}} GB. They
are in their own files, so everything else can be downloaded without them:

```bash
hf download earakely-scale/TsunamiSimEnv-AgentEnv --repo-type dataset --exclude "seasons/*/seismic/*" --local-dir tsunamisim
```

An episode's `stations.json` lists its stations with positions, channels and delays; `w.npz` (1 sample/s) and `p.npz`
(5 samples/s, vertical) hold integer counts. `scripts/hub_seismic.py` reads them (`read_band`). An episode without its
seismograms can be scored but not played in full.

## What is inside

<!-- inside -->

## Data sources and licences

| Source | What it gives | Licence |
|---|---|---|
| NOAA CO-OPS | water level and tide predictions: real days for the simulated records, real events for the real-event track | public domain (U.S. Government work) |
| IOC Sea Level Station Monitoring Facility (UNESCO-IOC / VLIZ), doi:10.14284/482 | water level at the international gauges, on both tracks | **CC BY-NC 4.0** (non-commercial) |
| NOAA NDBC DART | deep-ocean bottom pressure, on both tracks | public domain (U.S. Government work); stations owned by other agencies (for example the Australian Bureau of Meteorology) are distributed openly by NDBC with no separate licence stated, and each file names its owner |
| Seismic networks IU, II, US, AK, AT, C1, AU, NZ, G and GE | the background noise of the simulated seismograms (73 real days, 144 stations) | per network, below: CC BY 4.0, and CC BY 3.0 NZ for GeoNet |
| USGS ComCat | the real events' solutions; the solution histories the simulated solutions are fitted on | public domain (USGS) |
| NWS NTWC and PTWC products, via the Iowa Environmental Mesonet | the real events' bulletins; PTWC's real products for a reference | public domain (NWS products) |
| USGS Slab2 (Hayes 2018) and USGS Data Series 633 (McCrory et al. 2012) | the fault geometry of the simulated sources | public domain |
| NOAA NCEI ETOPO 2022 | bathymetry for the physics and for the forecast engine | public domain; cite doi:10.25921/fd45-gt74 |
| Published finite-fault models (SRCMOD: Satake et al. 2013, Lorito et al. 2011; USGS data releases; Zenodo) | the physics check on real events (`data/v2/published/`) | per file in `manifest.json`; two SRCMOD files have no explicit licence and are bundled at the maintainer's decision, with the source's terms quoted and a removal note |
| TsunamiSimEnv | the simulated catalogue and solutions, zones, parameters, oracle tables, truth, scores and logs | per file in `manifest.json`: Apache-2.0 for code-like parameters and simulated metadata, CC BY-NC 4.0 where values derive in part from IOC data |

**Seismic networks.** Every seismogram here is a network's recorded background noise with simulated ground motion added
and is not that network's record of any earthquake. For the networks whose owner states no licence, the terms are
the archive's: "When no license has been declared by the owner, the facility distributes the data with a license of
CC-BY-4.0" (EarthScope). Any network's data are withdrawn if it asks.

<!-- networks -->

**Software used to make the data**, run as separate programs and not redistributed here: Mineos (GPL-2.0-or-later) and
QSSP through Pyrocko (GPL-3.0) for the Green's functions, ga-wphase (Geoscience Australia; GPL-2.0-or-later) for the
W-phase tool, and Clawpack/GeoClaw (BSD-3-Clause, with the two small patches in `data/v2/tier2/`) for the nonlinear
check.

Per licence, over every file of this build (shard members counted one by one):

<!-- licences -->

The dataset as a whole is published under **CC BY-NC 4.0** because it contains IOC-derived files. Every other file
keeps its own terms, given per file in `manifest.json` and, for the files inside the season shards, in each season's
`files.jsonl.gz` (`nc: true` marks the non-commercial ones). A file bundled without an explicit licence, or against
its source's terms, is withdrawn on the rights holder's request; its citation, source URL and SHA-256 stay. The code
is Apache-2.0 in the [GitHub repository](https://github.com/earakely-scale/agentenv-tsunamisim-plugin). No agency
named here (NOAA, the NWS, PTWC, NTWC, NDBC, NCEI, CO-OPS, USGS, UNESCO-IOC, VLIZ, any seismic network or
any DART owner) is affiliated with
this work or endorses it.

## Known gaps

<!-- known_gaps -->

## Citation

```bibtex
@misc{tsunamisimenv{{RELEASE_YEAR}},
  title  = {{TsunamiSimEnv}: the {PTWC} tsunami warning desk, on simulated and real events, an {AgentEnv}
            environment},
  author = {{TsunamiSimEnv contributors}},
  year   = {{{RELEASE_YEAR}}},
  url    = {https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv},
  note   = {Code: \url{https://github.com/earakely-scale/agentenv-tsunamisim-plugin}, release 0.3.0 of
            {{RELEASE_DATE}}}
}
```

Please also credit the data sources above, including each seismic network by its DOI, and cite the IOC Sea Level Station Monitoring Facility as
doi:10.14284/482 and ETOPO 2022 as NOAA National Centers for Environmental Information (2022), ETOPO 2022 15
Arc-Second Global Relief Model, doi:10.25921/fd45-gt74.
