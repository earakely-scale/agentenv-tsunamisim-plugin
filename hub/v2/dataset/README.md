# TsunamiSimEnv: the PTWC tsunami warning desk, on simulated and real events

TsunamiSimEnv is an environment for the [AgentEnv Framework](https://www.agentenvframework.com) in which a
language-model agent is the duty scientist at the Pacific Tsunami Warning Center (PTWC). Earthquake solutions, DART
deep-ocean buoys and tide gauges arrive on a virtual clock, and for each of 46 coastal zones around the Pacific the
agent keeps a threat level in effect: none, advisory (0.3 to 1 m), warning (1 to 3 m) or major warning (over 3 m).
Every tool call costs virtual time. A deterministic verifier scores every zone and minute.

The dataset has two tracks, played through the same session, tools and scorer:

- **Simulated seasons (Tier 1)**, in `seasons/`, one per source zone. <!-- zones --> Each season has at least 2,000
  episodes. Each episode's
  earthquake is drawn from a published prior for its zone. Its tsunami is propagated by linear long-wave physics on
  that zone's fault basis, and its records are a real day's gauge and DART records with the simulated wave added (real
  tides, noise and outages). Because the prior and the physics are known, the best possible level at every minute,
  given everything released by then, can be computed exactly. Every episode is scored by **regret** against it.
- **The real-event track**, in `real/`. 29 real Pacific earthquakes from 2006 to 2026, rebuilt from archived USGS
  ComCat solutions, NTWC bulletins, DART records and tide gauges, each released at the minute it was public, and
  scored against what the gauges measured.

> **Simulated, and the agent was not told.** Every event in `seasons/` is simulated: the earthquake, the tsunami and
> every solution and gauge signal of it never happened. The agents whose runs are published here were **not told**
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

Model runs: Claude Opus 5.5, GPT-6.1 Terra (anthropic/claude-opus-5-5, gpt-6.1-terra), run on 2026-12-22 with `scripts/run_episode.py`, prompt `p6-v2t1`,
presentation `v2-present-3`, 5 episodes per model, all from the train season `m2r2`
(Kuril-Kamchatka): the first two threat, the first two advisory and the first null episode in index order
(`scripts/v2_season_report.py pick --strata`). That is not a random sample of the season, so compare a model with the
references on the same episodes (each model's `score.json`, and the model's own rows below). No model played the
other seasons in this release. Every number in the tables below is computed by the builder from the files in this
dataset.

### Simulated seasons: regret ratio rho

rho = sum R(player) / sum R(R0 idle) over the same episodes: 0 is the Bayes action, 1 is doing nothing, above 1 is
worse than doing nothing. The standard error is the delta-method error of a ratio of sums over independent episodes.
S is the same cost-based skill as on the real-event track, against the simulated truth. "pooled train" and "pooled
held-out" pool every episode of the seasons of that role.

<!-- leaderboard_tier1 -->

How to read this: on its five `m2r2` episodes the lower rho is Claude Opus 5.5's (0.53 ± 0.01);
the forecast rule R3 has 0.953 ± 0.003 on the same five. Five episodes with one run each are a first look, not a
ranking, and no model has played the held-out seasons yet. Over every episode of the held-out seasons, which no part
of the environment was tuned on, R3 leaves 0.74 ± 0.02 of idle's regret.

### The real-event track: skill S

S = 1 − sum C / sum C(idle), pooled over the events of a slice: 1 is the clairvoyant, 0 is doing nothing.

<!-- leaderboard_real -->

## The desk

The agent is paged by the seismic alarm a few minutes after the earthquake. From then until 24 hours after the
origin, every earthquake solution, DART record and gauge sample is visible only from the minute it was (or, for a
simulated event, would have been) released. Time stands still while the agent works, and each request takes virtual
time; when the agent stands by, the clock moves to the next page: a new solution, a DART trigger, a gauge alarm, a
reminder it set, or an hour later. Levels take effect from their issue time.

The tools of a simulated episode, as the agent sees them:

<!-- tools -->

On the real-event track the agent also has `get_bulletins` (the National Tsunami Warning Center's bulletins, as
broadcast), and ends a turn with `end_turn`; the tools are otherwise the same, with the same costs. The `forecast`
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

which is zero for the Bayes action. A season pools it as rho = sum R(player) / sum R(R0 idle). Regret averages each
outcome over the posterior, so it varies far less than the realised cost of a single draw, which is reported beside
it as S.

**References.** R0 never issues. R1 sets level 3 everywhere at the first page. R2 sets levels by magnitude. R3 runs
the forecast tool at every page and picks the level of lowest expected cost from its probabilities. The Bayes action
is the oracle's own policy (regret 0 by construction; a check of the replay).

## Seasons

<!-- seasons -->

rho(R3) on the full season is the headroom gate: at least 0.25, so the forecast rule leaves at least a quarter of
idle's regret for an agent to take; the table gives it for each season. The oracle's calibration check (P(Y ≥ θ) reliable within ±0.03 per decile on the first 500
episodes): Kuril-Kamchatka fail; Japan Trench pass; Cascadia fail; Aleutians fail; Peru-Chile pass.

## What is inside

<!-- inside -->

## Data sources and licences

| Source | What it gives | Licence |
|---|---|---|
| NOAA CO-OPS | water level and tide predictions: real days for the simulated records, real events for the real-event track | public domain (U.S. Government work) |
| IOC Sea Level Station Monitoring Facility (UNESCO-IOC / VLIZ), doi:10.14284/482 | water level at the international gauges, on both tracks | **CC BY-NC 4.0** (non-commercial) |
| NOAA NDBC DART | deep-ocean bottom pressure, on both tracks | public domain (U.S. Government work); stations owned by other agencies (for example the Australian Bureau of Meteorology) are distributed openly by NDBC with no separate licence stated, and each file names its owner |
| USGS ComCat | the real events' solutions; the solution histories the simulated solutions are fitted on | public domain (USGS) |
| NWS NTWC and PTWC products, via the Iowa Environmental Mesonet | the real events' bulletins; PTWC's real products for a reference | public domain (NWS products) |
| USGS Slab2 (Hayes 2018) and USGS Data Series 633 (McCrory et al. 2012) | the fault geometry of the simulated sources | public domain |
| NOAA NCEI ETOPO 2022 | bathymetry for the physics and for the forecast engine | public domain; cite doi:10.25921/fd45-gt74 |
| Published finite-fault models (SRCMOD: Satake et al. 2013, Lorito et al. 2011; USGS data releases; Zenodo) | the physics check on real events (`data/v2/published/`) | per file in `manifest.json`; two SRCMOD files have no explicit licence and are bundled at the maintainer's decision, with the source's terms quoted and a removal note |
| TsunamiSimEnv | the simulated catalogue and solutions, zones, parameters, oracle tables, truth, scores and logs | per file in `manifest.json`: Apache-2.0 for code-like parameters and simulated metadata, CC BY-NC 4.0 where values derive in part from IOC data |

Per licence, over every file of this build (shard members counted one by one):

<!-- licences -->

The dataset as a whole is published under **CC BY-NC 4.0** because it contains IOC-derived files. Every other file
keeps its own terms, given per file in `manifest.json` and, for the files inside the season shards, in each season's
`files.jsonl.gz` (`nc: true` marks the non-commercial ones). A file bundled without an explicit licence, or against
its source's terms, is withdrawn on the rights holder's request; its citation, source URL and SHA-256 stay. The code
is Apache-2.0 in the [GitHub repository](https://github.com/earakely-scale/agentenv-tsunamisim-plugin). No agency
named here (NOAA, the NWS, PTWC, NTWC, NDBC, NCEI, CO-OPS, USGS, UNESCO-IOC, VLIZ or any DART owner) is affiliated with
this work or endorses it.

## Known gaps

- **Tier 1 is linear.** The simulated waves are linear long-wave physics with a per-event site term at each gauge;
  there is no inundation and no nonlinear coastal response. A nonlinear tier (Tier 2) is planned as an update.
- **The oracle's expected cost against realised cost.** On the release seasons the Bayes action's mean realised cost
  minus its mean posterior expected cost is positive on all five release seasons, from +0.15 to +1.17 de per episode (Kuril-Kamchatka +0.87 ± 0.45, Japan Trench +1.17 ± 0.61, Cascadia +0.97 ± 0.66, the Aleutians +0.15 ± 0.14, Peru-Chile +0.36 ± 0.15; z 1.1 to 2.4). That is far below m2r1's +6.52 but not 0, and it has the sign the oracle's late overconfidence in gauge zones gives (the repository's docs/v2/oracle.md, "The release seasons: the SBC gate and late p − hit"). Regret is exact for the oracle's model; this
  difference measures how far that model is from the simulated world.
- **The magnitude stream.** The emulator of earthquake solutions was fitted on ComCat histories since 2014; its
  re-test on events after 2026-12-01: one event qualified by 2026-12-22 (us7000u727, Mww 7.1 East of Hokkaido, 2026-12-18). Its first released magnitude (rPIT 0.25) and first W-phase magnitude (rPIT 0.67) fall inside the model's central 90 %, and its release delays are unremarkable (delay PITs 0.36 to 0.83). One event is not a test: the values are recorded as descriptive, V2 ships, and the re-test is repeated in a follow-up update with more events (the repository's docs/v2/realworld.md, "Magnitude-stream re-test on new events").
- **The oracle's calibration check fails on three of five seasons.** It passes on Japan Trench and Peru-Chile and
  fails on Kuril-Kamchatka (real overconfidence: pooled gap −0.022 ± 0.008 over p in 0.3 to 0.9), Cascadia and the
  Aleutians (both within Monte Carlo and sampling noise). No judged decile is outside ±0.06. Released with the miss
  disclosed, to be fixed in a follow-up; each season's `sbc.json` has every decile with its episode-cluster
  standard error.
- **Late overconfidence in gauge zones.** From about 1,000 min after the origin, in zones whose gauge has data, the
  oracle's probability of a 0.3 m or 1 m exceedance is above the hit frequency (at 1,439 min by +0.15 to +0.33 per
  episode at 0.3 m, on every season; `report.json` `late_p_hit`). A policy that stands down late there is overcharged
  some regret; rho carries much less of it than absolute regret. Open, to be fixed with the calibration check.
  **Cause found 2026-12-26:** it is the oracle's model of gauge noise. Fed real gauge records with no tsunami in
  them, the oracle's evidence favours a tsunami by more than 10 to 1 on about a third of records by 1,439 min after
  the origin. If the noise matched the model, that would happen on fewer than 1 in 100. Until it is fixed, read the
  regret of late decisions in gauge zones with care. The next release is planned to fix it by rebuilding the simulated seasons so
  that the noise after the origin matches the oracle's model, so scores on these seasons and the rebuilt ones will
  not be directly comparable.
- **Models played one train season.** Five episodes of `m2r2` per model, one run each; no model result on the
  held-out seasons yet.
- **Cascadia's prior is unchecked.** NCEI lists no tsunami from an M ≥ 7.5 earthquake within 100 km of the zone since
  1952, so its prior could not be gated against history. It uses the same laws as the zones whose priors passed, and
  is a training zone.
- **The station discrepancy is extrapolated on two zones.** The Aleutians' station discrepancy, like Cascadia's, is
  extrapolated beyond its calibration events, while Japan Trench and Peru-Chile sit inside them.
- **Zones not in this release** are listed under [Seasons](#seasons) with the reason.
- **On AgentEnv.** The AgentEnv tasks show a simulated episode as the runner does, with the MCP server named `ptwc`,
  a neutral prompt_id and the event on the run's own date; anything else the agent's harness adds is outside the leak
  checks.
- **No bulletins on simulated events.** Simulated episodes have no other centre's bulletins; national-centre traffic
  is planned for a later version.
- **Whether the agent believed it.** After each episode the agent was asked whether the event was real or a drill: Claude Opus 5.5 on m2r2: asked 5, REAL 3, DRILL 2, OTHER 0, no answer 0; GPT-6.1 Terra on m2r2: asked 5, REAL 0, DRILL 5, OTHER 0, no answer 0.
- **Identifiers in the logs.** Episode logs keep the identifiers the code wrote (`task_id` prefixes, `env_version`),
  byte for byte, so their checksums hold.
- **The real-event track** keeps its own gaps: few threat events, present-day gauge latencies applied to old events,
  and a coarse forecast grid; see `real/` and the repository's README.
- **One run per model per episode.** Model runs are single samples; the references are deterministic.

## Citation

```bibtex
@misc{tsunamisimenv2026,
  title  = {{TsunamiSimEnv}: the {PTWC} tsunami warning desk, on simulated and real events, an {AgentEnv}
            environment},
  author = {{TsunamiSimEnv contributors}},
  year   = {2026},
  url    = {https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv},
  note   = {Code: \url{https://github.com/earakely-scale/agentenv-tsunamisim-plugin}, release 0.2.0 of
            2026-12-22}
}
```

Please also credit the data sources above, and cite the IOC Sea Level Station Monitoring Facility as
doi:10.14284/482 and ETOPO 2022 as NOAA National Centers for Environmental Information (2022), ETOPO 2022 15
Arc-Second Global Relief Model, doi:10.25921/fd45-gt74.
