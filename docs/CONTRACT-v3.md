# TsunamiSimEnv contract, release 0.3.0

This file states what release 0.3.0 changes in [`CONTRACT-v2.md`](CONTRACT-v2.md). Everything not named here is as that
file says: the ground rules, the episode, the clock, the cost, the regret, the logs. The real-event track is unchanged
and follows [`CONTRACT-v1.md`](CONTRACT-v1.md). Where a file and the code disagree, one of them has a bug.

## 1. Seasons (replaces section 2's list)

| Season | Zone | Role |
|---|---|---|
| `m2r3` | Kuril-Kamchatka | train |
| `m3jt2` | Japan Trench | train |
| `m3ca2` | Cascadia | train |
| `m3al2` | Aleutians | held out |
| `m3pc2` | Peru-Chile | held out |

The seasons have fresh seeds. No episode of an earlier season is reused, and scores on earlier seasons are not
comparable. {{ZONES_DEFERRED}} Generator `{{GENERATOR_VERSION}}`, oracle `{{ORACLE_VERSION}}`, seismic term
`{{SEISMIC_VERSION}}`.

**Gauge noise after the origin.** Up to the origin a gauge record is the real day's. From the origin on, the noise is
drawn from the oracle's own Gaussian model of that gauge. It has no spikes, jumps or drifts. The generator and the
oracle use the same model, so the oracle's posterior is exact for it.

## 2. The seismic desk (new; simulated events only)

- **Records.** Up to 144 fixed stations, one vertical long-period channel at 1 sample/s (the W band) and
  one vertical channel at 5 samples/s (the P band). Before the origin a record is the station's real background noise
  on the block's noise day (73 days in all). After it, the noise is a Gaussian model fitted to the hour before, and
  the earthquake's ground motion is added, with an amplitude and a timing error per station and one shared by the
  whole event. On the W band only the signal below 10 mHz is simulated. Outages are the real day's.
- **Release.** A sample is released at its time plus the station's delay, in time order. Nothing the agent sees may
  depend on a sample not yet released. This holds for picks, magnitudes and inversions too.
- **Tools.** Predicted arrivals, P picks, Mwp and a W-phase inversion. Their names, costs and texts are in the
  prompt version `{{PROMPT_VERSION}}` and the presentation version `{{PRESENT_VERSION}}`.
- **Oracle.** The seismic term is the exact log density of every released sample under each catalogue row, added to
  the terms of the solutions, DARTs and gauges. The seasons are labelled once, with the term in.
- **Real-event track.** No seismic desk.

## 3. Oracle calibration (replaces the calibration check in section 7)

On the first 500 episodes of a season, each judged probability decile must match the hit frequency within the larger
of 0.03 and three standard errors, counted by episode. The rule was fixed on 2026-12-26, before the final runs. A correct
oracle fails it about 3.5 % of the time. A miss is recorded in [`v3/known-gaps.md`](v3/known-gaps.md) whatever is
decided about the release.

## 4. What the agent sees (adds to section 4)

The rule that nothing shown to the agent says or hints that an event is simulated, scored or an exercise covers the
seismic tools' names, descriptions, errors and results. In particular the tools do not say how a record was made, why
a band has no signal, or that a list of scenarios exists.

## 5. Published files (adds to section 9)

An episode's seismograms are in `seismic/` in its event folder: `stations.json`, `w.npz`, `p.npz`, format
`tsunamisim-seismic/2` ([`hub.md`](hub.md), "Seismograms"). {{SEISMOGRAMS_SENTENCE}} The
private draws (seeds, the true row, the station and event errors) are never published.

## 6. The main score (simulated seasons; adds to section 7)

- **Per task**, computed once it ends, scoring version `v3-score-1`:

      score = clip(1 − R / max(R_idle, 1), 0, 1)

  R is the task's regret (section 7), in deaths-equivalent: the agent's levels against the task's final label. R_idle
  is the regret of doing nothing (level 0 in every zone). Both are summed over the scored minutes: a label with the
  seismic desk starts at minute 2 and a session at minute 3, so minute 2 is left out of both. The oracle's Bayes
  action scores 1. Doing nothing scores 0 when R_idle ≥ 1 and 1 − R_idle below that: the floor of 1 de keeps a quiet
  task from turning a small regret into a large loss. A policy worse than doing nothing scores 0. Neither the labels
  nor the oracle change.
- **The headline** is the mean score over the main set, every task weighing the same. It is the reward of an
  AgentEnv task on a simulated season. R, ρ, the realised cost C and the score before the clip stay beside it.
  The real-event track is scored as before.
- **The main set** holds the tasks where doing nothing loses at least 3 de, that is R_idle ≥ 3 (selection
  `v3-tasksel-2`). Tasks with R_idle from 0.7 to 3 are in neither set: there, a second label of the same task can
  move a score by about 0.1.
- **Quiet tasks** are drawn at random from the tasks with R_idle < 0.7, where doing nothing scores more than 0.3,
  with a fixed, recorded seed. Each season gives one for every 19 of its tasks with R_idle ≥ 0.7. A season with too
  few gives what it has, and the shortfall is reported. On the release seasons that is 189 quiet tasks, 6.8 % of the
  final 2,766. Quiet tasks are in the training mix and are scored in their own row, never in the headline. Only the
  hidden files and the scoring files say which tasks are quiet. Nothing the agent sees carries the flag or says that
  tasks were selected.
- **How it came about.** The first selection (`v3-tasksel-1`, kept unchanged) put every task with R_idle ≥ 0.7 in
  the main set and drew the quiet tasks as 5 % of its count. The cutoff at 3 was added on 2027-01-02, after the
  labels' noise was measured and before any model played a task; the quiet tasks were left as drawn
  ([`v3/model-runs.md`](v3/model-runs.md)).
- **What the selection reads:** each task's R_idle from the final joined labels, and nothing else (no model result,
  no outcome). The calibration checks of section 3 run before the selection, on the episodes they name,
  whatever their idle regret.
- **Reading it.** The choice of tasks uses the whole day's label, so it has hindsight. On average the tasks kept
  turned out more dangerous than the oracle expected in the first minutes, and the dropped tasks quieter. Every task's score is
  still highest for the oracle's own action, whichever tasks are kept. What leans is the oracle's calibration and
  the realised costs measured on the main set alone. The clip at 0 hides how much worse than doing nothing a policy
  was: R and the score before the clip show it. The main set's size differs by zone
  ([`v3/known-gaps.md`](v3/known-gaps.md)).

## 7. Not in this version

A model of how people respond, traffic, a near-field desk, inundation and flow depth, dispersion, noise with spikes
after the origin, and station errors shared between neighbours.
