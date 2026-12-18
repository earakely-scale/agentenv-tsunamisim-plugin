# TsunamiSimEnv

**An agent works the Pacific Tsunami Warning Center (PTWC) desk during a real tsunami, replayed on its real
timeline, and is scored zone by zone and minute by minute against what real tide gauges measured.**

> **EXERCISE. Not for operational use.** TsunamiSimEnv is a research simulation for evaluating and training AI
> agents. It is not a warning service, its forecasts and products must never be used to make safety decisions, and
> every product an agent issues in it is stamped EXERCISE. It is not affiliated with or endorsed by NOAA (including
> the NWS, PTWC, NTWC, NDBC and CO-OPS), UNESCO-IOC, USGS or any other agency whose data it uses. For real tsunami
> information go to [tsunami.gov](https://www.tsunami.gov) or your national warning centre.

- **A real event on its real clock.** Each task is one historical earthquake. USGS ComCat solutions, the National
  Tsunami Warning Center's bulletins, DART deep-ocean pressure buoys and tide gauges arrive at the times they really
  became available, on a virtual clock that is frozen while the agent works.
- **The duty scientist's decision.** The agent keeps a threat level in effect for each of <!-- n_zones --> coastal
  zones: 0 none, 1 advisory (0.3-1 m), 2 warning (1-3 m), 3 major warning (> 3 m).
- **Scored against the gauges.** A deterministic verifier charges missed threats (people not yet warned when the
  wave arrived) and needless warning time, per zone and minute, using the de-tided water level each zone's tide gauge
  recorded. Costs are in deaths-equivalent, from each zone's measured cost of a needless warning hour and of a missed
  threat (decision D2, adopted; outside review is welcome). Skill S = 1 - C / C(idle), pooled over events.
- **Against PTWC itself.** Reference R5 replays PTWC's real products for the event through the same scorer, as if every country carried them out (outside the United States PTWC's messages are advice, so this overstates PTWC's cost there).

## Leaderboard

<!-- leaderboard -->

## The task

The agent is paged 3 minutes after the earthquake's origin with only the origin time; it is told nothing else about
the event. From then on it works in turns. During a turn it calls tools; each call costs virtual time (below), and
the levels it sets with `issue_product` stay in effect until it changes them. The episode always runs to origin +
24 h, whatever happens, so its length reveals nothing about the event.

- **Wake-ups.** A turn ends with `end_turn`; the clock then jumps to the next wake-up: a new earthquake solution, a
  new bulletin, a DART buoy entering event mode (announced when its first event-mode sample is released, 3 min after
  the trigger), the first time a tide gauge's agent-visible residual reaches 0.1 m from 30 min before its expected
  arrival (ETAs from the first released solution, never from the final epicentre), the agent's reminder
  (`set_reminder`, 5 to 240 min), or 60 min after the previous wake-up. The agent wakes at the first of these, but
  never sooner than 10 min after its last wake-up, and a later release never moves a wake-up. Each wake-up message
  lists what was released since the last one and the tool calls used so far.
- **Caps.** At most 120 turns per episode, at most 40 tool calls per turn, and a budget of 1000 tool calls per
  episode. Past the budget only `issue_product` still runs (so the agent can always change its levels) and the
  episode ends only at a hard stop of 5000 calls, which the turn caps keep out of reach. Runs made before 2026-12-17
  had a hard cap of 400 tool calls instead.
- **No internet.** The agent's only tools are the twelve below: no web search, fetch, shell or files.
- **What the agent sees.** Only what was public at the current virtual time: ComCat versions by their release time
  (PTWC's own ComCat contributions withheld), bulletins by issue time, gauge and DART samples after their transmission
  latency, and the tide prediction for each gauge (CO-OPS's official prediction, or a harmonic fit on pre-event data
  only). For 2010-2012 events, whose ComCat versions were all re-released years later, the earthquake solutions are
  the parameters NTWC's bulletins broadcast at the time (source `at-bulletin`).
- **The forecast engine.** `forecast` gives, per zone, the travel time from the latest hypocentre and a lognormal
  amplitude forecast on the most reliable magnitude released so far (W-phase and moment magnitudes first, then Mi and
  Mwp, then the rest; the latest of the best kind), from a scaling-law source, geometric spreading with
  directivity, Green's law and per-zone site factors, optionally rescaled by visible DART data. It is a guide, not
  the truth.

**Tools.** Times are virtual; the clock is frozen otherwise.

<!-- tools -->

## Scoring

Per observed zone z and minute t (from the page to the horizon), threshold k with θ = (0.3, 1, 3) m, and the level
l<sub>z</sub>(t) in effect, in deaths-equivalent (de):

c<sub>z</sub>(t) = Σ<sub>k</sub> [ M<sub>zk</sub> m<sub>zk</sub>(t) 1(Y<sub>zk</sub> ≥ θ<sub>k</sub>) 1(l<sub>z</sub>(t) < k) + (A<sub>zk</sub> / 60) 1(not ok<sub>zk</sub>(t)) 1(l<sub>z</sub>(t) ≥ k) ]

- **Costs (decision D2, adopted 2026-12-17).** M<sub>zk</sub> (`M_de`) is the de of a full miss of threshold k at
  zone z and A<sub>zk</sub> (`A_de_per_hour`) the de of one needless hour at level ≥ k, on top of level k - 1; both are
  in the tasks' and the data's `zones.json`. One de is one statistical death, with injuries, lost time and disruption
  converted at one value of a statistical life (US DOT, $14.2M, 2025). They scale with the people exposed: beach and
  harbour users for the advisory (E1), people in the standard evacuation zone (E2) and in the maximum-class zone (E3).
  Medians over the zones with exposure: M 0.010, 1.8 and 50 de; A 0.0031, 0.098 and 0.14 de per hour (zones differ
  by orders of magnitude). NZ-KERMADEC has no exposure, so any level there costs nothing. The score is pure expected
  de, with no precaution multiplier.

- **Hazard measures (decision D1).** Y<sub>z1</sub> = H2, half the largest crest-to-trough swing of the de-tided
  gauge record, for the 0.3 m advisory; Y<sub>z2</sub> = Y<sub>z3</sub> = Z, the highest crest above the predicted
  tide, for the 1 m and 3 m warnings.
- **Misses.** The miss density is normalised so that a zone never warned pays exactly M<sub>zk</sub>. Before the
  first arrival T<sub>z</sub> (first |residual| ≥ 0.1 m), m<sub>zk</sub>(t) is β times the time-to-safety density, β
  = 0.5: a warning in place L minutes ahead avoids β F(L) of the full miss, with F(15) = 0.393, F(30) = 0.754,
  F(60) = 1 (piecewise linear; Miyagi 2025 departure shares). The other 1 - β is spread evenly over the
  N<sub>post</sub>(z, k) scored minutes from T<sub>z</sub> to T<sub>end</sub> (the last exceedance plus 60 min): each
  unwarned one costs (1 - β) / N<sub>post</sub>.
- **False alarms.** ok<sub>zk</sub>(t) = 1(Y<sub>zk</sub> ≥ θ<sub>k</sub> and t ≤ T<sub>end</sub>(z, k)): a level
  whose threshold the zone never reached, or kept after T<sub>end</sub>, costs A<sub>zk</sub> per hour.
- **Totals.** C = Σ<sub>z,t</sub> c<sub>z</sub>(t), split into miss and false-alarm cost; also false-alarm
  zone-hours. Skill S = 1 - Σ C / Σ C(idle) pooled over a set of events; S = 1 is
  perfect, S = 0 is no better than doing nothing, and S < 0 is worse. Events are stratified as threat (some observed
  zone reached Z ≥ 1 m), advisory (max H2 0.3-1 m) or null (all below 0.3 m); a null event has C(idle) = 0, so it adds
  only false-alarm cost to a pool. Because one large event can dominate a pool, the leaderboard also gives
  "Mean S, non-null": the mean per-event S over events with C(idle) > 0, each clipped at -1.
- **Weights (decision D2).** Adopted on 2026-12-17 from measured costs; the derivation, its sources and what is
  assumed are in the repository's `docs/weights-d2.md` (outside review is welcome). The table below shows how far the
  ranking moves with the least certain choices.
- **Reward on AgentEnv.** The verifier's reward is anchored at idle and lies in [0, 1]: 0.5 + 0.5 S<sub>event</sub>
  when C ≤ C(idle), 0.5 (1 - (C - C(idle)) / C<sub>max</sub>) when C > C(idle), and 1 - C / C<sub>max</sub> on a
  null event, with C<sub>max</sub> the cost of level 3 everywhere for the whole episode. The leaderboard reports S.
- **Truth.** Per zone, from its gauge: the residual is raw minus the tide (CO-OPS's prediction, or a robust harmonic
  fit on the whole downloaded window), despiked and de-meaned; H2, Z, T<sub>z</sub> and T<sub>end</sub> come from the
  window ETA - 30 min to + 12 h, with engine ETAs from the final epicentre. A zone is observed if its gauge has ≥ 90%
  of samples in the first 6 h of that window (missing runs up to 6 min count as covered); a gauge lost after reading
  the wave is censored and scores only the thresholds it established, and nothing from an hour after the loss. A
  reading of 0.3 m or more is rejected when the same processing finds half of it in a no-tsunami window before the
  earthquake (origin - 13 h to origin - 1 h). Unobserved zones are not scored.

**Weight sensitivity.**

<!-- sensitivity -->

## References

All run through the same session, tools and scorer:

| Tag | Policy |
|---|---|
| R0 | Idle: never issues anything (C = C(idle), S = 0). |
| R1 | Always-max: level 3 everywhere at the first wake-up, never cancels. |
| R2 | Magnitude rule (doctrine): at each new magnitude, Mw < 7.6 none; 7.6-7.8 advisory within 3 h of travel time; 7.9-8.5 warning within 3 h, advisory beyond; ≥ 8.6 major within 3 h, warning beyond; each zone cancelled at ETA + 3 h. |
| R3 | Forecast rule (SIFT-lite): `forecast(use_dart=true)` at every wake-up; each zone gets the level that minimises the scorer's expected cost for the minute it takes effect (threshold k covered when P(Y ≥ θ<sub>k</sub>) ≥ A<sub>zk</sub> / (A<sub>zk</sub> + 60 M<sub>zk</sub> m(t)), with m(t) the miss density at the forecast's ETA), waking just before that level next changes; cancelled 3 h after its ETA unless a gauge there still shows ≥ 0.3 m in the last hour. |
| R5 | PTWC's real products for the event (from the NWS archive), mapped to the zones and scored by the same code as if every country carried them out. Outside the United States PTWC's messages are advice and the national centre decides, so this charges PTWC for decisions it does not make (decision of 2026-12-18; V2 is to model the national centres). |
| clairvoyant | Knows the truth: the per-minute cheapest level (C = 0 by construction; checks the scorer). |

## Training data and recall

<!-- contamination -->

## Events

<!-- events -->

## What's inside

<!-- inside -->

## Data sources and licences

<!-- sources -->

## Known gaps

<!-- gaps -->

## Citation

```bibtex
@misc{tsunamisimenv2026,
  title  = {{TsunamiSimEnv}: work the Pacific Tsunami Warning Center desk on real
            events, replayed on their real clock, an {AgentEnv} environment},
  author = {{TsunamiSimEnv contributors}},
  year   = {2026},
  url    = {https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv},
  note   = {Code: \url{https://github.com/earakely-scale/agentenv-tsunamisim-plugin}}
}
```

Please also credit the data sources above, and cite the IOC Sea Level Station Monitoring Facility as
doi:10.14284/482 and ETOPO 2022 as NOAA National Centers for Environmental Information (2022), ETOPO 2022 15
Arc-Second Global Relief Model, doi:10.25921/fd45-gt74.
