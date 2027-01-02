# Known gaps

What this release does not do, does wrongly, or was tested on and failed. The dataset card carries this text as it is
here. Every check that failed stays on this list, with what was changed after it.

### The simulated world

- **No dispersion, and linear waves for scoring.** The scored waves are linear long-wave physics with a site term at
  each gauge. Dispersion is left out at every tier; in the one partial run measured with a dispersive solver it lowered
  the peaks to 0.91 of ours at DARTs and 0.975 at tide gauges. There is no inundation and no flow depth on land.
- **Nonlinear waves are not part of this release.** Every episode, reference label and score uses the linear wave
  model. We tested whether the reference forecaster still works when the waves come from a nonlinear model (GeoClaw),
  on 275 earthquakes, 55 in each of the five zones. It did not pass.
  - Nine policies ranked much the same with both wave models (Kendall tau-b 0.889; the bar was 0.7).
  - The forecaster's probabilities were too high with nonlinear waves. When it gave 30 to 90 %, the event happened
    about 25 points less often (pooled gap −0.25, se 0.02). It failed the calibration check pooled and in every zone.
  - Its late forecasts at 0.3 m were too high: +0.36 (se 0.06) pooled, and above the limit of +0.25 in three of five
    zones.
  - On the same earthquakes with linear waves it was close to calibrated, missing one of ten pooled deciles narrowly.

  The scores hold only within the linear wave model. They don't tell you how a policy would score if coastal waves
  behaved nonlinearly. The miss appears once wave data arrive: the forecaster then settles too confidently on an
  earthquake that is often too large. The exact cause is not yet known.
- **Gauge noise after the earthquake is smooth.** Before the origin a gauge record is a real day's record. After it,
  the noise is drawn from the oracle's own Gaussian model, 1.0 to 1.35 times as strong as real noise in the tsunami
  band, and it has none of the spikes, jumps and drifts of real gauges. This is what makes the reference exact: when
  real records were used after the origin, the oracle took ordinary noise for a tsunami on about a third of gauges by
  the end of the day. A model that would be fooled by a spiky gauge is not tested on that here; the real-event track
  has real records throughout.
- **Seismic noise covers 73 real days** (2016 to 2025), one per block of real gauge and DART days, up to four days
  from the block's own day. After the origin the noise continues as a Gaussian model fitted to that hour, without the
  transients of the real record. Seasons and episodes that share a block share its background.
- **Station errors are not shared by neighbours.** Each station has its own amplitude and timing error, plus one
  shared by the whole earthquake. On real earthquakes, stations within about 10 to 20 degrees of each other err alike.
  A regional error was designed and left out of this release: measured on the reference, it did not change how fast
  the reference settles on the earthquake. What is lost is realism: nearby stations here do not agree with each other
  as they would on the real Earth.
- **One Earth model.** The seismograms come from a one-dimensional Earth. Above about 0.2 Hz the P waveforms match
  real records poorly, and on the long-period channels only the signal below 10 mHz is
  simulated.
- **Cascadia's prior is unchecked** (no tsunami from an earthquake of M 7.5 or more within 100 km since 1952). The
  station discrepancy of Cascadia and the Aleutians is extrapolated beyond its calibration events.
- **Tonga-Kermadec is not in this release**: its prior failed its gate (73.5 % of observations in band, 90 % needed).
- **The magnitude stream** was re-tested on one new earthquake only (us7000u727, 2026-12-18). It behaved as expected,
  which is not a test.
- **No bulletins** from other centres on simulated events.
- **Some DART buoys enter event mode before any wave could reach them.**
  - **Cause.** A buoy's seismic trigger time is its distance divided by a speed drawn from a two-part log-normal
    mixture, fitted on 160 seismic triggers in real DART records. The mixture's wide part (weight 0.23, log spread
    0.50) allows speeds above the P wave's, and nothing stops a trigger from coming first.
  - **How we count it.** A trigger is early when its detection comes before the earliest iasp91 P wave from the true
    hypocentre could reach the buoy. The detection is the trigger time plus 30 s, because the 15-s burst starts two
    samples before the detecting one.
  - **How often.** 0.5 to 0.7 % of triggers are early, usually by about half a minute and at most by 9 minutes.

    | Zone | Episodes with an early trigger (of 2,000) | Kept tasks affected |
    |---|---|---|
    | Kuril–Kamchatka | 119 (6.0 %) | 59 of 587 |
    | Japan Trench | 110 (5.5 %) | 64 of 856 |
    | Cascadia | 110 (5.5 %) | 20 of 227 |
    | Aleutians | 147 (7.4 %) | 43 of 259 |
    | Peru–Chile | 42 (2.1 %) | 18 of 837 |
    | All | | 204 of 2,766 |
  - **Effect.** The reference uses the same timing density, so the labels stay exact and the main set does not change.
    The held-out eval set leaves these tasks out.

### The seismic desk

- **It is more decisive than a real desk.** The reference compares the seismograms with a finite list of scenarios
  made with the same Earth model, so it usually knows which earthquake this is by about minute 4: on 500
  Kuril-Kamchatka episodes, by minute 2 in about one in ten, by minute 3 in about four in five, and by minute 4 in
  all. After that its warning decisions are settled. Real duty scientists stay uncertain for much longer, partly
  because the real Earth differs from any model. Read the regret of the first few minutes as the interesting part, and
  do not read the oracle as what a real centre could do. Decisiveness on the other four zones: {{DECISIVE_OTHER_ZONES}}
- **Stations near and far from the earthquake have no data.** Seismograms are simulated only between about 5 and
  90 degrees from the rupture. A station closer or farther shows as having no data, exactly like a station with a
  real outage. Of about 136 stations with a channel on the day, on average the long-period band has, per episode:

  | Zone | Simulated | No data, nearer than about 5° | No data, beyond about 90° |
  |---|---|---|---|
  | Kuril-Kamchatka | 81 | 3 | 53 |
  | Japan Trench | 88 | 3 | 45 |
  | Peru-Chile | 33 | 8 | 96 |
  | Aleutians | 68 | 7 | 62 |
  | Cascadia | 75 | 3 | 58 |

  The short-period band is much the same. Which stations are dark depends on where the earthquake is, so the station
  list hints at the source zone before any wave arrives. The first P wave from a simulated station reaches the agent
  within 3 minutes of the origin in 100 % of Cascadia episodes, 98 % of Japan Trench, 76 % of Kuril-Kamchatka, 63 %
  of Aleutians and 35 % of Peru-Chile episodes, and within 6 minutes in all of them. So the hint is worth at most 3
  minutes, and it gives the zone only, not the size. Simulating the nearest and the farthest stations is later work.
- **Some simulated ruptures last longer than real ones.** Rupture speeds are drawn from about 1.7 to 2.8 km/s (1.1 to
  1.7 km/s where the fault is shallower than 15 km), with a mean of 2.26 km/s (Ye, Lay, Kanamori & Rivera 2016, JGR
  Solid Earth 121, 826-844, doi:10.1002/2015JB012426). Against the centroid times that paper's scaling gives for each
  earthquake's size: across the seasons' 10,000 earthquakes, the median centroid time is 1.08 times the scaling's.
  One in 15 (6.7 %) takes more than twice as long, and so do 10.8 % of those of Mw 8.5 or more; 0.6 % take more
  than three times as long.
- **Official magnitudes do not react to slow ruptures.** The official magnitude updates depend on the true magnitude
  and their own noise, not on how fast or how long the rupture is. On the real Earth, early magnitudes of slow, long
  ruptures (the "tsunami earthquakes") can read well below the final one. That warning sign is missing here.
- **Mwp may read high.** With PTWC's correction it reads 0.2 to 0.3 above the true magnitude on simulated point
  sources, where the correction (fitted to real earthquakes) does not apply as it should. {{MWP_CHECK}}
- **The desk's own W-phase reads low, more for shallow sources.** At 60 minutes the agent's W-phase tool gives an Mww
  about 0.12 below the official value (median of 200 simulated episodes; 95 % interval 0.10 to 0.16 below). Its
  first solution, about 17 minutes after the origin, reads about 0.13 below the true magnitude. The official value is
  unbiased here (0.01 below the true one). The gap grows as the source gets shallower:

  | Centroid depth | Episodes | Tool − official Mww at 60 min (median) |
  |---|---|---|
  | 0–15 km | 20 | −0.28 |
  | 15–20 km | 44 | −0.20 |
  | 20–25 km | 29 | −0.17 |
  | 25–30 km | 43 | −0.10 |
  | 30–40 km | 43 | −0.10 |
  | 40–80 km | 21 | +0.02 |

  About 70 % of it is the W-phase method's own trade-off between dip and moment on shallow, gently dipping ruptures:
  the inversion finds a fault plane about 11° too steep, and so a smaller moment. With the dip held at the true one,
  about 0.04 is left. That is the size of the tool's error on simulated point sources, and it comes from the two
  Earth models: the seismograms are made on ak135-f and the tool inverts them on PREM. A real desk's Earth model
  differs from the real Earth too, so the tool was left as it is. Larger earthquakes read closer: Mw 7.5 to 8.0
  −0.15 (139 episodes), 8.0 to 8.5 −0.08 (42), 8.5 and above +0.02 (19). The tool inverts only the stations whose
  whole W-phase window has arrived, and says when it is too early for a solution.

### The main score

- **The tasks were chosen with hindsight.** A task is in the main set when doing nothing would lose at least 3 de on
  it, judged by its final label. The label uses, at each minute, only what was released by then, but the choice looks
  at the whole day. So on average the tasks kept turned out more dangerous than the reference expected in the first
  minutes, and the tasks left out turned out quieter. Every task's score is still highest for the reference's own
  action, whichever tasks are kept, so no policy can beat it. What leans is anything measured on the main set alone:
  the reference's calibration there, and the realised costs. The calibration checks ran before the choice, on the
  episodes they name, whatever their idle regret; those are the checks that count.
  - On the main set alone, what happened runs above the reference's probabilities, as choosing on the outcome makes
    it: idle regret is high where the tsunami turned out large.
  - In minutes 2 and 3 a decile's observed frequency is up to 0.23 above its mean probability. From minute 4 on, no
    decile is off by more than 0.017 over all zones, but in Peru–Chile one decile is off by 0.032 (standard error
    0.007), more than the check would allow one zone. The main set's calibration does not pass that check.
- **The score stops at 0.** A policy worse than doing nothing scores 0, however much worse. The files keep its regret
  and its score before the cut.
- **Uneven counts by zone.** Of 2,000 labelled tasks per zone, the main set keeps 545 in Kuril–Kamchatka, 800 in the
  Japan Trench, 211 in Cascadia, 241 in the Aleutians and 780 in Peru–Chile: 2,577 in all. The Aleutians and
  Peru–Chile are the held-out zones. The quiet tasks number 42, 56, 16, 18 and 57 (189 in all), and no zone is short
  of its quota. Cascadia is the thinnest training zone, with 211 main tasks (14 % of the training set's 1,556) and
  16 quiet ones.
- **The main set is almost all large tsunamis.** Of the 2,577 main tasks, 2,463 (96 %) reach 1 m at some observed
  zone. 114 peak between 0.3 and 1 m: 72 in the Japan Trench, 24 in Peru–Chile, 16 in Cascadia, and 1 each in
  Kuril–Kamchatka and the Aleutians. None stays under 0.3 m everywhere.
  - So the headline barely tests judgement on advisory-level waves (in the held-out Aleutian tasks, not at all), and
    it never tests a warning that turns out needless.
  - An agent trained on main tasks alone could learn that a threat is nearly certain. False alarms have to be
    judged on the quiet tasks, and training should mix them in. Of the 189 quiet tasks, 100 peak between 0.3 and
    1 m and 74 stay under 0.3 m everywhere.
  - 204 of the 2,766 tasks (main and quiet) have a DART buoy that enters event mode before any wave could reach it
    (the simulated world, above).
- **A baseline without judgement scores up to 0.20.** It warns (level 3) from minute 4 in every zone the tsunami
  reaches within 3 hours and nowhere else, never cancelling, with the arrival times taken from the truth. An agent
  would have to estimate those times, so it would do a little worse this way. Mean scores on the main set:

  | Zone | Main tasks | R0 | R1 | R2 | R3 | Near zones, level 3 |
  |---|---:|---:|---:|---:|---:|---:|
  | Kuril–Kamchatka | 545 | 0 | 0.048 | 0.019 | 0.033 | 0.091 |
  | Japan Trench | 800 | 0 | 0.063 | 0.029 | 0.051 | 0.041 |
  | Cascadia | 211 | 0 | 0.066 | 0.002 | 0.096 | 0 |
  | Aleutians | 241 | 0 | 0.068 | 0.008 | 0.060 | 0.021 |
  | Peru–Chile | 780 | 0 | 0.031 | 0.022 | 0.140 | 0.196 |
  | All | 2,577 | 0 | 0.051 | 0.021 | 0.079 | 0.093 |

  - In Cascadia no forecast zone is reached within 3 hours, so it warns nowhere and scores as doing nothing.
  - Few of its scores are high: 1 % of Peru–Chile's main tasks score above 0.8. Its mean comes from many partial
    scores.
  - On the quiet tasks it scores 0 in Kuril–Kamchatka, the Japan Trench and Peru–Chile, the zones where it warns:
    there a warning costs more than doing nothing. In Cascadia and the Aleutians, where it warns in few zones or
    none, it scores 0.93 and 0.80, close to doing nothing.
  - So a model's score on simulated tasks is shown next to it on the same tasks (the results table). A score near
    it, about 0.15 to 0.2 in Peru–Chile, is not skill.
- **Quiet days are few.** The quiet tasks are 6.8 % of the tasks (189 of 2,766) and are scored on their own, never
  in the headline.
- **Label noise.** Each task's label comes from the reference's sampling, and a label made with a new seed gives
  slightly different tables. On 28 held-out main tasks with a second label (a new seed and 4 times the draws), one
  label's score had a standard deviation of 0.11 to 0.14 where R_idle is 0.7 to 2, and 0.013 to 0.024 from 3 up.
  That is why the main set starts at 3.
  - The evidence between 2 and 10 is thin: 6 tasks.
  - Above 3 some noise is left. One label's Bayes action scored 0.94 to 1.00 under the other label (0.96 to 0.99 on
    average by band), and the largest difference in a policy's score was 0.12.
  - The training tasks, and the held-out tasks outside the eval set, carry one label each. The eval set's 31
    simulated tasks carry the mean of 8 labels, each made with its own seed and its own top-up draws.
  - On those 31 tasks two means of 4 labels agreed closely. Policy scores were within 0.06, each mean's Bayes action
    scored at least 0.93 under the other, and R_idle was within 10 %.
  - On the same tasks a single label is noisier than the mean of 8. Its R_idle is off by a median of 8 % where R_idle
    is 3 to 5, and 1.5 to 3 % above, at most 19 %. Its Bayes action scores at least 0.96 under the mean, and policy
    scores differ by up to 0.08. This is the noise left in a training task's label. These tasks add 14 between R_idle
    3 and 20 to the evidence.
  - Under the mean of 8, two eval tasks have an R_idle just under 3 (2.87 and 2.94). They stay in the eval set,
    because the main set is chosen on the single label.

### Checks that failed

- **The seismic term's calibration (gate G6) failed its first rule.** Over 500 episodes one probability decile was off
  by 0.0318, against a limit of 0.03. That rule would have failed a perfectly correct oracle in 78 % of draws, so it
  was replaced before the final runs: each decile must now be within the larger of 0.03 and three standard errors,
  counted by episode. A correct oracle fails that about 3.5 % of the time. The first failure stands. Re-run on fresh
  episodes: {{G6_RERUN}}
- **The P band's error law failed two of its four held-out checks** on real earthquakes: it is wider than the errors
  measured. The desk is, if anything, given less certainty from the P band than it should have.
- **Calibration of the full oracle on the release seasons:** {{SBC_STATUS}} Late in the day, in zones with a gauge:
  {{LATE_PHIT_STATUS}}
- **Expected against realised cost of the oracle's own actions:** {{EC_HONESTY_STATUS}}
- **How people respond is not modelled.** A model of evacuation was built and failed two tests on surveys it had not
  seen, so it plays no part here. Costs use fixed response curves.

### The model runs

- **Few episodes.** {{MODEL_COVERAGE}} One run per model and episode, so a model's number has its own run-to-run
  spread that is not shown.
- **Held-out zones** (the Aleutians and Peru-Chile) were not used to tune the environment. {{HELDOUT_COVERAGE}}
- **Whether the agent believed it:** {{AWARENESS_RESULT}}
- **On AgentEnv** the server is named `ptwc`, the prompt id is neutral and the event falls on the run's own date;
  anything else an agent's harness adds is outside our checks.
- **The logs keep internal identifiers** (`task_id` prefixes, `env_version`), byte for byte, so that checksums hold.
  The agent did not see them.
- **The real-event track** has few threatening events, applies present-day gauge delays to old events, and has no
  seismic desk.
- **PTWC's real warnings** (the real products, scored on the seven US zones PTWC warns directly) are scored in
  hindsight against the gauges, with costs that price a needless warning hour at an estimated evacuation cost. PTWC
  warned with the data and public-safety policy of the day, and by state or territory, not by harbour. Kamchatka 2025
  carries 91 % of the eval idle cost on those zones. The models may remember these events. The comparison covers no
  simulated task and is not on the 0-1 scale.
