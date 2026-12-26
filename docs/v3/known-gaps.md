# Known gaps

What this release does not do, does wrongly, or was tested on and failed. The dataset card carries this text as it is
here. Every check that failed stays on this list, with what was changed after it.

### The simulated world

- **No dispersion, and linear waves for scoring.** The scored waves are linear long-wave physics with a site term at
  each gauge. Dispersion is left out at every tier; in the one partial run measured with a dispersive solver it lowered
  the peaks to 0.91 of ours at DARTs and 0.975 at tide gauges. There is no inundation and no flow depth on land.
- **The nonlinear check is small.** {{TIER2_N}} episodes per zone were run again with a nonlinear solver (GeoClaw,
  shallow-water equations) to see whether players rank the same way and the oracle stays calibrated: {{TIER2_RESULT}}
  Even at 75 episodes a zone, that check notices a calibration miss of 0.03 about four times in five and one of 0.02
  about half the time; below about 0.029 it cannot be relied on to see a miss. Smaller problems may exist and would
  not have been seen.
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
  shared by the whole earthquake. Real errors are correlated within a region.
- **One Earth model.** The seismograms come from a one-dimensional Earth. Above about 0.2 Hz the P waveforms match
  real records poorly, and on the long-period channels only the signal below 10 mHz is
  simulated.
- **Cascadia's prior is unchecked** (no tsunami from an earthquake of M 7.5 or more within 100 km since 1952). The
  station discrepancy of Cascadia and the Aleutians is extrapolated beyond its calibration events.
- **Tonga-Kermadec is not in this release**: its prior failed its gate (73.5 % of observations in band, 90 % needed).
- **The magnitude stream** was re-tested on one new earthquake only (us7000u727, 2026-12-18). It behaved as expected,
  which is not a test.
- **No bulletins** from other centres on simulated events.

### The seismic desk

- **It is more decisive than a real desk.** The reference compares the seismograms with a finite list of scenarios
  made with the same Earth model, so it usually knows which earthquake this is by about minute 4: on 500
  Kuril-Kamchatka episodes, by minute 2 in about one in ten, by minute 3 in about four in five, and by minute 4 in
  all. After that its warning decisions are settled. Real duty scientists stay uncertain for much longer, partly
  because the real Earth differs from any model. Read the regret of the first few minutes as the interesting part, and
  do not read the oracle as what a real centre could do. Decisiveness on the other four zones: {{DECISIVE_OTHER_ZONES}}
- **Mwp may read high.** With PTWC's correction it reads 0.2 to 0.3 above the true magnitude on simulated point
  sources, where the correction (fitted to real earthquakes) does not apply as it should. {{MWP_CHECK}}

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
