# Changelog

## 0.3.0 (not released yet)

Scores on this release's simulated seasons are not comparable with scores on earlier ones.

**Added**
- A seismic desk on simulated events: seismograms at 144 real stations on 73 days of real background noise, and tools
  for predicted arrivals, P picks, Mwp and a W-phase inversion. The oracle conditions on every released sample.
- Seismograms in the dataset (`seasons/*/seismic/`), and in the replays with the player's picks and magnitudes.
- A nonlinear check of a sample of episodes with GeoClaw.
- A single list of known gaps, failed checks included (`docs/v3/known-gaps.md`).
- Texts of every licence referred to (`LICENSES/`), and the citation and DOI of each seismic network.

**Changed**
- Five new simulated seasons with fresh seeds replace the old ones: `m2r3`, `m3jt2`, `m3ca2`, `m3al2`, `m3pc2`.
- Gauge noise after the origin is drawn from the oracle's own Gaussian model. The old seasons used the real day's
  record throughout, and the oracle took ordinary noise for a tsunami on about a third of gauges by the end of the day.
- The oracle's calibration rule: each decile within the larger of 0.03 and three standard errors by episode, instead
  of 0.03 flat. Fixed on 2026-12-26 before the final runs, after the seismic term missed the old rule by 0.0018.

**Not included**
- A model of how people respond to warnings. It failed two tests on surveys it had not seen and was dropped. The code
  and records stay in `docs/v3/`, outside the score.

## 0.2.0 (2026-12-22)

- Simulated seasons with an exact oracle, scored by regret: `m2r2`, `m3jt1`, `m3ca1`, `m3al1`, `m3pc1`.
- A presentation layer, so the agent is not told that an event is simulated.
- The real-event track moved under `real/` in the dataset.

## 0.1.0

- The desk, the tools, the scorer and 29 real Pacific earthquakes replayed on their real clock.
