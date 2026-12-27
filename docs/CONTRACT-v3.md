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

## 6. Not in this version

A model of how people respond, traffic, a near-field desk, inundation and flow depth, dispersion, noise with spikes
after the origin, and station errors shared between neighbours.
