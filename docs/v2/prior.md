# V2 Tier-1 prior: Kuril-Kamchatka (M2) and the M3 zones

The distribution that Tier-1 episodes are drawn from (PLAN decision 8: truth comes from the continuous prior), on the
unit sources of `docs/v2/faults.md`. Code: `src/tsunamisim_v2/prior.py`; gate runner: `scripts/v2_prior.py`.

Parameters:

- `data/v2/prior/kuril_kamchatka_r14.json` (`prior_version` `v2-prior-kk-0.2`) is the default on the adopted 14-row
  basis.
- `data/v2/prior/kuril_kamchatka.json` (`v2-prior-kk-0.1`) is the 7-row original.

The two files differ only in version, basis and notes, and v0.2 adds the depth-weight calibration note ("Depth of
slip" below). A draw on the r14 basis is therefore the same with either file (`tests/test_v2_prior.py`). The 4′ box
chain read v0.1 on the r14 basis, so its gate and catalogue outputs carry the label `v2-prior-kk-0.1`. They are the
draws of v0.2.

## Status

| Run | Store | DART peaks from V1's records | Verdict |
|---|---|---|---|
| First | 8′, 7-row basis (dry run) | first crest over [ETA − 10, ETA + 120] min | **fail**: 88.8 % in band, 7 outside the hard band (limit 4) |
| Official | 4′, 14-row basis (adopted) | cleaned first-wave metric, decision 16(i) | **pass, at the limit**: 92.9 % in band, 4 of 4 allowed outside the hard band. The DART subset alone (n 28, a diagnostic, not part of the gate) would fail: 89.3 % in band, 2 outside against its limit of 2. The same numbers, byte for byte, after the receiver patch and after the prune (2026-12-21; "Official run" below) |

The lead adopted the 14-row basis for Tier 1. The 8′ 7-row products are dry-run material.

**M3 zones (2026-12-21, one run each at 4′; "M3 results" below).** Japan Trench and Peru-Chile pass. Tonga-Kermadec and
the Aleutians fail. Cascadia is not evaluable: its record holds no event of magnitude 7.5 or more. By the safeguard,
the last three get no catalogue, and they go to the maintainer.

**M3 decisions and re-runs (2026-12-21; "M3 re-runs" and "Maintainer's decisions on M3" below).** An NCEI 0.0 m height
is now censored below 0.005 m in every zone, a rule written after the Aleutians fail was seen. With it every gate ran
once more: Kuril-Kamchatka, Japan Trench and Peru-Chile are unchanged (identical outputs), the Aleutians pass (96.6 %
in band, 0 outside the hard band), and Tonga-Kermadec still fails and is deferred until after the release. Cascadia's
prior is accepted unchecked.

### Official run: 4′, 14-row basis

`data/v2/prior/kuril_kamchatka_r14_pacific_4m_36h_predictive.json`: 1,000 conditional draws for each of 20 events,
seed 20261220, 180 s on the box (36 workers), after the 4′ Green's functions. The run is labelled `v2-prior-kk-0.1`.
The box checkout holds the zone's parameter file, which gives the same draws as `kuril_kamchatka_r14.json`
(v2-prior-kk-0.2; see "Parameters" at the top).

| Observations | n | PITs in [0.025, 0.975] | Outside [0.005, 0.995] (limit) | Pass |
|---|---|---|---|---|
| **All** (cleaned metric for the 9 peaks from V1's records) | 98 | **92.9 %** | **4 (4)** | **yes, at the limit** |
| All, with the raw V1 first-crest metric instead | 98 | 88.8 % | 7 (4) | no |
| Hawaii tide gauges (NCEI) | 70 | 94.3 % | 2 (3) | yes |
| DARTs (19 NCEI heights and the 9 cleaned peaks from V1's records) | 28 | 89.3 % | 2 (2) | **no**: below 90 % |
| Interface events only (without 1994 and 2007) | 88 | 92.0 % | 4 (4) | yes |

- **The verdict is a pass at the limit.** Four observations fall outside the hard band, and four is the most the
  criterion allows for n = 98. One more would fail it.
- **The DART observations alone would fail** (89.3 % in band). The pass rests on the Hawaii gauges.
- **The cleaned metric moves the verdict.** With the raw V1 first-crest metric the same draws give 88.8 % and 7
  outside, the first run's numbers. The cleaned metric was adopted on M1 data before this run (decision 16(i)).
- **The record overall:** the unconditional prior (4,000 draws) expects 17.96, 7.06 and 1.61 of the 24 record events
  to reach 0.1, 0.3 and 1 m at the largest Hawaii gauge. The record has 17, 10 and 2.
- **Receivers.** The gate uses Hawaii gauges and DARTs only. The receiver patch of 2026-12-20 (three cut-off cells at
  4′, `docs/v2/greens.md`) moves none of them. The prune of 2026-12-21 deletes DART 56001, which has no NCEI height
  and no V1 peak in the gate.
- **After the patch and the prune (decision 17's safeguard).** The gate ran again on the patched store (240
  receivers, 05:39Z on 2026-12-21, 180 s) and on the patched and pruned store (239 receivers, 05:52Z, 183 s). Both
  times the predictive file is byte-identical to the committed one (sha256 `bbd208e24f57…`). So at 240 and at 239
  receivers:
  - **the gate passes at its limit**: 92.9 % in band, 4 of 4 allowed outside the hard band;
  - **the DART subset alone would fail** (n 28): 89.3 % in band, below the 90 % share, and 2 outside the hard band
    against its limit of 2.

  The DART subset is a diagnostic. The gate as fixed before any result (`scripts/v2_prior.py`'s docstring, "The gate"
  below) has one criterion, on all observations pooled. Its other reported item, besides the unconditional counts, is
  the interface-only subset. PLAN's gate for the prior ("covers the NCEI historical tsunami record") has no subset
  criterion either. So decision 17's safeguard does not trigger.

### First run: 8′, 7-row basis

`data/v2/prior/kuril_kamchatka_pacific_4m_c2_36h_predictive.json`: 1,000 conditional draws for each of 20 events,
65 s.

| Observations | n | PITs in [0.025, 0.975] | Outside [0.005, 0.995] (limit) | Pass |
|---|---|---|---|---|
| **All** | 98 | **88.8 %** | **7 (4)** | **no** |
| Hawaii tide gauges (NCEI) | 70 | 94.3 % | 1 (3) | yes |
| DART heights (NCEI) | 19 | 100 % | 0 (2) | yes |
| DART first crests from V1's records (2006, 2025-12-08) | 9 | 22 % | 6 | no |
| Interface events only (without 1994 and 2007) | 88 | 87.5 % | 7 (4) | no |

**The failure comes from the 2006 DART peaks taken from V1's records.**

- Five of the seven hard misses are 2006 DART peaks: 0.054–0.117 m against predictive medians of 0.006–0.024 m
  (PIT 0.997–1.0). The sixth is the 2025-12-08 Aomori peak at 21419 from V1's records (0.027 m against a median of
  0.004 m); the seventh is Honolulu in 1973 (0.1 m against 0.016 m).
- The 2006 USGS finite-fault model's own direct run also falls short of them. Over the whole 36 h it peaks 1.2–5×
  below them (at 46409, 0.020 m against 0.103 m), and inside the first-wave windows the gap reaches 12×.
- At 46409 the observed 0.103 m is 2.7× what the 2025 Mw 8.8 model gives there (0.038 m).
- These records have 0.5–1.6 cm of pre-event noise, and their maxima fall near or before the model's onset.

So either the stand-in observations carry something besides the first wave, or the 2006 tsunami was much more
efficient than a typical Mw 8.3 thrust (and than the USGS model). Without the 2006 stand-ins the gate would pass:
90 observations, 94.4 % in band, 2 outside. That is reported, not adopted.

**The lead's decision (2026-12-19): the observations stay, read with the cleaned metric.** M1 found that raw DART
records carry spikes and leftover tide that a first-crest reading picks up (PLAN decision 16), and these symptoms match:
maxima near or before the model's onset, and 0.5–1.6 cm of pre-event noise. All 9 peaks from V1's records are
therefore compared with the cleaned first-wave metric adopted in decision 16(i). That rule was adopted on M1 data
before this result, so applying it is not tuning to it. The gate then runs **once**, at 4′ on the adopted 14-row
basis, and that verdict is reported beside this one whatever it is (see "The revision" below).

**The record overall.** The unconditional prior (4,000 draws) expects 17.7, 7.4 and 1.7 of the 24 record events to
reach 0.1, 0.3 and 1 m at the largest Hawaii gauge. The record has 17, 10 and 2. The 2025-07 NCEI height at DART 52402
has no receiver within 50 km (the nearest is 62 km away) and is left out.

**Draw sanity** (the 20,000 scenarios of the n20000 catalogue, 7-row basis):

- Mw: median 7.81, 99th percentile 9.12, maximum 9.30. P(Mw ≥ 8.5) is 0.099, against 0.096 from the law.
- Size: 29 units per scenario on average (median 12).
- Median peak slip by magnitude band:

  | Mw | 7.5–8 | 8–8.5 | 8.5–9 | 9–9.3 |
  |---|---|---|---|---|
  | Scenarios | 13,464 | 4,560 | 1,601 | 375 |
  | Median peak slip | 3.5 m | 6.6 m | 13 m | 32 m |

- Every scenario's slip × area × μ equals its M0 to within 3 × 10⁻⁷, and the same seed gives the same bytes.
  The 3 × 10⁻⁷ is the largest error seen at 20k, not a bound. Slips are rounded to 10⁻⁶ m after the rescale, so the
  bound is 5 × 10⁻⁷ divided by the area-weighted mean slip. In each of the Japan Trench and Peru-Chile 160k
  catalogues, 3 of 160,000 scenarios reach 3.0–3.8 × 10⁻⁷ (Mw 7.55–7.57, mean slip 0.26–0.45 m). Each is within its
  bound (`docs/v2/catalogue.md`, "M3 zones").

## The draw

A scenario is a pure function of (parameters, basis, seed, index): `Prior.scenario(seed, index)` draws from its own
PCG64 stream seeded with [seed, index], so any scenario can be redrawn on its own and the same inputs give the same
bytes.

| Step | Law | Parameters (all in the params file) |
|---|---|---|
| Magnitude | Tapered Gutenberg-Richter in moment (Kagan 2002), truncated to Mw 7.5–9.3; inverse CDF by bisection | β = 0.64 (Kagan, Bird & Jackson 2010, trenches: 0.639 ± 0.024); corner Mw 9.58 (Bird & Kagan 2004, subduction), M_c = 10^(1.5 × 9.58 + 9.05) N·m |
| Length, width | Allen & Hayes (2017), interface, Table 2; independent log-normal scatter | log10 L = −2.90 + 0.63 Mw (σ 0.182); log10 W = −1.91 + 0.48 Mw up to Mw 8.75, then 2.29 (σ 0.137) |
| On the basis | n_col = round(L / 24.8 km), n_row = round(W / w̄), w̄ the median unit width (24.5 km on the 7-row basis, 12.3 km on the 14-row one), clipped to 1–86 and to the basis's rows; first column uniform over the positions that fit (or over those covering a given column); first row uniform over the rows that fit | – |
| Slip | Log-normal random field (LeVeque et al. 2016): g ~ N(μ_g, C_g), slip = exp(g), C_g = log(α² C + 1), μ_g = −½ log(α² + 1); C a von Kármán correlation with Hurst exponent 1 (k⁻² spectrum, Mai & Beroza 2002) over on-fault distances | correlation lengths 0.4 × the rupture's length and 0.4 × its width; α = 0.75 (slip coefficient of variation) |
| Taper and moment | τ(d) = 1 − exp(−20 (d_max − d)/d_max) at the rupture's bottom edge (LeVeque et al. 2016); slips rescaled so that Σ μ A_j s_j = M0; rounded to 1 µm | μ = 4 × 10¹⁰ Pa (as in M1) |
| Hypocentre | A unit source drawn in proportion to its moment (hypocentres lie in or near high slip; Mai, Spudich & Boatwright 2005), at a uniform point of its quadrilateral | – |

Mw = (2/3)(log10 M0 − 9.1). The prior is conditional on an Mw ≥ 7.5 interface event in the zone. The annual rate is
not part of it and matters only for season design.

### The Tier-1 site term (decision 11)

The truth at a tide gauge is the noise-free model signal × f_g × exp(ε):

- f_g is the gauge's fixed site factor, from the table for the grid (`data/v2/prior/site_factors_<grid>.json`);
- ε ~ N(0, 0.38²) is drawn per gauge and per episode.

The API is `prior.load_site_table`, `site_factor`, `draw_site_eps` and `site_scale`. The truth processor itself
belongs to the episode generator.

The factor tables are **provisional**. They are fitted on all events of the raw-USGS hindcast that is available
locally: 10 events, 73 pairs with observed H2 ≥ 0.3 m, the `sitefactor.py` rule without leaving events out. The
global factor is 2.24 at 4′ and 2.65 at 8′. The M1 gate line (the inverted sources) is on the box, and its gauge
pairs should replace these tables once it can be read.

σ_site = 0.38 by PLAN decision 11 (approved by the maintainer), not the one-way 0.56: that value holds the event-wide
part of the gauge scatter, which in Tier 1 is already in the truth through the source.

### Settings accepted for M2

The lead accepted these for M2 (2026-12-19):

- slip coefficient of variation α = 0.75 and rigidity μ = 4 × 10¹⁰ Pa;
- 36-h unit runs (the zone truth and the 24-h DART windows lie inside them);
- the basis's southern end at 41°N (`docs/v2/faults.md`);
- **rake 90° only.** Every unit source slips in pure thrust. Rake variability, for the Kuril arc's oblique
  convergence, is a candidate for M3. It would need a second unit run per source (strike-slip component), or an
  along-strike rake field projected on two Green's functions per source.

### Kinematic rupture timing: not adopted for M2

The default prior has instantaneous sources. A variant, `data/v2/prior/kuril_kamchatka_kinematic.json`, adds a
`kinematic` block with cited ranges: v_r 1.5–2.5 km/s, 1.0–1.5 km/s above 15 km, and a self-similar rise time.
Everything else in it is the default's. The method, the parameters and the DRY RUN evidence are in
`docs/v2/kinematic.md`.

On the 8′ store, kinematic truth closes 2–3 % of the within-event gap to M1's real point-source target (within-event
0.47). The lead did not adopt it for M2 (2026-12-19). `kinematic.py` stays in the code, off by default. It is a
candidate for V3's near-field desk, where rupture duration matters for arrival times.

The sensitivity study of other prior features is in the same doc (`scripts/v2_prior_sensitivity.py`,
`data/v2/prior/sensitivity_8m.json`). Slip roughness closes 12–27 % of the gap, but it pulls the median away from the
target. The optional `slip.depth_weight` key that the study uses is in no zone's params file. The up-dip weight it
tests was calibrated and came out null (next section).

### Depth of slip (calibration, 2026-12-19)

**Question.** In the sensitivity study, both of the zone's own finite faults (2006 Kuril, 2025 Kamchatka) put their
moment 7–10 km shallower than the prior's median. The lead therefore adopted an up-dip slip weight, on the condition
that it be calibrated on more than two events. It was calibrated on the 67 shallow-thrust USGS finite faults of the
final-solution error layer (M ≥ 7, 2014 on; `data/v2/magstream/final_error.json`).

- Code: `scripts/v2_depth_calibration.py`.
- Output: `data/v2/prior/depth_weight_calibration.json` (38 s on a laptop, deterministic).

**Method**

- **Measure.** Potency (slip × area). The prior's rigidity is constant, so its moment is potency times a constant.
  Depth is taken below each fault's top edge.
- **Trimming.** Each finite fault is first trimmed to its slipping rows (Somerville et al. 1999: edge rows with mean
  slip below 0.3 of the fault's mean are removed). A USGS grid is laid out larger than the rupture.
- **Prior side.** 60 prior draws per fault, on the r14 basis, at the fault's Mw, trimmed the same way.
- **Weight forms.** Three forms of the weight, each 1 + A·exp(−x/λ) before the moment rescale:
  - x below the rupture's top edge (λ 3–30 km);
  - x below the basis's top edge;
  - x as normalised depth ζ = (d − d_top)/(d_bottom − d_top) (λ 0.05–0.75).
- **Grid.** A runs from 0 to 12.
- **Misfit.** Mean squared difference over the Mw bands, weighted by number of faults, of three normalised measures:
  the top-third share, the top-half share and the mean ζ.

**Why normalised.** The km measures in the brief (shares within 10, 20 and 30 km of the top edge, and moment-weighted
depth) mostly measure geometry. The finite faults are wider than the prior's ruptures, because of USGS smoothing, and
34 of the 67 dip more than 30°, so they span more depth.

| Mw band (faults) | | Share within 10 / 20 / 30 km | Weighted depth | Depth extent | Top-third share | Mean ζ |
|---|---|---|---|---|---|---|
| < 7.5 (46) | finite faults | 0.47 / 0.77 / 0.92 | 13.7 km | 27 km | 0.26 | 0.51 |
| | default prior | 0.86 / 0.99 / 1.00 | 5.1 km | 12 km | 0.41 | 0.44 |
| 7.5–8 (16) | finite faults | 0.33 / 0.67 / 0.86 | 17.7 km | 42 km | 0.35 | 0.45 |
| | default prior | 0.68 / 0.91 / 0.99 | 8.4 km | 20 km | 0.44 | 0.42 |
| ≥ 8 (5) | finite faults | 0.29 / 0.52 / 0.75 | 20.0 km | 47 km | 0.41 | 0.42 |
| | default prior | 0.51 / 0.75 / 0.89 | 13.4 km | 36 km | 0.52 | 0.37 |

**Result: no up-dip weight.** The best fit is A = 0 in every form:

- on all 67 faults: misfit 0.032;
- on the 33 with dip ≤ 30°: misfit 0.044;
- against the untrimmed faults.

The best non-zero weights do worse: A 0.5 with λ 3 km below the basis top gives 0.035, and A 0.5 with λ 0.05 in ζ
gives 0.036.

Relative to its own top edge, the prior is already more top-heavy than the finite faults, by 0.03 to 0.15 in each
normalised measure and band. This is the effect of its bottom taper (τ, k = 20). An up-dip weight would widen the
difference.

Placement does not support a change either. For the 15 interface finite faults with Mw ≥ 7.5:

| | Top edge | Potency-weighted depth |
|---|---|---|
| Finite faults | median 7.4 km absolute (interquartile range 4.4–10.7) | median 28.8 km |
| Prior on r14 | median 5.7 km below the basis top of 7.5 km; 44 % within 5 km of it | median 24.7 km |

The lead confirmed the null the same day:

- `kuril_kamchatka_r14.json` carries no `depth_weight`, and its `slip.depth_weight_note` cites the calibration;
- there is no placement preference for large ruptures;
- the 4′ prior gate was not re-tuned.

**Resolution bias of the finite faults.** USGS finite faults resolve depth poorly, and the two main effects pull
opposite ways.

1. Teleseismic waves constrain slip depth weakly, and the inversions are smoothed. This spreads slip towards a uniform
   profile (ζ → 0.5, top-third share → 1/3). Real near-trench concentration, such as Tohoku's, is under-resolved, so
   the finite faults may understate how top-heavy ruptures are.
2. USGS uses a layered rigidity that is low near the surface. For a given moment the shallow rows therefore carry more
   slip, and potency leans shallower than moment would.

The net bias is of unknown sign. It is unlikely to be large enough to reverse a difference of 0.03–0.15.

**Open notes**

- **The 2006 and 2025 observation.** Both of the zone's finite faults put their potency at 16 and 19 km absolute
  depth, against the prior's median of about 26 km, a draw probability of 0.05 and 0.035. This is about where ruptures
  sit on the interface (absolute depth), not about how slip is distributed within them. The 15 interface faults above
  show no such shift, so it is recorded here, not acted on. Two more large Kuril-Kamchatka finite faults would test
  it.
- **Trench depth per zone.** The placement comparison uses absolute depths, and each zone has its own trench depth
  and interface geometry (the Kuril-Kamchatka basis top is 7.5–8 km). A placement law calibrated across zones would
  need depth below each zone's own trench. That is for the multi-zone prior (M3 and later).

### Known limit: within-event DART spread

The lead had two fixes made to check (b): real DART records from the real-day pool, and M1's W-phase-plane forecast
geometry. With both, the synthetic world's within-event DART spread is 0.37, against 0.47–0.48 on real events. The
between-event spread is about matched. The synthetic world is therefore somewhat easier for DART-based forecasts. The
numbers, the likely effect and the candidates are in `docs/v2/kinematic.md`, "Known limit". No prior feature tested
closes this gap.

### Source-error model

The M1b source-error model is not available yet. The params file has a `source_error` block, empty for now. When the
model exists it enters there under a new `prior_version`, never as code constants.

## The gate: prior predictive vs the NCEI record

Fixed before any result (`scripts/v2_prior.py`, docstring).

**Events.** The NCEI tsunami events since 1952 with an earthquake cause, validity 4, magnitude ≥ 7.5 and the
epicentre within 100 km of a unit source. There are 24.

**Observations.**

- NCEI tide-gauge maximum heights at the five Hawaii zone gauges (70 records).
- NCEI deep-ocean (DART) maximum heights at DARTs with a receiver within 50 km (2007, 2020, 2025-07 and 2025-09).
- For 2006, NCEI lists the DART stations without heights, so the peaks come from V1's observed DART records instead:
  the first-wave crest of the 1-minute residual over [ETA − 10, ETA + 120] min, with M1's quality rules (8 DARTs).
  The 2025-12-08 Aomori event adds 1 DART the same way.

**Draws.** 1,000 prior scenarios per event, conditioned on the event:

- Mw ~ N(Mw_NCEI, 0.1²) within the prior's range;
- a rupture that covers the basis column nearest the epicentre;
- everything else as the prior, site terms included.

**Model values.**

- DART: the largest crest in the first 24 h (NCEI heights), or over the same window as the observation (V1 peaks).
- Hawaii: Z of V1's zone truth of f_g exp(ε) × the gauge's series, with the V1 ETA of the NCEI epicentre.

**Pass.** At least 90 % of the PITs lie in [0.025, 0.975], and no more PITs lie outside [0.005, 0.995] than the 99th
percentile of Binomial(n, 0.01). A calibrated predictive puts 95 % and 1 % there.

**When the hard-band rule was fixed.** The first version of the gate (commit e0cb2e5, 01:37Z on 2026-12-19) allowed
no PIT outside [0.005, 0.995]. The Binomial 99th-percentile rule replaced it in commit fb9c8c2 at 01:47Z, because "none"
fails a calibrated predictive 63 % of the time with 100 observations. That was before any gate result:

- the first gate execution, at 02:02Z, was a smoke test on a partial store (most units still missing), and its output
  (10 % in band) carried no information about the prior;
- the first real result came at 06:16Z (the 8′ run above).

Both rules fail the 8′ run (7 outside against a limit of 4, or of 0).

Also reported:

- the subset without the two known non-interface events: 1994 Shikotan (intraslab) and 2007 (outer-rise normal);
- the unconditional prior's expected number of events with a Hawaii maximum ≥ 0.1, 0.3 and 1 m, against the record.

**NCEI selection bias.** The record is what NCEI holds, not a random sample of the prior's events:

- small tsunamis before the DART network (the 2000s) are under-reported, so the early Hawaii record leans to the larger
  events;
- DART heights exist only where a DART recorded the event and someone entered the value (none for 2006);
- the selection uses NCEI's magnitude and epicentre, not the prior's rupture model.

The PITs condition on each event's magnitude, which removes most of the first bias from the conditional check. The
unconditional count (events ≥ 0.1, 0.3 and 1 m at Hawaii) does not condition on it, and reads as a rough check only.

### The revision: cleaned first-wave metric for the V1-record DART peaks

Fixed 2026-12-19, before any result with it, at the lead's instruction (PLAN decision 16(i)); the code is
`scripts/v2_prior.py` (`clean_pair`, `paired_pit`) on top of `published.fw_peak_clean`.

- **Which observations.** The same 9 peaks: 8 DARTs for 2006 and 21419 for 2025-12-08. The selection by M1's quality
  rules is unchanged.
- **The metric.** `published.fw_peak_clean`:
  - the record despiked;
  - its baseline a line fitted to the hour before arrival;
  - the peak |x| in the first-wave window [onset − 5, onset + 35] min of a model series, with the record aligned to it
    by up to 5 min.
- **Paired per draw.** The window and the alignment depend on a model series, so each draw gets its own comparison:
  `fw_peak_clean(record, the draw's first 24 h at the DART, the draw's onset)`, where the onset is the first
  |x| ≥ 10 % of the draw's 24-h maximum (M1's rule). It gives an observed and a modelled peak.
- **PIT.** The share of draws whose modelled peak is below their observed peak (ties half).
  - A draw with under 1 mm at the DART counts as below.
  - A draw whose aligned window is under 80 % observed is left out.
  - A row is excluded if fewer than half the draws are usable.
- **Reported in each row:** the median observed peak over the draws and its 5–95 % range, the modelled quantiles, and
  the earlier metric's value and PIT (`pit_raw_metric`). The output also gives `all_raw_v1_metric`, the summary under
  the earlier metric on the same draws.
- **Testing without peeking.** Unit tests on synthetic records check the metric. One smoke run with 20 draws at 8′
  checked that the gate runs end to end, with the output discarded. Its log line still showed a summary (90 % in band,
  10 outside the hard band), which means nothing at 20 draws: an observation above all 20 draws lands outside the hard
  band.

NCEI licence: public domain (NOAA NCEI Global Historical Tsunami Database, doi:10.7289/V5PN93H7). The raw API pages
are pinned by SHA-256 in `data/v2/prior/ncei_kuril_kamchatka.json` and stay under `raw/v2/ncei/`.

## M3 zones

The prior of the five M3 zones and its gate against the NCEI record. The settings below were written and committed
before any M3 gate ran (commit 4bfe68a). Results are in "M3 results" (below), one run per zone.

### How the stores combine into zones

Five zones, seven bases. Two zones are each made of two bases joined end to end (`docs/v2/faults.md`, "For the prior
and the catalogue"). In each pair the second basis's first profile is the first basis's last, so they meet with no gap
or overlap, and ruptures may span the join.

| Zone | Split | Bases, in along-strike order | Units (columns) | Store |
|---|---|---|---|---|
| Japan Trench | train | `japan_trench_r18` | 468 (26) | `japan_trench_r18_pacific_4m_36h` |
| Cascadia | train | `cascadia_r20` (Slab2), then `cascadia_north_r18` (McCrory et al. 2012), joined at 48.255°N | 936 (36 + 12) | `cascadia_zone_pacific_4m_36h` |
| Aleutians | held out | `aleutians_r12`, then `aleutians_kodiak_pws_r30`, joined at 155°W | 1,902 (91 + 27) | `aleutians_zone_pacific_4m_36h` |
| Tonga-Kermadec | held out | `tonga_kermadec_r14` | 1,414 (101) | `tonga_kermadec_r14_pacific_4m_36h` |
| Peru-Chile | held out | `peru_chile_r14` | 2,800 (200) | `peru_chile_r14_pacific_4m_36h` |

- **Zone basis.** `data/v2/faults/<zone>_zone.json` names the two parts with their sha256. `faults.load_basis`
  returns a `ZoneBasis`: the parts' units concatenated in order (global index = part offset + own index), and the
  parts' columns in order. Each column's along-strike length comes from its units' own lengths (sum of areas / sum of
  widths), as `faults.md` asks for Alaska and Cascadia. `along_km` is the running sum of these lengths.
- **Zone store.** `scripts/v2_m3_zone_store.py` stacks the two parts' packs in the same order into one pack. The
  parts are read only and checked against their manifests' sha256; the result is read back and compared row by row.
  No unit is run again, and each part has passed its own superposition and integrity gates (`docs/v2/greens.md`).
- **Row counts differ across a join.** Each basis cuts its profiles into its own number of rows of equal slab arc
  length. At 155°W the shared profile is cut into 12 rows on the Aleutian side (22 km each) and 30 on the Kodiak side
  (9 km each). At 48.255°N it is cut into 20 and 18 rows (15 and 17 km).

### The prior: one family, zone parameters

- **Laws and numbers.** Every law and number is Kuril-Kamchatka's (`v2-prior-kk-0.2`): the tapered Gutenberg-Richter
  law (β 0.64, corner Mw 9.58, Mw 7.5–9.3), Allen & Hayes (2017) sizes, the k⁻² log-normal slip (α 0.75, correlation
  0.4 of the rupture's extent, taper k = 20, μ 4 × 10¹⁰ Pa), the moment-weighted hypocentre, rake 90°, and the site term
  (σ 0.38). These are global subduction-zone values from the literature, not fits to Kuril-Kamchatka.
- **Parameter files.** `data/v2/prior/<zone>.json`, versions `v2-prior-jt-0.1`, `-cas-0.1`, `-alu-0.1`, `-tk-0.1`,
  `-pc-0.1`. They differ from `kuril_kamchatka_r14.json` only in zone, basis, version and notes, plus the zone rule
  below for the two zones of two bases (`tests/test_v2_prior_m3.py`).
- **Reading of PLAN's "zone parameters from each zone's catalogue".** The zone-specific parameters are the basis and
  the record the zone is gated on. No magnitude law is fitted to a zone's earthquake catalogue:
  - Kuril-Kamchatka did not do that;
  - fitting to the zone's record and then gating on the same record would be circular.

  If the line meant per-zone fits of β or the corner magnitude, that is a change to the family and needs its own
  decision.
- **Single-basis zones** (Japan Trench, Tonga-Kermadec, Peru-Chile) use Kuril-Kamchatka's code path unchanged.
- **Zones of two bases (Aleutians, Cascadia): the zone rule** (`prior.Prior._sample_zone`). This is a zone-specific
  choice. The random draws come in the same order as on one basis.
  - Along strike: from each first column, the column count whose summed column lengths come closest to L (ties: fewer
    columns). The placement is uniform over the placements the zone does not cut short: the length from the first
    column to the zone's end must be at least L less half the last column. If L is longer than the zone, the whole
    zone. On a basis of equal columns this is exactly the single-basis rule (`round(L / length)` columns at any of
    `n_cols − n_col + 1` positions; tested).
  - Down dip: n_row = round(W / the zone's median unit width), clipped to 1 and to R, the most rows of any of the
    rupture's columns. The first row is uniform over 0..R − n_row. A column of R_c rows takes min(n_row, R_c) rows from
    min(row0, R_c − that), so the rupture stays inside each column. Inside one part this is the single-basis rule.
  - Slip correlation lengths: 0.4 × the rupture's summed column lengths, and 0.4 × n_row × the median width.
  - **Known effect at 155°W.** Rows there are 22 km wide on the Aleutian side and 9 km on the Kodiak side, so a rupture
    spanning the join is about 2.5 times wider down dip on the Aleutian side. The single-basis rule already gives
    `aleutians_r12` 22-km rows at its eastern end, where its 12 rows span a 270 km band. Across Cascadia's join the
    widths differ by about 10 %.

### The gate: Kuril-Kamchatka's, per zone

`scripts/v2_prior.py ncei` and `gate`, unchanged except for the following:

- **Events.** NCEI tsunami events since 1952, validity 4, magnitude ≥ 7.5, epicentre within 100 km of a unit source of
  the zone. Query boxes per zone (`ZONE_NCEI`) only fetch candidates. The Aleutian and Tonga-Kermadec boxes are split
  at 180°. The raw pages are pinned in `data/v2/prior/ncei_<zone>.json` and kept under `raw/v2/ncei/<zone>/`.
- **Earthquake cause: NCEI cause code 1 or 3** (earthquake; earthquake and landslide). This is a reading of the
  docstring's and this doc's words ("an earthquake cause"). M2's code took code 1 only. Kuril-Kamchatka's box has no
  code-3 event of magnitude ≥ 7.5 and validity 4, so its selection is the same under both readings. The one code-3
  event selected in M3 is 1964 Alaska (Mw 9.2; Hawaii records at 4 gauges). It stays in. The subset of code-1 events
  is reported beside each result (`cause_code_1_only`), as a diagnostic.
- **Observations, draws, model values, PIT, pass rule.** As for Kuril-Kamchatka:
  - Observations: the five Hawaii gauges, NCEI DART heights with a receiver within 50 km, and V1's DART records (with
    the cleaned metric of decision 16(i)) for a V1 event without NCEI DART heights.
  - Draws: 1,000 conditional draws per event, seed 20261220; Mw ~ N(Mw_NCEI, 0.1²) within 7.5–9.3; a rupture covering
    the column nearest the epicentre.
  - Pass: at least 90 % of the PITs in [0.025, 0.975], and at most the 99th percentile of Binomial(n, 0.01) outside
    [0.005, 0.995].
  - Run once, at 4′, on the zone's store.
- **Magnitudes above the range.** 1960 Chile (NCEI Mw 9.5) lies above the prior's 9.3. Its draws are Mw 9.5 + 0.1 z,
  kept within 7.5–9.3, as the rule says. The prior's range is not widened for it.
- **Non-interface events** (reported subset only, as for Kuril-Kamchatka). Listed in `ZONE_NCEI` from the record
  before any gate, and flagged in `ncei_<zone>.json`:
  - Aleutians: 2014-06-23 Rat Islands (intraslab, about 105 km deep); 2018-01-23 Gulf of Alaska (strike-slip in the
    Pacific plate); 2020-10-19 Shumagin (strike-slip in the slab). Two 1987–1988 Gulf of Alaska events are listed but
    lie over 100 km from the basis.
  - Tonga-Kermadec: 2009-09-29 Samoa (outer-rise normal faulting); 1997-10-14 Tonga (167 km) and 2007-12-09 Kermadec
    (153 km), both intraslab. 2018 Fiji (600 km deep) is listed but lies over 100 km from the basis.
  - Peru-Chile: 1970-05-31 Ancash (normal faulting in the subducting plate).
  - Japan Trench: none.
- **A zone with no observation has no gate result.** It is reported as "not evaluable". That is not a pass:
  decision 17's safeguard applies as for a fail. No catalogue is made, and the zone goes to the maintainer.
- **Safeguard.** If a zone fails, it stops there: no catalogue and no season, and the result goes to the maintainer
  with diagnostics. No retuning, no re-run.

### The record per zone (from the NCEI step, before any gate)

| Zone | Selected events | With an observation | Hawaii | NCEI DART (upper bound) | V1 DART | Hard-band limit at that n |
|---|---|---|---|---|---|---|
| Japan Trench | 7 | 3 (1968, 2011, 2025-12-08) | 9 | 26 (all 2011) | 1 (2025-12-08, 21419) | 2 |
| Cascadia | **0** | 0 | 0 | 0 | 0 | none: **not evaluable** |
| Aleutians | 12 | 12 | 38 | 21 | 0 | 3 |
| Tonga-Kermadec | 13 | 8 | 28 | 7 | 0 | 2 |
| Peru-Chile | 21 | 15 | 50 | 29 | 0 | 3 |

The NCEI DART counts are upper bounds: a height without a receiver within 50 km drops out at the gate. **Cascadia**
has no NCEI tsunami event of magnitude ≥ 7.5 since 1952 within 100 km of its bases. Its largest instrumental events
(1980, 1992 and 2005, near Mendocino) are Mw 7.2–7.3. The 1700 event predates the record.

## M3 results

One gate run per zone at 4′, on 2026-12-21 between 22:41Z and 22:49Z. Japan Trench, the Aleutians and Cascadia ran on
box 3; Tonga-Kermadec and Peru-Chile on box 5. Each box ran a `git archive` of the settings commit (4bfe68a) with 36
workers. The two zones of two bases ran on their zone stores (`docs/v2/greens.md`, "M3 zones"). As for
Kuril-Kamchatka, the site factors are the provisional table (`site_factors_pacific_4m.json`). Outputs are in
`data/v2/prior/<store>_predictive.json`. Each zone ran once. Nothing was retuned or run again.

| Zone | Events with an observation | n | PITs in [0.025, 0.975] | Outside [0.005, 0.995] (limit) | Verdict | Draws |
|---|---|---|---|---|---|---|
| Japan Trench | 3 of 7 | 33 | **97.0 %** | **1 (2)** | **pass** | 46 s |
| Peru-Chile | 15 of 21 | 76 | **98.7 %** | **0 (3)** | **pass** | 39 s |
| Tonga-Kermadec | 8 of 13 | 34 | **73.5 %** | **3 (2)** | **fail**: both criteria | 16 s |
| Aleutians | 12 of 12 | 59 | **89.8 %** | **5 (3)** | **fail**: both criteria | 42 s |
| Cascadia | 0 of 0 | 0 | none | none | **not evaluable** | none |

Diagnostic subsets (not part of the gate), each given as n, share in band, outside the hard band (its limit):

| Zone | Hawaii gauges | DARTs | Interface events only | Cause code 1 only | Unconditional prior: expected events reaching 0.1 / 0.3 / 1 m at the largest Hawaii gauge, against the record |
|---|---|---|---|---|---|
| Japan Trench | 9, 100 %, 0 (1) | 24, 95.8 %, 1 (2) | as all | as all | 5.33 / 2.14 / 0.57, against 2 / 2 / 1 of 7 |
| Peru-Chile | 50, 100 %, 0 (3) | 26, 96.2 %, 0 (2) | as all (1970 Ancash has no observation) | as all | 15.08 / 6.49 / 1.53, against 14 / 8 / 1 of 21 |
| Tonga-Kermadec | 28, 71.4 %, 2 (2) | 6, 83.3 %, 1 (1) | 24, 75.0 %, 1 (2) | as all | 6.45 / 1.90 / 0.31, against 5 / 1 / 0 of 13 |
| Aleutians | 38, **97.4 %, 0 (2)** | 21, 76.2 %, 5 (2) | 38, 86.8 %, 5 (2) | 55, 89.1 %, 5 (3) | 9.12 / 4.74 / 1.31, against 11 / 5 / 2 of 12 |

### Japan Trench: pass

- **The one observation outside the hard band** is 2011 Tohoku at DART 46402. NCEI gives 0.01 m; the model median is
  0.14 m (PIT 0.000). The other 22 DART heights of 2011 are in band (PITs 0.13–0.81).
- **The single V1 DART record** (2025-12-08, DART 21419) uses the cleaned metric. With the raw V1 first-crest metric
  the result is 93.9 % in band and 2 outside: still a pass.
- **Unmatched DARTs.** Three 2011 heights have no receiver within 50 km: 52402 (62 km), 52403 (107 km) and 32401
  (203 km).

### Peru-Chile: pass

- **No observation is outside the hard band.** The one below the band is 2014 Iquique at DART 32402: 0.03 m against
  a median of 0.077 m (PIT 0.005, on the closed band's edge).
- **1960 Chile** (NCEI Mw 9.5, drawn within 7.5–9.3) is in band at all four Hawaii gauges. Its PITs are Hilo 0.08,
  Honolulu 0.71, Kahului 0.62 and Nawiliwili 0.67.
- **The subsets lean in opposite directions.** The Hawaii PITs average 0.61 (the model a little low) and the DART PITs
  0.33 (the model a little high).

### Tonga-Kermadec: fail

- **Nine observations are out of band.** Seven are above it and two below; the PIT mean is 0.73. The model
  under-predicts the record at Hawaii.
- **Three are outside the hard band (limit 2):**
  - 1982-12-19 at Honolulu: 0.05 m against a median of 0.014 m (PIT 0.998);
  - 2009-09-29 Samoa at DART 46407: NCEI height **0.0 m** against a median of 0.013 m (PIT 0);
  - 2009-09-29 Samoa at Kawaihae: 0.03 m against a median of 0.14 m (PIT 0.003).

  Two of the three come from Samoa, a non-interface event (outer-rise normal faulting) that is drawn as an interface
  event. The interface-only subset still fails on its share in band (75.0 %, 1 outside).
- **Honolulu carries the under-prediction.** Six of its eight PITs are above 0.975 (1982, 1986, 2006, 2009-03,
  2009-09 and 2011-07; median 0.993), with model medians 3–4 times below the observations.
  - The provisional site-factor table gives Honolulu (`coops:1612340`) f_g = 0.66, from only 2 hindcast pairs. The
    other four Hawaii gauges have 2.27–3.43, and the USA-HAWAII region factor is 2.37: 3.6 times Honolulu's own.
  - Honolulu leans high in every zone: its median PIT is 0.78 in Kuril-Kamchatka, 0.75 in Peru-Chile and 0.75 in the
    Aleutians. Only from Tonga-Kermadec are its predicted heights small enough (0.014–0.04 m) to leave the band.
  - Without Honolulu (a diagnostic, not a gate) the zone would still fail on its share in band: 26 observations,
    88.5 % in band, 2 outside. If all eight Honolulu rows landed in band, it would pass at the limit: 31 of 34 in
    band (91.2 %), 2 outside.
- **The unconditional counts agree with the record:** 6.45, 1.90 and 0.31 expected events at 0.1, 0.3 and 1 m,
  against 5, 1 and 0 in the record. The fail is in the per-gauge pattern, not in the event rate.

### Aleutians: fail

- **Six observations are below the band and none above it.**
- **All five outside the hard band (limit 3) are zero heights.** They are DART heights of 2020-07-22 Simeonof (Mw 7.8)
  that NCEI lists as **0.0 m**: DARTs 21414, 46408, 46409, 46413 and 46415. The model medians there are 0.005–0.014 m.
  - A zero height takes PIT 0 against any positive predictive.
  - NCEI gives DART heights to 0.01 m, so 0.0 means below about 0.005 m. That is about the model's median at those
    stations.
  - The M2 rule never had to handle a zero height: Kuril-Kamchatka's smallest observation is 0.009 m.
- **The sixth** is 2014-06-23 Rat Islands at Kahului: 0.10 m against a median of 0.36 m (PIT 0.013). It is a
  non-interface event (intraslab, about 105 km deep) drawn as an interface event.
- **The Hawaii gauges alone pass**: 97.4 % in band, 0 outside the hard band.
- **Without the five zero heights** (a diagnostic, not the gate) the remaining 54 observations would have 98.1 % in
  band and 0 outside.
- **1964 Alaska** (cause code 3) is in band at its four Hawaii gauges. The code-1 subset fails like the whole.

### Cascadia: not evaluable

No NCEI tsunami event of magnitude 7.5 or more since 1952 lies within 100 km of the zone. By the rule fixed before the
gates, the file `cascadia_zone_pacific_4m_36h_predictive.json` records "not evaluable". That is not a pass: no
catalogue was made, and the zone goes to the maintainer.

### Decisions for the maintainer

None of these were acted on. Each needs a decision before anything else runs for the zone.

**Aleutians**

- **A.** Treat a 0.0 m NCEI height as censored below 0.005 m, for every zone. The PIT would come from the predictive
  probability below 0.005 m. Fix the rule, then run the gate once more. The rule changes no other zone's result
  except Tonga-Kermadec's DART 46407.
- **B.** Treat zero heights as missing, then run the gate once more.
- **C.** Keep the fail and revisit the prior. The miss is at the Gulf of Alaska DARTs for Simeonof.

**Tonga-Kermadec**

- **A.** Replace the provisional site-factor table with the M1 gate line's all-event factors, as the table's own note
  says to, and run every gate once more, Kuril-Kamchatka's included. Kuril-Kamchatka passed at its limit, so its
  result could change.
- **B.** Give a gauge with fewer than 3 hindcast pairs its region's factor, the same threshold the region fallback
  uses. Honolulu would get 2.37. Then run every gate once more.
- **C.** Keep the fail and revisit the prior for Tonga-Kermadec.

  A or B alone may not be enough. Without Honolulu the zone still fails on its share in band (above). It passes only
  if Honolulu's rows come into the band and the other misses stay as they are.

**Cascadia**

- **A.** Accept its prior on the family's evidence: the same laws pass at Kuril-Kamchatka, Japan Trench and
  Peru-Chile. Then build its catalogue (about 5 min on a box).
- **B.** Gate it against other evidence, with a rule fixed first. Examples are the 1700 tsunami's heights in Japan, or
  the paleoseismic recurrence.
- **C.** Leave Cascadia out of the M3 seasons.

**Two readings in the settings** (described in "M3 zones" above):

- "Zone parameters from each zone's catalogue" was read as the basis and the record, with no fitted magnitude law.
- An "earthquake cause" was read as NCEI cause code 1 or 3, which brings in 1964 Alaska.

## M3 re-runs: zero heights censored

**Disclosure.** This rule was written after the Aleutians fail had been seen, and because of it. The maintainer chose
option A above on 2026-12-21. It is a change to the gate made with knowledge of one result, not a setting fixed before
any result. The original M3 files and the table in "M3 results" stay as they are. The re-runs are written beside them.

**The rule** (`scripts/v2_prior.py`, `pit_of`; committed before any re-run):

- NCEI gives tsunami heights to 0.01 m, so an NCEI height of **0.0 m** means a height below 0.005 m. It is treated as
  censored there.
- Its PIT is the mid-PIT of the censored interval: **F(0.005) / 2**, where F(0.005) is the share of the 1,000 draws
  below 0.005 m (ties half). A predictive with every draw below 0.005 m gives 0.5; one with every draw above gives 0.
- It applies in every zone, to NCEI heights only: NCEI DART heights and Hawaii tide-gauge heights. V1's DART records
  are not NCEI heights and are unchanged.
- Everything else is unchanged: events, observations, draws, seed 20261220, model values, bands and the pass rule. A
  censored row keeps its uncensored PIT (`pit_uncensored`) and the draws' share below 0.005 m.
- The rule is the default from now on. Its outputs are `data/v2/prior/<store>_predictive_zc.json`. `--uncensored`
  gives the earlier rule and its file names.
- Only the Aleutians (5 DART heights of 2020-07-22 Simeonof) and Tonga-Kermadec (DARTs 32401 and 46407 for 2009 Samoa)
  have 0.0 m heights. In Kuril-Kamchatka, Japan Trench and Peru-Chile no row can change, and the draws are seeded per
  event and draw, so their re-runs must reproduce their PITs exactly. Cascadia has no observation.

**The re-runs.** Every zone's gate ran once more with the rule, on 2026-12-21 between 23:52Z and 23:59Z, from a
`git archive` of the rule's commit (bc5c071), 36 workers:

- box 3: the Aleutians, Japan Trench, Cascadia, then Kuril-Kamchatka on `kuril_kamchatka_r14_pacific_4m_36h`, the
  committed (patched and pruned) store, copied read-only from the M2 box and checked against its manifest's sha256;
- box 5: Peru-Chile and Tonga-Kermadec.

Kuril-Kamchatka ran as its M2 official run did (`--zone kuril_kamchatka` on the r14 store, labelled
`v2-prior-kk-0.1`). Outputs are `data/v2/prior/<store>_predictive_zc.json`, beside the original files.

| Zone | n | Censored rows | PITs in [0.025, 0.975]: original → re-run | Outside [0.005, 0.995] (limit): original → re-run | Verdict: original → re-run |
|---|---|---|---|---|---|
| Kuril-Kamchatka | 98 | 0 | 92.9 % → 92.9 % | 4 → 4 (4) | pass → **pass** (at the limit, as before) |
| Japan Trench | 33 | 0 | 97.0 % → 97.0 % | 1 → 1 (2) | pass → **pass** |
| Peru-Chile | 76 | 0 | 98.7 % → 98.7 % | 0 → 0 (3) | pass → **pass** |
| Aleutians | 59 | 5 | 89.8 % → **96.6 %** | 5 → **0** (3) | fail → **pass** |
| Tonga-Kermadec | 34 | 1 | 73.5 % → 73.5 % | 3 → 3 (2) | fail → **fail** (left out of the release; below) |
| Cascadia | 0 | 0 | none | none | not evaluable → not evaluable (accepted unchecked; below) |

- **No passing zone's verdict changed.** In Kuril-Kamchatka, Japan Trench and Peru-Chile every field of the output is
  identical to the original file. The only additions are the rule's description, the count of censored rows (0) and,
  for Kuril-Kamchatka, a `verdict` key. So the re-runs also reproduce the original runs exactly from another commit,
  and Kuril-Kamchatka's on another box.
- **The Aleutians pass with the rule.** The five Simeonof DART rows move from PIT 0 to:

  | DART | Model 5 / 50 / 95 % (m) | Share of draws below 0.005 m | PIT |
  |---|---|---|---|
  | 21414 | 0.0024 / 0.0046 / 0.0085 | 0.601 | 0.300 |
  | 46413 | 0.0031 / 0.0061 / 0.0116 | 0.324 | 0.162 |
  | 46408 | 0.0042 / 0.0094 / 0.0195 | 0.113 | 0.057 |
  | 46415 | 0.0046 / 0.0140 / 0.0312 | 0.072 | 0.036 |
  | 46409 | 0.0053 / 0.0142 / 0.0314 | 0.040 | **0.020** (below the band, inside the hard band) |

  Two observations are below the band: DART 46409 above, and 2014 Rat Islands at Kahului (PIT 0.013, unchanged; a
  non-interface event). None is outside the hard band. Every reported subset now passes too: Hawaii 38, 97.4 %, 0 (2);
  DARTs 21, 95.2 %, 0 (2); interface events only 38, 97.4 %, 0 (2); cause code 1 only 55, 96.4 %, 0 (3). The
  unconditional counts are unchanged (9.12 / 4.74 / 1.31 expected events at 0.1 / 0.3 / 1 m, against 11 / 5 / 2).
- **How much the pass rests on the rule.** Option B (zero heights as missing) would also have passed: 54
  observations, 98.1 % in band, 0 outside (the diagnostic in "Aleutians: fail"). Under the earlier rule it fails.
  The pass rests on not scoring a 0.0 m height as an exact zero; the two treatments of that agree.
- **Tonga-Kermadec still fails.** DART 46407 (2009 Samoa) moves from PIT 0 to 0.0045: 0.9 % of its draws are below
  0.005 m, so it stays outside the hard band. DART 32401's zero height has no receiver within 50 km and was never
  scored. Nothing else moves.

## Maintainer's decisions on M3 (2026-12-21)

- **Aleutians: option A**, above. The zone passes with the rule, so it gets its catalogue and the nesting to 160k, like
  Japan Trench and Peru-Chile (`docs/v2/catalogue.md`, "M3 zones"). It is a held-out zone.
- **Tonga-Kermadec: left out of the release.** No catalogue and no season. It is **deferred until after the release**.
  The revisit covers:
  - a minimum-data rule for site factors (Honolulu's f_g = 0.66 comes from 2 hindcast pairs; options A and B in
    "Decisions for the maintainer" above);
  - outer-rise sources, which need new Green's functions: 2009 Samoa, two of the three observations outside the hard
    band, is outer-rise normal faulting and the zone's bases are interface only.
- **Cascadia: option A.** Its prior is accepted on the family's evidence: the same laws pass at Kuril-Kamchatka,
  Japan Trench, Peru-Chile and (with the rule) the Aleutians. **Cascadia's prior is unchecked against its own
  record**: the NCEI record has no tsunami from an earthquake of magnitude 7.5 or more within 100 km of the zone since
  1952, so no gate could run. It gets its catalogue and the nesting to 160k, and is a training zone.
- **Both readings confirmed:**
  - the zone parameters are each zone's fault basis and historical record, with one magnitude law for every zone (no
    per-zone fit of β or the corner magnitude);
  - the record's earthquake cause is NCEI cause codes 1 and 3.
- **Release seasons:** Kuril-Kamchatka, Japan Trench, Cascadia and Peru-Chile, plus the Aleutians.
