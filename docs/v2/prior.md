# V2 Tier-1 prior: Kuril-Kamchatka (M2)

The distribution that Tier-1 episodes are drawn from (PLAN decision 8: truth comes from the continuous prior), on the
unit sources of `docs/v2/faults.md`. Code: `src/tsunamisim_v2/prior.py`; parameters:
`data/v2/prior/kuril_kamchatka.json` (`prior_version` `v2-prior-kk-0.1`); gate runner: `scripts/v2_prior.py`.

## Status

**Gate: fail** at 8′ on the 7-row store (`data/v2/prior/kuril_kamchatka_pacific_4m_c2_36h_predictive.json`): 1,000
conditional draws for each of 20 events, 65 s. The 4′ 14-row run will repeat it.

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
efficient than a typical Mw 8.3 thrust (and than the USGS model). This was not resolved here. Without the 2006
stand-ins the gate would pass: 90 observations, 94.4 % in band, 2 outside. That is reported, not adopted. The lead
decides whether these observations stay.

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

## The draw

A scenario is a pure function of (parameters, basis, seed, index): `Prior.scenario(seed, index)` draws from its own
PCG64 stream seeded with [seed, index], so any scenario can be redrawn on its own and the same inputs give the same
bytes.

| Step | Law | Parameters (all in the params file) |
|---|---|---|
| Magnitude | Tapered Gutenberg-Richter in moment (Kagan 2002), truncated to Mw 7.5–9.3; inverse CDF by bisection | β = 0.64 (Kagan, Bird & Jackson 2010, trenches: 0.639 ± 0.024); corner Mw 9.58 (Bird & Kagan 2004, subduction), M_c = 10^(1.5 × 9.58 + 9.05) N·m |
| Length, width | Allen & Hayes (2017), interface, Table 2; independent log-normal scatter | log10 L = −2.90 + 0.63 Mw (σ 0.182); log10 W = −1.91 + 0.48 Mw up to Mw 8.75, then 2.29 (σ 0.137) |
| On the basis | n_col = round(L / 24.8 km), n_row = round(W / 24.5 km), clipped to 1–86 and 1–7; first column uniform over the positions that fit (or over those covering a given column); first row uniform | – |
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

PLAN decision 9 records σ_site = 0.56; the M2 brief (decision 11) sets 0.38. The params file uses 0.38.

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

Also reported:

- the subset without the two known non-interface events: 1994 Shikotan (intraslab) and 2007 (outer-rise normal);
- the unconditional prior's expected number of events with a Hawaii maximum ≥ 0.1, 0.3 and 1 m, against the record.

NCEI licence: public domain (NOAA NCEI Global Historical Tsunami Database, doi:10.7289/V5PN93H7). The raw API pages
are pinned by SHA-256 in `data/v2/prior/ncei_kuril_kamchatka.json` and stay under `raw/v2/ncei/`.
