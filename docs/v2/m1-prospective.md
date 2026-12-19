# M1 prospective test (decision 16): protocol

This protocol was committed on 2026-12-19, before any comparison. It was written from metadata only: no DART or
gauge record of any candidate event has been opened. The candidate screen is in
`data/v2/m1/prospective_candidates.json`.

**Outcome of the selection: one fresh event qualifies (Sand Point, 2020-10-19), fewer than three. As the lead
instructed, the test stops here for the lead's call.** Section 7 lists the options. Each is fixed here, so whichever
is chosen can run without a second look.

## 1. What is tested

Decision 16 (PLAN; `docs/v2/hindcast.md`, round 4) froze the solver and adopted two fixes, to be tested on events
that no M1 round has seen:

- the frozen solver: `v2-linear-0.2`, 4′ grid (`pacific_4m.npz`, 1905 × 2775), dt 10 s, speed factor 0.985,
  24-h runs, no Kajiura filter and no dispersion;
- (i) the cleaned-record first-wave metric (section 2);
- (ii) rule 3: match the source authors' forward model (section 3).

## 2. Metric (i), exactly

The code is the definition: `published.fw_peak_clean`, with `published.despike`, `inversion.first_wave_window` and
`inversion.best_shift`. None of these has changed since commit 525202b. In words, for one DART:

1. **Series.** The model series m is the 1-min sea surface at the DART's grid point. The observed series o is
   `metrics.dart_observed_series`. It is the DART height minus V1's tide fit on the 3 days before the origin, with
   transmission spikes dropped, averaged into 1-min bins. Minutes before the seismic coda has passed
   (distance / 3.5 km/s + 10 min) are masked.
2. **Model onset.** t_m0 is the first minute with |m| ≥ 10% of the 24-h maximum of |m|.
3. **Despike.** Sample i of o becomes missing when |o_i − med| > 5 s. Here med is the median of the finite samples
   among i − 2 … i + 2, excluding i, and s = max(0.002 m, 1.4826 × the median absolute deviation of those
   samples). At least 2 finite neighbours are needed.
4. **Window and shift.** The window is [w0, w1] = [t_m0 − 5, t_m0 + 35] min, clipped to the series. The shift L is
   the integer in [−5, 5] min that maximises the Pearson correlation of the despiked o[t + L] with m[t] over
   t ∈ [w0, w1].
   - A correlation needs at least 10 minutes where both series are finite.
   - Shifts are tried in the order 0, −1, 1, −2, 2, …, and only a strictly larger correlation replaces the best,
     so ties go to the smaller |L|.
   - The shifted window must stay inside the series.
5. **Coverage.** o_w is the despiked o over [w0 + L, w1 + L], and m_w is m over [w0, w1]. The DART is scored only
   if at least 80% of o_w is finite and at least 10 minutes are finite in both series.
6. **Baseline.** Look at the hour before the shifted window, [w0 + L − 60, w0 + L), clipped at 0. If at least 20 of
   its minutes are finite, fit a straight line to them by least squares and subtract the line's extension over
   [w0 + L, w1 + L] from o_w. Otherwise subtract o_w's mean over the minutes where both series are finite. The
   model's baseline is 0: m is not de-meaned.
7. **Ratio.** r = max |m_w| / max |o_w − baseline|, both taken over the minutes where both series are finite. A
   zero denominator leaves r undefined.

A DART counts when the hindcast metric marks it usable, exactly as in the round-4 gate. "Usable" means: at least
80% of [t_m0 − 10, t_m0 + 120] observed, an observed peak above 3 × the pre-origin noise and above 2 cm, a
roughness of at most 1.2, and a station on the Pacific side. Step 5's coverage must also hold.

The far-field arrivals and the gauges keep the round-4 definitions (section 4). Metric (i) replaces only the
first-wave peak.

## 3. Rule (ii): the authors' forward model

The settings are fixed for each source from the source's own paper or data release. They are written into the
source manifest (`data/v2/hindcast/published_sources.json`) before its run.

- **Slip models** (FSP files or subfault tables) go through Okada per subfault, as in round 4.
  - Horizontal-motion term (Tanioka & Satake 1996): on if, and only if, the authors' tsunami computation used it
    (manifest field `horizontal`, with a quote or note saying where this is stated).
  - Rupture timing: on if, and only if, the file gives per-subfault rupture times (FSP `TRUP` > 0 somewhere, with
    `RISE` as the ramp) or the paper gives a rupture front (manifest field `kinematic`). Otherwise the source is
    instantaneous. The code path is the round-4 option `--kinematic` (`hindcast.kinematic_source`).
  - Kajiura filter: off unless the authors applied one.
  - Dispersion: off. The solver is not dispersive. If the authors' forward model was dispersive, the source is
    flagged in the report; nothing is corrected for it.
- **Initial sea surfaces** are applied at t = 0 as given (`published.eta_on_grid`). There is no deformation step, no
  horizontal term and no filter.
- **Which model within a paper:** the one the authors prefer. If they state no preference, take the one inverted
  from tsunami data alone; if there is none, the joint model that includes tsunami data.

## 4. Bars (M1a, decision 10, unchanged)

| Criterion | Bar |
|---|---|
| Events with a published tsunami-constrained source | ≥ 4 |
| DART first-wave peaks within 20% (metric (i), all roles pooled) | ≥ 2/3 |
| DART first-wave median ratio (metric (i)) | 0.8–1.25 |
| Far-field (> 1500 km) arrivals within 3% of travel time | ≥ 80% |
| Gauge Aida K, leave-one-event-out site factors | 0.8–1.25 |
| Gauge Aida κ, leave-one-event-out site factors | ≤ 2.0 |

- **Arrivals.** L is the lag that maximises the normalised cross-correlation over [t_m0 − 10, t_m0 + 60] min,
  within ± 20 min. The error is −L divided by the observed travel time t_m0 + L. It counts when the correlation is
  at least 0.6 and L is not at the edge of the search range.
- **Gauges.** The pairs are gauge zones with observed H2 ≥ 0.3 m. The model's H2 is multiplied by its
  leave-one-event-out site factor (`sitefactor.loeo_factors`: gauge, else region, else global). The factors are
  fitted over every other event in the test, plus the four round-4 M1a events, whose gauges have already been seen.
  K = exp(mean ln(O/M)) and κ = exp(std ln(O/M)).
- **Roles.** A DART is in-sample if the source's authors used it and held-out if they did not, according to their
  published station list. The two roles are reported apart; the gate pools them.
- **Verdict.** The verdict is computed on the prospective events alone, not pooled with round 4. There is one clean
  run. Anything run or computed after it is labelled post-look.

## 5. Event selection

The rule was fixed before any record was opened. An event qualifies when all of E1–E5 hold.

- **E1. Size and date.** USGS ComCat preferred magnitude ≥ 7.5, origin between 2006-01-01 and 2026-12-19. The query
  was `fdsnws/event/1/query?format=geojson&starttime=2006-01-01&endtime=2026-12-19&minmagnitude=7.5`, which
  returned 111 events.
- **E2. Domain.** The epicentre is inside the 4′ grid box (latitude −62 to 65, longitude 110°E to 65°W), on the
  Pacific side, and the hypocentre is no deeper than 70 km. The Caribbean side (Honduras 2018, Jamaica 2020, Cayman
  2025, Venezuela 2026) and the Sea of Japan (Noto 2024) are left out.
- **E3. Fresh.** The event is not one of the 29 events of `data/v1/events.json`. That list holds every event any M1
  round has compared at a DART or gauge, under any source: the events of the 28 USGS models pinned in
  `data/v2/hindcast/ffm_sources.json`, the 15 events of `selection.json` and round 4's 4 M1a events. Aftershocks within 24 h of an excluded event are also left out,
  because their records overlap it (the two 2011-03-11 Tohoku aftershocks of M 7.9 and 7.7).
- **E4. Source.** There is a published, tsunami-constrained source (decision 10: its authors inverted DART and/or
  gauge waveforms for it) whose model file is public and machine-readable. Section 6 gives the bounded search.
- **E5. DART records exist.** At least 2 DART stations within 9000 km (V1's DART radius, current NDBC positions)
  have a data file for the event's year in the NDBC historical index, or for its month in the 2026 monthly
  listings. Only file names were read.

Which DARTs and gauges are compared, once an event qualifies:

- **DARTs:** every DART within 9000 km with data, fetched with V1's DART code (imported, not edited).
- **Gauges:** V1's sea-level pipeline on the existing zones (`data/v1/zones.json`).

## 6. Candidates (metadata only)

**The source search** covered SRCMOD, Zenodo and USGS ScienceBase, with public pages, the build User-Agent and no
login. The queries are listed in the JSON.

- **SRCMOD** (archived all-events listing). For the fresh Pacific events, all of its models are USGS's (Hayes 2017)
  except: Kuril 2007 (Ji; Sladen), Solomon 2007 (Ji), Tocopilla 2007 (Béjar-Pizarro ×3, Motagh, Zeng, Sladen, Ji),
  Vanuatu 2009 (Sladen), Costa Rica 2012 (Liu, López, Yue) and Chiapas 2017 (Okuwaki). Their model pages list only
  teleseismic, GPS, InSAR or strong-motion data. None is tsunami-constrained.
- **Zenodo and ScienceBase:** one fresh event has a tsunami-constrained public model, Sand Point 2020. A Chiloé 2016
  model was also found; it is geodetic.

The table below lists every event that passes E1–E3 (33 events). Water depth is the 4′ grid's depth at the
epicentre; negative means land.

| Date | Event | ComCat id | M | Depth km | USGS finite fault | Water depth at epicentre, m | DARTs with files (≤ 9000 km) | Tsunami-constrained public source |
|---|---|---|---:|---:|---|---:|---:|---|
| 2006-04-20 | Koryak | `usp000ef1h` | 7.6 | 22 | yes | −86 | 21 | none found |
| 2006-05-03 | Tonga | `usp000eg5g` | 8.0 | 55 | yes | 2370 | 17 | none found |
| 2007-01-13 | Kuril | `usp000f2ab` | 8.1 | 10 | yes | 6699 | 23 | none found |
| 2007-01-21 | Molucca Sea | `usp000f34b` | 7.5 | 22 | yes | 1162 | 15 | none found |
| 2007-04-01 | Solomon | `usp000f83m` | 8.1 | 24 | yes | 1561 | 17 | none found |
| 2007-11-14 | Tocopilla | `usp000fshy` | 7.7 | 40 | yes | −1465 | 13 | none found |
| 2009-01-03 | Manokwari | `usp000gs2d` | 7.7 | 17 | yes | 240 | 27 | none found |
| 2009-03-19 | Tonga | `usp000gv5p` | 7.6 | 31 | yes | 9924 | 32 | none found |
| 2009-07-15 | Fiordland | `usp000gz8j` | 7.8 | 12 | yes | −44 | 17 | none found |
| 2009-10-07 | Vanuatu | `usp000h2g9` | 7.7 | 45 | yes | 482 | 29 | none found |
| 2009-10-07 | Vanuatu (second shock) | `usp000h2gd` | 7.8 | 35 | no | 3280 | 30 | none found |
| 2011-07-06 | Kermadec | `usp000j48h` | 7.6 | 17 | yes | 7725 | 27 | none found |
| 2012-08-31 | Philippines | `usp000jr83` | 7.6 | 28 | yes | 7561 | 32 | none found |
| 2012-09-05 | Costa Rica | `usp000jrsw` | 7.6 | 35 | yes | −111 | 24 | none found |
| 2013-01-05 | Craig, Alaska | `ak0138esnzr` | 7.5 | 9 | yes | 1933 | 34 | none found |
| 2014-04-12 | Solomon | `usc000phx5` | 7.6 | 23 | yes | 7246 | 32 | none found |
| 2014-04-19 | Bougainville | `usb000pr89` | 7.5 | 43 | yes | 384 | 32 | none found |
| 2015-03-29 | New Britain | `us10001rvu` | 7.5 | 41 | yes | 2972 | 33 | none found |
| 2015-05-05 | New Britain | `us20002bnf` | 7.5 | 55 | yes | −393 | 32 | none found |
| 2016-12-08 | Solomon | `us20007z80` | 7.8 | 40 | yes | 4149 | 32 | none found |
| 2016-12-25 | Chiloé | `us10007mn3` | 7.6 | 38 | yes | 52 | 20 | none found |
| 2017-07-17 | Komandorski | `us20009x42` | 7.7 | 10 | yes | 4195 | 42 | none found |
| 2017-09-08 | Tehuantepec | `us2000ahv0` | 8.2 | 47 | yes | 188 | 31 | none found |
| 2018-01-23 | Gulf of Alaska | `us2000cmy3` | 7.9 | 14 | yes | 4434 | 40 | none found |
| 2018-02-25 | Tari | `us2000d7q6` | 7.5 | 25 | yes | −1908 | 32 | none found |
| 2018-09-28 | Palu | `us1000h3p4` | 7.5 | 20 | yes | −60 | 28 | none found |
| 2018-12-05 | New Caledonia | `us1000i2gt` | 7.5 | 10 | yes | 5946 | 24 | none found |
| 2019-05-14 | New Ireland | `us70003kyy` | 7.6 | 10 | yes | 814 | 34 | none found |
| 2020-03-25 | Kuril | `us70008fi4` | 7.5 | 58 | yes | 7526 | 38 | none found |
| **2020-10-19** | **Sand Point** | `us6000c9hg` | 7.6 | 28 | yes | 74 | 40 | **Santellanes et al. 2024, H0** |
| 2023-05-19 | Loyalty Islands | `us6000kd0n` | 7.7 | 18 | yes | 3937 | 24 | none found |
| 2026-08-14 | Flores Sea | `us6000tkt2` | 7.8 | 10 | yes | 1354 | 20 | none found |
| 2026-10-09 | Panama | `us6000u18k` | 7.7 | 10 | yes | −530 | 22 | none found |

**The qualifying event: Sand Point, 2020-10-19, Mw 7.6** (strike-slip mainshock, with a tsunami larger than
expected).

- **Source:** Santellanes, Goldberg, Koch, Melgar, Yeck, Crowell and Lin (2024), "An unexplained tsunami: Was there
  megathrust slip during the 2020 Mw7.6 Sand Point, Alaska, earthquake?", Seismica 3(2),
  doi:10.26443/seismica.v3i2.1336.
- **Data release:** USGS, doi:10.5066/P9G8ODEH. Licence CC0-1.0.
- **Model (by rule (ii)'s choice):** `Hydrodynamic_Inversion_H0.txt`, the initial sea surface of the water-level
  inversion (5,190,111 bytes; ScienceBase MD5 `aee9f28c…`; the SHA-256 is pinned on fetch).
  - Rule (ii): an initial sea surface at t = 0, no horizontal term, no filter. The release names GeoClaw as the
    authors' forward model. Whether they used its dispersive option must be read from the paper before any run; if
    they did, the source is flagged (section 3).
- **In-sample stations** (from Table S1, which is open): DARTs 46402, 46409 and 46414; gauges King Cove and Sand
  Point. DART 46403 is listed as not used.
- **Other models** in the release: static S1a, S1b, S2a and S2b, and kinematic K1–K3; Table S1 marks DARTs for all of
  them.
- **Alternative source:** Grapenthin et al. 2024 (Zenodo 10.5281/zenodo.13395583, CC-BY-4.0) provides sea-bottom
  displacement grids for a triggered-megathrust model. It is a forward test, not a waveform inversion, so it does
  not count.

**USGS finite-fault models** exist for 32 of the 33 fresh events. They are public domain, but they are teleseismic
inversions, not tsunami-constrained, so they fail E4.

**Iquique with an open station list** (decision 16, item 4): none found. SRCMOD holds Hayes (teleseismic) and Wei
(teleseismic, 91 stations); Zenodo holds only Zhou et al. 2019, which is already used.

## 7. The lead's call: the options (none run)

**A. Run Sand Point alone as an informational check.** One event cannot meet the ≥ 4-event bar, so this gives no
verdict, only a first out-of-sample look at metric (i) and rule (ii).

- Cost: one 4′ run (about 28 min at 4 threads), DART data for one event, and gauges if the existing zones saw the
  wave.
- Caveat: the tsunami was small in the far field, so many DARTs may fail the usability test.

**B. Read "published finite-fault model whose file is public" literally and use USGS's models.** The pool is 32
events, or 24 if only offshore epicentres are kept (both lists are in the JSON: `usgs_line`,
`usgs_line_offshore`).

- Rule (ii) for a USGS FSP: TRUP/RISE timing on, no horizontal term, no filter, no dispersion.
- Bar 1 fails by definition. M1b on the cleaned metric predicts about a third within 20% for megathrust events
  (raw USGS: 23 of 70). This would measure USGS source error, which M1b already measures. It would not test the
  solver.
- Cost: about 32 runs of 28 min each at 4 threads, which is about 3 h at 5 at a time beside the M2 jobs, plus DART
  and gauge data for 32 events.

**C. Wait and re-run the selection as models appear.** The rule stays as written; Flores and Panama 2026 are recent.
The selection is rerun from `data/v2/m1/prospective_candidates.json` with a fresh source search.

**D. Relax "fresh"** to admit events compared before only under USGS or inverted sources. This does not help: the
round-4 search found no machine-readable, tsunami-constrained models for those events (Kuril 2006/2007, Illapel,
Samoa, Chignik, Simeonof, Haida Gwaii; `docs/v2/hindcast.md`, "Sources").

**Two constraints for any run:**

- **Gauge truth for new events.** V1's pipeline (`fetch_sealevel.py`, `build_truth.py`) writes to `data/v1`, which
  V2 work may not edit. A run would import it with V2 output paths (`raw/` for records, a small derived file in
  `data/v2`), or the lead decides otherwise.
- **Size.** V1 keeps about 3.5 MB per event. A prospective run would commit only per-station metrics and the source
  file to `data/v2` (tens of kB per event; Sand Point's H0 is 5.2 MB). Raw records stay in `raw/`.

## 8. Addendum (2026-12-19): the lead's call, fixed before any run

The lead chose on 2026-12-19:

- **A:** run Sand Point, informational only.
- **C:** defer the M1a solver test until at least 4 fresh, public, tsunami-constrained sources exist. M1a stays failed
  as written, and the solver stays frozen (decision 16).
- **B, reframed:** a prospective check of the USGS-source error that M1b measured. It is not an M1a gate.

This addendum was committed before any run and before any DART or gauge record of these events was opened. The code
is `scripts/v2_m1p.py`.

### 8.1 Option A: Sand Point 2020 from H0

- **Source file.** H0 is bundled under `data/v2/published/2020-10-19-sand-point/santellanes2024/` (5,190,111 bytes,
  SHA-256 `4e618fa5cf6c…`). Its manifest entry in `published_sources.json` has role `prospective`, which the M1a
  commands skip.
  - The file header says column 3 is the sea-surface elevation, on a 428 × 428 grid; the inversion's basis was 2D
    Gaussians of 5 km standard deviation.
  - Peak +1.41 m, trough −1.19 m.
- **Run and scoring:** as sections 2–4. The source is an initial sea surface on the 4′ grid, run for 24 h. DART roles
  come from Table S1. Gauge site factors are leave-one-event-out, fitted over the other prospective events plus round
  4's four events.
- **Report:** the six bars' values, with no verdict. One event cannot meet the 4-event bar.
- **Rule (ii) flag:** the release does not say whether the authors used GeoClaw's dispersive option.

### 8.2 Option B: a prospective check of M1b's USGS-source error

**Purpose.** M1b (cleaned metric, raw USGS line) measured how far USGS finite-fault models put the first wave at
held-out DARTs. That number feeds the oracle's error layer for released solutions. This check asks whether it holds
on events nobody has compared.

**Events.** The 24 fresh events with a USGS finite fault and an offshore epicentre (`usgs_line_offshore` in
`data/v2/m1/prospective_candidates.json`). Their USGS products are pinned in
`data/v2/m1/prospective/ffm_sources.json` (fetched 2026-12-19).

- **Megathrust**, by M1b's rule (the USGS model's slip-weighted mean rake within 30° of 90°): 11 events.
  - Tonga 2006 and 2009, Molucca Sea 2007, Solomon 2007, Vanuatu 2009, Philippines 2012, Bougainville 2014, New
    Britain 2015, Chiloé 2016, Kuril 2020, Flores Sea 2026.
- **Other** (reported apart): 13 events.
  - Kuril 2007 (rake −106°), Manokwari 2009, Kermadec 2011, Craig 2013, Solomon 2014 and 2016, Komandorski 2017,
    Tehuantepec 2017, Gulf of Alaska 2018, New Caledonia 2018, New Ireland 2019, Sand Point 2020 (172°), Loyalty
    2023.
  - Each event's rake is in `data/v2/m1/prospective/events.json`.

**Forward model: exactly M1b's raw USGS line.** Static Okada uplift from the pinned USGS FSP, with no horizontal term,
no Kajiura filter and no rupture timing; 4′ grid, speed factor 0.985, 24 h. This is the code path of
`scripts/v2_m1.py raw`, tag `pacific_4m_sf0.985`.

- This replaces section 7's note for option B (TRUP/RISE timing on). A check of an error model must use the forward
  model whose error it measured.
- The Tier-1 truth is instantaneous too (decision 16).

**DARTs.**

- **Primary line, built like M1b's held-out set:**
  - only events with at least 2 usable DARTs count;
  - the earliest usable DARTs that round 3 would have inverted on are left out (`v2_m1.py select`'s rule: 3 if 6 or
    more are usable, 2 if 3–5, 1 if 2);
  - every other usable DART counts.
- **Secondary line:** all usable DARTs. It is reported but does not decide anything.

**Metric.**

- Metric (i): `fwc_ratio`, counted when the DART is usable and step 5's coverage holds.
- The SNR ≥ 10 subset is reported alongside: the cleaned first-wave observed peak is at least 10 × the pre-origin
  noise σ.

**Predictions** (M1b, cleaned metric, raw USGS line, 15 events; `data/v2/m1/prospective/calibration_bands.json`):

| Group | DARTs | n (events) | Median | σ_ln | σ between events | σ within an event | Within 20% |
|---|---|---:|---:|---:|---:|---:|---:|
| Megathrust | all | 70 (11) | 0.84 | 0.62 | 0.47 | 0.45 | 33% |
| Megathrust | SNR ≥ 10 | 31 (6) | 0.95 | 0.63 | 0.93 | 0.30 | 39% |
| All | all | 80 (15) | 0.83 | 0.73 | 0.99 | 0.43 | 34% |
| Other | all | 10 (4) | 0.76 | 1.15 | 1.50 | 0.12 | 40% |

M1b's "other" events have no DART with SNR ≥ 10, so there is no prediction for that subset.

**Acceptance bands.** These are the 5th–95th percentiles of M1b's statistic over a bootstrap that draws M1b's events
with replacement, all DARTs of a drawn event together. There were 10,000 draws with seed 20261219, computed before
the run.

| Group | DARTs | Median, band | σ_ln, band | Within 20%, band (reported only) |
|---|---|---|---|---|
| **Megathrust** | **all** | **0.719–1.205** | **0.421–0.761** | 0.175–0.455 |
| Megathrust | SNR ≥ 10 | 0.538–1.491 | 0.378–0.951 | 0.000–0.611 |
| All | all | 0.719–0.982 | 0.506–0.931 | 0.189–0.458 |
| Other | all | 0.056–0.816 | 0.239–1.460 | 0.000–0.600 |

**Decision rule.**

- The decision is made on the megathrust group, primary line, all DARTs.
- **The calibration holds** if the prospective median ratio and σ_ln are both inside their bands.
- **Otherwise it is revised** by pooling M1b's events with the prospective ones, and the prospective events are
  labelled as used.
- The other rows (all events, other events, the SNR ≥ 10 subset, σ between and within events, the share within 20%)
  are reported against their predictions. They decide nothing.

**Caveat, recorded before the run.** The bands cover only the uncertainty of M1b's own estimate. The prospective set
has its own sampling noise: 11 megathrust events, fewer once events without 2 usable DARTs drop out. So the rule
will say "revise" more often than 1 time in 10, even when the error model is right.

- For information, the score also reports the same bootstrap with as many events drawn from M1b as the prospective
  line actually has. This includes that noise. It is not the decision rule.

**Gauges (informational).** Aida K and κ, with leave-one-event-out factors fitted over the prospective USGS runs plus
round 4's M1a events.

There is one clean run. Anything after it is labelled post-look.

### 8.3 Watch list for the deferred M1a test (option C)

The M1a test runs when at least 4 fresh events have a public, machine-readable, tsunami-constrained source.

| Event | ComCat id | Status on 2026-12-19 |
|---|---|---|
| Sand Point 2020, Mw 7.6 | `us6000c9hg` | qualifies (Santellanes et al. 2024, H0); option A |
| Flores Sea 2026-08-14, Mw 7.8 | `us6000tkt2` | recent; only USGS's model so far |
| Panama 2026-10-09, Mw 7.7 | `us6000u18k` | recent; only USGS's model so far (epicentre on land at 4′) |
| Kuril 2007-01-13, Mw 8.1 | `usp000f2ab` | a tsunami-waveform inversion is published (Fujii & Satake 2008); no public model file found |
| Tehuantepec 2017-09-08, Mw 8.2 | `us2000ahv0` | tsunami studies of DART and gauge records exist; no public tsunami-constrained model file found |
| Solomon 2007-04-01, Mw 8.1 | `usp000f83m` | SRCMOD has teleseismic models only |
| Loyalty Islands 2023-05-19, Mw 7.7 | `us6000kd0n` | no published tsunami-constrained model found |

When a source appears, its event is rescreened with E1–E5 (section 5), from metadata only, before anything is
compared. The test then runs once, under sections 2–4.

### 8.4 Data paths

- **V1's code, unedited.** `fetch_dart.py`, `fetch_sealevel.py`, `build_travel_times.py` and `build_truth.py` are
  imported and pointed at a V1-layout root, `raw/v2/m1p/v1root/` (git-ignored). It holds DART records, gauge records
  and travel times. `data/v1` is not touched.
- **Committed:** each event's gauge truth is copied to `data/v2/m1/truth/<event>/truth.json`.
- **One difference from V1:** the truth's tide fits pool the prospective events' records, not V1's 29 events.

## 9. Results of the one clean run (2026-12-19)

The run used the code of the addendum commit (`5b3c479`). It ran on the box on 2026-12-19: data from 05:35Z, the 25
runs from 06:31Z to 07:26Z (24 USGS runs plus H0, 4′, each about 14 min). It was scored once at 07:26Z. A second
scoring at `2812ba7` added the decision rule's revision and the post-look flags (9.4); the verdict rows are
unchanged. Results: `data/v2/m1/prospective/results.json`; gauge truth: `data/v2/m1/truth/`.

### 9.1 Data

- **DART records:** 535 within 9000 km for the 24 events; 172 have event-mode (1-min or 15-s) data. The others
  have only NDBC's 15-min standard mode: these Mw 7.5–8 events did not trigger distant buoys. V1's 29 events had
  event-mode data in a similar share (264 of 674), so this is not a fetch fault.
- **Usable DARTs** (the hindcast metric, unchanged): 44 of 535. Of the rest, 331 had too few samples in the window,
  72 had a modelled signal below 1 mm (Flores Sea and Sand Point mostly), 48 were outside the grid, 25 were below
  the noise floor, 11 were in the Indian Ocean and 4 were noise-dominated.
- **Events with at least 2 usable DARTs:** 12 of 24. Only 3 of the 11 megathrust events qualify (Tonga 2009, New
  Britain 2015, Kuril 2020), with 2 usable DARTs each. Leaving out round 3's inversion DART keeps 1 DART per event.
- **Gauges:** 1,215 gauge records; truth for all 24 events. Most zones stay below H2 = 0.3 m.

### 9.2 Option B: the calibration check

**Verdict, by the committed rule: revised.** On the decision row (megathrust, primary line, all DARTs) the median
ratio is outside its band; σ_ln is inside.

| Row | n (events) | Median | Band | σ_ln | Band | Inside both |
|---|---:|---:|---|---:|---|---|
| **Megathrust, primary, all DARTs** | **3 (3)** | **0.51** | **0.72–1.20** | **0.44** | **0.42–0.76** | **no** |
| Megathrust, primary, SNR ≥ 10 | 0 | – | 0.54–1.49 | – | 0.38–0.95 | – |
| Other, primary, all DARTs | 16 (9) | 0.68 | 0.06–0.82 | 1.93 | 0.24–1.46 | no |
| All, primary, all DARTs | 19 (12) | 0.51 | 0.72–0.98 | 1.77 | 0.51–0.93 | no |

**What stands behind it.** The decision row has 3 DARTs, one per event, and two of them are at noise level:

- Tonga 2009, 51425: ratio 0.51; observed first-wave peak 3 mm against a noise σ of 6 mm.
- New Britain 2015, 52406: ratio 0.28; 13 mm against 13 mm.
- Kuril 2020, 21419: ratio 0.67; 15 mm against 6 mm.

The SNR ≥ 10 subset is empty. The informational predictive band at 3 events (M1b's bootstrap drawing 3 events) is
0.56–1.39 for the median: 0.51 is just outside it too.

**The revision (the rule: pool M1b's held-out rows with the prospective primary line; the prospective events are now
labelled used):**

| Megathrust, all DARTs | n (events) | Median | σ_ln | σ between | σ within | Within 20% |
|---|---:|---:|---:|---:|---:|---:|
| M1b (the prediction) | 70 (11) | 0.84 | 0.62 | 0.47 | 0.45 | 33% |
| **Revised (pooled)** | **73 (14)** | **0.83** | **0.62** | **0.44** | **0.45** | **32%** |
| SNR ≥ 10, revised | 31 (6) | 0.95 | 0.63 | 0.93 | 0.30 | 39% |

The revision changes almost nothing, because only 3 DARTs are added. For the oracle's released-solution error
layer: event factor median 0.83 (was 0.84), σ between events 0.44 (was 0.47), σ within 0.45 (unchanged). The
prospective set was too thin to test the calibration; it neither confirms nor refutes it.

**Secondary line, all usable DARTs (decides nothing):**

| Group | n (events) | Median | σ_ln | σ between | σ within | Within 20% |
|---|---:|---:|---:|---:|---:|---:|
| Megathrust | 8 (5) | 0.57 | 0.58 | 0.50 | 0.34 | 13% |
| Other | 35 (11) | 1.05 | 1.55 | 1.08 | 1.18 | 26% |
| All | 43 (16) | 0.83 | 1.42 | 0.79 | 1.12 | 23% |

The 8 megathrust DARTs have observed first-wave peaks of 3–41 mm. They lean the same way as M1b (the USGS model is
low), more strongly.

**Gauges (informational):** 7 zone pairs reach H2 ≥ 0.3 m. Aida K 1.68 and κ 2.35 with leave-one-event-out factors;
K 6.13 uncorrected.

### 9.3 Option A: Sand Point 2020 from H0 (informational, n = 1, no verdict)

| Bar | Value | Bar | Note |
|---|---:|---|---|
| Events | 1 | ≥ 4 | cannot pass |
| DART first-wave within 20% | 2/3 | ≥ 2/3 | both inside are in-sample |
| DART first-wave median | 0.82 | 0.8–1.25 | |
| Far-field arrivals within 3% | – | ≥ 0.8 | no usable DART beyond 1500 km |
| Gauge Aida K | 1.62 | 0.8–1.25 | one zone (Kahului) reaches 0.3 m |
| Gauge Aida κ | 1.00 | ≤ 2.0 | one zone |

- The two DARTs inside 20% are 46402 (0.82) and 46414 (0.86), both of which the authors inverted. The USGS model
  gives 0.23 and 0.27 there.
- The only held-out DART, 46413 (0.008), is a corrupted record (9.4). So there is no held-out evidence at all.
- Nothing about the solver's skill can be read from this run.

### 9.4 Post-look flags (found after the run; not part of the protocol)

Two observed records carry artifacts that the metric's despike (5 robust σ over ±2 neighbours) does not remove:

- **Sand Point 2020, DART 46413:** NDBC's event-mode record has multi-metre spikes on consecutive samples (65
  flagged by the fetch). The first-wave peak reads 1.2–2.6 m at 1248 km.
- **Kuril 2007, DART 52403:** one 15-s sample is 0.10 m high at the trigger (minute 356). The rest of the window is
  smooth, so the first-wave peak is that one sample.

Both are in the "other" group and on the primary line, and they are the whole "other, SNR ≥ 10" subset. They do not
touch the decision row or the megathrust revision. Without them:

- other, primary line: σ_ln 1.00 (with them 1.93);
- all events pooled: σ_ln 0.76 (with them 1.04).

A despike that catches these would be a new metric version, so it is not applied here.

### 9.5 Lessons for the next prospective test

- **Screen on DART event-mode coverage.** Most fresh Mw 7.5–8 events trigger few DARTs. The section 5 screen used
  event metadata only, and 12 of the 24 events had fewer than 2 usable DARTs. NDBC publishes each buoy's mode and
  trigger times, so the screen can check event-mode coverage from metadata before anything is compared.
- **Tide fits:** the truth's tide fits pooled the prospective events (8.4), not V1's 29 events.
- **The deferred M1a test (option C):** the watch list in 8.3 is unchanged by this run.
