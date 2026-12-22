# V2 M2: the real-world components (real days, DART emulator, magnitude stream)

Three M2 components tie synthetic episodes to how the real observing system behaves. Each has a gate in
`docs/v2/PLAN.md` (M2 table). This page covers what each one does, how it was fitted, the gate result, the data
pins and their licences, and the choices left for review.

| Component | Code | Script | Pinned data | Gate |
|---|---|---|---|---|
| Real days | `src/tsunamisim_v2/realday.py` | `scripts/v2_fetch_realdays.py` | `data/v2/realdays/` | **fail** (noise whiteness) |
| DART emulator | `src/tsunamisim_v2/dartsim.py` | `scripts/v2_dartsim_gate.py` | `data/v2/dartsim/` | **fail** (72% within ±1 min, gate 90%) |
| Magnitude stream | `src/tsunamisim_v2/magstream.py` | `scripts/v2_fit_magstream.py` | `data/v2/magstream/` | **fail** on 3 of 9 checks |

All three reuse V1's code paths: the fetchers (`scripts/fetch_dart.py`, `fetch_sealevel.py`, `fetch_comcat.py`:
URLs, User-Agent, caching, file naming, parsing), V1's gauge builder (`fetch_sealevel.gauge_series`), and V1's DART
parser, cleaner, episode finder, tide fit and release model (`tsunamisim_core.dart`). Every output is a
deterministic function of its inputs and seeds. Re-running a stage gives the same bytes.

Raw downloads live under `raw/v2/` (git-ignored). Only small manifests, parameters and gate reports are pinned.

## 1. Real days

### The pool

73 blocks of 5 consecutive days (365 anchor days), 2016–2025, seed 20160101 (`data/v2/realdays/pool.json`).

- Each year gets 7 blocks. Three more go to years drawn by the seed (2019, 2022, 2025 get 8).
- Block starts are uniform within the year.
- A block is rejected if its data span (7 days before to 7 days after the block start) holds any ComCat M ≥ 7
  earthquake, of any depth, anywhere. There are 179 such quakes; the list is pinned in `pool.json`.
- Block starts are at least 15 days apart, so data spans never overlap.

Blocks rather than 365 independent days keep the IOC volume down. IOC serves no gzip and sends about 100 kB per
station-day. One 14-day request per station and block serves five anchor days.

### Stations

`data/v2/realdays/stations.json` lists 41 DARTs and 62 gauges.

- **DARTs.** Every Pacific NDBC DART (WMO blocks 21, 32, 43, 46, 51, 52, 54, 55, 56) with a historical yearly
  file in 2016–2025 and a deployment position (NCEI) or current position (NDBC) within 9,000 km of the nearest
  zone point. That is V1's radius, measured from six points along the Kuril-Kamchatka trench.
- **Gauges.** The scored gauge of every V1 forecast zone (46), plus V1's 16 extra gauges.

### Data spans per block (days from the block start)

| Source | Span | Notes |
|---|---|---|
| IOC | −7 to +7 | V1's agent tide needs 7 days before each origin |
| CO-OPS 1-min | −1 to +7 | In 3-day chunks. 6-min fallback where a chunk has no data |
| CO-OPS predictions | −2 to +7 | 6-min, which V1 interpolates with a cubic spline |
| DART | −3 to +6 | V1's NDBC yearly files |

### What a block stores

`raw/v2/realdays/blocks/<block>.npz` and `.json` hold:

- Each gauge's outage mask per anchor day: packed bits of finite `raw` on V1's grid, origin − 24 h to origin + 36 h,
  with the origin at 12:00 UTC.
- Each DART's 15-min availability over the block span.
- Each DART's event-mode history, from V1's `event_mode_episodes`: episodes, triggers, and retrieved 15-s and 1-min
  blocks.

A real day's gauge record goes through V1's own builder, `fetch_sealevel.gauge_series`, on that block's downloads.
The real day therefore carries V1's `raw` and `tide_agent` with its real gaps.

### Noise

Decision 4 says real noise windows come from the same sensors on the anchor day. A synthetic gauge record is the
real day's raw record plus the signal. A synthetic DART 15-min record is the real day's 15-min record plus the
signal.

AR(2) is the fallback. It covers the DART 1-min and 15-s event-mode samples, which no anchor day has. It is fitted
per station on V1's real 1-min data (section 2) and flagged.

### Native quantum (red-team finding 3, 2026-12-21)

Some real gauges report whole centimetres: IOC's ioc:petr (Petropavlovsk) and ioc:tumc2 among the pool's gauges
(10 of 350 gauge records in m2r1's six local episodes; 834 of 28,928 in 500 m2r1 episodes). Adding a millimetre
signal to them made the values leave the 1-cm lattice exactly when the tsunami arrived: 0.41 of post-origin samples
stayed on the lattice in m2r1, against 1.00 in every V1 record (41 gauges).

The generator reads each record's native quantum q from its pre-origin samples, as the file shows them
(`realday.native_quantum`). q is the coarsest of 1 cm and 1 mm that holds at least 99% of the finite samples, so a
few despiked values do not matter.

Round 1 added the signal rounded to that lattice. That kept the records on the lattice, but it made the integrated
oracle inexact, because its filter needs a signal linear in the latent.

Since round 2 (option B, generator v2-season-7), the generator does three things:
- it de-quantises the whole record, before and after the origin, with uniform noise across one native cell
  (`realday.dither`: U(−q/2, q/2), seeded by season, seed, episode index and gauge, so it is independent of the
  scenario);
- it adds the unrounded signal;
- it writes the file to the millimetre, as every gauge file is.

Effects:
- A 1-cm record no longer sits on the 1-cm lattice, before or after the origin: Petropavlovsk now looks like a
  1-mm record with 1-cm-cell noise.
- A 1-mm record gets dither within its own millimetre.
- The oracle reads every gauge the same way (file − signal, noise fitted on the dithered pre-origin record). It is
  exact up to the file's millimetre rounding: at most 0.36 nats per 2 h in the measured cases, within noise.

The figures, and why no Sheppard term is added, are in `docs/v2/oracle.md` ("Native quantum at gauges").

**Hawaii 1-min (finding 14): not available.** Hilo (1617760) and Kahului (1615680) are 6-min in some episodes
because CO-OPS has no 1-minute data for those blocks: the `one_minute_water_level` product answers "No data was
found. This product may not be offered at this station at the requested time." for every 3-day chunk of 7 of the
73 blocks at Hilo (2019-03 to 2019-11) and 16 at Kahului (2016-02, 2018-04 to 2019-11); Kawaihae (1617433) lacks 3
blocks. Re-queried on 2026-12-21: the same answer. The pool keeps the 6-min fallback for those blocks; the
alternative is to treat them as outages (no record) instead. Round 2 keeps them at 6 min, as the real centre would
have them.

### Gate: noise-model whiteness

The gate fits AR(2) per station-day and runs Ljung-Box on held-out windows (`noise_gate.json`, definition inside).

- **Gauges.** AR(2) on raw − `tide_agent` over the 24 h before the origin. Four held-out 6-h windows after the
  origin, 20 lags.
- **DARTs.** AR(2) on the 15-min residual against V1's DART tide fit over the 3 days before. Held out: the next
  24 h, 10 lags.
- **Pass:** at most 10% of windows rejected at 5%.

**Result: fail, for both station types and by a wide margin.** The numbers below are interim: 23 of 73 blocks,
the ones whose downloads had finished. The IOC fetch is rate-limited to 2 requests at a time and was still running
when this was written. `noise_gate.json` and `manifest.json` carry a `partial` marker until the full build rewrites
them.

| Station type | Station-days | Windows tested | Rejected at 5% | One-step 90% interval coverage (info) |
|---|---|---|---|---|
| Gauges (1-min) | 6,687 (1,377 skipped: 6-min sensors or < 90% coverage) | 20,275 | **94.2%** | 0.866 |
| DARTs (15-min) | 2,978 (214 skipped) | 2,764 | **98.8%** | 0.632 |

The first block alone gave the same picture (gauges 94.9%, DARTs 98.5%). So did the V1 event records before the
pool existed:

- 1,271 gauge station-windows, AR(2) fitted on 12 h, tested on the next 12 h: 99.3% rejected;
- AR(10): 99.6%; AR(20): 94.9%; AR(40): 94.2%;
- AR(2) fitted in sample: 97.8%;
- a 121-min high-pass followed by AR(10): 95.2%.

Residual sea level at 1 min holds seiches, infragravity waves and weather. These are coloured and not stationary
from one day to the next, so no low-order AR whitens them at 20 lags. For DARTs, the 15-min residual against a
3-day, 5-constituent tide fit keeps unresolved tide.

The gauge one-step predictive interval is close to nominal (0.87 against 0.90). The DART one is not (0.63): the
held-out residual grows as the tide fit is extrapolated.

Options for the lead:

- **A.** Keep decision 4 as it stands. Episodes use the real windows, so the generated data carry the real noise
  whatever the model. The AR(2) is then only the oracle's approximate likelihood and the flagged 1-min/15-s DART
  fallback. Gate the likelihood on predictive calibration (interval coverage, PIT) instead of whiteness.
- **B.** A richer oracle likelihood: per-station spectral (Whittle) or high-order AR on the pre-origin window,
  with a variance inflation fitted on held-out windows.
- **C.** Keep the whiteness gate and accept the fail.

Recommendation: **A** for M2, and **B** if the oracle's calibration gate shows the likelihood is the weak link.

### Decision 12, follow-up: a richer DART likelihood (pre-registered 2026-12-20, before any fit)

The maintainer chose option B for DARTs on 2026-12-20: a richer per-station likelihood, adopted now rather than
after SBC. This section was written and committed before any model below was fitted to the pool. Gauges change
only if the same model also helps them.

**Choice: AR(p) per station-day, not Whittle.** The oracle takes each station's data as one-step innovations in
time order. The discrepancy Kalman filter updates on them, and each one becomes visible at its own release time:
DART 15-min samples arrive in 6-hour batches, and outages leave gaps. An AR(p) gives exactly those innovations,
with their variances, under any outage mask. A Whittle likelihood approximates the joint density of a complete,
evenly sampled stretch through its periodogram. It has no causal innovations, and gaps would have to be imputed.
So the time-domain AR(p), the maintainer's default.

**The model** (`realday.fit_ar_bic`, `realday.ar_predict`):

- **Residuals and fit windows:** the same as decision 12. DARTs: standard 15-min samples, spike-masked, minus V1's
  DART tide fit on the 3 days before the origin. Gauges: raw − tide_agent, 1-min sensors, the 24 h before the
  origin. The fit window's mean is removed.
- **Coefficients:** for each p = 1 … 16, φ by conditional least squares on every run of p + 1 consecutive finite
  samples, shrunk to stationarity (`realday.fit_ar`'s rule). σ is the residual rms.
- **Order:** the p with the lowest BIC = −2ℓ + (p + 2) ln n. Here ℓ is the exact Gaussian log-likelihood of the n
  finite samples of the fit window (stationary start, gaps missing).
- **Exact likelihood with gaps:** each finite sample gets its one-step predictive given every finite sample before
  it, which is what the Kalman filter gives:
  - If the p samples just before it are finite, this is the plain AR innovation.
  - Otherwise it is Gaussian conditioning on the AR's autocovariances. By the Markov property this needs only the
    samples since the start of the last run of p finite samples.
  - That span is capped at 32 samples. Where no run of p finite samples lies within it, the predictive conditions
    on the finite samples inside the cap. This is approximate, and the count is reported.

**Evaluation.** These are decision 12's windows, with every inclusion rule unchanged:

- **DARTs.** Each (block, DART, anchor day) window, origin at 12:00 UTC. Both the 3-day fit window and the 24-h
  held-out window must be at least 90% finite. Each held-out finite sample gets the one-step predictive above, given
  every finite sample since the fit window's start. Coverage is the share inside the central 90% interval
  (±1.645 sd). The pooled coverage is the mean over windows, as in decision 12 (8,160 windows, 0.629); the
  sample-pooled value is also reported. The PIT is Φ(e/sd).
- **Gauges.** Each (block, gauge, anchor day), the same way, over the four 6-h windows after the origin (each at
  least 90% finite), conditioning on every finite sample since the fit window's start.
  - Decision 12's gauge code conditioned the first two samples of the windows after the first on the fit window's
    last two samples, not on the samples just before them. That affects 2 of 360 innovations per window.
  - "Before" is therefore given twice: decision 12's published numbers (DARTs 0.629, gauges 0.867), and AR(2)
    re-evaluated with the predictive above on the same windows.

**Gate** (all must hold):

1. DART coverage, the mean over windows, is in [0.85, 0.95].
2. DART PIT, sample-pooled: the share below 0.05 and the share above 0.95 are each in [0.025, 0.075]. Deciles are
   reported.
3. Gauges: the same model is evaluated on their windows.
   - They switch to it only if their coverage moves closer to 0.90 than AR(2)'s under the same evaluation, and lies
     in [0.85, 0.95].
   - Otherwise they keep AR(2). Either way their coverage does not get worse.
4. Reported, not gated:
   - the per-station spread: each station's coverage (mean over its windows), with 10th, 50th and 90th
     percentiles, the minimum and maximum, and the stations below 0.80 or above 0.97;
   - the orders BIC picks, and how often it picks 16;
   - the approximate-predictive count;
   - coverage with the oracle's σ floors (1 mm).

If the gate fails, that is the result: no variance inflation without the maintainer's approval. If it passes:

- DARTs (15-min and 1-min streams) use AR(p)-BIC in the oracle (v2-oracle-0.6), with the exact gap handling above.
- The 1-min stream's model is fitted on the emulator's 1-min background as before. There is no real 1-min held-out
  data, so its rule is the same but it is not separately gated.
- The oracle's SBC check is re-run.
- A spot check of catalogue convergence compares 0.5 and 0.6 on a few dozen catconv2 episodes.

### Decision 12, follow-up: results (2026-12-20)

**The gate fails on DARTs.** The oracle keeps AR(2) for every stream: AR(p) makes no v2-oracle-0.6, no SBC re-run
and no spot check (option C below does). No variance inflation was tried. What to do next is the maintainer's
choice (options below).

`scripts/v2_noise_gate_arp.py run`, then `summary` and `leadtime` → `data/v2/realdays/noise_gate_arp.json`. All
73 blocks of the real-day pool, the same windows as decision 12.

| | Windows | Held-out samples | Coverage (mean over windows) | PIT < 0.05 | PIT > 0.95 |
|---|---|---|---|---|---|
| DART, decision 12 as published | 8,160 | 780,495 | 0.629 | | |
| DART, AR(2), exact predictive | 8,160 | 781,443 | 0.629 | 0.185 | 0.186 |
| **DART, AR(p)-BIC** | 8,160 | 781,443 | **0.676** | **0.161** | **0.163** |
| Gauge, decision 12 as published | 17,661 station-days | 24,126,285 | 0.867 | | |
| Gauge, AR(2), exact predictive | 17,661 | 24,284,450 | 0.869 | 0.065 | 0.067 |
| Gauge, AR(p)-BIC | 17,661 | 24,284,450 | 0.878 | 0.060 | 0.061 |

- **Gate.** DART coverage 0.676 is outside [0.85, 0.95], and both PIT tails (0.16) are outside [0.025, 0.075]. Fail.
- **DART PIT deciles** under AR(p): 0.220, 0.085, 0.069, 0.063, 0.061, 0.061, 0.063, 0.070, 0.087, 0.223. The
  predictive is too narrow on both sides: the errors are not biased, they are larger than predicted.
- **Per DART** (39 stations, each station's mean over its windows):
  - AR(p): 10th/50th/90th percentiles 0.611 / 0.676 / 0.747, from 0.599 (46403) to 0.756 (55012).
  - AR(2): 0.469 / 0.648 / 0.781, from 0.429 (46415) to 0.793 (52402).
  - Under both, all 39 are below 0.80. AR(p) narrows the spread between stations but moves none into the band.
- **Orders (DART):** median 4; 1–6 for 97% of station-days; 16 once in 8,160. 11 approximate predictives.
- **σ floor:** the 1 mm floor changes nothing at DARTs. At gauges it adds 0.001.
- **Gauges** meet their own rule: AR(p) moves coverage from 0.869 to 0.878, closer to 0.90 and inside [0.85, 0.95].
  - Per gauge (62): 0.859 / 0.880 / 0.903, from 0.847 (CO-OPS 9457292) to 0.939 (IOC tumc2). None is below 0.80;
    under AR(2) three are (IOC east, kusm, ofun).
  - BIC wants long memory at gauges: median order 12, and 16 (the cap) on 20% of station-days. 0.43% of
    predictives are approximate (the 32-sample cap).
  - They do not switch. The gate is one rule ("all must hold"), and it failed. A gauge-only switch is for the
    maintainer to decide; it would make the gauge filter's state larger (order up to 16 instead of 2).

**Why the DART fails: the residual, not the AR order** (diagnostic, not gated; `leadtime`). Coverage by hours after
the origin, over the same 8,160 windows:

| | In-sample, last fit day | 0–1 h | 1–3 h | 3–6 h | 6–12 h | 12–24 h |
|---|---|---|---|---|---|---|
| AR(2) | 0.900 | 0.743 | 0.703 | 0.689 | 0.651 | 0.580 |
| AR(p)-BIC | 0.901 | 0.766 | 0.710 | 0.700 | 0.693 | 0.647 |

- In-sample, both models are calibrated (0.90).
- Coverage drops to 0.74–0.77 in the first hour after the origin and keeps falling with lead time.
- The residual is the record minus a tide fitted on the same 3 days. In-sample, the tide fit absorbs part of the
  noise, so the AR fitted there is too narrow for the residual it scores afterwards. After the origin the tide is an
  extrapolation, and its error grows with lead time.
- A richer noise model fitted on in-sample residuals cannot learn either effect. More AR order helps only a little.

**Options, for the maintainer** (none is taken):

- **A. Variance inflation**, per station, fitted on held-out windows (decision 12's other option). It needs the
  maintainer's approval.
- **B. Fit the noise model on out-of-sample residuals.** Fit the tide on the first part of the fit window and the AR
  on the residual of the part after it, so the model is fitted to the same kind of residual it scores (an
  extrapolated tide). It is close to A in effect, so it also needs approval. It would need its own pre-registered
  test on fresh windows, since these have now been seen.
- **C. A tide-error term in the likelihood.** For example, a slowly varying state for the tide's extrapolation
  error, with a variance that grows with lead time, integrated by the oracle's filter.
- **D. A better tide prediction.** A longer fit (15–29 days of 15-min data resolves more constituents) or a
  published harmonic prediction per DART, if one exists.

### Decision 12, option C: a tide-error state in the likelihood (pre-registered 2026-12-20, before any fit)

**Decision** (the lead, 2026-12-20, within the maintainer's choice of a richer likelihood rather than variance
inflation): model the tide-extrapolation error that the AR(p) test located. This section was written and committed
before the model below was fitted to any data. The test windows (decision 12's held-out windows) are used once, for
the gate.

**Not combined with D.** The oracle conditions on exactly what the agent sees. An episode's DART record starts 3
days before the origin, and the tide fit already uses all of it. A longer fit would need data the agents do not have.

**The model ("TE"),** for one window (decision 12's residual r and fit window):

- r(t) = n(t) up to t_end, and r(t) = s(t) + n(t) after it.
  - t_end is the end of the data that the tide and the AR are fitted on. In decision 12's windows that is the
    origin. In the oracle it is the last pre-origin sample visible at the page.
- n is the AR(p) noise by BIC (`realday.fit_ar_bic`), fitted on the fit window as in the AR(p) test, fixed per
  window.
- s is the tide error, with state x = (ℓ, d, a_D, b_D, a_S, b_S) and τ the hours since t_end:
  s(t) = ℓ(t) + d·τ/24 + a_D cos ω_D τ + b_D sin ω_D τ + a_S cos ω_S τ + b_S sin ω_S τ.
  - ω_S = 28.984 °/h (M2); ω_D = 14.492 °/h (the mean of K1 and O1).
  - **Start at t_end:** x ~ N(0, diag(σ_ℓ², σ_d², (κ_D A_D)², (κ_D A_D)², (κ_S A_S)², (κ_S A_S)²)), independent of
    n. A_D and A_S are the amplitudes of the window's own tide prediction in the two bands: least squares of the
    prediction over the fit window on 1, τ, cos/sin ω_D τ and cos/sin ω_S τ.
  - **Process noise:** ℓ is a random walk, with variance q·Δt per step (Δt in hours). d and the four harmonic
    coefficients have none. A tide fit's error is a fixed function once the fit is made; ℓ's random walk carries
    what is not fixed, such as non-tidal low-frequency sea level.
- **Scale of ℓ and d.** Two forms with the same number of parameters; the one with the higher training
  log-likelihood is used:
  - (i) absolute: σ_ℓ in m, √q in m/√h, σ_d in m/day;
  - (ii) relative: each is a multiple of the window's in-sample residual rms.
- **Parameters:** σ_ℓ, q, σ_d, κ_D, κ_S. That is five per class (DART, gauge), shared by every station of the
  class.
- **Likelihood.** Exact Gaussian, from a Kalman filter on (x, the AR's p lags) over the whole window:
  - the fit window conditions the AR lags, with s off;
  - every finite sample after t_end gets its one-step predictive given every earlier finite sample of the window;
  - gaps are skipped updates.

**Fit data.** No test window is used.

- **DARTs: earlier days.** Training windows have origins at S − 0.5, S − 1.5, S − 2.5 and S − 3.5 days (12:00
  UTC), where S is the block's first day.
  - Their 24-h held-out parts end by S + 12 h, where the first test window starts.
  - They follow the same inclusion rules: at least 90 % finite in both parts.
  - Their fit windows start at or after S − 6.5 days, inside the block's quake-free span (S ± 7 days).
  - All 73 blocks contribute.
- **Gauges: a split of blocks.** The raw gauge data start 1 day before S (CO-OPS), or 7 days before S (IOC, which
  the agent tide needs in full), so there are no earlier days to use.
  - Blocks with an even pool index (37 blocks, in date order) train; the odd ones (36) test.
  - Training uses a fixed random subsample of 1,000 station-days from the even blocks (seed 20261221), for speed.
- **Method.** Maximum likelihood on the training held-out samples: the sum over windows of the one-step log
  predictive densities after t_end.
  - L-BFGS-B on the log-parameters.
  - Start: σ_ℓ = 1 cm, √q = 1 mm/√h, σ_d = 1 cm/day, κ = 0.05. In the relative form: 1, 0.1, 1, with the same κ.
  - Bounds: 10⁻⁴ to 10² times the start.

**Evaluation** (test windows only):

- **DARTs:** decision 12's 8,160 windows (all 73 blocks), with the fitted DART parameters.
- **Gauges:** decision 12's station-days in the odd blocks, under TE (gauge parameters) and under AR(2) (exact
  predictive), on the same windows.
- **Scores**, as in the AR(p) test:
  - coverage is |e| ≤ 1.645 sd; overall coverage is the mean over windows;
  - the PIT is Φ(e/sd), its tails sample-pooled;
  - band coverage is sample-pooled within each band of lead time from the origin: 0–1 h, 1–6 h and 6–24 h.

**Gate:**

1. DART coverage in [0.85, 0.95], and both PIT tails (< 0.05 and > 0.95) each in [0.025, 0.075].
2. DART coverage in [0.80, 0.97] in each band.
3. Gauges: TE is no worse than AR(2), overall and in each band. "No worse" means |coverage − 0.90| is no larger
   than AR(2)'s.

DARTs adopt TE if 1 and 2 hold. Gauges adopt the same model only if 3 also holds. Otherwise they keep AR(2), so they
are never worse. This is how the lead's gate is read, written down before the fit.

**Reported, not gated:**

- the per-station spread;
- the fitted parameters and the scaling chosen;
- coverage on the training windows;
- the gauges' PIT;
- AR(2) and AR(p) without TE on the same windows.

**If the gate fails,** that is the result. Variance inflation (option A) and fitting on out-of-sample residuals
(option B) still need the maintainer's approval.

**If it passes:**

- The oracle integrates TE exactly as v2-oracle-0.6:
  - the five static components are extra states of each DART's filter;
  - ℓ is a Markov state, held at the minutes the coming innovations need, as the additive residual ξ is.
- The 1-min DART stream takes the same tide error (the same tide prediction is subtracted from it). It has no real
  1-min held-out data, so it is not separately gated.
- The oracle's SBC is re-run, and a 0.5-versus-0.6 spot check of catalogue convergence is made on a few dozen
  catconv2 episodes, with the cost change.
- The first M2 season runs with v2-oracle-0.5 (AR(2) at DARTs) and is labelled so. If 0.6 passes, the release
  season is regenerated with it.

### Decision 12, option C: results (2026-12-20)

**DARTs pass; gauges keep AR(2).** The model was fitted on the training windows only, then scored once on the test
windows (`scripts/v2_noise_gate_te.py prepare`, `fit`, `test` → `data/v2/realdays/noise_gate_te.json`; the `test`
step refuses to run twice). The filter is `realday.te_filter`: an exact Kalman filter on the tide-error state and the
AR lags, tested against the dense Gaussian conditional.

| Test windows | Windows | Coverage | PIT < 0.05 | PIT > 0.95 | 0–1 h | 1–6 h | 6–24 h |
|---|---|---|---|---|---|---|---|
| **DART, TE** | 8,160 | **0.903** | **0.049** | **0.048** | **0.951** | **0.915** | **0.896** |
| DART, AR(p)-BIC | 8,160 | 0.676 | 0.161 | 0.163 | 0.766 | 0.704 | 0.663 |
| DART, AR(2) | 8,160 | 0.629 | 0.185 | 0.186 | 0.743 | 0.695 | 0.604 |
| Gauge, TE | 8,806 | 0.997 | 0.002 | 0.002 | 0.997 | 0.998 | 0.997 |
| Gauge, AR(p)-BIC | 8,806 | 0.879 | 0.060 | 0.062 | 0.900 | 0.890 | 0.874 |
| Gauge, AR(2) | 8,806 | 0.869 | 0.064 | 0.067 | 0.897 | 0.883 | 0.863 |

DART windows are all 781,443 held-out samples of decision 12's DART windows. Gauge windows are decision 12's
station-days in the 36 odd blocks (12.2 million samples); the 8,855 in the even blocks were the training pool, and
together they are decision 12's 17,661.

**Gate:**

1. DART coverage 0.903 is in [0.85, 0.95], and the PIT tails 0.049 and 0.048 are in [0.025, 0.075]. Holds.
2. DART band coverage 0.951, 0.915 and 0.896 is in [0.80, 0.97]. Holds.
3. Gauges: |0.997 − 0.90| = 0.097 against AR(2)'s 0.031 overall, and TE is further from 0.90 in every band. Fails.

So DARTs adopt TE, and gauges keep AR(2).

**DARTs:**

- The PIT deciles run from 0.095 to 0.108: flat. Under AR(p) the outer deciles were 0.22.
- Per station (39 DARTs): from 0.882 (21348) to 0.915 (21418); 10th/50th/90th percentiles 0.894 / 0.902 / 0.911.
  Without TE all 39 were below 0.80.
- The fit used 6,410 training windows from all 73 blocks (613,724 samples). The relative form won: training
  log-likelihood 2,869,318 against 2,869,054 for the absolute form. Both converged with no parameter at a bound.
  - Relative (adopted), as multiples of the window's in-sample residual rms: σ_ℓ = 2.85, √q = 0.156 per √h,
    σ_d = 5.31 per day. κ_D = 0.062 and κ_S = 0.069.
  - Absolute, for scale: σ_ℓ = 2.4 cm, √q = 1.4 mm/√h, σ_d = 4.4 cm/day, κ_D = 0.061, κ_S = 0.069.
  - So the extrapolated tide's error in each band is about 6–7 % of that band's amplitude. Most of the rest is a
    level and a drift a few times the in-sample residual rms.
- Training coverage was 0.904 (bands 0.951 / 0.917 / 0.897; PIT tails 0.049 / 0.048), and 0.676 without TE. Test
  and training agree.
- Without TE, the same windows give AR(p) 0.676 and AR(2) 0.629, as in the AR(p) test and decision 12.

**Gauges:**

- TE over-covers: 0.997. The PIT deciles run from 0.003 at the ends to 0.38 in the middle two, so the predictive is
  several times too wide. Training coverage was 0.997 too.
- In both forms the fit drove √q to its upper bound (10 × rrms per √h relative; 0.1 m/√h absolute), with κ near
  0.002. A level that random-walks that fast follows each new sample, so every predictive is wide.
- A likely reading (not tested): the gauge residuals hold rare large departures (spikes, steps, seiche bursts). A
  Gaussian likelihood buys them down with a wide predictive at every sample, which costs little per sample.
- AR(2) stays. On the same windows it covers 0.869 (bands 0.897 / 0.883 / 0.863), inside [0.85, 0.95].

**What follows** (as pre-registered):

- v2-oracle-0.6 carries TE at every DART, with the relative-form parameters above. The five static components are
  extra states of each DART's filter, and ℓ is a Markov state held like ξ. t_end is the last pre-origin sample
  visible at the page, and rrms is that DART's in-sample tide-fit residual rms.
- The 1-min DART stream takes the same tide error, since the same tide prediction is subtracted from it. It is not
  separately gated.
- Gauges stay on AR(2).
- Then the oracle's SBC is re-run, and 0.5 and 0.6 are compared for catalogue convergence on a few dozen catconv2
  episodes, with the cost change.
- The first M2 season runs with v2-oracle-0.5 (AR(2) at DARTs) and is labelled so. The release season is regenerated
  with 0.6. **Changed (the lead, 2026-12-21):** there is one M2 season, generated with 0.6 (oracle.md,
  "v2-oracle-0.6").

The oracle as built, its tests, the spot check and the cost are in [oracle.md](oracle.md), "v2-oracle-0.6".

### M3 zones: real days per zone (2026-12-22)

The release seasons are Kuril-Kamchatka, Japan Trench, Cascadia, Peru-Chile and the Aleutians (`docs/v2/prior.md`,
"Maintainer's decisions on M3"). The pool's blocks and its 62 gauges serve every zone unchanged:

- the block exclusion is global (no ComCat M ≥ 7 anywhere in a block's span);
- the gauges are the 46 V1 forecast zones' gauges plus V1's 16 extra, the same for every source zone.

Only the DARTs are the zone's. `scripts/v2_fetch_realdays.py --zone <zone>` applies Kuril-Kamchatka's rule with the
zone's own points:

- **Stations.** A Pacific NDBC DART with a yearly file in 2016–2025 and a deployment or current position within
  9,000 km of the nearest unit-source centre of the zone's basis. Kuril-Kamchatka keeps its six trench points. The
  output is `data/v2/realdays/stations_<zone>.json`, and the season generator picks it from the store's zone
  (`--stations` overrides; a stations file of another zone is refused).
- **Downloads.** `fetch --zone <zone> --darts-only`, the NDBC yearly files the zone's blocks need, with the project
  User-Agent. On 2026-12-22 this fetched 68 new files (most of them Peru-Chile's South American DARTs). Every file
  every zone needs is now cached: no file is missing and none answered 404.
- **Noise gate, DARTs only.** `build --zone <zone> --darts-only`: the 15-min DART whiteness gate above, on the zone's
  stations and the pool's blocks. It writes `noise_gate_<zone>.json`, `manifest_<zone>.json` (the files and their
  sha256) and `raw/v2/realdays/blocks_<zone>/`. The gauge gate is the pool's (`noise_gate.json`).

| Zone | DARTs (of 60 candidates) | DART-year files | DART windows tested | Rejected at 5 % | One-step 90 % coverage | Not on the 4′ store (dropped from episodes) | No AR(2) fit of their own (pooled) |
|---|---|---|---|---|---|---|---|
| Kuril-Kamchatka | 41 | 334 | 8,160 | 98.8 % | 0.629 | 56001 | 21346–21348, 21402, 46451, 46452 |
| Japan Trench | 41 | 326 | 7,845 | 98.8 % | 0.624 | 56001 | as Kuril-Kamchatka |
| Peru-Chile | 29 | 219 | 4,925 | 99.5 % | 0.585 | 32068, 32069, 55042 | 32067–32069, 32403, 32404, 32489, 46451, 46452, 55042 |
| Aleutians | 46 | 363 | 8,650 | 98.8 % | 0.625 | 32068, 32069 | 21346–21348, 21402, 32067–32069, 32489, 46451, 46452 |
| Cascadia | 45 | 346 | 8,009 | 98.9 % | 0.620 | 32068, 32069 | as the Aleutians, and 32403 |

- **The DART gate fails in every zone, as it does for Kuril-Kamchatka**, by about the same margin. Decision 12
  option A applies unchanged: episodes carry the real 15-min record, and the gate is a diagnostic of the oracle's
  approximate likelihood. Where a station is in two zones' lists, its result is the same in both.
- **Fifteen DARTs are new to the pool** (56 across the five zones):
  - off South and Central America: 32067–32069 (INOCAR, Ecuador), 32401 and 32402 (SHOA, Chile), 32403 and 32404
    (Cooperative Effort DART 4G, Chile), 32489 (DIMAR, Colombia), 32411–32413 and 43413 (NDBC);
  - elsewhere: 54401 (NDBC, north-east of New Zealand), 55015 and 55042 (Australian Bureau of Meteorology, Tasman
    Sea).

  Their licences follow V1's wording: NDBC's are public domain; partner stations are "distributed openly by NOAA
  NDBC; no separate licence stated" (per station in each stations file).
- **DARTs without a receiver on the 4′ store drop out of every episode** (`dropped.dart_no_receiver`, the oracle's
  rule): 32068 and 32069 off Ecuador and 55042. In Peru-Chile that is 3 of 29 DARTs, two of them near the zone.
  Adding them needs receivers and a store patch (`docs/v2/greens.md`), not done for the release.
- **The DART 1-min and 15-s fallback** (`data/v2/dartsim/noise_ar2.json`, fitted per station on V1's events) has no
  fit for 6–11 of each zone's DARTs. Those use the pooled AR(2) model, as Kuril-Kamchatka's six do.
- **The tide-error parameters** (`noise_gate_te.json`, decision 12 option C) are class-level constants fitted on the
  pool's Kuril-Kamchatka DART windows. The oracle applies them to every zone's DARTs unchanged. For the stations new
  to the pool (South America, mostly) that is an extrapolation, untested.

### M3 zones: generator dry runs (2026-12-22)

A DRY RUN of the season generator on each new release zone, to check that the zone support works and that no
zone-specific cue appears. Generator v2-season-7 at commit 7f90e07 (current main, 88403e9, plus this branch's zone
support), on boxes 3 and 5:

- **Catalogue:** the first 1,000 rows of the zone's 20k physics catalogue, without zone-int (`catalogue --max-n 1000`).
- **Run:** 40 episodes in catalogue mode, the local test seed 12345 (not a season seed), `--dry-run`, with
  `V2_SKIP_ORACLE=1`: no oracle tables, which wait for v2-oracle-0.8 and the zone-int catalogue. The discrepancy is
  v2-disc-2, and the stations are the zone's (`stations_<zone>.json`).
- **Counts:** `scripts/v2_cue_counts.py --root <season>/root`.

The magnitude draw does not depend on the basis, and the episode seeds draw the same catalogue rows, so the four
zones play the same magnitudes (Mw 7.51–9.19, median 7.75) on different faults.

| | Japan Trench | Peru-Chile | Aleutians | Cascadia |
|---|---|---|---|---|
| Wall time, 40 episodes (workers) | 126 s (12, beside the catalogue builds) | 47 s (20) | 130 s (12, beside them) | 76 s (12, beside them) |
| DARTs per episode, median (range) | 24 (19–30) | 15 (9–18) | 27 (21–33) | 25 (17–30) |
| DARTs dropped per episode: no receiver / no data that day | 1 / 15.5 | 3 / 11.6 | 2 / 17.0 | 2 / 18.2 |
| Gauges per episode, median | 59 | 59 | 59 | 59 |

Cue counts, set beside the Kuril-Kamchatka round 2 column of the table above (40 episodes, same generator code apart
from the zone support):

| Cue | Japan Trench (40) | Peru-Chile (40) | Aleutians (40) | Cascadia (40) | Kuril-Kamchatka, round 2 (40) |
|---|---|---|---|---|---|
| DART triggers on a flat record / of them in the first 30 min | 150 / 0 of 663 | 80 / 0 of 286 | 174 / 0 of 751 | 133 / 1 of 591 | 237 / 0 of 975 |
| Triggers > 6 h after the origin, per DART-day | 0.35 | 0.25 | 0.32 | 0.25 | 0.58 |
| Event-mode hours, median / q90 | 4.0 / 19.1 | 5.3 / 20.3 | 3.9 / 20.1 | 4.0 / 20.8 | 4.8 / 19.2 |
| Burst starts at :00 / :15 / :30 / :45 (shares) | .25 / .27 / .22 / .26 | .28 / .31 / .22 / .19 | .21 / .29 / .27 / .22 | .22 / .28 / .25 / .25 | .21 / .28 / .29 / .22 |
| Gauge records all on the 1-cm lattice before the origin | 0 of 2,309 | 0 of 2,309 | 0 of 2,309 | 0 of 2,309 | 0 (option B) |
| ComCat: negative depths / depths below 5 km (any product) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| First us release without an origin / no origin product | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| mww origin > 60 s before the first MT (episodes with an MT) | 14 of 36 | 14 of 34 | 21 of 36 | 18 of 38 | 13 of 34 |
| MT centroid within 10 s of the hypocentre; lag q50 / q90 (s) | 36 of 98; 20 / 50 | 29 of 84; 22 / 51 | 44 of 93; 13 / 57 | 31 of 83; 22 / 79 | 31 of 94; 29 / 68 |
| FF origin time date-only | 0 of 28 | 0 of 25 | 0 of 33 | 0 of 30 | 0 of 24 |
| `at` outside Alaska: lat/lon > 1 decimal / depth not whole km | 4 / 0 of 34 | 8 / 0 of 34 | none outside Alaska | 8 / 0 of 37 | 1 / 0 of 35 |

- **No zone-specific cue.** Every count is within what the Kuril-Kamchatka round 2 shows for the same generator, or
  differs only by the zone's station geometry (fewer DARTs and triggers off South America).
- **The MT centroid lag** is drawn from the row's magnitude only, the same in every zone. Its share within 10 s
  (35–47 % here, 33 % in round 2, 17 % in real ComCat) is a generator-wide property, not a zone's.
- **Aleutian `at` rows** all fall in NTWC's own area (`magstream.alaska`: north of 50° N, 165° E to 129° W), where
  NTWC reports three decimals, so the outside-Alaska count has nothing to check. **Cascadia** (40–50° N) lies outside
  that box and gets the fitted outside-Alaska precision (one decimal in 86 % of the training rows). NTWC is also
  responsible for the US West Coast, and the training rows hold few Cascadia origins, so this precision there is
  untested.
- **Found and fixed:** events.json named every episode "Synthetic Kuril-Kamchatka earthquake" (commit 7f90e07). It now
  names the zone. No tool shows the name or the place to the agent (`src/tsunamisim_v2/present.py`).
- **DARTs with no data on the day** are real outages and station-years without a file. They are the pool's, and drop
  out as for Kuril-Kamchatka.

## 2. DART emulator

### What it does

**NOAA's tsunami detection algorithm** (NCTR, "Tsunami detection algorithm", nctr.pmel.noaa.gov/
tda_documentation.html), run on a 15-s series:

- The prediction is Hp = Σᵢ wᵢ H*(t − i h), i = 0..3, where H* are 10-min averages at hourly spacing over the
  last 3 h.
- The weights are NOAA's published ones: 1.16818457031250, −0.28197558593750, 0.14689746093750,
  −0.03310644531250. They are the Lagrange weights of the cubic through the four hourly nodes, evaluated 5.25 min
  past the newest node. The unit test checks this.
- A residual above 30 mm (North Pacific) is an exceedance.
- A residual above 100 mm counts only if the sample before it also exceeds the threshold (spike screen).

**Seismic triggers.** Most real triggers are seismic: 160 of V1's 249 come before the Rayleigh arrival plus
5 min. The emulator does not synthesise seafloor pressure from seismic waves. Instead, it draws:

- whether a station triggers: logistic in Mw − 7.5, x and x², with x = log(D / 3000 km);
- when: the distance over an apparent velocity drawn from a two-component log-normal mixture. The core component
  is 3.81 km/s with log-sd 0.073, weight 0.77.

Both parts are fitted on V1's 672 DART-events (`data/v2/dartsim/seismic.json`). `seismic_logpdf` gives the
density piece the oracle needs.

**Event mode**, as V1's 297 burst-triggered episodes show it:

- 1-min back-fill from the clock hour before the trigger (270 of 297 episodes);
- a burst of 16 15-s samples (267 of 297);
- 1-min samples until hh:59 three clock hours after the hour of the last exceedance. This is the modal end
  (119 of 297); later exceedances extend it.

The burst's first sample is two samples before the detecting one. The detector, replayed on V1's records,
detects 30 s after the first burst sample for most triggers.

The emulator writes NDBC-style rows (t, T, h). V1's `build_samples` releases them as it releases real data:
15-s samples at t + 180 s, back-fill at trigger + 180 s, 15-min samples in 6-hour batches.

**Inputs.**

- **Background.** A real 15-min record. Its cubic interpolation, plus AR(2) noise, gives the 1-min and 15-s
  values. The noise is fitted per station on V1's real 1-min data before each trigger, robustly
  (`noise_ar2.json`; 53 stations, pooled σ 0.8 mm).
- **Signal.** The solver's 1-min series, interpolated to 15 s. The first value (the coseismic uplift at the site)
  is subtracted, because a bottom-pressure sensor rides the seafloor.

### Gate: trigger timing on V1's events

**Fail.** The criterion: the emulated trigger is within 60 s of the real one, or neither triggers, for at least 90%
of DART-events. The run covers 672 DART-events, leaving out 2 that were already in event mode at the origin
(`gate.json`).

Setup:

- The seismic model is fitted leaving each event out.
- For the ten first-slice events with an M1 hindcast, the full emulator runs: the detector on the hindcast series
  plus V1's tide fit plus noise.
- For the other events, only the seismic model runs.

| DART-events | n | Modal prediction | One seeded draw |
|---|---|---|---|
| All | 672 | **0.722** | 0.667 |
| Real seismic trigger | 160 | 0.475 | 0.344 |
| Real tsunami trigger | 31 | 0.000 | 0.000 |
| Real "other" trigger | 57 | 0.000 | 0.000 |
| Not triggered | 424 | 0.965 | 0.918 |

**Why it fails.** Three causes; the emulator cannot fix any of them:

- **Seismic timing.** Even with the trigger decision right, only 72% of seismic triggers fall within 60 s of the
  model's median time. Apparent velocities scatter by about 7%, which is 2–3 min at 3,000 km. The model is
  calibrated as a distribution:
  - trigger-time PIT, leave-one-event-out: KS p = 0.51 (n = 160);
  - trigger probability: Brier 0.097, against 0.181 for the base rate.
- **Tsunami triggers follow the solver's arrival and amplitude.** For the 20 real tsunami triggers with a
  hindcast:
  - 8 never exceed 30 mm in the hindcast (the DART-amplitude shortfall of M1 round 3);
  - for the other 12, the detector's first exceedance differs from the real trigger by a median of −5.4 min.
    Only 3 are within 2 min (+75, +75, +90 s). The extremes are −11 h, where the real trigger is a late wave,
    and +26 min.
- **The "other" triggers (57) are real detections of signals the emulator does not model.** Replayed on the
  station's own record, the detector finds 37 of them, all within 60 s. They are later seismic phases or later
  waves.

**Detector fidelity.** Fed each station's own real record around each real trigger (15-s, then 1-min, then 15-min
data), the detector reproduces 170 of the 248 real triggers within 60 s (68.5%):

- seismic: 121 of 160;
- tsunami: 12 of 31;
- other: 37 of 57.

Of the triggers it detects at all, 88% of seismic, 63% of tsunami and 100% of other are within 60 s, mostly
within 15 s. The rest show no exceedance in the transmitted record: the 15-min and 1-min samples before the
burst are averages that do not reach 30 mm, or have gaps. This is the closest test of "NOAA's detection
algorithm" the archive allows.

### Options for the gate (for the lead)

- **A.** Restate the gate distributionally:
  - trigger-time PIT and trigger-probability reliability for seismic triggers;
  - detector fidelity on real records for detector-caused triggers;
  - tsunami-trigger timing judged against the solver's arrival error, not ±1 min.
- **B.** Keep ±1 min, but only on the detector replay: 68.5%, still below 90%.
- **C.** Keep the gate and accept the fail.

Recommendation: **A**. The ±1 min / 90% bar is not reachable with seismic triggers that depend on unmodelled
ground motion and tsunami triggers that inherit the solver's timing.

### dartsim-2 (2026-12-21: red-team findings 2 and 10, leak (c))

The red team found seismic triggers on records that never move more than 3 mm (finding 2: a real near-field
trigger shows a spike of tens of cm and several cm of noise for about 30 min), many late triggers (finding 10), and
trigger times on whole-minute offsets from the internal origin (leak (c)). dartsim-2 changes four things.

**The seismic transient.** Fitted on V1's real seismic triggers: 169 records with the trigger before the slowest
Rayleigh wave plus 5 min, pre-trigger noise under 4 mm and the DART at least 400 km away, binned up to 10 min
before a 200 m/s tsunami could arrive.

- Whole minutes: the second difference's rms / √6 after removing the pre-trigger level follows
  log s = log S0 − β log(dt / 10 min) − γ log(τ + 1 min), with S0 = 49 mm, β = 0.685, γ = 0.783 (τ from the burst
  start, dt the trigger's delay after the origin; residual sd 1.06 in log). A single exponential decay fits worse
  (1.11).
- Off-minute 15-s samples: the deviation from the line through the whole-minute neighbours has burst rms
  43 mm · (dt / 10 min)^−0.454 (158 records), so its sd at τ = 0 is 99 mm at dt = 10 min.
- The emulator adds this on top of the station's AR noise from the detecting sample (burst start + 30 s) on: on
  the whole minutes for 2 dt, at least the burst (4 min) and at most 15 min, so at a DART away from the rupture it
  is over before the tsunami arrives (a seismic wave at 1.6 km/s or faster against a tsunami at 0.25 km/s or slower
  leaves at least 5.4 dt; at a DART above or next to the rupture the tsunami can start inside it, see the oracle's
  cost below); on the off-minute samples over the same span; tapered (1 − (τ/L)²)² to its end; dt clipped to V1's range,
  1–45 min. The detecting sample is an exceedance of 3.5–9.5 cm (not a spike), so the TDA replayed on the record
  detects where the burst says it did, and some off-minute burst sample deviates at least 2 cm.
- The oracle reads the burst from the record. Its transient minutes enter the likelihood exactly, as AR noise plus
  white noise of known variance; only the detecting sample is left out, when it is a whole minute (round 2; dartsim-2
  as first written left the whole window out). Details: `docs/v2/oracle.md`, "The seismic transient".

**Fine 15-s noise.** Off-minute 15-s samples get independent noise, sd 1 mm truncated at 4 mm (V1's quiet 15-s
blocks: robust sd 0.7–1.9 mm). A 15-s sample is no longer exactly on the line between its minutes, and the signal
on the 15-s grid is linear between whole minutes.

**No 15-min samples in event mode.** Real DARTs send none from the trigger to the end of event mode: 0 of 7,578
quarter hours inside V1's episodes. In the back-filled hour before a trigger, a 15-min sample survives only if its
6-hour batch went out before the trigger (V1: 338 of 355 such samples kept; 1,293 of 1,328 later ones dropped).

**Every seismic trigger has its own burst,** also one inside a running episode (V1's episodes list several).

**Late triggers and long event mode (finding 10) come from the station discrepancy, not the noise.** On 60
emulated episodes, triggers more than 6 h after the origin per DART-day, by Mw:

| Mw | Emulated, no discrepancy | Emulated, with discrepancy | Real (V1) |
|---|---|---|---|
| < 7.8 | 0.008 | 0.175 | 0.011 |
| 7.8–8.2 | 0.085 | 0.537 | 0.064 |
| 8.2–8.6 | 0.258 | 0.982 | 0.245 |
| ≥ 8.6 | 0.651 | 0.603 | 0.581 |

**Round 3 (v2-disc-3 at DARTs, generator v2-season-8).** The same measure, on episodes 0–60 of the locA test season
(`seed 12345`). The ≥ 8.6 bin adds the Mw ≥ 8.6 episodes among 60–300. Each column comes from the same
episodes and real days. v2-disc-3 is the shipped late-only smoothing (the maintainer's choice, 2026-12-22); the
both-waves fit was the first round-3 candidate:

| Mw | DART-days | No discrepancy | v2-disc-3 (shipped) | Both-waves fit | Real (V1) |
|---|---|---|---|---|---|
| < 7.8 | 610 | 0.011 | 0.007 | 0.007 | 0.011 |
| 7.8–8.2 | 497 | 0.093 | 0.101 | 0.105 | 0.064 |
| 8.2–8.6 | 275 | 0.302 | 0.309 | 0.335 | 0.245 |
| ≥ 8.6 | 424 | 0.663 | 0.747 | 0.750 | 0.581 |

- v2-disc-3 brings the late triggers back to the emulator's no-discrepancy level below Mw 8.6. In the table above,
  v2-disc-2 gave 4 to 22 times that level.
- In the ≥ 8.6 bin, on the 298 DART-days of episodes 60–300, the rates are:
  - no discrepancy 0.664;
  - v2-disc-2 0.601: its long event-mode episodes absorb later triggers;
  - v2-disc-3 0.728 (both-waves fit 0.705).
- The late wave is now about as rough as the real records (1.2 times; `docs/v2/oracle.md`, "v2-disc-3").
- The fit's log score on M1a is 0.58 % under v2-disc-2's on 1-min samples and ties on 5-min means (same section).

Without the discrepancy the emulator matches V1. The discrepancy (decision 15, `discrepancy.py`) is shared with
the oracle, so it is not changed here; the likely mechanism is its linearised timing term e·ẋ, which inflates
late-wave amplitude when e·ω is not small. Round 2 checked the discrepancy against its calibration evidence
(`docs/v2/oracle.md`, "Late triggers and the discrepancy's minute-scale roughness"). The generated late wave is
about 4 times rougher at the minute scale than real records, mostly through the AR(1) residual ξ, which took the
M1a model's own minute-scale roughness. A refit within the model family does not make it smoother, so it is left
as it is. With no signal at all, the detector's false triggers run at 0.009 per
DART-day against V1's 0.0148 before the origin; the fine 15-s noise, truncated at 4 mm, cannot change that.

**Leak (c).** A trigger time is a 15-s sample, so relative to a whole-minute internal origin a quarter of them fall
on whole minutes whatever the emulator does; the display's origin offset (merged on main) hides the internal
origin. What the emulator did add was a phase bias: with 15-s values on the line between minutes, detections
clustered where the line's knots are (m2r1: 1,768 / 2,213 / 3,276 / 1,525 triggers at :00 / :15 / :30 / :45 s past
the minute; V1 78 / 66 / 83 / 80).

dartsim-2 does not remove that bias. On 40 paired episodes (the same scenarios, generated with the code before and
after; burst starts at :00 / :15 / :30 / :45 past the minute):

| Trigger delay after the origin | Before | After (dartsim-2) | Round 2 (dartsim-3) | Round 3 (both-waves fit) | V1 (all triggers) |
|---|---|---|---|---|---|
| Up to 30 min (mostly seismic) | 74 / 72 / 85 / 80 | 74 / 72 / 85 / 80 | 74 / 72 / 85 / 80 | 75 / 71 / 84 / 81 | 78 / 66 / 83 / 80 |
| More than 6 h | 76 / 135 / 280 / 64 | 93 / 141 / 260 / 67 | 110 / 174 / 176 / 116 | 52 / 53 / 34 / 44 | |

- Early triggers were already uniform: a seismic trigger time is drawn on a continuous scale.
- Late detections (burst start + 30 s) fall on whole minutes. The late signal is rough at the minute scale: the rms
  second difference of the whole-minute record in the 20 min around a late detection has median 16 mm, against
  about 2 mm for the AR noise. The 15-s grid is linear between whole minutes, so its peaks sit on them, and the
  fine 15-s noise (1 mm) is too small to move them.
- The station discrepancy doubles that roughness. On 786 DART-episodes whose late signal tops 3 cm, 6–24 h after
  the origin, the median rms second difference is 5.2 mm without the discrepancy and 11.8 mm with it, and the
  median late amplitude is 2.2 cm without it and 5.8 cm with it.
- So the bias comes with the excess late triggers above and should go with them.
- A smooth interpolation of the record between whole minutes (cubic, its departure from the line capped so that
  no burst without a transient reads as seismic) would still be a function of the whole-minute record plus noise
  independent of the scenario, so it would stay exact, and it should move late peaks off the whole minutes.
  dartsim-3 does this (below).
- The share of trigger offsets from the internal origin that are whole minutes: 0.17 before, 0.19 after (uniform
  0.25). Since the display moves the origin off the whole minute (main, v2-present-2) and every DART sample stays
  on the UTC 15-s grid, as real DARTs' do, all triggers of an episode share one phase relative to the shown origin,
  as in real data.

**Cue counts** (`scripts/v2_cue_counts.py`). Before and after are 40 paired episodes (locA, local test seed 12345,
catalogue mode, the same scenarios and real days, generated without the oracle), so they differ only by the
generator code: before = 1c3006e, after = this branch. m2r1 is every 4th of its 2,000 episodes (500), counted on
the EC2 root. V1 is the 29 real events.

| Cue | m2r1 (500) | Before (40) | After (40) | Round 2 (40) | V1 (29 real) |
|---|---|---|---|---|---|
| DART triggers on a flat record (±3 cm over −5..+15 min) / of them in the first 30 min | 5,468 / 3,403 of 8,780 | 522 / 308 of 953 | 221 / 0 of 960 | 237 / 0 of 975 | 70 / 5 of 337 |
| Triggers > 6 h after the origin, per DART-day | 0.35 | 0.56 | 0.57 | 0.58 | 0.12 |
| Event-mode hours, median / q90 | 4.1 / 19.4 | 4.7 / 18.9 | 4.7 / 18.9 | 4.8 / 19.2 | 3.9 / 15.0 |
| Burst starts at :00 / :15 / :30 / :45 (shares) | .20 / .25 / .37 / .17 | .17 / .25 / .41 / .17 | .19 / .25 / .39 / .17 | .21 / .28 / .29 / .22 | .28 / .22 / .23 / .27 |
| cm gauges: post-origin samples on the 1-cm lattice | 0.41 (834 gauges) | 0.40 (66) | 1.00 (66; 30 of 82,239 off) | 0.10, and 0.10 before the origin (66; option B) | 1.00 (41) |
| ComCat: negative depths (origin / MT / FF) | 114 / 16 / 13 | 9 / 3 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| ComCat: depths below 5 km (origin / MT / FF) | 178 / 39 / 33 | 13 / 5 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| First us release without an origin / no origin product | 122 / 8 | 13 / 3 | 0 / 0 | 0 / 0 | 1 / 0 |
| mww origin > 60 s before the first MT (episodes with an MT) | 103 of 465 | 6 of 34 | 13 of 34 | 13 of 34 | 9 of 29 |
| MT centroid within 10 s of the hypocentre; lag q50 / q90 (s) | 1,042 of 1,042; 0 / 0 | 67 of 67; 0 / 0 | 31 of 94; 29 / 68 | 31 of 94; 29 / 68 | 64 of 370; 24 / 62 |
| FF origin time date-only | 267 of 267 | 26 of 26 | 0 of 24 | 0 of 24 | 59 of 125 |
| `at` outside Alaska: lat/lon > 1 decimal / depth not whole km | 412 / 408 of 412 | 28 / 27 | 1 / 0 of 35 | 1 / 0 of 35 | 0 / 0 of 17 |

- The 30 off-lattice samples at cm gauges are the real record's own: Bitung (ioc:bitu, 6-min), whose pre-origin
  values are only 0 and 6 cm (a stuck sensor) and which reads 4.6 cm for 3 h after the origin, unchanged by the
  generator (the signal there rounds to 0).
- The V1 burst-start shares are relative to real origins with seconds. They are uniform, as every phase is.
- The one `at` row outside Alaska with more than one decimal (3) is the fitted share: NTWC's origins outside its
  own area give 1 decimal in 86% of the training rows and 3 or 4 in the rest (`params.json`,
  location.origin.latlon_decimals); V1's 17 such rows all have 1.
- FF origin times: real ComCat finite faults in V1 carry a date-only time (59 of 125 rows, every event up to
  2026-04) or none, and copy the NEIC origin to the second only in the two latest (2026-06 and 2026-11).
  magstream-2 follows the current behaviour and copies it; this is a deterministic function of released rows, and
  the forecast no longer takes an origin time from a finite fault (main, 7a3c3f3).
- Round 2 is the same 40 scenarios and real days with generator v2-season-7 (option B gauges, dartsim-3); the
  ComCat rows do not change.
- cm gauges under option B: the 66 records whose real record is on the 1-cm lattice have 10% of their values on
  it before and after the origin (8,378 of 82,917 before, 8,224 of 82,239 after), as a uniform dither gives. The
  cue (the signal showing in `raw mod 1 cm`) is gone; the cost is that no gauge looks like a 1-cm record any more
  (real: 1.00).

### dartsim-3 (round 2, 2026-12-21)

dartsim-3 changes `dartsim.seismic_noise` in three ways. The oracle's side is in `docs/v2/oracle.md`, "The seismic
transient".

- **The capped cubic.** Off-minute 15-s samples follow the Catmull-Rom cubic through the record's whole minutes
  (less the background), at most 4 mm off the line (`cubic_dev`, `CUBIC_CAP_M`).
  - The cubic is a function of the whole-minute record alone, so the off-minute samples still carry nothing about
    the scenario beyond the whole minutes. The oracle needs no change for it.
  - With the fine noise (at most 4 mm) and the file's rounding, an off-minute sample without a transient stays
    within 9 mm of the line, under the 1-cm seismic class. So no burst without a transient reads as seismic.
  - On a smooth wave, the cubic misses the signal by 0.04 mm where the line misses it by 0.45 mm.
- **The transient enters exactly.** The whole-minute transient is drawn once, independent of everything else, with
  the variance `transient_window` gives. The AR noise runs on underneath, so the oracle's exact rows (AR noise plus
  white noise of known variance) are the generator's own model. Only the detecting whole minute is left out: its
  value is an exceedance drawn on 3.5–9.5 cm.
- **No sample before the detecting one reads the transient:**
  - In the detecting sample's minute, the off-minute samples carry on the record from the whole minute before it,
    plus a drift independent of the scenario (`TR_CONT_SD_M`, 1 mm per minute).
  - In the minute before that, they take no cubic: its stencil reaches the transient's first whole minute.

**The phase bias.** The cubic moves late detections off the whole minute, but it does not remove the bias. Over
the triggers more than 6 h after the origin, χ² (3 df) against uniform phases falls from 156 (dartsim-2) to 27,
with burst starts at :00 / :15 / :30 / :45 of 110 / 174 / 176 / 116 (table above). Over all triggers, the share of
burst starts at whole minutes is 0.21 (uniform 0.25).

What remains has a structural cause. The late signal is rough at the minute scale: about 4 times rougher than real
records late in the wave, from the station discrepancy (`docs/v2/oracle.md`, "Late triggers and the discrepancy's
minute-scale roughness"). Any interpolant through rough whole-minute values keeps its peaks within one 15-s sample
of them, so detections now cluster at the whole minute and the sample before it, not on it.

Two ways to randomise the 15-s peaks fail:
- a stochastic bridge large enough to do it would break the 1-cm seismic class;
- one sized to the signal would depend on the scenario.

So the rest of the bias goes only with a smoother late discrepancy.

**Round 3 (generator v2-season-8).** The smoother late discrepancy removes most of the bias. Same 40 paired
episodes, generated with the both-waves fit (the shipped late-only v2-disc-3 was not rerun on them; its late
trigger rates above are within 0.03 of the both-waves fit's below Mw 8.6):

- Late triggers (more than 6 h after the origin) fall from 576 to 183, that is 0.58 → 0.18 per DART-day.
- Their phases are 52 / 53 / 34 / 44. χ² (3 df) is 5.1, against 27 in round 2.
- Over all triggers, the share of burst starts at whole minutes is 0.26 (uniform 0.25), and χ² over the 60
  seconds (59 df) is 69, against 92 in round 2 and 234 before.
- Event-mode hours: median 3.8 (round 2: 4.8), 90th percentile 16.9 (19.2).
- Flat triggers: 85 of 541 (round 2: 237 of 975).

The cubic stays exact. Setting `CUBIC_CAP_M = 0` turns it off, back to dartsim-2's line.

Toy check (`emulate` on a rough late wave, 120 seeds, detecting-sample phase): whole-minute share 0.36 with the
line and 0.24 with the cubic (uniform 0.25).

## 3. Magnitude stream

### Data and split

`data/v2/magstream/events.json` pins the ComCat histories (`includesuperseded`) of every M ≥ 7 event from
2014-01-01 to 2026-12-01: 178 events. ci38457511 (Ridgecrest 2019) returns HTTP 502 with `includesuperseded` on
every retry and is left out.

The split was fixed before any fit (`split.json`, commit 23e0ae8):

- held out: every V1 event whose split is not `dev`, plus every other event with sha256(id) mod 3 = 0;
- train: the rest, 105 events (73 held out).

Rows are V1's `comcat_versions` rows, from V1's `extract_versions`.

### Model

There are five channels:

| Channel | What it covers |
|---|---|
| `at` | NTWC origins (Mi) |
| `us_fast` | NEIC non-moment origins |
| `us_ww` | W-phase (Mww origin or moment tensor) |
| `us_body` | Mwb/Mwc/Mwr/Mw solutions |
| `us_ff` | Finite fault |

Each channel has:

- **Presence.**
- **First delay.** log τ = β(Mw − 7.5) + a 1- or 2-component normal mixture, chosen by BIC, truncated at 24 h.
- **Further releases.** Each continues with a fitted probability. Gaps are scale-free: log(g / τ_prev) is normal,
  truncated at 62 s.
- **First magnitude.** With probability `p_exact`, it equals the final Mw; otherwise it is the rounded
  N(Mw + a + b(Mw − 7.5), σ e^{γ(Mw−7.5)}), with γ in [0, 1.5]. Fitted by maximum likelihood on the rounded
  values.
- **Revisions.** round(N(Mw + ρ(M_prev − Mw), τ)).
- **Categorical parts.** Magnitude types and row patterns.
- **Offsets.** Location (robust) and mechanism-angle offsets.

`sample()` emits V1 rows. `logpdf()` is the exact density of a stream up to any time t: presence, truncated delays,
gaps, censoring of the next release, magnitudes, types, patterns, locations. This is the p(solution | scenario)
the oracle needs. `magnitude_logpmf()` is the magnitude part alone.

The fit uses train events from 2017 on (72 of 105). The median first W-phase delay was 33–41 min in 2014–2016 and
16–20 min from 2017 on. The emulator models present-day operations.

### Gate

On the 58 held-out events from 2017 (`gate.json`):

| Check | n | Value | Pass |
|---|---|---|---|
| First released magnitude, 90% coverage | 58 | 0.948 | yes |
| First W-phase magnitude, 90% coverage | 58 | 0.966 | **no** (2 misses; 5.8 expected) |
| KS, first release delay | 58 | p = 0.031 | **no** |
| KS, first W-phase delay | 58 | p = 0.529 | yes |
| KS, first delay `at` | 42 | p = 0.042 | **no** |
| KS, first delay `us_body` | 34 | p = 0.144 | yes |
| KS, first delay `us_ff` | 36 | p = 0.165 | yes |
| KS, first delay `us_fast` | 2 | (n < 5) | yes |

**How coverage is measured.** Magnitudes sit on a 0.1 lattice, so coverage is that of the randomized PIT (Czado,
Gneiting & Held 2009): the share of F(m−) + V·p(m) in [0.05, 0.95]. The conservative lattice interval covers
0.966 and 0.983. The randomized PITs pass KS (p = 0.17 and 0.21).

**Order of work.** The first fit and gate (all train events, single log-normal delays, homoscedastic magnitudes,
lattice intervals) failed:

- coverage 0.972 and 0.986 (n = 72);
- W-phase delay KS p ≈ 0.

The era cut, the delay mixture, the scatter growing with Mw, the exact-match share and randomized-PIT coverage were
then chosen from train-set diagnostics only. In-sample W-phase PIT KS went from p = 0.014 to 0.42. The gate was then
run once more. The held-out set has now been seen twice, so a clean re-test needs new events (after 2026-12-01).

**What fails, and why.**

- **W-phase coverage** sits 1.6 points above the band. With n = 58 and a true 90%, P(≤ 2 misses) = 0.06. Even a
  correct model fails the 85–95% band about 18% of the time at this n.
- **NTWC delays.** Held-out delays run longer than predicted (mean PIT 0.59). The train events show the same drift:
  the median rose from 8.7 min in 2017–2020 (n = 21) to 10.2 min in 2021–2026 (n = 35). The first-release KS fails with it, since NTWC
  is usually first.
- **Multiple testing.** Seven KS tests are run. With Holm's correction, the smallest p (0.031) passes.
- **Finite-fault presence** is higher held out (0.61) than fitted (0.40). This is outside the gate; it is noted for
  the oracle.

### Options (for the lead)

- **A.** Accept as is, with this page.
- **B.** Add a year trend to the NTWC delay, and re-test on events after 2026-12-01.
- **C.** Restate the gate with binomial tolerance for coverage (95% range at n = 58: about 0.83–0.97) and a
  Holm-corrected KS family.

Recommendation: **C**, and **B** when new events accrue.

### magstream-2 (2026-12-21: red-team findings 4, 6, 11 and the MT and finite-fault parts of 12)

The red team's season m2r1 showed solution streams no real ComCat history has. magstream-2 (`src/tsunamisim_v2/
magstream.py`, refit on the same train split) changes the stream; the oracle's ComCat term is now
`magstream.loglik` itself (vectorised over scenarios), so generator and oracle share one density.

| Cue in m2r1 (500 episodes, every 4th) | m2r1 | Real (V1, 29 events; ComCat from 2017, 131 events) | magstream-2 |
|---|---|---|---|
| Negative depths (origin / MT / FF rows) | 114 / 16 / 13 | 0 | none: every depth is on its channel's real lattice above its floor |
| Depths below 5 km (origin rows) | 178 | 1 | see the cue counts in section 2 |
| First us release without an origin | 122 | 1 (V1); 1 of 131 (ComCat) | every us first release carries its origin |
| No origin product in 24 h | 8 | 0 | 0 (NEIC's W-phase channel is always present: 130 of 131) |
| MT centroid time within 10 s of the hypocentre | 1042 of 1042 | 64 of 370; median lag 24 s, q90 62 s | log-normal lag scaled by the row's magnitude |
| Finite-fault origin time date-only / mag 4 decimals / depth 2 decimals | 267 / 253 / 239 of 267 | date-only or none up to 2026-04 (59 of 125 date-only); the two latest events copy the NEIC origin | FF copies the latest NEIC origin (3-decimal lat/lon, its depth precision and time); Mw to 4 decimals as an exact cell |
| `at` outside Alaska: lat/lon > 1 decimal / depth not whole km | 412 / 408 of 412 | 1 decimal, whole km | 1 decimal, whole km |

How each enters the likelihood (the rule: every rounding is a cell probability):

- **Depths.** The free part of each channel's depth is a Gaussian (or, for the W-phase grid, its nodes) around the
  scenario's depth, truncated or absorbed at the channel's floor; fixed depths (NEIC 10 and 35 km, NTWC 10 and
  33 km, the W-phase default 23.5 km) are probability masses. A reported depth enters as its cell's probability.
- **First releases.** NEIC's first release always pairs the origin with whatever else it carries, as ComCat's do
  (130 of 131). An `mww` origin may still precede the first moment tensor: it does in 58 of 131 ComCat events from
  2017 on and 9 of V1's 29, so the red team's proposed rule "mww only after an MT" would be unrealistic; the share
  is kept as fitted (m2r1: 103 of 465 episodes).
- **MT centroid times** lag the hypocentre by a log-normal delay scaled by the row's own reported magnitude (none
  for a share of rows). The delay depends on released values and scenario-free draws only, so it adds no term.
- **Finite faults** copy the latest NEIC origin released before them: a deterministic function of released rows.
  Their 4-decimal Mw is an exact cell.
- **Release seconds** are whole seconds: the first and anchored delays enter as one-second cells; gaps are drawn
  from the recorded seconds, so their terms are scenario-free.
- **What the agent sees** (presentation v2-present-3, `docs/runner.md`). Moment tensors show their centroid time,
  moved by the display's origin offset, so the lag after the alarm's origin is the generator's. Finite faults show
  the displayed time of the NEIC origin they copy. Origin solutions are written at the internal whole-minute origin,
  so they keep the display's per-solution jitter; otherwise the internal origin could be read back. The other way
  would be to draw origin-time errors in the generator.

**Gate, re-run** (`gate.json`, 58 held-out events from 2017; the held-out set has now been seen three times):

| Check | n | Value | Pass (as stated) |
|---|---|---|---|
| First released magnitude, 90% coverage | 58 | 0.948 | yes |
| First W-phase magnitude, 90% coverage | 58 | 0.966 | no (inside decision 12's binomial band 0.83–0.97) |
| KS, first release delay | 58 | p = 0.019 | no (passes under Holm: 0.019 > 0.05 / 8) |
| KS, first W-phase delay | 58 | p = 0.529 | yes |
| KS, first delay `at` | 42 | p = 0.042 | no (passes under Holm) |
| KS, first delay `us_mwb` / `us_mwc` | 25 / 22 | p = 0.522 / 0.111 | yes |
| KS, first delay `us_ff` | 36 | p = 0.216 | yes |
| KS, first delay `us_fast` | 2 | (n < 5) | yes |

The same three checks fail as stated as in magstream-1, and all pass under decision 12's restated gate (binomial
tolerance for coverage, Holm-corrected KS family; the smallest p, 0.019, is above 0.05 / 8). Presence, held out
against the model: `at` 0.71 / 0.79, `us_ff` 0.61 / 0.42, `us_mwb` 0.42 / 0.44, `us_mwc` 0.37 / 0.29. A clean
re-test still needs events after 2026-12-01.

Not done: a `pt` (PTWC) channel. PTWC's own products are withheld in V1, and the V3 plan (decision of
2026-12-21) makes the agent's own seismic analysis the PTWC solution.

### Final-solution error layer (decision 15)

**Decision** (the lead, 2026-12-18; it becomes PLAN decision 15 at merge):

1. **Truth mode.** M2 uses continuous mode, as decision 8 already says: truth is a fresh prior draw, and the oracle
   uses the catalogue as an importance proposal, with SE ≤ 0.015 on every scored probability. Catalogue mode stays
   only as a test and debug mode: it is never the default and never used for a gate. This also removes the exploit
   of an agent that holds the catalogue matching rows.
2. **A hidden released-solution error layer.** Released moment tensors and finite faults describe a source that
   differs from the true slip. Each episode gets a hidden "final solution" error between the true source and what
   the products report: centroid (horizontal and depth), strike, dip, rake and Mw. Every released solution scatters
   around that final solution, keeping magstream's existing within-history model. The oracle integrates the layer
   exactly: Sherman–Morrison for the Gaussian terms, a short quadrature for Mw.
3. **Calibrate it from data, not from guesses.**
   - (a) Point-source spreads come from independent solutions of the same M ≥ 7 events, 2014 on: USGS W-phase,
     GCMT and the USGS finite-fault centroid. The inter-catalogue spread is a lower bound on the error against the
     truth.
   - (b) A tsunami-level check: in the synthetic world, the DART log-ratio of a forecast from the released solution
     against the truth should be about the real source-error spread, σ_src² ≈ σ_M1b² − σ_M1a². The provisional
     round-4 numbers are 0.65 and 0.47, so σ_src ≈ 0.45. Report (a) and (b), and do not tune one to the other.

**What the layer does** (`magstream.final_solution`):

- The generator draws seven standard normals from its own stream, which gives the episode's final solution F.
- The true centroid moves north and east by N(0, σ_h²) km each and down by N(0, σ_z²) km.
- Strike, dip and rake move by N(0, σ²) degrees each, and Mw by N(0, σ_Mw²).
- The hypocentre does not move: origin rows still scatter around it.
- The stream is then `sample(F, ...)`. magstream's spreads were fitted against ComCat's final solution, not against
  the truth, so F is what those spreads describe.
- The draw is kept in the hidden manifest row.

**Calibration (a)** (`scripts/v2_final_error.py fit` writes `data/v2/magstream/final_error.json`). There are three
solutions per event:

- **W:** the final USGS W-phase moment tensor, from the pinned ComCat histories (177 events).
- **G:** the GCMT centroid moment tensor (176 matched). ComCat holds GCMT only to mid-2016, so these are new GCMT
  NDK files, pinned.
- **F:** the USGS finite-fault model (135 events), new FSP files, pinned. Its centroid is the moment centroid, its
  plane the dominant segment's, and its rake the moment-weighted mean.

The method:

- Each moment tensor's nodal plane is matched to the finite-fault plane.
- Robust (MAD) variances of the pairwise differences give V_WG, V_WF and V_GF.
- The three-cornered hat, σ_W² = (V_WG + V_WF − V_GF)/2, separates the W-phase's own error, assuming independent
  errors.
- The layer comes from the 67 shallow-thrust events (rake 45–135° on the matched plane, W-phase centroid at most
  70 km deep). All 135 events give nearly the same numbers.
- Strike and dip are the exception. USGS finite-fault models take their plane from the W-phase nodal plane, so W and
  F share that error: V_WF is only 2.4° in strike, and the hat puts the finite fault's strike error at 0. For those
  two, the layer is sd(W − G)/√2, the W–GCMT pair with equal variances.

| Layer component | Value | Bootstrap 90% range (W, hat) | Pairwise robust sd WG / WF / GF |
|---|---|---|---|
| Horizontal, per axis | 14.4 km | 9.4–17.2 km | 19.6 / 17.6 / 16.7 km |
| Depth | 5.5 km | 1.9–7.7 km | 6.8 / 8.0 / 7.0 km |
| Strike | 4.3° (WG/√2; the hat gives 3.2°) | 0–5.6° (hat) | 6.1 / 2.4 / 4.7° |
| Dip | 3.2° (WG/√2; the hat gives 2.6°) | 0–3.6° (hat) | 4.6 / 2.9 / 4.0° |
| Rake | 7.7° | 4.6–10.0° | 10.1 / 7.6 / 6.5° |
| Mw | 0.033 | 0.013–0.040 | 0.042 / 0.045 / 0.040 |

**From a lower bound to the truth.**

- Errors shared by all three solutions cancel in every difference: the 1-D Earth models, the station geometry, and
  the point-source or smooth-slip picture of a heterogeneous rupture. So the hat gives a lower bound on the error of
  ComCat's final solution against the true source.
- The layer uses that lower bound as it is, with no inflation. Check (b) measures how much it leaves out.
- For comparison, the within-history spreads magstream had before are 1 km (W-phase centroid) and 0.5–1°
  (mechanism), about 15 and 5 times smaller.

**Check (b)** (`scripts/v2_final_error.py check` writes `data/v2/magstream/final_error_check.json`; decision 15,
3b and its continuation, point 4). This is a DRY RUN on the partial store: 255 of 602 unit sources.

**Setup.**

- 253 synthetic events, prior draws restricted to the store, Mw 7.50–9.18 with a median of 7.81. 44 events had no
  W-phase release within 24 h, and 3 had a forecast source off the store.
- **The forecast is a point source, not a finite fault.** The released final W-phase's Mw and centroid go
  through the prior's median rupture (Allen & Hayes length and width, uniform slip, centred on the nearest unit
  source). M1b forecasts from USGS finite faults, so this forecast carries more shape error of its own. The
  `true_point_source` line, the exact true Mw and centroid through the same recipe, shows how much.
- **The metric is M1's cleaned first-wave ratio** (`published.fw_peak_clean`): forecast / record, window
  [onset − 5, onset + 35] min around the forecast's onset, best shift ≤ 5 min, the record's baseline a line through
  its pre-arrival hour. Both series are taken without the coseismic offset.
- **Three worlds for the record:**
  - the true series;
  - the true series with the generator's station discrepancy (`data/v2/discrepancy/discrepancy.json`, then
    v2-disc-1, before the additive residual);
  - that plus white noise, its σ drawn per DART from M1a's held-out DARTs (median 4.8 mm).
- DARTs with a true first-wave peak of at least 1 cm (7,292 DART-events). The SNR ≥ 10 subset has 1,584.
- The statistics are M1's: σ_ln, and the one-way split by event (method of moments) into σ between and σ within.

**Targets (cleaned metric).**

- With the discrepancy: M1b raw USGS on megathrust events, 0.62 total (0.47 between, 0.45 within).
- Without it: √(σ_M1b² − σ_M1a²) with M1a's held-out DARTs, 0.59 total (0.47 between, 0.40 within). M1a's 0.20
  includes the published sources' own error, so this is a lower bound for source error.
- **Like-for-like real target** (M1, 2026-12-19; `scripts/v2_m1ps.py`, `data/v2/m1/pointsource/wphase.json`).
  This forecast uses the same recipe as the check: the W-phase Mww and centroid, the Allen & Hayes median
  rectangle, a slab-like plane, rake 90°, 5–60 km, uniform slip, rigidity 4e10 and the 4′ frozen solver, scored
  on the cleaned first-wave peaks of M1b's 11 megathrust events.
  - **All usable DARTs** (97 DARTs over 11 events): median 0.75, σ 0.61, 0.46 between, 0.47 within, 26% within
    20%. This is the target, because the check uses all DARTs.
  - M1b's DART set (70 DARTs): median 0.63, σ 0.60, 0.47 between, 0.47 within.
  - For comparison, the W-phase plane gives median 0.82 (σ 0.64), and the USGS finite fault median 0.84 (σ 0.59).
  - M1's prospective check pooled 3 new DARTs into M1b's set: median 0.83, σ 0.62, 0.44 between, 0.45 within. It
    does not change the layer's inputs materially.
  - Against it, the row below with the discrepancy and noise gives 0.48 (0.39 between, 0.31 within), median 0.69
    (0.82 at SNR ≥ 10). The shortfall is mostly within events. The check is re-run against this target, with the
    v2-disc-2 discrepancy, once the physics agent's kinematic rupture timing (time-shifted superposition, a shared
    function, off by default) lands. Instantaneous sources have no directivity, which may be why the world lacks
    DART-to-DART spread.

| Forecast, record | σ_ln total | σ between | σ within | Median ratio |
|---|---|---|---|---|
| Released with layer, true series | 0.42 | 0.39 | 0.20 | 0.90 |
| Released with layer, with discrepancy | 0.44 | 0.38 | 0.24 | 0.89 |
| Released with layer, with discrepancy and noise | 0.48 | 0.39 | 0.31 | 0.69 |
| Same, SNR ≥ 10 | 0.45 | 0.42 | 0.25 | 0.82 |
| Released without layer, with discrepancy | 0.41 | 0.35 | 0.23 | 0.89 |
| True point source, true series (shape error alone) | 0.32 | 0.26 | 0.18 | 0.92 |
| True point source, with discrepancy | 0.35 | 0.26 | 0.23 | 0.91 |

**Reading.**

- **Neither total is reached.** With the discrepancy the world gives 0.44–0.45 against M1b's 0.62. Without it,
  0.42 against 0.59.
- **Between events the world comes close:** 0.38–0.42 against 0.47.
- **Within an event it falls far short:** 0.20–0.25 against 0.40–0.45. This holds even though the forecast here
  is a cruder point source than M1b's finite fault.
- The released-solution layer moves the whole source rigidly (centroid, mechanism, Mw), so its error is mostly
  shared by all of an event's DARTs. It adds only about 0.1 to σ within. The station discrepancy adds about 0.13
  within (√(0.24² − 0.20²)).
- So **the within-event source error of an early solution (about 0.40, M1's reading) has no counterpart in the
  world.** In the real world a USGS finite fault misses the DART-to-DART pattern by about 0.40 beyond
  propagation. In the world, released solutions know the truth's DART pattern too well, and the forecasting task
  is easier than reality there.
- **Options, for the lead:**
  - A within-event slip-shape error between the truth and the released solutions. For example, a finite-fault
    product drawn as the truth's slip times an independent log-normal k⁻² field, which reaches DARTs as a
    DART-to-DART error.
  - Rougher prior slip (larger α), if the prior is too smooth compared with real ruptures.
  - Accepting the gap and saying so in the realism notes.
- The noise rows show that at low SNR the white-noise record biases the peak ratio (median 0.69). The SNR ≥ 10 row
  is the cleaner comparison.
- This rests on a partial store biased to small events, with more and farther DARTs per event than M1b's
  70 DARTs over 11 events. It is repeated on the full store when greens.npz exists:
  `scripts/v2_final_error.py check --store <greens.npz>`.

**magstream's own tests** pass unchanged. Its held-out gate is not re-run: decision 12 requires a fresh re-test
later.

The continuous-mode dry run with the layer (DRY RUN dry2), and why its oracle cannot yet be certified, are in
[oracle.md](oracle.md).

### Magnitude-stream re-test on new events (2026-12-22)

The PLAN (M2, "Magnitude stream") asks for a re-test on M ≥ 7 events after 2026-12-01, because the held-out set has
been seen three times. By 2026-12-22 ComCat lists one such event. The maintainer decided (2026-12-22) to run the
checks on that event, record them as descriptive, ship V2, and repeat the re-test in the follow-up update.

**How it is run.** `scripts/v2_fit_magstream.py retest` (add `--offline` to re-read the pinned raw files):

- ComCat search: M ≥ 7, `starttime=2026-12-01`, `endtime=2026-12-22`. Both ends are fixed in the script.
- Each event's detail with superseded products, through V1's fetcher (`fetch_comcat.http_get`). Raw files go under
  `raw/v2/magstream/retest/`. `data/v2/magstream/retest_events.json` pins each file's URL, retrieval time (UTC),
  bytes and SHA-256.
- The stream is built as for the fitted events (`extract_versions`, then `magstream.event_stream`).
- `magstream.gate` runs with the fitted `params.json` on the new events only. Each event's own PITs come from the
  module's functions with the gate's seeds, and are checked against the gate's output.
- Output: `data/v2/magstream/retest.json`.

**The event.** us7000u727, East of Hokkaido, Japan, 2026-12-18 12:54:45 UTC, depth 79.744 km. Final magnitude at
retrieval: Mww 7.1. Retrieved 2026-12-22 16:52:43 UTC, 99.97 h after the origin, so the whole 24-h window the model
covers is observed. The last origin, moment-tensor or finite-fault update in the file is at 2026-12-18 18:56:07 UTC.
The event is only days old, and ComCat may still revise its products or its final magnitude; the pinned file is the
snapshot used.

What the stream holds within 24 h:

- `us_ww`: one release at 17.35 min (Mww 7.1, origin and moment tensor).
- `us_mwc` at 117.4 min and `us_mwb` at 117.45 min (both 7.1).
- `us_ff`: four releases, the first at 288.67 min.
- No `us_fast` release.
- No `at` release. NTWC's origin (Mwp 7.2, automatic) is in ComCat, but its updateTime is less than 60 s after
  its own event time (0.9 s before the event's origin time). V1's `extract_versions` flags such a row
  `release_suspect`, since it is not a real publication time, and the stream drops it, as it does for the fitted
  events. So NEIC's W-phase solution is the first release.
- A finite-fault row dated 56.82 days before the origin is outside the stream's window (0 < delay ≤ 24 h) and is
  left out.

**Values for this event** (`retest.json`, `events`):

| Check | Value | Inside the central 90% |
|---|---|---|
| First released magnitude (`us_ww`, Mww 7.1) | rPIT 0.2526; lattice interval 6.9–7.5 | yes |
| First W-phase magnitude (Mww 7.1) | rPIT 0.6666; lattice interval 6.9–7.2 | yes |
| Delay PIT, first release (17.35 min) | 0.8255 | |
| Delay PIT, first W-phase (17.35 min) | 0.4325 | |
| Delay PIT, first `us_mwb` (100.1 min after the W-phase) | 0.6869 | |
| Delay PIT, first `us_mwc` (100.05 min after the W-phase) | 0.3601 | |
| Delay PIT, first `us_ff` (271.32 min after the W-phase) | 0.6624 | |
| Delay PIT, first `at` / `us_fast` | none (no release) | |

The first-release delay PIT compares NEIC's W-phase solution with the model's first release, which includes the
NTWC channel (its presence for this event is 0.7525 in `gate.presence`). The NTWC origin is missing from the stream
only because its release time is unknown.

**What this does and does not show.** One event cannot test coverage: at n = 1 the 95% binomial range for a 90%
interval is [0, 1], the whole range. Nor can it test the delay distributions: a KS test of one PIT says nothing
about a distribution. The gate's own output for the event is kept under `gate` in `retest.json`, as the function
returns it. Its coverage values are 1.0 for both magnitudes, which fail the 0.85–0.95 band by construction at
n = 1, and its KS statistics reduce to D = max(u, 1 − u). Neither is read as a result.

**NTWC delay drift.** The PLAN adds a year trend to the NTWC delay if the re-test still shows the drift. The train
events' median first `at` delay is 8.72 min in 2017–2020 (n = 21) and 10.16 min in 2021–2026 (n = 35), as
`retest.json` recomputes it. This event gives no NTWC delay, so the question is not answered. Three fitted events,
all from 2026, have the same flag on their only NTWC origin: us7000t1bu (2026-07-17), us6000tjl2 (2026-08-10) and
us6000uee5 (2026-11-30). The follow-up re-test needs NTWC origins with real release times to answer it.

**Decision.** V2 ships on the maintainer's decision, with this check recorded. The re-test on new events is repeated
in the follow-up update, with a later window, once enough M ≥ 7 events exist; the requirement stays open until then.

## Data pins and licences

| Data | Where | Licence | nc |
|---|---|---|---|
| USGS ComCat event histories (179 M ≥ 7 events) | `data/v2/magstream/events.json` (URL, SHA-256 per file); raw under `raw/v2/magstream/` | Public domain (U.S. Government work) | false |
| USGS ComCat event histories, re-test (1 M ≥ 7 event, 2026-12-01 to 2026-12-22) | `data/v2/magstream/retest_events.json` (URL, retrieval time, SHA-256 per file); raw under `raw/v2/magstream/retest/` | Public domain (U.S. Government work) | false |
| GCMT catalogue, NDK (87 monthly files 2014–2025 and the quick-CMT file for 2026; layer calibration) | `data/v2/magstream/final_error_sources.json` (URL, SHA-256, citation); raw under `raw/v2/final_error/gcmt/` | Global CMT Project: free for research use with citation (Dziewonski et al. 1981; Ekström et al. 2012); no formal licence stated | false |
| USGS finite-fault models, FSP (135 events; layer calibration) | `data/v2/magstream/final_error_sources.json`; raw under `raw/v2/final_error/ffm/` | Public domain (U.S. Government work) | false |
| NOAA NDBC DART yearly files (41 stations; 56 with the M3 zones') | `data/v2/realdays/manifest.json` and `manifest_<zone>.json`; raw under `raw/v2/realdays/dart/` | NDBC: public domain. Partner-owned stations (JMA, BoM, FERHRI, PMEL 4G; with the M3 zones also INOCAR, SHOA, DIMAR and Cooperative Effort DART 4G): "distributed openly by NOAA NDBC; no separate licence stated" (V1's wording) | false |
| NOAA CO-OPS water levels and predictions (23 stations) | `data/v2/realdays/manifest.json` | Public domain (U.S. Government work) | false |
| IOC Sea Level Station Monitoring Facility (39 stations) | `data/v2/realdays/manifest.json` | CC BY-NC 4.0 | **true** |
| V1 DART records (noise library, seismic model, gate) | `data/v1/events/*/dart/` (already pinned by V1) | as V1 | as V1 |
| M1 first-slice hindcasts (DART gate signals) | `runs/v2/hindcast/pacific_4m_sf0.985/` (main checkout; git-ignored) | generated | false |

## Choices for review

1. **Real days in blocks.** 73 blocks of 5 consecutive days instead of 365 independent days, to keep IOC requests
   down. Days in a block share weather regimes.
2. **Exclusion rule.** No M ≥ 7 anywhere, at any depth, within the 14-day data span, rather than only Pacific or
   tsunamigenic quakes. Stricter than needed.
3. **Extra gauges.** V1's 16 extra gauges are in the pool (unscored).
4. **Pacific-only DARTs.** By WMO block. Indian Ocean (23xxx) and Atlantic/Gulf (41xxx, 42xxx, 44xxx) DARTs within
   9,000 km of a zone point are left out.
5. **CO-OPS predictions.** 6-min (V1's spline) instead of V1's first choice of 1-min, which saves one request per
   station-block.
6. **Real DART event-mode data is not reused.** Only real 15-min (T=1) rows serve as background. The real day's
   event-mode history is recorded, so a synthetic episode can drop or flag days on which the real buoy was in event
   mode.
7. **DART 1-min/15-s noise** is the flagged AR(2) fallback, from V1's real 1-min data, not from the anchor day.
8. **Not emulated: seismic waveforms on the DART.** The seismic model decides whether and when a station triggers,
   but the 15-s burst values carry no seismic oscillation. V1's spike mask would remove most of it anyway.
9. **Magstream era.** Events from 2017 on only, for present-day NEIC operations.
10. **Magstream gate statistics.** Randomized PIT for discrete magnitudes.
11. **Station tide scale.** V1's `station_tide_scale` reads V1's event directories. With the raw root redirected,
    it finds none, so real days use scale = None (the unit check passes). This matches V1 for gauges without V1
    history.
12. **Manifest size.** `data/v2/realdays/manifest.json` lists every raw file (source, path, URL, bytes, SHA-256),
    with licences per source. That is about 1.3 MB for 23 blocks and about 3.5 MB expected for the full pool.
