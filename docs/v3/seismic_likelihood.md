# The seismic desk: the generator's synthesis and the oracle's seismic likelihood (draft, 2026-12-24)

Status: built and tested on branch `v3-seis-lik` (not merged); cost measured on one box. Decisions L1–L9 were taken
on 2026-12-24 (L4 B and L6 B built; L9: calibrate on real earthquakes first) and C1–C5 on 2026-12-25 (C1 B, C2 C and
C3 B built; C4 built as a low-pass of the synthetic only; C5 B checked, and built exact but off by default). The
calibration (W band), the decisiveness measured again and phase 3 (what was built, a defect in the noise fit, the
C5 B check, and what the remaining uncertainty means for the score) are below. Decisions C6–C8 were taken on
2026-12-25 (C6 C; C7 B, by the maintainer: accept the decisive desk, the event error on, stated in the docs; C8 to
V3.1); phase 4 (the desk finished for V3: the zero-phase low-pass in the store, the event error on, the P band
calibrated and added, G7 passed, G6 failed by a rule a correct oracle could not pass on this desk: C12) is its own
section below.
This file is the design and the results for the synthesis and the likelihood that `seismic.md`, section 6, left as
the next step. It does not change `seismic.md` or `oracle.md`.

Code: `src/tsunamisim_v3/seismic/` (`store.py`, `synth.py`, `noise.py`, `lik.py`; numpy and scipy only),
`tests/test_v3_seismic.py`, and scripts, among them `v3_seis_ptimes.py` (the first-P table, pinned as
`data/v3/seismic/wstore_v1_ptimes.json`), `v3_seis_engine_check.py` (against Pyrocko), `v3_seis_lik_bench.py` (cost),
`v3_seis_superposition.py` (G1 on the real store), `v3_seis_false_signal.py` (the false-signal test, ready for real
noise), `v3_seis_sbc.py` (G6 and G7 on the bench's runs) and `v3_seis_g6_power.py` (how often G6's rule fails a
correct oracle).

## What the oracle conditions on

A seismic episode releases, per station, the W-phase record (Z, N, E at 1 sample/s, store v1) and, when the P-window
store exists, a vertical P window at 5 samples/s. A channel's record is real noise before the origin (the agent sees
the hour before it) and, after it, the generator's noise plus the row's synthetic with a model error. Samples reach
the agent at their time plus the network's latency, in time order. The oracle's seismic term is the exact log density
of every released sample after the origin given the record before it, for every catalogue row, at every oracle minute.
Nothing is reduced: no band-limiting, no window statistics, no decimation. Sufficiency is therefore trivial; the work
is in computing the full-data likelihood fast enough.

## The synthesis (generator)

A catalogue row is a slip vector on the zone's unit sources (V2's catalogue), a hypocentre and its rupture timing
(V2's `kinematic.Kinematics`: rupture speed below and above 15 km, rise time). On a channel (station s, component c,
lattice t = k dt from the origin):

    x_r[k] = sum_n b_r[n] sum_{j in r} slip_rj U_jsc[k - n - k_rj]

- **U_jsc**, patch j's response to 1 m of slip: the store's elastic10 traces at the patch centre's depth and distance
  (nearest node), weighted for the patch's double couple (strike, dip, rake; moment mu L W with mu = 4e10 Pa, the
  prior's rigidity) and rotated to Z (up), N, E with `index.json`'s formula (`store.g10_to_zne`). Each node's trace
  is cut to a pre-P window: zero before t_P − 10 s, a 5 s raised-cosine taper, its mean over the 20 s before the
  window removed (`store.PWindow`, `seis-pwindow-2`, decision C2 C; it was t_P − 60 s with a 20 s taper until
  2026-12-25, and the calibration script keeps that setting; t_P is the store's own first arrival, `begin` = p, P, diffracted P, tabulated by
  fomosto on the store's earth model and receiver depth for every node: 70.5–71.9 s at 5°, 769.5–778.9 s at 90°).
  The window removes QSSP's pre-P numerical noise and makes every response exactly zero before its window, which
  the likelihood uses to skip work. Responses are kept in float32 (that is their definition: the generator's signal is
  built from exactly these values); every sum is in float64.
- **k_rj**, the rupture front's arrival at the patch centre (`kinematic.unit_onsets_s`), rounded to whole seconds by
  definition (`synth.ONSET_DT_S = 1`). A whole second is 1 sample at 1 s and 5 at 0.2 s, so every shift is exact on
  both lattices; nothing is interpolated.
- **b_r**, the rise time as a discrete kernel, `kinematic.lag_weights(0, rise, dt)` (V2's: the linear interpolant
  convolved with a unit boxcar), applied once to the row's sum since it is the same at every patch.
- **Geometry**: spherical distance and azimuths with geographic (WGS84) latitudes turned into geocentric ones first,
  tan ψ = (1 − f)² tan φ (`store.geometry`; decision L6 B, implemented 2026-12-25), as the store is spherical.
- **Depth nodes never across a layer interface** (`GFStore._depth_nodes`, added 2026-12-25): QSSP puts a source at
  an interface depth into the layer below, so a store's node at 10 km or 18 km belongs to the deeper layer. A point
  whose nearest depth node lies across one of the model's interfaces (ak135-f average: 3.0, 3.3, 10.0, 18.0, 80.0 km)
  takes the node above instead; an interpolation keeps only the point's side. Generator and oracle use the same rule,
  so exactness is untouched; it removes the seams measured below ("Store v1.1").
- **Stations**: a station is used for a zone only if every unit source of the zone is within the store's 5–90°, so the
  station set never depends on the row. With EarthScope's LHZ stations of the networks in `seismic.md` (S4; AU and CN
  did not come back from the federator and are not in the counts): Kuril–Kamchatka 410, Japan Trench 409,
  Cascadia 378, Aleutians 222, Peru–Chile 88.

Everything is linear in slip and time-invariant, so a row's synthesis is the sum of its patches' (the superposition
test) and any linear filter of it is the same synthesis applied to the filtered responses, which the oracle uses.

## The noise: what the generator injects and what the oracle assumes

V2's lesson: the oracle's gauge noise model missed a slow residual of the real records and read it as signal. The
seismic term must not repeat this, so the oracle's noise model must be the noise the generator injects, not a model
of real noise that might be wrong. Three ways to get there (decision L1):

- **(A) Recommended: the generator draws the noise after the origin from a model fitted to the real record before
  it.** Per channel and episode, an AR(p) model (`noise.fit_ar`: Yule–Walker on the longest gap-free run, order by
  BIC up to 32, mean and innovation sd; Burg's method since 2026-12-25, Yule–Walker before: see "Phase 3") is fitted on the samples of the hour before the origin that are released by
  the origin time (`noise.fit_at_origin`), which the agent sees. After the origin the generator draws from that model
  (`noise.simulate`): the run of samples that continues across the origin continues the AR recursion from the last p
  real samples; every run after a gap starts from the AR's stationary distribution. Gaps are the real record's own
  (outages from the downloaded day, missing at random). The oracle computes the same fit from the same visible samples,
  so its noise model is the generator's by construction: no residual it does not know about can exist. What the
  agent loses is realism after the origin: the noise there is Gaussian and stationary over the episode, without real
  transients (glitches, other earthquakes, storms building). It is still the station's own spectrum and level of that
  hour, in real gaps. The false-signal test (G5) measures how far real noise is from the fitted model.
- **(B) Real noise after the origin, with a per-station-day model.** The records stay real throughout and the oracle
  uses a model fitted to each station-day. The oracle is then exact only if the model is right; V2's failure is
  exactly this case. It needs the false-signal test as a pass/fail gate, and a fix when a station fails.
- **(C) Real noise screened for quiet windows, with a model.** As B, but windows with transients are rejected first.
  Closer to A's guarantee, but the screen is itself a model and the residual risk is B's.

## The likelihood (oracle)

For row r, station s's channels carry y = mean + A x_r(t − τ) + noise. A > 0 is the station's amplitude error,
N(1, σ_A²) truncated to A > 0 (or, since 2026-12-25, a scale mixture of such laws, decision C1 B: the W band's
`lik.W_BAND_ERROR`); τ its timing error on the whole-second lattice, P(τ) ∝ exp(−τ²/2σ_τ²) for |τ| ≤ τ_max.
Both are drawn once per station, band and episode and shared by the band's channels (decisions L3, L4 B: the W
band and the P window of one station have independent errors, each with its own law). Under (A), the density of
the samples after the origin given those before is a product of innovation terms (`noise.innovations`):

- in the run across the origin, sample k's innovation reads samples k, k−1, …, k−p with coefficients 1, −φ and sd σ;
- in a run that starts fresh after a gap, the first m = min(p, run length) samples have the exact innovations of the
  stationary N(0, Γ_m) (Cholesky Γ_m = L L′: row i reads samples a…a+i with coefficients L_ii (L⁻¹)_i, sd L_ii),
  then the AR rows.

With V_i(τ) the same coefficients applied to the row's synthetic shifted by τ, the row's part of the log density is
A b(τ) − A² c(τ)/2 with b = Σ u_i V_i / σ_i², c = Σ V_i² / σ_i² over the station's released innovations, u_i the
innovation of the data. The amplitude integral is closed (`lik.log_amp_integral`, written without cancellation):

    log ∫₀^∞ N(A; 1, s²)/Φ(1/s) e^{A b − A² c/2} dA = (b² + (2b − c)/s²) / (2P) − ½ log(1 + c s²)
                                                      + log Φ(q/√P) − log Φ(1/s),   P = c + 1/s², q = b + 1/s²

(b − c/2 when s = 0), the sum over τ is a log-sum-exp, and stations add. The term is the log Bayes factor of the row
against no signal (with zero signal b = c = 0 and the term is 0), so no row-free constant is dropped.

**The waveform-shape term (decision L9 C; prototype, built 2026-12-25, off unless set).** The generator adds a
random causal filter to each station's signal in a band: y = mean + A x(t − τ) + Σ_k g_k x(t − τ − l_k) + noise,
g_k ~ N(0, g²) drawn once per station and band, delays l_k > 0 whole seconds (`ModelError.shape_sigma`,
`shape_lags_s`; `lik.record(..., shape)`). Marginally over the taps the station's samples are Gaussian with
covariance C_n + g² B B′ (B the delayed copies), so the term stays closed: besides b and c the oracle sums the
products of the data with each delayed copy (b_k) and the copies' Gram matrix (G_jk), and per row, station, τ and
time a K × K Woodbury step (Cholesky of M = I/g² + G_bb) gives b′ = b − G_0b M⁻¹ b_b and c′ = G_00 − G_0b M⁻¹ G_b0
for the same amplitude integral, plus ½ b_b′ M⁻¹ b_b − ½ log det(I + g² G_bb). Zero signal still gives 0. Delays
only, so the signal stays zero before the origin whenever τ does. The products grow from 2 to (K+1)(K+4)/2 per τ,
and rows go in blocks of 2,000 to bound their memory.

**Exactness.** (1) Every released sample enters: the innovation of sample k counts from the time the last sample it
reads is released (V2's rule). Because samples are released in time order per channel (`SeismicTerm` refuses records
that are not), the counted innovations at any time are exactly those of the released prefix, and their product is the
density of all released samples given the record before the origin. (2) The noise model is a function of the samples
released by the origin time, a subset of what the agent has at every later time; the samples before the origin carry
no signal (the windowed responses are zero for at least τ_max after the origin, which `SeismicTerm` checks). (3) The
timing shifts are whole samples of every lattice, the amplitude integral is closed and τ is summed: nothing is
approximated. (4) Release times, outages, the station set and the channels' windows must not depend on the row (the
latency model of the tools stream, a parameter here; the P window's extent from the zone, not the truth).

**Speed.** The AR rows' V_i(τ) is the whitened synthetic (1, −φ) * x at k_i − τ. Whitening commutes with the
synthesis, so the oracle whitens each patch's response once per channel (one filter per patch, not per row) and
synthesises the rows from the whitened responses; with fewer rows than patches it whitens the rows' synthetics
instead. Each channel's responses are padded once, for only the lags its rows use (`synth.Shifter`), and a
(patch, onset) window shared by several rows is gathered once (`synth.rows_shifted`); the rows are then a sparse
product. b and c for every τ and minute come from one gather per τ; the start-up rows of fresh runs read the raw
synthetic. Rows are processed in chunks of bounded memory (64 MB).

**Interface.** `SeismicTerm(cat, timing, responses, channels, merr).loglik(rows, times, c0)` returns
[len(rows), len(times) − c0]: each row's cumulative seismic log likelihood at times[c0:] (s after the origin),
counting everything released before too, as `integrated.run_episode` needs per stage. The switch-over hook is one
line after V2's ComCat term: `L_cc += seis.loglik(U, grid[:cb] - origin, c0)` (`B` and the exact refinement copy
`L_cc`, so they include it). It needs the catalogue's rupture timing per (row, unit) entry and rise per row
(`synth.RowTiming`; V2's `oracle.Catalogue` does not carry the hypocentre unit, so the V3 catalogue must store the
onsets or the hypocentre). Once every oracle holds one row, the term moves no weight and can be skipped, as V2 skips
the stations.

## Tests (`tests/test_v3_seismic.py`, 46, 11 s)

Small synthetic stores (3 depths × 5 distances, a 1 s and a 0.2 s store with P windows), 6 patches, 3 stations
(Z/N/E; Z plus a 0.2 s P channel; Z/E with gaps), 6 rows with onsets and rise times:

- the weights and rotation against `index.json`'s formula; `fault_m6` (pure double couple, eigenvalues ±M0, 0);
  spherical geometry; node choice and the window;
- each patch's response against the store directly; exact onset shifts on both lattices; rise kernels sum to 1;
- **superposition**: every row's synthesis equals the sum of its patches' (shifted, convolved), to 1e-12 relative;
  batched rows equal single rows (1e-13);
- innovations against the dense multivariate normal (continuing run, fresh run, gaps): equal to 1e-8;
  simulated noise has white unit innovations (40,000 samples with gaps);
- **full data against the oracle's form**: the term against a brute force that shares no code with it (dense
  Gaussian conditionals of every released sample, Cholesky on the full covariance, the amplitude integral by adaptive
  quadrature, τ summed). Four model-error and noise settings, 9 times from 0 to 400 s, 4,154 samples: largest
  difference 4.4e-11 nats on log-likelihood ranges up to 2.3e5 nats; posteriors equal to 1e-13;
- **information feasibility**: perturbing every sample released after t (by 1,000 times the record's sd) leaves
  L(≤ t) bitwise unchanged and changes L(> t); out-of-order release is refused;
- stages (c0 > 0), row subsets (both whitening paths) and chunking give the same numbers; the truth row wins;
- added 2026-12-25: per-band model-error laws (L4 B) in the brute force; depth nodes never across an interface;
  geocentric latitudes; **the shape term** against a second brute force that factors each station's whole dense
  covariance (noise blocks plus g² Σ b_k b_k′, no Woodbury), two settings (2 and 3 delays, one with a plain P band):
  log Bayes factors equal to 2e-6 absolute, not only their differences; that brute force reduces to the first one
  without the term (1e-7); row blocks, stages and chunks give the same numbers; `record` adds the delayed copies.
- added in phase 3 (2026-12-25): the amplitude mixture (C1 B) against quadrature, its validation and its draws
  against the law, and in the dense brute force; **the event error (C5 B)** against a dense brute force over the
  grid (each point a scaled and shifted copy of the plain brute force), two settings; its paths (the underflow
  fallback forced, stages, row subsets, the grid's (0, 0) point equal to the plain term, the term without an event
  error unchanged, the shape term refused with it); its draws and grids; the window's room for τ_max plus the
  event shift (C2 C, on the pinned first-P table); the low-passed responses (C4) equal to the low-passed synthetic;
  Burg against Yule–Walker on a steep spectrum (AR(2) plus a slow drift: Burg's continuation within a factor 2,
  Yule–Walker's off by more than 4, roots inside the unit circle).
- added in phase 4 (2026-12-25): the zero-phase low-pass before the window (C6 C) against `sosfiltfilt` and a
  window written out by hand; the oracle on a low-passed store and with the P band's 0.2 s timing lattice and the
  event error on against the dense brute force; the event error on by default (C7 B); the P store's reader (axes,
  layer-bounded nodes, slots, start times, the window from `p_begin_s`); `seismic.config`; the noise's start-up rows
  by Levinson (`seis-noise-ar-3`) on a model with a reflection coefficient of 1 − 2e-5.

## Checks against Pyrocko (season-10, `wstore_v1_k12`, Pyrocko 2026.11.20)

| Check | Result |
|---|---|
| `fault_m6` vs `MomentTensor(strike, dip, rake).m6()`, 200 random | max abs diff 3.3e-16 |
| one patch (12 random stations, Z/N/E) vs `LocalEngine` `DCSource` | 1.4e-7 relative (float32) |
| three patches with onsets 0, 7, 19 s vs the engine's sum of time-shifted sources | 1.8e-7 relative |
| the same with a rise time: `lag_weights` vs Pyrocko's `BoxcarSTF` | rms difference 0.001–5 % (different discretisations of the boxcar; ours is V2's) |
| spherical (ours) vs WGS84 (the engine's) distance, 2,000 pairs | mean −0.005°, max 0.33°; a different 0.1° node for 65 % of pairs |

The engine checks give our code the engine's distance so that both use the same node; the last row shows the
geometry choice matters for which node is used (decision L6).

## Store v1.1 (2026-12-25): G2 again, the first-P table and the depth seams

The W band now uses store v1.1 (`v3seis/wstore_v1_1/`: depths 4–30 km rebuilt with QSSP's source patch radius
10 km, valid for the W band only; 31–80 km unchanged from v1). On m3-2, 77 files, every sha256 as in `index.json`.

**G2 on v1.1** (`v3_seis_engine_check.py`, Pyrocko 2026.11.20, a Pyrocko store rebuilt from the same npy files, 0
nodes differing):

| Check | Result |
|---|---|
| `fault_m6` vs Pyrocko, 200 random | max abs diff 3.3e-16 |
| one patch vs `LocalEngine` `DCSource` | 1.8e-7 relative (float32) |
| three patches with onsets vs the engine's sum | 1.7e-7 relative |
| rise time: `lag_weights` vs `BoxcarSTF` | rms difference up to 6.4 % (largest relative 0.115 at rise 3.62 s; discretisations differ, as on v1) |
| distance, WGS84 (engine) minus our geocentric sphere, 2,000 pairs | mean 0.0036°, max 0.144°; a different 0.1° node for 32.9 % of pairs (geographic latitudes on the sphere: 0.33° and 65 %) |

**First-P table**: recomputed on v1.1's build (`data/v3/seismic/wstore_v1_1_ptimes.json`, receiver depth 3 km); the
same earth model, identical to v1's table (largest difference 0.0 s).

**Depth seams** (`scripts/v3_seis_seam.py`): `pstore.md` found that the P store's traces jump at the Moho (18 km),
so a source at 17.5 km read from 17 and 18 km is off by 18–21 % in the P band. The same check on the W store: for
neighbouring depth nodes, W band (1–10 mHz, zero-phase 4-pole) traces of a thrust (strike 0, dip 15, rake 90) and a
strike-slip source at azimuths 0–135° and distances 5–90°, Z/R/T, window [t_P, t_P + 15 s/° × Δ]; correlation and
rms ratio per pair:

| depth pair | CC median | CC 5 % | CC min | rms ratio 5 % | median | 95 % |
|---|---|---|---|---|---|---|
| 17 / 18 km (Moho, 6.8 → 8.04 km/s) | 0.9986 | 0.994 | 0.850 | 0.652 | 1.001 | 1.074 |
| 9 / 10 km (5.8 → 6.8 km/s) | 0.9997 | 0.998 | 0.873 | 0.698 | 0.961 | 1.001 |
| the other 74 pairs, 4–80 km | ≥ 0.9998 | ≥ 0.9992 | ≥ 0.954 | ≥ 0.984 | 1.000–1.013 | 1.01–1.31 |

(The other pairs' lowest CC minimum, 0.954, and highest 95 % ratio, 1.31, are at 4/5 km and fall steadily with depth
down to 10 km: v1.1's shallow nodes are rougher between neighbours, not stepped. From 10 km down the other pairs
have CC ≥ 0.996 and ratios within 0.986–1.089.)

So both model interfaces inside the crust make seams in the W band: a minority of traces change by up to 30–35 %
across them. With nearest nodes, patches at 9.5–10 km and 17.5–18 km took the node across the interface. Fixed by
the interface-aware depth nodes (above), in both generator and oracle (`SYNTH_VERSION` seis-synth-3; test
`test_depth_nodes_not_across_interfaces`).

## Cost (m3-2, c7i.16xlarge, one process per core, `OMP_NUM_THREADS=1`)

**What was timed.** `scripts/v3_seis_lik_bench.py` on one zone: its unit sources, 20,000 prior draws with their
rupture timing (V2's prior and kinematic block; 20,000 is the oracle catalogue of V2's season m2r1), the zone's
stations above, store v1. Per episode: a truth row, its records written by the generator (`lik.record`: an AR model
fitted on a simulated pre-origin hour, a resonant AR(2) plus white noise of sd 1e-6 m; latency U(5, 30) s per network;
model error σ_A = 0.2, σ_τ = 1.5 s, τ_max = 4 s), then the oracle's staged loop on the seismic term alone, prune
50 nats, stage ends 2, 3, 4, 5, 6, 8, 10, 12, 15, 30, 60 and 120 min (decision L5). The other terms are not in
these numbers: this is the seismic term's own cost, and pruning by it alone.

**Inputs measured on the prior** (20,000 draws per zone): patches per row, mean 58 in Kuril–Kamchatka
(10/50/90/99 % 9, 27, 143, 462; up to all 1,204), 58 Japan Trench, 63 Cascadia, 53 Aleutians, 55 Peru–Chile; by Mw
about 21 (7.5–8), 76 (8–8.5), 220 (8.5–9), 400 (above 9). Rupture spans a median 50 s (99 % 450 s, max 1,470 s); rise
times median 4.1 s (99 % 17 s).

**Responses, once per zone and box** (every unit source at every station, float32, cached as .npy and memory-mapped
by every worker): Kuril–Kamchatka 410 stations, 40.3 GB, 152 s on 32 processes; Aleutians 222 stations, 34.7 GB,
119 s on 24; the emulated P-window band for Kuril–Kamchatka 6.3 GB, 8 s. A season should group its episodes by zone
so that one zone's responses stay in the page cache.

**Throughput, the season's case** (the headline; code at `eeed78a0`). Kuril–Kamchatka, both bands (W phase Z/N/E and
the emulated 5 sps P window), 62 episodes with truths uniform over the 20,000 rows, 31 processes in parallel on the
box (one more ran beside them), one thread each:

| per episode, one core | mean | median | 90 % | max |
|---|---|---|---|---|
| generator (synthesis and records) | 8.6 s | 4.6 s | 23.0 s | 69.4 s |
| oracle preparation (noise fits, whitening set-up) | 6.7 s | 6.7 s | 7.1 s | 7.3 s |
| oracle, all stages | 63.3 s | 40.8 s | 107.5 s | 130.2 s |
| total | 78.6 s | 53.9 s | 126.7 s | 197.3 s |

The truth row was kept in all 62. One row was left at 2 min in 30 episodes, at 3 min in 31, at 4 min in 1. Nearly
all the cost is the first two stages, where all 20,000 rows are scored: 21.5 s (2 min) and 24.7 s (3 min, max 68.7 s)
on average; from 4 min on one row is scored (the 120-min stage takes 5.2 s on average, 37.6 s for the largest). By
magnitude the oracle took 58 s (Mw 7.5–8, 41 episodes), 63 s (8–8.5, 17), 116 s (8.5–9, 3) and 130 s (9.1, 1).
Memory: about 1.3 GB private per process (40 GB for the 32), plus the shared responses.

**Per season: 2,000 × 78.6 s on 32 processes = 1.4 box-hours** (measured per-episode time on a fully loaded box;
per process add 24 s to draw the catalogue, and per zone 2.5 min for the responses). The target was under 10.
The first two stages are linear in the rows, so at 80,000 rows the season would take about 3.8 box-hours and at
160,000 about 7 (projected from the measured stage times, not measured).

**Single episodes** (4 processes in parallel, the code before `eeed78a0`, one band unless said), oracle time:

| zone (stations) | Mw 7.8 | Mw 8.3 | Mw 8.8 |
|---|---|---|---|
| Kuril–Kamchatka (410) | 23.7 s (24 patches) | 41.2 s (204) | 50.3 s (322) |
| same, noise 1e-5 m | 24.6 s | 41.2 s | |
| same, both bands | | 96.4 s | |
| Aleutians (222) | 67.1 s | 84.9 s | 69.0 s |
| Peru–Chile (88) | 26.5 s | 9.8 s | 14.6 s |

The Aleutians cost most at 2 min (55–74 s for the 20,000 rows) because 49 Alaskan stations already have P there;
Kuril–Kamchatka's first stage is cheap and its second carries the cost. With ten times the noise, 245 and 6 rows
were left at 3 min and one at 4 min.

**V2's stage ends instead** (first stage at 15 min, decision L5 B): one episode (Mw 8.3, 204 patches) with 4,000
rows and ends 15, 30, 60 and 120 min, code `eeed78a0`, on the same loaded box. The 15-min stage took 614 s
(synthesis 481 s, b and c 99 s, whitening 24 s, integrals 9 s): 0.15 s per row, every station having signal; one
row was left after it. At 20,000 rows that is about 51 min per episode and
53 box-hours per season (projected linearly from the measured stage, not measured), five times the target. The
fine early ends are what make the term cheap: they let the first scoring of all rows see only the first minutes
at the nearest stations.

**Where the time goes.** In the first stages: the rows' synthesis from the whitened responses (gathering each
(patch, onset) window once and a sparse product per chunk of rows) 60–80 %, the whitening of the responses 5–15 %,
b and c over τ 7–13 %, the amplitude integrals and log-sum-exp about 1 % (the 2-min stages of the single
episodes). A first stage costs rows × (patches per row) × (samples released at stations with signal), which is why
an early first stage is cheap.

**Operations note.** At 02:00 UTC on the box `unattended-upgrades` upgraded libc6 and `needrestart` restarted the
benchmark's systemd units (no command of ours); the runs restarted from the beginning. A labelling run on a freshly
started box should hold off the daily apt jobs or be restartable per episode.

## Gate plan

- **G1 Superposition**: unit test (done) and on the real store (`v3_seis_superposition.py`, done on m3-2): 20
  Kuril–Kamchatka rows (the 10 with the most patches, 936–1,148, and 10 at random, 9–350), 50 random stations,
  Z/N/E over 0–7,200 s, the oracle's batched synthesis against a direct sum by slicing and `np.convolve`: largest
  difference 8.0e-16 of the trace's peak.
- **G2 Engine agreement**: done above, on v1 and on v1.1.
- **G3 Exactness**: the dense brute force (done), plus on the real store a 50-row, 3-station, 10-minute case against
  the same brute force.
- **G4 Information feasibility**: unit test (done); in the integrated oracle, the same perturbation test on a full
  episode once the hook is in.
- **G5 False-signal test on real seismic noise** (`v3_seis_false_signal.py`, ready; waits for the tools stream's real
  noise windows). V2's protocol carried over: real windows at release stations, a fake origin per window, the
  noise model fitted on the visible hour before it; BF = mean over catalogue rows of exp(L_r) against no signal
  (E[BF] = 1 under a correct noise model); the tail rates f(c) = P(log10 BF > c), c = 1, 2, at 10, 30, 60 and
  120 minutes, real against simulated (the fitted model continued from the real state), standard errors by
  day-cluster bootstrap; pass if within 2 se. Also with signal: a truth row's synthetic added to both, and the other
  rows' BF against the truth (E = 1 again). Per channel, the whitened innovations' variance ratio, excess kurtosis
  and autocorrelation, by network. Under (A) this is a realism gate (how far real noise is from what the generator
  injects); under (B) or (C) it is the correctness gate.
- **G6 SBC**: V2's protocol, 500 episodes, check minutes 5–720, with the seismic term on. Phase 4 runs the
  seismic-only form on V3's configuration (criteria fixed before the run: "Phase 4", below): failed on one decile,
  by a rule a correct oracle fails 78 % of the time on this desk (C12); the combined gate with the gauges waits for
  V2's noise rebuild. Phase 5 reruns it on fresh seeds under the rule fixed before the run ("Phase 5": every judged
  decile within max(0.03, 3 × its episode-cluster se), minutes 2–3 pooled and minutes 4–720 pooled).
- **G7 Pruning**: V2's 50 against 150 nats check, rerun with the seismic term (it prunes far earlier than V2's
  terms); phase 4, criteria below: passed (max |Δp| = 0, no level changes, the truth kept in all 500).
- **G8 Cost**: under 10 box-hours per 2,000-episode season, measured on the release zones. Phase 4: 4.7 for
  Kuril–Kamchatka with V3's configuration (the other zones not run).

## Model-error calibration on real earthquakes: the protocol (fixed 2026-12-25, before any misfit was computed)

The maintainer's decision of 2026-12-24 (L9): calibrate the model-error term on real seismograms of past large
earthquakes against our synthetics, add a waveform-shape error if the misfits need it, then measure the desk's
decisiveness again. This protocol was written and committed before any real waveform was compared with a synthetic.
Only catalogue metadata (the event list below and its products) had been read. A change after this point is recorded
as a numbered amendment with its reason.

**What is calibrated.** In the benchmark the generator's source is the truth, so its model error stands for the
Earth: the difference between the real Earth's response and the 1-D store's. On real events our synthetics also
carry the published source model's error. The analysis removes what it can attribute to the source (event terms,
below), reports both, and says where the two cannot be separated.

**Events** (`scripts/v3_seis_cal.py events`, ComCat): every event from 2000-01-01 to 2026-12-01 with M ≥ 7.5 and depth
≤ 70 km whose epicentre is within 100 km of a unit source of a V3 zone (Kuril–Kamchatka r14, Japan Trench, Cascadia,
Aleutians, Peru–Chile). Excluded: an event with a larger earthquake in the 3 hours before it (its record is that
earthquake's coda: the two Tohoku aftershocks of 2011-03-11 06:15 and 06:25). An event's analysis ends at the origin of
any M ≥ 7 in the 2 hours after it (Tokachi-oki 2003 at 4,674 s, Maule 2010 at 5,232 s, Tohoku 2011 at 1,756 s,
Illapel 2015 at 1,449 s). Cascadia has none. 22 events:

| zone | events (UTC date, M, ComCat id; F = fitting, H = held out) |
|---|---|
| Kuril–Kamchatka | 2003-09-25 8.2 official20030925195006360_27 F; 2006-11-15 8.3 usp000exfn H; 2007-01-13 8.1 usp000f2ab F (outer rise, normal); 2020-03-25 7.5 us70008fi4 H (58 km); 2025-07-29 8.8 us6000qw60 F; 2025-09-18 7.8 us7000qx2g H |
| Japan Trench | 2011-03-11 9.1 official20110311054624120_30 F; 2025-12-08 7.6 us6000rtdt H |
| Aleutians | 2003-11-17 7.8 usp000cd1n F; 2018-01-23 7.9 us2000cmy3 H (strike-slip, Gulf of Alaska); 2020-07-22 7.8 us7000asvb F; 2020-10-19 7.6 us6000c9hg H (strike-slip in the slab); 2021-07-29 8.2 ak0219neiszm F |
| Peru–Chile | 2001-06-23 8.4 official20010623203314130_33 F; 2001-07-07 7.6 usp000aj40 H; 2007-08-15 8.0 usp000fjta F; 2007-11-14 7.7 usp000fshy H; 2010-02-27 8.8 official20100227063411530_30 F; 2014-04-01 8.2 usc000nzvd H; 2014-04-03 7.7 usc000p27i F; 2015-09-16 8.3 us20003k7a H; 2016-12-25 7.6 us10007mn3 F |

**The split** (fixed by rule, not by data): within each zone, events in time order alternate fitting, held out,
fitting, … starting with fitting. 12 fitting events, 10 held out.

**Source models** (USGS, public domain; ComCat products): the preferred `finite-fault` product's
`basic_inversion.param` (subfaults: position, depth, slip, rake, strike, dip, rupture time, rise and fall times of the
asymmetric-cosine source time function, moment) as the primary source; the preferred USGS `moment-tensor` product
(Mww, W phase) at its centroid with a triangle of its duration as the second. GCMT and SRCMOD are not used (no
licence work needed).

**Stations and data.** The open networks of decision S4 (IU, II, US, AK, AT, C1, AU, NZ, G, GE; CN held back, GEOFON's
restricted stations out), LH channels (Z and both horizontals) open at the event, one location per station
(`realnoise.LOC_PREF`), every subfault at 5–90° (geocentric). FDSN station (level=response) and dataselect at each
network's primary data centre, one request at a time per centre, a generic User-Agent, Retry-After honoured (another
agent downloads noise from the same centres). Data: [origin − 1 h, origin + 2 h]; licences as in `seismic.md` S4;
waveforms are not redistributed, only statistics. Data checks that do not look at the synthetic: no gap in the
window, no clipped or flat stretch, a response that evaluates; the response removed to displacement (m; pre-filter
0.5–1–200–400 mHz), the horizontals rotated to N and E by their metadata.

**Synthetics.** Store v1.1, geocentric geometry, interface-aware depth nodes, nearest 0.1° distance node: every
subfault's double couple times its moment, shifted by its rupture time (whole seconds), convolved with its source time
function; the moment tensor likewise. Z (up), N, E displacement at 1 sample/s from the origin.

**Bands and windows.** Data and synthetic through the same filter (4-pole Butterworth band-pass, zero phase, over
the whole record). The W band 1–10 mHz (`realnoise.W_BAND_HZ`), and to see the frequency dependence 1–2, 2–5, 5–10,
10–20 and 20–50 mHz. Two windows per station: **W**, [t_P, t_P + 15 s/° × Δ] (Kanamori and Rivera's W-phase window;
t_P from the store's first-P table), and **all**, [t_P − 60 s, origin + 2 h or the analysis end], the record the oracle
scores.

**Statistics** per (event, station, band, window), over the station's components with SNR ≥ 5 in that band and window
(SNR: rms in the window over rms in [origin − 3,600 s, origin − 120 s]), jointly, because the model-error group is the
station and band (L4 B):
- τ̂, the shift of the synthetic (whole seconds, |τ| ≤ 0.3 / f_high, so at most 30 s in the W band) that maximises
  the summed correlation, and that correlation (CC);
- Â, the least-squares amplitude at τ̂ (Σ⟨d, s_τ̂⟩ / Σ⟨s_τ̂, s_τ̂⟩);
- the shape residual: the energy left after Â and τ̂, minus the noise's expected energy in the window, in units of
  that noise energy (E). E ≈ 0 means amplitude and shift explain the record to the noise; E ≫ 1 means they do not.

**Source against Earth.** log Â and τ̂ are split into an event term (the event's median over stations: the source
model's moment and timing error) and the rest (station and path: the Earth, plus whatever source error varies between
stations). A station term is estimated where a station has ≥ 3 events; its variance against the residual's says how much
is site. The finite-fault and moment-tensor synthetics are compared: if the station-level spread is the same for
both, the source details do not drive it. What remains is an upper bound on the Earth's part.

**The laws** (per band; the W band now, the P band when its store exists), from the fitting events, event terms
removed: σ_A by maximum likelihood of N(1, σ_A²) truncated to A > 0 on the stations' Â; σ_τ = 1.4826 × MAD of τ̂;
τ_max = ⌈3 σ_τ⌉ (whole seconds), unless the store windows bound it (the signal must be zero for τ_max after the
origin). Reported also by distance (5–30°, 30–60°, 60–90°).

**Held-out check.** On the 10 held-out events (their own event terms removed): the share of stations inside the laws'
central 50 % and 90 % intervals, for A and τ. Pass if each is within max(0.05, 2 se) of nominal, se by bootstrap over
events.

**The shape error is material** if the fitting events' median E in the W band, window "all", exceeds 1: real records
then differ from amplitude-and-shift-corrected synthetics by more than the noise, which the generator's records do not.
Then the waveform-shape term (L9 C) is prototyped with an exact likelihood, its parameters set from the same fitting
statistics, and its cost measured.

**Decisiveness, measured again** with the calibrated laws, with and without the shape term: Kuril–Kamchatka, W band
(the P band waits for its store), 20,000 rows, the same truths as before: the minute at which one row is left, and at
5, 10, 20 and 60 min the posterior's spread (effective number of rows, the sd of Mw, the truth's posterior probability).

**Amendment 1** (2026-12-25, while writing the code, before any waveform was fetched). Details the protocol left open
or got wrong:
- (a) Data are fetched from origin − 2 h, not − 1 h: the zero-phase 1 mHz filter rings for several hundred seconds
  at the record's start, which would otherwise fall in the noise window [origin − 3,600 s, origin − 120 s].
- (b) Data and synthetic are both cut at the analysis end (origin + 7,200 s, or the next M ≥ 7's origin) with the
  same 600 s cosine taper before filtering, so a following earthquake and the end of the store's traces (7,199 s) are
  treated alike in both.
- (c) Window "all" ends 600 s before that cut (outside the taper).
- (d) t_P for the windows is the store's first P at the ComCat hypocentre (depth clamped to the store's 4–80 km,
  nearest node). Subfaults outside the store's depths (shallower than 4 km) are placed at its edge; their number and
  moment are reported per event.
- (e) The moment tensor's source time function is an isosceles triangle whose base is the product's
  `sourcetime-duration`, centred on its `derived-eventtime` (the centroid time). Three products give no duration
  (2014-04-01, 2014-04-03, 2015-09-16): there the GCMT scaling, half duration 1.05 × 10⁻⁸ M0^(1/3) s (M0 in dyne·cm).
- (f) A best shift at the edge of its range is kept and flagged; the edge share is reported per band.

**Amendment 2** (2026-12-25, after the first event's misfits, 2001-06-23, were computed to test the code). The moment
tensor's best shift sat at the +30 s edge of the W band's range at 98 % of stations, and at 62–68 s in the 1–2 mHz
band. Cause: for the ten events of 2001–2011 the product is the W-phase reanalysis of Duputel et al. (codes
`duputel…`), whose `derived-eventtime` is the hypocentral time (within 3.5 s), not a centroid time; two later products
(2018-01-23, 2020-03-25) also give the origin. The W-phase inversion's convention is a centroid half a duration
after the origin (Kanamori and Rivera 2008). Rule: where `derived-eventtime` is within 5 s of the origin, the
triangle is centred half its duration after the origin. A reading of the product's fields, fixed by metadata; the
finite-fault synthetic and every statistic are unchanged. (Also from that test: the data centres trim records to
the requested span, so a record can start a fraction of a sample late; the analysis lattice runs from origin
− 7,190 s instead of − 7,200 s, which no window uses.)

**Amendment 3** (2026-12-25, phase 4: the P band, written and committed before any P-band waveform was fetched or
compared with a synthetic). The protocol above applied to the P band, with what its store and its frequencies
require:
- (a) **Store and synthetics.** The vertical P-window store v1 (`docs/v3/pstore.md`) as the desk uses it
  (`seismic.config.p_store`): each node's first P in the store's own model (`p_begin_s` in its index; the trace
  starts 60 s before it, rounded to the 0.2 s lattice), the window starting 10 s before it
  with a 5 s raised-cosine taper (C2 C), no low-pass; the nearest node within a layer (the store's interfaces at
  10, 18 and 80 km; subfaults shallower than 4 km at 4 km). Z (up) displacement at 5 samples/s from the origin;
  rupture times rounded to 0.2 s; the source time functions on the 0.2 s lattice. The store's known issues
  (near-nodal pre-P ringing; early energy at 5° and 10–14° from 18–29 km thrusts; its P 1.5–3 s earlier than
  iasp91/ak135; long-period P leading by 1–1.8 s) are not corrected: they are part of the model error the law
  measures.
- (b) **Data.** One vertical per station: BHZ, else HHZ (one location, `realnoise.LOC_PREF`), the same networks and
  centres, every subfault at 5–90°. Fetched [origin − 4,500 s, origin + 1,800 s] (the noise pool needs the hour and
  12 minutes before the origin; the P store's traces end 600 s after their P, 780 s at 90°). Response removed to
  displacement with a pre-filter of 4–8 mHz and 1.6–2.0 Hz (zero above 2 Hz, under the 2.5 Hz Nyquist of 5
  samples/s), then the 5 samples/s lattice (Lanczos, a = 12). The data checks are those of the W band.
- (c) **Bands and windows.** Data and synthetic through the same zero-phase 4-pole band-pass over the whole record,
  both cut at the analysis end (origin + 1,790 s, or the next M ≥ 7's origin) with a 300 s cosine taper. Bands: the
  main P band 10 mHz–1 Hz (the store's content reaches 1.25 Hz; below 10 mHz its 660 s traces cannot carry it) and,
  for the frequency dependence, 10–50 mHz, 50–200 mHz, 0.2–0.5 Hz and 0.5–1 Hz. Windows from the store's first P at
  the ComCat hypocentre: **P**, [t_P − 10 s, t_P + 60 s] (the onset), and **all**, [t_P − 10 s, t_P + 240 s] (the
  desk's P channel runs to 240 s after the last P). SNR against [origin − 2,400 s, origin − 120 s].
- (d) **Shift range.** |τ| ≤ 15 s on the 0.2 s lattice in every P band. The W band's rule (0.3 / f_high) would give
  0.3 s at 1 Hz, less than the store's known P bias (1.5–3 s) and the travel-time anomalies of real 3-D structure
  (several seconds), so it would measure cycle skips, not the error; 15 s covers those plus the source model's
  origin-time error. Edge shares are reported per band (amendment 1 f).
- (e) **The law.** As the W band's, on the main P band, window "all", finite fault (the record the desk scores), with
  τ on the 0.2 s lattice (σ_τ = 1.4826 × MAD, τ_max = ⌈3 σ_τ / 0.2⌉ × 0.2 s) and the amplitude as decision C1 B
  made it for the W band: a three-component scale mixture of truncated normals, fitted by maximum likelihood on the
  fitting events (event terms removed) and checked on the held-out ones with the protocol's coverage rule. The event
  error stays the one shared by both bands (C5 B); the P band's event terms are reported beside it.
- (f) **Noise pool.** [origin − 4,320 s, origin − 120 s] of every good vertical at 5 samples/s, for the generator's
  pre-origin hour and the AR fit in the decisiveness runs.

## Model-error calibration: results (W band; 2026-12-25)

**Data.** 22 events, 4,291 station records after the data checks (101–103 stations chosen per event in 2001,
210–490 in 2016–2025; the checks left out 6–36 % per event, mostly a location with metadata but no archived data or
a gap in the 4-hour span, and 6–7 flat US channels in 2001). A band and window then keep the stations whose
components reach SNR ≥ 5. Code `scripts/v3_seis_cal.py` (stages src, stations, fetch, prep, synth, misfit, laws); on
m3-2 the downloads took about an hour at one request at a time per data centre (GeoNet needed 15-line POSTs: it
answers 413 to longer ones), everything after them 8 minutes. The finite-fault Mw agrees with the Mww within 0.1
except 2007-01-13 (outer rise, 8.19 against 8.0).

**How well 1-D synthetics fit, by band** (finite fault, all events, median over station rows):

| band (mHz) | rows (W window) | CC, W window | CC, window all | shift at the edge of its range (W / all) | E median (W / all) |
|---|---|---|---|---|---|
| 1–10 (W band) | 3,171 | 0.950 | 0.915 | 4 % / 2 % | 30 / 41 |
| 1–2 | 1,809 | 0.992 | 0.972 | 6 % / 5 % | 0.7 / 3.1 |
| 2–5 | 3,766 | 0.980 | 0.970 | 3 % / 2 % | 23 / 26 |
| 5–10 | 4,205 | 0.946 | 0.917 | 2 % / 2 % | 483 / 362 |
| 10–20 | 4,252 | 0.829 | 0.603 | 25 % / 41 % | 2.5e4 / 1.8e4 |
| 20–50 | 4,257 | 0.290 | 0.047 | 81 % / 74 % | 7.7e5 / 1.6e6 |

Store v1.1 and the 1-D Earth reproduce the W band well (amplitude and shift explain all but about 10–15 % of the
signal's energy) and fail above 10 mHz: the shifts pile up at the range's edge (0.3/f_high, 15 s and 6 s) and the
correlation falls to 0.05–0.6. Above 10 mHz real records differ from the store by more than any amplitude and shift.

**The laws, W band** (finite fault; the moment tensor in brackets; event terms removed; 12 fitting events, 1,603
stations in the W window, 1,621 in window all; held-out: 10 events, about 1,500 stations):

| | W window [t_P, t_P + 15 s/° Δ] | window all (the record the oracle scores) |
|---|---|---|
| σ_A, protocol's ML of the truncated normal | diverges (hits the bound 20) | 13 |
| σ_A, truncated normal matched to the central 50 % | 0.167 [0.207] | 0.188 [0.299] |
| held-out share in its 50 % / 90 % intervals | 0.539 (pass) / 0.833 (se 0.024, fail) | 0.499 (pass) / 0.814 (se 0.043, pass) |
| σ_A matched to the central 90 % | 0.317 | 0.411 |
| held-out, 50 % / 90 % | 0.777 (fail) / 0.948 (pass) | 0.786 (fail) / 0.926 (pass) |
| sd of log A (all stations) | 0.53 | 1.22 |
| stations with A ≤ 0 (left out) | 1.5 % | 1.0 % |
| σ_τ = 1.4826 MAD | 5.9 s [4.4 s] | 8.9 s [7.4 s] |
| held-out, 50 % / 90 % | 0.569 / 0.843 (pass, pass) | 0.528 / 0.868 (pass, pass) |
| σ_τ by distance 5–30° / 30–60° / 60–90° | 6.7 / 7.4 / 5.9 s | 4.4 / 8.9 / 10.4 s |
| τ_max = ⌈3 σ_τ⌉ | 18 s | 27 s |
| station terms (stations with ≥ 3 fitting events): var log A station / within | 0.117 / 0.173 | 0.887 / 0.470 |
| var τ station / within (s²) | 29 / 62 | 48 / 61 |

- **Amplitude: the truncated normal does not fit.** The residual amplitudes have a narrow core and heavy tails: in
  the W window half of them lie within ±12 % of 1 (log A between −0.13 and +0.10), 5 % are below 0.45 and 1 % above
  4.2 (and 1.5 % are negative, a polarity the law cannot produce). The protocol's maximum likelihood fit of N(1, σ²)
  truncated to A > 0 is driven by the tails and diverges. Matched to the central 50 % instead, σ_A ≈ 0.17–0.19 covers
  the held-out events' 50 % interval but leaves too many outside the 90 % one in the W window (0.83); matched to
  the central 90 %, the 50 % interval is far too wide (0.78). No single truncated normal passes both. A log-normal
  fails too (0.55 / 0.85 robust; 0.89 / 0.97 by ML). Near stations (5–30°) in window all have a far wider spread
  (log A IQR / 1.349 = 2.5 against 0.13–0.15 beyond 30°): the 2-hour window there holds large surface waves, the
  aftershocks of these sequences (only M ≥ 7 cut the window) and probably clipped long-period records, which the
  LH data checks cannot see. Those tails are data and source effects as much as Earth.
- **A scale mixture passes.** Three truncated normals centred at 1, fitted by maximum likelihood on the fitting
  events (window all: weights 0.665, 0.335, 0.0006; σ 0.12, 0.83, 506), cover the held-out events' 50 % and 90 %
  intervals in window all (0.489, se 0.053; 0.930, se 0.024) and beyond 30° (0.483; 0.886). In the W window they
  over-cover (0.567; 0.962, se 0.008: fail). By distance with the single law: beyond 30° σ_A = 0.147 passes in the
  W window (0.527; 0.830, se 0.035) and σ_A = 0.141 fails in window all at 90 % (0.788); at 5–30° no law fitted on
  the fitting events covers the held-out 50 % interval (0.71 for both), so the near stations' law is not
  determined by these data. The mixture keeps the likelihood exact: its integral is the weighted sum of three closed
  forms (the integrals are about 2 % of the oracle's time). Not built.
- **Timing: the discrete normal fits** (held-out within 2 se at 50 % and 90 % in both windows). It grows with
  distance in window all (4.4 s near, 10.4 s far), as late surface waves accumulate the 1-D model's phase error.
  τ_max = ⌈3 σ_τ⌉ = 18–27 s is more than the store windows allow: a response is zero only until its window starts,
  t_P − 60 s, which is 10.5 s after the origin at 5°, so τ_max ≤ 10 s with today's window (the protocol's rule:
  the store windows bound τ_max). A 30 s pre-P lead allows 27 s (measured below). In window all 25 % of the
  stations' shifts (event terms removed) lie beyond ±10 s and 1.5 % beyond ±27 s.
- **Source against Earth.** Event terms (the finite fault's moment and timing error, window all): amplitude 0.77–1.35,
  timing −5 to +11 s. The station-level spreads are similar with the moment-tensor source (σ_τ 4.4–7.4 s against
  5.9–8.9 s; σ_A 0.21–0.30 against 0.17–0.19), so the finite fault's details do not drive them; the moment tensor's
  timing event terms reach −30 to +19 s for three 2020–2025 USGS products whose centroid time differs from the
  finite fault's. Station terms carry 40 % of log A's variance and a third to a half of τ's in the W window: a
  persistent station or path part, as 3-D structure gives. What remains is an upper bound on the Earth's part; the
  data cannot split a station's error into Earth and the source's azimuthal error further.
- **The shape error is material**: the fitting events' median E (W band, window all) is 61 (W window 43): after
  the best amplitude and shift, the residual holds about 61 times the noise's energy, a median 15 % of the signal's
  energy (10 % in the W window). The generator's records have E ≈ 0 by construction. It is largest where the
  oracle decides: in the W window the excess is a median 28 % of the signal's energy at 5–15°, 11 % at 15–30°,
  10 % at 30–60° and 8 % at 60–90°. In window all the 5–15° records do not fit at all (correlation 0.17: the
  2-hour window there holds aftershocks and probably clipped surface waves).
- **The prototype's filter explains a part of it.** Four delayed copies at 25, 50, 75 and 100 s (L = 0.25/f_high)
  fitted by least squares take a median 25 % of the excess in window all (36 % in the W window; 77 % at 5–15°,
  where the W window is 75–225 s long and four taps fit much of it); two take 9–17 %.
  The taps' size from the energy they capture, σ_g = 0.09 per tap (median; 0.15 rms). The rest of the shape misfit
  is not of this form (frequency-dependent phase and amplitude errors spread over the band).

## Decisiveness with the calibrated laws (W band; 2026-12-25)

**What was run.** `scripts/v3_seis_lik_bench.py` on Kuril–Kamchatka r14 with store v1.1 (408 stations), the W band
only (Z, N, E at 1 sample/s; the P band waits for its store), 20,000 rows, the 62 truths of the throughput run
(truth seeds 1–31, two each), prune 50 nats, stage ends 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 60, 120 min; 31
processes on m3-2, one thread each. The posterior at each stage end is over the rows still alive (equal prior
weights): its effective number of rows (ESS = 1/Σp²), the sd of Mw and the truth's probability. Unless said, the
noise is the simulated one of the cost runs, the pre-P lead 60 s and the model error the calibrated one, σ_A = 0.19,
σ_τ = 8.9 s, τ_max = 10 s (window all, finite fault; the truncated normal matched to the central 50 %).

| run | one row left at 2 / 3 / 4 / 5 min | 2 min: rows kept, ESS, sd Mw, P(truth) (medians) | 3 min: ESS, sd Mw (90th percentile) | oracle per episode, mean (max) |
|---|---|---|---|---|
| phase 1's error (σ_A 0.2, σ_τ 1.5 s, τ_max 4 s) | 29 / 30 / 3 / 0 | 50, 1.50, 0.105, 0.83 | 1.0, 0 | 24.7 s (67.1) |
| calibrated | 26 / 34 / 2 / 0 | 46, 1.13, 0.142, 0.54 | 1.0, 0 | 34.4 s (75.1) |
| + shape, σ_g 0.09 (fitted) | 29 / 31 / 2 / 0 | 74, 2.29, 0.100, 0.60 | 1.0, 0 | 114.3 s (190.4) |
| + shape, σ_g 0.20 (the real excess: 4 σ_g² = 15 % of the signal) | 29 / 31 / 2 / 0 | 82, 2.29, 0.100, 0.60 | 1.0, 0 | 112.8 s (185.8) |
| pre-P lead 30 s | 11 / 33 / 18 / 0 | 20,000, 14,651, 0.390, 0.000 | 57, 0.332 | 32.4 s (76.7) |
| lead 30 s, τ_max 27 s | 12 / 29 / 21 / 0 | 20,000, 15,093, 0.388, 0.000 | 102, 0.317 | 60.5 s (158.6) |
| lead 30 s, τ_max 27 s, + shape 0.09 | 9 / 37 / 16 / 0 | 20,000, 14,528, 0.390, 0.000 | 2,836, 0.394 | 302.0 s (673.6) |
| W band low-passed at 10 mHz | 9 / 27 / 26 / 0 | 20,000, 10,550, 0.391, 0.000 | 53, 0.235 | 43.1 s (119.6) |
| real noise | 15 / 29 / 18 / 0 | 19,860, 850, 0.324, 0.001 | 24, 0.148 | 41.9 s (124.0) |
| real noise, + shape 0.09 | 16 / 27 / 17 / 2 | 6,520, 327, 0.317, 0.001 | 48, 0.151 | 144.6 s (387.2) |
| candidate: lead 10 s (taper 5 s), τ_max 27 s, real noise | 5 / 30 / 27 / 0 | 20,000, 19,026, 0.384, 0.000 | 8,976, 0.396 | 68.5 s (130.2) |
| candidate + shape 0.09 | 3 / 35 / 22 / 2 | 20,000, 18,830, 0.384, 0.000 | 7,354, 0.395 | 330.2 s (919.6) |

At 5, 10, 20 and 60 minutes, in every run and every episode, one row is left: ESS 1, sd of Mw 0, the truth's
probability 1. The truth row was kept in all 744 episodes.

- **Calibrating amplitude and timing does not change it.** The calibrated σ_τ is six times phase 1's, and the
  desk still leaves one row by minute 4 in every episode.
- **Nor does the shape term**, at the fitted size or with the whole real excess energy (2 of 62 episodes reach
  minute 5 with real noise).
- **The candidate configuration** (lead 10 s, τ_max 27 s, real noise) knows almost nothing at 2 minutes (ESS
  19,026; signal at 3 stations), leaves one row by minute 3 in 35 episodes and by minute 4 in all (signal at 6–8
  stations at 3 minutes, 15–25 at 4). With the shape term: 3 / 35 / 22 / 2. Per season, W band only: 1.40
  box-hours (80.8 s per episode), 5.97 with the shape term (343.8 s).
- **The 2-minute stage read the store's signal before P.** The 60 s lead keeps what store v1.1 carries before
  its model's first P (the window removes only what lies before it), and nothing physical arrives there. In the
  store's node traces (raw 1 s samples; depths 10–35 km, a 20° thrust, eight azimuths, the largest component) the
  rms over [t_P − 30, t_P − 10) is 0.46–0.58 of the first minute of P at 5–10° and over [t_P − 10, t_P − 2)
  0.56–0.74; 0.19–0.24 and 0.25–0.44 at 15°; at most 0.09 and 0.20 beyond 20°. It is a ramp that grows toward P
  (over [t_P − 60, t_P − 30) 0.23–0.28 at 5–10°). In the calibration events at 5–10° (256 records, each window's
  mean removed) the finite-fault synthetics hold 0.34 of the P minute's rms over [t_P − 30, t_P − 2) and 0.09 over
  [t_P − 10, t_P − 2); the real records 0.015 and 0.004. With a 30 s lead (τ_max unchanged) one row is left at
  2 minutes in 11 episodes instead of 26. A 10 s lead keeps less of it, not none.
- **Real noise and a 10 mHz low-pass each move part of the episodes by a minute**, no more. The real noise is the
  calibration records' hour before the origin (the station's own for 372 of the 408 stations, otherwise one drawn
  from the 4,291; `v3_seis_cal.py noise` writes the pool), continued by the AR model fitted on it, as the generator
  does under L1 (A). It is 46 times the
  simulated noise's W-band rms on Z and some 700 times on the horizontals (open problem 1).
- **Why it stays decisive.** Under catalogue truth (V2 decision 15) the world holds 20,000 known scenarios; the
  first one to two minutes of P at the nearest stations (6–25 with signal in the candidate runs, 10–56 with the 60 s
  lead) separate them, and the model error is independent between stations, so it averages out over them. What the laws leave out is the error shared by all stations of
  an event: the event terms removed before fitting them. For the finite faults they are log A sd 0.15 (window all;
  0.19 in the W window, A 0.74–1.35) and τ sd 4.1 s (3.0 s; −5 to +11 s); for the moment tensors log A sd 0.18 and
  τ sd 11.5 s (−30 to +19 s). A shared amplitude error of sd 0.15–0.19 in log A is an Mw error of sd 0.04–0.055:
  the kind of uncertainty a real W-phase inversion keeps. Not built or measured here (decision C5; built and
  measured in phase 3).

**Cost of the shape term** (K = 4, the same runs): the oracle's mean time per episode rises from 34.4 to 114.3 s
with τ_max 10 s (×3.3; b and c 8.0 to 66.3 s, the integrals 0.7 to 4.3 s) and from 60.5 to 302.0 s with τ_max 27 s
(×5.0), and from 68.5 to 330.2 s in the candidate configuration (×4.8). Per 2,000-episode season on 32 processes
(generator, preparation and oracle, W band only, measured per-episode means on a loaded box): 0.80 box-hours
without it and 2.20 with it at τ_max 10 s; 1.25 and 5.46 at τ_max 27 s; 1.40 and 5.97 in the candidate
configuration. The P band adds its own cost (phase 1: 78.6 s per episode with both bands against 36 s for the W band
alone, with the smaller model error).

## Phase 3 (2026-12-25): the decisions built, a defect in the noise fit, and the C5 B check

Decisions taken on 2026-12-25 (`PLAN.md`): C1 B, C2 C, C3 B, C4 B, C5 B. C5 B was to be checked cheaply before it
was built. This section is what was built, what was found on the way, and the check.

### Built (versions `seis-lik-4`, `seis-pwindow-2`, `seis-synth-4`, `seis-noise-ar-2`)

- **C1 B, the amplitude law.** `ModelError.amp_mix` holds a scale mixture of truncated normals centred at 1;
  `lik.W_BAND_ERROR` is the W band's, refitted exactly from the calibration records (weights 0.664779, 0.334592,
  0.000629; σ 0.120257, 0.828017, 506.118; window all), with σ_τ 8.9 s and τ_max 27 s. The integral is the
  weighted log-sum-exp of the three closed forms; the generator draws a component, then A > 0 by rejection. Tests:
  the closed form against quadrature, the draws against the law, and the mixture in the dense brute force.
- **C2 C, the window.** `PWindow` now starts 10 s before the store's first P with a 5 s taper. A test reads the
  pinned first-P table and checks that the earliest window start (t_P − 10 s, over the table) leaves room for
  τ_max (27 s) plus the largest event shift (12 s) plus 10 s. The calibration script keeps the 60 s / 20 s window it
  was run with.
- **C3 B.** The shape term is off; its code and tests stay. It cannot be combined with the event error (refused).
- **C4, built as a low-pass of the synthetic only** (`synth.build_responses(lowpass_hz=0.01)`: each response
  through a causal 4-pole Butterworth; the real noise is not filtered). Why not the whole channel, and what this
  form does to the W band's timing: below. The bench also has a zero-phase form as an experiment (`--lowpass-zp`,
  decision C6 C).
- **C5 B, the event error, exact** (`lik.EventError`, `SeismicTerm(event=...)`). One amplitude factor e^a and one time
  shift τ_e per episode, shared by every station and band, each on a regular grid: `lik.EVENT_ERROR_C5` has log a
  from −0.5 to 0.5 in steps of 0.05 (21 points, discrete normal, σ 0.19: the finite faults' W-window event term)
  and τ_e from −12 to 12 s in 1 s steps (25 points, σ 4.1 s: their window-all event term). For each station group,
  b and c are computed once over the lattice of the sums τ + τ_e; for each grid amplitude the station's integral is
  that of (e^a b, e^{2a} c), and for each τ_e the sum over the station's own τ is a matrix product with the
  shifted τ prior, after subtracting the maximum, with an exact log-sum-exp where that product underflows
  (below 1e-250). Station terms add per grid point; the grid is summed last. Tests: a dense brute force over the
  grid (each grid point a scaled, shifted copy of the plain brute force) equal to the term; the underflow path
  forced; stages, row subsets and the grid's (0, 0) point equal to the plain term; draws and grids. It is off
  unless an `EventError` is passed. b and c for the plain term (shape off) now come from one matrix product per
  time group instead of one gather per τ (the same numbers, tested).

40 tests (was 29), 9 s.

### The noise model's fit: Yule–Walker was wrong for real records (fixed: Burg)

On 80 real hours of the noise pool (the calibration records' hour before the origin), the AR model fitted by
Yule–Walker (Levinson on the sample autocovariance, order by BIC up to 32) does not continue the hour: the
continuation's rms in the W band (1–10 mHz) is 0.54–0.71 of the hour's and at 10–50 mHz 17–42 times it (medians
over the components). Burg's method on the same hours gives 0.97–1.25 and 1.0–1.4. The cause is the records'
range: real displacement-like records are very red (the spectrum of the differenced record spans 121–133 dB), and
Yule–Walker's biased autocovariance cannot represent that range; it is not a trend (detrended, Yule–Walker still
fails). A synthetic case reproduces it (AR(2) plus a slow drift 1,000 times larger: Yule–Walker picks order 1 and
is 14–28 times too loud above the drift; Burg within 1.0–1.6) and is now a test. The noise model is fitted by Burg
(`noise.fit_ar(method="burg")`, version `seis-noise-ar-2`; `method="yw"` keeps the old fit). Exactness was never at
stake (the generator and the oracle fit the same model), but every phase-2 run with real noise (the "real noise"
and "candidate" rows above) had post-origin noise unlike the hour before it: too quiet in the W band and far too
loud above it. Those rows are superseded by the runs below.

### C4: what can and cannot be low-passed

- **Low-passing the whole channel (signal and noise) changes nothing the oracle can use.** A causal filter applied to
  the whole record is invertible from the record itself, so an exact oracle loses no information; only noise that
  does not pass through the filter (rounding, say) removes any.
- **Fitting the noise model on a low-passed hour, as C4 B was written, is unsound.** On the 80 hours low-passed at
  10 mHz, the AR continuation's rms at 10–50 mHz is 40–600 times the hour's (Yule–Walker, medians) and at
  50–300 mHz up to 10⁴–10⁵; Burg up to order 32 has a good median but a 90th percentile up to 4 × 10⁵ on one
  component, and Burg up to order 64 diverges (10⁹–10²¹). An AR model of order ≤ 64 cannot represent a stopband
  that deep: the generator's noise after the origin would jump by orders of magnitude above 10 mHz at the origin.
- **So C4 is built as a low-pass of the synthetic only.** The responses are filtered, the real noise is not; exact
  with the noise code as it is. The released channel then carries raw noise at all frequencies and the signal only
  below 10 mHz: the store's unrealistic band above 10 mHz gives the oracle nothing.
- **This form delays the W band.** A causal 4-pole Butterworth at 10 mHz has a group delay of 41.6 s at low
  frequency (42.3 s at 2 mHz, 47.4 s at 5 mHz, 60 s at 8 mHz; gain 0.998 at 5 mHz). The synthetic's W band arrives
  some 42 s late against the noise, the P band and the real world, and no response metadata says so: a W-phase
  inversion would read it as a centroid delay. The oracle is unaffected (it uses the same responses). The
  decisiveness runs with the low-pass (phase 2's and the check below) include this delay, which makes the first
  minutes after P less informative than an undelayed low-pass would.
- **Measured: the delay costs the minute, not the band.** Run A's 62 episodes (below) three ways: with no low-pass,
  one row is left at 2 / 3 / 4 minutes in 6 / 36 / 20 episodes (all by 4); with the causal low-pass of the
  synthetic, in 1 / 20 / 27 episodes and 14 at 5; with a zero-phase low-pass at 10 mHz of the store's node traces
  before the window (an experiment: `ZeroPhaseTables` in the bench, `--lowpass-zp`; the filter forward and back,
  no delay, its precursor cut by the window at t_P − 10 s), in 6 / 35 / 21, as with none. So the synthetic above
  10 mHz gives the oracle nothing it needs, and the minute that the causal form costs is its delay. Oracle per
  episode 67.9 s with no low-pass, 67.0 s zero-phase, 96.7 s causal; a season (stage ends to 20 minutes, loaded
  box) 2.24, 1.95 and 2.58 box-hours. For the score (measured as in "What the remaining uncertainty means
  for the score" below): at 3 minutes 20 episodes have rows left both with no low-pass and zero-phase, and in each
  of them the desk still knows next to nothing (ESS 870–900 of the 1,000 draws: the P wave has not reached enough
  stations); the plan's regret on the truth sums to 81.0 and 83.8 de, against 101 de with the causal low-pass; from
  4 minutes nothing is left in either.
- **Options** (decision C6 at the end): (a) no low-pass (C4 A); (b) the synthetic low-passed causally (built), the
  delay disclosed or corrected in what the tools are told; (c) the synthetic low-passed with zero phase, applied to
  the node traces before the window, which cuts the filter's precursor at t_P − 10 s (exact; no delay; measured
  above); (d) (b) or (c) plus a presentation filter on the whole channel so that
  it looks low-passed: an all-pole low-pass 1/D, whose inverse D is a finite filter, with the noise model fitted by
  Burg on the raw hour and the released channel's AR polynomial A·D (exact, the information unchanged; about half a
  day).
- **What agents must be told, if a low-pass ships.** `seismic_tools.md` 5.1 (the "Bands" item: the W band's
  content and its filters) and 4 (the W-phase tool: the band the inversion sees, and, if the whole channel is
  filtered, the low-pass as a stage of the StationXML that `make_job` writes, so that ga-wphase removes it with the
  instrument); the module docstrings of `seismic/tools/__init__.py` and `tools/wphase.py`; and, in files the
  plan's owner keeps, `seismic.md` (the paragraph "W-phase needs only 1 sample/s" and S3, the band) and `PLAN.md`'s
  seismic-desk text.

### The C5 B check

**What was run.** The bench on Kuril–Kamchatka r14 as in the decisiveness section, in the candidate configuration
as asked (lead 10 s with a 5 s taper, τ_max 27 s, the real noise pool continued by its fitted AR model, now Burg,
the synthetic low-passed at 10 mHz), with C1 B's station law (`W_BAND_ERROR`; it was decided, so the check uses
it) and the event error drawn by the generator from `EVENT_ERROR_C5`'s grid. The same 62 truths (truth seeds 1–31,
two each; one process per episode). At minutes 3, 4, 5, 10 and 20 every one of the 20,000 rows was scored, with no
pruning, at every one of the grid's 525 points (21 amplitudes × 25 shifts): Lg[row, minute, a, τ_e]. From it:

- **M**, the exact marginal over the grid (what the C5 B oracle computes; the prior weights of the grid points
  included);
- **P**, the profile: each row's best grid point, without its prior weight (the check as it was asked for: a
  shared amplitude and shift profiled out over the grid);
- **L0**, the grid's point (0, 0): the current oracle (no event error) on the same data, which carry an event
  error it does not model (see below).

Profiling is not the posterior: it lets every row pick its own best amplitude and shift and ignores how much of the
grid fits. It bounds the marginal on both sides, P_r + log w(ĝ_r) ≤ M_r ≤ P_r, with ĝ_r the row's best point and
log w its prior weight, so the truth's lead under the marginal is at least its lead under the profile plus the log
weight of the truth's best point. Here M is computed exactly as well, so the bound is only a cross-check.

The data also differ from the decisiveness runs' in the noise fit (Burg), the low-pass and the event error.

**Results** (62 episodes; the event draws: |log a| median 0.10, largest 0.45; |τ_e| median 3 s, largest 10 s). The
truth's lead is its log likelihood minus that of the best other row; a row is "left" if it is within 50 nats of the
best.

| minute | episodes with one row left: M / P / L0 | truth's lead under P, nats (min; 10th percentile; median) | lower bound on M's lead from P (min) | best other row under M: \|ΔMw\|, distance (km), slip overlap (medians) |
|---|---|---|---|---|
| 3 | 18 / 18 / 18 | −4.5; −1.1; 0.0 | −14 | 0.27, 71, 0.17 |
| 4 | 48 / 48 / 48 | −1.8; 5.6; 2,579 | −8.9 | 0.24, 37, 0.41 |
| 5 | 62 / 62 / 62 | 291; 664; 6.7 × 10⁴ | 285 | 0.20, 39, 0.44 |
| 10 | 62 / 62 / 62 | 2.4 × 10⁵; 1.4 × 10⁶; 2.3 × 10⁷ | 2.4 × 10⁵ | 0.17, 29, 0.43 |
| 20 | 62 / 62 / 62 | 1.7 × 10⁷; 7.8 × 10⁷; 8.6 × 10⁸ | 1.7 × 10⁷ | 0.16, 27, 0.47 |

- **Profiling out a shared amplitude and shift changes nothing.** With every row scored, the same episodes have
  one row left under the profile, the exact marginal and the plain term, at every minute (44, 14, 0, 0, 0 episodes
  with more than one at 3, 4, 5, 10, 20 minutes, under all three), and as the staged oracle with C5 B below found
  with pruning (1 + 17 episodes by 3 minutes, 30 more by 4). Of the 14 at 4 minutes, 10 already have the posterior
  on one row (ESS < 1.05). The truth was never more than 50 nats behind under M.
- **What the profile bounds.** For any prior over this grid, a flat one included, the marginal's lead is at least
  the profile's lead minus log 525 = 6.3 nats; at 5 minutes the profile's smallest lead is 291 nats. So no prior
  over amplitudes within ±0.5 in log A (2.6 times the measured sd) and shifts within ±12 s keeps a second row past
  5 minutes. It does not bound a larger grid, an error shared by part of the stations (regional, C8), a
  frequency-dependent shape error (C3), or the P band (not in these runs).
- **Who the competitors are.** The rows that compete are not the truth at another size. The best other row at
  4 minutes differs in Mw by 0.24 and lies 37 km away (medians), sharing 41 % of the truth's slip; it is never in
  the truth's rectangle. 18 of the 62 truths have other rows on the same rectangle (1–4 each); their slip patterns
  differ (the cosine of the slip vectors is at most 0.75–0.97, median 0.90), and so do their Mw (the closest 0.02–
  0.34 away, median 0.13). The best of them is 16 nats or more behind at 4 minutes (median 7,283) and 1,423 or more
  at 5. No truth has a row that is itself rescaled (the same rectangle, slip cosine ≥ 0.99 and |ΔMw| ≤ 0.145, the
  grid's amplitude range), so the shared amplitude has nothing to absorb: it blurs Mw within one rectangle and slip
  pattern, and every other row differs in place or slip pattern, which no shared factor imitates.
- **How densely the catalogue samples each place.** Per truth, the rows within 25 km of its centroid and 0.1 of
  its Mw: 30 (median; 2–62); within 50 km and 0.2: 188 (34–425); within 100 km and 0.2: 557 (71–1,150). At
  4 minutes the best of the 50 km, 0.2 twins is within 50 nats of the best row in 12 episodes (ahead of the truth in
  1); at 5 minutes it is 361 nats or more behind in all.
- **The event error is learned more slowly than the source.** The truth's best grid point is the drawn one in 0,
  1, 2, 42 and 54 of the 62 episodes at 3, 4, 5, 10 and 20 minutes.
- **The plain term on data with an event error is not exact.** In one episode (log a −0.05, τ_e +5 s) it puts the
  truth 70 nats behind the best row at 4 minutes and 42,328 at 5: stations whose own shift plus τ_e passes its
  τ_max of 27 s. The C5 B term kept the truth first. If the generator draws the event error, the oracle must
  enumerate it (it does); L0 is not the result of the design without C5 B, which Run A below is.
- **Cost of the check.** 20,877 s per episode (mean; synthesis 8,104 s, the integrals 12,549 s; 32 processes per
  box on two boxes), twice what the 2,000-row smoke predicted (10,540 s; the box was shared); a one-off, not a
  cost of the oracle.

**The staged oracle with C5 B** (the exact enumeration in the oracle's staged loop, prune 50 nats on the marginal;
the generator draws the event error; otherwise as above, stage ends 2–20 min), against the same oracle without it
on the same episodes without the event draw (Run A: the generator's station errors and noise are the same draws,
only the event error differs):

| run | one row left at 2 / 3 / 4 / 5 min | 3 min: ESS (median; 90th percentile) | oracle per episode, mean (max) | season, box-hours |
|---|---|---|---|---|
| Run A: C1 B mixture, no event error | 1 / 20 / 27 / 14 | 87; 10,468 | 96.7 s (325.5) | 2.58 |
| Run A with the single truncated normal (σ_A 0.19) | 1 / 18 / 34 / 9 | 130; 10,301 | 92.3 s (180.4) | 2.56 |
| C5 B: event error drawn and enumerated | 1 / 17 / 30 / 14 | 195; 10,628 | 244.3 s (633.6) | 4.86 |

The truth was kept in all 186 episodes, and from 5 minutes one row is left in every one. C5 B moves three
episodes from 3 to 4 minutes and costs 2.5 times the oracle (the 3- and 4-minute stages, where all rows meet the
first stations: 79 and 103 s against 30 and 34 s). Season: 2,000 episodes on 32 processes, generator, preparation
and oracle, per-episode means measured on a loaded box (the check ran beside them), stage ends to 20 minutes (the
30–120-minute stages add a few seconds with one row).

### What the remaining uncertainty means for the score

Rows left are not the measure; what they imply for the warnings is. For every bench row, its coastal outcome at
V1's 46 zones was computed with V2's code and Green's functions (Kuril–Kamchatka r14, `pacific_4m`, site factors on,
the zone residuals ε = 0, instantaneous rupture), and V1's scoring gives each row's cost [zone, level, minute] for
24 hours (`scoring.zone_minute_cost`). At each minute, over the posterior's rows (weights from the oracle's
likelihood; above 1,000 rows, 1,000 draws by weight):

- the zones whose warning level (0.3, 1, 3 m) is not settled, i.e. no level has 95 % posterior probability;
- the Bayes plan from that minute on (each zone-minute's level of least expected cost under the posterior, made at
  that minute and not revised later), its expected cost (which equals the expected value of knowing the row, since
  each row's own best plan costs 0) and its regret on the truth;
- for scale, the regret of the plan a desk with no seismic information would make (the uniform prior over the
  20,000 rows);
- for context, the same for the truth row alone under 200 draws of V2's site terms ε (σ 0.38 in log amplitude,
  independent per zone): what remains when the source is known, which no seismic desk can learn.

The design as built, without C5 B (Run A: C1 B's mixture, lead 10 s, τ_max 27 s, real noise with Burg, the 10 mHz
low-pass of the synthetic; the generator draws no event error), 62 episodes:

| minute | episodes with more than one row (ESS > 1.05) | zones not settled to 95 % (sum; median) | plan's expected cost, de (sum; median) | plan's regret on the truth, de (sum; episodes > 0.01) |
|---|---|---|---|---|
| 3 | 34 | 1,100; 16 | 284; 2.34 | 101; 32 |
| 4 | 4 | 55; 0 | 1.72; 0 | 0.16; 2 |
| 5, 10, 20 | 0 | 0 | 0 | 0 |

With no seismic information the plan's regret on these truths sums to 162 de (median 0.99, the largest 44). With
the source known and the site terms not, the plan's expected cost sums to 81.6 de (median 0.068, 90th percentile
1.84, the largest 38.9; 5 zones not settled to 95 % in the median episode, 27 in the 90th percentile).

- **At 3 minutes the desk's uncertainty matters**: in half the episodes several rows remain and they imply
  different warnings for 16 zones (median); the plan's regret on the truth is 101 de in all, against 162 de for a
  plan with no seismic information (medians 0.18 and 0.99).
- **From 4 minutes it does not**: the 4 episodes with rows left disagree on a few zones at an expected cost of
  1.7 de in all, and no episode's plan differs from the truth's best by more than 0.14 de. A few rows left imply
  the same warnings; one row left settles the source part of the decision completely.
- **What decides the score after that is not seismic**: the site terms alone leave decisions worth 81.6 de over the
  62 episodes, half of what knowing nothing about the source costs. The gauges and buoys, not the seismometers,
  resolve them, and later.

The same with the single truncated normal (σ_A 0.19) instead of the mixture: at 3 minutes 37 episodes with rows
left, 289 de expected and 101 de regret; at 4 minutes 0.19 de and 0.

With C5 B's event error drawn and enumerated (the check's marginal over all 20,000 rows and the staged oracle's
pruned rows give the same numbers to the digits shown): at 3 minutes 34 episodes with rows left, 298 de expected and
97.8 de regret; at 4 minutes 5 episodes, 4.71 de and 0.24 de; from 5 minutes nothing. The plain term on the same
data (L0) gives 277 and 96 de at 3 minutes and 3.6 and 0.24 de at 4, and at 5 minutes a regret of 3.16 de in the
episode where it lost the truth. Without the low-pass, and with the zero-phase one: the C4 subsection above.

### Station errors are not independent: they correlate with distance between stations

The station laws treat each station's amplitude and timing errors as independent once the event term is removed.
The calibration records say otherwise. Per event (22 events, W band, finite-fault synthetics), with the event's
mean log A and mean τ removed, the residuals of two stations of one event correlate by their separation (two
sensors of one station left out; Spearman rank correlation, Pearson on residuals clipped at 3 robust sd close to it):

| separation | pairs (window all) | log A, window all | τ, window all | log A, W window | τ, W window |
|---|---|---|---|---|---|
| 0–2° | 5,911 | 0.76 | 0.61 | 0.51 | 0.40 |
| 2–5° | 17,383 | 0.62 | 0.48 | 0.36 | 0.22 |
| 5–10° | 21,921 | 0.36 | 0.29 | 0.13 | 0.10 |
| 10–20° | 19,072 | 0.50 | 0.27 | 0.19 | 0.12 |
| 20–40° | 44,947 | −0.17 | 0.01 | −0.11 | −0.06 |
| 40–180° | 177,763 | −0.04 | −0.12 | −0.05 | −0.06 |

(The moment-tensor synthetics give the same picture.) Neighbouring stations share a large part of their error, and
distant ones anticorrelate a little, as an error that varies smoothly with azimuth would (a source's radiation or
directivity misfit, or 3-D structure along similar paths). The oracle and the generator both treat the stations as
independent, so this is a realism gap, not an exactness one: the generator's world gives the oracle more
independent looks at the source than the real one would. An exact model of it is a regional term: stations
grouped into fixed regions (by azimuth and distance from the zone, fixed per zone, not per row), each region's
stations sharing an amplitude factor and a time shift on a grid, as the event error does for all stations. Its
cost per station is the event error's (one grid per station group), its size is measured by these pairs.

### The W store's ramp before P: not the antialiasing factor

`pstore.md` removed a wrap-around ramp from the P store with QSSP's antialiasing factor 0.001 (fomosto's default
is 0.1, which store v1.1 used). Four one-depth test stores with store v1.1's own configuration (15 km with its
10 km source radius, 40 km with radius 0; 5–20° every 1°; the full 7,200 s at 1 sample/s), each at 0.1 and at
0.001 (52 minutes each on one core), measured as before (a 20° thrust, eight azimuths, the largest of Z, N, E, raw
samples; rms before P over the rms of the first minute of P):

| depth, distance | [t_P − 30, t_P − 10) at 0.1 / 0.001 | [t_P − 10, t_P − 2) at 0.1 / 0.001 | store v1.1's node, [t_P − 10, t_P − 2) |
|---|---|---|---|
| 15 km, 5° | 0.528 / 0.528 | 0.652 / 0.669 | 0.651 |
| 15 km, 10° | 0.813 / 0.788 | 0.906 / 0.883 | 0.891 |
| 15 km, 15° | 0.608 / 0.702 | 0.654 / 0.761 | 0.495 |
| 15 km, 20° | 0.422 / 0.408 | 0.446 / 0.434 | 0.240 |
| 40 km, 5° | 0.542 / 0.526 | 0.683 / 0.667 | 0.680 |
| 40 km, 10° | 0.830 / 0.814 | 0.925 / 0.913 | 0.897 |
| 40 km, 15° | 0.524 / 0.525 | 0.634 / 0.609 | 0.586 |
| 40 km, 20° | 0.358 / 0.326 | 0.397 / 0.367 | 0.260 |

The tighter setting changes the ramp by a few hundredths (at most 0.11, at 15 km and 15°); it is not wrap-around (the W store's period is 7,200 s,
where the P store's was 1,638 s). The test stores at 0.1 match store v1.1's nodes at 5–10° to 0.03 and are
larger beyond (0.65 against 0.50 at 15 km, 15°), which these runs do not explain (pyrocko's engine and target
geometry against `store.py`'s, or the coarser distance set). A causal high-pass of store v1.1's traces (it cannot
move energy before P) leaves the ratio at 0.4–1.3 at 5–7° (2 mHz; 0.15–0.47 at 5 mHz) and lowers it to 0.08–0.26
at 10° and 0.03–0.21 at 15–20° (except 40 km, 15°, over [t_P − 10, t_P − 2): 0.64): the ramp is not only the
very long periods. No full rebuild was started. The window's lead (C2 C, 10 s) remains the
workaround; the cause (the mode sum's degree cut-off, the slowness window, the receiver in the ocean layer) is
untested.

## Phase 4 (2026-12-25): the desk finished for V3

Decisions: C6 C, C7 B (the maintainer), C8 to V3.1. Built on the laptop first, then measured on m3-2 and m3-3.

### Built (versions `seis-lik-5`, `seis-lp-zp-1`, `seis-config-1`, `seis-noise-ar-3`)

- **C6 C in the store.** `GFStore.lowpass_hz`: each node trace (all ten elastic10 traces) through a 4-pole
  Butterworth forward and back (`store.zero_phase_lowpass`: `sosfiltfilt` with 600 zeros prepended and no padding,
  so a trace that starts at rest stays causal on its own lattice) before the window, which then cuts the filter's
  precursor at the store's first P minus 10 s; `describe()` records it (`seis-lp-zp-1`, the corner, the pad).
  Tests: the node trace against an independent `sosfiltfilt` and a window written out by hand; a symmetric pulse
  keeps its centre (the causal filter moves it); the oracle on the low-passed store against the dense brute force.
- **C7 B: the event error on.** `SeismicTerm(event=...)` defaults to `lik.EVENT_ERROR_C5`, and the bench's generator
  draws it by default (`--event none` turns it off). A test checks the default; the tests of the plain term now pass
  `event=None`.
- **The P band's timing lattice.** `ModelError.tau_step_s` (0.2 s for the P band; τ_max a whole number of steps;
  the draws on the lattice); the oracle's τ lattices and the event error's extended lattice take non-integer
  shifts. Test: the brute force with a P-band law on 0.2 s and the event error on.
- **The P store reader.** `GFStore.from_pstore`: the P-window store v1's layout (`pz_d{depth_m:05d}m.npy`, four
  vertical traces in elastic10 slots 5, 6, 7, 9, each node starting on the 0.2 s lattice at its own time), an
  explicit irregular distance axis (0.1° to 30°, 0.2° beyond) and an irregular depth axis (4–80 km plus 9.99 and
  17.99), nodes never taken across the model's interfaces (10, 18, 80 km): within a layer only, as the store's
  notes require. Test: a small store in that layout (axes, nodes and bilinear weights, slots, starts, window).
- **`seismic.config`**: V3's values in one place for the generator and the oracle (the W band's window and
  low-pass, the laws, the event error, the noise fit) and the two stores as the desk uses them.
- **The noise's start-up, made stable (`seis-noise-ar-3`; found on the box).** A P-band channel is released as a
  window after the origin, so every one starts a fresh run from its AR model's stationary distribution, whose first
  p samples need the Cholesky factor of the model's covariance Γ_p. On real 5 sps hours that factorisation failed:
  2 of the 5,055 P-band noise models (order 32, first reflection coefficient 0.99998 and 0.99996) gave a Γ that is
  not positive definite in floating point. It stopped 3 of the first both-band run's 62 episodes and 6 of the first
  G6 run's 44 parts in the generator (the oracle would have failed alike); both runs were discarded and rerun from
  the start with the fix. `noise.startup_rows` now takes the factor from Levinson's recursion on the model's
  reflection coefficients (the step-down recursion from φ): sample i's best prediction from the i before it and its
  error variance, v_0 = σ² / Π(1 − k_j²), which is the same factor (1e-16 to 1e-14 relative on test models) without
  forming Γ; the generator's draw and the oracle's innovations both use it, so exactness is unchanged. Test: a model
  with k_1 = 1 − 2e-5 against an independent Levinson recursion, and the generator's fresh runs whitened by the
  oracle's rows. On the box, none of the 5,055 models fails. The W band is not affected (its runs continue the real
  hour across the origin).

### The precursor: how early each band becomes detectable (C6 C and the 10 s lead)

The zero-phase filter spreads each node trace's energy to before its first P; the window keeps 10 s of it (C2 C).
A signal before the event's first arrival is physically impossible. `scripts/v3_seis_precursor.py` measures, on
the bench's truths, per station: the oracle's information in [t_on − 10, t_on − 5), [t_on − 5, t_on) and after
t_on (the whitened synthetic's energy in nats, the expected log likelihood ratio an exact oracle gains), the first
time it reaches 1 nat at the station and the first time the network's summed information reaches 1, 5 and 20 nats;
and what an agent could see: the first time the synthetic's |x| reaches 3 times the real noise's rms (the W band's
1–10 mHz; the P band's 0.01–1 Hz), and the share of station records in which that happens before t_on. t_on is the
row's first arrival at the station (the earliest patch onset plus the store's first P at that patch's node). W band:
no low-pass, the causal form, the zero-phase form (C6 C), each with the 10 s lead or a 2 s lead and 2 s taper. P band
(no low-pass): the P store v1 as the desk windows it, with the 10 s lead or the 2 s one.

**Measured** (m3-2; 62 truths drawn as the bench draws them, 408 stations, about 25,000 station records per row of
the table, real noise models in both bands): the oracle's information per station (nats, median / 90th percentile),
its first nat at a station (median, s from t_on), the network's first 1 / 5 / 20 nats (s from the row's first
arrival anywhere, median; range of the 1 nat time), and the agent's first sight:

| | [t_on − 10, t_on − 5) | [t_on − 5, t_on) | [t_on, t_on + 10) | oracle's first nat, station | network 1 / 5 / 20 nats | agent: seen before t_on (more than 1 s before) |
|---|---|---|---|---|---|---|
| W, no low-pass, lead 10 s | 7,872 / 3.6e5 | 7.4e6 / 3.3e8 | 5.7e9 | −8.2 | −9.0 / −8.8 / −8.3 (−9.8 to −7.1) | 17 % (1.4 %) |
| W, causal, lead 10 s | 0 / 0 | 0 / 0 | 0.34 | +12.0 | +7.4 / +10.2 / +15.8 (−0.4 to +29) | 0 |
| **W, zero-phase (C6 C), lead 10 s** | 2.6 / 82 | 56 / 2,159 | 1,113 | −6.4 | −8.6 / −7.2 / −6.4 (−9.5 to −2.2) | 4.4 % (3.4 %) |
| W, no low-pass, lead 2 s | 0 | 42,742 / 2.1e6 | 2.5e9 | −1.2 | −1.3 / −1.1 / −1.0 | 17 % (0.2 %) |
| W, zero-phase, lead 2 s | 0 | 1.5 / 54 | 9,869 | −0.5 | −1.0 / −0.8 / −0.7 (−1.8 to +4.5) | 0.02 % (0) |
| **P, lead 10 s (V3)** | 364 / 56,263 | 59,989 / 4.4e6 | 1.6e6 | −8.5 | −9.5 / −9.4 / −9.2 (−9.9 to −9.0) | 87 % (5.1 %) |
| P, lead 2 s | 0 | 33,648 / 1.2e6 | 2.5e8 | −1.6 | −1.8 / −1.8 / −1.7 (−1.9 to −1.5) | 86 % (0.55 %) |

The agent's first sight relative to t_on (median; 10th and 90th percentiles): W zero-phase +53 s (+4.5, +658): the
W band's signal clears the noise long after P at most stations; P band −0.36 s (−0.58, +0.12) with the 10 s lead and
−0.34 s (−0.54, +0.13) with the 2 s lead.

- **Yes, both bands carry a physically impossible early signal, and C6 C is not its source.** With the 10 s lead
  (C2 C), the oracle has information from about 9 s before the event's first arrival in either band: the window
  admits what each store holds before its own model's first P, the W store's ramp (the section above: 40–90 % of
  the first minute of P's rms in [t_P − 10, t_P − 2) at 5–20°) and the P store's ringing and early energy
  (`pstore.md`). In the W band the zero-phase filter adds its precursor but removes the ramp's high frequencies, so
  it gives the oracle far less before the arrival than no filter (median 56 nats in the last 5 s at a station
  against 7.4 million) and reaches the network's thresholds slightly later.
- **An agent** sees the W band's precursor above 3 times the noise in 4.4 % of station records with C6 C (17 % with
  no low-pass). In the P band, which the tools pick arrivals from, the store's onset rises above 3 times the noise
  a median 0.36 s before the arrival in 87 % of records: QSSP's ringing just before P (`pstore.md`: 1.2–1.8 s before
  P at 2–5 % of the P peak, which for these earthquakes is far above the noise). More than 1 s early: 5.1 % of
  records with the 10 s lead, 0.55 % with the 2 s lead. An onset picker on the P band would read about 0.3–0.5 s
  early, inside the station timing law (σ_τ 2.4 s) and the event error (4.1 s).
- **What it is worth.** The precursor gives the network its first nats about 9 s early, against thousands of nats
  in the first 10 s after the arrival; the oracle's first stage ends at 2 minutes and the first arrival is at 70–75 s
  at the nearest distance, plus 5–30 s of latency. It cannot move the minute at which a row is left by much, and
  decisiveness with C6 C equals that with no low-pass (phase 3; and below with the event error on).
- **The causal form** has none (it is causal), but delays the W band by about 42 s.
- **A shorter lead** (2 s, with a 2 s taper) cuts the oracle's early information to about 1 s (W) and 1.7 s (P)
  before the arrival and the agent's W-band sightings to 0.02 %; the P band's onset stays about 0.35 s early (the
  ringing is within the last 2 s). It is a change to C2 C (the window is the generator's and the oracle's alike, so
  exact either way); the decisiveness, G6 and G7 below were run with the 10 s lead. Decision C9 at the end.

### G6 and G7: criteria (fixed 2026-12-25, before either was run)

- **Configuration:** V3's (`seismic.config`): the W band with the zero-phase 10 mHz low-pass, the P band from the P
  store v1 with its calibrated law, the event error on; Kuril–Kamchatka, the bench's 20,000-row catalogue and
  station set, real pre-origin noise in both bands; the staged oracle on the seismic term alone, stage ends 2, 3, 4,
  5, 6, 8, 10, 12, 15, 20, 30, 60, 120 minutes; after 120 minutes (the end of the bench's records) the posterior is
  the 120-minute one.
- **G6 (seismic-only SBC).** 500 episodes, each truth uniform over the catalogue's rows (truth seed 6, not a season
  seed). For each episode, zone z of V1's zones and threshold k (θ = 0.3 m on H2, 1 m and 3 m on Z): p = Σ_r w_r
  Φ(ln(Y_rzk / θ_k) / 0.38), the posterior over the rows alive times each row's chance of reaching θ under V2's site
  term (0 where Y_rzk = 0); the truth's outcome Y_truth,zk × exp(ε_z), ε_z ~ N(0, 0.38²) drawn per episode and zone
  (seeded), against θ_k, over the zones the truth row observes. **Pass: V2's rule**: every decile of p with at least
  200 pairs has |observed frequency − mean p| ≤ 0.03 at the check minutes 5, 10, 15, 20, 30, 45, 60, 90, 120, 180,
  240, 360, 720 pooled; the episode-cluster bootstrap reported beside it. Reported, not gated: the same at 2, 3 and 4
  minutes (where the seismic posterior is still spread), the PIT of the truth's Mw there, and the episodes in which
  the truth row was pruned.
- **G7 (pruning).** The same 500 episodes' oracle with rows pruned at 150 nats instead of 50, everything else and
  the seeds unchanged. **Pass**: max |Δp| ≤ 0.01 over every episode, zone, threshold and check minute (2 to 720), and
  no change in any zone's most probable level (0–3, from the table's p); the truth row kept under both.

### G6 and G7: results (2026-12-26)

Run on m3-2 and m3-3 (`v3_seis_lik_bench.py --random 500 --truth-seed 6`, V3's configuration as fixed above, prune
50 nats for G6 and 150 for G7; the analysis `scripts/v3_seis_sbc.py`). Two deviations from the criteria as written:
the runs' stage ends also include 45 and 90 minutes (the posterior at the check minutes 45 and 90 is that stage's,
not the 30- and 60-minute one; from 4 minutes on there is one row in every episode, so it changes nothing), and the
episodes were spread over parts and boxes to finish sooner (each episode's seeds depend only on its index, and the
episodes computed on both boxes matched byte for byte).

**G7 passes.** Over the 500 episodes, 46 zones, three thresholds and the 16 minutes from 2 to 720: max |Δp| = 0
exactly, no zone's most probable level changes (0 of 368,000 zone-minutes), and the truth row is kept under both
prunings in all 500. Δp is exactly 0 because every row the 150-nat run keeps beyond the 50-nat one (137,823
row-stages) has a weight of exactly 0 in double precision at the next saved stage end: it is by then more than 745
nats down. A side finding: the rows both runs keep do not have bit-identical log likelihoods in 130 of the 6,000
episode-stage ends (minutes 3 and 4), by at most 4.0e-5 nats among the rows within 50 nats of the best and 2.3e-8
of |L| overall; the batch of rows differs between the runs and with it the order of the floating-point sums (not
traced further). No weight differs.

**G6 fails V2's rule, on one decile.** 500 episodes, 69,000 (episode, zone, threshold) pairs per minute, 897,000
over the 13 check minutes pooled:

| decile of p | pairs | mean p | observed | gap | episode-cluster se |
|---|---|---|---|---|---|
| 0.0–0.1 | 826,462 | 0.0020 | 0.0019 | −0.0001 | 0.0002 |
| 0.1–0.2 | 11,895 | 0.1454 | 0.1432 | −0.0022 | 0.0112 |
| 0.2–0.3 | 7,891 | 0.2463 | 0.2471 | +0.0008 | 0.0158 |
| 0.3–0.4 | 6,136 | 0.3477 | 0.3305 | −0.0172 | 0.0203 |
| **0.4–0.5** | 4,498 | 0.4509 | 0.4827 | **+0.0318** | 0.0268 |
| 0.5–0.6 | 4,719 | 0.5493 | 0.5317 | −0.0176 | 0.0276 |
| 0.6–0.7 | 4,355 | 0.6500 | 0.6687 | +0.0187 | 0.0257 |
| 0.7–0.8 | 4,394 | 0.7492 | 0.7337 | −0.0155 | 0.0253 |
| 0.8–0.9 | 4,966 | 0.8528 | 0.8482 | −0.0046 | 0.0189 |
| 0.9–1.0 | 21,684 | 0.9781 | 0.9808 | +0.0027 | 0.0033 |

The pooled gap over the deciles in [0.3, 0.9] is −0.0019 ± 0.0101. The 0.4–0.5 decile's +0.0318 is past the 0.03
tolerance and 1.2 episode-cluster standard errors from 0.

What the failure is: from minute 4 the oracle holds one row, the truth, in all 500 episodes (6,500 of 6,500
episode-minutes at the check minutes), so at every check minute p is the truth row's own Φ(ln(Y_truth / θ) / 0.38),
which is right by construction for an outcome drawn from that site term. Scored with the truth row's p alone, the
same pairs give the same ten gaps to four decimals. The 13 check minutes pool 13 copies of one table (69,000 × 13),
so the 0.4–0.5 decile's 4,498 pairs are 346 outcomes, and 0.03 is about one standard error. The rule as
pre-registered could not pass a correct oracle on a desk this decisive; that should have been seen when it was
fixed. Neither the rule nor the site term's seed (606) was changed after the run.

How often rules fail (`scripts/v3_seis_g6_power.py`): the site term redrawn with fresh seeds, p the truth row's
(right by construction) or the truth row's with every amplitude stated 10 % or 25 % too high (wrong):

| rule | correct, G6's 500 truths | correct, 1,000 | correct, 2,000 | 10 % too high, 500 |
|---|---|---|---|---|
| V2's: every judged decile within 0.03 (G6 as fixed) | 0.78 | 0.38 | 0.09 | 1.00 |
| within max(0.03, 2 × the decile's cluster se) | 0.33 | 0.24 | 0.09 | 1.00 |
| within max(0.03, 2.5 × cluster se) | 0.12 | 0.09 | 0.06 | 1.00 |
| within max(0.03, 3 × cluster se) | 0.035 | 0.035 | 0.03 | 1.00 |
| the gap pooled over [0.3, 0.9] within 2 se | 0.065 | 0.065 | 0.05 | 1.00 |

(200 seeds for 500 and 1,000 truths, 100 for 2,000; the 1,000 and 2,000 truths drawn uniformly over the catalogue
with seeds 7001 and 7002; 25 % too high is caught in every draw too.) On G6's own table the cluster rules and the
pooled one pass (largest |gap| / cluster se 1.19; pooled −0.0019 ± 0.0101); that is after the fact and is not a
pass of G6 as fixed (C12).

Reported, not gated: the seismic posterior where it is spread.

| minute | episodes with more than one row within 50 nats (ESS > 1.05) | judged deciles past 0.03 (gap, cluster se) | Mw PIT deciles |
|---|---|---|---|
| 2 | 452 (446) | 0.3–0.4: +0.032 (0.032) | 0.074–0.136 |
| 3 | 110 (102) | 0.5–0.6: −0.061 (0.042); 0.6–0.7: −0.072 (0.057) | 0.074–0.118 |
| 4 | 0 (0) | 0.4–0.5: +0.032 (0.027) (the check minutes' table) | 0.082–0.120 |

(a decile is judged with at least 200 pairs; at 2 minutes the deciles 0.4–0.5 and 0.6–1.0 have 20–105 pairs and
are not judged; the PIT deciles' binomial se is 0.013.) Every gap is within 1.4 cluster standard errors; the test has
little power there (about 110 spread episodes at 3 minutes). The truth row was never pruned: at no saved minute in
any episode, and every episode's log ends with the truth kept (G6 and G7 alike).

### The P band's calibration (amendment 3; 22 events)

Downloads (BHZ, else HHZ) at 102–668 stations per event; 5,055 vertical records passed the data checks. 98,018
misfit rows over 5 bands × 2 windows × 2 source models.

- **The law** (main P band 10 mHz–1 Hz, window all, finite fault, the 12 fitting events, 2,218 records; event
  terms removed): σ_τ = 2.372 s (1.4826 MAD), τ_max = 7.2 s; the amplitude as C1 B's three-component mixture,
  weights 0.204, 0.764, 0.032 and σ 0.195, 0.474, 4.08 (`lik.P_BAND_ERROR`). Edge share 3.7 %.
- **Held-out check (10 events, 2,547 records): fails on two of four.** Amplitude inside the central 50 % / 90 %:
  0.635 (se 0.068, passes) / 0.952 (se 0.014: misses the bar, max(0.05, 2 se) = 0.05, by 0.002). Timing: 0.709 (se
  0.061, fails) / 0.918 (passes). The single truncated normal (σ_A 0.917) fails worse (0.830 / 0.983). Both misses
  are in one direction: the held-out events' residuals are tighter than the law, so the law is too wide; in the
  generator a wider law makes records less informative, so the desk measured with it is if anything less decisive
  than with a law that passed.
- **Frequency dependence** (window all, finite fault, σ_τ / median CC): 10–50 mHz 2.67 s / 0.86; 50–200 mHz 2.82 s /
  0.45; 0.2–0.5 Hz 9.8 s / 0.26; 0.5–1 Hz 9.2 s / 0.22: above 0.2 Hz the store's waveforms no longer match the
  records (correlation about 0.2–0.3, and the best shift is then often a cycle skip). The main band's law is
  dominated by its 10–200 mHz content, where the P wave of a large earthquake is strongest.
- **Shape error:** material, as in the W band (median E 39,580 times the noise in window all); C3 B (shape term
  off) applies to both bands.
- **Event terms** (all 22 events): sd log A 0.37, sd τ 1.6 s, mean τ +3.2 s: real P arrives about 3 s after the
  store's, as `pstore.md` notes (its model's P is 1.5–3 s early against ak135). The generator's world has no such
  bias (it uses the store), so it does not touch exactness; the shared event error (C5 B: σ log a 0.19, σ τ 4.1 s,
  centred on 0) is kept for both bands.
- **Moment-tensor synthetics** fit worse (median CC 0.33 against 0.68), as in the W band.

### Decisiveness with V3's configuration

- **W band alone, the event error on** (m3-3; run A's 62 truths; zero-phase low-pass; stage ends to 120 minutes):
  one row left at 2 / 3 / 4 minutes in 6 / 35 / 21 episodes, the same as phase 3's zero-phase run without the event
  error; the truth kept in all 62. **The plain oracle's mismatch is gone:** in episode t9_1 (the generator's event
  draw log a −0.05, τ_e +5 s), where the plain term had the truth 42,328 nats behind at 5 minutes, the term with
  the event error keeps it, alone from 4 minutes. Oracle 291 s per episode (stage ends to 120 minutes; 67 s to 20
  minutes without the event error in phase 3).
- **Both bands, the event error on: V3's configuration** (m3-2; the same 62 truths; the P band from the P store v1
  with `lik.P_BAND_ERROR` and real vertical noise; the noise start-up of `seis-noise-ar-3`; a first run with the old
  start-up lost 3 episodes and was discarded): one row left at 2 / 3 / 4 minutes in **7 / 45 / 10** episodes; the
  truth kept in all 62 (t9_1 alone from 3 minutes). At 3 minutes 10 of 62 episodes still hold more than one row
  (W band alone: 21); from 4 minutes none. Oracle 419 s per episode on a box loaded beyond its cores (generator
  17 s, preparation 20 s); the 3-minute stage is the costliest (133 s on average: every row scored with the first
  minute of P at the nearest stations).

**What it means for the score** (`item2.py`, phase 3's measure: per episode and minute, the posterior over the rows
alive, each row's source-only coastal outcomes, the Bayes level plan from that minute on; EVPI over the rows and the
plan's regret on the truth, in de; "site terms alone" is the floor no seismic desk can remove):

| minute 3, 62 episodes | episodes with ESS > 1.05 | Bayes plan's EVPI, sum (q90) | regret on the truth, sum (episodes > 0.01) | zones < 95 % settled, sum |
|---|---|---|---|---|
| W band alone, event error on | 20 | 181 de (10.5) | 40.2 de (19) | 678 |
| **both bands (V3)** | **8** | **83.9 de (8.1)** | **13.3 de (8)** | **315** |
| site terms alone (truth row) | | 81 de | | 557 |

From minute 4 every measure is 0 in both. **Minute 3 still carries real uncertainty, about half of what the W band
alone leaves:** in 8 of 62 episodes (13 %) the posterior still spans rows whose warnings differ (a median 39 zones
unsettled in those 8), and the Bayes plan's expected loss from not knowing the row (84 de over the 62) is as large
as the site terms' floor (81 de). Before 3 minutes the desk knows almost nothing: at 2 minutes the posterior's
effective number of rows is a median 18,000 of the 20,000, and 7 episodes are settled. The P band does not settle decisions before minute 3; it settles 11 more episodes
at minute 3 than the W band alone does.

### Cost with V3's configuration (G8)

Kuril–Kamchatka only (the other release zones were not run in phase 4; the Aleutians cost most at 2 minutes in
phase 2). Per episode, one core, both bands, measured in G6's runs (400 episode runs at 28 processes on a
64-vCPU box, prune 50 nats):

| | mean | median | 90 % | max |
|---|---|---|---|---|
| generator | 10.3 s | 5.0 s | 24 s | 108 s |
| preparation (the oracle's channels and noise models) | 11.5 s | 11.7 s | | |
| total until one row is left | 236 s | 190 s | 518 s | 698 s |
| the bench's whole loop (every stage to 120 minutes) | 424 s | 375 s | 700 s | 914 s |

The integrated oracle skips the seismic term once one row is left (the hook below), so the total until one row
is left is what a season pays: **2,000 × 236 s on 28 processes = 4.7 box-hours per season for this zone** (the
target is under 10); the bench's whole loop would be 8.4. The generator's mean is raised by each process's first
episode (it loads the stores). The 62 decisiveness truths, on a box loaded beyond its cores, gave 275 s and 456 s.
Phase 2 measured 1.4 box-hours with simulated AR(2) noise, an emulated P band and no event error; the difference is
the event error's grid (C5 B: every row scored at each of its points in the first stages), the real noise's higher
AR orders, and the P store's longer records. Memory caps the processes per box: each holds about 2.2 GB of its own
(half of it the two noise pools) and the zone's responses (46 GB) must stay in the page cache; with 44 processes on
a 123 GB box the runs waited on the disk (iowait 39 %; G6's first 108 episodes: 257 s and 559 s), with 28 they did
not.

### The hook in `integrated.run_episode` (prepared, not merged)

`integrated.py` belongs to the V2-fix stream, so the hook is kept here as a patch for when the streams merge. It adds
one argument and two lines after V2's ComCat term:

```diff
--- a/src/tsunamisim_v2/integrated.py
+++ b/src/tsunamisim_v2/integrated.py
@@ -2001,7 +2001,7 @@
                 sizes=None, prune_nats: float = PRUNE_NATS, stages_min=STAGES_MIN, layer: dict | None = None,
                 seed: int = 0, log=None, dart_te: bool | None = None,
                 refresh_any: bool | None = None,
-                gauge_mix: bool | None = None) -> tuple[dict[int, O.OracleResult], list[dict]]:
+                gauge_mix: bool | None = None, seis=None) -> tuple[dict[int, O.OracleResult], list[dict]]:
     """The integrated oracles of one episode over the first N rows of a zone-int catalogue (``cat.meta["zone_int"]``)
     for every N in ``sizes``, from one staged pass (``oracle.run_episode_nested``'s pruning: a row leaves an oracle
     at a stage's end once its log posterior is ``prune_nats`` below that oracle's best). ``seed``: the episode's
@@ -2061,6 +2061,8 @@
         times = grid[:cb]
         sub = cat if U.size == cat.n else cat.subset(U)
         L_cc = O.comcat_loglik(vis, sub, ms_params, origin, times, layer=layer)[:, c0:cb].copy()
+        if seis is not None and U.size > 1:     # V3's seismic desk (tsunamisim_v3.seismic.lik.SeismicTerm, rows = cat's)
+            L_cc += seis.loglik(U, times - origin, c0)
         L = L_cc.copy()
         t_cc = time.perf_counter() - t0
         snaps: dict[int, dict] = {}
```

`seis` is the episode's `SeismicTerm`: the V3 catalogue's rows in the zone-int catalogue's order with their rupture
timing (`synth.RowTiming`), both bands' responses at the episode's stations (`seismic.config.w_store` and
`p_store`), the released channels as the generator wrote them, `config.model_error()` and `config.EVENT_ERROR`. The
term counts everything released before each time, as `L_cc` does, so the staged pruning and the exact refinement
both include it; once every oracle holds one row it moves no weight and is skipped. Needed before it runs: the V3
catalogue must carry the rows' onsets (or hypocentres) and rise times (V2's `oracle.Catalogue` does not), and the
season generator must write the seismic channels with the same `seismic.config`.

### Text for the agent and for the public docs (drafts)

**For the agent** (the desk and its data only; for `seismic_tools.md` 5.1 "Bands" and the tools' docstrings):

> The W band (1 sample/s) carries the earthquake's signal below about 10 mHz (low-passed there with a zero-phase
> filter, so it is not delayed). Use the long-period channel below 10 mHz only. The P band (5 samples/s, vertical)
> carries the P wave to about 1 Hz. Both bands are ground displacement through each channel's response. Amplitudes
> and times at single stations are often off by tens of percent and some seconds (at some stations by a factor of two
> or more in amplitude, and in the W band by up to tens of seconds), and part of that is shared by every station
> recording the same earthquake. Expect a source's centre, depth and slip pattern to stay uncertain for longer than a
> single fit suggests, and weigh early estimates accordingly.

(Release review, 2026-12-26: the W band's description above 10 mHz and the comparison with an Earth model are gone,
as the release checklist's leaks 3 and 4 ask. Nothing in this text describes
the oracle, the catalogue or the benchmark's reference. It says nothing about
neighbouring stations sharing errors: V3's records do not have that (C8, V3.1). If C9 B is taken, nothing changes
here; if C11 B is, the P band's sentence becomes "to about 0.2 Hz".)

**For the public docs** (task card / `oracle.md`; not in the agent's prompt):

> The seismic desk's reference is exact: it conditions on every released seismogram, scoring each catalogue scenario
> with the same Green's functions, noise model and model-error laws the generator used, including an earthquake-wide
> amplitude and timing error shared by all stations (calibrated on 22 real earthquakes). Because the synthetic
> seismograms come from one 1-D Earth model and the scenarios are a finite catalogue, the reference typically
> identifies the scenario 3 to 4 minutes after the origin, after which its warning decisions are settled. Off
> Kuril–Kamchatka it had done so by 2 minutes in about one episode in twenty, by 3 minutes in about seven in ten and
> by 4 minutes in all but one of 500; the zones differ (Cascadia: by 2 minutes in about two in three; Peru–Chile,
> with the fewest stations: by 4 minutes in about three in five, by 6 in all; measured on both bands, 500
> Kuril–Kamchatka episodes and 62 in each other zone). Real duty scientists cannot be this
> certain, partly because the real Earth differs from any model; regional correlated errors (planned for V3.1)
> would make the desk less decisive. The W band's synthetic is low-passed at 10 mHz (zero phase), where the 1-D
> model is reliable; the P band's is not low-passed, and above about 0.2 Hz its waveforms match real records
> poorly.

### Lines to change in files the plan's owner keeps

Line numbers in `origin/v3-start` at `114bacf2`.

- `docs/v3/PLAN.md`:
  - "Gates" under "The seismic desk" (lines 271–276): error calibration is done for both bands (the P band's law
    misses its held-out check on two of four, C10); SBC is the seismic-only G6 (failed V2's rule; C12), the
    combined gate after V2's noise rebuild, whose rule must change first if its oracle also settles by 4 minutes;
    G7 passed; G8 4.7 box-hours per season (Kuril–Kamchatka).
  - "The seismic desk is too decisive" (lines 334–338): the outcome: calibrated on 22 real earthquakes in both bands,
    C1–C8 taken, the desk accepted as decisive (C7 B) with the shared event error on.
  - "Seismic calibration C1–C5" (lines 373–383, "W band only so far"): the P band is calibrated too (amendment 3).
  - "Seismic desk, C5 B's check" (lines 397–401): add the phase-4 result: with both bands one row is left by
    3 minutes in 52 of 62 episodes (390 of G6's 500) and by 4 in all; minute 3 still carries real uncertainty
    (8 of 62 with EVPI 84 de; 102 of 500 with more than one row weighted); G7 passed; G6 failed V2's rule on one
    decile, a rule a correct oracle fails four times in five on this desk (C12 open); C9–C11 open; cost 4.7
    box-hours per season for Kuril–Kamchatka.
- `docs/v3/seismic.md`: section 2's first paragraph (line 45, "W-phase needs only 1 sample/s …"): the W band's
  synthetic is low-passed at 10 mHz with zero phase (C6 C) and the P band comes from the P-window store; S3
  (line 308): built as B (the P-window store v1), calibrated (amendment 3).
- `docs/v2/oracle.md`: no seismic text today; V3's oracle section needs the public statement above and the
  seismic term's place in the staged loop (the hook).

## Phase 5 (2026-12-26): the final configuration

Decided 2026-12-26 (PLAN.md): the calibration rule is fixed before the final runs, and G6's failure under the old
rule stays on record (C12 C); C9 B (a 2 s lead and a 2 s taper before P, both bands), C10 A, C11 A; V3 ships on the
73 real days held (T10 B) and the 144-station set (`stations_v1`).

### G6's rule, fixed before the final runs (2026-12-26, before any phase-5 run)

The wording is shared with the V2 gauge stream (`docs/v2/oracle.md`), so V2's gauge-only gate and this desk's gate
use one rule.

**The rule.**
- **Pairs** are as in phase 4: an (episode, zone, threshold) item with p = Σ_r w_r Φ(ln(Y_rzk / θ_k) / 0.38), scored
  against the truth's outcome Y_truth,zk × exp(ε_z), over the zones the truth row observes.
- **Deciles:** ten equal-width bins of p over a table's pairs, the table's check minutes pooled. A decile is
  **judged** when it holds at least 200 pairs.
- **gap** = observed frequency − mean p. **se_c** is its episode-cluster bootstrap se, computed exactly as
  `v2_season_report.sbc_cluster` computes it: 2,000 draws of the episodes with replacement, seed 0, the sd of the
  draws' gaps.
- **Pass:** every judged decile of every table has |gap| ≤ max(0.03, 3 se_c).
- **Reported beside it, not gated:** the binomial se, and the gap pooled over [0.3, 0.9] with its se.
- **Code:** `v3_seis_g6_rule.rule` is the gate's code; `v3_seis_sbc.py` applies it, as `G6_phase5`.

**This desk's tables (design C).** The gate passes when both pass:
1. minutes 2 and 3 pooled, where the posterior is still spread;
2. minutes 4, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360 and 720 pooled.

Once one row is left, a table tests only the site term: in phase 4 that was every episode from minute 4. So the
first table carries the test of the seismic posterior, and the second its later consistency.

**Why two tables, not three (minutes 2, 3 and 4+ separately).** The rate at which a correct oracle fails was
measured with `scripts/v3_seis_g6_rule.py` on phase 4's G6 posteriors (500 episodes). In each null replicate:
- each episode and minute gets a pseudo-truth drawn from that minute's posterior. Given the data, the truth is
  distributed as the posterior, so each minute's p is calibrated for these outcomes;
- the site terms are drawn per episode and zone, shared by the episode's minutes;
- the pairs are scored with the rule.

Pseudo-truths drawn independently per minute understate how alike minutes 2 and 3 are, so the joint rates below
lean high. The alternatives:
- "amp10": every row's Y stated 10 % too high at every minute;
- "w^2": the posterior too confident at minutes 2–3 (w² renormalised);
- "MAP": all weight on the best row at minutes 2–3.

2,000 replicates (Monte Carlo se of a rate near 0.05: 0.005); P(the gate fails), per table in brackets:

| Design | Tables | correct oracle | amp10 | w^2 at 2–3 | MAP at 2–3 |
|---|---|---|---|---|---|
| A | min 2 / min 3 / min 4+ | 0.067 (0.013 / 0.035 / 0.027) | 1.00 | 0.071 | 1.00 |
| **C** | **min 2–3 / min 4+** | **0.051 (0.031 / 0.027)** | **1.00 (0.96 / 1.00)** | **0.055** | **1.00** |

What these rates show:
- The failures come from well-filled deciles: 86–500 effective episodes, where 3 se_c is above the 0.03 floor.
  Requiring a decile's pairs to come from at least 20 episodes, or from at least 30 or 50 effective episodes,
  changes no rate, so that condition is not part of the rule.
- Design C fails a correct oracle 5.1 % of the time (Monte Carlo se 0.5 %), the bar's "about 5 %". Design A fails
  one 6.7 % of the time, for no gain in power.
- It catches a 10 % amplitude error and a MAP-only posterior every time. A posterior that is w²-overconfident at
  minutes 2–3 is not detectable at this size (0.055 against 0.051).
- The same null, run on the final runs' own posteriors (it reads only the posteriors, never the outcomes), is
  reported beside the result. The rule and the tables do not change with it.

**Runs and seeds, fixed now.**
- **Configuration:** the final one. The window has a 2 s lead and a 2 s taper (C9 B). The station set is
  `stations_v1` (144 stations; the zone's at 5–90°). The W band is vertical only, zero-phase 10 mHz. The P band is
  the P store v1 with its law (C10 A, C11 A). The event error is on.
- **Real days:** per episode one of the 73 days held, uniform, and an origin uniform over the integer seconds in
  [600, 86,400) after the day's start. Each station uses its real hour before the origin in counts, its real gaps
  after it, and its channel's own instrument response (`instrument.py`). Each stream's latency is drawn from its
  network's captured streams (`realnoise.draw_stream_latency`).
- **Catalogue:** seed 1, 20,000 rows; the stage ends are phase 4's, with 45 and 90 minutes.
- **G6:** 500 truths, truth seed 12 (phase 4 used 6), site-term seed 1212 (phase 4: 606), judged by the rule above.
- **G7:** the same episodes pruned at 150 nats; phase 4's criteria.
- **G8:** cost, from G6's runs.
- **Decisiveness and speed:** from G6's runs. A 20-episode smoke run first, truth seed 99, used for no gate.
- **The other four zones** (Aleutians, Cascadia, Japan Trench, Peru–Chile): per zone 62 truths, truth seed 21, the
  decisiveness check and the cost. None of them has a kinematic block of its own, so the Kuril–Kamchatka file's
  block (rupture speeds and rise time, not zone-specific) is used for all.
- **A failure under this rule stops the work** and goes to the coordinator.

**The combined gate (agreed with the V2 gauge stream, 2026-12-26).**
- **Rule:** the same.
- **Episodes:** the joined-oracle gate reads episodes 500–1499 of each final season only (1,000 per season, decided
  2026-12-27; first agreed as 500–999). The gauge-only gate reads 0–499, and Tier 2's bank 0–74 (inside 0–499), so
  no joined-gate episode has been looked at.
- **Tables:** minutes 2–3 pooled and the later minutes pooled, as above. The joined posterior is one row from
  minute 4 on, so V2's check minutes alone (5–720) would test only the site term.
- **When:** written down before any final season is scored.
- **The 5 % bar:** whether it applies per gate or to the combined gate is the coordinator's call. If each of V2's
  five season tables fails a correct oracle about 3 % of the time, as this desk's tables do, the seven tables fail
  one about 18 % of the time together. The V2 stream is measuring its own rates, and also puts forward one table
  pooling its five seasons.

## Phase 5 results and the integration (2026-12-26)

### Phase 5: G6, G7, G8 and the other four zones (m3-3, the rule and seeds fixed above)

- **G6 passes under the rule, both tables** (500 truths, truth seed 12, site-term seed 1212, 144-station set, the
  73 real days, C9 B). Minutes 2–3 pooled: every judged decile within its bar; the largest gap +0.120 in decile
  0.4–0.5 against a bar of 0.224 (3 se_c). Minutes 4–720 pooled: every judged decile
  within; the largest gap +0.044 in decile 0.3–0.4 against 0.060. The truth was never pruned. For the record only:
  V2's old rule (every decile within ±0.03) would fail at deciles 0.3–0.4 (+0.044) and 0.8–0.9 (+0.030).
- **The rule's null on these posteriors** (2,000 replicates; it reads the posteriors, never the outcomes): design C
  fails a correct oracle 5.7 % of the time (minutes 2–3: 3.2 %, 4+: 2.9 %); amp10 1.00; w² at 2–3 0.050; MAP at 2–3
  1.00; design A 6.6 %.
- **G7 passes:** max |p₅₀ − p₁₅₀| = 2.2e-16 over 500 episodes × 46 zones × 3 thresholds × 16 minutes; 0 level
  changes in 368,000 zone-minutes; the truth kept in all 500 at both pruning levels.
- **Spread** (rows within 50 nats): more than one row at 2 / 3 / 4 minutes in 464 / 135 / 1 of 500 (phase 4: 452 /
  110 / 0).
- **G8, cost** (G6's runs, 56 processes on a 64-vCPU box, both bands, every stage to 720 minutes, prune 50): mean
  269 s per episode (median 230, 90 % 535, max 672).

**The other four zones** (62 truths each, truth seed 21, both bands, prune 50; more than one row within 50 nats):

| zone | stations | 2 min | 3 min | 4 min | 5 min | 6 min | oracle s, mean (median, 90 %, max) |
|---|---|---|---|---|---|---|---|
| Kuril–Kamchatka (G6, 500) | 85 | 92.8 % | 27.0 % | 0.2 % | 0 | 0 | 269 (230, 535, 672) |
| Japan Trench | 91 | 85.5 % | 1.6 % | 0 | 0 | 0 | 154 |
| Peru–Chile | 34 | 100 % | 63 % | 39 % | 14.5 % | 0 | 281 (q90 575) |
| Aleutians | 70 | 95.2 % | 35.5 % | 0 | 0 | 0 | 350 (332, 513, 573) |
| Cascadia | 78 | 35.5 % | 0 | 0 | 0 | 0 | 215 (167, 380, 411) |

The truth was kept in every episode of every zone. Peru–Chile, with the fewest stations at 5–90° (34), stays
undecided longest; Cascadia settles soonest.

### World 3: the hidden switch and the continuous P band (decided 2026-12-26: 2a B, 2b A)

Two leaks the release review found (the origin from the noise and from the P band's window) are closed in
`seismic.world` (`v3seis-world-3`, config `seis-config-3`, P window store `seis-pwindow-4`, generator `v3-season-2`):

- **The switch.** Each station's record is its real record until a switch D before the origin, D uniform over the
  whole seconds of [600, 3600] (10–60 minutes), one D per episode for every channel, kept in the hidden fields only.
  From the switch on the noise is the AR model fitted (Burg) on the real record's last `FIT_S` = 3,600 s before the
  switch, continued from those samples. The likelihood conditions from the same switch with the same fit (`lik`'s
  `k_switch`), so the generator and the oracle use one law.
- **The P band is continuous** from the record's start to its end, as the W band is. The synthetic's window ends
  with a 60 s taper (`config.P_END_TAPER_S`), and the P responses run 0–2,000 s after their first sample
  (`P_RESP_S`) with a 120 s cosine taper and 20 s of zeros at the end (`RESP_TAPER_S`, `RESP_ZERO_S`); the
  likelihood guards the zero tail (`_zero_tail`).
- **The shown record.** Both bands start at the last whole 10 minutes of the data clock at or before
  origin − D − 3,600 s (so the noise fit's whole window is shown, and the start places the origin only within D's
  50 minutes) and end at the last whole 10 minutes within origin + 7,200 s. The rule is the same for every band,
  station and zone; the end places the origin within 10 minutes, which the alarm's origin time already gives more
  sharply. The origin itself stays on V2's whole minute (item 8: not changed here).
- **The release schedule** (each stream's packet span, delay and phase, measured from the origin) moved to the
  hidden fields (`release`; world 2). The published `seismic/` folder holds the records, the station list and each
  channel's response only.

### World 4: the P responses were 620.8 s late in world 3 (found and fixed 2026-12-26)

**What happened.** `build_responses` caps a response's window at its Green's functions' length (the P store's
`n_t` = 6,896 samples of 0.2 s); `responses_cached` then took the *last* samples of the requested window
(lo = 10,000 − shape), so every P response began 3,104 samples = 620.8 s after its true first sample. The W store's
Green's functions are long enough (≥ 7,200 samples), so the W band was not affected. The generator and the oracle
read the same responses, so the joined oracle stayed exact for the world it simulated, but that world was wrong: in
world 3's pilot (200 episodes) the P band had no station with signal at minutes 2–5, and more than one row was left
at 4 minutes in 150 of 200 episodes.

**The fix** (`v3seis-world-4`, P responses cached as `pz3`, generator `v3-season-3`): a response shorter than the
window is padded with zeros to the window's end; `responses_cached` refuses a negative start. A test
(`test_cached_responses_past_the_store_end_are_padded_not_shifted`) fails on the old code. On world 4's episodes the
P band's first response sample equals the W band's at every station (249 station-episodes, difference 0.0 s; world
3: +620.8 s), and 3 stations carry P signal at 2 minutes, 6 at 3 minutes.

Merged with `v3-start` at `9521c270`, a seismic season's generator is `v3-season-4`: world 4's seismic part with V2's
gauges as `v2-season-11` (the start state by lag-clean-2). The pilot below was built as `v3-season-3`, on
`v2-season-10`'s gauges; its seismic files and the seismic-only results do not depend on the gauges.

### World 4 pilot: decisiveness, cost and the short G6-style check (m2r3p episodes 1700–1899, fresh)

Built with the generator as a final season would be (`v3_season.py rebuild --seismic`, world 4, 200 episodes in
145 s at 32 processes); the posterior is the episode's own `SeismicTerm` alone (`scripts/v3_seis_g6_world.py`: no
ComCat, no gauges), staged at G6's minutes with pruning at 50 nats. The outcomes are the catalogue rows'
source-only coastal outcomes computed as the bench's were (`catalogue.outcomes`, site factors on, no site term);
V2's zone-integrated catalogue stores none in its rows.

- **Decisiveness** (more than one row within 50 nats; ESS > 1.05 in brackets): 190 (190) of 200 at 2 minutes,
  62 (61) at 3, 0 from 4. The truth was never pruned. Phase 5's bench (500 episodes): 464 / 135 / 1.
- **Cost**, seismic term alone, every stage to 720 minutes, one core per episode at 32 processes: mean 145 s
  (median 103, 90 % 269, max 434); building the term 6.0 s; the stages at 2, 3 and 4 minutes 19, 68 and 52 s on
  average. The joined oracle adds the V2 oracle's own cost and skips the seismic term once one row is left.
- **The short G6-style check passes** under G6's rule, design C, site-term seed 1212 (358,800 pairs): minutes 2–3
  pooled, every judged decile within its bar (deciles 0.4–0.5 and 0.6–0.9 hold fewer than 200 pairs and are not
  judged); minutes 4–720 pooled, every decile within its bar (largest |gap| 0.020). The truth row alone passes too.
- **The rule's null on these posteriors** (2,000 replicates): design C fails a correct oracle 6.65 % of the time
  (minutes 2–3: 2.2 %, 4+: 4.65 %), against 5.7 % on phase 5's 500 episodes; amp10 0.985, w² at 2–3 0.066, MAP at
  2–3 1.00. At 200 episodes the later table's deciles are thinner, so its false-failure rate is higher.
- **The joined label** (the V2 oracle with the seismic term, `v3_season.py label`, 20 episodes at 20 processes):
  all 20 in 63 minutes, on a box shared with two brute-force checks. Wall time per episode: mean 1,476 s (median
  1,230, max 3,787), of which the seismic term mean 157 s (median 106, max 290; 13 %). One row was left from
  2 minutes in 2 episodes, from 3 minutes in 10 and from 4 minutes in 8. V2's label alone took a median 860 s per
  episode on an earlier 10-episode pilot.
- **The brute-force check on a world-4 episode** (`v3_seis_join_check.py`, episode 1700, 200 rows, the dense check
  on 4 rows): its first step, the seismic term of all 200 rows at every minute in one call, took 3,573 s (world 2:
  400 rows in 1,118 s, when the P band was a window around P). It ended on 2026-12-27, but the truth was not among
  its rows, so it did not test the pruning (World 5, "The brute-force checks").

### The session wrapper: world `v3s1`

- **`seismic/desk.py`** (`v3-desk-2`; the shown clock below): the six desk tools over an episode's `seismic/` folder (`list_seismic_stations`,
  `get_seismogram`, `predicted_arrivals`, `pick_p`, `mwp`, `wphase`). A sample is served, picked, integrated or
  inverted only once its stream's release schedule (`world.stream_release`, read from the hidden fields' `release`)
  says it has arrived. `predicted_arrivals`, `mwp` and `wphase` use only the hypocentre (and for `wphase` the origin
  time) the player gives; a call without them is refused. Fixed request times (`COSTS_S`: 0, 30, 10, 10 and 30 s);
  a `wphase` run takes `tools.wphase.processing_time_s(key, n)` of desk time, under a per-session key
  (`session_key`: HMAC-SHA256 of an operator secret and the episode id). `open_desk` reads only `release` from the
  hidden fields and checks the episode id.
- **`present.py`** (`v3-present-2`; the shown clock below): V2's presenter plus the desk; the desk's tools come before `stand_by`, their
  texts are `seismic.tools.TOOL_DESCRIPTIONS`; dates the player sees and gives are moved as V2 moves dates, to the
  millisecond. `tools.call_tool` takes extra tools and charges the time a tool reports (`_cost_s`), so a desk call
  goes through V1's session like every other request.
- **Prompt `p7-v3s1`**: p6-v2t1 with one paragraph on the desk, before the forecast's (the text is in
  `prompt.system_prompt_v3s1`; `DESK_COSTS_S` must equal `desk.COSTS_S`, which a test checks).
- **`stations.json`** band entries now publish the channel's response (poles, zeros, transfer, sensitivity
  frequency, polarity), which `mwp` and `wphase` need: a format change for the hub's builders (`docs/hub.md`).
- **`run_episode.py --world v3s1`** needs `--seismic-fields DIR` and `--desk-secret-file`; `wphase` also needs a
  Green's function database (`--wphase-gf`) and a ga-wphase install (`--wphase-python`).
- Tests: `tests/test_v3_seis_desk.py` (23).

### The shown clock: every seismic time moved by the origin offset (B2, 2026-12-26)

V2 shows the seismic alarm's origin `origin_offset_s` after the internal whole-minute origin, and moves every
solution and ETA with it. Until `v3-desk-2` the seismograms kept internal times, so the alarm's origin rounded down to
the minute was the seismograms' own origin, to the second. Now every seismic time the player sees is on the **shown
clock**: the files' times plus `origin_offset_s`, with dates moved by `offset_days` as every displayed date is.

- **The offset** is drawn over the whole minute, 0–59 whole seconds (`v2-present-4`, was 3–57), so the shown origin
  falls on a whole minute as often as a real one. Nothing in the V2 path used the 3–57 range: the first page comes
  180 s after the internal origin, so it follows the alarm's origin for any offset below 180 s. No extra error is
  added to the alarm: its origin is the true origin on the shown clock, as V2's alarm was by design.
- **The desk** (`v3-desk-2`, `SeismicDesk(shift_s=...)`, whole seconds): trace start and end times, each sample's
  release time, picks, predicted arrivals, `now_utc`, the station list's first and last samples, and `wphase`'s
  origin, hypocentre time and windows are all on the shown clock; the times a player passes in are read on the same
  clock. `open_desk` takes `shift_s`; `run_episode.py` passes `present.origin_offset_s(episode id)`, and the presenter
  refuses a desk whose `shift_s` differs from its own offset.
- **No boundary on the files' grid.** The files start and end on whole 10 minutes of the internal clock; moved by the
  offset, they would sit at `origin_offset_s` past a whole 10 minutes of the shown clock and give the offset away.
  Each trace is therefore cut after the shift to whole 10 minutes of the shown clock: from the first at or after its
  moved start to the last at or before its moved end. The cut removes at most 10 minutes at the start (real noise,
  before the switch; at least 50 minutes of the pre-switch record remain, against the oracle's 60-minute fit) and at
  most 59 s at the end (more than 109 minutes after the origin, past every response). The release schedule is
  measured from the origin, so on the shown clock it is measured from the shown origin. The offset is whole seconds,
  so every sample stays on a whole multiple of its interval (1 s, 0.2 s) on both clocks: the samples' sub-second
  phase is the same as the files' and says nothing.
- **The displayed clock moves too** (`v3-present-2`): V2's displayed clock plus `origin_offset_s`. A sample is shown
  once the session's internal time passes its release; on this clock that is the shown now, so the player reads
  exactly the seismic data the oracle conditions on, and never a sample stamped after the shown now. Keeping V2's
  clock and holding each sample until the shown now passed its shown time would have kept up to 59 s of released data
  from the player that the oracle has.
- **What the player can still infer.** The alarm's origin minus its whole minute is the offset; that was already so
  in V2. The offset no longer converts into anything on the seismograms, whose clock has no internal-time anchor. The
  tsunami data keep internal times (below), so on them the rounded alarm is still the wave's start, as in V2.
- **Tests** (`tests/test_v3_seis_desk.py`): the shown starts and ends are on whole 10 minutes and never at the
  offset past one, for offsets 0, 1, 19 and 59; every output moves by the offset (picks within 0.21 s, seismograms,
  the station list, `wphase`); the alarm, the clock and the seismograms agree (a noise-free P pulse picked within
  5 s of its travel time after the shown origin; no shown sample after the shown now); replays are exact.
  `tests/test_v2_present.py` checks the 0–59 range (all 60 values drawn) and the whole-minute rule.

### Disclosures and facts for the release

- **The noise's day/night level.** A station's noise comes from its real record at the drawn second of a real day,
  whatever the episode's local time of day, so the P band's cultural (day/night) noise level need not match the
  local time the episode shows.
- **Whole counts and quiet channels.** The records are int32 counts, as real data are; the likelihood treats them
  as continuous. Since world 5 a channel whose real record in the hour before the hidden switch is flat, or whose
  fitted noise is under 3 counts, is left out of the published records and of the likelihood, and looks like an
  outage: 3.6 of about 287 channels per episode in the pilot, at most 10 ("World 5" below). For every channel kept,
  the unmodelled rounding adds 1/12 count² to every sample, which through the AR whitening is (1/12)(1 + Σφ²) of
  innovation variance: a share (1/12)(1 + Σφ²)/σ², not the "under 0.93 %" this paragraph used to state (that figure
  was wrong: it is (1/12)/3², and it left out the 1 + Σφ²; corrected 2026-12-28, "Whole counts: the corrected
  share" below). Measured over the world-6 seasons: median 0.44 %, 90 % quantile 7.6 %, 99 % 14.8 %, max 26 %. The
  measurement that led to the
  rule, on world 4's 200 episodes (noise sd = the AR model's innovation sd, in counts): W band 16,311
  channel-episodes, 41 below 1 count and 73 below 3 (0.45 %), 1 % quantile 10.6, median 130; P band 16,309, 41 below
  1 and 203 below 3 (1.24 %), 1 % quantile 2.8, median 48. The unmodelled rounding adds 1/12 count² to each sample,
  (1/12)(1 + Σφ²) to the innovation variance (this sentence used to say "under 0.9 % of it for every channel above 3
  counts", which was wrong: corrected 2026-12-28, below). Three kinds lie below: records that are
  flat before the switch (one distinct value; GE.SUMG in 2 of 40 episodes checked; the fit's sd is the floor,
  1e-30), records that are nearly flat (4–21 distinct values, sd 0.33–0.49 counts; IU.CHTO, IU.KIP, II.XPFO,
  IU.DAV), and real noisy records whose high-order AR leaves innovations of 2–3 counts (US.BMO's P band, IU.TIXI).
  In the runs before world 5 the low channels' signal arrived after one row was left, and the truth was never
  pruned; the coordinator chose to leave such channels out (option B).
- **Clocks.** The published `seismic/` folders, every other file of a season and the public dataset are in internal
  time (the generator's and the oracle's: the real date, the whole-minute origin). The player never opens them: the
  desk's tools show the seismograms on the shown clock (above), and no tool returns a seismic time in internal time.
  The log keeps `harness.present.origin_offset_s` and `offset_days`, which convert between the two.
- **The tsunami data stay on whole minutes of the internal clock.** On the shown clock a gauge's or DART's record is
  `origin_offset_s` older than the seismograms', so the wave can start up to 59 s before the shown origin and reach
  a gauge up to 59 s before its shown ETA (as in V2, whose ETAs already moved with the origin).
- **Reproducibility.** The same rows give identical log likelihoods; adding rows to a batch changes 1–7 of 120
  entries by 1 ulp (≤ 8.4e-9 nats on 1e8) on one CPU type. Across OpenBLAS kernels (`OPENBLAS_CORETYPE` SkylakeX,
  Haswell, Prescott) 28–96 of 120 entries differ by ≤ 1.1e-7 nats (≤ 4e-15 relative). The joined labels are
  bit-reproducible on one CPU type only; a mixed spot fleet should pin `OPENBLAS_CORETYPE`.
- **The calibration rule for the joined gate** is the pooled rule in `docs/v2/oracle.md`, "The gate at 500 episodes
  per season" (commit 6387a6a1 on `v2-noisefix`), on episodes 500–1499 of each final season (1,000 per season,
  decided 2026-12-27), applied to the two tables agreed in phase 5 (minutes 2–3 pooled, minutes 4–720 pooled), each
  of which must pass both parts. `v2_season_report.py sbc --tables joined` builds them and reads 500–1499 by
  default; `sbc-pool` refuses a joined run on other episodes. In simulation **a correct oracle** fails it 0.3–1.5 %
  of the time for ρ between 0 and 0.5 (6.1 % at ρ = 1). The range is for a correct oracle only: it does not include
  the gauge-only gate's lean (`docs/v2/oracle.md`, "Before the joined gate"), which is not modelled ("The joined
  gate's false-failure rate" below).
- **Sizes.** World 4's published `seismic/` folder: median 14.6 MB per episode (12.4–17.3; `p.npz` about 12.3 MB, `w.npz`
  2.9 MB, `stations.json` 0.27 MB with the responses), against 5.6–6.2 MB in world 1, because the P band is now
  continuous over the whole record (up to 4 h 10 min at 5 samples/s). A whole event folder is about 18.9 MB; the
  hidden seismic fields 239 KB per episode. World 5's 500 episodes hold 7.38 GB of seismic files with the hidden
  fields (14.8 MB per episode). At 2,000 episodes a season that is about 29 GB of seismograms, 143–150 GB for five
  seasons in format 1 (the earlier estimate, 60 GB, was world 1's). **Every episode's seismograms are published
  (decided 2026-12-27), in format 2** (`tsunamisim-seismic/2`: a fixed predictor per trace, deflated; no new
  dependency): 13.5 MB per episode on five pilot episodes, about 135 GB for five seasons ("Size" below).

### Lines to change in files others keep (phase 5 and the integration)

Line numbers in `origin/v3-start` at `9521c270` (`PLAN.md` and `docs/v2/oracle.md` moved since `205a4969`; the others did not).

- `docs/v3/PLAN.md`, the decisions of 2026-12-26 (lines 420–459; the shown clock is already recorded there): G6 passed the fixed rule on fresh seeds and G7
  passed (phase 5); the hidden switch and the continuous P band are built (world 3), with the P responses' shift
  fixed (world 4); the seismic desk is served in sessions (`v3s1`); the published seismograms are about 150 GB for
  five seasons, not 60.
- `docs/v3/seismic.md`, section 2 (the bands): the P band is continuous over the record; both bands start on a
  whole 10 minutes at or before origin − D − 3,600 s and end on the last whole 10 minutes within origin + 2 h; the
  release schedule is in the hidden fields; `stations.json` carries each channel's response.
- `docs/v3/seismic_tools.md`, section 10 (lines 1092–1104): the copy of `TOOL_DESCRIPTIONS` predates the session
  wrapper. Today: `pick_p(station, search_from_utc, search_to_utc, threshold=6)`; `mwp(picks, lat, lon, depth_km)`,
  with "Distances and the S time come from your hypocentre."; `wphase(lat, lon, depth_km, origin_utc, stations)`,
  "from your hypocentre and origin time".
- `docs/v2/oracle.md` and `scripts/v2_season_report.py` (V2 stream): the joined gate's two tables (above); the
  public statement on the desk (phase 4's draft, updated below).
- `docs/hub.md`: done here (a band entry lists its response; the clocks).
- `docs/v2/oracle.md` lines 4529–4533 (`v2-present-3`'s list): "the alarm's origin 3-57 s after the
  internal one" is 0–59 whole seconds since `v2-present-4`; the seismic desk shows its times on the same displayed
  origin (`v3-desk-2`). `docs/runner.md` and `docs/CONTRACT-v2.md`: done here.

## World 5 and the joined gate (2026-12-27)

### World 5: quiet channels left out (option B, decided 2026-12-26)

**The rule** (`noise.quiet_reason`, `config.QUIET_SD_COUNTS` = 3 counts; `v3seis-world-5`, `seis-config-4`,
generator `v3-season-5`). A channel is left out of the published records and of the likelihood when its record in
the noise fit's window, the hour before the hidden switch, is flat (every finite sample equal), or when the noise
model fitted there has an innovation sd under 3 counts.
- The rule reads only the record before the switch and the model fitted on it: never the synthetic, the source or
  anything after the switch.
- The generator and the oracle apply the same function. The generator still makes a quiet channel's draws, so every
  other channel's samples stay as they were (a test compares them with the rule on and off). It leaves the channel
  out of the files and of the hidden fields' `channels`, and lists it in the hidden fields' `quiet` (id, reason, sd).
- The oracle recomputes the rule on the published record before the switch and refuses records that still hold a
  quiet channel.
- A station whose channels are all quiet stays in `stations.json` with no band, as a station with an outage does.
- Seismic-off output is unchanged.
- The unmodelled rounding's share of the innovation variance is (1/12)(1 + Σφ²)/σ²; this line used to say "under
  0.93 % above 3 counts", which was wrong (corrected 2026-12-28: median 0.44 %, max 26 %; see "Whole counts: the
  corrected share").

Tests (`tests/test_v3_seis_world.py`): a flat record, a low sd and a kept channel; the rule reads only the record
before the switch (changing samples after it changes nothing); the generator leaves quiet channels out and draws the
rest exactly as before; the oracle refuses records holding a quiet channel (sd and flat); the hidden fields list them.

**What it leaves out** (world 5's 500 episodes, m2r3p 1000–1499, Kuril–Kamchatka; per episode, from the hidden
fields). The rule depends only on a station's real record, so the other zones' rows apply the same episodes' real
days to each zone's modelled stations (by the 5–90° geometry: 85, 92, 35, 71 and 79 stations; phase 5's table counts
one station fewer in each of the last four).

| Stations | Channels | Quiet channels, mean (median, max) | Episodes with any | Stations with a quiet channel, mean (max) | Stations left with no channel, mean (max) |
|---|---|---|---|---|---|
| All 144 (the files) | 287.3 | 3.61 (4, 10) | 451 of 500 | 2.21 (6) | 1.40 (4) |
| Kuril–Kamchatka (85) | 169.5 | 1.48 (1, 6) | 379 | 1.12 (4) | 0.36 (2) |
| Japan Trench (92) | 183.5 | 1.55 (1, 6) | 389 | 1.15 (4) | 0.39 (2) |
| Peru–Chile (35) | 69.8 | 0.41 (0, 4) | 93 | 0.21 (2) | 0.20 (2) |
| Aleutians (71) | 141.6 | 1.37 (1, 6) | 359 | 1.03 (4) | 0.34 (2) |
| Cascadia (79) | 157.8 | 0.99 (0, 5) | 215 | 0.60 (4) | 0.40 (2) |

- "Left with no channel" counts a station whose other channel was already missing from its real record.
- By reason: sd under 3 counts, 1,084 P and 697 W channels; flat, 12 P and 12 W (all 500 episodes together).
- Most often left out: US.BMO's P band (264 of 500 episodes), C1.LL07 (W 245, P 242), C1.LL06 (182, 180), IU.TIXI
  (76, 76) and IU.SDV (56, 56).

**Disclosure for the release.** Channels whose real record in the hour before the hidden switch is flat, or whose
fitted noise is under 3 counts, are left out of the published records and of the oracle's likelihood; they look like
outages. In the pilot that was 3.6 of about 287 channels per episode on average (at most 10).

### Which results used world 3's late P responses

The fault (every P response 620.8 s late; above) needs a P response window longer than the P store's 1,379.2 s.
Only world 3 asked for one (`P_RESP_S` = 2,000 s, commit 17eb73b9); world 4 fixed it (f49baa7d, cache key `pz3`).
- **Used them:** world 3's pilot only (m2r3p 1500–1699, generator `v3-season-2`). It was set aside when the fault was
  found and is quoted above only as the fault's evidence. No gate result rests on it.
- **Did not use them:**
  - G6, G7, G8 and the other four zones (phases 4 and 5). The likelihood bench (`v3_seis_lik_bench.py`) builds the
    P responses only to the end of its P window: the zone's last first P plus 250 s, about 1,030 s at 90°, inside
    the store (cache key `pz1`).
  - Worlds 1 and 2: the integration's pilots (`off`, `on`, `on2`, `addon`), the first joined labels, and the dense
    and brute-force checks on world 2. `world.py` before 17eb73b9 sized the P responses by the same window.
  - The tools on the world's own records (T13, `v3_seis_tools_world.py`; docs/v3/seismic_tools.md 3.2). It builds
    its own responses to the bench's window.
- **Rerun on world 4** (fresh m2r3p 1700–1899; above): decisiveness, cost, the short G6-style check and its null, the
  joined label, and a brute-force check (episode 1700; it did not test the pruning, below).
- **Rerun on world 5, the final version** (fresh m2r3p 1000–1499; below): G6 on 500 episodes, G7, G8, the rule's null,
  decisiveness, the joined label (120 episodes) and a brute-force check (episode 1010; it did not test the
  pruning, below).
- **Not covered by a rerun on world 5:**
  - The other four zones. No season of theirs has been built with the desk, so their decisiveness and cost are phase
    5's bench figures (no hidden switch, a P band cut to its window, no quiet rule).
  - The tools on the world's records (T13). They were not rerun on world 5's files; that check belongs to the tools
    stream (`docs/v3/seismic_tools.md`). (Rerun on 2026-12-27: the picks did not move; below.)
  - Exactness against a brute force. The dense check passes on worlds 2, 4 and 5. The three brute-force checks
    (worlds 2, 4 and 5) ran to their end, but none had the truth among its rows, so none tested the pruning: not
    done (below). (Rerun on 2026-12-27 with the truth among the rows: all three pass; below.)
  - The joined label and both nulls (G6's rule, the joined gate's) cover Kuril–Kamchatka only. (The other four
    zones' joined labels, on scratch seasons, were run on 2026-12-27; below.)

### The joined gate's tables in `v2_season_report.py`

- `sbc --season S --tables joined` runs the approved rule (`v2-sbc-3`) on the joined gate's two tables:
  `JOINED_TABLES`, minutes 2–3 and minutes 4, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360 and 720 after the
  origin. Each table is V2's reliability table with its own episode-cluster bootstrap (2,000 resamples, seed 0) and
  the season's part (every judged decile within max(0.03, 4 se)). The season's part passes when both tables' do.
- **Its sample (decided 2026-12-27): episodes 500–1499 of each final season**, 1,000 per season (`JOINED_START`,
  `JOINED_N`). With `--tables joined`, `sbc` reads them by default (`--start 500 --max-n 1000`); V2's defaults stay
  `--start 0 --max-n 500`. `sbc.json` records the episodes read (`sample`: first and last index, and `gate_sample`,
  true only for exactly 500–1499 in order).
- `sbc.json` then has `"tables_set": "joined"` and one entry per table, and `sbc_bins.npz` holds each table's
  per-episode decile sums (`n_<table>`, `sum_p_<table>`, `sum_y_<table>`).
- `sbc-pool` reads the first season's run. For a joined run it applies both parts per table (pooled within
  max(0.03, 3 se), each season within max(0.03, 4 se)) and passes only when both tables pass both parts. It refuses
  a mix of joined and V2 runs, and a joined run that is not the gate's sample; `--any-sample` pools such runs
  (tests, pilots) and labels the result `NOT THE GATE SAMPLE`.
- Without `--tables`, `sbc` and `sbc-pool` give exactly V2's output as before (a test checks it), so the gauge-only
  gate is unchanged. Its agent (running from 79c196f6, no `--tables`) was told.

### Size: lossless options measured on the pilot (nothing published)

Measured on five world-4 episodes (local copies; the samples are the published int32 counts, gaps included). Today's
format is the samples' first differences, zigzagged, split into four byte planes and deflated in an `.npz`: 14.3 MB
per episode, 12.44 bits per sample in the W band (2.7 MB) and 10.37 in the P band (11.3 MB), plus `stations.json`
(0.27 MB) and the small index arrays. World 5 leaves out about 1.3 % of the channels (above). Sizes relative to
today, per band:

| Option | W band | P band | Per episode | Five seasons (10,000 episodes) | Read, both bands, per episode | Encode per episode | New dependency |
|---|---|---|---|---|---|---|---|
| Today | 1 | 1 | 14.3 MB | 143 GB | 0.07 s | | |
| Same, zlib level 9 | 0.998 | 0.996 | 14.3 MB | 143 GB | 0.07 s | 3.4 s | none |
| Same, bz2 | 0.988 | 0.975 | 14.0 MB | 140 GB | 1.15 s | 3.0 s | none (standard library) |
| Same, lzma (xz, preset 6) | 0.961 | 0.960 | 13.8 MB | 138 GB | 0.66 s | 13.3 s | none (standard library) |
| Fixed predictor per trace (FLAC's fixed orders 1–4, the smallest sum of residuals), deflate | 1.000 | 0.925 | 13.5 MB | 135 GB | 0.09 s | 0.8 s | none |
| Fixed predictor, lzma | 0.962 | 0.893 | 13.0 MB | 130 GB | 0.70 s | 12.6 s | none (standard library) |
| Fixed predictor, Rice code in two streams (unary quotients, fixed-width remainders; numpy, exact round trip) | 0.967 | 0.900 | 13.1 MB | 131 GB | 0.40 s | 1.2 s | none (our own codec) |
| MiniSEED Steim2 (size estimated on one trace in ten) | 1.190 | 1.126 | 16.3 MB | 163 GB | | | obspy (the `seismic` extra) |
| P band in hourly members per trace (deflate) | | 1.027 | 14.6 MB | 146 GB | one channel-hour 0.13 ms (a whole band 58 ms) | | none |
| Bound: entropy of a 16-term linear predictor's rounded residual | 0.789 | 0.856 | 12.1 MB | 121 GB | | | a FLAC-like coder: numba or C, or libFLAC |

- Every option measured round-trips exactly.
- `stations.json` deflates from 0.27 MB to 0.011 MB per episode (2.6 GB over five seasons), but it is an
  agent-visible file, so compressing it changes the published format.
- **No lossless option comes near 60 GB.** The best measured, the fixed predictor with lzma and a deflated station
  list, gives about 128 GB (−11 %). Even the predictor bound gives about 119 GB (−17 %). The real noise is close to
  incompressible: the P band's median innovation sd is 50 counts (about 7.6 bits per sample as a Gaussian), and the W
  band's is 133 counts.
- FLAC itself does not fit as is. libsndfile's FLAC takes at most 24-bit samples, while the counts reach about
  ±4.7 × 10⁷ (27 bits).
- Splitting the P band by hour helps reading only if the desk reads lazily. Today the desk and the oracle read both
  bands once per session or label, in 0.07 s, so the split would only add 2.7 %.
- Reaching 60 GB needs a change in content or a lossy step: quantizing below the noise (the options already put to
  the coordinator), a shorter record, a lower P sampling rate, fewer stations, or seismograms for fewer episodes.
  None is taken here.

**Decided 2026-12-27: publish every episode's seismograms, in the fixed-predictor format with deflate** (about
135 GB, no new dependency; `stations.json` as it is). Built in 5333b1c1 (`v3-integration`), nothing published:
- **Format 2** (`tsunamisim-seismic/2`, `scripts/hub_seismic.py`). `w.npz` and `p.npz` hold `ids`, `t0`, `ptr`,
  `order` (uint8 per trace) and `z`. `z` is the byte planes of each trace's zigzagged order-k difference (k = 1–4,
  modulo 2³², restarting at the trace's first sample), k chosen per trace by the smallest sum of absolute
  residuals; `savez_compressed` deflates them. `stations.json` is unchanged apart from its format string.
- **Readers.** `hub_seismic.read_band` and `check_event` and the desk's own reader (`desk.read_band`) take format 2
  and format 1 (the pilot builds; format 1 is exactly order 1 over all traces in one run). `check_event` requires
  the arrays of the format `stations.json` names. `write_event` writes format 2 only.
- **Generator** `v3-season-6` (the files' bytes change; the samples, hidden fields and oracle inputs do not).
- **Exact round trip, tested** (`tests/test_hub_v3.py`): traces that pick each order, the int32 extremes, gaps
  (`GAP`) and empty traces, one trace at a time and as a band; files written and read back in both formats by
  both readers; a bad order, an order count or a pointer that does not fit stops the reader.
- **On five real pilot episodes** (world 4, rewritten from format 1): every sample the same bit for bit, every
  folder passes `check_event`; 13.46 MB per episode against 14.31 (−5.9 %), so 134.6 GB for 10,000 episodes; both
  bands read in 0.09 s (format 1: 0.07 s). In the P band the orders chosen were 1 / 2 / 3 / 4 for 9 / 25 / 60 / 7
  % of the traces.

### World 5: the gates rerun on fresh episodes (m2r3p 1000–1499, the final generator)

Built as a final season would be (`v3_season.py rebuild --seismic`, `v3-season-5` on `v2-season-11`, 500 episodes in
about 5 minutes on 40 processes) in the pilot season `m2r3p`, on indices no earlier run had used. The rule and
the seeds of G6 are phase 5's (design C, site-term seed 1212, truth = the episode's own row). The posterior is each
episode's own `SeismicTerm` (`v3_seis_g6_world.py`: no ComCat, no gauges), staged at G6's minutes.

- **G6 passes, both tables** (500 episodes; 69,000 pairs a minute). Minutes 2–3 pooled: every judged decile within its
  bar; the largest gap −0.044 in decile 0.6–0.7 against a bar of 0.101 (decile 0.7–0.8 holds fewer than 200 pairs
  and is not judged). Minutes 4–720 pooled: every decile within; the largest gap −0.021 in decile 0.8–0.9 against
  0.050. The truth was never pruned at any minute.
- **The rule's null on these posteriors** (2,000 replicates; it reads the posteriors, never the outcomes): design C
  fails a correct oracle 4.85 % of the time (minutes 2–3: 2.7 %, 4+: 2.4 %); amp10 1.00; w² at 2–3 0.0485; MAP at
  2–3 1.00. Phase 5's bench gave 5.7 %, world 4's 200 episodes 6.65 %.
- **G7 passes:** max |p₅₀ − p₁₅₀| = 0 over 500 episodes × 46 zones × 3 thresholds × 16 minutes; 0 level changes in
  368,000 zone-minutes; the truth kept in all 500 at both pruning levels. More than one row within 150 nats at 2 /
  3 / 4 minutes: 469 / 162 / 6.
- **Decisiveness** (more than one row within 50 nats; ESS > 1.05 in brackets): 469 (469) of 500 at 2 minutes,
  160 (159) at 3, 6 (6) at 4, 0 from 5. Phase 5's bench: 464 / 135 / 1; world 4's 200: 190 / 62 / 0.
- **G8, cost** (the seismic term alone, every stage to 720 minutes, prune 50; 48 processes on the 64-vCPU box beside
  the brute-force checks): mean 207 s per episode (median 160, 90 % 402, max 753); building the term 9.7 s; the
  stages at 2, 3 and 4 minutes 29, 94 and 69 s on average. At prune 150 (26 processes beside the labels): mean 217 s.
  Phase 5: mean 269 s at 56 processes.
- **The channels in the likelihood** (the oracle's own view, 500 episodes): W 40,642 channel-episodes, P 40,289; the
  smallest noise sd 3.0007 and 3.0001 counts (none under 3); 1 % quantiles 12.5 and 3.6, medians 133 and 50; the
  rounding's share of the innovation variance at most 0.93 % (wrong: that is (1/12)/σ², without the whitening's
  1 + Σφ²; the corrected share, measured on world 6, has median 0.44 % and max 26 %: "Whole counts: the corrected
  share"). Every record is whole counts.

### The brute-force checks: they ended, but they did not test the pruning (not done)

Rerun on 2026-12-27 with the truth among the rows: see "The brute-force rerun: results" below. That section also
confirms, from 1010's row ids, the cause inferred here.

All three checks ran to their end; the timer cut none of them off. Their units (`integ-join3`, `w4-join`,
`w5-join`) ended with success, and the box stopped itself at 03:47 UTC on 2026-12-27 once all of them had ended.

| Check | World, episode | Rows | Seismic term, one call | B: no row pruned | A: pruned; pruned and screened | C: dense check, 4 rows |
|---|---|---:|---:|---:|---:|---|
| `join3` | 2, episode 3 | 400 | 1,118 s | 18,650 s | 1,610 s; 1,353 s | not run |
| `join1700` | 4, episode 1700 | 200 | 3,573 s | 11,406 s | 928 s; 924 s | max \|term − dense\| 1.6e-4 nats on values up to 1.05e9 (between rows: 1.5e-4) |
| `join1010` | 5, episode 1010 | 100 | 2,251 s | 7,836 s | 1,185 s; 1,108 s | max \|term − dense\| 2.3e-4 nats (between rows: 3.1e-4) |

- **The dense check passes** on worlds 4 and 5. The seismic term equals the dense Gaussian computation, which shares
  no code with `lik.py`, to within 2.3e-4 nats; world 4's values reach 1.05e9 nats, so that is about 2e-13 relative.
- **A and B differ.** The largest differences of the tables, A against B, are the same with and without screening:
  - world 5: p 1.0, b 1.0, a1/a2/a3 0.62/0.61/0.87, apost 0.008, p_se 0.16;
  - world 4: p 0.82, a1/a2/a3 0.23/0.35/0.60, apost 0.001, p_se 0.074;
  - world 2: p 0.996, a1/a2/a3 0.86/0.86/0.95, apost 0.003, p_se 0.16.
- **Both sit on one row, but not the same row.** The ESS agrees at every minute to 1e-13. From 3 minutes (world 2:
  from 5) B has one row above 1e-6 and an ESS of 1.0, and A has kept one or two rows (rows kept after each stage:
  world 5 100, 2, 1, …; world 4 200, 1, …; world 2 400, 400, 395, 1, …). Yet the per-row weights differ by 1.0
  within the first 10 minutes.
- **Why: the truth was not among the checks' rows.** The check runs the oracle on the catalogue's first N rows (the
  zone-int catalogue is nested, so they form a catalogue of their own). In all three episodes the truth's row is far
  outside them: row 15,616 (world 2), 16,435 (world 4) and 4,509 (world 5) of 20,000. The seasons draw the truth from
  every row (`truth_rows` 0).
  - So every row in the checks is a wrong source. Their log likelihoods reach about 1e9 nats, and the posterior sits
    on whichever wrong row fits least badly. That row changes as more stations' P waves arrive.
  - A drops a row once it is 50 nats below the best at a stage's end, and never takes it back. B keeps every row, so
    it can move to a row that A dropped.
  - This matches what was measured, but the check does not record which row each held. It is the likely cause, not a
    measured one.
- **What this means.**
  - These checks do not test the pruning in the case that matters. The labels run on the whole catalogue, which
    always holds the truth (catalogue mode).
  - The dense check shows that the term itself is right.
  - The pruning's guarantee is V2's. A row has under e⁻⁵⁰ of the weight when it is dropped. It could change a table
    later only by overtaking the best row by more than 50 nats, which wrong rows do here within minutes.
  - The evidence with the truth present is G7, for the seismic term alone: pruning at 50 and at 150 nats gave
    identical p over world 5's 500 episodes, and the truth was kept in all of them.
  - **Under the rule, a check that did not test its question is not done. The joined oracle's exactness against a
    brute force is not checked yet.** (Checked on 2026-12-27; "The brute-force rerun: results".)
- **The rerun that would check it** (not started; it needs the coordinator's go). Run the same script on episodes
  whose truth is among the first N rows:
  - world 5: episodes 1486 (truth row 37) and 1123 (row 63) at N = 100; 1426 (row 105, Mw 8.86), 1016 (135), 1176
    (179) and 1190 (188) at N = 200;
  - world 4: episode 1827 (row 66).
  - At world 5's measured times, one check takes about 3.5 hours on one core at N = 100 (the one call 2,250 s, B
    7,800 s, A twice 2,300 s, the dense check 3 minutes) and about 6.5 hours at N = 200. Three at once on m3-2 take
    3.5–6.5 box-hours.

### The brute-force rerun: the pass limit (fixed 2026-12-27, before the reruns)

The coordinator approved the rerun on 2026-12-27. This limit was written and pushed before any rerun started.

**The episodes** (world 5, built as above; the truth among the N rows):
- 1486 (truth row 37) and 1123 (row 63) at N = 100, and 1426 (row 105) at N = 200.
- The same script as before (`v3_seis_join_check.py`): A at `--screen-min` 2000 and 100, and the dense check on 2
  rows.
- Episode 1010 (truth row 4,509) is run again at N = 100 with the new row log, only to confirm the cause of the
  earlier disagreements. It is not a test.

**The row log** (`rows` in each A run's entry): the truth's row and whether it is among the N; the row each run
holds (the largest weight) at every grid minute, as runs of minutes; the rows A drops at each stage's end, and
whether the truth is among them; and the first minute the held rows differ.

**Pass**, for every episode and both A runs, needs both parts:
1. **Rows.** A never drops the truth's row, and the per-row posterior weights agree: max |W_A − W_B| ≤ 1e-6 over
   every row and grid minute. So the held row is the same at every minute where it has more than half the weight.
2. **The p table.** max |p_A − p_B| ≤ 0.01.
   - The zone tables are Monte Carlo, and their draws are shared among the rows present. A different set of rows
     can therefore move them slightly even when the row posterior is the same.
   - V2's pruning check (50 against 150 nats, the same seed) moved p by at most 0.002 (`docs/v2/oracle.md`,
     "Pruning at 50 nats against 150"). 0.01 is five times that.
- The other tables (a1–a3, apost, b, p_se, ess) are reported, not judged.
- **If any episode fails either part, the work stops and goes to the coordinator, as a defect until shown
  otherwise.**

### The joined gate's false-failure rate for a correct oracle (simulated before any final episode was scored)

**Method** (`joinsim.py`, private scratch, on the V2-fix stream's `calsim`):
- The rule is the approved one, `v2-sbc-3`, on both tables: each table's parts (a) and (b), with the cluster
  bootstrap as `sbc` runs it (2,000 resamples, seed 0).
- The truth is the gauge-only gate's surrogate. There is one latent uniform per episode and zone,
  U = Φ(√ρ F_e + √(1 − ρ) G_ez), shared by the three thresholds, every minute and both tables; a hit is 1[U < p].
- Each season is 500 episodes drawn with replacement from 119 of world 5's 120 joined labels (Kuril–Kamchatka,
  m2r3p 1000–1119; one label finished after the extraction). There are five seasons per set and 2,000 sets (Monte
  Carlo se 0.3–0.7 %).
- ρ comes from the pilot: the simulated cluster se against the labels' real cluster se in the middle deciles.
  Minutes 2–3 fit ρ ≈ 0.5 and minutes 4–720 fit ρ ≈ 0 (mean log se ratio −0.023 and −0.007). One latent cannot have
  both.
- The pilot's own tables (one season of 119 episodes, a diagnostic only) are within both parts' bars. Minutes
  4–720: decile 0's gap is −0.00017 on 206,299 pairs and decile 9's +0.0009 on 4,786; 79 % of its p are exactly 0
  or 1 (minutes 2–3: 32 %).

**Decided 2026-12-27: option B below**, the same rule on episodes 500–1499 (1,000 per season), both tables, each
passing both parts. For a correct oracle the gate then fails 0.3 / 0.9 / 1.2 / 1.5 % of the time at ρ = 0 / 0.05 /
0.2 / 0.5 (6.1 % at ρ = 1), from the simulation below. That range is for a correct oracle and does not include the
gauge-only gate's lean. The tools, tests and docs are changed to it ("The joined gate's tables", above).

**At 500 episodes per season (episodes 500–999, the sample first agreed):**

| Truth surrogate | Joined gate fails | Minutes 2–3 (a) | 2–3 (b) | 4–720 (a) | 4–720 (b) |
|---|---:|---:|---:|---:|---:|
| ρ = 0 | 2.05 % | 0.35 % | 0.6 % | 0.15 % | 1.1 % |
| ρ = 0.05 | 2.75 % | 1.1 % | 0.95 % | 0.65 % | 0.55 % |
| ρ = 0.2 | 3.65 % | 1.05 % | 1.0 % | 1.15 % | 1.1 % |
| ρ = 0.5 (minutes 2–3's fit, for both tables) | **6.15 %** | 1.6 % | 2.05 % | 1.95 % | 1.8 % |
| ρ = 1 | 11.0 % | 1.85 % | 4.6 % | 2.4 % | 4.85 % |
| Each table at its own fit (0.5 and 0), separate latents | 3.8 % | 1.05 % | 1.6 % | 0.3 % | 1.0 % |

- **The rate is 2–6 % for ρ between the two tables' fits, and 3.8 % with each table at its own fit. At the upper
  end (ρ = 0.5 for both) it is 6.15 %, above the 5 % target.** ρ = 1 is far outside both fits.
- The last row is not fully consistent either: both tables score the same outcomes, which separate latents ignore.
- **Power** at ρ = 0.5 (200 sets; the miss in all five seasons): a miss of +0.05 in decile 0.4–0.5, 86 %; −0.05 in
  decile 0.7–0.8, 75.5 %; +0.03 over deciles 0.1–0.9, 93 %; amplitudes 10 % above or below the oracle's, 100 %.
- This simulates a correct oracle only. The gauge-only gate's lean (`docs/v2/oracle.md`, "Before the joined gate")
  is not modelled here.

**Options put to the coordinator (the rule is not changed; B was chosen):**
- **A. Keep the gate as approved** (episodes 500–999). False failure 2–6 % (3.8 % at the per-table fits).
- **B. The same rule on 1,000 episodes per season (500–1499).** False failure 0.3, 0.9, 1.2 and 1.5 % at ρ = 0,
  0.05, 0.2 and 0.5 (6.1 % at ρ = 1). Power at ρ = 0.5 (100 sets): 100, 99, 97, 100 and 100 % for the five misses
  above.
  - It needs no extra labelling: the full labelling labels all 2,000 episodes of each season.
  - Its episodes stay apart from the gauge-only gate's (0–499) and Tier 2's (0–74).
  - It changes the gate's agreed sample, so it would have to be fixed before any of those episodes is scored.
- **C. 1,500 episodes per season (500–1999).** False failure 0.8, 0.5, 0.9, 1.7 and 3.7 % at ρ = 0, 0.05, 0.2, 0.5
  and 1; 1.1 % at the per-table fits. The notes for B apply.
- **D. A different rule.** This is listed only because it was simulated on the same draws; it changes the rule.
  - With (a) at 3.5 se and (b) at 4.5 se: 0.45, 0.8, 2.4 and 5.25 % at ρ = 0, 0.2, 0.5 and 1; power 70, 54, 85, 99
    and 99.5 %.
  - With one merged table (minutes 2–720): 0.95, 1.95, 3.3 and 6.1 %; power 77.5, 70.5, 85, 100 and 100 %.
- B keeps the rule, costs nothing extra and has the most power, so it is the recommendation.

### Cost: the joined labelling of the five final seasons, projected

**Measured** (world 5, Kuril–Kamchatka, m2r3p 1000–1119; `v3_season.py label`):
- 120 joined labels at 34 processes on one c7i.16xlarge (64 vCPUs, 32 cores). Each label is one process with one
  BLAS thread (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` all 1), so one core.
- The box also ran G7's 26 processes for the first 72 minutes, and the three brute-force checks throughout.
- Per label (119 of the 120 extracted): wall time mean 2,235 s (median 1,921, max 5,759); CPU time mean 2,244 s; of
  it the seismic term mean 215 s (median 180, max 591; 10.6 %).
- All 120 took 9,466 s. After G7 ended, 80 labels finished in 4,351 s: 66 labels an hour at 34 processes.
- World 4's 20 labels: mean 1,476 s (seismic term 157 s). V2's gauge-only label: 3,376 s at 44 processes
  (`docs/v2/oracle.md`). The joined label is cheaper because the seismic data leave one row by 2–4 minutes.

**Projection for 10,000 labels** (five seasons of 2,000):
- 6,233 core-hours at one core per label.
- 152 box-hours at 66 labels an hour; about 120 if about 60 processes per box add 25 % (not measured).
- Spot prices for c7i.16xlarge in us-west-2, 20–27 Dec, were $0.99–1.59 an hour by zone ($1.15 in 2b at the last
  reading). That gives $119–242 for the labelling ($138–175 at $1.15). At on-demand prices ($2.856 an hour) it would
  cost $343–434.
- Building the five seasons with the desk adds about 2 box-hours (500 episodes in about 5 minutes on 40 processes).

**Against the $400 cap:**
- The gauge-only work stands at $56.24 for the final build (`docs/v2/oracle.md`).
- Total at spot: $175–298, or $187–323 with 10 % added for interrupted spot runs. **It stays under $400 at spot.**
  At on-demand prices it would pass $400 ($399–490).
- Caveats:
  - Measured on Kuril–Kamchatka only (projected again with every zone's label time on 2026-12-27, below). The
    other zones' catalogues, stations and decisiveness differ; Peru–Chile's posterior stays spread longer (phase
    5), so its labels may cost more.
  - Spot capacity in one zone may not hold 60 processes on several boxes for the whole run.
  - A mixed spot fleet should pin `OPENBLAS_CORETYPE` (Reproducibility, above).

### Lines to change in files others keep (world 5)

Line numbers in `origin/v3-start` at `77787e45`.

- `docs/v2/oracle.md` line 4104 and lines 4136–4137: the joined gate runs `sbc --start 500 --tables joined --name
  NAME`, then `sbc-pool --name NAME`. It has two tables (minutes 2–3; minutes 4–720), and each must pass both parts.
  Its false-failure rate for a correct oracle is 2–6 % (3.8 % at the per-table fits); options B and C above would
  change its episodes.
- `docs/v2/oracle.md` lines 4419–4450 ("Before the joined gate"): its figures (2.75 % for a correct oracle) are for
  V2's one table, with the gauge-only p standing in. With the joined pilot's p over both tables: 2.05–6.15 % for ρ
  0–0.5, and 3.8 % at the per-table fits.
- `docs/v3/PLAN.md` lines 465–470 ("Seismic integration, state on 2026-12-26"): the open items now have results.
  - Quiet channels are left out (world 5).
  - The two tables are built (4126efbe on `v3-integration`); their false-failure rate is 2–6 %, with options.
  - The brute-force checks ended without testing the pruning (the truth was not among their rows); a rerun is
    proposed.
  - The size is 143–150 GB; the best lossless coding measured gives about 128 GB.
- `docs/v3/seismic.md` section 4 (lines 77–81): channels whose record is flat before the hidden switch, or whose
  fitted noise is under 3 counts, are left out and look like outages.

### Lines to change after the 2026-12-27 decisions (joined gate 500–1499, every seismogram published)

`origin/v3-start` at `baca6dfc` already carries both decisions (`docs/v2/oracle.md` lines 4057 and 4104,
`docs/v3/PLAN.md`'s "Decided by the maintainer after the gauge-only gate passed"). Left:
- `docs/v3/PLAN.md` line 449: "the joined gate 500–999" in the 2026-12-26 block; the later block in the same file
  supersedes it.
- `docs/v2/oracle.md` lines 4383, 4427 and 4430 ("Before the joined gate"): written for episodes 500–999. At 1,000
  episodes per season the correct-oracle rate is 0.3–1.5 % for ρ 0–0.5, not including the lean.
- `docs/v3/PLAN.md`, "losslessly compressed, about 135 GB": the format is `tsunamisim-seismic/2` (5333b1c1), 13.5
  MB per episode measured.

## The 2026-12-27 runs: the brute-force rerun, the other four zones, the full scale and T13

Run on m3-2 after the coordinator's go of 2026-12-27. The zones use 5333b1c1 (world 5, format 2). The brute-force
rerun and T13 read world 5's pilot files. No final-season episode was built with seismic or scored.

### The brute-force rerun: results (m3-2, 2026-12-27; the limit above, fixed before)

World 5 episodes, with the truth among the N rows. B is the brute force: every row to the end, with the seismic
term computed in one call. A is the label as it runs, at `--screen-min` 2000 and 100. **All three pass both parts
of the limit, at both settings.**

| Episode (truth row, N) | Seismic term, one call | B | A (2000) | A (100) | max abs(W_A − W_B) | max abs(p_A − p_B) | Truth dropped | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1123 (63, 100) | 1,628 s | 4,649 s | 1,300 s | 1,157 s | 3.5e-18 | 0 (every table identical) | never | **pass** |
| 1486 (37, 100) | 1,574 s | 5,734 s | 1,455 s | 1,155 s | 5.2e-18 | 0 (every table identical) | never | **pass** |
| 1426 (105, 200) | 3,942 s | 10,682 s | 3,042 s | 3,066 s (screened) | 1.0e-17 | 0 (every table identical) | never | **pass** |

- **The rows.**
  - 1123: at minute 2 the posterior is nearly flat over the 100 rows (the largest weight is 0.011, row 93). From
    minute 3 on, A and B both hold the truth's row with weight 1. A leaves 99 rows at minute 3's end and keeps
    only the truth.
  - 1486: the same pattern (row 93 at 0.0102 at minute 2, then the truth from minute 3).
  - 1426: the posterior stays nearly flat through minute 3 (row 93 at 0.0055), then holds the truth from minute 4.
    A leaves 199 rows at minute 4's end.
- **Screening.** `--screen-min` screens only when N is above it. So 1123's and 1486's two A runs (N = 100) took the
  same path, and only 1426's second run screens: it skipped 199 rows in the stage that ends at minute 4. It agrees
  with B exactly.
- **The dense check** of the seismic term against the dense brute force (minutes 2, 3, 4 and 6) agrees to rounding:
  - 1123 (rows 63 and 82): 0.16 nats on values up to 3.3 × 10¹², relative 5e-14;
  - 1486 (rows 37 and 82): 0.013 nats on values up to 5.2 × 10¹⁰, relative 3e-13;
  - 1426 (rows 93 and 105): 0.0003 nats on values up to 1.3 × 10¹¹, relative 2e-15.
- **The test is exact but easy.** In all three episodes the posterior is nearly flat and then on the truth alone:
  from minute 3 in 1123 and 1486, from minute 4 in 1426. So A drops every other row once. Episodes where several
  rows survive several stages (Peru–Chile: more than one row at minute 4 in 10 of 20) would exercise the pruning
  harder. No such episode has been run against the brute force.
- **What this tests, and what it does not.** It tests the pruning and the screening of rows against the brute
  force, with the truth among the rows, and they agree exactly. It does not test the gauges' eps quadrature: A and B
  share `StationInt`, so the defect the V2-fix stream found there (below) cannot show up here.

**The earlier disagreements: the cause confirmed from the row ids** (1010, truth row 4,509, not among its 100 rows;
run again only for the log, and stopped after its first A):
- A kept rows 36 and 75 at minute 3's end, dropping 98 rows. At minute 4's end it kept 36 alone, and it holds 36
  to the end.
- B held row 93 at minute 2, then 36 (minute 3), 65 (4), 62 (5–8), 89 (9), 75 (10–11) and so on: eight changes.
  Every row B held from minute 4 on was among the 98 that A had dropped at minute 3.
- With the truth outside the rows, no row explains the data. Each new minute can lift a row that was more than 50
  nats behind, and A had already left it. This is the cause inferred before, now read from the row ids.
- With the truth among the rows, a row A drops is more than 50 nats behind the best row and so behind the truth.
  Under the truth, its likelihood ratio against the truth is a martingale, so the chance it ever gains a factor
  e^k back is at most e^-k (Ville's inequality). The 1010 pattern needs the truth to be missing.

### The other four zones: scratch seasons through the whole joined pipeline (m3-2, 2026-12-27)

**What was run.** One scratch season per zone, built as a final season would be, but with seeds drawn for it
(`v3z-{jt,pc,al,ca}-s1`, never printed). It is not a final season and uses none of their episode lists.
- Code: 5333b1c1 (world 5, format 2, `v3-season-6`), on the released seasons' sources (`srcjs`): the zone
  catalogues and Green's function stores match the released seasons' sha256.
- Inputs: each zone's own seismic inputs, the shared station set and real days, and Kuril–Kamchatka's kinematic
  block for the rupture timing.
- 20 episodes per zone (0–19), all with seismic.
- Per zone (`zchain.sh`, private scratch):
  - the joined labels (`v3_season.py label`, 20 workers);
  - the visibility and leak checks;
  - G6-style runs at prune 50 and G7's at 150 (seismic only, the zone's outcomes);
  - a dense check of the seismic term on episode 0 (2 rows; minutes 2, 3, 4 and 6);
  - per-label times.
- Two zones ran at a time on one c7i.16xlarge (32 cores, 64 vCPUs), next to the brute-force runs: about 56–60
  processes at first, fewer as runs ended. World 5's labels ran at 34 label processes, with G7's 26 for their
  first 72 minutes. The loads are similar but not controlled, so the label times compare only roughly.

**Results** (oracle `v2-oracle-0.8.2+v3seis-world-5+seis-config-4`):

| | Japan Trench | Peru–Chile | Aleutians | Cascadia |
|---|---|---|---|---|
| Built | 20 / 20 (37.7 s each) | 20 / 20 (41.5 s) | 20 / 20 (31.3 s) | 18 / 20: episodes 2 and 6 fail (int32; below) |
| Channels per episode; modelled | 273.6; 176.4 | 271.1; 65.0 | 271.7; 135.2 | 271.8; 148.3 |
| Quiet channels left out, per episode | 3.45 | 3.2 | 4.05 | 3.5 |
| Visibility and leaks | clean | clean | clean | clean (the 18 built) |
| Dense check, max abs (nats) | 0.0027 on values near 3 × 10¹⁰ (relative 1e-13) | 4.7e-9 on values near 56 | 0.0046 on values near 10⁹ (relative 5e-12) | 0.0075 on values near 2 × 10¹¹ (relative 3e-14) |
| G7: max abs dp; level changes; truth kept | 0; 0 of 14,720; 20 / 20 at both | 0; 0 of 14,720; 20 / 20 | 0; 0 of 14,720; 20 / 20 | 0; 0 of 13,248; 18 / 18 |
| More than one row at minutes 2 / 3 / 4 / 5 / 6 (seismic only) | 16 / 0 / 0 / 0 / 0 | 20 / 14 / 10 / 4 / 0 | 19 / 6 / 0 / 0 / 0 | 11 / 0 / 0 / 0 / 0 |
| Truth pruned (seismic only, prune 50) | 0 | 0 | 0 | 0 |
| Seismic-only run, mean s (90 %, max) | 83 (120, 124) | 254 (518, 730) | 207 (372, 426) | 197 (363, 397) |
| Joined label, mean s (median; range) | 1,589 (1,471; 320–2,915) | 2,044 (1,808; 318–4,020) | 2,109 (2,059; 285–3,538) | 1,451 (1,546; 160–2,321) |
| Labels whose eps quadrature ran past its tail (`tail_over`) | 2 of 20 | 2 of 20 | 2 of 20 | 2 of 18 |
| Seismic files per episode (format 2) | 13.6 MB | 13.5 MB | 13.7 MB | 13.1 MB |

- **Visibility and leaks** (`zvis.py`, private scratch):
  - `check_event` passes on every episode, and every file is format 2 with the format's npz keys.
  - No channel that was left out appears in the files.
  - No seed and no truth row appear in any published file.
- **G7** passes in every zone, and G6's rule passes on these 20 episodes. With 20 episodes that is a diagnostic
  only.
- Peru–Chile, with the fewest modelled channels, stays undecided longest, as in phase 5.
- The spread at minutes 2–3 agrees with phase 5's 62 truths per zone within these small samples. Cascadia's 11 of
  18 at minute 2 is above phase 5's 35.5 %.
- `tail_over` counts the labels in which the gauges' eps quadrature hit the defect the V2-fix stream reported on
  2026-12-27 (`StationInt` in `integrated.py`: an integral that ran past its tail is stored as exact). Every label
  above uses the oracle as it stands, so the labels and their times are rerun once that is fixed. `quad_over` is 0
  everywhere.
- The file sizes agree with format 2's 13.46 MB measured on world 4.

### The world has no full scale (found 2026-12-27; reported, not fixed)

**What happened.** Two of the 20 Cascadia scratch episodes (indices 2 and 6) did not build:
`world.to_counts` raised "a record exceeds int32 counts". Both are US.ELK's P band (BHZ), about 8° from the zone.
- Episode 2 (Mw 7.96) peaks at 3.86 × 10⁹ counts at origin + 315 s, in the S and surface waves that the P store's
  full-wavefield window keeps (`pstore.md`: 0.4 s/km "to keep regional S and surface waves").
- Episode 6 (Mw 8.85) peaks at 2.16 × 10⁹ counts.

Nothing in the world clips a record or sets a full scale; `to_counts` raises instead, since the oracle does not
model clipping.

**How often** (`clipcount.py`, private scratch: per channel, the largest |count − median| in the published
records, against a 24-bit digitizer's ±8,388,607 counts):

| Zone (episodes) | P band over 2²³ | P over 2²⁷ | W over 2²³ | Over int32 |
|---|---|---|---|---|
| Kuril–Kamchatka, world 5, m2r3p 1000–1499 (500) | 3,081 of 68,081 channels, in 498 episodes | 176, in 122 | 109, in 96 | 0 |
| Japan Trench (20) | 83 of 2,727, in 20 | 2 | 4 | 0 |
| Peru–Chile (20) | 49 of 2,706, in 17 | 3 | 3 | 0 |
| Aleutians (20) | 122 of 2,709, in 19 | 8 | 4 | 0 |
| Cascadia (18 built) | 125 of 2,435, in 18 | 13, in 6 | 3 | 2 of 20 episodes |

- The stations most often over 2²³ are the regional ones: IU.MIDW, IU.MA2, IU.YAK, IU.MAJO and IU.INCN for
  Kuril–Kamchatka; II.FFC, US.ELK, II.PFO, US.EGMT, US.MSO and IU.ANMO for Cascadia.
- In ground velocity (counts over the published sensitivity), the P band reaches 0.45 m/s at US.MSO (Cascadia, Mw
  8.17), 0.069 m/s at US.ELK and 0.042 m/s at II.FFC. A real STS-2 clips near 13 mm/s, so real records there
  would be flat-topped.
- About 4.5 % of P channels pass a 24-bit range, in almost every episode. Only Cascadia passes int32: 2 of 20
  episodes (95 % range about 1–32 %), so a 2,000-episode Cascadia season would fail in the order of 200 builds.
- Exactness is not affected: nothing is clipped, and the oracle reads the counts as written. The problems are the
  failed builds and the realism: records no real instrument could make, which the release does not disclose yet.

**Options put to the coordinator (none chosen):**
- **A. Headroom only (exact).** Per (zone, station, band), divide the gain by 2^k, with k fixed in advance from
  the catalogue's largest prediction so that int32 always holds. This is a lower-gain version of the same channel,
  with its published sensitivity changed to match; the noise stays far above 3 counts. Disclose that the world has
  no full scale, with the figures above. It is small, but the realism does not change.
- **B. A real full scale (exact).** A rule that does not read the episode: where any catalogue row's predicted
  peak could pass the channel's full scale, publish the station's real low-gain or strong-motion channel instead,
  as a duty desk would read it. This needs those channels' responses, real-day records and noise models, so it is
  a larger job (likely V3.1).
- **C. The same rule, but leave those channels out (exact).** Simple, but it loses most regional (5–30°) P stations
  in each zone and delays decisiveness. The rule covers every row up to Mw 9.4, so it would drop more than the
  stations listed above.
- **D. Clip in the world and treat clipped samples as gaps in the oracle.** Realistic, but the oracle becomes
  approximate (a clip says something about the row). Not recommended.
- Rejected: drawing an episode again, or dropping it, when it overflows. That selects on the truth, and the oracle
  would have to condition on "did not overflow".
- The lean put with them: A for V3 with the disclosure, and B for V3.1. Cascadia's final season cannot be built
  with seismic until one of A–C is in.

### T13 on world 5's files: picks and Mwp (rerun 2026-12-27)

The tools stream's T13 measured the picker (`v3pick-2`) and Mwp on world 1's records. Rerun here on world 5's files
as published (`pilot/w5`, m2r3p 1000–1499, 500 episodes; the desk's reader, ObsPy 1.5.2), with the true onset from
the hidden fields (the first P over the rupture's patches: the P store's travel time, the patch's onset and the
event's tau). Picks searched within ±30 s of the IASP91 P.

| | World 5 | T13 (world 1) |
|---|---:|---:|
| P traces / picked | 40,289 / 39,953 (99.2 %) | 99.3 % |
| More than 2 s early | 1.6 % (626) | 1.5 % |
| More than 2 s late | 4.4 % (1,743) | 4.2 % |
| Within 1 s | 78 % | 77 % |
| Median pick − onset | −0.59 s | −0.60 s |
| 5th / 95th percentile | −1.32 / +0.89 s | −1.36 / +0.83 s |

- By distance: 5–15° median −1.09 s (T13 −1.1), 10 of 909 more than 2 s early (T13: none of about 78); 15–30°: 64
  of 5,244; 30–90°: 552 of 33,800 (1.6 %, as T13).
- Network Mwp (picks, Whitmore's correction, stations at 15–90°, about 76 per value) minus the event's Mw, by Mw:

| Mw | World 5, mean (sd) | Episodes | T13 |
|---|---:|---:|---:|
| 7.5–7.8 | −0.14 (0.12) | 250 | −0.07 |
| 7.8–8.1 | −0.23 | 116 | −0.22 |
| 8.1–8.4 | −0.37 | 67 | −0.37 |
| 8.4–8.7 | −0.48 | 38 | −0.54 |
| 8.7–9.0 | −0.54 | 23 | −0.67 |
| 9.0–9.4 | −0.76 | 6 | −0.66 |

- Uncorrected: −0.28 / −0.41 / −0.57 / −0.72 / −0.82 / −1.05 (T13 −0.23 / −0.40 / −0.57 / −0.77 / −0.93 / −0.96).
- Station values that failed: SNR under 5 (1,008), an outage in the baseline (25), around P (24), P too near the
  window's end (9).
- **Reading.** The picks did not move. Mwp did not move beyond noise except at 7.5–7.8, which reads 0.07 lower than
  T13's (about 3 se of T13's 8 truths there). It stays inside the disclosure ("0.1–0.2 lower than the real desk
  below 8.4"; the real desk reads +0.02 at 7.5–7.8).

### Cost: the joined labelling, projected again with every zone's label time

The projection above used Kuril–Kamchatka's labels for all five seasons. It now uses each zone's own mean label time
(the table above; world 5's 2,235 s for Kuril–Kamchatka). Each zone's rate is taken as 66 labels an hour × 2,235 s /
its mean, and each season has 2,000 labels:

| Season | Mean label (s) | Core-hours | Box-hours |
|---|---:|---:|---:|
| Kuril–Kamchatka | 2,235 | 1,242 | 30.3 |
| Japan Trench | 1,589 | 883 | 21.5 |
| Peru–Chile | 2,044 | 1,136 | 27.7 |
| Aleutians | 2,109 | 1,172 | 28.6 |
| Cascadia | 1,451 | 806 | 19.7 |
| **All five** | | **5,238** | **127.8** |

- **Spot.** At $0.99–1.59 an hour that is $127–203 for the labelling, or $139–224 with 10 % added for interrupted
  runs.
- **Total.** With the gauge-only final build ($56.24): $183–259, or $195–280 with the 10 %. That stays under the
  $400 cap at spot; the earlier projection was $175–298 ($187–323).
- **On demand** ($2.856 an hour) it would be $365 plus $56: $421, over the cap.
- Building the five seasons with the desk adds about 2 box-hours, as before.
- **Peru–Chile is not the most expensive.** Its seismic part stays spread longest (seismic-only mean 254 s against
  83–207 s elsewhere), but the gauge part dominates the label. Its mean (2,044 s) is below Kuril–Kamchatka's and the
  Aleutians'.
- **Caveats:**
  - These are 20 (Cascadia 18) labels per zone, under similar but not controlled load.
  - The oracle will change when the eps-quadrature defect is fixed, and the times with it.
  - Cascadia's season cannot be built until the full-scale defect is resolved (above). Option C would change its
    channels and so its cost.
  - The spot caveats above still hold.

### What must be run again if the oracle changes

The V2-fix stream is testing the lean's cause, and the eps-quadrature defect (`StationInt`) is open. If either
changes the oracle:
- **Rerun:**
  - every joined label: world 5's 120, world 4's 20, and these zones' 78;
  - their label times, and so the cost projection;
  - the joined gate's false-failure simulation (it resamples world 5's joined p);
  - the brute-force rerun, if the change touches the row weights. Its A and B share the gauge code, so it still
    tests only the pruning and screening.
- **Not affected** (seismic only, or no oracle in them): G6 and G7, the seismic-only runs and their spread, the
  dense checks of the seismic term, T13, the quiet-channel counts, the file format and sizes, the visibility and
  leak checks, and the full-scale counts.

### Lines to change in files others keep (2026-12-27 runs)

Line numbers in `origin/v3-start` at `baca6dfc`.
- `docs/v3/PLAN.md` lines 478–482 ("Still open before the joined gate"):
  - The brute-force rerun passes on 1123, 1486 and 1426 (N = 200, the only run that screens), exactly: weights to
    1e-17 and every table identical.
  - The other four zones have been through the full joined pipeline on scratch seasons. G7, the visibility and leak
    checks, the dense checks and the truth kept all pass.
  - Add an open item: the world has no full scale. Two of 20 Cascadia scratch episodes exceed int32 and do not
    build, so Cascadia's final season cannot be built with seismic until option A, B or C is chosen.
- `docs/v3/seismic.md`: if option A is chosen, a disclosure that the records have no full scale. About 4.5 % of P
  channels pass a 24-bit range; near stations in large events reach ground velocities a real broadband would clip
  at.

## Option B: real strong-motion channels and real full scales (design, 2026-12-27; built without strong motion as world 6)

The maintainer chose option B on 2026-12-27: real strong-motion or low-gain channels where a broadband would go off
scale. This section is the design. Nothing below is built; the build waits for the coordinator's go.

The requirements:
- the oracle stays exact;
- realism matters most;
- every record fits the file format with room to spare for every catalogue row in every zone, in both bands;
- V2's part of every season stays byte-identical, so the gauge-only results and Tier 2 still hold.

The real channels, full scales and licences come from the tools stream's channel table (2026-12-27, from FDSN
station metadata at response level; private scratch until it is committed). Its noise sample is still running.

### The scale of the problem, with the real full scales

**The full scales.** A broadband's full scale in counts is the smaller of the digitizer's range and the sensor's
output limit (20 V, assumed in the table) times the sensitivity.
- Digitizers: 2²⁵ counts (26-bit Q330HR and similar) on most IU and II channels, 2²³ (24-bit Q330) on the rest,
  and 8 × 10⁶ on Centaurs.
- In ground velocity, the P channels' full scales run from 1.0 mm/s (high-gain STS-2: IU.MIDW, some epochs of G.DZM,
  US.ELK's HHZ, IU.SDV, GE.SNAA) through 5.6–8.6 mm/s (STS-1) to 13–17 mm/s (STS-2, T120, STS-6A). The median is
  9.0 mm/s.
- 20 stations change configuration over the 73 days. The ranges below use each station's smallest and largest full
  scale.

**Records over full scale** (per episode and channel, the largest |count − median| over the published record,
`peaks.py`, private scratch, 578 episodes):

| Season (episodes) | P records over | P stations | W records over | W stations |
|---|---|---|---|---|
| Kuril–Kamchatka, world 5 (500) | 1,189–1,205 of 68,081 (1.75 %) | 23–30 | 50–60 of 68,442 (0.07–0.09 %) | 16–21 |
| Japan Trench (20) | 23 (0.84 %) | 8 | 2 (0.07 %) | 1 |
| Peru–Chile (20) | 19–26 (0.7–1.0 %) | 9 | 2 (0.07 %) | 2 |
| Aleutians (20) | 66 (2.4 %) | 13 | 3–4 (0.11–0.15 %) | 2–3 |
| Cascadia (18 built) | 76–80 (3.1–3.3 %) | 12 | 2 (0.08 %) | 2 |

- Cascadia's two unbuilt episodes (3.9 × 10⁹ and 2.2 × 10⁹ counts at US.ELK) come on top.
- The largest count in a built episode is 1.0 × 10⁹ (47 % of int32).
- **Strong-motion coverage.** Half of Kuril–Kamchatka's P records over full scale (about 600 of 1,200) are at
  stations with no co-located strong-motion P channel: IU.MA2, IU.YAK, IU.BILL, IU.TIXI, IU.YSS, G.INU, G.DZM.
  - 97 of the 144 stations have one on all 73 days, 15 on some, and 32 on none.
  - IU.MA2, IU.PET and IU.YSS have only a 1-sps LNZ.
- **A check for the build.** IU.QSPA is 133° from Kuril–Kamchatka, so it carries noise only there. Its P record still
  reaches 4.3 × 10⁷ counts in about 1 % of episodes, above its tabulated full scale (3.4 × 10⁷). Either the real
  noise day passes the tabulated full scale, which would make the table wrong for that channel, or the AR
  continuation of an hour that held a real large signal does. The peaks above are over the whole record, so a few
  records over full scale may be of this kind. The build splits the real part, the noise continuation and the
  signal.

### The designs compared

**(a) A fixed swap per (zone, station, band).** Where any catalogue row could pass the broadband's full scale,
publish the strong-motion (or low-gain) channel instead, in every episode of that zone.
- **Exact:** yes. The swap reads only the catalogue.
- **Realism: poor.**
  - It replaces the broadband in every episode, including those where it stays on scale. That is at least 9,666–
    12,914 quiet P records (14–19 % of Kuril–Kamchatka's) and 7,646–9,931 W records (11–15 %), counting only
    stations that passed in a drawn episode. An any-row rule swaps more.
  - In the 20-episode zones, at least 5–6.5 % of P records and 0.7–1.9 % of W records.
  - Real desks keep both channels.
  - A strong-motion channel's noise is far above a broadband's at 1–10 mHz, so a swapped station's W band carries
    little for most events.
- **Gaps in the rule:**
  - The 7 stations above with no strong-motion P channel would have to be left out.
  - A's law is unbounded, so "could pass" needs a quantile of A. A kept broadband can still pass in a rare episode,
    and then it needs (b2)'s clip anyway.
- **Cost:** no oracle change; an any-row bound per channel (about 1 box-hour).

**(b) Both channels where the station has both; the broadband flat-topped at its real full scale.**

- **(b1) Clipped samples as censored data** (clip where signal + noise passes full scale).
  - **Not exact.** Under the AR noise, a clipped run's probability is a multivariate normal orthant integral whose
    dimension is the run's length (tens to thousands of samples).
  - The samples after a run depend on the unseen values inside it. There is no closed form.
  - Quasi-Monte Carlo (Genz) is about 1e-3 relative, per row, τ and event-grid point. That is costly and
    approximate. **Not recommended.**
- **(b2) Clipped samples as a gap whose start and end the oracle models.** **Exact, in closed form. Recommended.**
  - The clip is decided by the noise-free signal: sample k is clipped when |μ + e^a A x(k − τ − τ_e)| > FS − m.
    Here μ is the noise model's mean, (a, τ_e) is the event error and m is a margin (below).
  - A clipped sample is published as the full-scale value with that sign.
  - The noise is drawn in runs split at the clipped stretches, each starting fresh, as at outages now.
  - The clipped set is then a deterministic function of (row, τ, τ_e, a, A), and the oracle conditions on it
    exactly (next section).
  - **Realism:** both channels, as real stations publish them. A broadband without a strong-motion partner (the 7
    above, and IU.PET, AK.GCSA, AT.SIT, G.COYC, II.XPFO near their zones) simply clips at its real full scale, as a
    real one would.
  - **What differs from a real record** (disclosed):
    - the clip starts when the noise-free signal reaches FS − m, so there is a step of at most m at the onset;
    - there is no sensor nonlinearity and no mass-recentring transient after a clip;
    - the flat top is clean, where real records decimated to 5 samples/s ring around it.

| | (a) swap | (b1) censored | (b2) modelled gap |
|---|---|---|---|
| Exact | yes | no | yes (closed form) |
| Broadband kept where on scale | no (≥ 14–19 % of Kuril–Kamchatka's P records lost) | yes | yes |
| Stations with no strong-motion channel | left out | clipped | clipped |
| Oracle change | none | large, approximate | moderate (below) |
| Format room for every row | needs the any-row bound | by construction | by construction |

### (b2) in detail

**The world** (every channel with a real full scale: broadband in both bands, and the strong-motion channel):
- m = 40 σ_m, with σ_m the AR model's marginal sd, from the fit before the switch (known to the oracle).
- C = {k : |μ + e^a A x(k − τ − τ_e)| > FS − m}. Because |μ| < FS − m, C only grows with A: sample k enters at
  A_k = (FS − m − μ·sign x_k) / (e^a |x_k|).
- Published values:
  - in C: the digitizer's extreme count with the signal's sign;
  - elsewhere: μ + e^a A x + noise, with the noise in fresh runs split at C.
- An unclipped sample can land exactly on full scale only with noise of at least 40 σ_m. Its chance is below e⁻⁸⁰⁰,
  under float64's smallest number; the world raises if it ever happens.
- **The strong-motion channel** (the table's ?N? Z with the lowest rate of at least 5 sps, decimated to the P band's
  5 samples/s):
  - it joins the station's P group: the same A and τ, its own response, real-day noise and full scale (mostly 2 g);
  - it uses the same Green's functions, with only the instrument response different;
  - a station without one on a day lacks the channel that day, as at an outage.

**The oracle**, per station group, row, τ on the lattice and event-grid point (a, τ_e):
- The clipped samples are those at full scale. They count as gaps in the innovations, so b and c run over the
  unclipped samples as now; the gaps are the same for every row.
- Over the released samples:
  - a_lo = max of A_k over the clipped samples;
  - a_hi = min of A_k over the unclipped samples with x_k ≠ 0;
  - a clipped sample whose sign differs from x_k makes the term −∞.
- The amplitude integral runs over (a_lo, a_hi] instead of (0, ∞). Each component of the scale mixture becomes:

      log ∫_{a_lo}^{a_hi} N(A; 1, s²)/Φ(1/s) e^{A b − A² c/2} dA
          = (as now, without its log Φ(q/√P)) + log[Φ((a_hi − q/P)√P) − Φ((a_lo − q/P)√P)]

  - The log-difference of Φ is computed stably (erfc forms).
  - An empty interval gives −∞.
  - A channel that did not clip still bounds A from above: that it stayed on scale is information too.
- **Exactness:**
  - Given (row, τ, τ_e, a, A) the clipped set is deterministic, and it equals the observed one exactly when
    A ∈ (a_lo, a_hi].
  - On that interval the unclipped samples' density is today's Gaussian in A, with gaps at the clips.
  - So the A integral is closed, and the sums over τ and the event grid are as now. Nothing is approximated.
  - The shape term stays off; it cannot be combined with the event error (C3 B).
- **Bit-identical thresholds.** The oracle computes the thresholds' x_k with the generator's own synthesis function,
  not the whitened path. So both sides compare the same floating-point numbers with FS − m. A test checks that the
  truth always lies in (a_lo, a_hi].
- **Cost.**
  - The raw synthetic's running extremes are needed only where a_hi can change a float64 result: where A's prior
    mass above it is still representable.
  - The strong-motion channels add up to three quarters more P channels (112 of 144 stations have one on some
    days), so the seismic term grows by an estimated 50–80 %. The seismic term is about 10 % of a joined label, so
    a label grows 5–10 %, thresholds included.
  - The full labelling becomes about 135–141 box-hours, $203–303 at spot with the gauge-only build. That is under
    $400.

**Format room** (requirement 2), by construction:
- Every channel with a full scale is clipped at it, so a published count is at most max(FS, |μ| + FS − m + noise).
  FS ≤ 2²⁵, so that is far inside int32, for every row and both bands.
- The strong-motion channels' full scale (2 g) is far above the store's accelerations: the largest P velocity drawn,
  0.45 m/s, is about 0.6 m/s² at 0.2 Hz.
- The any-row bound (Σ over units of slip × the unit response's peak, × the largest A and e^a) is still computed per
  zone, channel and band (about 1 box-hour), to report how often each channel can clip.
- The format becomes `tsunamisim-seismic/3`:
  - a band `a` (strong-motion vertical, 5 samples/s, acceleration response);
  - each channel's full-scale count in `stations.json`;
  - readers for formats 1 and 2 kept.
- The size grows with the strong-motion channels: an estimated 170–220 GB for five seasons, against 135 GB.

**Not in V3:** low-gain long-period (LN) channels in the W band. The W band passes full scale in 0.07–0.15 % of
records, and (b2) handles that exactly.

### What must be rebuilt and rerun

Code (no box):
- world: full scales, the clip rule, runs split at clips, the band-`a` channels;
- format 3 and its readers;
- the oracle: the gaps at clips, the interval integral, the strong-motion channel in the P group;
- the desk and session (serve band `a`).
- Tests:
  - the interval integral against quadrature;
  - a small dense case with clipping against a direct normal density with numeric A integration;
  - the truth always consistent over many draws;
  - the round trip.

Data (with the tools stream):
- the strong-motion responses (fetched) and full scales (in the table);
- the strong-motion records for the 73 real days, cut like the broadband pool (`v3_seis_realdays.py`);
- noise fits; licences (the same terms as the broadband; none restricted).

Box runs (m3-2 or m3-3; m3-2 has 19 GB free, and the strong-motion responses add about 20–40 % per zone):

| Run | Box-hours |
|---|---|
| Strong-motion real days cut to the pool, responses per zone, the any-row bound | 1.5 |
| The pilot season's seismic part (Kuril–Kamchatka, 500 episodes) and the four scratch zones (20 each) | 0.5 |
| G6, G7, G8 on the pilot and the zones | 2.5 |
| Dense checks with clipping, visibility and leaks, sizes, quiet counts, T13 | 0.5 |
| Brute force: a Peru–Chile episode where several rows survive several stages, and a clipped episode (after the eps fix) | 3 |
| Joined labels after the eps fix (the pilot's 120, the zones' 78) and the joined gate's null | 3.5 |
| **Best case** | **11.5** |
| Reruns after a failed check or a late data fix | +6 |
| **Worst case** | **17.5** |

- About 42 box-hours remain.
- The final seasons (about 2 box-hours to build) and the full labelling (about 140 box-hours on spot, within the $400
  cap) come after the gates, with the go.
- **V2 stays byte-identical.** The seismic step draws after the gauges and DARTs, on its own streams. A check builds
  scratch episodes with world 5 and with the new world and compares every non-seismic file's hash.

Calendar:
- **Best: 3 days.** The data in parallel with the code (1.5 days), then the runs (1 day): ready for the final build
  on 2026-12-30 or 31, if the eps fix is merged by then.
- **Worst: 6 days (2027-01-02 to 03).** The strong-motion archives miss many of the 73 days, a check fails and needs
  a fix, or the eps fix is late. The joined labels and the brute force wait for it.

## World 6: clipping at the real full scale (2026-12-27; built, pilot passed)

The maintainer chose option A on 2026-12-27: (b2) as designed above, **without any strong-motion band**. Every
broadband channel clips at its real digitizer's full scale, in both bands. The DC offset is part of the clip rule,
as in a real digitizer. This section is what was built (`e9e4738b`, branch `v3-integration`), the gates fixed
before any run of it, and the pilot's results (all passed).

Versions: world `v3seis-world-6`, file format `tsunamisim-seismic/3`, likelihood `seis-lik-7` (6 at the build;
7 skips groups whose clip bounds bound nothing, below), synthesis
`seis-synth-5`, configuration `seis-config-5`, desk `v3-desk-4` (the full scale passed to the tools), generator
`v3-season-7`.

### The rule (one function for the generator and the oracle)

- **Full scale** FS per channel and real day: `fullscale_v1.json`, built by `scripts/v3_seis_fullscale.py` from the
  tools stream's table (20,966 channel-days, every day and channel of the real-day pool). How each value is known:

  | Status | Meaning | Channel-days | FS (counts) |
  |---|---|---|---|
  | family | the counts per volt match a logger family's nominal gain | 14,448 / 5,484 | 2²⁵ / 2²³ |
  | nominal | a Centaur, range from its nominal gain alone (AU.KDU, AU.MTN, AU.NFK, GE.SUMG, GE.TIRR) | 522 | 8 × 10⁶ |
  | metadata | the datalogger description states the range (AU.RABL) | 108 | 8 × 10⁶ |
  | measured | a real record's flat top (AU.MAW, part of the days) | 44 | 2²³ |
  | **assumed** | no datalogger named: 24-bit assumed (AU.MAW 102, G.DZM 146, G.TAOE 112 channel-days) | **360** | 2²³ |

  Each episode's hidden fields carry every channel's FS and whether it is assumed (`fs`, `fs_assumed`), so the
  share of clipped records that rests on an assumed full scale is counted per run.
- **Margin.** L = FS − m with **m = FS/16** (`lik.CLIP_MARGIN_DIV`, public, shown in `config.describe()["clip"]`).
  It was fixed from world 5's noise before any world-6 run. On Kuril–Kamchatka's 500 world-5 episodes (modelled
  channels, the rule below without its fit-deviation term), the channels left out would be:

  | m | FS/4 | FS/8 | **FS/16** | FS/32 | FS/64 |
  |---|---|---|---|---|---|
  | W band (40,282 channel-episodes) | 0.34 % | 0.33 % | **0.37 %** | 0.50 % | 1.02 % |
  | P band (39,917) | 0.34 % | 0.33 % | **0.38 %** | 0.53 % | 1.06 % |

  FS/16 is the smallest margin before the noise term starts to remove channels, so it clips as close to the real
  range as the noise allows. The offset and the real hour remove the same channels at every margin.
- **Clip.** Sample k of a channel clips when |μ + e^a A x_k| > L, with μ the AR model's mean (the fit before the
  switch), e^a the event amplitude, A the station amplitude and x_k the synthetic. It is published as ±FS with the
  sign of x_k. Because |μ| < L (the rule below), that is the same as k entering at
  A > thr_k = (L − μ·sign x_k) / |x_k| · e^(−a).
  `lik.clip_thresholds` computes thr_k for both sides, from the same x: the oracle's thresholds use
  `synth.rows_shifted`, which now sums lag 0 first, so each row's own synthesis and the shifted stack give the same
  bits, and IEEE monotonicity gives the same comparisons.
- **Noise after a clip.** After the switch, every sample has its own keyed standard normal. The AR recursion runs
  between clips and restarts after each clipped run from its start-up rows (Levinson), with the same keyed normals.
  So the unclipped samples' joint law, given which samples clipped, is the AR law with gaps at the clips. That is
  what the oracle computes, and the published noise depends on the clip mask only: two hidden worlds that clip the
  same samples publish the same noise to the bit, and later channels' draws do not depend on what clipped (test
  below).
- **The rule against loud channels** (`noise.loud_reason`, K = 10): a channel is left out of the files and the
  likelihood, like a quiet one in world 5, when
  - "offset": |μ| ≥ L;
  - "record": any real sample before the switch has |y| ≥ L. Every published sample before the switch is then
    well inside full scale, and the oracle can apply the same rule to the files: the generator's record before the
    switch contains the oracle's;
  - "noise": 10 σ_m + 2 max|fit − μ| + 1 ≥ m, with σ_m the AR model's marginal sd. An unclipped sample (its
    value below L before the noise) can still be published a little above L, but it reaches full scale only with a
    noise excursion of more than 10 σ_m; the world raises if one ever occurs. So a published sample is either
    exactly ±FS (clipped) or below about 0.94 FS, and the tools' flag at 0.98 FS sees only the clipped ones.
  None of the three reads the signal, the row or any hidden value.

### The oracle

- Samples at ±FS after the switch are gaps in the innovations; the gaps are the same for every row.
- Per row, shift on the lattice and time group, `SeismicTerm` takes lo = the largest thr_k over the clipped samples
  and hi = the smallest over the unclipped ones; a clipped sample whose x_k is 0 or has the wrong sign makes the
  term −∞. With the event error on, the shifts are the lattice of ts + rint(τ_e/dt), and the interval is (lo·e^(−a),
  hi·e^(−a)] at each event-grid point, shared by every channel of the station's model-error group (station and
  band).
- The A integral runs over that interval, for the truncated normal and for each component of the three-component
  mixture (`log_amp_integral_interval`; the log-difference of Φ in erfc form). Nothing else changes: the shape term
  stays off (C3 B), and the sums over τ and the event grid are as before.
- A channel that never clips still bounds A from above (hi). That is counted for every broadband.
- `SeismicTerm.clip_intervals` returns (shifts, lo, hi, bad) per station group, for the checks below.

### Tests (`tests/test_v3_seismic.py`, `tests/test_v3_seis_world.py`, `tests/test_hub_v3.py`)

- The interval integral against quadrature, for the truncated normal and the mixture, including
  intervals deep in either tail.
- The shifted synthesis equal to each row's own synthesis bit for bit.
- The clip rule: thresholds, the published record, both signs.
- The leak test above.
- **Clipped records against a dense brute force** that shares no code with the intervals: per sample, a black-box
  bisection of "does this sample clip at A" in the generator's own record function, then numeric integration of
  the dense Gaussian density over A on the feasible interval. The plan mixes several clips in one record, clips of
  both signs, a station that clips in one band only, channels that could have clipped and did not (one set 0.05 %
  above its peak), the truncated normal, the mixture, and the event error. The −∞ patterns are equal and the finite
  values agree to 2e-6 absolute and 1e-10 relative. Dropping the never-clipped channel's full scale changes the
  truth row's value by more than 10⁻³, so that information is used.
- The truth inside its interval in 200 random draws (more than 1,000 clipped samples and 500 intervals cut by
  never-clipped channels).
- The rule against loud channels (each reason and a channel kept); the oracle refusing records that hold a loud
  channel; clipped samples written at full scale and read back.
- Format 3: the round trip, full scales up to 2³¹ − 1, a non-integer full scale refused, a count past full scale
  refused, formats 1 and 2 still read.
- Full suite: 1,251 passed.

### Why real strong motion is not used

Real strong-motion channels were the first design (option B). The tools stream's noise sample showed they do not
work in V3:
- **Too quiet for whole counts.** At the P band's 5 samples/s, 52 of 57 strong-motion channel-days have an
  innovation sd below 3 counts. World 5 leaves out channels under 3 counts, because rounding to whole counts would
  then make the scoring inexact.
- **Triggered, not continuous.** GSN strong-motion channels are saved in bursts of about 7 minutes around
  triggers: IU's HNZ is continuous on 2 of 117 channel-days, II's ENZ on 0 of 80, US's HNZ on 0 of 32.
- **Too slow where continuous.** The continuous low-rate channels (LNZ, 1 sample/s) cannot time P arrivals, and their
  innovation sd is 0.37–0.47 counts.

**Open question for V3.1 (not a promise):** whether strong motion can come back, for example from networks that
record it continuously at high rate, or with an exact treatment of rounding below 3 counts.

### Disclosures for the release

- **The onset step.** A sample clips when it passes L = FS − m and is published at FS, so a record can jump by up
  to m (6.25 % of full scale) at the first clipped sample, where a real one rises to full scale.
- **Clean flat tops.** Clipped samples are exactly ±FS. Real clipped records ring, glitch and drift. The world has
  no sensor nonlinearity, no mass recentring after a large event, and no feedback limit before the digitizer's.
- **The band's own samples clip.** The W band (1 sample/s) and the P band (5 samples/s) clip on their own samples.
  A real LH or BH channel is decimated from a clipped high-rate stream, so its record of a clip shows filter
  ringing, not a flat top.
- **Clipping at the specified range, slightly early.** Real records often pass the nominal full scale: the tools
  stream measured real loggers' last code 12–35 % above it, and Q330HR loggers pin at 1.12–1.14 × 2²⁵. V3 clips
  at the specified range, so its records clip slightly earlier than real ones would.
- **Assumed full scales: 360 channel-days.** AU.MAW (102), G.DZM (146) and G.TAOE (112) name no datalogger, so
  their full scale is assumed to be a 24-bit logger's 2²³. The Centaurs' 8 × 10⁶ (522 channel-days) comes from
  their nominal gain alone. The share of clipped records that rests on an assumed full scale is counted per run
  (pilot).
- **No low-gain W channels (LN\*) and no strong-motion band.**
- **Loud channels left out**, with the counts per zone (pilot).
- **The tools** (the tools stream's `tools/clip.py`, merged from `v3-start`): a sample at 0.98 FS or more counts
  as clipped; `mwp` leaves out a station with a clipped sample from P − 360 s to the end of its windows, `wphase` a
  channel with one before the end of its W-phase window, and both list them under `not_used`; `pick_p` is
  unchanged. The desk (`v3-desk-4`) passes each channel's full scale to both, refuses a format-3 folder without
  it, and shows it in the station list and the seismograms (session-level test:
  `test_session_passes_the_full_scale_to_mwp_and_wphase_and_leaves_clipped_channels_out`).
- **The world against the tools' rule.** Every clipped sample is exactly ±FS, so the 0.98 rule flags all of them.
  An unclipped sample is at most L plus its noise, below about 0.94 FS: reaching 0.98 FS would need a noise
  excursion of 0.0425 FS, more than 6.8 σ_m, since the loud rule keeps 10 σ_m below m (pilot: measured below).

### The pilot: runs, seeds and pass criteria (fixed 2026-12-27, before any world-6 run)

The rules are phase 5's. A failure under any of them stops the work and goes to the coordinator.

**Episodes and seeds** (new seeds drawn with `v2_generate_season.py seed`, never printed):
- **Kuril–Kamchatka:** a fresh scratch season `v3w6-kk-s1` built from `m2r2`'s sources like `m2r3p`, episodes
  0–499, world 6. No run has seen it.
- **The other four zones:** fresh scratch seasons `v3z-{jt,pc,al,ca}-s2`, 20 episodes each (0–19).
- **Cascadia `v3z-ca-s1` episodes 2 and 6** (the two that did not build in world 5), rebuilt with world 6 to show
  they build; used for no gate.
- **The non-seismic check:** `m2r3p` episodes 1000–1099 rebuilt with world 6, against world 5's build of them.

**Gates (Kuril–Kamchatka, 500 episodes):**
- **G6:** the posterior is each episode's own `SeismicTerm` (no ComCat, no gauges), staged at G6's minutes, pruned
  at 50 nats; design C, both tables (minutes 2–3 pooled; 4–720 pooled), site-term seed 1212, truth = the
  episode's own row. **Pass:** every judged decile of both tables has |gap| ≤ max(0.03, 3 se_c). The rule's null
  on these posteriors (2,000 replicates) is reported beside it.
- **G7:** the same episodes pruned at 150 nats. **Pass:** max |Δp| ≤ 0.01 over every episode, zone, threshold and
  minute; no change in any zone's most probable level; the truth kept under both.
- **G8:** cost of the seismic term per episode (every stage to 720 minutes, prune 50). **Pass:** under 10
  box-hours for a 2,000-episode season on one 64-vCPU box. The joined labelling's cost is projected again.
- **Exactness on real episodes:** at every G6 minute of every pilot episode (all five zones), the truth row's A at
  its true shift and event-grid point lies inside its interval (`clip_check`). **Pass:** 0 outside, 0 "bad". This
  also tests the bit-identical thresholds on the box's CPU.
- **The dense check with clipping** (`v3_seis_join_check.py --skip-tables --dense`, its own thresholds): on the
  two Kuril–Kamchatka episodes with the most clipped channels and on one clipped episode per other zone (Cascadia
  `s1` episode 2 if it clips), minutes 2, 3, 4 and 6, the truth row and one other. **Pass:** equal −∞ patterns,
  and every finite value within 10⁻¹⁰ of the episode's largest |value| (world 5's checks: at most 2.6e-13).
- **Non-seismic files byte-identical:** `v3_season.py compare` of `m2r3p` 1000–1099, world 6 against world 5.
  **Pass:** every event file outside `seismic/`, and every `noise/` and `disc/` file, identical; manifest rows
  differ only in the seismic entry.
- **Visibility and leaks** (as world 5): `check_event` on every pilot episode (format 3, no count past full scale,
  the clipped counts reported), no left-out channel in the files, no seed and no truth row in any published file.

**Reported, not gated:** clipped records per zone and band, and the share that rests on an assumed full scale;
channels left out per zone and reason (and IU.QSPA's); decisiveness; how well the visible hour pins μ (the spread
of the real window's mean over every switch time an agent cannot rule out, against m and against L − |μ|); size
per episode and for five seasons; T13 on the pilot.

**Held for the eps fix** (still not merged): the joined labels, the joined gate's null, and the brute force,
including one Peru–Chile episode where several rows survive several stages and one clipped episode. The limit
stays stated until then: no episode where several rows survive several stages has been compared with brute force.

### The pilot: results (m3-2, 2026-12-27; the criteria above, fixed before)

**Every gate passes.** G6 (both tables), G7, G8, exactness in all five zones, the dense checks, the non-seismic
check and visibility. No criterion was changed. The joined labels, the joined gate's null and the brute force are
still held for the eps fix (`v2-oracle-0.9.2` on `v2-noisefix`, 49d71fe4, not merged).

**A change before the gates: `seis-lik-7` (speed only).**
- **Why.** The first G6 launch, on `seis-lik-6`, ran far slower than world 5: the minute-2 stage took 212–282 s
  against 29 s, and episodes 500–1,000 s. With a full scale on every channel, `_clip_bounds` returned bounds for every
  station group, so every group was evaluated, also where no row puts signal on it (160 groups instead of about 4 at
  minute 2).
- **The change.** `seis-lik-7` (`f38d4cc3`) treats a group whose bounds bound nothing (lo = 0, hi = ∞, no impossible
  sample) as it was before clipping. On one episode the minute-2 stage on 20,000 rows went from 303 s to 68 s.
- **Same values.** The first launch was stopped after 92 Kuril–Kamchatka episodes (and Cascadia `s1` 2 and 6), and
  every gate below ran on `seis-lik-7`. On those 94 episodes (1,598 stages) the two versions keep the same rows at
  every stage, the −∞ patterns are equal, and the largest difference is 7.5e-9 nats (relative 1.3e-13).
- **Kept from the first launch:** the builds, the non-seismic check, visibility, the statistics and the outcomes. None
  of them depends on the term.
- **Tests:** V2's integrated, season and M3 tests (71) and the seismic, world, desk and hub tests (207) pass; the
  full suite at the desk wiring (`a9c13f74`) was 1,265 passed.

**Built.**
- Kuril–Kamchatka `v3w6-kk-s1` 0–499: 500 built, 0 failed.
- `v3z-{jt,pc,al,ca}-s2`: 20 / 20 each.
- Cascadia `s1` episodes 2 and 6, which did not build in world 5: 2 / 2.

**Non-seismic files byte-identical: pass.** `v3_season.py compare` of `m2r3p` 1000–1099, world 6 against world 5:
- 8,657 event files identical, 0 different outside `seismic/`, and 300 seismic files different (3 per episode);
- `noise/` and `disc/` identical in 100 / 100;
- in the manifest rows only `files` (the seismic entries alone), `seismic`, `generator_version` (`v3-season-5` →
  `v3-season-7`) and `oracle` differ. `oracle` differs because the world-6 rebuild has no labels yet (held for the
  eps fix).

**Visibility and leaks: pass** (every pilot episode, all five zones):
- `check_event` passes on every folder; every `stations.json` is format 3, and every band names an integer full
  scale; the npz arrays are the format's.
- No channel the world left out appears in the files.
- No hidden field's name, no seed and no truth row appear in any published file.
- No published sample before the switch is at or past L.

**G6 passes, both tables** (Kuril–Kamchatka, 500 episodes, design C, site-term seed 1212):
- **Minutes 2–3 pooled:** every judged decile is within its bar. The largest gap, also the closest to its bar, is
  −0.076 in decile 0.6–0.7, against a bar of 0.095. World 5: −0.044 against 0.101.
- **Minutes 4–720 pooled:** every decile is within its bar. The largest gap is −0.036 in decile 0.6–0.7, against
  0.079; the closest to its bar is −0.024 in 0.1–0.2, against 0.033. World 5: −0.021 against 0.050.
- The truth was never pruned, at any minute of any episode.
- **The rule's null on these posteriors** (2,000 replicates; it reads the posteriors, never the outcomes): design C
  fails a correct oracle 5.55 % of the time (minutes 2–3: 2.95 %, 4+: 3.15 %); amp10 1.00; conf2 5.6 %; MAP at 2–3
  1.00. World 5: 4.85 %.

**Decisiveness** (more than one row within 50 nats; ESS > 1.05 in brackets): 472 (471) of 500 at 2 minutes,
152 (150) at 3, 1 (1) at 4, and 0 from 5. World 5's 500: 469 / 160 / 6 / 0.

**G7 passes** (the same 500 episodes pruned at 150 nats):
- max |p₅₀ − p₁₅₀| = 0 over 500 episodes × 46 zones × 3 thresholds × 16 minutes;
- 0 level changes in 368,000 zone-minutes;
- the truth kept in all 500 at both pruning levels.
- More than one row within 150 nats at 2 / 3 / 4 minutes: 474 / 156 / 1.

**G8 passes.** The seismic term alone, every stage to 720 minutes, prune 50, on 36 processes on the 64-vCPU box
beside the Aleutians and Cascadia chains (8 processes):
- mean 291 s per episode (median 222, 90 % 563, max 949); building the term 6.5 s; the stages at 2, 3 and 4 minutes
  41, 144 and 98 s on average.
- The 500 episodes took 4,258 s of wall time, so a 2,000-episode season takes about **4.7 box-hours** (limit 10).
- World 5: mean 207 s at 48 processes, stages 29 / 94 / 69 s. **World 6's term costs about 1.4 times world 5's**:
  each channel that never clips still bounds A from above, so every group with signal computes its interval.
- At prune 150 (40 processes): mean 411 s.

**Exactness on real episodes: pass** (`clip_check` at every G6 minute and event-grid point; the truth's A against
its interval):

| | Station-band groups | Clipped groups | Bounded intervals checked | Outside | "Bad" |
|---|---:|---:|---:|---:|---:|
| Kuril–Kamchatka (500) | 80,364 | 1,212 | 900,664 | 0 | 0 |
| Japan Trench (20) | 3,480 | 25 | 38,576 | 0 | 0 |
| Peru–Chile (20) | 1,322 | 18 | 14,750 | 0 | 0 |
| Aleutians (20) | 2,711 | 55 | 30,727 | 0 | 0 |
| Cascadia (20; `s1` 2 and 6) | 2,995; 288 | 93; 21 | 34,450; 3,304 | 0; 0 | 0; 0 |

This also tests the bit-identical thresholds on the box's CPU. The G7 runs (prune 150) also had 0 outside and 0
"bad" in every zone.

**The dense check with clipping: pass** (`v3_seis_join_check.py --skip-tables --dense 2 --dense-rows truth,0`,
minutes 2, 3, 4 and 6; the episode with the most clipped channels per zone, and Kuril–Kamchatka's two):

| Episode | Largest \|value\| | Max abs difference (nats) | Relative | −∞ patterns |
|---|---:|---:|---:|---|
| Kuril–Kamchatka 383 | 4.4e11 | 0.17 | 3.8e-13 | equal (1 of 8) |
| Kuril–Kamchatka 348 | 4.4e11 | 5.26 | 1.2e-11 | equal (0 of 8) |
| Japan Trench 16 | 3.1e11 | 0.0019 | 6.1e-15 | equal (1 of 8) |
| Peru–Chile 10 | 7.8e9 | 8.4e-5 | 1.1e-14 | equal (0 of 8) |
| Aleutians 7 | 2.7e10 | 0.0015 | 5.5e-14 | equal (0 of 8) |
| Cascadia 18 | 6.1e13 | 112 | 1.8e-12 | equal (2 of 8) |
| Cascadia `s1` 2 | 5.4e13 | 12.4 | 2.3e-13 | equal (3 of 8) |

Every relative difference is within the limit of 10⁻¹⁰ (world 5's checks: at most 2.6e-13). The largest, 1.2e-11, is
the truth row at minute 6, 4.4 × 10¹¹ nats above the noise-only value, where the dense Cholesky and the filter sum
differently; rows that compete are never within such errors of each other at those magnitudes.

**The world against the tools' 0.98 rule** (every pilot episode, both bands, the published files):
- Every sample at ±FS is flagged by the rule, and no sample below FS is. Flagged samples: Kuril–Kamchatka W 2,931
  and P 258,753; Japan Trench P 2,526; Peru–Chile P 4,751; Aleutians P 10,960; Cascadia P 18,586; Cascadia `s1` 2
  and 6 P 7,856.
- The largest unclipped |x| is 0.9439 FS (P) and 0.9374 FS (W), and no unclipped sample is above 0.95 FS.
- A few unclipped samples are at or just past L = 0.9375 FS: P 59 in Kuril–Kamchatka's 500 episodes; 1, 0, 3 and 1
  in the zones' 20 (Japan Trench, Peru–Chile, Aleutians, Cascadia). There the noise lifts a sample that was below L
  before it; they stay far below the 0.98 flag.

**Clipping and the assumed full scales** (P band; W in brackets where any):

| | Kuril–Kamchatka (500) | Japan Trench (20) | Peru–Chile (20) | Aleutians (20) | Cascadia (20) |
|---|---|---|---|---|---|
| Episodes with a clipped record | 397 | 13 | 13 | 18 | 18 |
| Clipped channels | 1,202 (W 10) | 25 | 18 | 55 | 93 |
| Clipped samples (drawn records) | 258,753 (W 3,094) | 2,526 | 4,751 | 10,960 | 18,586 |
| On an assumed full scale | 2 channels, 302 samples (W 1, 52) | 0 | 0 | 0 | 0 |

- **The share that rests on an assumed full scale.** In Kuril–Kamchatka, 3 of 1,212 clipped channels (0.25 %) and
  354 of 261,847 clipped samples (0.14 %); none in the zones' 80 episodes. No record clipped on a Centaur's nominal
  full scale. Every other clipped record is on a family full scale.
- **One W record is cut inside a clip.** Its clipped run goes on past the published end (6,840 s after the origin).
  The hidden fields count the drawn record (W 3,094 samples); the files show 2,931. The oracle reads only the
  published samples.

**How well the visible hour pins μ** (every kept modelled channel of the first 100 Kuril–Kamchatka episodes and of
every zone episode):
- The fit window [s − FIT_S, s) is published. An agent knows the switch s only up to the switches consistent with the
  record's shown start.
- Over all of them, the window's mean moves by at most 0.037 m in Kuril–Kamchatka (zones 0.005–0.021 m; median about
  10⁻⁵ m). That is at most 0.53 % of the headroom L − |μ| (zones at most 0.14 %).
- So an agent knows the clip level L − μ·sign x to within 0.0023 FS. Only a sample that close to the level could say
  anything about s.
- Clipped samples come only with signal, after the first P arrival, which says far more about the origin than the
  switch does. So the clip pattern adds nothing hidden that matters.

**Channels left out as loud** (both bands; reasons "record", "noise", "offset"):

| | Kuril–Kamchatka (500) | Japan Trench (20) | Peru–Chile (20) | Aleutians (20) | Cascadia (20) |
|---|---|---|---|---|---|
| Loud channels (per episode) | 574 (1.15) | 16 (0.8) | 18 (0.9) | 16 (0.8) | 25 (1.25) |
| record / noise / offset | 75 / 359 / 140 | 4 / 10 / 2 | 4 / 6 / 8 | 4 / 10 / 2 | 3 / 20 / 2 |
| IU.QSPA | 2 episodes ("record", both bands) | 2 episodes (1 "record", 1 "noise"; both bands) | 0 | 0 | 0 |

- **Kuril–Kamchatka's 574** are 0.42 % of its channels. The estimate from world 5, made before any run, was
  0.37–0.38 % (it left out the fit-deviation term). The most frequent stations are IU.BILL, IU.MIDW, IU.CHTO, NZ.WVZ
  and IU.TIXI.
- **IU.QSPA.** Every time it was left out, the real day was 2018-06-26, whose hour before the switch sits near 98 % of
  full scale.
  - In three episodes a real sample before the switch reached L ("record").
  - In one Japan Trench episode the record before that episode's switch stayed below L, but the noise term
    (10 σ_m + 2 max|fit − μ| + 1) reached m ("noise").
  - On its other days (71 in Kuril–Kamchatka, 16 in Japan Trench, 18 in each other zone) the channel is kept.
  - That is the rule working as intended: it reads only the record before the switch, never the signal or a hidden
    value.

**The other four zones** (20 episodes each; G7, the dense checks and exactness are above):

| | Japan Trench | Peru–Chile | Aleutians | Cascadia |
|---|---|---|---|---|
| More than one row at minutes 2 / 3 / 4 / 5 / 6 | 15 / 1 / 0 / 0 / 0 | 20 / 12 / 10 / 1 / 0 | 20 / 9 / 0 / 0 / 0 | 12 / 0 / 0 / 0 / 0 |
| World 5 (`s1`, other episodes) | 16 / 0 / 0 / 0 / 0 | 20 / 14 / 10 / 4 / 0 | 19 / 6 / 0 / 0 / 0 | 11 / 0 / 0 / 0 / 0 |
| Truth pruned (prune 50) | 0 | 0 | 0 | 0 |
| G6's rule on 20 episodes (a diagnostic only) | passes | passes | passes | passes |
| Seismic-only run, mean s (90 %, max), loaded box | 242 (327, 337) | 579 (1,070, 1,566) | 640 (1,098, 1,181) | 427 (832, 918) |
| World 5 | 83 (120, 124) | 254 (518, 730) | 207 (372, 426) | 197 (363, 397) |
| Seismic files per episode (format 3) | 13.53 MB | 13.22 MB | 13.96 MB | 13.69 MB |

- **The zones' times are from a loaded box.** They ran with about 58 processes, and page-cache re-reads at 90–110
  MB/s. A rerun of 29 of these episodes at about 40 processes was 1.06–1.40 times faster, and bit-identical in every
  row and value. Adjusted by 1.3 (the middle of that range), world 6's seismic-only time is about 1.7–2.4 times world 5's in the zones, against 1.4 in
  Kuril–Kamchatka.
- **Execution details.**
  - The zones' outcomes depend only on the zone's catalogue and physics. The Aleutians' and Cascadia's new outcome
    files are bit-identical to world 5's `s1` ones, so Japan Trench's and Peru–Chile's were copied from `s1`.
  - Japan Trench and Peru–Chile ran beside G7.
  - The Aleutians' G7 ran in two processes (episodes 6–19 in the second), with the same code and arguments.

**Size.** Kuril–Kamchatka: 13.60 MB per episode (`w.npz` 2.73, `p.npz` 10.60, `stations.json` 0.27); the zones
13.22–13.96. Five 2,000-episode seasons: about **136 GB** (format 2's estimate was 134.6 GB).

**Cost: the joined labelling, projected with world 6.** Each label's seismic part (world 5's labels, from their stage
logs) is scaled by world 6's ratio. The rest is as before (oracle 0.8.2; the eps fix's own change comes on top).

| Season | Seismic part of a world-5 label (s) | Ratio world 6 / world 5 | Mean label (s) | Core-hours | Box-hours |
|---|---:|---:|---:|---:|---:|
| Kuril–Kamchatka | 215 | 1.41 | 2,323 | 1,291 | 31.5 |
| Japan Trench | 79 | 2.2 (2.9) | 1,683 | 935 | 22.8 |
| Peru–Chile | 309 | 1.75 (2.3) | 2,276 | 1,264 | 30.9 |
| Aleutians | 217 | 2.4 (3.1) | 2,412 | 1,340 | 32.7 |
| Cascadia | 251 | 1.7 (2.2) | 1,627 | 904 | 22.1 |
| **All five** | | | | **5,734** | **140** |

- In brackets: the ratios as measured on the loaded box. With those the total is 6,013 core-hours and 147 box-hours.
- **The share.** A label's time is still mostly the zone engine (78–91 % in world 5's labels). The seismic part was
  5–17 % and the gauge stations' integrals 3–5 %. So world 6 adds about 9–15 % to the labelling (5,238 core-hours before).
- **Spot cost.** At $0.99–1.59 an hour: $139–223 for the labelling, $152–245 with 10 % for interrupted runs. With the
  gauge-only build ($56.24): $209–301 (upper ratios $216–313). That stays under the $400 cap.

**Box-hours.** This pilot used 4.0 box-hours on m3-2 (17:23–21:25 UTC, both launches) and 0.03 on m3-3: about
22.2 of 60 in total.

### The brute-force runs on world 6: the choice and the pass limit (fixed 2026-12-28, before the runs; provisional on 0.9.2)

On 2026-12-27 the coordinator asked for the two runs held for the eps fix: a Peru–Chile episode where several rows
survive several stages, and a clipped episode. This section was written and pushed before any of them started.

**The code.** `v3-integration` with this section: `v3-start` (699da242) merged with `v2-noisefix`
(`v2-oracle-0.9.2`, 0c988244), plus the row-set option below. 0.9.2 is not accepted yet (its 500-episode pilot is
running), so **these results are provisional: if the oracle changes before it is accepted, they are rerun.**

**Why a set of rows and not the first N.** The check needs the truth among its rows: with the truth missing, a
dropped row can come back (episode 1010, above). This causes two problems with the first N rows:
- **Cost.** The truth rows of the 20 Peru–Chile episodes run from 644 to 19,528. The first N rows hold the truth only
  at N ≥ 645, about a day on one core.
- **Too easy.** With the truth among the first rows, the posterior goes flat and then to the truth alone (1123, 1486,
  1426).

So each run uses a set of 150 rows that holds the truth and its strongest competitors:
- `v3_seis_join_check.py --rows-file` passes the set to the oracle through `integrated.run_episode`'s new `row_set`.
  Only this check uses it; with it left out (every label) the oracle is unchanged.
- Every row keeps its position in the catalogue. So its seismic, magnitude and gauge terms and its zone draws are
  the ones it has in the whole catalogue, and the prior over the set is uniform, as over the catalogue.
- With `row_set` set to the first n rows, the oracle must give the same tables and stages as without it. A joined
  label takes about an hour even on a few rows, so this runs on the box beside the runs (Kuril–Kamchatka 119,
  n = 12), with a 6-row run of the whole script. If either fails, the runs are stopped and rerun after the fix. The
  script's row-set helpers were checked first on synthetic stages: with the first n rows they give the old results.

**The episodes.** They come from the pilot's G6 runs: the seismic term alone over the 20,000 rows, pruned at 50
nats. They are chosen by the rows kept and the clipping, never by a brute-force result.

| Episode | How it was chosen | Stages ending with more than one row kept | Clipping | Truth row |
|---|---|---|---|---|
| **Peru–Chile 9** | The Peru–Chile pilot episode with the most such stages (it is the only one with four) | 4: all 20,000 rows through minute 4, 19,691 after minute 5, 1 after minute 6 | none | 15,664 |
| **Peru–Chile 10** (clipped, by rows kept) | Of the pilot episodes in all six seasons with a clipped channel: the most such stages, then the most clipped channels, then the most clipped samples | 3 | 3 channels, 634 samples | 8,294 |
| **Kuril–Kamchatka 119** (clipped, by clipping) | Of the pilot episodes with at least two such stages: the most clipped channels, then the most clipped samples | 2 | 9 channels, 7,048 samples | 17,015 |

The third episode is added because "the clipped episode" can be read either way. It costs no box time, since the
runs share the box.

**The row sets** (N = 150, made by `select_bf.py`, which is private scratch). In each episode's G6 run, let s be the
last stage that starts with more than one row, and s′ the stage before it. The set is:
- the truth;
- the 99 other rows with the highest seismic log likelihood at the end of s. These are the strongest competitors;
  G6 drops all of them there.
- the 50 rows dropped at the end of s′ with the highest log likelihood there: the rows nearest the 50-nat line when
  they were dropped. If s′ dropped fewer than 50, the next rows at s fill the set.

| Episode | s | s′ | Make-up | sha256 of the rows file |
|---|---|---|---|---|
| Peru–Chile 9 | minute 6 | minute 5 (309 dropped) | 1 + 99 + 50 | `4edbc95807af9c064cd37a556af0b55968e1566a8f6aaab5ecb273f56f933bde` |
| Peru–Chile 10 | minute 5 | minute 4 (none dropped) | 1 + 149 | `143a5cb34bb034f550dd88899610cdf6225961c030d3480ba764d544a88e2e6d` |
| Kuril–Kamchatka 119 | minute 4 | minute 3 (none dropped) | 1 + 149 | `1087b3fd9add83195c70043fa6cb3ba23c18e02433ae8b5bed5e1610711fd2f2` |

**The runs.** The same script as before, on m3-2, one process per episode:
- B, the brute force: no row is ever pruned or screened, and the seismic term of all 150 rows comes from one
  unstaged call.
- A at `--screen-min` 2000 and 100. With N = 150, the second A screens.
- The dense check on 2 rows: the best row at minute 3 under B, and one row from the set at random. Minutes 2, 3, 4
  and 6.

**Pass.** The limit is the one in "The brute-force rerun: the pass limit", unchanged. It applies to every episode
and to both A runs:
1. A never drops the truth's row, and max |W_A − W_B| ≤ 1e-6 over every row of the set and every grid minute.
2. max |p_A − p_B| ≤ 0.01.

The other tables and the dense check are reported, not judged. **If any run fails either part, the work stops and
goes to the coordinator.**

The row log gives the rows A keeps at each stage's end. A set that falls to the truth at once is visible as such.

**What this does not test.** As before, A and B share `StationInt`, so the gauges' eps quadrature is not tested
here. That is the defect the V2-fix stream fixed in 0.9.2; its dense-integral test covers it.

Nor can these runs see the unmodelled rounding to whole counts ("Whole counts: the corrected share" below): A and B
share the seismic likelihood, so an error in that likelihood is the same on both sides.

### Whole counts: the corrected share, and the check of its effect (fixed 2026-12-28, before any p)

**The error.** The records are whole counts (int32); the likelihood treats them as continuous AR noise plus signal.
Rounding adds about 1/12 count² of white noise to every sample. The likelihood whitens each channel with its AR
filter (1, −φ), so the rounding adds (1/12)(1 + Σφ²) to the innovation variance: a share (1/12)(1 + Σφ²)/σ². This
document and `config.py` used to say "under 0.93 % above 3 counts". That figure was wrong: it is (1/12)/3², and it
left out the 1 + Σφ². Found by an audit of the seismic term's fixed limits (2026-12-28).

**The measured share.** From the stored noise model of every modelled channel in the world-6 scratch and pilot
seasons on m3-2 (Kuril–Kamchatka 500, Japan Trench 20, Peru–Chile 20, Aleutians 20, Cascadia 20 + 2, m2r3p 120: 702
episodes, 110,539 channels, W 55,501 and P 55,038):
- Σφ²: median 263, 90 % quantile 1,367, 99 % 3,853, max 140,874. These AR(≤ 32) spectra are very coloured.
- The share: median 0.44 %, 90 % quantile 7.6 %, 99 % 14.8 %, max 26 %. Of the channels, 41.6 % are above 0.93 %,
  17.7 % above 5 % and 0.04 % above 20 %.
- Without the 1 + Σφ² (the old formula), the max would be 0.93 %.

So on many channels the likelihood is not the generator's law: it understates the noise where the AR spectrum is low.
The world-6 pilot's calibration gates passed, but they do not measure this. The check below does.

**The check (option C; the coordinator's design).** Two comparisons, on the same episodes:
1. *The deciding comparison.* On the same integer records: the current likelihood against one whose noise includes
   the rounding. For each channel, the stored AR model's autocovariance with 1/12 added at lag 0, whitened by a long
   AR refit (Levinson–Durbin) of order K = 99. That is the largest order the P band's zero tail allows: 20 s of
   zeros at 0.2 s, so 100 samples ≥ K + 1.
   - Convergence is shown, for every channel of the 20 episodes, by v_K / v_∞ − 1 at K = 32, 64, 99 and 200. Here
     v_∞ = exp(mean over frequency of log S) is the true one-step error of the augmented spectrum S = σ²/|A|² + 1/12
     (Kolmogorov–Szegő). Also reported: the largest relative error of the order-K spectrum against S.
   - If some channel has v_99 / v_∞ − 1 > 1e-3, that is reported with the result, not hidden.
2. *Supporting.* The current likelihood on the records as written (whole counts) against the same records unrounded.
   The episode's seismic records are redrawn in memory as the generator draws them. Before the comparison, rounding
   them is checked to give the written files exactly.

**The episodes** (scratch and pilot seasons only, no final season). The rule is written in `sel.py`; the list below
was fixed before any p was computed.
- *Pool:* every episode with the seismic desk in w6/{kk, jt, pc, al, ca, ca1, m2r3p}, in that season order, then by
  index (702).
- *Random group:* 10 drawn without replacement by `numpy.random.default_rng(20261228).choice` over the pool.
- *High group:* the 10 others with the highest score. The score is the mean, over the episode's modelled channels
  (the channels whose rows carry signal), of the rounding share; ties go by pool order. The pool's score has median
  2.28 % and max 3.37 %.

| group | episodes (season index: score, the episode's largest channel share) |
|---|---|
| random | kk 80 (1.98 %, 13.4 %), kk 85 (2.63 %, 15.7 %), kk 274 (2.37 %, 18.1 %), kk 357 (1.91 %, 11.8 %), kk 425 (1.79 %, 12.4 %), pc 2 (1.99 %, 15.6 %), m2r3p 1014 (2.47 %, 15.3 %), m2r3p 1046 (2.52 %, 15.6 %), m2r3p 1103 (1.81 %, 13.1 %), m2r3p 1116 (2.47 %, 17.1 %) |
| high | jt 8 (3.36 %, 19.5 %), jt 12 (3.14 %, 23.2 %), kk 234 (3.12 %, 20.9 %), jt 10 (2.97 %, 16.3 %), kk 458 (2.95 %, 18.2 %), kk 8 (2.93 %, 17.2 %), kk 125 (2.92 %, 19.8 %), kk 4 (2.91 %, 20.8 %), kk 308 (2.90 %, 19.9 %), kk 84 (2.89 %, 16.5 %) |

**What is compared.** The oracle is repo9 (v3-integration b5469c44: v2-oracle-0.9.2 + world 6). For each episode and
likelihood:
- *The joined p:* the label's `p` table at every minute of its grid. It is run as `label` runs it: the full catalogue,
  pruning at 50 nats, the default screening.
- *The seismic-only p:* G6's definition (`v3_seis_sbc.py`), p = Σ_r w_r Φ(ln(Y_r/θ)/0.38) with θ = 0.3 m on H2 and
  1 m and 3 m on Z. The weights w come from the seismic term alone, staged as `v3_seis_g6_world.py` stages it
  (every row at minute 2, pruning at 50 nats), at its minutes. The outcomes are the season's `outc.npz`.

**The bar** (the coordinator's, fixed now). For each group separately, over all decision times, zones and thresholds,
and for both the joined and the seismic-only p:
- the 99th percentile of |dp| ≤ 0.003, and
- max |dp| ≤ 0.01.

Also reported, not judged:
- the signed mean dp;
- the largest change, between the two likelihoods, in the log-likelihood ratio between the two leading rows (the
  leading rows under the current likelihood, at each seismic-only minute);
- every changed best action: the Bayes level, argmin over l of the label's expected cost, per zone and minute.

**Outcome.** A pass means the approximation is small enough to disclose with the corrected numbers above. A fail
means option A (model the rounding in the likelihood) or B (records not in whole counts), a choice for the
maintainer. Either way the result is reported before anything is implemented in the package.

### Whole counts: the result (2026-12-28): both groups pass, so the rounding is disclosed, not modelled

All 60 runs finished without error on m3-2, from 01:52 to 08:03 UTC: 20 episodes × three likelihoods. The scripts are
private scratch: `meas.py` (sha256 `7455a9eb…`), `ana.py` (`ddac6001…`) and `llr.py` (`a6da2098…`).

Each group has 1,984,440 joined p values (46 zones × 3 thresholds × 1,438 minutes × 10 episodes) and 23,460
seismic-only values (10 episodes × 17 minutes × 46 zones × 3 thresholds). Every value is finite in every run.

**The deciding comparison:** the same integer records, under the rounding-aware likelihood against the current one.

| Group | Joined p: p99 / max \|dp\| / signed mean | Seismic-only p: p99 / max \|dp\| / signed mean | Bar |
|---|---|---|---|
| random | 0 / 3.8e-4 / 7e-10 | 3.2e-6 / 2.6e-4 / −3e-8 | **pass** |
| high | 0 / 6.4e-6 / 7e-11 | 4.0e-7 / 6.6e-6 / 5e-9 | **pass** |

**The supporting comparison:** the records unrounded (redrawn, and checked to round to the files) against rounded,
both under the current likelihood.

| Group | Joined p: p99 / max \|dp\| / signed mean | Seismic-only p: p99 / max \|dp\| / signed mean | Bar |
|---|---|---|---|
| random | 0 / 1.5e-3 / −7e-10 | 9.9e-6 / 6.0e-4 / −2e-7 | pass |
| high | 0 / 4.7e-5 / 5e-10 | 2.4e-6 / 4.6e-5 / 3e-8 | pass |

**Reported, not judged:**
- *Best actions.* No Bayes level changes in any comparison: 0 of 661,480 zone-minutes per group.
- *Leading rows.* Neither variant ever prunes either of the current likelihood's two leading rows.
- *The leading pair's log-likelihood ratio,* the seismic term alone, at G6's minutes. Its largest raw change is large:

  | Comparison | Largest raw change | Where | Current LLR there |
  |---|---|---|---|
  | rounding-aware, random | 8.4e7 nats | PC 2, minute 5 | 7.5e8 |
  | rounding-aware, high | 3.2e8 nats | KK 84, minute 3 | 6.8e10 |
  | unrounded, random | 7.0e3 nats | KK 274, minute 4 | 2.4e9 |
  | unrounded, high | 2.2e4 nats | KK 84, minute 3 | 6.8e10 |

  At those minutes the evidence already separates the pair by 10⁸–10¹⁰ nats, so the change moves no weight. Where
  the pair is within 50 nats of each other, the largest change is small:

  | Comparison | Minutes within 50 nats | Largest change |
  |---|---|---|
  | rounding-aware, random | 15 | 0.012 nats |
  | rounding-aware, high | 12 | 0.002 nats |
  | unrounded, random | 15 | 0.029 nats |
  | unrounded, high | 12 | 0.006 nats |

  At decisive minutes the rounding-aware likelihood changes the pair's ratio by up to 88%, more than the largest
  variance share (26%). The likely reason: the mismatches that separate the rows sit where the noise spectrum is
  lowest, and there the white 1/12 floor dominates.

**What this means.** The likelihood leaves out the whole-count rounding. That changes what the oracle concludes, and
what it does, by far less than the bar, in random episodes and in those with the most rounding. Under the rule
fixed above, the approximation is disclosed with the corrected numbers in the section before this one (and in
`config.py` and `lik.py`), and nothing changes in the package.

Caveats:
- The check ran on oracle 0.9.2 (repo9). The rounding enters only the seismic likelihood, which 0.9.3 does not change.
- The large changes in decisive likelihood ratios mean anyone who reads the seismic term's raw log-likelihoods,
  rather than its weights, should not take them as exact to better than tens of percent.

### Items 18 and 19: the pruning and the screening on the joined oracle (fixed 2026-12-28, before any run)

**Why.** Of the fixed limits in the seismic term and the joined oracle, two can change a label: the pruning
(`PRUNE_NATS` 50, item 18) and the screening (`SCREEN_MIN_ROWS` 2000 and `SCREEN_MARGIN` 30, item 19). The joined
evidence for them is thin: three easy world-5 brute-force episodes, and one run that screened. This check measures
them directly, on full joined labels, after check C and the brute-force runs.

**The runs.** Each episode's joined label, run as `label` runs it (the full catalogue), four ways (`sens.py`, private
scratch):
- (a) the defaults;
- (b) `PRUNE_NATS` 150;
- (c) no screening (`SCREEN_MIN_ROWS` above any stage's rows). If (c) proves too slow, `SCREEN_MARGIN` 90 replaces
  it for every episode, and the results say so.

The oracle is 0.9.3 if the V2-fix stream has delivered it when the runs start; otherwise 0.9.2, and the results say
which.

**The episodes** (`sel18.py`, private scratch). The pool is the 582 world-6 pilot episodes with a G6 run (the
seismic term alone over the 20,000 rows, staged, pruned at 50 nats), in season and index order. From the G6 run
only, using the rows entering each stage and their log likelihood L at the stage's minute:
- n19: over the stages entering with more than 2,000 rows, the rows with L between 80 and 140 nats below the best.
  The screening skips them at `SCREEN_MARGIN` 30 and refines them at 90.
- n18: over every stage, the rows with L between 50 and 150 nats below the best. They are pruned at 50 and kept at
  150. The more such rows, and the longer they last, the more rows survive.

The five episodes with the largest n19 are chosen first (ties: larger n18, then pool order). Then come the five
others with the largest n18 (ties: larger n19, then pool order).

A first version of the rule scored the rows more than 80 nats below the best, and the rows kept. It gave 19,999
and 60,014 to nearly every episode, so it could not choose between them. It was replaced before any run.

In most episodes, every row is either within 50 nats of the best or more than 150 below it: the median of both
counts is 0, and so is the 90th percentile.

| Group | Episode | n19 | n18 | Rows kept after minute 2, 3 |
|---|---|---|---|---|
| screening | kk 222 | 18,941 | 19,959 | 41, 1 |
| screening | kk 229 | 17,640 | 17,643 | 2,357, 1 |
| screening | kk 124 | 1,527 | 2,355 | 20,000, 1,808 |
| screening | kk 168 | 1,114 | 5,722 | 20,000, 2,187 |
| screening | kk 459 | 1,042 | 1,714 | 20,000, 462 |
| pruning | al 3 | 1 | 1,844 | 20,000, 18,156 |
| pruning | al 1 | 0 | 1,174 | 20,000, 18,826 |
| pruning | al 19 | 4 | 1,171 | 20,000, 18,829 |
| pruning | al 4 | 0 | 1,133 | 20,000, 18,867 |
| pruning | al 15 | 4 | 1,064 | 20,000, 18,936 |

G6 is the seismic term alone. In the joined oracle, the gauges and the magnitude stream also move the rows, so the
runs report whether the screening skipped any row in each one.

**The bar** (the coordinator's, fixed now). For each episode, and for (b) and (c) each against (a):
- max |dp| ≤ 1e-3 at every decision time, over every zone and threshold of the label's `p` table;
- the truth's row is among every stage's rows in every run, so no setting ever prunes it.

Also reported: the rows each defaults run screened, the stage counts, the run times, and whether the tables are
identical.

**If any episode fails either part, the work stops and goes to the coordinator.**

### Items 18 and 19: the result (2026-12-28): every episode passes, and every table is identical

**The runs.** All 30 runs used oracle 0.9.3 (`v2-oracle-0.9.3+v3seis-world-6+seis-config-5`, the code at
`cacef1d2`, with the V2-fix stream's `c0e1e9de` merged). The V2-fix stream had delivered 0.9.3 before the runs
started; it is not yet approved for labelling. Variant (c) is no screening: its runs took as long as the defaults'
(within 4%), so `SCREEN_MARGIN` 90 was not used. The runs ran on m3-2 from 08:04 to 10:28 UTC, and every one exited
with code 0. Hashes (first 8 hex): `sel18.py` 502549ed, `selection.json` b10538f7, `sens.py` ca60bbcc, `ana18.py`
377486d3, the verdict 8f57a729.

| Group | Episode | Rows screened: (a), (b), (c) | max \|dp\|: (b), (c) | Run time, s: (a), (b), (c) |
|---|---|---|---|---|
| screening | kk 222 | 18,941, 19,999, 0 | 0, 0 | 760, 900, 786 |
| screening | kk 229 | 19,996, 19,999, 0 | 0, 0 | 1,120, 1,230, 1,138 |
| screening | kk 124 | 17,502, 19,781, 0 | 0, 0 | 1,435, 1,460, 1,451 |
| screening | kk 168 | 18,876, 7,913, 0 | 0, 0 | 820, 906, 823 |
| screening | kk 459 | 19,032, 19,646, 0 | 0, 0 | 2,956, 2,804, 2,885 |
| pruning | al 3 | 18,155, 19,999, 0 | 0, 0 | 1,387, 1,416, 1,380 |
| pruning | al 1 | 18,825, 19,999, 0 | 0, 0 | 1,465, 1,460, 1,443 |
| pruning | al 19 | 18,831, 19,999, 0 | 0, 0 | 1,678, 1,683, 1,669 |
| pruning | al 4 | 18,865, 19,999, 0 | 0, 0 | 2,935, 2,854, 2,900 |
| pruning | al 15 | 18,939, 19,999, 0 | 0, 0 | 1,352, 1,334, 1,349 |

- **Bar, part 1:** max |dp| is 0 in all 20 comparisons, so no decision minute is over 1e-3. More than that: all six
  tables (`p`, the three action tables, `apost` and `b`) are identical, byte for byte, to the defaults'.
- **Bar, part 2:** the truth's row is among every stage's rows in all 30 runs, the defaults' included.
- **Every episode passes.**

**What it means.** On these ten episodes neither setting changes a label. They were chosen to favour the cases
where screening fires and where many rows sit in the band the two settings treat differently. A row 50 nats below
the best has relative weight e^-50, about 2e-22. That is far below the 2.2e-16 resolution of a double next to the
best row's weight, so dropping it cannot move a probability. The runs confirm that the staging handles this
exactly. The risk the bar guards against is different: a row pruned early that would have become the best later.
That never happened here; the brute-force runs test it on the rows themselves.

**Notes.**
- The screening fired in every defaults run (17,502 to 19,996 rows), though G6 found more than 2,000 n19 rows in
  only two of the ten. In the joined oracle the gauges and the magnitude stream also move the rows.
- The screened counts change under (b) because the screening threshold is `prune_nats + SCREEN_MARGIN`
  (`integrated.py`). At 150 nats, more rows are refined and then pruned at the stage's end instead of skipped. In
  kk 168, 2,188 rows survive minute 3 at the defaults and 7,914 at 150; both are down to one row after minute 4.
- Ten episodes test these settings on these episodes only. They do not show that no episode can fail.
- If the oracle that is accepted for labelling changes the staging, pruning or screening code, these runs are
  repeated.

### The brute-force runs on world 6: the result (2026-12-28; provisional on 0.9.2): all three episodes pass

**The runs.** These ran on m3-2 from 00:18 to 16:42 UTC, with the code at `b5469c44`
(`v2-oracle-0.9.2+v3seis-world-6+seis-config-5`), the choice and the limit fixed above, and one process per episode.
Every process exited with code 0. Two checks came first:
- the row-set plumbing (Kuril–Kamchatka 119, `row_set` = the first 12 rows): tables identical (8 of 8), stages
  identical;
- the 6-row run of the whole script: it passes, with tables identical and a weight difference of 0.

Hashes of the results (first 8 hex): Peru–Chile 9 7a966030, Peru–Chile 10 44f31fda, Kuril–Kamchatka 119 1ee1201d,
the 6-row run a22788a7, the plumbing log 6f68ed75.

| Episode | B, s | A at 2000, A at 100, s | Rows A keeps at the end of minutes 2–6 | Rows A at 100 screens | max \|W_A − W_B\| | max \|p_A − p_B\| | Tables identical (of 8) | Truth dropped by A | Result |
|---|---|---|---|---|---|---|---|---|---|
| Peru–Chile 9 | 28,143 | 713, 716 | 150, 150, 150, 102, 1 | 101 (minute 6) | 6e-18 | 0 | 7 (`ess` differs by 2.1e-14) | never | **pass** |
| Peru–Chile 10 (clipped) | 24,726 | 583, 589 | 150, 150, 150, 1, 1 | 149 (minute 5) | 2e-18 | 0 | 6 (`p_se` by 1.1e-16, `ess` by 2.8e-14) | never | **pass** |
| Kuril–Kamchatka 119 (clipped) | 46,442 | 3,605, 3,511 | 150, 150, 1, 1, 1 | 149 (minute 4) | 8.7e-19 | 0 | 7 (`p_se` by 8.9e-17) | never | **pass** |

Both A runs give the same figures in every episode. The tables that differ are the ones the bar does not judge:
`p_se` and `ess`, at rounding level.

**The rows B keeps alive** (rows with weight above 1e-6, and the effective sample size), at minutes 2 to 6:

| Episode | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Peru–Chile 9 | 150 (150) | 90 (83.0) | 81 (79.1) | 73 (55.5) | 1 |
| Peru–Chile 10 | 150 (150) | 150 (140.4) | 149 (127.8) | 1 | 1 |
| Kuril–Kamchatka 119 | 150 (150) | 150 (150.0) | 1 | 1 | 1 |

**The dense check** (reported, not judged). It used two rows per episode: the best row at minute 3 under B, and one
row at random. Minutes 2, 3, 4 and 6:
- **Peru–Chile 9** (the truth, 15,664, and row 9,014): minutes 2 to 4 are exact. At minute 6 the truth's row is off
  by 0.0192 nats on 2.6e7, which is 7e-10 relative; row 9,014 is exact. That is larger than the 1e-13 to 1e-15 of
  world 5's dense checks. At that minute the truth alone holds the weight, so it moves nothing.
- **Peru–Chile 10** (the truth, 8,294, and row 10,412): at most 8.8e-5 nats, on values up to 7.8e9 (1e-14
  relative).
- **Kuril–Kamchatka 119** (rows 7,225 and 9,899): the 150 rows are tied at minute 3, so B's best there is not the
  truth. Both rows' terms are 0 at minutes 2 and 3 (no seismic signal yet) and exact at minute 4. At minute 6 they
  are off by 0.0057 and 0.0098 nats, on 3.5e9 and 2.1e10 (4.7e-13 relative).

The −inf entries match in every episode.

**What it means.**
- In all three episodes, pruning and screening drop only rows that B also gives no weight: the weights agree to
  within 6e-18, and `p` is identical.
- **Peru–Chile 9 is the real test of the pruning.** 73 to 102 rows stay alive through minute 5 and all but one go at
  minute 6, with the screened run screening 101 of them there.
- **Peru–Chile 10** keeps 149 rows alive through minute 4, and all but one go at minute 5.
- **Kuril–Kamchatka 119 is a weak test of the pruning,** in the way the choice above allowed for. Its rows are tied
  through minute 3, because no seismic signal has arrived, and fall to the truth alone at minute 4. Its value is the
  clipped path in a full joined run: 9 clipped channels and 7,048 clipped samples. B's seismic term comes from one
  unstaged call over all 1,438 minutes and A's from the staged calls, so the match also checks the staging of the
  clipped channels' bounds against the single call.

**Limits.**
- **Provisional on 0.9.2.** The V2-fix stream has since delivered 0.9.3 (`bd65660b`, then `c0e1e9de`). By the rule
  above, these runs are rerun if the oracle changes before it is accepted. A rerun costs about 16 to 18 box-hours on
  one box: the three episodes run in parallel, Kuril–Kamchatka 119 takes 16.1 h on 0.9.2, and 0.9.3 runs about 1.13
  times slower.
- As before, A and B share `StationInt` and the seismic likelihood. So these runs cannot see the gauges' eps
  quadrature or the rounding to whole counts; check C and the V2-fix stream's dense-integral test cover those.

## World 7: rupture speeds times 1.13 (decided 2026-12-28; pilot passed 2026-12-29)

**The decision** (the maintainer's, 2026-12-28). Every rupture speed is multiplied by 1.13, and the seismic files
are rebuilt. Rupture lengths, areas, slip and the V2 catalogues do not change. Regional station errors stay out of
V3 (option C, `docs/v3/regional_errors.md`). The prior was fixed before any world-7 result, and nothing is tuned
afterwards to a gate, a model score or a W-phase result.

**The prior** (`data/v3/seismic/kinematic_v3w7.json`, V3 only; world 6 used the kinematic block of
`data/v2/prior/kuril_kamchatka_kinematic.json`, which stays as it was):
- below 15 km: v_r ~ U[1.695, 2.825] km/s, mean 2.26 (Ye, Lay, Kanamori & Rivera 2016, JGR Solid Earth 121, 826–844,
  doi:10.1002/2015JB012426);
- above 15 km: v_shallow ~ U[1.13, 1.695] km/s, not above v_r;
- the rise time and the onset paths are unchanged.

**Paired with world 6, row by row.** The draws come from the same stream, PCG64([seed, index, 2]), as
v = lo + (hi − lo)·u. So each catalogue row's v_r and v_shallow are world 6's times 1.13 (to the 6-decimal
rounding), its rise time is world 6's, and its unit onsets are world 6's divided by 1.13 before they are rounded to
whole seconds. `tests/test_v3_seis_world.py` checks this on twelve prior draws and on `catalogue_timing` itself.
The episodes' noise, latency, station errors and event errors come from the desk's own streams, which do not depend
on the timing. They are the same draw for draw, so only the signal changes, and with it the clipping.

**Versions.**
- `WORLD_VERSION` is `v3seis-world-7` (it is written into the hidden fields).
- `GENERATOR_VERSION_SEIS` is `v3-season-8`.
- `TIMING_VERSION` stays `v3seis-timing-1`: the format is unchanged, and the file records the kinematic file's
  sha256 and block.
- The generator refuses a timing file whose kinematic block is not the world-7 file's (`seismic_step`).
- The oracle's version does not change.

**What depends on the timing.**
- The five timing files, one per catalogue: Kuril–Kamchatka (also the KK pilot and `m2r3p`), Japan Trench,
  Peru–Chile, Aleutians, Cascadia (also `ca1`).
- The seasons' seismic-inputs file and so `season.json`'s input hashes.
- Every season's seismic files and hidden fields (the pilot and the five finals).
- Every joined label and seismic-only posterior on world 6. The seismic term computes the rows' synthetics from
  the timing. Gauge-only labels are unaffected.
- The two audit episodes' desk copies and labels.
- The final build's pin and pre-launch hashes.
- The other 307 files of the final build's inputs do not depend on the timing, and neither do the response
  caches.
- The build pin is world 6's (`b5469c44`) plus the world-7 commit, so everything outside the seismic files matches
  world 6's build.

### World 7: the pilot and the checks (fixed 2026-12-28, before any world-7 run)

The rules are world 6's (above, "The pilot: runs, seeds and pass criteria"). A failure under any of them stops the
work and goes to the coordinator before the final build. The final build starts only after the pilot passes.

**Episodes.** The world-6 pilot seasons are rebuilt with world 7 and their own seeds:
- Kuril–Kamchatka `v3w6-kk-s1` 0–499;
- `v3z-{jt,pc,al,ca}-s2` 0–19;
- `v3z-ca-s1` 2 and 6;
- `m2r3p` 1000–1119.

So every pilot episode is paired with its world-6 build. Nothing is chosen by a world-7 result.

**Gates:** G6, G7, G8, exactness (`clip_check`), the dense check and visibility and leaks, as world 6 had them.

The non-seismic check is widened. Every rebuilt episode is compared with its world-6 build: every file outside
`seismic/` and every `noise/` and `disc/` file must be identical, and manifest rows may differ only in the seismic
entry.

**Check C again: whole counts, the deciding comparison only** (the coordinator's, 2026-12-28). Clipping and signal
strength can change which rows compete, so the world-6 result is not carried over on the noise argument alone.
- *Episodes:* ten, in two groups of five.
  - *Rounding:* the first five of world 6's high group, rebuilt with world 7: jt 8, jt 12, kk 234, jt 10, kk 458.
  - *Clipping:* the five other pilot episodes with the most clipped samples in world 7, read from the built files
    before any p (ties go by pool order).
- *Method and bar:* the method, the oracle and the bar are world 6's. For each group, the 99th percentile of
  |dp| ≤ 0.003 and max |dp| ≤ 0.01, for the joined and the seismic-only p.

**Items 18 and 19 again.** The same rule (`sel18.py` on the world-7 G6 runs, five screening and five pruning
episodes), runs (a), (b), (c), the oracle 0.9.3 and the bar (max |dp| ≤ 1e-3; the truth kept in every stage).

**Reported, not gated:**
- the rupture-duration table on the world-7 timing files (centroid time against Ye et al.'s scaling: the median
  ratio, and the shares above 2×, above 3× and below 0.5×, by catalogue and by episode);
- the moment check;
- clipped records per zone and band;
- channels left out;
- size.

**The final build** (spot, after the pilot passes). The worker count comes from `getconf _NPROCESSORS_ONLN` before
`OMP_NUM_THREADS` is set. Before the build is trusted, its output on `m2r3p` 1100–1104 must equal a one-worker run
byte for byte.

**Carried over:**
- the likelihood's unit tests (toy stores; they run in the suite);
- the C8 decision (option C);
- the rupture areas, lengths and moment, which are unchanged.

**To be redone, not carried over:** the brute-force runs. They belong to the labelling plan and run there on
world 7 with 0.9.3.

### World 7: the timing files and the rupture-duration table (m3-2 and the laptop, 2026-12-29)

**The timing files.** `v3_season.py timing` with `data/v3/seismic/kinematic_v3w7.json`, on the pin (`298493e8`, in
`repo11` on m3-2), one file per catalogue. Each is paired with world 6's file for the same catalogue, row by row:

| Catalogue | Same catalogue (digest and sha256) | Rise times equal | v_r and v_shallow ratio | Largest \|onset₇ − onset₆/1.13\| | Latest onset, world 6 → 7 |
|---|---|---|---|---|---|
| Kuril–Kamchatka | yes | yes | 1.13 (±7e-7) | 0.94 s | 1,174 → 1,039 s |
| Japan Trench | yes | yes | 1.13 (±7e-7) | 0.94 s | 618 → 547 s |
| Peru–Chile | yes | yes | 1.13 (±7e-7) | 0.94 s | 1,128 → 998 s |
| Aleutians | yes | yes | 1.13 (±7e-7) | 0.94 s | 1,472 → 1,303 s |
| Cascadia | yes | yes | 1.13 (±7e-7) | 0.94 s | 934 → 827 s |

Both onsets are rounded to whole seconds, so the bound is 0.5 + 0.5/1.13 = 0.94 s. The box tests (clipping,
bit-for-bit thresholds, the interval integral, the truth always kept, and world 7's pairing tests) pass on the
box: 11 passed. The pin's `data/` matches the box's `repo/data` everywhere except `LICENSE` and
`data/v3/manifest.json`, which no build reads. It also has files the box lacks, none of them a generator input.

**The rupture-duration table** (reported, not gated). Tc is the moment-weighted centroid time of each row's moment
release (unit onsets plus the boxcar rise). The ratio is Tc / (2.58e-6 · M0^(1/3)), from Ye et al. 2016's
scaling. The catalogue columns cover all 20,000 rows of each catalogue. The episode columns cover the 10,000 rows
the five final seasons drew; the draws do not depend on the timing, so world 7's seasons draw the same rows.
World 6 is in brackets.

| | Median ratio | > 2× | > 3× | < 0.5× | Mw ≥ 8.5: median, > 2× |
|---|---|---|---|---|---|
| Catalogues (100,000) | 1.07 (1.20) | 6.3 % (10.4 %) | 0.7 % (1.5 %) | 1.9 % (0.9 %) | 1.18, 10.9 % (16.7 %) |
| Episodes (10,000) | 1.08 (1.20) | 6.7 % (10.7 %) | 0.6 % (1.5 %) | 2.0 % (1.1 %) | 1.20, 10.8 % (15.6 %) |
| Episodes, Kuril–Kamchatka | 1.09 (1.22) | 7.1 % (11.8 %) | 0.7 % | 1.3 % | 1.18, 14.3 % (19.6 %) |
| Episodes, Japan Trench | 1.02 (1.14) | 5.1 % (8.2 %) | 0.2 % | 3.2 % | 1.11, 5.8 % (9.8 %) |
| Episodes, Peru–Chile | 1.07 (1.20) | 5.5 % (9.1 %) | 0.5 % | 1.5 % | 1.21, 7.2 % (11.3 %) |
| Episodes, Aleutians | 1.10 (1.23) | 8.2 % (12.8 %) | 1.0 % | 1.8 % | 1.28, 14.9 % (20.6 %) |
| Episodes, Cascadia | 1.10 (1.24) | 7.4 % (11.6 %) | 0.7 % | 2.2 % | 1.22, 12.2 % (17.2 %) |

- Row by row, world 7's Tc is world 6's times 0.893 (median; 5–95 %: 0.886–0.906). Rise times do not scale, so
  this is a little above 1/1.13 = 0.885.
- The numbers match the what-if computed before the decision (median 1.07; above 2× 6.3 %, at Mw ≥ 8.5 10.9 %;
  above 3× 0.7 %; below 0.5× 2.0 %).
- The slow example looked at in world 6's analysis (5.42 times the scaling, at its band's 99.8th percentile) is at
  4.80 times in world 7; its 5–95 % span goes from 462 to 409 s.
- **The moment check:** the moment from the units' areas and slip gives the catalogue's Mw exactly (largest
  difference 0.0000) in all five catalogues. The magnitudes, moments, areas, lengths, widths, slip, rise times and
  shallow moment shares are equal to world 6's in every row.

### World 7: the pilot results (m3-2, 2026-12-29; the criteria above, fixed before)

**Every gate passes:**
- G6 (both tables) and G7;
- G8;
- exactness in all five zones;
- the dense check;
- the non-seismic check, and visibility and leaks;
- check C (both groups);
- items 18 and 19 (every episode).

No criterion was changed. The runs used the pin's code with world 7 (`repo11` on m3-2: `v2-oracle-0.9.2` + world
7) for the builds, G6, G7, G8, exactness, the dense check and check C. Items 18 and 19 and the audit episodes' labels
used `repo12` (`3d15ded3`: `v2-oracle-0.9.3` + world 7).

**Built.**
- Kuril–Kamchatka `v3w6-kk-s1` 0–499: 500 / 500.
- `v3z-{jt,pc,al,ca}-s2`: 20 / 20 each.
- Cascadia `s1` 2 and 6: 2 / 2.
- `m2r3p` 1000–1119: 120 / 120.

**Non-seismic files byte-identical: pass.** Every rebuilt episode was compared with its world-6 build:

| | Episodes | Event files identical | Different outside `seismic/` | `noise/`, `disc/` identical |
|---|---:|---:|---:|---|
| Kuril–Kamchatka | 500 | 43,801 | 0 | 500, 500 |
| Japan Trench | 20 | 1,729 | 0 | 20, 20 |
| Peru–Chile | 20 | 1,510 | 0 | 20, 20 |
| Aleutians | 20 | 1,782 | 0 | 20, 20 |
| Cascadia; `s1` 2 and 6 | 20; 2 | 1,744; 169 | 0; 0 | all |
| `m2r3p` 1000–1119 | 120 | 10,490 | 0 | 120, 120 |

- Only the seismic files differ, two per event folder in every episode.
- In the manifest rows only `files` (the seismic entries alone), `generator_version` (`v3-season-7` → `v3-season-8`)
  and `seismic` differ.
- One worker against the fast build on `m2r3p` 1100–1104: 460 of 460 files are the same.

**Visibility and leaks: pass** (every pilot episode, all five zones):
- `check_event` passes on every folder;
- every `stations.json` is format 3, and every band names an integer full scale;
- no channel the world left out appears in the files;
- no hidden field's name, no seed and no truth row appears in any published file;
- no published sample before the switch is at or past L.

**G6 passes, both tables** (Kuril–Kamchatka, 500 episodes, design C, site-term seed 1212):
- **Minutes 2–3 pooled:** every judged decile is within its bar. The largest gap, also the closest to its bar, is
  −0.077 in decile 0.6–0.7, against a bar of 0.099. World 6: −0.076 against 0.095.
- **Minutes 4–720 pooled:** every decile is within its bar. The largest gap is −0.036 in decile 0.6–0.7, against
  0.079; the closest to its bar is −0.024 in 0.1–0.2, against 0.033. World 6: the same to three decimals.
- The truth was never pruned, at any minute of any episode.
- **The rule's null on these posteriors** (2,000 replicates; it reads the posteriors, never the outcomes): design C
  fails a correct oracle 4.85 % of the time (minutes 2–3: 2.45 %, 4+: 3.1 %); amp10 1.00; conf2 5.35 %; MAP at 2–3
  1.00. World 6: 5.55 %.

**Decisiveness** (more than one row within 50 nats; ESS > 1.05 in brackets): 468 (468) of 500 at 2 minutes,
150 (149) at 3, 1 (1) at 4, and 0 from 5. World 6: 472 / 152 / 1 / 0.

**G7 passes in every zone** (the same episodes pruned at 150 nats):

| | Episodes | max \|p₅₀ − p₁₅₀\| | Level changes | Zone-minutes | Truth kept (50, 150) |
|---|---:|---:|---:|---:|---|
| Kuril–Kamchatka | 500 | 0 | 0 | 368,000 | 500, 500 |
| Japan Trench | 20 | 0 | 0 | 14,720 | 20, 20 |
| Peru–Chile | 20 | 0 | 0 | 14,720 | 20, 20 |
| Aleutians | 20 | 0 | 0 | 14,720 | 20, 20 |
| Cascadia | 20 | 0 | 0 | 14,720 | 20, 20 |

The zones' 20-episode decile tables are reported, not gated, as in world 6.

**G8 passes.** The seismic term alone, every stage to 720 minutes, prune 50, on 36 processes beside six others
(check C and the audit relabel):
- mean 340 s per episode (median 268, 90 % 653, max 890);
- building the term 8.1 s;
- the stages at 2, 3 and 4 minutes 50, 170 and 112 s on average.
- The 500 episodes took 4,953 s of wall time, so a 2,000-episode season takes about **5.5 box-hours** (limit 10).
  World 6: 291 s and 4.7, so world 7's term costs about 1.17 times world 6's here (world 6 ran beside eight
  other processes, world 7 beside six). The cause was not studied.
- At prune 150: mean 388 s.

**Exactness on real episodes: pass** (`clip_check` at every G6 minute and event-grid point):

| | Station-band groups | Clipped groups | Bounded intervals checked | Outside | "Bad" |
|---|---:|---:|---:|---:|---:|
| Kuril–Kamchatka (500) | 80,364 | 1,212 | 900,813 | 0 | 0 |
| Japan Trench (20) | 3,480 | 24 | 38,584 | 0 | 0 |
| Peru–Chile (20) | 1,322 | 21 | 14,751 | 0 | 0 |
| Aleutians (20) | 2,711 | 54 | 30,732 | 0 | 0 |
| Cascadia (20; `s1` 2 and 6) | 2,995; 288 | 88; 24 | 34,459; 3,309 | 0; 0 | 0; 0 |

The G7 runs (prune 150) also had 0 outside and 0 "bad" in every zone.

**The dense check: pass** (`v3_seis_join_check.py --skip-tables --dense 2 --dense-rows truth,0`, minutes 2, 3, 4
and 6; the episode with the most clipped channels per zone, and Kuril–Kamchatka's two):

| Episode | Largest \|value\| | Max abs difference (nats) | Relative | −∞ patterns |
|---|---:|---:|---:|---|
| Kuril–Kamchatka 232 | 3.0e11 | 16.3 | 5.4e-11 | equal (1 of 8) |
| Kuril–Kamchatka 348 | 5.1e11 | 3.02 | 5.9e-12 | equal (0 of 8) |
| Japan Trench 16 | 3.6e11 | 0.0053 | 1.5e-14 | equal (1 of 8) |
| Peru–Chile 8 | 2.2e9 | 0.004 | 1.8e-12 | equal (0 of 8) |
| Aleutians 11 | 9.4e11 | 0.689 | 7.3e-13 | equal (1 of 8) |
| Cascadia 18 | 5.7e13 | 78.3 | 1.4e-12 | equal (2 of 8) |
| Cascadia `s1` 2 | 5.7e13 | 8.12 | 1.4e-13 | equal (3 of 8) |

Every relative difference is within the limit of 10⁻¹⁰. The truth's row was among the rows in all seven.

**Check C again: pass, both groups** (oracle 0.9.2 with world 7, `repo11`). The 20 runs ran from 01:29 to 05:39
UTC, and every one exited with code 0. The scripts are world 6's with the paths, and for `ana.py` the group names,
changed: `meas.py` `439a2ba3`, `ana.py` `e8ca5e66`, `selC.py` `665829a3`, the selection `0bfc0e80`. Each group has
992,220 joined and 11,730 seismic-only p values.

| Group | Episodes | Joined p: p99 / max \|dp\| / signed mean | Seismic-only p: p99 / max \|dp\| / signed mean | Bar |
|---|---|---|---|---|
| rounding | jt 8, jt 12, kk 234, jt 10, kk 458 | 0 / 6.4e-6 / 3e-11 | 1.6e-7 / 6.5e-6 / 2e-9 | **pass** |
| clipping | kk 119, 387, 200, 348, 259 | 0 / 6.3e-6 / 1e-10 | 5.9e-7 / 6.0e-6 / 7e-9 | **pass** |

- No Bayes level changes: 0 of 330,740 zone-minutes per group. No variant pruned the leading rows. No NaN mismatch.
- The leading pair's largest raw log-likelihood change is 3.3e6 nats (rounding) and 2.0e8 nats (clipping), at minutes
  where the pair is already separated by far more, as in world 6.
- The clipping group was read from the built files before any p: the five other pilot episodes with the most clipped
  samples (`checkC_selection.json`).
- Run times: 1,172–1,961 s (Japan Trench), 1,537–1,582 s (kk 458), 4,548–4,987 s (kk 200, 234, 259, 348) and
  8,212–8,641 s (kk 119, 387; their G6 kept 20,000 rows to minute 3).

**Items 18 and 19 again: every episode passes, and every table is identical.**
- *Oracle and episodes.* Oracle 0.9.3 with world 7 (`v2-oracle-0.9.3+v3seis-world-7+seis-config-5`, `repo12`). The
  episodes came from `sel18.py` on the world-7 G6 runs at 05:00 UTC, before any run. Its rule is world 6's; only the
  path changed. The pool was 582.
- *The runs.* All 30 runs ran from 05:00 to 06:33 UTC, and every one exited with code 0.
- *Hashes* (first 8 hex): `sel18.py` 1dca485a, `selection.json` 09650cf6, `sens.py` ca60bbcc, `ana18.py` 377486d3,
  the verdict 51d4c996.

| Group | Episode | Rows screened: (a), (b), (c) | max \|dp\|: (b), (c) | Run time, s: (a), (b), (c) |
|---|---|---|---|---|
| screening | kk 222 | 18,562, 19,999, 0 | 0, 0 | 845, 977, 822 |
| screening | kk 168 | 18,883, 7,758, 0 | 0, 0 | 876, 994, 865 |
| screening | kk 459 | 19,026, 19,638, 0 | 0, 0 | 3,068, 2,878, 2,972 |
| screening | kk 52 | 19,043, 18,201, 0 | 0, 0 | 952, 959, 933 |
| screening | kk 228 | 19,696, 19,385, 0 | 0, 0 | 3,290, 3,152, 3,212 |
| pruning | al 3 | 18,058, 19,999, 0 | 0, 0 | 1,466, 1,532, 1,437 |
| pruning | al 1 | 18,613, 19,999, 0 | 0, 0 | 1,558, 1,540, 1,542 |
| pruning | al 19 | 18,738, 19,999, 0 | 0, 0 | 1,792, 1,744, 1,776 |
| pruning | al 4 | 18,766, 19,999, 0 | 0, 0 | 3,121, 2,932, 2,963 |
| pruning | al 15 | 18,869, 19,999, 0 | 0, 0 | 1,434, 1,434, 1,453 |

- **Bar, part 1:** max |dp| is 0 in all 20 comparisons. All six tables (`p`, the three action tables, `apost` and
  `b`) are identical, byte for byte, to the defaults'.
- **Bar, part 2:** the truth's row is among every stage's rows in all 30 runs.
- Three of the five screening episodes differ from world 6's (kk 52 and kk 228 instead of kk 229 and kk 124): the
  rule reads the world-7 G6 runs. The pruning episodes are the same five.

**Reported, not gated.**
- *The rupture-duration table and the moment check:* the section before this one.
- *Clipped records* (built files; P band unless stated): Kuril–Kamchatka 1,202 channels and 256,062 samples, and W
  10 channels and 3,325 samples (401 of 500 episodes have clipping); Japan Trench 24 and 2,410; Peru–Chile 21 and
  4,818; Aleutians 54 and 10,785; Cascadia 88 and 18,281; Cascadia `s1` 24 and 7,770; `m2r3p` 294 and 51,245, and W 2
  and 591. World 6 clipped the same 1,212 Kuril–Kamchatka groups.
- *Channels left out:* Kuril–Kamchatka 5,576 of 135,670; Japan Trench 256.
- *Size:* the 500 Kuril–Kamchatka episodes take 8.88 GB, 6.80 GB of it seismic (13.6 MB per episode). The zones' 20
  take 0.34–0.36 GB each.

**What went wrong on the way (no result affected).**
- *Out of memory, 04:29 UTC.* I started six Japan Trench check C jobs while phase D was running. Phase D had 20 G6
  workers and five dense checks, and the Japan Trench and Peru–Chile caches held 28 GB in `/dev/shm`. Only 14 GB was
  free. The kernel's OOM killer took one Peru–Chile G6 worker, and systemd stopped the whole phase-D unit.
  - What was lost: phase D had just begun (Japan Trench G6 4 of 20, Peru–Chile 0, the dense checks partly done).
  - Phase D was rerun with fewer processes and the dense checks apart. G6 resumes from the episodes already
    written, and the results do not depend on the process count. Check C's Japan Trench jobs restarted later.
  - The Kuril–Kamchatka check C runs were not touched.
- *The dense check ran once, beside Peru–Chile G6.* The rerun of phase D would have repeated it with the same
  commands, so it was stopped at that step.
- *Items 18 and 19 ran beside the end of G7 and check C,* up to 20 at a time. A guard would have killed the
  youngest run if free memory fell below 4 GiB. It never fired.

**Cost.** m3-2 ran from 00:36 to 06:36 UTC (6.0 box-hours, $17.13), and m3-3 cost $0.20 for the disk check. Every
result in `/dev/shm` was uploaded and verified (size and MD5) before the box was stopped.

**The W-phase packs.** The 200 W-phase packs were made on m3-2 during the last items 18 and 19 runs, from world-7
episodes: `m2r3p` 1000–1118 without 1108, and Kuril–Kamchatka 0–81.

### World 7: the final build (spot, 2026-12-29; world 6's checks, fixed before)

**The byte-equality check: pass.** It ran on one spot box (c7i.16xlarge, 06:37–06:45 UTC, `job.sh xcheck m2r3p -
auto`, the pin `298493e8`).
- `m2r3p` 1100–1104, rebuilt with world 7 on 39 processes, equals m3-2's one-worker build: 460 of 460 files are
  byte-identical.
- The worker count came from `getconf _NPROCESSORS_ONLN`, so world 6's one-worker mistake (`nproc` after
  `OMP_NUM_THREADS=1`) did not recur.
- The Kuril–Kamchatka response cache equals m3-2's (611 files). The seismic inputs (308 files) and the V2 inputs (10)
  match their sha256.

**The five seasons: every check passes** (`check_final.py`, P1–P8 as for world 6, from the bucket only).
- *The build.* Five spot boxes (c7i.16xlarge, one per season, 39 processes each) added the seismic desk to `m2r3`,
  `m3jt2`, `m3ca2`, `m3al2` and `m3pc2`. Each built from the season's V2 gen tars into `v2rebuild/seasons/<S>/seis7/`;
  nothing under `seis6/` was touched.
- *Time.* The seismic step took 6–9 minutes per season, and each box ran 22–25 minutes in all.
- *Present and uploaded:* 2,000 of 2,000 tars in every season, each with its sha256, and 0 uploads that met a
  different stored object.
- *Format, visibility, clipping and errors:* 2,000 episodes pass the event check in format 3 in every season. Left-out
  channels, hidden names, seeds and truth values in published files: 0. The clipped-sample counts equal the hub
  check's, and the tools' 0.98 rule flags no sample below full scale. The seismic step returned 0, with no
  traceback.
- *Only seismic files added:* in every season, every other file is unchanged. Rows changed only in
  `generator_version` (`v2-season-11` → `v3-season-8`) and their seismic entries; timing files only gained
  `seismic_s`.
- *Size:* 10,000 episodes, 139.1 GB of tars, of which 136.2 GB is event seismic files. That matches world 6's estimate
  of about 136 GB.

Reported, not judged (clipped P-band channels and samples; episodes with clipping):

| Season | P channels clipped | P samples clipped | W channels clipped | Episodes with clipping |
|---|---:|---:|---:|---:|
| `m2r3` | 5,203 | 1,204,107 | 31 | 1,631 |
| `m3jt2` | 3,082 | 657,370 | 43 | 1,411 |
| `m3ca2` | 7,730 | 1,723,182 | 41 | 1,537 |
| `m3al2` | 5,976 | 1,526,015 | 25 | 1,645 |
| `m3pc2` | 1,645 | 520,338 | 15 | 1,114 |

**Cost of the world-7 rebuild and checks:**

| Item | Cost |
|---|---:|
| m3-2 (6.0 box-hours) | $17.13 |
| m3-3 | $0.20 |
| The byte-equality box | $0.21 |
| The five build boxes | $2.27 |
| **Total** | **$19.81** |

The approved limit was $45.

**Not done here:** the joined labels of the final seasons and the brute-force runs (each needs its own approval), and
publishing.

**The seis7 tars' check members after the DART rebuild.** Each final episode's tar holds `check/<index>.json`, which
lists the sha256 of the episode's non-seismic event files as built, the DART files among them. The DART files are
rebuilt with `dartsim-4` before any joined label, so those entries name the `dartsim-3` files. Nothing in the
labelling path reads the check member (only this build's own checks did); the DART files are checked against the
rebuild's `files.json` instead. The seismic members are unchanged: the seismic draw has its own random streams, and
`dartsim-4` changes only when DART samples are released.

### World 7: the brute-force runs (fixed 2026-12-30, before any run or selection)

The joined labelling of all 10,000 tasks was approved on 2026-12-30 in two steps; the first (episodes 500–1499 of
each final season) comes with the accuracy gate and these runs. This section was written and pushed before the
episodes were chosen and before any run.

**The code.** `v3-integration` at 644528d0 or later with no change under `src/` or `scripts/` (labels
`v2-oracle-0.9.3+v3seis-world-7+seis-config-5`), the same `v3_seis_join_check.py` and the same options as world 6's
runs above, `--rows-file` included.

**The data.** The final seasons as built (seis7) with the DART files rebuilt by `dartsim-4` (the rebuild's overlays,
every DART file checked against its `files.json`; the seis7 manifest rows kept, with only their DART entries
replaced). No run reads a `dartsim-3` DART file.

**The episodes.** World 6's rule, unchanged, on G6 runs (the seismic term alone over the catalogue's rows, pruned at
50 nats; it reads no DART file) of episodes 500–519 of each of the five final seasons (100 episodes):
- **Peru–Chile:** the episode of `m3pc2` with the most stages that end with more than one row kept (a tie at the
  top: the lower index);
- **clipped, by rows kept:** of the 100, among those with a clipped channel, the most such stages, then the most
  clipped channels, then the most clipped samples;
- **clipped, by clipping:** among those with a clipped channel and at least two such stages, the most clipped
  channels, then the most clipped samples, then the most such stages.
If one episode is chosen twice, the next in the second ordering replaces it. If no episode of the 100 has a clipped
channel, or none of the Peru–Chile 20 has a stage that ends with more than one row, the next 20 episodes of each
season (520–539) are added, and so on. The choice is made from the G6 runs and the clip counts only, never from a
brute-force result, and the episodes are recorded by season and index with the sha256 of each row set.

**The row sets.** As world 6's: N = 150 = the truth, the 99 other rows with the highest seismic log likelihood at
the end of the last stage that starts with more than one row (s), and the 50 rows dropped at the end of the stage
before it (s′) with the highest log likelihood there (fill from s if s′ dropped fewer).

**The runs**, one process per episode on one c7a.16xlarge spot box: B (no row pruned or screened, the seismic term of
all 150 rows from one unstaged call), A at `--screen-min` 2000 and at 100, and the dense check on 2 rows (the best row
at minute 3 under B and one row at random; minutes 2, 3, 4 and 6). First the two plumbing checks as before: the row
set equal to the first 12 rows against the catalogue's first 12 (tables and stages identical), and a 6-row run of
the whole script.

**Pass**, for every episode and both A runs (the limit in "The brute-force rerun: the pass limit", unchanged):
1. A never drops the truth's row, and max |W_A − W_B| ≤ 1e-6 over every row of the set and every grid minute.
2. max |p_A − p_B| ≤ 0.01.

The other tables and the dense check are reported, not judged. **A failure of either part stops the work and goes to
the coordinator; the labelling's second step waits for it.**

**Money and time.** World 6's B runs took 7–13 h. The box is one-time spot at most $1.60/h with a maximum life; the
whole check stops at $25. If the box is taken back during B, it is relaunched once; after that, the coordinator
decides. The cost counts in the labelling job's $740.

### World 7: the brute-force choice (2026-12-30, recorded before any run)

The box `tsunamisim-v3-seis-spot-18` (c7a.16xlarge, one-time spot, us-west-2b, launched 18:03Z) runs the job
`v2rebuild/inputs/spot/bf7/job.sh` (sha256 `8a2d4748…`) with `select7.py` (`f2ad07dc…`) and world 6's `ident.py`
(`7c23bd89…`). Its code is `code_644528d0.tgz` (git archive of 644528d0's `src` and `scripts`, sha256
`9c7b3594…`). Its data is `data_298493e8.tgz`, whose `data/` tree is the same as 644528d0's. The commits on
`v3-integration` after 644528d0 (0d93dbb3, ffc9a356, d8d1b00a) change only `tsunamisim_core/dart.py` and
`tsunamisim_v2/dartsim.py`, which write DART files and are never called on the oracle's path. Its inputs are those of
the seis7 build, each file checked against `inputs.sha256`. It rebuilt the five zones' response caches, and each
cache file equals m3-2's. It uses the five final seasons as built (gen parts checked against `gen.json`, then the
seis7 tars of 500–519 and seis7's `season.json`). The inputs hash to every season's `season.json`, and every row of
500–519 has its seismic entry and no oracle entry. To fit the disk, the box's own copy keeps only the event folders of
episodes 500–599. Nothing of the chosen episodes was touched.

**The G6 runs** (`v3_seis_g6_world.py`, pruned at 50 nats, desk `v3seis-world-7+seis-config-5`) cover episodes
500–519 of `m2r3`, `m3jt2`, `m3ca2`, `m3al2` and `m3pc2`: 100 episodes, the truth kept at every stage in all 100.
The seismic term reads only the seismic records. The event loader also parses the episode's DART files, which are
the built (dartsim-3) ones at this point, but nothing in G6 uses them. Stages ending with more than one row kept:
none in 16 episodes, one in 56, two in 17, three in 8, four in 3. Episodes with a clipped channel: 76. No episode was
chosen twice, so the second ordering replaced none, and 520–539 were not needed.

| Episode | How it was chosen | Such stages | Clipping | Truth row | Row set (s / s′; from s, from s′, fill) | sha256 of the rows file |
|---|---|---|---|---|---|---|
| **`m3pc2` 500** (Peru–Chile) | The most such stages among the 20 Peru–Chile episodes: 500, 513 and 514 tie at four; the lower index | 4 | none | 55 | minute 6 / 5; 99, 40, 10 | `69a890b3c4e0e5e68e9f62e5edab1884dfebf609f24fab5db7d65ea8325fafed` |
| **`m3pc2` 514** (clipped, by rows kept) | Of the 76 with a clipped channel: the most such stages (only 514 has four) | 4 | 1 channel, 167 samples | 13,538 | minute 6 / 5; 99, 50, 0 | `9b2ee0aa03ff0ed82ffc0a2951d8e438450c813c9e757d1791cead746aae570a` |
| **`m2r3` 519** (clipped, by clipping) | Of the 20 with a clipped channel and at least two such stages: the most clipped channels | 2 | 7 channels, 1,588 samples | 12,469 | minute 4 / 3; 99, 0, 50 | `0cefa31cc9c3a4d279416d24114a294e2ce4017b03b4100165ce3cd300ee9c71` |

In `m2r3` 519 every row alive at minute 3 is still alive at minute 4: s′ dropped none, so the rule fills the set
with the next 50 rows at s. In each case the truth row equals the manifest's. `selection.json` has sha256
`573c23e7…`. The rows files and the G6 runs are in `v2rebuild/bf7/sel/`. The choice was checked again on the laptop
from the uploaded G6 runs: the same three episodes and the same sha256s.

**Before the runs.** The job waits for `v2rebuild/bf7/go.json`, written after this section is pushed. That file names
this selection's sha256 and the merge script (`v2rebuild/inputs/spot/bf7/merge.sh`). The job also waits for `m3pc2`'s
and `m2r3`'s dart4 `files.json`. For each chosen episode the merge script joins the row as the labelling joins it,
with a61ffa6f's `rowmerge.py` (sha256 `4ec49603…`), in the labelling's order:

1. the built row from the gen parts;
2. the dart4 overlay without its rows, and its row set apart;
3. the seis7 tar again;
4. seis7's `season.json`.

`rowmerge.py` checks the three rows against each other and `files.json`, and checks every file of the joined row on
disk, DART files included. Any failure stops the job. Then the three runs start, with the two plumbing checks
(`ident.py`, 12 rows, and the 6-row run) on `m2r3` 519 beside them, as on world 6.

### World 7: the brute-force runs, the result (2026-12-31 to 2027-01-01): all three episodes pass

**The runs.** The code at `644528d0` (`v2-oracle-0.9.3+v3seis-world-7+seis-config-5`), the data `298493e8`, the
seasons and seis7 tars of 500–519, the selection (`573c23e7…`) and the merge script that `go.json` names, with one
process per episode and the options fixed above. The runs did not go as planned, and four boxes were used:
1. **`spot-18`** (c7a.16xlarge, one-time spot, us-west-2b, from 18:03 UTC on 2026-12-30) ran the two plumbing checks
   and started the three episodes. AWS took it back (no spot capacity) at 23:49 UTC, before any episode ended.
2. **`spot-19`**, the one relaunch the plan allows (us-west-2a, 23:59 UTC), was taken back after about 25 minutes
   (00:24 UTC on 2026-12-31), before any result. That was the second reclaim, so the coordinator decided.
3. **`od-1`.** The maintainer approved one on-demand c7a.16xlarge and raised the check's limit from $25 to $50. The box
   (us-west-2a, from 02:02 UTC) ran all three episodes, with a maximum life of 730 minutes so that the total could
   not pass $50. Peru–Chile 500 and 514 finished. Kuril–Kamchatka 519's B was still running after 40,062 s when the
   timer stopped the box at 14:12 UTC. No extension was approved before then, so 519 has no result from this box.
4. **`k519-1`.** The maintainer approved Kuril–Kamchatka 519 alone on one on-demand r7a.2xlarge (8 vCPUs, 64 GiB, the
   same AMD EPYC 9R14 processor) for at most 36 h, and raised the limit to $75. The box (us-west-2a) started at
   19:03 UTC on 2026-12-31 with the same code, data, seasons, selection, merge script and run command. Only `m2r3` is
   set up on it. 519's B took 40,849 s, and the job ended at 08:05 UTC on 2027-01-01. The box was terminated at 08:10
   UTC, once its results had been checked in the bucket.

Each episode runs as one single-threaded process (BLAS on one thread). The pass limit judges each episode by its own
A and B, so running 519 on a box of its own changes nothing in the limit. It is still a departure from "one
c7a.16xlarge spot box" above, and it is recorded here. The merge gives the same report on every box: 519's merge log
(85 files checked against their recorded sha256, no failure) has the same sha256, `59d20072…`, on spot-18, od-1 and
k519-1.

**The plumbing checks** (spot-18, on `m2r3` 519):
- the row set equal to the first 12 rows against the catalogue's first 12: tables identical (8 of 8), stages
  identical;
- the 6-row run of the whole script: both A runs (screening at 2000 and at 3) pass, with a weight difference of
  4.2e-17, `p` identical, 7 tables of 8 identical (`ess` differs by 8.9e-16) and the truth kept. Its dense check
  agrees to 8.3e-15.

**The seismic term** of the 150 rows over 1,438 minutes in one call took 1,216.8 s for Peru–Chile 500, 1,193.8 s for
514 and 2,973.0 s for Kuril–Kamchatka 519 on od-1 (spot-18: 1,214.0 s, 1,202.3 s and 2,995.3 s). On k519-1, 519's
took 2,914.9 s.

| Episode | B, s | A at 2000, A at 100, s | Rows A keeps at the end of minutes 2–6 | Rows A at 100 screens | max \|W_A − W_B\| | max \|p_A − p_B\| | Tables identical (of 8) | Truth dropped by A | Result |
|---|---|---|---|---|---|---|---|---|---|
| Peru–Chile 500 | 18,913 | 424, 423 | 150, 150, 150, 110, 1 | 109 (minute 5) | 1.7e-18 | 0 | 8 | never | **pass** |
| Peru–Chile 514 (clipped) | 33,430 | 1,312, 1,309 | 150, 150, 150, 100, 1 | none | 8.7e-18 | 0 | 6 (`p_se` differs by 3.9e-16, `ess` by 2.8e-14) | never | **pass** |
| Kuril–Kamchatka 519 (clipped; k519-1) | 40,849 | 1,260, 1,259 | 150, 150, 1, 1, 1 | 149 (minute 4) | 5.2e-18 | 0 | 7 (`ess` differs by 4.3e-14) | never | **pass** |

Both A runs give the same figures in all three episodes. The tables that differ are ones the limit does not judge,
at rounding level.

**The rows B keeps alive** (rows with weight above 1e-6, and the effective sample size), at minutes 2 to 6:

| Episode | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Peru–Chile 500 | 150 (150) | 112 (110.0) | 110 (110.0) | 110 (110.0) | 1 |
| Peru–Chile 514 | 150 (150) | 100 (99.6) | 100 (99.4) | 95 (81.7) | 1 |
| Kuril–Kamchatka 519 | 150 (150) | 144 (106.0) | 1 | 1 | 1 |

**The dense check** (reported, not judged) used two rows per episode: the best row at minute 3 under B, then one row at
random. At minutes 2, 3, 4 and 6:
- **Peru–Chile 500** (rows 8,179 and 8,663): at most 4.8e-6 nats, 2.9e-12 relative;
- **Peru–Chile 514** (rows 10,269 and 9,714): at most 0.0054 nats, 3.1e-11 relative;
- **Kuril–Kamchatka 519** (rows 2,806 and 10,697): at most 0.025 nats, 2.0e-12 relative.

The −inf entries match in all three.

**Verdict.** All three episodes pass the pre-registered limit in both A runs, so the brute-force check on world 7
passes. Nothing was rerun or adjusted after a result was seen.

**What it means.**
- In all three episodes, pruning drops only rows that B also gives no weight. The weights agree to within 1e-17, and
  `p` is identical.
- **Two of the three episodes exercised the screening step: Peru–Chile 500 and Kuril–Kamchatka 519.** A stage's rows
  are screened only when more than `--screen-min` rows are left (`integrated.py`: `U.size > SCREEN_MIN_ROWS`). In 500,
  110 rows were left at minute 5, and the run at 100 screened 109 of them. In 519, 150 rows reached minute 4, and the
  run at 100 screened 149 of them, leaving the one row the run at 2000 also keeps. In 514, exactly 100 were left, so
  the run at 100 screened none and repeated the run at 2000. On world 6, all three episodes screened.
- **Peru–Chile 514** keeps 95 to 100 rows alive through minute 5, and all but one go at minute 6.
- **Kuril–Kamchatka 519** keeps all 150 rows alive at minute 2 and 144 at minute 3 (effective sample size 106); from
  minute 4 one row is left. Its B was the longest of the three (40,849 s).

**Money.** The two spot boxes cost about $8.3 together, od-1 $40.57 (12.18 h at $3.33/h with its disk) and k519-1
$8.61 (13.12 h at $0.66/h with its disk), so $57.48 in all, under the $75 limit. The cost counts in the labelling
job's $740.

**Hashes** (first 8 hex): od-1's Peru–Chile 500 result `5a1e3e2c` (log `28e570db`), Peru–Chile 514 result
`2d0a7082` (log `f8a32158`); spot-18's plumbing log `fc8c8cfe` and 6-row run `a8c2ac6f`. Each od-1 file matched the
box's own sha256 through its progress archive, whose sha256 matched the bucket's record. k519-1's Kuril–Kamchatka 519
result `75680b58` (log `9c62acef`, merge log `59d20072`): each file matched the box's own sha256 through the final
archive (`782898b1`), and the archive and the result's own upload matched the bucket's record.

**Limits.** As on world 6, A and B share `StationInt` and the seismic likelihood. So these runs cannot see the gauges'
eps quadrature or the rounding to whole counts; check C and the V2-fix stream's dense-integral test cover those.

### The full gate on all 2,000 episodes per season (written 2027-01-01, before any of its numbers is seen)

**Why.** All 10,000 joined labels are done: step 1 labelled episodes 500–1499 of each final season, step 2 labelled
0–499 and 1500–1999, with the same label code (`d8d1b00a`). The label checks over all 10,000 are 0 in every season
(`lchk.json`, sha256 `22510e2e…`). The task selection drops tasks by their idle regret, so the calibration check on
all labelled tasks has to run before any is dropped ("The order at release" in [`model-runs.md`](model-runs.md)).

**The joined gate itself stays as it was.** It ran on episodes 500–1499 (1,000 per season) and passed on 2026-12-31:
every season's part and the pooled part on both tables, and G1 and G3 in every season. This section changes nothing
in it.

**What runs.** Everything runs on one on-demand box, with the code the joined gate ran: the label checkout `d8d1b00a`
(`code_d8d1b00a.tgz`, sha256 `0134d79c…`) and the data `298493e8`. Each season's directory is built the way the
label boxes built it:
- the built season, from its `gen` parts;
- the `dart4` overlays, files only;
- the `seis7` tars, with their `season.json`;
- all 2,000 labels from `jlab1/`, each checked the way the gate checked its 1,000 (three members, the index seen
  once, the oracle file's sha256 as the row gives it, the label commit).

Then, per season, in this order:
1. `merge` (all 2,000 rows).
2. `sbc --tables joined --start 0 --max-n 2000 --name full`.
3. `play --start 0 --stop 2000`.
4. `report` over the 2,000 rows.
5. `report` again on the new episodes only, and once more on 500–1499 only. For each, the other episodes' manifest
   rows and play rows are moved aside, as the gate moved its other rows aside.

Pooled, with the seasons in the gate's order (`m3jt2`, `m3ca2`, `m3al2`, `m2r3`, `m3pc2`):
- `sbc-pool --name full --any-sample`. The tool labels the result `NOT THE GATE SAMPLE`, which is correct.
- The new episodes, and 500–1499, are pooled from the full run's per-episode decile sums (`full_bins.npz`), taken by
  index. They go through the same `pool_tables` with the same bootstrap (2,000 resamples, seed 0) and the same
  season order.

**The limits are the joined gate's, unchanged:**
- **G2** (`v2-sbc-3`) on both tables (minutes 2–3; minutes 4–720): (b) in each season, every judged decile within
  max(0.03, 4 se); (a) pooled, every judged decile within max(0.03, 3 se). V2's ±0.03 rule is reported only.
- **G1:** ρ(R3) ≥ 0.25 in each season.
- **G3:** late p − hit at 0.3 m and 1,439 min, over the gauge zones, below +0.25 in each season.

**How it is read:**
1. **Episodes 500–1499 stay the pre-registered gate, and its verdict stands.** The new run must reproduce the gate
   on these episodes exactly:
   - the per-episode decile sums equal the gate's `joined_bins.npz`;
   - the play rows equal the gate's `rows.tar`;
   - the 500–1499 report equals the gate's `report.json`;
   - the pooled tables equal the gate's.

   A difference means the run is not the gate's code or data. The work then stops there, and nothing after it is
   read.
2. **All 2,000 episodes, per season and pooled, is the agreed accuracy check on all labelled tasks, before any is
   dropped.** It passes when G2 (a) and (b) pass on both tables and G1 and G3 pass in every season.
3. **The new episodes (0–499 and 1500–1999; 1,000 per season, 5,000 pooled) are read the same way and reported
   apart.** They are independent of the gate's verdict.
4. **Any failure in reading 2 or 3, or any difference in reading 1, stops the work before the selection** and goes
   to the coordinator. Nothing is rerun or changed.

**What to expect from a correct oracle.** Reading 3 has the gate's size (1,000 per season). At that size a correct
oracle fails 0.3–1.5 % of the time ("The joined gate's false-failure rate" above; 6.1 % at ρ = 1). Reading 2
(2,000 per season) was not simulated. The two readings overlap (3 is half of 2), so they are not independent tests.

**Compute.** One on-demand c7a.8xlarge (named under `tsunamisim-v2-rebuild-spot`), at most $15 for the full gate,
the selection and the counts together, within the labelling job's $740. Its outputs go to `v2rebuild/fgate/`:
counts and tables only, with no seed and no episode id.

#### The result (2027-01-01): all three readings pass

The box ran from 12:27:50 to 13:18:34 UTC: the builds took 15 minutes and the gate about 7 minutes per season. Every
season had 2,000 rows, its `dart4` overlays and 2,000 `seis7` tars, and all 2,000 labels passed the checks (0 bad).
The summaries are `fpool.json` (sha256 `1009e64d…`) and `fgate_res.tar.gz` (`a6409ffa…`) under `v2rebuild/fgate/res/`.

**Reading 1: the gate is reproduced exactly** in all five seasons:
- the per-episode decile sums of 500–1499 equal `joined_bins.npz`, in every array;
- all 1,000 play rows equal the gate's (0 differ, 0 missing);
- the 500–1499 report is byte-for-byte the gate's `report.json`;
- the pooled tables of 500–1499 equal the gate's pool, pooled and per-season parts, on both tables.

**Reading 2: all 2,000 per season passes.** G2 (b) has no failing decile in any season on either table. G2 (a)
passes on both tables. The largest pooled gap is +0.008 (se 0.006) in the 0.5–0.6 decile on minutes 2–3, and
−0.006 (se 0.005) in the 0.4–0.5 decile on minutes 4–720. Both are about a quarter of the allowed band.

**Reading 3: the new episodes (0–499 and 1500–1999) pass** on their own. G2 (b) has no failing decile. G2 (a)'s
largest gaps are −0.012 (se 0.008) on minutes 2–3 and −0.015 (se 0.007) on minutes 4–720, both in the 0.7–0.8 decile.
The second is half the allowed band.

| Season | Reading | G1 ρ(R3) (se) | G3 late p − hit (se) | Threat / advisory / null |
|---|---|---|---|---|
| `m3jt2` | all 2,000 | 0.815 (0.013) | −0.013 (0.014) | 829 / 752 / 419 |
| | new 1,000 | 0.799 (0.020) | −0.018 (0.020) | 410 / 380 / 210 |
| | 500–1499 | 0.829 (0.017) | −0.007 (0.019) | 419 / 372 / 209 |
| `m3ca2` | all 2,000 | 0.853 (0.034) | −0.010 (0.007) | 274 / 401 / 1,325 |
| | new 1,000 | 0.843 (0.054) | −0.006 (0.010) | 133 / 203 / 664 |
| | 500–1499 | 0.865 (0.039) | −0.015 (0.011) | 141 / 198 / 661 |
| `m3al2` | all 2,000 | 0.874 (0.016) | +0.003 (0.010) | 426 / 599 / 975 |
| | new 1,000 | 0.858 (0.022) | −0.011 (0.014) | 220 / 301 / 479 |
| | 500–1499 | 0.903 (0.019) | +0.017 (0.015) | 206 / 298 / 496 |
| `m2r3` | all 2,000 | 0.814 (0.018) | −0.002 (0.014) | 933 / 629 / 438 |
| | new 1,000 | 0.785 (0.026) | +0.013 (0.019) | 466 / 311 / 223 |
| | 500–1499 | 0.860 (0.017) | −0.017 (0.020) | 467 / 318 / 215 |
| `m3pc2` | all 2,000 | 0.654 (0.021) | +0.001 (0.014) | 1,024 / 613 / 363 |
| | new 1,000 | 0.661 (0.023) | +0.002 (0.020) | 536 / 275 / 189 |
| | 500–1499 | 0.647 (0.036) | −0.001 (0.020) | 488 / 338 / 174 |

The limits are G1 ≥ 0.25 and G3 < +0.25. The 500–1499 rows are the joined gate's own numbers. The strata are V1's
strata of the truth, from the reference rows.

## Option A: unmodelled stations served as no data (desk `v3-desk-5`; approved 2026-12-28)

**What.** The stores reach from about 5 to 90 degrees. A station nearer to every unit or farther from every unit
has no row with signal, so its records are noise only. The hidden fields mark such a channel `modelled: false`.
Before option A, the desk served these channels like any other. Now:
- **The desk** (`open_desk` → `dark_channels(fields)` → `SeismicDesk(dark=...)`) serves each one exactly as a band
  with no record (`served_station`):
  - the band leaves the station's entry;
  - `latency_s` becomes the remaining bands' smallest stream delay, and goes when no band remains (as
    `world.write_files` writes it for a station without that channel);
  - there is no trace.
  So `list_seismic_stations` shows `{"data": false}`, `get_seismogram`, `pick_p` and `mwp` refuse with "no
  W/P-band data from <station>", and `wphase` skips the station. Every station is still listed. Fields without a
  channel list are refused.
- **The W-phase run times** keep the key tag `v3-desk-4` (`WPHASE_KEY_TAG`), so they are unchanged on every
  episode.
- **The publish step** (`hub_seismic.strip_channels`, called by `hub_seasons.stage_public` through
  `Season.public_seismic`) writes the same view into the published folder. Both the dataset shards and the Space
  read the stripped copy. The season's own files and the oracle are untouched: `read_channels` reads modelled
  channels only.

**Tests** (`tests/test_v3_seis_desk.py`, `tests/test_v3_seis_world.py`, `tests/test_hub_v3.py`):
- A dark channel reads exactly like an outage. Every tool's output and refusal is the same at four times, for every
  station (fully dark, partly dark, a real outage, an unknown id), and so is every record W-phase receives. Both
  were run with ObsPy as well, so that `predicted_arrivals` and `mwp` run in full.
- No dark sample (a marker value) reaches any output or W-phase record; without `dark`, the marker shows.
- Modelled channels' outputs are the same with or without the dark ones.
- `open_desk` reads the channel list and refuses fields without one. The session key is `v3-desk-4`'s HMAC.
- The strip is byte-identical to `world.write_files` of the episode drawn without the unmodelled channels, and a
  strip with nothing dark copies the files byte for byte.
- The oracle's channels are the same from the stripped files as from the season's.
- The shards and the Space hold no dark channel, and unpacking gives the stripped files.

**A defect found and fixed (2026-12-29): the desk refused the published folder.** As first built, `SeismicDesk`
checked each dark channel against the folder's `stations.json` and refused one whose band was not listed. The
strip removes exactly those bands, so `open_desk` on a published (stripped) folder with the episode's hidden fields
failed ("dark channel AU.S00 p: not a listed station's band"). The released path never reached the desk in the
tests: they opened only the season's own folder, or a folder of outages with no dark list.
- *The rule now.* A dark band that the folder's station no longer lists counts as already stripped and is
  accepted. A dark channel whose data the folder still holds is hidden, as before. A dark channel of a station the
  folder does not list, or whose band is not `w` or `p` (or is not a string), is refused.
- *No version change.* Every input the desk accepted before gives the same output, so the desk stays `v3-desk-5`.
  Only inputs it used to refuse now open.
- *New tests:*
  - `test_a_dark_band_the_folder_no_longer_lists_counts_as_already_stripped`: the outage folder opened with the
    dark list serves what the full folder serves with it. That covers every tool at four times and every W-phase
    record, plus a dark band on a station with no channel.
  - `test_the_desk_serves_the_same_from_the_published_folder`, end to end through the publish step. On each
    stand-in episode the desk is opened with the hidden fields on three folders: the season's own, the strip's
    output, and the dataset's copy packed into shards and unpacked. All three must give identical station lists,
    trace sets, outputs and refusals of every tool at five times on every station, and every W-phase input record
    (samples compared by their bytes, so gaps count).
  - The refusals of an unlisted station and of malformed names.
  - The stand-in's band entries now carry a response, so W-phase receives records in the test.

**The prompt** (p7-v3s1, unchanged) still holds. The desk lists "a fixed set of stations around the Pacific and
beyond", all 144. Modelled stations per final season, at most: Kuril-Kamchatka 85, Japan Trench 92, Peru-Chile 35,
Aleutians 71, Cascadia 79. Among them, outside the Pacific (roughly): 21, 21, 9, 17 and 15.

**Counts per final season** (long-period band, mean over episodes [range]; the short-period band is much the same):

| Zone | Live | Modelled | No data, nearer than 5° | No data, beyond 90° |
|---|---|---|---|---|
| Kuril-Kamchatka | 136.2 | 80.8 [75–85] | 2.9 [1–3] | 52.5 [47–56] |
| Japan Trench | 136.2 | 87.8 [79–92] | 2.9 [1–3] | 45.4 [39–49] |
| Peru-Chile | 136.1 | 32.9 [28–35] | 7.6 [5–9] | 95.5 [85–100] |
| Aleutians | 136.3 | 67.8 [59–71] | 6.6 [2–7] | 61.8 [56–66] |
| Cascadia | 136.2 | 74.9 [65–78] | 3.0 [2–3] | 58.3 [51–62] |

**The zone hint.** Which stations are dark depends on where the source is, so the list tells the zone before any
wave arrives. The first P sample from a modelled station is released within 180 s of the origin in this share of
episodes (400 per zone):

| Zone | Within 180 s | Within 210 s | Latest |
|---|---|---|---|
| Cascadia | 100 % | 100 % | 166 s |
| Japan Trench | 98 % | 100 % | 257 s |
| Kuril-Kamchatka | 76 % | 98 % | 270 s |
| Aleutians | 63 % | 92 % | 277 s |
| Peru-Chile | 35 % | 49 % | 360 s |

The head start is therefore at most 3 minutes (Peru-Chile's latest, 360 s, against 180 s), and it gives the zone
only. These counts depend on geometry, not timing, so world 7 leaves them unchanged.

## Open problems

1. **Real noise in the gates.** G5 waits for the tools stream's S4 noise windows. The cost runs used simulated noise
   (an AR(2) "microseism" plus white, sd 1e-6 m), which is far quieter than real in the W band: its 1–10 mHz rms
   is 1.1e-7 m against a median 4.9e-6 m on Z (10–90 %: 0.9e-6 to 5.2e-5 m) and 7.7e-5 to 8.1e-5 m on N and E in
   the hour before the 22 calibration events (4,291 stations). Under L1 (A) the generator continues the real hour
   with its fitted AR model, so labelling runs will have real noise levels; the decisiveness runs with real noise
   below show what that changes. The AR model is fitted by Burg's method since phase 3: Yule–Walker did not
   continue real hours, so phase 2's runs with real noise had the wrong noise after the origin.
2. **The P band** is built from the P-window store v1 and calibrated (phase 4, amendment 3); its law misses the
   held-out check on two of four, in the conservative direction (C10). Above 0.2 Hz its store does not match real
   records, which the generator's world does not know (C11). The store's onset carries QSSP's ringing a fraction of
   a second before its model's P, which an agent's picker sees (the precursor section); with the 10 s lead the
   window also admits its earlier pre-P content (C9).
3. **The W store's signal before P and its late drift.** Store v1.1 carries a ramp before its model's first P,
   0.46–0.74 of the P minute's rms in the 30 s before P at 5–10° (the decisiveness section), and energy after
   3,600 s up to 8 times the early part at 5° (`seismic.md`). Both are in the responses that the generator and the
   oracle share, so they are realism problems only. `pstore.md` found the same kind of ramp in QSSP's stock setting and removed it with a
   tighter one for the P store; four W test stores built with that setting keep it (phase 3), so its cause is
   something else and untested. The 10 s lead (C2 C) and cutting the horizon at 3,600 s for the nearest stations
   work around them.
4. **The desk stays decisive** after the calibration and with the event error, more so with the P band: one row
   by 3 minutes in 52 of 62 episodes and by 4 in all; in G6's 500 episodes drawn over the catalogue, one row by 2
   minutes in 48, by 3 in 390 and by 4 in all 500 (C7 B accepted it; the public text says so). Minute 3 still
   carries real uncertainty in about one episode in five. C8 (regional errors, V3.1) is the next lever.
5. **The amplitude law's tails.** The truncated normal does not fit the real tails; the scale mixture does (C1 B,
   built). Near stations (5–30°) in the 2-hour window are not determined by these 22 events (aftershocks, probably
   clipping).
6. **Above 10 mHz** the 1-D store does not reproduce real records (correlation 0.05–0.6, shifts at their range's
   edge). C4 is built as a causal low-pass of the synthetic only, which delays the synthetic W band by about 42 s
   against the noise, the P band and the real world, with nothing in the record or its metadata to say so (C6).
7. **The shape term explains a quarter to a third** of the real shape misfit with four delays; the rest is
   frequency-dependent phase and amplitude error spread over the band, which a short filter of this form does not
   represent (C3).
8. **Integration.** The hook in `integrated.run_episode` is one line, but that file belongs to the V2-fix stream;
   it goes in at the switch-over. The V3 catalogue must carry the rupture onsets per (row, unit) and the rise per
   row (L8). The fine early stages (L5) are V2's `STAGES_MIN` for every term. The combined SBC waits for the V2
   fix, and its rule for C12.
9. **The noise model across machines.** The generator and the oracle each fit the AR model from the same samples
   (float64 Burg recursion). To rule out last-bit differences between machines, the generator should store each channel's
   fitted model (order, coefficients, sd, mean) in the episode's hidden data and the oracle should read it.
10. **The latency model** (tools stream) must release each channel in time order and must not depend on the truth.
    Real SeedLink backfills gaps late; that needs L2 (B).
11. **Disk.** The responses take 35–46 GB per zone; all five zones do not fit the box's free disk at once.
    Episodes should be grouped by zone, building a zone's responses on the box and deleting them after.
12. **G6's rule cannot pass a correct oracle on this desk** (C12). With the oracle on one row (the truth) from 4
    minutes in every episode, the SBC at 5–720 minutes tests the site term's own sampling, not the seismic
    posterior: the truth row's p alone gives the same table, and an oracle right by construction fails V2's rule
    on 500 episodes about four times in five. G6 failed it on one decile (+0.0318). The posterior is spread only
    at 2–3 minutes, where G6 reports but does not gate. The combined gate with the gauges inherits this if its
    oracle also holds the truth row alone from 4 minutes.
13. **The rise time** is V2's discrete boxcar (`lag_weights`), 0.001–5 % rms from Pyrocko's `BoxcarSTF`. The
    generator and the oracle share it, so it is exact; it is a realism note only.
14. **Correlated station errors.** Neighbouring stations of one event share much of their error (phase 3: log A
    rank correlation 0.76 at 0–2°, 0.36 at 5–10°), which the station laws and the generator leave out (C8).
15. **Memory per process.** Each bench process holds about 2.2 GB of its own, half of it the two noise pools read
    whole from compressed npz; the season pipeline should memory-map its noise windows (or read only the channels it
    needs) so that more processes fit beside the zone's responses in the page cache (G8 section).
16. **Full scale** (2026-12-27). World 5 kept amplitudes no real instrument records (1.75 % of Kuril–Kamchatka's
    P records pass the real full scales), and two of 20 Cascadia scratch episodes passed int32 and did not build.
    World 6 clips every broadband at its real digitizer's full scale, exactly ("World 6" above); its pilot passed
    every gate on 2026-12-27, and Cascadia `s1` episodes 2 and 6 now build. Real strong motion is not used (noise under 3 counts,
    triggered recording); whether it can come back is an open question for V3.1. The disclosures are listed in
    "World 6".

## Decisions for the maintainer

**Taken on 2026-12-24** (`PLAN.md`): L1–L8 as recommended, except L4 (B), one model error per station and band, and
L6 (B), geocentric latitudes, both now built; L9: calibrate the model error on real earthquakes first, then measure
the decisiveness again (the three sections above). **Taken on 2026-12-25:** C1 B, C2 C, C3 B, C4 B, C5 B (phase 3).
**Taken on 2026-12-25 (phase 4):** C6 C (as
recommended), C7 B (by the maintainer: accept the decisive desk, keep the event error on for realism, and state it
in the docs), C8 to V3.1. **Open (phase 4):** C9–C12 below. The record of C6–C8, C1–C5 and L1–L9 as they were put
follows them.

### Phase 4 decisions (open)

**C9. The window's lead: physically impossible early signal in both bands.** With C2 C's 10 s lead the window
admits what each store holds before its own model's first P: the W store's ramp (with or without C6 C's low-pass,
which is not its source) and the P store's ringing and early energy (`pstore.md`). Measured on 62 truths (the
precursor section): the oracle's first information comes about 9 s before the event's first arrival in both bands;
an agent sees the W band's precursor above 3 times the noise in 4.4 % of station records (3.4 % more than 1 s
early), and the P band's onset rises above 3 times the noise a median 0.36 s before the arrival (more than 1 s
early in 5.1 %). (A) Keep the 10 s lead (built; every phase-4 run).
(B) A 2 s lead with a 2 s taper, both bands: the oracle's first information about 1 s (W) and 1.7 s (P) before the
arrival; an agent sees the W band's precursor in 0.02 % of records and the P band's onset more than 1 s early
in 0.55 %. τ_max still fits (the first P at 5° is at 70.5 s). Cost: the W responses rebuilt per zone (2.5 min
on 32 processes), the decisiveness and G6/G7 rerun (about 5 box-hours: G6 and G7 measured 2.1 each at 28
processes), the store tests' window constants. (C) No
lead, cut at the store's first P: nothing before it by construction, but a step wherever the trace is not at rest
there (the ringing, the ramp), and it cuts the store's own early onsets (thrusts at 18–29 km, 0.5–2.65 s early;
regional onsets from 18–80 km up to 7 s ahead of the ray), which `pstore.md` has not explained. **Recommend B**:
it removes nearly all of the early information at small cost and keeps each store's onset shape; what remains in
the P band is the store's emergent onset within about a second of the arrival, well inside the station timing
error (σ_τ 2.4 s) and the event error (4.1 s). The decisiveness is not expected to move (the early seconds carry
a few nats against thousands after the arrival), but B is a change to the window, so G6 and G7 would be rerun on
it.

**C10. The P band's law fails its held-out check on two of four.** Amplitude inside the central 90 %: 0.952 against
0.90 ± 0.05; timing inside the central 50 %: 0.709 against 0.50 ± 0.122 (the other two pass). Both misses say the
law is wider than the 10 held-out events need. (A) Keep `lik.P_BAND_ERROR` as fitted on the 12 fitting events
(built; every phase-4 run used it), the miss disclosed: a wider law makes the generator's P records less
informative, so the measured decisiveness is if anything less than with a law that passed. (B) Refit on all 22
events: the law narrows, the desk gets more decisive, and the protocol's split is left without a test. (C) Leave
the P band out of V3 (the W band alone: at 3 minutes 20 of 62 episodes uncertain instead of 8). **Recommend A**: the
miss is small and in the conservative direction, and the P band is the band the agents pick arrivals from.

**C11. The P band above 0.2 Hz.** The P store's waveforms do not match real records above about 0.2 Hz (correlation
0.22–0.26, σ_τ 9–10 s with cycle skips, against 0.45–0.86 and 2.7–2.8 s below), but in the generator's world they
match the oracle's exactly, so the oracle reads detail no real analyst can use; the W band was low-passed at 10 mHz
for the same reason (C6 C). Measured on the same 62 truths (an experiment, `--plowpass-zp 0.2`, with the main band's
law):

| | one row left at 2 / 3 / 4 min | uncertain at 3 min | minute 3: EVPI sum, regret sum |
|---|---|---|---|
| W band alone | 6 / 35 / 21 | 21 | 181 de, 40.2 de |
| W + P low-passed at 0.2 Hz (zero phase) | 5 / 42 / 15 | 15 | 92.8 de, 21.7 de |
| **W + P to 1 Hz (V3 as built)** | 7 / 45 / 10 | 10 | 83.9 de, 13.3 de |

(the truth kept in all 62 in each; "uncertain" counts episodes with more than one row alive.) (A) Keep the P band
to 1 Hz (built). (B) Low-pass the P band's synthetic at 0.2 Hz with zero phase, as C6 C does for the W band
(`GFStore.lowpass_hz` on the P store; exact): about half of the P band's gain in rows settled at 3 minutes goes,
but little of its gain in what the score sees (EVPI 93 against 84 de, against 181 for the W band alone). It
needs the P law refitted on 10–200 mHz (an amendment committed before the misfits are recomputed from the stored
records; no new downloads), the P responses rebuilt per zone (minutes), and the agent text changed ("to about
0.2 Hz"). Its cost falls on the agents: real P onsets are sharp at 1 Hz and real pickers use that; a 0.2 Hz
synthetic onset rises over seconds under broadband real noise, so the agents' picks would be less precise than
real ones. **Recommend A**: minute 3 still carries real uncertainty with the P band to 1 Hz, and B buys the oracle's
realism with the agents' (their onsets); a better fix, a random waveform error above 0.2 Hz that the oracle
integrates out, is not a V3 task.

**C12. G6 failed, and its rule cannot pass a correct oracle on this desk.** G6 as fixed before the run failed V2's
rule on one decile (0.4–0.5: +0.0318 against 0.03; 1.2 episode-cluster se). From 4 minutes the oracle holds the
truth row alone in every episode, so the check minutes test only the site term's sampling: the truth row's p alone
gives the same table, and a correct oracle fails that rule on 500 episodes in 78 % of draws (the G6 results
section). The truth row was never pruned, G7 passed, and at 2–3 minutes, where the seismic posterior is spread, no
gap is beyond 1.4 cluster se. The combined gate with the gauges inherits the problem if its oracle also settles by
4 minutes. (A) Accept the seismic desk on this evidence, G6 recorded as failed by its rule with the analysis
beside it; no rerun. (B) Fix the rule now, before anything else runs: every judged decile within max(0.03,
3 × the decile's episode-cluster se) at the check minutes, and the same rule gated at 2 and 3 minutes, where the
seismic posterior is tested (a correct oracle fails it 3.5 % of the time on 500 episodes; amplitudes 10 % too high
fail it every time); rerun the seismic-only G6 on fresh truth and site-term seeds (500 episodes: about 2 box-hours,
about an hour on two boxes). (C) Fix the rule as in B and make the combined gate, after V2's noise rebuild, the
SBC of record; no seismic-only rerun. **Recommend C**: it gates V3 on a rule fixed before its run and with the
power to fail a wrong oracle, at no extra box time; B if the seismic desk must be gated on its own before the
gauges are ready. Either way G6's failure stays in the record.

### Phase 3 decisions (taken 2026-12-25: C6 C, C7 B, C8 to V3.1; as they were put)

**C6. The form of C4's low-pass.** C4 B as written (fit the noise model on the low-passed hour) is unsound (the
AR continuation jumps by orders of magnitude above 10 mHz); built instead is a causal low-pass of the synthetic
only, which delays the W band by 42–47 s at 1–5 mHz with nothing in the record or its metadata to say so (a W-phase
inversion reads it as a late centroid). (A) No low-pass (C4 A): the store's band above 10 mHz, which does not match
real records, stays in the synthetic. (B) The causal low-pass of the synthetic (built), its delay disclosed to the
agents. (C) A zero-phase low-pass of the synthetic (the 4-pole Butterworth forward and back), applied to the store's node
traces before the window, which cuts the filter's precursor at t_P − 10 s: exact, no delay; measured (phase 3, as
an experiment in the bench): decisiveness as with no low-pass (one row at 2 / 3 / 4 minutes in 6 / 35 / 21
episodes against 6 / 36 / 20; the causal form 1 / 20 / 27 / 14), the oracle as cheap (67.0 s per episode). Moving
it from the bench into `store.GFStore` (a node-trace filter before the window, its version in `describe`) and a
test: about an hour. (D) B or C plus an all-pole presentation filter on the whole channel so that it looks
low-passed (noise model fitted by Burg on the raw hour, the released channel's AR polynomial A·D): exact, the
information unchanged, about half a day more; the W-phase tool then needs the filter as a response stage.
**Recommend C**: it removes the band the store gets wrong without the delay, and it costs the oracle nothing in
time or decisiveness. A if the maintainer would rather not filter the synthetic at all (the oracle's
decisiveness does not depend on that band); B only with its delay disclosed, which would mislead any agent that inverts the W phase
for a centroid time.

**C7. Accept the decisive desk, and whether C5 B's event error goes on.** The check: profiling a shared
amplitude and shift over the grid, with every row scored, leaves one row in exactly the same episodes as without
it at every minute (48 of 62 at 4 minutes, all at 5), and for any prior over the grid the second row is at least
285 nats behind at 5 minutes; the rows that compete differ from the truth in place or slip pattern, and no row in
the catalogue is the truth rescaled. The staged oracle with the event error moves 3 episodes from minute 3 to 4 and
costs 2.5 times the oracle. Under the rule it was taken with (build it only if the check shows that it can move
the decisiveness) it would not have been built; it was, because the check needed the same exact enumeration over
the grid, and it is tested and off by default (`event=None`). From 4 minutes the rows left do not change the warnings
(4.7 de of expected cost over 62 episodes, regret on the truth 0.24 de), and what the score turns on afterwards is
the site terms, which no seismic desk can learn (81.6 de, half of what knowing nothing about the source costs).
(A) Accept the decisive desk; the event error off: under catalogue truth the oracle is the Bayes-optimal agent
among 20,000 known scenarios, and the task card says it is decisive from about 4 minutes. (B) Accept it; the event
error on: the generator's world then has the error that real events share (measured, and removed before the
station laws were fitted, so without it the generator's records match the store better than real ones do);
decisiveness and score as in (A); a season's W band 4.9 box-hours against 2.6 (stage ends to 20 minutes, causal
low-pass; measured on a loaded box). (C) Do not accept it yet: the regional term (C8 B) is the one form of shared
error the 22 events support that could plausibly change it; or release less (later, fewer or farther stations),
which phase 1's levers did not move by more than a minute. **Recommend B** (realism for 2.3 box-hours a season,
the oracle stays exact); A is as good for the score. C8 B as a V3.1 step if the maintainer wants a less decisive
desk.

**C8. Correlated station errors.** The calibration records show that stations of one event share much of their
error with their neighbours (log A rank correlation 0.76, 0.62 and 0.36 at 0–2°, 2–5° and 5–10° in the window the
laws were fitted in; τ 0.61, 0.48, 0.29), which the station laws and the generator leave out: the generator's
world is more informative than the real one. (A) Leave it (disclose). (B) A regional term: stations grouped into
fixed regions per zone, each region sharing an amplitude factor and a time shift on a grid, sized from these
pairs; exact (the event error's machinery per region instead of per event), its cost per station that of the event
error; about a day to build and measure, its effect on decisiveness unknown. With the event error on as well,
each region's grid is summed inside each event grid point, so the cost per station grows with the product of the
two grids, unless the regional term takes the event error's place. (C) A smooth field over azimuth and
distance per event: closer to the data, but a grid over its coefficients is too large to enumerate exactly.
**Recommend B as a V3.1 step** if the desk should be less decisive; it is the one form of shared error the data
support that could plausibly change it.

### Calibration decisions (taken 2026-12-25: C1 B, C2 C, C3 B, C4 B, C5 B; as they were put)

**C1. The amplitude law.** (A) One truncated normal N(1, σ_A²), A > 0, with σ_A = 0.19 (window all, matched to the
central 50 %; built, and used in every run above): it passes the held-out check in the window the oracle scores,
narrowly at 90 % (0.814, se 0.043); fitted the same way beyond 30° it fails there (0.788 at 90 %), and in the W
window it fails too (0.833, se 0.024); it has no tails. (B) A scale mixture of three truncated normals centred at 1 (window all: weights 0.665, 0.335, 0.0006;
σ 0.12, 0.83, 506): passes the held-out check at 50 % and 90 % overall (0.489, 0.930) and beyond 30° (0.483, 0.886);
exact, its integral the weighted sum of three closed forms (the integrals are 2 % of the oracle today); the
generator draws a component, then A. Not built: the draw, the integral and the brute-force tests, about half a day.
(C) Log-normal: no closed form (quadrature, exact only to its tolerance), and it fails the held-out check (0.937,
0.975 by maximum likelihood). **Recommend B.**

**C2. The timing law and the pre-P lead.** Real σ_τ = 8.9 s (window all; 4.4, 8.9 and 10.4 s at 5–30°, 30–60° and
60–90°); 25 % of the stations' shifts lie beyond ±10 s and 1.5 % beyond ±27 s. τ_max is bounded by the lead (the
signal must be zero for τ_max after the origin; the first P at 5° is at 70.5 s). (A) Lead 60 s, τ_max 10 s (built):
truncates a quarter of the real shifts, and the oracle reads the store's signal before P, some 20 times the real
records' level at 5–10°. (B) Lead 30 s, τ_max 27 s (measured): oracle 1.8 times (A)'s; keeps less of the pre-P
signal. (C) Lead 10 s with a 5 s taper, τ_max 27 s (measured: the candidate rows): keeps the least; τ_max could go
to 60 s. A σ_τ per distance band is a small exact refinement of B or C (a per-station prior over τ), not built.
**Recommend C.**

**C3. The waveform-shape term (L9 C).** (A) On: K = 4 delays at 25, 50, 75 and 100 s, σ_g = 0.09 (built, exact,
tested against a dense brute force): it captures 25–36 % of the real shape misfit, costs 3.3–5 times the W band's
oracle (a season's W band 1.40 to 5.97 box-hours in the candidate configuration), and changed no measured
decisiveness. (B) Off in V3 (the code and tests stay; with σ_g = 0 the term is bitwise the plain one): the
generator's records then fit the 1-D store better than real ones do (E ≈ 0 against a real median of 61 times the
noise). (C) A richer exact form (more taps, or a smooth frequency-dependent phase basis, K ≈ 10–20): (K+1)(K+4)/2
products per τ, 4–13 times K = 4's, not built. **Recommend B for V3**; C only if the decisiveness work (C5) shows
that shape error matters.

**C4. The released W channels above 10 mHz**, where the 1-D store does not reproduce real records (correlation
0.05–0.6). (A) Release the 1 sample/s channels as they are (built). (B) Release them low-passed at 10 mHz: the
generator filters the responses (causal 4-pole Butterworth) and shows the filtered real hour, the oracle fits its
noise model on that hour; exact. Measured with the 60 s lead: one row at 2 minutes in 9 episodes instead of 26, by
4 minutes in all. (C) Low-pass and decimate (to 0.1 sample/s, say): the same band at a tenth of the samples, a
cheaper oracle, but not the LH format the agents would see from a real centre; not measured. **Recommend B.**

**C5. How decisive the desk is (L9, measured again).** With the calibrated laws, real noise, a 10 s lead and
τ_max 27 s (the candidate rows), the oracle knows almost nothing at 2 minutes (ESS 19,026 of 20,000 rows) and is
down to one row by minute 3 in 35 of 62 episodes and by minute 4 in all; no lever measured (the shape term up to
the real excess, the low-pass, real noise, a shorter lead) moved any episode past minute 5. (A) Accept: under
catalogue truth the oracle is the Bayes-optimal agent among 20,000 known scenarios, the first minutes of P at the
nearest stations separate them, and the benchmark measures how close an agent gets; the task card says so. (B) Add
the error that all stations of an event share, which the calibration measured and the station laws leave out (the
event terms: log A sd 0.15–0.19, τ sd 3–4 s for the finite faults, 9–12 s for the moment tensors): one amplitude
factor and one time shift per episode, shared by every station and band, each on a discrete grid so that the
oracle enumerates them exactly. Estimated (not measured) at roughly 3–6 times the oracle for grids of 10–15
points each (the integrals, 2 % of the oracle today, once per grid point; b and c over a wider τ range). It would leave Mw uncertain by about ±0.05 (the
amplitude sd), not the location. Not built or measured. (C) Release less: fewer or farther stations, or a later
first release; exact, but the GSN-only run (phase 1) and the low-pass moved it by a minute at most, so how much
less would be needed is unknown. **Recommend B as the next step** (build it and measure again), and A for V3 if it
does not move the decisiveness.

### L1–L9 as they were put on 2026-12-24

**L1. The noise after the origin.** (A) Drawn from the AR model fitted on the visible hour before the origin; the
oracle's model is the generator's by construction. (B) Real noise throughout, with a per-station-day model: exact
only if the model is right, V2's failure mode; G5 becomes the correctness gate. (C) Real noise screened for quiet
windows, with a model: B's residual risk. **Recommend A.**

**L2. Release order.** (A) In time order per channel; a late sample is a gap that stays a gap (implemented; the
oracle refuses anything else). (B) Out-of-order (backfill): the oracle recomputes each channel's runs from the set
released at each minute, exact but slower and more code. (C) Ignore late samples in the oracle: not exact (the
oracle would know less than the agent). **Recommend A**, unless the tools stream's latency model must backfill;
then B.

**L3. The amplitude error's law.** (A) N(1, σ_A²) truncated to A > 0, integrated in closed form (implemented).
(B) Log-normal, as `seismic.md`'s draft said: no closed form; adaptive quadrature per (row, station, τ, minute)
would cost about 20 times the integral and be exact only to its tolerance. (C) Untruncated normal: closed form but
allows sign flips. **Recommend A.**

**L4. What the model error is shared by.** (A) One (A, τ) per station for all its channels and both bands
(implemented). (B) One per station and band: the W phase and the 5 sps P window do not share their errors
physically; a one-line change of the grouping key, same cost. (C) One per channel: unrealistic for a station's
three components. **Recommend B.**

**L5. Stage ends.** (A) Fine early ends 2, 3, 4, 5, 6, 8, 10, 12 min, then V2's from 15 min: the seismic term then
costs 1.4 box-hours a season. (B) V2's ends (first at 15 min): every row is scored with 15 minutes of data at every
station; see "V2's stage ends instead" above. (C) Ends at the data's own release times (adaptive): more code for
little gain over A. **Recommend A.**

**L6. Geometry.** (A) Spherical distance on geographic latitudes (implemented). (B) Spherical on geocentric
latitudes, the usual way to use a spherical earth model (geocentric and geographic latitudes differ by up to
0.19°, at 45°).
(C) WGS84 geodesic distances as Pyrocko's engine (up to 0.33° from A). The generator and the oracle share the choice,
so all three are exact; it is realism only. **Recommend B.**

**L7. The P window's extent per station.** (A) From the zone: [earliest first P over the zone's unit sources − 60 s,
latest + a fixed tail], independent of the row. (B) From the truth's own arrival: leaks the truth to the agent;
excluded. (C) A fixed [0, 20 min]: simpler, more samples to score. **Recommend A.**

**L8. Rupture timing.** (A) V2's kinematics (onsets and rise) for both the seismic and the tsunami synthesis, carried
by the catalogue. (B) Kinematics for the seismic records only, the tsunami as in V2. (C) Instantaneous rupture
everywhere: wrong W phases for great events (rupture spans to 450 s at 99 %). **Recommend A**; B if the tsunami
stream cannot take it for V3.

**L9. How decisive the desk is.** Measured (both bands, the same 24 truths, 12 processes): with the model error
above, one row is left by 2–4 min in every episode. With a larger model error (σ_A = 0.5, σ_τ = 5 s, τ_max = 10 s)
it is the same: 11 at 2 min, 12 at 3, 1 at 4 (median rows left at 2 min 1,021 against 8; oracle 73.9 s per episode).
With the GSN stations only (IU and II, 73 in Kuril–Kamchatka) it is the same again (11, 12, 1; oracle 26.9 s). The
first minute of P at the nearest stations picks the row, because the generator's synthetics are exact on the 1-D
earth and the model error only scales and shifts them. (A) Accept it: the oracle is exact and near-clairvoyant from
minute 2–4, and the benchmark measures how close an agent gets to full use of the waveforms. (B) Release less
(start the records later, release only a long-period band, or fewer channels): exact as long as the generator
releases exactly the reduced data, but the two cheap levers above did not move it, so the size of the reduction
needed is unknown. (C) A waveform-shape model error, as real 3-D structure gives: each station's synthetic
convolved with its own short random filter with Gaussian taps (an untruncated amplitude error is the one-tap case). The oracle stays exact
and closed-form (Gaussian, a K × K Woodbury solve per row, station and minute), at roughly K² times today's b and c
(about 100 times at K = 10 in the first stages), not built or timed. **Recommend A for V3**, documented in the task
card, and C as a V3.1 prototype if the maintainer wants the desk to leave the magnitude and extent uncertain for
longer.
