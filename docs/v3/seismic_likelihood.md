# The seismic desk: the generator's synthesis and the oracle's seismic likelihood (draft, 2026-12-24)

Status: built and tested on branch `v3-seis-lik` (not merged); cost measured on one box. Decisions L1–L9 were taken
on 2026-12-24 (L4 B and L6 B built; L9: calibrate on real earthquakes first). The calibration (W band) and the
decisiveness measured again are below; its decisions C1–C5 at the end are open. This file is the design and the
results for the synthesis and the likelihood that `seismic.md`, section 6, left as the next step. It does not change
`seismic.md` or `oracle.md`.

Code: `src/tsunamisim_v3/seismic/` (`store.py`, `synth.py`, `noise.py`, `lik.py`; numpy and scipy only),
`tests/test_v3_seismic.py`, and six scripts: `v3_seis_ptimes.py` (the first-P table, pinned as
`data/v3/seismic/wstore_v1_ptimes.json`), `v3_seis_engine_check.py` (against Pyrocko), `v3_seis_lik_bench.py` (cost),
`v3_seis_superposition.py` (G1 on the real store), `v3_seis_false_signal.py` (the false-signal test, ready for real
noise) and `v3_seis_sbc.py` (the seismic-only SBC, prepared, not run).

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
  is cut to a pre-P window: zero before t_P − 60 s, a 20 s raised-cosine taper, its mean over the 20 s before the
  window removed (`store.PWindow`; t_P is the store's own first arrival, `begin` = p, P, diffracted P, tabulated by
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
  BIC up to 32, mean and innovation sd) is fitted on the samples of the hour before the origin that are released by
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
N(1, σ_A²) truncated to A > 0; τ its timing error on the whole-second lattice, P(τ) ∝ exp(−τ²/2σ_τ²) for |τ| ≤ τ_max.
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

## Tests (`tests/test_v3_seismic.py`, 29, 4.1 s)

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
- **G6 SBC** (prepared, not a gate until the V2 oracle fix lands, as ordered): V2's protocol, 500 episodes, check
  minutes 5–720, with the seismic term on.
- **G7 Pruning**: V2's 50 against 150 nats check, rerun with the seismic term (it prunes far earlier than V2's
  terms).
- **G8 Cost**: under 10 box-hours per 2,000-episode season, measured on the release zones.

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
  the kind of uncertainty a real W-phase inversion keeps. Not built or measured (decision C5).

**Cost of the shape term** (K = 4, the same runs): the oracle's mean time per episode rises from 34.4 to 114.3 s
with τ_max 10 s (×3.3; b and c 8.0 to 66.3 s, the integrals 0.7 to 4.3 s) and from 60.5 to 302.0 s with τ_max 27 s
(×5.0), and from 68.5 to 330.2 s in the candidate configuration (×4.8). Per 2,000-episode season on 32 processes
(generator, preparation and oracle, W band only, measured per-episode means on a loaded box): 0.80 box-hours
without it and 2.20 with it at τ_max 10 s; 1.25 and 5.46 at τ_max 27 s; 1.40 and 5.97 in the candidate
configuration. The P band adds its own cost (phase 1: 78.6 s per episode with both bands against 36 s for the W band
alone, with the smaller model error).

## Open problems

1. **Real noise in the gates.** G5 waits for the tools stream's S4 noise windows. The cost runs used simulated noise
   (an AR(2) "microseism" plus white, sd 1e-6 m), which is far quieter than real in the W band: its 1–10 mHz rms
   is 1.1e-7 m against a median 4.9e-6 m on Z (10–90 %: 0.9e-6 to 5.2e-5 m) and 7.7e-5 to 8.1e-5 m on N and E in
   the hour before the 22 calibration events (4,291 stations). Under L1 (A) the generator continues the real hour
   with its fitted AR model, so labelling runs will have real noise levels; the decisiveness runs with real noise
   below show what that changes.
2. **The P band.** Its store is being built (design B). Its calibration (the same protocol, its own laws: the P
   band's error does not share the W band's, L4 B) and its decisiveness wait for it. Its cost was emulated (store v1
   resampled to 5 samples/s, vertical only, a window per station from the zone's first-P range).
3. **The W store's signal before P and its late drift.** Store v1.1 carries a ramp before its model's first P,
   0.46–0.74 of the P minute's rms in the 30 s before P at 5–10° (the decisiveness section), and energy after
   3,600 s up to 8 times the early part at 5° (`seismic.md`). Both are in the responses that the generator and the
   oracle share, so they are realism problems only. `pstore.md` found the same kind of ramp in QSSP's stock setting and removed it with a
   tighter one for the P store; whether a W store rebuilt that way loses it is not checked. A shorter lead (C2) and
   cutting the horizon at 3,600 s for the nearest stations work around them.
4. **The desk stays decisive** after the calibration (W band; the decisiveness section): what drives it, and what
   the options are, is decision C5.
5. **The amplitude law's tails.** The truncated normal does not fit the real tails; a scale mixture does (C1). Near
   stations (5–30°) in the 2-hour window are not determined by these 22 events (aftershocks, probably clipping).
6. **Above 10 mHz** the 1-D store does not reproduce real records (correlation 0.05–0.6, shifts at their range's
   edge). The released W channels carry that band; the generator's records there are exact but unrealistic (C4).
7. **The shape term explains a quarter to a third** of the real shape misfit with four delays; the rest is
   frequency-dependent phase and amplitude error spread over the band, which a short filter of this form does not
   represent (C3).
8. **Integration.** The hook in `integrated.run_episode` is one line, but that file belongs to the V2-fix stream;
   it goes in at the switch-over. The V3 catalogue must carry the rupture onsets per (row, unit) and the rise per
   row (L8). The fine early stages (L5) are V2's `STAGES_MIN` for every term. SBC (G6) waits for the V2 fix.
9. **The noise model across machines.** The generator and the oracle each fit the AR model from the same samples
   (float64 Levinson). To rule out last-bit differences between machines, the generator should store each channel's
   fitted model (order, coefficients, sd, mean) in the episode's hidden data and the oracle should read it.
10. **The latency model** (tools stream) must release each channel in time order and must not depend on the truth.
    Real SeedLink backfills gaps late; that needs L2 (B).
11. **Disk.** The responses take 35–46 GB per zone; all five zones do not fit the box's free disk at once.
    Episodes should be grouped by zone, building a zone's responses on the box and deleting them after.
12. **G7 (pruning) not rerun** with the seismic term. The truth row survived every stage in every timed episode.
13. **The rise time** is V2's discrete boxcar (`lag_weights`), 0.001–5 % rms from Pyrocko's `BoxcarSTF`. The
    generator and the oracle share it, so it is exact; it is a realism note only.

## Decisions for the maintainer

**Taken on 2026-12-24** (`PLAN.md`): L1–L8 as recommended, except L4 (B), one model error per station and band, and
L6 (B), geocentric latitudes, both now built; L9: calibrate the model error on real earthquakes first, then measure
the decisiveness again (the three sections above). The calibration's decisions C1–C5 are open; the record of
L1–L9 as they were put follows them.

### Calibration decisions (open; W band, 2026-12-25)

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
