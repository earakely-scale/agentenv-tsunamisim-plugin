# The seismic desk: the generator's synthesis and the oracle's seismic likelihood (draft, 2026-12-24)

Status: built and tested on branch `v3-seis-lik` (not merged); cost measured on one box; decisions L1–L9 at the end
are open. This file is the design and the results for the synthesis and the likelihood that `seismic.md`, section 6,
left as the next step. It does not change `seismic.md` or `oracle.md`.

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

## Tests (`tests/test_v3_seismic.py`, 22, 1.4 s)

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
- stages (c0 > 0), row subsets (both whitening paths) and chunking give the same numbers; the truth row wins.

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

## Open problems

1. **No real noise yet.** G5 waits for the tools stream's S4 noise windows; the costs above use simulated noise.
   Under L1 (A) real noise only sets each channel's AR model, so the cost should not change much; the AR order (up to
   32) sets the whitening filter's length.
2. **The P-window store is not built.** Its band was emulated for cost (store v1 resampled to 5 samples/s, vertical
   only, window per station from the zone's first-P range: [earliest P − 60 s, latest P + 240 s]). The real store needs
   its own first-P table (`v3_seis_ptimes.py` on its config; land receivers, so another receiver depth) and the same
   `PWindow` cut. The likelihood takes it as another `responses` key with dt = 0.2 s; the tests cover that lattice.
3. **Store v1.1.** Depths 4 to about 30 km are being rebuilt. The switch is a new directory: rerun G2 on the new
   depths, rebuild the first-P table and the responses. Nothing in the code depends on the depth list. The late
   drift at 5° (energy after 3,600 s up to 8 times the early part, `seismic.md`) is in the responses that both the
   generator and the oracle use, so it is not an exactness problem, only one of realism; cutting the horizon at
   3,600 s for the nearest stations would remove it.
4. **The desk is decisive.** The oracle is down to the truth row by 2–4 minutes in every episode timed: 62 of 62
   in the throughput run, and 24 of 24 each with a larger model error and with the GSN stations only (also with ten
   times the noise). That is exact under the generator as built, but it makes the oracle's policy the clairvoyant
   one from minute 4, and an agent must do a full-waveform search of the catalogue to approach it. How decisive the
   desk should be is the maintainer's call (decision L9).
5. **Integration.** The hook in `integrated.run_episode` is one line, but that file belongs to the V2-fix stream;
   it goes in at the switch-over. The V3 catalogue must carry the rupture onsets per (row, unit) and the rise per
   row (decision L8). The fine early stages (L5) are V2's `STAGES_MIN` for every term.
6. **The noise model across machines.** The generator and the oracle each fit the AR model from the same samples
   (float64 Levinson). To rule out last-bit differences between machines, the generator should store each channel's
   fitted model (order, coefficients, sd, mean) in the episode's hidden data and the oracle should read it.
7. **The latency model** (tools stream) must release each channel in time order and must not depend on the truth.
   Real SeedLink backfills gaps late; that needs L2 (B).
8. **Disk.** The responses take 35–46 GB per zone; all five zones do not fit the box's free disk at once (64 GB).
   Episodes should be grouped by zone, building a zone's responses on the box and deleting them after.
9. **G7 (pruning) not rerun** with the seismic term. The truth row survived every stage in every timed episode
   (123 in this file).
10. **The rise time** is V2's discrete boxcar (`lag_weights`), 0.001–5 % rms from Pyrocko's `BoxcarSTF`. The
    generator and the oracle share it, so it is exact; it is a realism note only.

## Decisions for the maintainer

Each with options and a recommendation; none is taken.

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
