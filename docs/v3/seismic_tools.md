# The seismic desk's tools and real noise (V3 M8): design and results (draft, 2026-12-25)

This is the agent's side of the seismic desk ("The seismic desk" in PLAN.md; the design and decisions S1–S6 are in
seismic.md): the analysis tools the agent calls on released waveforms, the W-phase tool's own error measured on
synthetic records, and the real noise, outages and data-release latency that synthetic records are recorded under.
The seismic store, its synthesis and the oracle's likelihood are written elsewhere (store.py, synth.py); nothing here
depends on them.

Code (Apache-2.0):

| Path | What |
|---|---|
| `src/tsunamisim_v3/seismic/tools/arrivals.py` | predicted arrivals, TauP on iasp91 (ObsPy) |
| `src/tsunamisim_v3/seismic/tools/picker.py` | STA/LTA picks with an AIC onset |
| `src/tsunamisim_v3/seismic/tools/mwp.py` | Mwp (Tsuboi et al. 1995), as PTWC computes it |
| `src/tsunamisim_v3/seismic/tools/wphase.py` | the W-phase tool: job files, the separate-program call, the summary |
| `src/tsunamisim_v3/seismic/tools/wphase_runner.py` | the separate program: ga-wphase on one job, offline |
| `src/tsunamisim_v3/seismic/realnoise.py` | real days, channel choice, decimation, availability, response test, latency |
| `scripts/v3_seis_rt_pyrocko.py` | round-trip records: Pyrocko's engine on the fomosto W-phase store (separate program) |
| `scripts/v3_seis_npy2store.py` | a fomosto store rebuilt from the store build's exported arrays (separate program) |
| `scripts/v3_seis_roundtrip.py` | round trip: cases, the W-phase jobs, the report |
| `scripts/v3_seis_tool_error.py` | the tool's Mww error by depth and mechanism class (decision T9 A) |
| `scripts/v3_fetch_seisnoise.py` | station book, downloads of real days, fallbacks, status, noise extraction, SeedLink latency |
| `scripts/v3_seis_stations.py` | the fixed station set by its rule (decision T3 B) |
| `tests/test_v3_seis_tools.py` | 30 tests (3 skip without ObsPy) |

Data, all listed in `data/v3/manifest.json`: `data/v3/seismic/latency.json` (the latency model, section 5.5),
`noise_pilot.json` (pins of the pilot and round-trip files in the bucket, section 5.6) and `tool_error.json` (the
tool's error by depth and mechanism, section 4.2).

Every tool is a fixed function of the waveforms released at the call: it never reads a sample after the release time,
and the same call on the same data gives the same answer (checked byte for byte for the W-phase tool, section 4).

## 1. Predicted arrivals

`predicted_arrivals(lat, lon, depth_km, stations)`: TauP (ObsPy 1.5.2, LGPL-3, used as a library) on iasp91, phases
P, pP, sP, PcP, PP, S, ScS, SS, with the great-circle distance and azimuth (spherical, ObsPy's `locations2degrees`).
The hypocentre the agent passes is its own; the tool knows nothing else.

## 2. Picks

`pick_p(trace, t0, dt, search, t_release)`: a causal band-pass (0.5–2 Hz, Butterworth order 4, restarted at each
gap-free run), the STA/LTA ratio of the squared trace with trailing windows (2 s / 60 s), a trigger at the first sample
in the search window with ratio ≥ 4, and the onset refined by the Akaike information criterion of the raw trace in
[trigger − 10 s, trigger + 1 s] (Maeda 1985); the pick carries its SNR (filtered rms 10 s after / before). Because the
filter and windows are causal, a pick made at one release time does not change when more data is released (tested).
Tests: an analytic onset in noise is picked within 0.6 s; pure noise gives no pick; an outage inside the LTA window
suppresses triggers until the window is whole again.

## 3. Mwp

Written from the published method (Tsuboi et al. 1995, BSSA 85:606; the operational steps as Hirshorn et al. 2019
describe PTWC's; constants ρ = 3.4 × 10³ kg/m³ and α = 7.9 km/s as Hara and Nishimura 2011 give them, "following
Tsuboi et al. (1995)"): M0 = 4πρα³r · max|∫∫ v_z dt| with F^P = 1, +0.2 for the radiation pattern on average (the rms
of F^P over the focal sphere is √(4/15) = 0.52), Mw = (log10 M0 − 9.1)/1.5; per station: SNR of 60 s after / before P
(0.3–5 Hz) must exceed 5, the mean of 300 s ending 60 s before P is removed, the window is P to min(S, P + 120 s);
the network value is the station mean, then Whitmore et al. (2002), (Mwp − 1.03)/0.843. Differences from PTWC are
stated in the module (a causal SNR filter, trapezoid integration, a spherical r).

Tests on analytic far-field pulses (a sin² moment rate in a whole space, the case the formula inverts exactly): M0 is
recovered within 0.2 % for Mw 6.5, 7.5 and 8.0 (half-durations 4, 12, 25 s); with F^P = √(4/15) the +0.2 offset
restores Mw within 0.01; a window cut at S saturates exactly as the analytic share says; no sample after the release
time is read; a station whose baseline or window holds an outage, or whose SNR is below 5, is rejected.

Mwp's real test waits for the 5 samples/s P-window store (piloted by another stream): its saturation above Mw ~7.5 and
the Whitmore correction are properties of real P waves, not of these pulses. The Whitmore coefficient is 0.843 in
Hirshorn et al. 2019 and 0.83 in Kanjo et al. 2006 (decision T4).

## 4. The W-phase tool

`make_job(records, hypocentre, t_release, job_dir, gf_h5)` cuts every record at the release time, splits it at gaps,
and writes miniSEED (float64 or Steim-2) and StationXML (one poles-and-zeros stage, M/S → counts); `run_job` starts
`python -I wphase_runner.py job.json` with a clean environment (one BLAS thread); the runner calls ga-wphase's
`runwphase` on the local files (no FDSN client, no network, plots off) and writes ga-wphase's JSON result less its
wall-clock `CreationTime`; `summarise` returns OL1 (preliminary magnitude), OL2 and OL3 (moment tensor, M0, Mw, misfit,
depth, time delay, channels used), Mww, the centroid, nodal planes, quality and warnings.

**Determinism.** A job rerun on the same box gave a result identical in every field but `CreationTime` (now dropped).
The Green's-function database, rebuilt independently on two boxes from the same pins, is byte-identical
(SHA-256 `811b6288…49e1`, 16,702,350,240 bytes).

**The database.** Mineos (commit 26f842db, GPL-2 or later) on `prem_ocean.txt` (PREM with its 3 km ocean): mode
catalogue to 20 mHz with gravity (lmin 1: 2,792 spheroidal, 1,657 toroidal, 24 radial modes, as the probe's ocean
catalogue), then `green` at 900 stations due north 0.1–90.0°, 4,000 s at 1 sample/s, integrated twice, for 113
depths: 3.5–100.5 km every 1 km and 110.5–250.5 km every 10 km (the probe's PREM database had 49 depths, every 2 km
to 61.5 km; its ocean database 4, at 13.5–19.5 km around the shallow thrusts). Build: `green` 311–346 s on 30 cores,
conversion 266 s.

**Check against Geoscience Australia's solutions** (the 12 events bundled with ga-wphase 82d01638, their own
waveforms and inventories, offline under `PrivateNetwork=yes`, about 2.5 min for all 12): Mww − GA's value
+0.001, −0.001, −0.002, −0.006, 0.000, −0.034 (Tohoku), −0.123 (Loyalty), −0.005, +0.001, +0.002, +0.008, +0.010
(Kermadec, 162 channels); the same centroid latitudes and longitudes; tensor correlation ≥ 0.995 except Loyalty
(0.977). Loyalty's depth search now finds 14.5 km (GA 15.5), where the 1 km grid allows it, and its Mww drops by
0.09 against the probe's 2 km grid: the shallow thrust's depth–moment trade-off, a property of the method.

### 4.1 The round trip: the tool's own error

Records with known sources, made by Pyrocko's engine (2026.11.20, GPL-3, separate program) on the fomosto W-phase
store v1 (QSSP2017, ak135-f with its ocean, receivers at the seafloor), go through the tool (ga-wphase on the Mineos
PREM-with-ocean database). Method and Earth model differ on the two sides, as they do between the real Earth and any
operational database, so this is the tool's error on the desk's own synthetics with no noise.

- **Sources:** 6 zones × 3 epicentres (V2's unit-source bases per zone) × thrust (the patch's strike, dip 20°,
  rake 90°), strike-slip (dip 90°, rake 0°) and normal (dip 45°, rake −90°) × depths at the store's nodes ×
  Mw 8.0 (all), 7.0 and 9.0 (the middle epicentre only); a triangular moment rate from the origin with the GCMT
  half-duration 1.05 × 10⁻⁸ M0^(1/3) (dyne cm); the hypocentre given to the tool is the true one.
- **Stations:** 225 open LHZ stations of IU, II, G and GE on 2025-06-01; each case uses those at 5–90° (median 126).
- **Records:** vertical displacement from the engine (multilinear interpolation), turned into velocity and recorded
  through an STS-1-like response (360 s, damping 0.707, 2 × 10⁹ counts per m/s), 1,500 s of zeros before the origin.
- **Releases:** 1,200 s and 7,200 s after the origin.
- **Runs:** season-8 on store `wstore_v1_k10` (depths 30–80 km every 10 km): 540 cases, 1,080 jobs, synthesis 158 s,
  inversion 2,225 s; season-9 on `wstore_v1_k11` (31–71 km): 450 cases, 900 jobs, 134 s and 2,051 s (8 jobs at a
  time, 4 ga-wphase workers each, on 32 cores). Every job finished.

Results (1,980 jobs; Mww error = tool − truth; centroid errors against the true source):

| Group | n | Mww error mean | sd | 5–95 % | horizontal km p50 / p95 | depth error mean, abs p95 (km) | Kagan angle p50 / p95 |
|---|---|---|---|---|---|---|---|
| all | 1980 | −0.013 | 0.038 | −0.076 … +0.037 | 30 / 81 | +6.8, 20.5 | 7.5° / 22.6° |
| release 1,200 s | 990 | −0.020 | 0.035 | −0.082 … +0.028 | 31 / 81 | +9.3, 27.5 | 5.0° / 16.0° |
| release 7,200 s | 990 | −0.006 | 0.040 | −0.066 … +0.053 | 28 / 72 | +4.3, 16.5 | 11.0° / 24.5° |
| thrust | 660 | −0.035 | 0.043 | −0.101 … +0.034 | 30 / 83 | +6.5, 17.5 | 6.6° / 21.0° |
| strike-slip | 660 | −0.005 | 0.017 | −0.032 … +0.023 | 29 / 69 | +8.3, 29.5 | 6.1° / 20.6° |
| normal | 660 | +0.001 | 0.038 | −0.040 … +0.057 | 30 / 83 | +5.6, 17.5 | 10.0° / 24.0° |
| Mw 7.0 | 396 | −0.027 | 0.029 | −0.078 … +0.009 | 30 / 69 | +8.0, 17.5 | 7.5° / 18.9° |
| Mw 8.0 | 1188 | −0.012 | 0.040 | −0.074 … +0.044 | 29 / 81 | +7.5, 21.5 | 7.1° / 22.4° |
| Mw 9.0 | 396 | −0.001 | 0.037 | −0.072 … +0.047 | 30 / 81 | +3.5, 26.8 | 8.7° / 24.0° |
| depth 30–31 km | 360 | −0.000 | 0.054 | −0.089 … +0.088 | 30 / 85 | +3.2, 21.5 | 13.6° / 29.2° |
| depth 50–51 km | 360 | −0.014 | 0.036 | −0.071 … +0.025 | 30 / 81 | +6.2, 18.6 | 7.8° / 18.1° |
| depth 70–71 km | 360 | −0.020 | 0.027 | −0.071 … +0.009 | 30 / 69 | +9.1, 22.6 | 5.8° / 14.2° |
| depth 80 km | 180 | −0.018 | 0.026 | −0.066 … +0.010 | 30 / 69 | +10.0, 21.0 | 5.3° / 13.1° |

The two runs agree where their depths are 1 km apart (30/31, 40/41, 50/51, 60/61, 70/71 km: mean Mww error within
0.002 and its sd within 0.004 at each pair), though made on different boxes from separately built stores.

- **Mww:** the tool's own error is small next to the operational spread the model-error term is fitted to (Duputel et
  al. 2012: σ 0.05 for the first full solution): sd 0.038 and a bias of −0.013 overall; 3.0 % of jobs are off by more
  than 0.1. Thrusts are low by 0.035 (the shallow-dip depth–moment trade-off seen in Tohoku and Loyalty above). The
  largest errors (+0.16 to +0.26) are normal faults at 30–51 km, mostly one Peru–Chile epicentre whose 7,200 s jobs
  keep only 56 channels (median 118).
- **The preliminary magnitude (OL1)**, ga-wphase's quick 200–1,000 s amplitude estimate rounded to 0.1: at 1,200 s it
  is 0.49 low for Mw 7.0, 0.34 low for Mw 8.0 and 0.19 low for Mw 9.0; at 7,200 s −0.21, +0.09 and +0.29.
- **Channels used:** median 73 at 1,200 s and 118 at 7,200 s, of a median 126 stations at 5–90°.
- **The centroid has a floor of about 26–31 km** set by ga-wphase's grid, not by the data: `get_latlon_for_grid` takes
  `np.arange(hyp − 3°, hyp + 3°, 0.8°)` in latitude and longitude, whose nodes nearest the hypocentre are 0.6° below
  and 0.2° above it, so the hypocentre itself is never a candidate and the nearest node is 0.2° away in each
  coordinate. The median horizontal error (30 km) is that offset; the p95 (81 km) is the next ring of nodes.
- **Depth:** the depth search lands deeper than the truth, by 7 km on average (3 km at 30 km, 10 km at 80 km).
- **Tensor:** correlation with the true tensor median 0.986, 5th percentile 0.865.
- **Time delay** minus the true half-duration: median −2.7 s (5–95 %: −5.7 … +0.8 s).
**Shallow sources (4–25 km), on the v1.1 store.** The v1 store is not used above 26 km (seismic.md); its v1.1
rebuild (QSSP's `rr0` 10 km) is in the bucket's `v3seis/wstore_v1_1/`. Its fomosto stores sit on the rebuild boxes,
so `scripts/v3_seis_npy2store.py` put the exported arrays of the three shallow stores (`wstore_v1_1_k04`, `_k05` and
`_k06`: depths 4–28, 5–29 and 6–30 km every 3 km; each array's SHA-256 checked against its export record) back into
fomosto stores with each build's own config, and read every node back exactly. The same rebuild of v1 store
`wstore_v1_k11` from its arrays equals the box's original build at all 59,570 nodes, and Pyrocko's engine gives
bit-identical records from the two for three cases (thrust 31 km Mw 8, normal 51 km Mw 9, strike-slip 71 km Mw 7).
Same cases, stations, records and releases as above, at every kilometre from 4 to 25 km: on k04 at 4, 7, 10, 13 km
(season-9) and 16, 19, 22, 25 km (season-8) on 2026-12-24 (synthesis 97 and 99 s, inversion 1,266 and 1,288 s); on
k05 at 5, 8, …, 23 km (season-9) and k06 at 6, 9, …, 24 km (season-8) on 2026-12-25 (630 cases and 1,260 jobs each,
inversion 2,391 and 2,198 s). 1,980 cases, 3,960 jobs; every job finished. The k05 run was killed once by the box's
unattended upgrade (section 5.7) and run again: the 135 jobs it had finished came out identical, field for field.

| Group | n | Mww error mean | sd | 5–95 % | horizontal km p50 / p95 | depth error mean, abs p95 (km) | Kagan angle p50 / p95 |
|---|---|---|---|---|---|---|---|
| all | 3960 | +0.009 | 0.067 | −0.107 … +0.123 | 30 / 110 | +5.0, 17.5 | 19.3° / 40.5° |
| release 1,200 s | 1980 | −0.007 | 0.066 | −0.120 … +0.115 | 31 / 112 | +6.2, 22.5 | 12.5° / 32.9° |
| release 7,200 s | 1980 | +0.025 | 0.065 | −0.072 … +0.132 | 29 / 105 | +3.7, 12.5 | 24.4° / 44.5° |
| thrust | 1320 | −0.032 | 0.067 | −0.136 … +0.082 | 30 / 110 | +2.7, 11.5 | 16.6° / 43.5° |
| strike-slip | 1320 | +0.001 | 0.024 | −0.034 … +0.042 | 29 / 69 | +10.0, 25.5 | 14.7° / 30.5° |
| normal | 1320 | +0.058 | 0.065 | −0.029 … +0.175 | 41 / 117 | +2.2, 10.5 | 24.5° / 43.1° |
| Mw 7.0 | 792 | −0.023 | 0.052 | −0.134 … +0.045 | 30 / 68 | +5.0, 11.5 | 16.3° / 30.3° |
| Mw 8.0 | 2376 | +0.016 | 0.070 | −0.101 … +0.140 | 30 / 113 | +5.3, 19.5 | 20.2° / 43.5° |
| Mw 9.0 | 792 | +0.019 | 0.062 | −0.094 … +0.128 | 30 / 112 | +3.9, 21.5 | 20.8° / 36.0° |
| depth 4–9 km | 1080 | +0.011 | 0.076 | −0.113 … +0.157 | 30 / 112 | +7.7, 17.5 | 21.7° / 45.6° |
| depth 10–19 km | 1800 | +0.009 | 0.064 | −0.108 … +0.119 | 30 / 110 | +4.7, 16.5 | 19.3° / 40.0° |
| depth 20–25 km | 1080 | +0.006 | 0.062 | −0.101 … +0.116 | 30 / 91 | +2.8, 18.5 | 16.7° / 37.0° |

The three stores agree: on its own, each gives a mean of +0.008 to +0.010 and an sd of 0.067 to 0.068.

- **Mww** errs about twice as widely as at 30–80 km (sd 0.067 against 0.038; 14.5 % of jobs off by more than 0.1,
  against 3.0 %). Thrusts stay 0.03 low; normal faults come out high, by +0.04 at 1,200 s and +0.08 at 7,200 s, up
  to +0.36 (a Mw 8 normal fault at 5 km off Cascadia, at 7,200 s); strike-slip is as good as at depth (sd 0.024). The
  spread shrinks with depth: sd 0.083–0.084 at 4–5 km, 0.078 at 6, 0.065–0.072 at 7–13, 0.056–0.068 at 14–25.
- **The mechanism** is resolved worse than at depth: Kagan angle median 19° (7.5° at 30–80 km), tensor correlation
  median 0.916 and 5th percentile 0.51 (0.986 and 0.865), worst for normal faults (median 0.79), as expected from
  the weak excitation of the Mrθ and Mrφ components by sources near the free surface.
- **OL1** at 1,200 s: 0.50, 0.35 and 0.17 low for Mw 7, 8 and 9; at 7,200 s −0.28, +0.02 and +0.23.
- **Channels used:** median 48 at 1,200 s (73 at 30–80 km) and 118 at 7,200 s.
- **Centroid and depth:** the same 30 km horizontal floor; the depth search lands 5 km deep on average (7.7 km at
  4–9 km). Time delay minus the true half-duration: median −3.4 s.

### 4.2 The tool's error by depth and mechanism (decision T9 A)

`scripts/v3_seis_tool_error.py` fits the tool's Mww error over all 5,940 round-trip jobs (1,980 at 30–80 km, 3,960
at 4–25 km) with depth class (≤ 25 km, > 25 km) and mechanism class (thrust 45° ≤ rake ≤ 135°, normal −135° ≤ rake ≤
−45°, strike-slip otherwise) as covariates: a cell-means model, each cell its own mean and spread. Result in
`data/v3/seismic/tool_error.json` (with each cell's quantiles and its split by release time and by Mw):

| Depth | Mechanism | Jobs | Mean | sd | Robust sd | 5–95 % | Largest | 1,200 s mean (sd) | 7,200 s mean (sd) |
|---|---|---|---|---|---|---|---|---|---|
| ≤ 25 km | thrust | 1,320 | −0.032 | 0.067 | 0.067 | −0.136 … +0.082 | 0.20 | −0.049 (0.071) | −0.016 (0.060) |
| ≤ 25 km | strike-slip | 1,320 | +0.001 | 0.024 | 0.026 | −0.034 … +0.042 | 0.11 | −0.012 (0.018) | +0.015 (0.021) |
| ≤ 25 km | normal | 1,320 | +0.058 | 0.065 | 0.056 | −0.029 … +0.175 | 0.36 | +0.040 (0.061) | +0.076 (0.064) |
| > 25 km | thrust | 660 | −0.035 | 0.043 | 0.038 | −0.101 … +0.034 | 0.15 | −0.044 (0.039) | −0.025 (0.045) |
| > 25 km | strike-slip | 660 | −0.005 | 0.017 | 0.012 | −0.032 … +0.023 | 0.06 | −0.010 (0.017) | −0.001 (0.015) |
| > 25 km | normal | 660 | +0.001 | 0.038 | 0.023 | −0.040 … +0.057 | 0.26 | −0.007 (0.031) | +0.009 (0.043) |

(Robust sd: 1.4826 × the median absolute deviation.) All jobs together: mean +0.002, sd 0.060; the two covariates
bring the spread within a cell to 0.050 (pooled). What the cells still hold:

- **Release time** moves every shallow cell by +0.03 to +0.04 from 1,200 s to 7,200 s (more stations and longer
  records), the deep cells by +0.02 or less.
- **Mw** moves the means too: shallow thrusts −0.067 at Mw 7 against −0.024 at Mw 8 and −0.023 at Mw 9; shallow normal
  faults +0.012 at Mw 7 against +0.07 at Mw 8 and 9. (Mw 7 and 9 sources are on the middle epicentre only.)
- The jobs are not independent draws: each cell shares 18 epicentres, one station set and one pair of Earth models,
  so the cells' means and spreads describe this tool on these structures, not sampling errors around a true value.

## 5. Real noise and outages

### 5.1 Design

- **What noise is:** the real records of real stations on the real days of V2's pool (data/v2/realdays/pool.json,
  73 blocks × 5 anchor days), so the DART, gauge and seismic records of an episode share a day. The noise is stored
  in counts with each channel's own response, so a synthetic record is the store's ground motion through that
  channel's response, plus that channel's counts; long-period sensors (STS-1) and short-corner ones (Trillium Compact)
  keep their real signal-to-noise.
- **Vertical only:** the agent's W-phase tool uses vertical components only (seismic.md, 3), and picks and Mwp are
  vertical.
- **Bands:** W at 1 sample/s from LHZ (else BHZ, else HHZ, decimated); P at 5 samples/s from BHZ (else HHZ). Each
  gap-free run is low-passed once (zero-phase Butterworth order 8 at 0.4 of the output rate; archived noise is
  prepared offline) and sampled on the output lattice; output samples within 20 output periods of a gap or a run's
  end stay gaps (the filter's edge transient is 2.3 × 10⁻⁴ of the signal at 10 periods and 3 × 10⁻⁶ at 20).
- **A day's span:** D − 1 h to D + 1 d + 2 h, so an origin anywhere in the day has the hour before it (the picker's
  LTA, the Mwp baseline, ga-wphase's pre-P samples) and the store's two hours after it.
- **Outages are the records' own gaps.** A station is out only when all its sensors are: where the chosen channel holds
  no data on the day, the station's other channels for that band (other location codes, then other rates) are fetched
  and the first with data is used (`fallback`).
- **Record rates:** some AK dataloggers write their measured rate in the record header (49.999893 Hz for a 50 Hz
  channel; up to 9 ppm off, AK only, on 14 of the 20 pilot days). A record rate within 100 ppm of a nominal rate is
  taken as that rate (`realnoise.nominal_rate`): each gap-free trace is laid at the nominal rate from its own start
  time, and the largest timing slip this makes at a trace's end is recorded per channel (`drift_s`; at most 0.21 s,
  about one P-band sample, over a 27 h trace).
- **Excluded:** CN, held back (section 5.6); GEOFON's 21 GEOFON-BMKG stations in Indonesia, whose data are not
  available outside GFZ (GEOFON's station service lists them even with `includerestricted=false`, so the code
  excludes them by name).

### 5.2 The station book

FDSN station service at each network's primary data centre (EarthScope for IU, II, US, AK, AT, C1, AU; GEOFON for
GE; EPOSFR/RESIF for G; GeoNet for NZ; NRCan for CN), level=response, LHZ/BHZ/HHZ epochs open in 2016–2025: 5,168
channel epochs. ga-wphase's response test (its second-order fit over 200–1,000 s, replicated in
`realnoise.wphase_response_misfit`, rejection above 5 %) passes every LHZ epoch (1,949), 1,929 of 1,931 BHZ and 1,232
of 1,259 HHZ; the 29 others are ones its fit cannot reduce (ga-wphase drops such channels). Built twice (season-9 at
01:28, season-8 at 01:49 UTC): the StationXML files differ only in their `<Created>` time; the epoch lists are
identical (SHA-256 of the sorted JSON `e04219a3…`).

Stations open at noon (after exclusions): 614 on 2016-02-18, 755 on 2020-11-13, 843 on 2025-12-26. AU and CN have no
LHZ: AU's W band comes from BHZ or HHZ decimated.

### 5.3 Volume per real day

Over the 20 pilot days (section 5.4; 614 to 843 stations, 27 h each): **3.8 GB** of miniSEED downloaded per day on
average (3.0 to 4.8 GB, growing with the station count; 75.7 GB in all, fallbacks included) and **0.66 GB** kept after
extraction (0.59 to 0.76 GB; 13.3 GB in all), as compressed int32 counts: the W band (1 sample/s) is 17 % of what is
kept, the P band (5 samples/s) the rest. The download is mostly the 20–100 samples/s channels the P band is decimated
from. Time per day and box, at most two requests at a time per data centre and both boxes downloading at once: the
first fetch took 358–1,655 s (median 458 s, mean 662 s; the slow days are those where EarthScope answered 504 or 429
and the downloader waited), the fallback 11–63 s, the extraction 131–316 s on 24 processes (mean 182 s; the slowest
shared season-8 with the round trip): about 15 minutes per day per box.

GeoNet's dataselect refuses a POST touching more than 60 channel-day files (HTTP 413); the 27 h span touches 3 days,
so NZ requests carry 15 channels each.

### 5.4 The pilot: 20 real days

The first anchor day of 20 blocks spread evenly over the pool (`realnoise.pilot_days`): 2016-02-18, 2016-09-13,
2017-03-30, 2017-06-29, 2018-05-17, 2018-08-03, 2019-04-29, 2019-11-02, 2020-04-02, 2020-11-13 (season-9) and
2021-05-07, 2021-11-18, 2022-07-15, 2022-10-31, 2023-07-28, 2023-12-17, 2024-05-13, 2024-11-19, 2025-08-09, 2025-12-26
(season-8).

| Day | Box | Stations | Downloaded (MB) | of it fallback (MB) | First fetch (s) | Kept W + P (MB) | Extract (s) | W samples present | Stations with no data | Fallback found / asked |
|---|---|---|---|---|---|---|---|---|---|---|
| 2016-02-18 | season-9 | 614 | 3,069 | 74 | 371 | 603 | 131 | 0.855 | 13.8 % | 10 / 64 |
| 2016-09-13 | season-9 | 616 | 3,062 | 65 | 1,012 | 606 | 136 | 0.883 | 11.0 % | 9 / 44 |
| 2017-03-30 | season-9 | 625 | 2,963 | 70 | 659 | 600 | 133 | 0.849 | 14.6 % | 10 / 67 |
| 2017-06-29 | season-9 | 627 | 3,031 | 90 | 753 | 589 | 135 | 0.869 | 10.8 % | 12 / 48 |
| 2018-05-17 | season-9 | 631 | 3,084 | 72 | 436 | 589 | 135 | 0.870 | 11.9 % | 11 / 54 |
| 2018-08-03 | season-9 | 638 | 3,086 | 84 | 358 | 592 | 138 | 0.865 | 12.9 % | 13 / 39 |
| 2019-04-29 | season-9 | 645 | 3,236 | 73 | 1,020 | 607 | 140 | 0.865 | 12.7 % | 9 / 60 |
| 2019-11-02 | season-9 | 681 | 4,126 | 37 | 392 | 651 | 157 | 0.886 | 10.4 % | 6 / 45 |
| 2020-04-02 | season-9 | 696 | 3,852 | 64 | 400 | 635 | 151 | 0.853 | 14.1 % | 10 / 70 |
| 2020-11-13 | season-9 | 755 | 3,746 | 141 | 382 | 700 | 172 | 0.866 | 12.7 % | 18 / 71 |
| 2021-05-07 | season-8 | 763 | 3,556 | 142 | 383 | 654 | 159 | 0.838 | 14.2 % | 19 / 85 |
| 2021-11-18 | season-8 | 774 | 3,948 | 121 | 1,125 | 718 | 178 | 0.870 | 12.1 % | 17 / 71 |
| 2022-07-15 | season-8 | 784 | 3,895 | 147 | 458 | 649 | 165 | 0.808 | 16.7 % | 18 / 106 |
| 2022-10-31 | season-8 | 784 | 4,398 | 218 | 929 | 741 | 180 | 0.867 | 11.4 % | 21 / 79 |
| 2023-07-28 | season-8 | 805 | 4,015 | 115 | 585 | 675 | 240 | 0.841 | 13.5 % | 14 / 101 |
| 2023-12-17 | season-8 | 806 | 4,366 | 124 | 372 | 752 | 183 | 0.867 | 11.7 % | 14 / 82 |
| 2024-05-13 | season-8 | 806 | 4,031 | 161 | 378 | 664 | 277 | 0.805 | 15.1 % | 18 / 118 |
| 2024-11-19 | season-8 | 817 | 4,575 | 130 | cut short, resumed | 728 | 292 | 0.846 | 13.6 % | 16 / 111 |
| 2025-08-09 | season-8 | 839 | 4,842 | 131 | 905 | 748 | 316 | 0.865 | 11.6 % | 16 / 94 |
| 2025-12-26 | season-8 | 843 | 4,848 | 175 | 1,655 | 758 | 226 | 0.838 | 14.2 % | 17 / 112 |

"W samples present" is the mean over stations of the share of the span's W-band samples that are data, not gaps
(the P band's is within 0.007 of it every day); "stations with no data" have no W-band sample in the span on any
of their candidate channels (after the fallback). 2016-02-18's first fetch ran an earlier version (8 threads in one pool).

By network, over all 20 days (14,549 station-days):

| Network | Station-days | W samples present | Full day (≥ 99 %) | No data | W-band velocity rms, median (m/s), 2016–20 / 2021–25 |
|---|---|---|---|---|---|
| IU | 1,526 | 0.916 | 0.898 | 7.4 % | 6.0e-9 / 7.1e-9 |
| II | 876 | 0.942 | 0.930 | 5.1 % | 5.3e-9 / 6.2e-9 |
| US | 1,180 | 0.934 | 0.924 | 6.0 % | 2.7e-9 / 3.8e-9 |
| AK | 3,278 | 0.811 | 0.774 | 16.3 % | 5.4e-9 / 6.9e-9 |
| AT | 298 | 0.692 | 0.661 | 27.5 % | 6.5e-9 / 1.2e-8 |
| C1 | 1,406 | 0.789 | 0.747 | 19.4 % | 7.2e-9 / 1.0e-8 |
| AU | 2,544 | 0.741 | 0.644 | 23.9 % | 8.9e-9 / 2.1e-8 |
| NZ | 1,590 | 0.980 | 0.975 | 1.4 % | 1.0e-8 / 2.2e-8 |
| G | 665 | 0.925 | 0.883 | 6.6 % | 4.8e-9 / 5.8e-9 |
| GE | 1,186 | 0.904 | 0.874 | 8.3 % | 6.2e-9 / 6.4e-9 |

The velocity rms is the W band's (1–10 mHz) rms in counts divided by the channel's stated sensitivity: a nominal
level to compare networks, not a calibrated spectrum. Other findings:

- **Off-nominal record rates** (section 5.1): on 14 of the 20 days, 1–16 AK channels a day; the largest slip 0.21 s.
- **Corrupt records:** GeoNet served 9 records whose data decode short (NZ, 4 days in 2023–2025, 1–5 a day); each is
  left out (its samples are gaps) and listed in the day's summary (`corrupt_records`).
- **EarthScope answered 504** (gateway time-out) on 4 first fetches and **429** (rate limit) on 7–8 fallback requests a
  day on season-8, and cut one response short; the downloader re-asks only what failed.
- **The fallback** found data on another channel for 6–21 stations a day of the 39–118 whose first channel had none.

### 5.5 Data-release latency

**What it rests on:** a live capture of the networks' public SeedLink servers on 2026-12-24 (rtserve.earthscope.org for
IU, II, US, AK, AT, C1; geofon.gfz.de for GE; rtserve.resif.fr for G; link.geonet.org.nz for NZ; seis-pub.ga.gov.au
for AU), one hour each, every chosen W- and P-band stream: each packet's arrival time on the box (clock disciplined by
chrony to the AWS time service, offsets of 1–2 µs) against its first and last sample times. The first two minutes of each
stream are skipped (the server's buffer). Captured 01:37–02:45 UTC from season-9 (AU, NZ, G, GE) and 01:54–02:53 UTC
from season-8 (EarthScope's networks; it connected on the first try this time). The streams are those
`choose_channels` picks at the capture time from the station book; "chosen" below counts them, "heard" those that
sent packets after the first two minutes. Spans and delays are per-stream medians; the columns give their median
over a network's streams and the 5th–95th percentile range; jitter is the median over streams of each stream's
95th-percentile minus median delay.

| Network | Server | W heard / chosen | W packet span (s) | W delay (s) | W jitter (s) | P heard / chosen | P packet span (s) | P delay (s) | P jitter (s) |
|---|---|---|---|---|---|---|---|---|---|
| IU | rtserve.earthscope.org | 54/68 | 210 (171–279) | 25.2 (24.1–115) | 1.4 | 54/68 | 11 (5–17) | 5.7 (4.5–13.4) | 1.6 |
| II | rtserve.earthscope.org | 36/44 | 210 (190–308) | **651 (567–691)** | 101 | 36/44 | 10 (7–18) | 15.5 (10.7–36.0) | 3.1 |
| US | rtserve.earthscope.org | 41/45 | 273 (214–328) | 24.5 (22.6–25.4) | 1.5 | 39/45 | 7 (4–16) | 4.7 (4.1–5.7) | 1.9 |
| AK | rtserve.earthscope.org | 123/205 | 228 (206–315) | 54.0 (20.3–115) | 27.9 | 123/205 | 11 (5–13) | 11.9 (2.2–41.2) | 8.5 |
| AT | rtserve.earthscope.org | 2/17 | 8 (8–8) | 2.2 (2.1–2.2) | 0.5 | 3/17 | 8 (8–8) | 2.2 (2.1–7.0) | 0.4 |
| C1 | rtserve.earthscope.org | 60/73 | 330 (223–721) | 21.0 (17.2–22.2) | 0.5 | 60/73 | 11 (7–17) | 2.1 (1.8–2.8) | 0.7 |
| AU | seis-pub.ga.gov.au | 129/141 | 10 (4–12) | 2.1 (1.0–83.4) | 0.5 | 129/141 | 10 (4–12) | 2.1 (1.0–83.4) | 0.5 |
| NZ | link.geonet.org.nz | 109/113 | 216 (206–367) | 63.2 (20.1–63.9) | 0.8 | 110/113 | 4 (3–6) | 1.6 (1.6–2.6) | 0.5 |
| G | rtserve.resif.fr | 24/32 | 207 (4–334) | 22.4 (21.0–68.9) | 0.9 | 23/32 | 15 (4–21) | 3.4 (2.4–39.0) | 0.9 |
| GE | geofon.gfz.de | 44/59 | 235 (19–353) | 22.6 (3.3–31.3) | 0.4 | 45/59 | 21 (10–27) | 4.0 (2.3–11.7) | 0.5 |

What it shows:

- **The W band arrives in 3.5–5.5-minute packets.** A 1 sample/s LHZ stream fills a miniSEED record in 206–330 s,
  and a record is sent only when full, so the newest W-band data a desk holds are on average half a span plus the
  delay old. AU (no LHZ; its W band is decimated BHZ/HHZ) and AT come in 8–10 s packets.
- **II's LHZ comes about 11 minutes late** (median delay 651 s on top of its 210 s packets), while its BHZ arrives in
  16 s: at 1,200 s after an origin an II station's W band reaches only to about 350–550 s.
- **The P band** (BHZ/HHZ, 20–100 samples/s) comes in 3–27 s packets with 1.6–16 s delays.
- **Not every archived station is live:** 1,095 of the 1,417 chosen streams were heard (W 622 of 797, P 622 of 797);
  of the W-band streams, AT sent 2 of 17 and AK 123 of 205. GEOFON refused 3 stations outright ("station not accepted").
- **Within a stream the delay is steady** (jitter median 0.4–3 s) except II's LHZ (101 s) and AK (28 s W, 8.5 s P).

**The model** (`realnoise.StreamLatency`, `draw_stream_latency`; data in `data/v3/seismic/latency.json`, SHA-256
`86e57aa2…e3d1`, which keeps each heard stream's median span and delay as a pair). Each stream of an episode (station ×
band) draws one pair uniformly from its network and band's captured pairs, and a packet phase φ uniform in [0, span):
at desk time t the stream holds its samples up to φ + ⌊(t − delay − φ)/span⌋ · span. The draws are fixed functions of
the episode's seed, so the released record is a fixed function of the episode and the oracle sees what the agent sees.
What it leaves out: the within-stream jitter (each stream keeps its median delay; AK's and II's jitter are the only
large ones); live-only outages (stations not heard live, decision T7); and the change of latency between the real day
(2016–2025) and the capture (2026).

### 5.6 Licences and pins

Checked against primary sources on 2026-12-24 (DataCite records, the networks' and data centres' own pages). Two
findings change seismic.md's table (section 4): **CN's terms conflict**, and **NZ stays CC BY 3.0 New Zealand**.

| Network | DOI | Terms found | Use here |
|---|---|---|---|
| IU | 10.7914/SN/IU | none on the DOI (DataCite `rightsList` empty); EarthScope's default for undeclared data, CC BY 4.0; USGS-produced data are US public domain | yes, credited |
| II | 10.7914/SN/II | none on the DOI; EarthScope-operated (Project IDA), so CC BY 4.0 under EarthScope's data-licence letter (June 2025) | yes, credited |
| US | 10.7914/SN/US | none on the DOI; EarthScope default CC BY 4.0; USGS public domain | yes, credited |
| AK | 10.7914/SN/AK | none on the DOI or on the Alaska Earthquake Center's citation page; EarthScope default CC BY 4.0 | yes, with AEC's citation and acknowledgement |
| AT | 10.7914/SN/AT | none on the DOI; NOAA data are US public domain (NCEI policy); EarthScope default CC BY 4.0 | yes; never presented as official NOAA products |
| C1 | 10.7914/SN/C1 | none anywhere (DOI, FDSN page, CSN pages); only EarthScope's default CC BY 4.0 covers it | yes, credited (weakest footing of the open set) |
| AU | 10.26186/144675 | CC BY 4.0 (DataCite; Geoscience Australia's catalogue record) | yes |
| NZ | 10.21420/G19Y-9D40 | the DOI states none; GeoNet's data policy: CC BY 3.0 New Zealand | yes, credited under 3.0 NZ with GeoNet's acknowledgement |
| G | 10.18715/GEOSCOPE.G | CC BY 4.0 (DataCite; GEOSCOPE's page, not restricted) | yes |
| GE | 10.14470/TR560404 | CC BY 4.0 (DataCite; GEOFON's network page); the 21 GEOFON-BMKG stations "not currently available outside GFZ" | yes, without those stations |
| CN | 10.7914/SN/CN | **conflict:** DataCite says CC BY 4.0 (record updated 2025-07-15); NRCan's own distribution policy says users "agree not to redistribute it further", and its End-User Agreement for Digital Data, Art. 6, forbids distributing or sublicensing the data without written consent | **held back**: not downloaded (decision T1) |

EarthScope's default rests on two pages: docs.earthscope.org ("When no license has been declared by the owner, the
facility distributes the data with a license of CC-BY-4.0", written for its open-data bucket) and the EarthScope data
licence letter of 12 June 2025 hosted on unavco.org ("all data originating from EarthScope operated facilities will be
licensed under ... CC BY 4.0"; a more restrictive owner licence still applies). Redistributors must keep the CC BY 4.0
licence and credit both the network owner and the NSF NGF operated by EarthScope.

**Pins.** Every downloaded file is pinned in its day's manifest (`manifest_<D>.json`, `manifest_<D>_fallback.json`):
the request URL, the POST body's SHA-256, the HTTP status, bytes and the file's SHA-256, the User-Agent, and the
channel choice; the station book pins each StationXML file the same way. Everything the pilot produced is in the
project's bucket under `v3seis/noise_pilot/` (89 files, 89.1 GB: the book and its StationXML, one tar per real day of
the downloaded miniSEED with its manifests, the extracted noise and its per-day summary, the latency capture) and the
round trip under `v3seis/tools_rt/`; `data/v3/seismic/noise_pilot.json` lists every key with its size and SHA-256 as
uploaded. The networks' citations go with any release of these files: the network DOIs above, AEC's citation and
acknowledgement for AK, GeoNet's acknowledgement for NZ, GEOFON's citation for GE, and for EarthScope-distributed data
both the network owners and the NSF NGF operated by EarthScope.

## 6. Licences of the tools

| Program | Pin | Licence (file, SHA-256) | Use |
|---|---|---|---|
| ga-wphase | commit 82d01638e197336fbfab8b4182ffbd015a419c85 (0.3.14) | GPL-2 text in `LICENSE` (`d8c320ff…0388`); `pyproject.toml` says MIT (`2757f8fb…0a21`); bundled libtau notes LGPL (`wphase/psi/libtau.txt`, `bca61df0…c542`) | separate program (`wphase_runner.py`, run with `python -I`) |
| Mineos | commit 26f842db | GPL-2 or later (`COPYING`, `32b1062f…1670`); model `prem_ocean.txt` `1717c914…03bb` | separate program, builds the database |
| ga-wphase's test events | `ga-wphase` test datasets tarball `985d454f…2bf3` | as ga-wphase | the 12-event check only |
| Pyrocko | 2026.11.20 | GPL-3 | separate program (`v3_seis_rt_pyrocko.py`), round-trip records only |
| ObsPy | 1.5.2 | LGPL-3 | library (TauP, miniSEED, StationXML, SeedLink) |

`wphase_runner.py` and `v3_seis_rt_pyrocko.py` are Apache-2.0 files that import GPL programs and are run only as
separate programs; nothing else in the repository imports them (decision T5).

## 7. Box-hours

Two c7i.16xlarge boxes (32 cores each), started and stopped on 2026-12-24 (UTC):

| Box | Up | Hours | Work |
|---|---|---|---|
| season-8 | 00:58–05:46 | 4.8 | ga-wphase and Mineos build, the Mineos database, the 12-event check, the round trip at 30–80 km, the station book, the EarthScope latency capture, pilot days 2021–2025, the shallow round trip at 16–25 km |
| season-9 | 01:14–05:40 | 4.4 | the database rebuilt (same SHA-256), the round trip at 31–71 km, the station book, the four other latency captures, pilot days 2016–2020, the store-rebuild check, the shallow round trip at 4–13 km |

9.2 box-hours in all. Uploads went to the bucket as presigned PUTs from the boxes and copies from the workstation;
nothing was deleted there.

## 8. Open problems

1. **Shallow sources were round-tripped on a rebuilt store**, not on the v1.1 build's own fomosto stores (which sit on
   the rebuild boxes); the rebuild is exact (section 4.1) but the depths 5, 6, 8, 9, … (stores k05 and k06) were not
   run.
2. **Mwp on real P waves** waits for the 5 samples/s P-window store (another stream's pilot).
3. **EarthScope's SeedLink server** refused connections from season-9 after its first large stream negotiation (TCP
   time-outs for at least 20 minutes); the capture ran from season-8, which connected at once. A repeat survey
   should ask fewer streams per connection or agree it with EarthScope. EarthScope's dataselect also answered HTTP 429
   (rate limit) to 7–8 fallback requests a day on season-8 and cut one response short; the downloader now retries
   both (section 5.4).
4. **Archive availability is not real-time availability:** the archive holds data backfilled after outages, so the
   pilot's gaps understate what a desk saw live (decision T7 B is the only measure of it here).
5. **ga-wphase's licence metadata** (GPL-2 text, MIT in `pyproject.toml`) is unchanged; to raise with its authors.
6. **ObsPy is not a declared dependency** of the package; the tools that need it (arrivals, the W-phase job writer,
   the downloader) import it lazily and their tests skip without it. An optional dependency group is a one-line
   change to `pyproject.toml`, left to whoever owns it.
7. **AU's archive at EarthScope is incomplete, and some open station epochs are dead.** AU has no data at EarthScope
   on 24 % of its station-days in the pilot (31 % in 2016–2020, 18 % in 2021–2025). Three of those stations (BN2S,
   GLAD, CORO) have no EarthScope data on their chosen channel (00.HHZ) on any of six dates from 2016 to 2025 (their
   only candidate on 2020-11-13), yet all three were heard live on GA's SeedLink server (on 00.BHZ, in 2026): their
   data reach Geoscience Australia but not EarthScope's archive, so these "outages" are a data-centre gap. Others
   (C1.AY01, AK.BAGL) have data in 2016 and none from 2018 on while their metadata epochs stay open: dead stations
   that a desk reading the same metadata would also find silent. Neither was fixed here (decision T8).

## 9. Decisions for the maintainer

T1. **CN (Canadian National Seismograph Network).** Its DOI record says CC BY 4.0; NRCan's own distribution policy and
End-User Agreement forbid redistribution without written consent. (A) Leave CN out until Earthquakes Canada confirms
in writing that CC BY 4.0 governs derived noise segments; (B) use CN under the DOI's CC BY 4.0 now; (C) use CN's
archive copy at EarthScope under EarthScope's terms. *Recommend A* (the more restrictive owner terms still apply under
EarthScope's letter, so C does not escape them); CN adds 150–230 stations, mostly in Canada, outside the six zones'
nearest distances.

T2. **How much real noise to build.** Measured over the pilot: 3.8 GB downloaded and 0.66 GB kept per real day at
614–843 stations, about 15 minutes per day per box with both boxes downloading (section 5.3). (A) Every anchor day of
V2's pool (365 days): about 1.4 TB downloaded and 240 GB kept, about 90 box-hours (45 hours on two boxes), spread
over days so as not to load EarthScope; (B) one anchor day per block (73 days): about 280 GB and 48 GB, 18 box-hours,
with a seismic episode drawn on its block's first anchor day; (C) every anchor day for the W band and one per block
for the P band (the W band is 17 % of what is kept; its own download was not measured). *Recommend A* for realism
(the DART, gauge and seismic records of an episode share its real day), started now on two boxes at the measured
rate; B if the download must finish sooner. The 20 pilot days count towards either.

T3. **Which stations an episode uses.** (A) Every usable station with data that day (600–840; the agent's tools and
the oracle see the same set); (B) a fixed subset of about 100–150 well-spread stations (the oracle cost in seismic.md,
6, assumes 100); (C) every station for the agent, a subset for the oracle's likelihood. *Recommend B* with the set
chosen by a fixed rule (azimuth and distance coverage per zone, LHZ first): C breaks the oracle's exactness, and A
multiplies the oracle's cost by 6–8; this belongs with the oracle's likelihood design.

T4. **Mwp's Whitmore correction.** (A) (Mwp − 1.03)/0.843 as Hirshorn et al. 2019 give PTWC's practice; (B) /0.83 as
Kanjo et al. 2006 quote. *Recommend A* (implemented); the difference is 0.01 at Mwp 8.

T5. **Apache-2.0 files that import GPL programs** (`wphase_runner.py` imports ga-wphase, GPL-2 or later;
`v3_seis_rt_pyrocko.py` imports Pyrocko, GPL-3). (A) Keep them Apache-2.0 in the repository, run only as separate
programs, with a note in the licence file that the combination at run time is GPL-3 (Apache-2.0 is GPL-3-compatible);
(B) license these two files GPL-3-or-later and mark them so; (C) move them to a separate tools repository.
*Recommend A*.

T6. **ga-wphase's centroid grid never contains the hypocentre** (section 4.1: a 26–31 km floor on the centroid error).
(A) Keep ga-wphase as Geoscience Australia runs it, and report the asymmetry to its authors; (B) patch the grid in the
runner (symmetric about the hypocentre); (C) both: keep A as the agent's tool, run B as a check. *Recommend A*: the
agent's tool should behave as the operational code does, and the model-error term absorbs it.

T7. **Latency.** (A) The live capture's packet spans and delays (section 5.5), applied to every real day; (B) A plus
the live feed's station coverage as extra outages (the archived streams not heard live: 322 of 1,417, 23 %; of the W
streams, AT 15 of 17 and AK 82 of 205), drawn per network at the measured rate; (C) no latency (samples released at
their own time). *Recommend A*; B mixes 2026's real-time coverage into 2016–2025 days, and C hands the agent W-phase
data minutes before any desk had them.

T8. **AU's missing archive** (open problem 7). (A) Fetch AU from Geoscience Australia's own archive where EarthScope
has nothing (to be found and its terms checked; CC BY 4.0 per the DOI), then re-extract; (B) drop from the book the AU
stations EarthScope never holds, so they are neither used nor counted as outages; (C) keep them as outages. *Recommend
A*, with B until it is done: C keeps 24 % of AU's station-days silent, at least some of them for a reason no desk had. Dead
epochs elsewhere (C1, AK) stay as they are: a desk reading the same metadata found them silent too.

T9. **The tool's error in the model-error term** (section 4.1; seismic.md, 5). (A) Fit the tool's Mww error with depth
(≤ 25 km, > 25 km) and mechanism class as covariates from the 3,420 round-trip jobs; (B) one distribution from all
jobs; (C) the shallow spread (sd 0.067) everywhere. *Recommend A*: the bias runs from −0.035 (thrusts) to +0.057
(shallow normal faults) and the spread from 0.017 to 0.084, so one number misstates both; the oracle's posterior holds
depth and mechanism, so it can use them.
