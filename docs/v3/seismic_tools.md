# The seismic desk's tools and real noise (V3 M8): design and results (draft, 2026-12-26)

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
| `src/tsunamisim_v3/seismic/tools/clip.py` | the clipped-sample rule (0.98 of full scale) and the desk's not-used lines |
| `src/tsunamisim_v3/seismic/realnoise.py` | real days, channel choice, decimation, availability, response test, latency |
| `scripts/v3_seis_rt_pyrocko.py` | round-trip records: Pyrocko's engine on the fomosto W-phase store (separate program) |
| `scripts/v3_seis_npy2store.py` | a fomosto store rebuilt from the store build's exported arrays (separate program) |
| `scripts/v3_seis_roundtrip.py` | round trip: cases, the W-phase jobs, the report |
| `scripts/v3_seis_tool_error.py` | the tool's Mww error by depth and mechanism class (decision T9 A) |
| `scripts/v3_fetch_seisnoise.py` | station book, downloads of real days, fallbacks, status, noise extraction, SeedLink latency |
| `scripts/v3_seis_stations.py` | the fixed station set by its rule (decision T3 B) |
| `scripts/v3_seis_pcheck.py` | Mwp and the picker on the P-window store's records (section 3.1) |
| `scripts/v3_seis_tools_world.py` | the tools on the world's own records (decision T13 A, section 3.2) |
| `scripts/v3_seis_mwp_real.py` | Mwp and the picker on real earthquakes (section 3.3) |
| `tests/test_v3_seis_tools.py` | 50 tests (6 skip without ObsPy) |

Data, all listed in `data/v3/manifest.json`, in `data/v3/seismic/`: `latency.json` (the latency model, section 5.5),
`noise_pilot.json` (pins of the pilot and round-trip files in the bucket, section 5.6), `noise_full.json` (pins of the
full build's files and the index of every real day held, section 5.7), `stations_v1.json` (the fixed station set,
section 5.8), `tool_error.json` (the tool's error by depth and mechanism, section 4.2), `mwp_picker_check.json`
(Mwp and the picker on the P-window store, section 3.1), `tools_world_t13.json` (the tools on the world's own
records, section 3.2), `mwp_real.json` (Mwp on real earthquakes, section 3.3), `fullscale_v3.json` (each broadband
channel's full scale by day, section 5.10) and `strongmotion_v31.json` (the strong-motion channels and their noise,
for V3.1, section 5.10).

Every tool is a fixed function of the waveforms released at the call: it never reads a sample after the release time,
and the same call on the same data gives the same answer (checked byte for byte for the W-phase tool, section 4).

## 1. Predicted arrivals

`predicted_arrivals(lat, lon, depth_km, stations)`: TauP (ObsPy 1.5.2, LGPL-3, used as a library) on iasp91, phases
P, p, pP, sP, PcP, PP, S, s, ScS, SS, with the great-circle distance and azimuth (spherical, ObsPy's
`locations2degrees`). The upgoing p and s were added on 2026-12-25 (`v3arr-2`): near a deep source iasp91 names the
first arrival p and has no P (5° from 60 km; section 3.1). The hypocentre the agent passes is its own; the tool knows
nothing else. The world's stores use their own Earth models, so the tool's P differs from the records' (section 3.1:
the P-window store's P is 1–2.6 s earlier); the mismatch is deliberate (decided 2026-12-24).

## 2. Picks

`pick_p(trace, t0, dt, search, t_release)`: a causal band-pass (0.5–2 Hz, Butterworth order 4, restarted at each
gap-free run), the STA/LTA ratio of the squared trace with trailing windows (2 s / 60 s), a trigger at the first sample
in the search window with ratio ≥ 6 (`v3pick-2`, decision T12 A, 2026-12-26; `v3pick-1` used 4, which fires on
noise alone in a third of the search windows: section 3.1), and the onset refined by the Akaike information criterion of the raw trace in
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

Its test on the P-window store's records is section 3.1. The Whitmore coefficient is 0.843 in Hirshorn et al. 2019
and 0.83 in Kanjo et al. 2006 (decision T4, A).

### 3.1 Mwp and the picker on the P-window store (2026-12-25)

**What was run** (`scripts/v3_seis_pcheck.py`; the summary is `data/v3/seismic/mwp_picker_check.json`, every record's
result is in the bucket under `v3seis/tools_pcheck/`). The P-window store v1 (`v3seis/pstore_v1/`, built by the
P-store stream: per source depth a float32 array of 551 distances × the 4 vertical elastic10 traces × 3,300 samples at
5 samples/s, each node's trace starting at P − 60 s, its start time and P in the build's sidecar; every file read here
was checked against the sidecar's SHA-256), read at its own nodes (no interpolation): depths 5, 15, 25, 40 and 60 km;
distances 5–90° every 5°; eight azimuths 22.5–337.5° every 45° (none on a nodal plane); a 20° thrust (rake 90), a
vertical strike-slip and a 45° normal fault; Mw 6.5, 7.0, 7.5, 8.0, 8.5 and 9.0, each a point source with a triangular
moment rate of the GCMT half-duration (4.4 s at Mw 6.5, 24.5 s at 8.0, 77 s at 9.0), as the W-phase round trip uses:
12,960 records. A record is the node's vertical step response with store.py's P window applied (as the world's
synthesis applies it), times M0, convolved with the moment rate and differenced to ground velocity, from P − 420 s
(zeros before the store's window) to P + 600 s. With noise, a real P-band record of 2016-02-18 (614 stations; counts
divided by the channel's sensitivity; each record its own 17-minute segment, none reused) is added. The picker
searches iasp91's first P ± 30 s (what the agent would predict); Mwp takes the store's P as the onset (and, again,
the pick), its window ending at iasp91's S or P + 120 s. About 40 s per run on one box.

**The store's P against iasp91's:** earlier by 2.6 s (median) at 5–14°, 1.4 s at 15–29° and 1.05 s at 30–90° (the
store's ak135 without its ocean, an 18 km crust).

**Mwp.** The network value (mean of the station Mwp at 15–90°) minus the true Mw, median over the 15 sources of each
Mw (5 depths × 3 mechanisms), with the range:

| Mw | No noise, all 128 stations | Whitmore | Real noise (SNR > 5): stations kept | Mean | Whitmore |
|---|---|---|---|---|---|
| 6.5 | +0.16 [+0.04, +0.25] | +0.17 | 4–31 | +0.32 [+0.21, +0.53] | +0.37 |
| 7.0 | +0.12 [−0.03, +0.17] | +0.22 | 12–53 | +0.21 [+0.07, +0.37] | +0.33 |
| 7.5 | +0.03 [−0.09, +0.16] | +0.22 | 14–72 | +0.11 [−0.04, +0.27] | +0.31 |
| 8.0 | −0.01 [−0.14, +0.14] | +0.26 | 28–85 | +0.04 [−0.12, +0.24] | +0.31 |
| 8.5 | −0.04 [−0.19, +0.10] | +0.31 | 37–100 | −0.02 [−0.15, +0.21] | +0.34 |
| 9.0 | −0.17 [−0.30, 0.00] | +0.26 | 34–88 | −0.14 [−0.24, +0.11] | +0.29 |

- The uncorrected Mwp saturates as it should, but less than on real quakes: these point sources lose 0.3 magnitude
  units from Mw 6.5 to 9.0, where the Whitmore relation (fitted to real quakes) assumes about 0.4 (Mwp 6.51 at Mw 6.5,
  8.62 at 9.0). So the Whitmore correction removes a saturation these records barely have and leaves Mwp 0.2–0.3 high
  at every magnitude.
- By mechanism (no noise): thrusts read lowest (−0.29 at Mw 9, −0.13 at 8.0), strike-slips highest (+0.16 at
  6.5–7.5); depth moves the value by at most 0.06.
- With noise, the SNR test keeps the stations near the radiation maxima, so small events read higher (+0.32 at
  Mw 6.5). Taking the pick as the onset instead of the store's P changes the network values by at most 0.02.
- Station values (no noise, Mw 7.0): +0.31 (median) at 5–14°, +0.26 at 15–29°, +0.17 at 30–59°, +0.05 at 60–90°: the
  formula's plain r leaves a distance trend, as in operational use.

**The picker.**

- **The store's pre-P numerical content makes the picker fire before P on large regional records.** The store's
  traces carry signal before P: the fourth vertical trace (G9) a slow drift of 4–20 % of its post-P peak
  (displacement), the other three a near-Nyquist alternation (its first difference up to 35 % of the post-P one at 5°,
  1–2 % beyond 30°). store.py's P window removes it before P − 60 s and tapers it in to P − 40 s, so the records keep
  it from P − 40 s to P: without noise, its peak velocity is a median 19 % (up to 90 %) of the first 20 s of P at 5–9°
  for Mw 9 and 7.7 % for Mw 8, against under 0.1 % beyond 15° for Mw ≤ 7. With real noise, at 5–14° the picker fires
  more than 2 s before P on 58 % of the records (66 % for Mw ≥ 8, whose median pick is 10 s early); zeroing each
  synthetic before P − 1 s brings that to 18 %, the rate at which the noise alone fires in the same windows. At
  15–29° the share falls from 29 % to 17 %, beyond 30° from 20 % to 18–19 %. Real records hold nothing before P; these
  give large regional events a precursor up to 40 s early. The defect is the world's, not the picker's (decision T11).
- **False triggers on real noise.** At `v3pick-1`'s threshold (STA/LTA ≥ 4) the noise alone fires in 30–33 % of the
  60 s search windows (15–18 % before P − 2 s); at 6, in 3–5 %; at 10, in 1 % or fewer. With the pre-P content cut,
  threshold 6 picks within 1 s of the store's P on 87 % of the records at 5–14° (75 % at threshold 4), 72 % at
  15–29° (63 %), 52 % at 30–59° (49 %) and 41 % at 60–90° (39 %), but picks fewer small distant events (Mw ≤ 7 at
  60–90°: 40 % picked against 65 %) (decision T12).
- **Onsets.** Where the picker takes P, the AIC onset is a median 0.2–0.3 s before the store's P at 30–90° and
  0.4–0.8 s before it at 5–29° (the last second before P, which the cut keeps, holds the same numerical content).

**Not tested here:** the world's own sources (finite faults with rupture propagation and rise time, synth.py), whose
longer and rougher moment rates should saturate Mwp more than these point sources (decision T13; done in section 3.2,
which also finds that the "0.2–0.3 high" above came from taking the store's first P as the onset); more than one noise
day; records with the outages and latency of section 5.

### 3.2 The tools on the world's own records (decision T13 A, 2026-12-26)

`scripts/v3_seis_tools_world.py` writes the desk's records as the generator does, with the generator's code of
`origin/v3-seis-lik` at a5d74d9b (C9 B: the P window's 2 s lead and 2 s taper in both bands, `seis-pwindow-3` and
`seis-config-2`; the book's responses as causal bilinear filters, `seis-instr-1`), and runs the picker, Mwp and the
W-phase tool on them. One run (`f1`, on season-8):

- 48 rows of zone `kuril_kamchatka_r14` (1,204 unit sources), 8 in each 0.3-wide Mw bin from 7.5 to 9.29: the world's
  finite faults (rupture propagation and rise time, `synth.row_synthetic`).
- The 85 stations of the fixed set (section 5.8) within 5–90° of every unit of the zone.
- Real noise of the 12 real days held on the box (one per row in turn: 2016-05-17, 2017-03-07, 2017-11-04,
  2018-07-12, 2019-06-03, 2020-01-02, 2020-12-14, 2021-07-17, 2022-08-11, 2023-03-02, 2023-11-16, 2024-10-02; every
  file checked against `noise_full.json`), a uniform origin in the day, the noise model fitted on what is released by
  the origin and continued after it, the real record's own gaps kept. 166 of the 4,080 station-rows have no data
  before the origin on their day (real outages) and give no record.
- Counts through each channel's response from the book at that day (velocity-input epochs only), the station laws
  and the shared event error as the likelihood draws them, the W band low-passed at 10 mHz (zero phase).
- The P band from the origin to the end of its window (`--p-span origin`), as section 10 asks of the generator.
- The picker at `v3pick-2` (threshold 6), searching iasp91's first P ± 30 s; Mwp per station with the pick as the onset
  and, for comparison, with the record's own onset (the earliest patch onset plus the P store's first P at that
  patch's node, shifted by the station's and the event's τ); the W-phase tool on the W band's verticals with the
  catalogue hypocentre at 1,200 s and 7,200 s after the origin.
- Two variants: **world** (all of the above) and **clean** (the same records with A = 1, no shift, no event error, no
  noise). Two more runs change one thing each: `f2_window` releases the P band only inside its window, as
  `v3_seis_lik_bench.py` builds it; `f0_lead10` uses the old 10 s lead and 5 s taper (no W-phase in either).

Results in `data/v3/seismic/tools_world_t13.json`.

**Early picks are gone.** On the world records 3,874 of 3,902 traces are picked; of the picks, 58 (1.5 %) are more
than 2 s before the onset, 161 (4.2 %) more than 2 s after and 2,985 (77 %) within 1 s; the median pick is 0.60 s before the onset (5 %:
1.36 s before; 95 %: 0.83 s after). At 5–15° none is early (median 1.1 s before the onset), at 15–30° 4 of 516, at
30–90° 54 of 3,280 (1.6 %). With the old 10 s lead
(`f0_lead10`) 1,697 (44 %) are early and the median pick moves to 0.98 s before. The precursor of section 3.1 was the
long lead; C9 B removes it. The clean variant's picks are not a test of the picker: with no noise the first non-zero
sample is the start of the taper, 1.7 s before the onset, and the picker takes it on every trace.

**Mwp reads low, not high.** Network Mwp at 15–90° minus the row's Mw:

| Mw | pick as onset, Whitmore | uncorrected | record's onset, Whitmore | real desk, pick, Whitmore (3.3) |
|---|---|---|---|---|
| 7.5–7.8 | −0.07 (sd 0.06) | −0.23 | +0.27 (0.14) | +0.02 (22 events) |
| 7.8–8.1 | −0.22 (0.11) | −0.40 | +0.01 | −0.05 (9) |
| 8.1–8.4 | −0.37 (0.25) | −0.57 | −0.29 | −0.16 (5) |
| 8.4–8.7 | −0.54 (0.16) | −0.77 | −0.48 | −0.42 (1) |
| 8.7–9.0 | −0.67 (0.18) | −0.93 | −0.65 | −0.57 (3, Mw 8.7–9.4) |
| 9.0–9.4 | −0.66 (0.19) | −0.96 | −0.63 | |

About 78 stations enter each network value. The clean variant gives the same values within 0.05, and removing the
station amplitude draws changes them by at most 0.04: the noise and the laws do not move Mwp; the sources do. The
world's finite faults saturate Mwp much more than the point sources of section 3.1 (−0.96 uncorrected at Mw 9.0–9.4
against −0.17 there), as decision T13 expected; the Whitmore correction then leaves them low.

The record's onset reads 0.2–0.35 higher than the pick below Mw 8.1. Its cause, measured on single traces: the
store's P arrives emergent, with displacement already 3–10 % of its peak at the stated
first P, on the raw store as well, so it is not the window. Integrating from that time cuts off the first part of
the pulse, and the later lobes of opposite sign then make |∫∫u| larger. Starting 1.7 s or 5 s before the pick gives
the pick's value. A desk integrates from its pick, so the pick column is what the agent's Mwp will read. Section 3.1's
"0.2–0.3 high" used the store's first P as the onset and is the same artefact.

With the P band only inside its window (`f2_window`) Mwp fails at every station: the 300 s baseline before P − 60 s
and the SNR window from P − 120 s lie before the window, where the band is blank ("outage or no data around P",
"... in the baseline"). The generator must release the P band continuously, as section 10 says.

**Is this what a real desk would see?** Section 3.3 runs the same formula on real earthquakes. Below Mw 8.4 the
world reads 0.1–0.2 lower than the real desk; at Mw 8.4 and above both read 0.4–0.7 low, the world by about 0.1
more (on 4 real events). So the agent's Mwp underestimates great earthquakes about as a real desk's does, and reads
0.1–0.2 too low at Mw 7.5–8.4. Disclosed, not tuned: the correction is PTWC's published one (decision T4) and stays.

**W-phase Mww** (minus the row's Mw; 48 runs per line, all succeeded):

| | 1,200 s | 7,200 s |
|---|---|---|
| clean | −0.16 (sd 0.16) | −0.14 (0.16) |
| world | −0.21 (0.16) | −0.17 (0.16) |
| world, by Mw 7.5–7.8 / 7.8–8.1 / 8.1–8.4 / 8.4–8.7 / 8.7–9.0 / 9.0–9.4 | −0.15 / −0.19 / −0.19 / −0.14 / −0.30 / −0.33 | −0.05 / −0.09 / −0.15 / −0.11 / −0.31 / −0.28 |

- The low-pass is not the cause. On 6 rows (one per bin, clean, 1,200 s / 7,200 s): −0.20 / −0.19 as released,
  −0.18 / −0.15 without the low-pass, −0.24 / −0.15 on the store's records with neither window nor low-pass.
- About half is the dip–moment trade-off of shallow thrusts. The rows' summed moment tensors dip 17° (median);
  ga-wphase finds them 3–6° steeper (median; mean 6–9°), and the long periods constrain M0 sin 2δ. Holding M0 sin 2δ
  fixed at the true dip brings the 7,200 s error against the summed tensor's Mw from −0.13 to −0.06 (median −0.02)
  on the clean records and from −0.16 to −0.09 (median −0.05) on the world's. The trade-off belongs to the method,
  so a real desk's Mww has it too; not measured here on real events.
- The rest comes from the largest ruptures (Mw ≥ 8.7: −0.2 to −0.33 even at 7,200 s); the summed tensor's Mw is only
  0.01 below the row's, so it is not the tensor sum. Not resolved; a candidate is the point-source inversion of a
  rupture several hundred km long at these periods.
- OL1 (ga-wphase's preliminary magnitude from P-wave amplitudes) reads 0.37–0.42 low at 1,200 s.
- Channels used: median 42 (world) and 60 (clean) at 1,200 s, 65 and 76 at 7,200 s, of 85 stations.

Phase 1's shallow thrust (point sources, −0.05 / −0.02) did not show the large-rupture part.

### 3.3 Mwp on real earthquakes (2026-12-26)

`scripts/v3_seis_mwp_real.py` asks the USGS catalogue for every earthquake of M ≥ 7.5 at depth ≤ 70 km in 2016–2025
(35) and of M ≥ 8.0 in 2010–2015 (7), fetches from FDSN the P-band channel of each station of the set at 5–90°
(`realnoise.choose_channels` at the origin; 600 s before to 1,800 s after it), decimates to 5 samples/s, divides by
the stated sensitivity, and runs the desk's picker (iasp91 P ± 30 s) and Mwp, with the pick and with iasp91's P as the
onset. Two events with another listed event in the 3 hours before are left out (us6000f53e, South Sandwich Islands,
M 8.1; usp000jhjb, the Wharton Basin M 8.2 aftershock). Results in `data/v3/seismic/mwp_real.json`.

Network Mwp at 15–90° minus the USGS magnitude (mostly Mww):

| Mw | events | Whitmore, iasp91 onset | Whitmore, pick | uncorrected (iasp91) | stations (median) |
|---|---|---|---|---|---|
| 7.5–7.8 | 22 | +0.00 (sd 0.09) | +0.02 (0.08) | −0.16 | 58 |
| 7.8–8.1 | 9 | −0.08 (0.14) | −0.05 (0.13) | −0.27 | 62 |
| 8.1–8.4 | 5 | −0.17 (0.12) | −0.16 (0.13) | −0.40 | 57 |
| 8.4–8.7 | 1 | −0.42 | −0.42 | −0.67 | 30 |
| 8.7–9.4 | 3 (Maule 2010, Tohoku 2011, Kamchatka 2025) | −0.60 (0.06) | −0.57 (0.06) | −0.87 | 19 |

- The Whitmore correction holds up to Mw 8 and leaves great earthquakes 0.4–0.6 low.
- Real picks are a median 1.5 s after iasp91's P (5 %: 2.7 s before; 95 %: 11 s after; 2,626 picks).
- The events before 2016 have few stations (Maule 6, Tohoku 19): the book holds only channels open in 2016–2025.
- On the world records the onset is a median 2.4 s after iasp91's P (5 %: 6.2 s before; 95 %: 12 s after).

## 4. The W-phase tool

`make_job(records, hypocentre, t_release, job_dir, gf_h5)` cuts every record at the release time, splits it at gaps,
and writes miniSEED (float64 or Steim-2) and StationXML (one poles-and-zeros stage, M/S → counts); `run_job` starts
`python -I wphase_runner.py job.json` with a clean environment (one BLAS thread); the runner calls ga-wphase's
`runwphase` on the local files (no FDSN client, no network, plots off) and writes ga-wphase's JSON result less its
wall-clock `CreationTime`; `summarise` returns OL1 (preliminary magnitude), OL2 and OL3 (moment tensor, M0, Mw, misfit,
depth, time delay, channels used), Mww, the centroid, nodal planes, quality and warnings.

**The runner's environment.** `run_job` gives the runner a fixed PATH (`/usr/bin:/bin:/usr/sbin:/sbin`, not the
caller's), its job directory as HOME, one BLAS thread, and no stdin. ObsPy's import runs `git rev-parse` to look up its
own version; in the model-audit dry run (2026-12-28) a git wrapper placed first on the caller's PATH waited
indefinitely there, and the runner hung until the desk's timeout (1,800 s), when the agent would have been told
"runner exit". The result does not depend on these settings: on four test jobs (all 138 stations at 25 minutes; the
same at 200 km depth; the 15 farthest stations; 94 stations at 60 minutes) `result.json` is byte-identical with the
old environment and the new one.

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

**Before the finished-window rule (note of 2026-12-30).** The round trip ran before `v3-desk-6` (4.3) and gave
ga-wphase every released sample. At the 1,200 s release only stations within about 46° of the epicentre have
finished their W windows (iasp91 P plus 15 s per degree), so the 1,200 s jobs include truncated windows that the desk
now leaves out. Their split above and in `tool_error.json`, and the cells that pool both releases, describe the tool
before the rule. Every window ends by about 2,130 s (at 90°), so the 7,200 s jobs are the tool as it runs now. No
code reads `tool_error.json` at run time: not the desk, not the oracle, and the agent never sees it. Rerunning the
1,200 s half (2,970 jobs) under the rule needs the round trip's W stores, which are on the boxes and in the bucket.

### 4.3 Finished windows only (desk `v3-desk-6`, 2026-12-30)

The tool inverts only the stations whose whole W-phase window has arrived. The window is the method's own: from the
first P arrival to P plus 15 s per degree of epicentral distance (Duputel, Rivera, Kanamori & Hayes 2012, GJI 190,
1243–1256), as ga-wphase cuts it. Both ends come from the hypocentre and origin time the agent passes in the call,
never from the truth. P comes from iasp91 at the agent's depth and distance (`tools/wphase.w_window_end`). A station
whose released record stops short of the end of its window is left out (`tools/wphase.split_ready`).

If fewer than 10 stations are ready, the tool runs nothing and takes 10 s of the agent's clock. It replies that it is
too early, how many stations are ready, and when the 10th window closes (`enough_windows_utc`). If fewer than 10
stations can be reached by P from that hypocentre at all, it says so. Every reply carries `stations_given` and
`stations_ready`. Ten is ga-wphase's own minimum number of fitting channels (`MINIMUM_FITTING_CHANNELS`, vertical
components only), so a run with fewer finished windows could not succeed anyway. In the check below, each of the
1,797 successful runs had at least 10 finished windows.

**Why.** Before this, the tool passed every released sample of every station to ga-wphase. In the minutes after the
first ComCat hypocentre, most windows were still open. On 200 world-7 episodes (option A's station set),
87 % of the first successes used more traces than had finished windows: median 13 used, 8 finished. The first
Mww read 0.34 below the true Mw, against 0.13 at 60 minutes. A desk running the method uses finished windows only.
Duputel et al. build their 22-minute data set that way, 5–50° from the epicentre. So the early low values came from
data the method would not use.

**The check.** The criteria were written before the 150 new runs. The data are the same 200 world-7 episodes and the
same runner (`wpx_200.py`, a scratch script). View A passes every released sample on option A's station set. View C
takes the same station set with the finished-window rule. Errors are Mww − true Mw (median, 95 % bootstrap interval
over episodes); "held" is the latest successful solution at or before that minute.

| | A (every released sample) | C (finished windows) |
|---|---|---|
| First success, minutes after origin | 14 [14, 15] | 17 [17, 17] |
| Delay C − A, minutes (paired) | | median 2 [2, 3], mean 2.5 [2.2, 2.8]; 5–95 %: 0 to 6 |
| Error at first success | −0.34 [−0.38, −0.31] | −0.14 [−0.18, −0.10] |
| Held at 20 min | −0.20 [−0.22, −0.16] (191 episodes) | −0.13 [−0.15, −0.09] (185) |
| At 30 min | −0.13 [−0.16, −0.11] | −0.12 [−0.14, −0.09] |
| Held at 45 min | −0.13 [−0.16, −0.11] | −0.12 [−0.14, −0.09] |
| At 60 min | −0.13 [−0.15, −0.11] | −0.13 [−0.15, −0.11] |
| At 60 min, against the official Mww | −0.12 [−0.15, −0.10] | −0.12 [−0.16, −0.10] |

The three criteria all hold:
1. C's median error at first success is within 0.05 of C's own 60-minute median: −0.138 against −0.131, 0.008
   apart. A paired bootstrap of the difference runs from −0.04 to +0.03.
2. Every episode that succeeds under A by minute 60 also succeeds under C: 200 of 200.
3. No new crash. C's non-solutions were runs before the first ComCat hypocentre, plain no-solutions, and 18 runs
   with no finished window.

So C became the tool's rule, as the coordinator's lead decision of 2026-12-30. In 7 episodes C succeeds earlier than
A, because A's run at that minute failed. Labels do not depend on the rule: the oracle never calls the W-phase tool.

**What remains: the 60-minute level.** The rule does not change it: 0.13 below the true Mw and 0.12 below the
official Mww. Most of it is the method's trade-off between dip and moment on shallow, gently dipping ruptures. At 60
minutes, the 200 view-A solutions find the shallower nodal plane 10.8° steeper than the true summed tensor's (27.8°
against 16.9°). Holding M0 sin 2δ at the true dip (as in 3.2) takes the error from −0.130 to −0.037 [−0.052, −0.024].
In the shallowest third (centroid above 20.2 km; true dip 10.7°) it goes from −0.215 to −0.056. Its rank correlation
with depth falls from 0.53 to 0.20. The remaining −0.04 is the size of the tool's own error on simulated point-source
thrusts in 4.2 (−0.032 and −0.035). That error comes from the two Earth models: the world's W store is QSSP on
ak135-f with an ocean, and the tool's database is Mineos on PREM with an ocean. Their W-window amplitudes differ by
0.81–1.13.

Decided 2026-12-30: the residual stays and is disclosed (`docs/v3/known-gaps.md`, "The desk's own W-phase reads
low"). A real desk's Earth model differs from the real Earth too, and the residual is small next to the method's own
trade-off. Removing it would touch the tool side only: rebuild the tool's Green's-function database on the world's
Earth model, then rerun 4.1, 4.2 and `tool_error.json`. No world file, label or oracle input would change.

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
  about one P-band sample, over a 27 h trace on the pilot days; up to 2.97 s on four AK channels over the 73 days,
  section 5.7).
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
so NZ requests carry 15 channels each (and are halved again when GeoNet still answers 413, section 5.7).

The full build's 53 days (section 5.7) match: 3.74 GB of tarred miniSEED and manifests a day (2.89–4.90 GB) and
0.66 GB kept; over all 73 days 0.56–0.78 GB is kept a day, 48.4 GB in all.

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
uploaded. The full build's files are under `v3seis/noise/`, pinned the same way in `noise_full.json`
(section 5.7). The networks' citations go with any release of these files: the network DOIs above, AEC's citation and
acknowledgement for AK, GeoNet's acknowledgement for NZ, GEOFON's citation for GE, and for EarthScope-distributed data
both the network owners and the NSF NGF operated by EarthScope.

### 5.7 The full build: one anchor day per block (decision T2 A, ended at T2 B)

**The plan** (T2 A) was the 345 anchor days the pilot did not take: first the first anchor day of the 53 other
blocks (T2 B's set), then the other four days of every block, alternating between the boxes. Same downloader,
settings and User-Agent as the pilot (at most two requests at a time per data centre per box; 429s and 5xx asked
again with back-off).

- **Per box, one day at a time:** fetch and fallback; then, in the background while the next day downloads, extract,
  pack the day's miniSEED and manifests into one tar (split into 2.4 GB parts above 4.6 GB, under S3's 5 GB single
  upload), record each file's size, SHA-256 and MD5, and delete the miniSEED. A day whose requests are not all
  answered (200, 204, 404) is fetched again, up to three times, keeping what is on disk, then left for a second pass.
- **Uploads:** the boxes cannot write to the bucket, so a controller on the workstation sent presigned PUT URLs every
  10 minutes for the files ready; the box uploaded them and counted a file only when S3 answered 200 with an ETag
  equal to its MD5, then deleted it locally (the day summaries stay on the box).
- **A watchdog** on each box stopped the box if the controller fell silent for two hours (the SSO session ending),
  so no box ran unattended.
- **GeoNet answered 413 to a 15-channel request** on 2016-07-11 (more channel-day files than it serves at once): the
  downloader now asks such a request again in halves, recursively, the manifest keeping the parts.
- **The boxes' unattended upgrades** restarted every running service at 01:09 on season-9 (needrestart), killing the
  k05 round trip; the apt timers were stopped for the rest of the run on both boxes (at run time only: a reboot
  restores them) and the round trip run again.

**EarthScope's daily limit ended T2 A.** The first session ran on both boxes from 2026-12-25 00:51 to 05:53 UTC
(22 days on season-8, 23 on season-9). From about 01:40 EarthScope's dataselect answered 429 with a Retry-After of
320–1,520 s, which paused each box 25–38 minutes an hour; at 05:20–05:50 it answered 429 with a Retry-After of
66,987 s (season-8) and 65,508 s (season-9), that is until about 00:00 UTC. By then each box had fetched 54.2 and
55.9 GB from EarthScope in about 4.4 hours of downloading (and 18.4 / 19.4 GB from GeoNet, 2.7 / 2.8 GB from RESIF,
3.8 / 3.8 GB from GEOFON): about 2.45 GB of EarthScope data per real day. Each box reached the limit after its own
55 GB, which looks like a limit per address; that was not tested further. The downloader capped its waits at 600 s,
so during the limit it asked again every 10 minutes; the pipelines were stopped at 05:51, and the downloader now
records a host whose Retry-After exceeds 600 s and sends it nothing before that time (`blocked_hosts.json`), the box
pipeline stopping with it. At about 55 GB per box per day, the 300 days still missing (about 2.45 GB from EarthScope
each) would have taken about seven days on two boxes, more than the three days allowed, so the build went to T2 B as
the task directed: the 8 first anchor days still missing were fetched after EarthScope's reset, in a second session
on 2026-12-26 02:38–03:42 UTC (117–715 s per day; one 504, no 429; 11.7 and 11.6 GB from EarthScope).

**What is held:** 73 real days, the first anchor day of every block (the 20 pilot days and 53 from this build),
2016-02-18 to 2025-12-26. The pool's 292 other anchor days are not held (`missing_days` in `noise_full.json`); until
they are, an episode takes its seismic noise from its block's first anchor day, up to four days from the day of its
DART and gauge records (decision T10). The 53 days are in the bucket under `v3seis/noise/`: 220 files, 233.6 GB
(the raw tars 198.4 GB, 3.74 GB a day, 2.89–4.90 GB, six days split into parts; the extracted noise 35.2 GB; the day
summaries 22.4 MB). Every file's ETag matched its MD5, and `data/v3/seismic/noise_full.json` pins each key with its
size and SHA-256 as uploaded and indexes all 73 days (the pilot's keys are pinned in `noise_pilot.json`). Every one of
the 73 day summaries on the workstation matches its pin. Times per day and box (both boxes at once): first fetch
117–1,843 s (median 462 s over the 22 days whose times the controller logged; the slow ones waited out EarthScope's
short 429s), extraction 131–316 s (median 164 s over the 73 days).

**Over the 73 days:** 614–843 stations a day (median 763); 0.56–0.78 GB kept a day (48.4 GB in all); the share of
stations with a full day of W-band samples 0.69–0.88 (mean 0.82); stations with no data 8.8–18.2 % a day (mean
12.7 %). By network (the P band's shares are within 0.008 of these):

| Network | Station-days | W samples present | Full day (≥ 99 %) | No data | No data by year, 2016 → 2025 |
|---|---|---|---|---|---|
| IU | 5,566 | 0.918 | 0.897 | 7.2 % | 3–5 % to 2019, 7–13 % from 2020 |
| II | 3,201 | 0.941 | 0.931 | 5.4 % | 3–6 %, 12 % in 2025 |
| US | 4,310 | 0.927 | 0.917 | 6.6 % | 1–2 % in 2016–18, rising to 10–12 % in 2022–25 |
| AK | 11,879 | 0.809 | 0.757 | 15.3 % | 7–21 % |
| AT | 1,082 | 0.722 | 0.693 | 25.3 % | 2–5 % in 2016–17, rising to 57 % in 2025 |
| C1 | 5,150 | 0.792 | 0.757 | 18.9 % | 15–25 % |
| AU | 9,293 | 0.740 | 0.665 | 24.1 % | 26–36 % to 2022, 9–13 % in 2023–25 |
| NZ | 5,795 | 0.982 | 0.975 | 1.5 % | 0–4 % |
| G | 2,425 | 0.928 | 0.889 | 6.4 % | 3–8 % |
| GE | 4,327 | 0.901 | 0.870 | 8.5 % | 6–13 % |

Other findings over the 73 days:

- **Corrupt records:** 16 records on 9 days whose data decode short (NZ 15, GE 1), each left out (its samples are
  gaps) and listed in its day's summary.
- **Larger timing slips than the pilot's:** four AK BHZ channels (KAI, FALS, HDA, SWD, on four days from 2016-07 to
  2017-04) slip 2.97 s at the end of their 27 h trace when laid at the nominal 50 Hz (about 31 ppm, inside the
  100 ppm tolerance of section 5.1), and AK.CCB 0.54 s (2021-03-31); every other channel slips 0.21 s or less. For
  noise the slip changes nothing that matters (it stretches the time base by 31 ppm); a real event inside such a
  record would sit up to 3 s off.

### 5.8 The fixed station set (decision T3 B)

Every episode uses one fixed set of stations, for the agent's tools and the oracle's likelihood alike. The set comes
from a stated rule (`scripts/v3_seis_stations.py`; every number below is a constant there), applied to the station
book and the day summaries of the 73 real days held (section 5.7):

1. **Up on a day:** a usable station (open network, not restricted) is up on a real day when both its bands hold at
   least 90 % of the day's samples and its W channel's epoch passes ga-wphase's response test (misfit ≤ 5 %). Its
   **availability** is its share of the real days it is up.
2. **Candidates:** availability ≥ 0.8.
3. **Cells:** for each of the 18 zone epicentres (V2's three unit-source bases in each of the six zones), epicentral
   distance 5–30°, 30–60° and 60–90° × twelve 30° azimuth sectors (W-phase reads 5–90°, the P window 30–90°).
4. **Coverage, LHZ first:** add, one at a time, the candidate that brings the most cells closer to two stations (a
   cell counts up to two), first among stations whose W channel is LHZ on every day they are up, then among the
   rest for cells the LHZ stations cannot reach. Ties go to the higher availability, then the station id.
5. **Spread:** while the set has fewer than 120 stations, add the candidate farthest from the set.

**The set** (`data/v3/seismic/stations_v1.json`): of 898 stations seen in the 73 day summaries, 442 are candidates.
The coverage stage alone chose **144 stations** (129 LHZ stations, then 15 others), more than the spread stage's 120,
so the spread stage added none. By network: IU 47, II 30, G 19, US 11, AK 9, AU 8, NZ 7, C1 7, GE 5, AT 1. The 15
without LHZ on every up day are AU's 8 (AU has no LHZ), G.AIS, G.DZM, G.TAOE, IU.BILL, IU.MACI, AT.SIT and GE.SUMG.
Their availability is 0.808 at the lowest (10th percentile 0.849, median 0.973). On each real day 127–143 of the 144
are up (5th percentile 130, median 137), and 489–512 of the 512 cells the set covers have a station up (median 506).
The same rule on the 20 pilot days alone also gave 144 stations, 128 of them the same.

Per epicentre (the three of each zone; cells: 36 per epicentre):

| Zone | Cells reachable by any station | Covered | Covered twice | Stations at 5–90° | at 30–90° |
|---|---|---|---|---|---|
| Aleutians | 32, 31, 31 | 30, 30, 29 | 21, 24, 25 | 92, 90, 86 | 75, 71, 66 |
| Cascadia | 29, 29, 31 | 28, 29, 31 | 22, 23, 23 | 86, 87, 88 | 67, 67, 65 |
| Japan Trench | 31, 32, 32 | 30, 30, 29 | 19, 22, 24 | 95, 93, 97 | 86, 85, 86 |
| Kuril–Kamchatka | 32, 34, 31 | 29, 32, 30 | 24, 25, 23 | 95, 96, 96 | 83, 80, 76 |
| Peru–Chile | 30, 28, 28 | 27, 24, 23 | 16, 17, 19 | 61, 59, 67 | 48, 49, 58 |
| Tonga–Kermadec | 29, 30, 28 | 28, 27, 26 | 22, 25, 21 | 71, 74, 86 | 53, 56, 69 |

"Reachable" counts cells holding any station that is up on at least one of the 73 days (548 of the 648); the set
covers every cell a candidate reaches (512) and 395 of them twice. The other 36 reachable cells hold only stations
below the availability floor. Peru–Chile and Tonga have the thinnest coverage, with 59–86 stations at 5–90° against
86–97 for the northern zones. The set rests on the days held: when more days are added, availabilities change and
the rule may choose differently, so the set is versioned (`stations_v1`).

### 5.9 AU and Geoscience Australia's own archive (decision T8 A)

Geoscience Australia does not offer its archive through any public service that could be found (2026-12-25):

- The FDSN data-centre registry (fdsn.org/ws/datacenters) lists no Geoscience Australia centre; the FDSN page of
  network AU names only EarthScope (through its federator).
- GA's catalogue record of the AU data collection (eCat 144675, DOI 10.26186/144675, CC BY 4.0) describes the data
  ("MiniSEED files representing 24 hr period time slices ... A supplementary server application is used to link
  metadata to MiniSEED files") but links no download or web service.
- `earthquakes.ga.gov.au/fdsnws/...` returns GA's earthquake web page for any path (a single-page site, not a
  service); no other GA host tried answered an FDSN request.
- AusPass (ANU), which once mirrored AU, answers 204 (no data) for AU station metadata and waveforms.
- GA's SeedLink server (`seis-pub.ga.gov.au:18000`, section 5.5) is a live feed: its ring buffer held 24–36
  hours (AU.BN2S, CORO and GLAD 00.BHZ from 2026-12-23 13:44 to 2026-12-24 01:18 UTC, asked at 2026-12-25 01:18).

A paper at the Australian Earthquake Engineering Society's national conference ("Preserving Australia's historical
seismological record: from analogue seismograms to digital archives") says GA is preparing a public SeisComP FDSN web
service for its digital archive. It was read only through a search engine's summary, because the PDF refused the
download. No such service answered on 2026-12-25.

So T8 A cannot be done from public services, and the AU station-days EarthScope does not hold stay silent. Until
GA's service exists, or GA grants access on request (decision T14), T8's fallback B applies through the station rule
(section 5.8): an AU station whose archive at EarthScope is missing on too many real days falls below the
availability floor and is not in the fixed set, so its silence is not counted as an outage of a station the desk
uses. BN2S, GLAD and CORO are up on 32–37 % of the 73 days and are not candidates. The 8 AU stations in the set are
up on at least 85 % of the days.

### 5.10 Full scale, clipped records and strong-motion channels (2026-12-27)

**Decision (maintainer, "Real limits only"):** V3 uses no strong-motion channels. Each broadband channel clips at
its digitizer's real full scale, and the tools treat clipped records the way a real desk does. The strong-motion
findings below are the starting point for V3.1.

**Full scale of every broadband channel** (`data/v3/seismic/fullscale_v3.json`, 701 segments covering 20,966
channel-days). Coverage is each (day, station, band) that the real-days index names: 144 stations, the p and w bands,
73 days. Each channel-day is the channel that day's record actually comes from. The value is the digitizer's full
scale in counts (`full_scale_counts`, carried in `stations.json` format 3 for each band). It comes from d = total
sensitivity / sensor gain (counts per volt) in the response-level StationXML:

| Status | Channel-days | Rule and source |
|---|---|---|
| family | 20,454 | d matches a logger family's nominal gain. Quanterra Q330 family, from the metadata and the Q330S+ datasheet ("Input Range 40V P-P at gain=1", 24-bit): about 419,430 counts/V gives 2^23 counts. About 1,677,722 counts/V gives 2^25: the Q330HR's channels 1-3 have 26 bits (Slad and Merchant, Sandia SAND2018-9105, 2018). Nanometrics Centaur at 400,000 or 1,000,000 counts/V gives 8.0e6 counts, from the gain alone; no datasheet was read (522 channel-days, "nominal" in the world's input). |
| metadata | 108 | the datalogger description states the input range (Centaur "Full-Scale_Voltage 40 Vpp") |
| measured | 44 | a real record's flat top: AU.MAW (Europa-T) at 8,382,024 counts on 2016-02-18 (12 samples), so 2^23. The metadata's "8 Vpp, preamp 2" would give 4.0e6. |
| assumed | 360 | no known family at the stated gain (G.DZM; G.TAOE to 2023-09-16; AU.MAW from 2019-03-10, after its Europa-T epoch): 2^23 assumed |

664 of the channel-days have no sample that day (share 0 in the day's noise summary; `has_data` false). Their value
comes from the metadata alone, and the noise fit drops those stations anyway.

**IU.QSPA** (South Pole), 00 BHZ and LHZ: Q330HR, 26-bit, 2^25 = 33,554,432 counts on all 73 days, from one epoch.
The raw BHZ record of 2018-06-26 reaches -33,749,929 counts (1.006 x 2^25, one sample, on a DC offset of -3.66e6).
Its 5-sample/s record reaches 1.004 x.

**Real records go past the nominal value.** Measured on all 73 real days at every station, 88 channel-days exceed it:

- Q330HR channels pinned at 3.76-3.81e7 counts, 1.12-1.14 x 2^25: IU.BILL 00, all day on 2017-06-03; IU.TIXI 00 on
  2020-01-02; IU.CHTO 00 on 2017-03-30.
- AU.NFK BHZ at -4.07e7 (1.22-1.23 x) on 2019-03-10.
- Single excursions to -4.52e7 at II.MSVF (1.35 x).
- 24-bit records to 9.9e6-1.03e7 (1.18-1.23 x 2^23): C1.LL07, US.KSU1, AK.HDA.

So the nominal value is where a channel's specified range ends, and a real logger's last code lies 12-35% higher. The
world clips at the nominal value, slightly early. IU.BILL's 3.8e7 counts are on location 00: the raw 10.BHZ record
of 2021-11-18 peaks at 160,970.

The file also lists the records that sit near one value all day:

- Railed, at or above full scale: IU.TIXI on 11 days (2020-2022), IU.BILL on 5 days (2017), IU.CHTO on 3 days
  (2017) and AU.NFK on 2019-03-10.
- Near-constant offsets of 0.5-0.98 x full scale: GE.SUMG (3 days, a constant value), IU.TIXI (3), AU.RABL (2),
  G.FUTU (2), IU.GUMO (2), AK.BESE, AK.HOM, AU.MOO and US.PKME.
- One corrupt sample: US.TZTN 00 BHZ, 2020-04-02 23:59:51, 170,340,326 counts (20 x 2^23).

The world's loud rule (m = FS/16) leaves out channels whose real record sits near full scale.

**The tools on clipped records** (`tools/clip.py`; `mwp` v3mwp-2, `wphase` v3wp-2; `pick_p` unchanged, v3pick-2).
A sample counts as clipped when |x| >= 0.98 x full scale. The world clips after decimation, so a clipped sample is
exactly +-FS in the 5- or 1-sample/s record. The 2% margin also catches a record clipped before a FIR filter, as a
real logger's LHZ is. A channel the tools leave out is reported the way a desk tool reports it, for example
`IU.MAJO BHZ: clipped (2 samples at full scale), not used`.

- `mwp.station_mwp(..., full_scale=)` takes the full scale in the units of its input (full_scale_counts / sensitivity
  for velocity from counts). It refuses a station with a clipped sample anywhere it reads, from P - 360 s (the start
  of the baseline) to the end of the integration and SNR windows. `network_mwp(..., channels=)` lists every station
  left out and why (`not_used`). Without a clipped sample the values are v3mwp-1's.
- `wphase` leaves out a record with a clipped sample between its start and the end of its W-phase window: the iasp91
  first P plus `wp_tw_factor` (15) s per degree, ga-wphase's own window. ga-wphase's deconvolution (`RTdeconv`) and
  band-pass (`sosfilt`) are causal and run before it trims to that window (`wphase/psi/core.py` at the pinned
  commit), so a clip after the window cannot reach it and one before it can. The job and the result list the
  channels left out under `not_used`. A job with every channel clipped says "no channels left to invert" and never
  starts the runner. With no clipped record, the waveforms and inventory written are v3wp-1's.
- `pick_p` reads clipped records as they are. Measured on 1 Hz P onsets with noise sd 1, clipped at full scale
  (onset ramps of 0, 1 and 2 s; peaks 3, 10 and 100 x full scale; 40 seeds each; an abrupt onset clips from its
  second sample):
  - with full scale 100 x the noise sd or more, the pick never moved;
  - at 30 x it moved by at most one sample (0.2 s), and only for ramped onsets peaking at 3 x;
  - at 8 x it moved by up to 0.4 s, by more than one sample in up to 65% of cases.

  A broadband's full scale is 2^23 counts or more, against a noise sd of 7-146 counts at 5 samples/s (below), so
  real channels are far in the first regime. The tool text says "Clipping after the onset does not move the
  pick."
- This matches observatory practice. PTWC's Mwp uses broadband records, and "the records are often clipped very early
  at short distances; thus, Kanamori and Rivera ... removed all of the stations at distances shorter than 5°" (Hirshorn
  et al. 2019, doi 10.1007/978-3-642-27737-5_160-2). Zhao, Duputel and Yao (2017, JGR, doi 10.1002/2017JB014950)
  likewise find clipping within 5° and suggest high-rate GPS for regional W-phase. ga-wphase's `dist_range` [5, 90]
  is kept.
- Tests (`tests/test_v3_seis_tools.py`): the clip rule; mwp refusing a clipped station and listing it; the mwp clip
  window (a clip before P - 360 s, after S, after the windows or after the release is not read, and one in the
  baseline is); a pick on a clipped record; wphase leaving out clipped channels and never running an empty job; the
  W-phase window end against TauP; an unclipped job unchanged. All 50 tests pass with ObsPy 1.5.2 (season-8, the
  runner's environment). On the workstation, without ObsPy, 44 pass and 6 skip. The leak-word test covers `clip.py`
  and the new tool text.

**Strong-motion channels, for V3.1** (`data/v3/seismic/strongmotion_v31.json`). The data came from FDSN station
metadata at response level (EarthScope, RESIF, GEOFON, GeoNet) and a 3-day noise sample: 2017-11-04, 2021-07-17 and
2024-10-02, 10:00-13:00 UTC, 1,384 channel-days, fetched 2026-12-27 with the project's User-Agent.

- **Who has one.** 97 of the 144 stations have a strong-motion (?N?) or low-gain (?L?) Z channel at 5 samples/s or
  more on all 73 days. 15 have one on some days. 32 have none: AK.GCSA, AT.SIT, AU.MAW, 16 G stations, GE.MALK,
  GE.SNAA, GE.SUMG, II.LVZ, II.OBN, II.XPFO, IU.BILL, IU.MA2, IU.PET, IU.QSPA, IU.TIXI, IU.YAK and IU.YSS. IU.MA2,
  PET and YSS have only LNZ at 1 sample/s. Near-source stations without one: IU.PET (1.8° from Kuril-Kamchatka),
  G.INU (3.0° from the Japan Trench), IU.YSS (4.4°), AK.GCSA (6.9° from the Aleutians), G.FUTU (6.6° from
  Tonga-Kermadec), AT.SIT (7.5°) and G.COYC (9.0° from Peru-Chile).
- **Triggered or continuous.** Archive coverage of each 3-hour window:

  | Network, channel | Continuous | Partial | None |
  |---|---|---|---|
  | IU HNZ (loc 20) | 2 (IU.MACI) | 18 | 97 |
  | II ENZ (loc 00) | 0 | 3 (4 s stubs) | 77 |
  | US HNZ | 0 | 2 | 30 |
  | AK HNZ / BNZ | 15 / 5 | 0 | 0 / 1 |
  | NZ HNZ / BNZ | 14 / 7 | 0 | 0 |
  | G HNZ (HDC, NOUC, UNM) | 9 | 0 | 0 |
  | AU BNZ / HNZ | 2 (LHI, MOO) / 0 | 0 | 10 / 1 |
  | C1 BNZ, BLZ, LLZ | 2 (VA02), 1, 1 | 0 | 18, 0, 0 |
  | GE BNZ / HNZ | 0 | 0 | 3 / 3 |

  The GSN's strong-motion channels at EarthScope are triggered: about 7-minute segments around events, so there is
  no continuous noise to record them under. LNZ at 1 sample/s is continuous (IU 114 of 122 channel-days, II 76/80,
  US 29/32).
- **Noise in counts.** The innovation sd of an AR fit (Burg, BIC, order up to 32) to the record decimated to 5
  samples/s, median per network: strong motion AK 0.26, AU 0.29, C1 1.1, G 0.38, IU 0.36 and NZ 0.60 counts.
  Broadband: US 7, GE 14, AK 16, AT 17, NZ 41, C1 51, AU 86, IU 86, II 90 and G 146 counts. 52 of the 57
  strong-motion records are below 3 counts, the world's quiet rule (`QUIET_SD_COUNTS`). The exceptions are noisy
  sites: AK.HOM, NZ.WCZ and NZ.MWZ BNZ. LNZ at 1 sample/s: GE 0.47, II 0.47, IU 0.37 and US 0.41. Whole-count
  rounding of such quiet records would make the scoring inexact, which is why V3 leaves them out.
- **Signal against noise.** Acceleration PSD of strong motion minus broadband, medians: +3 dB at 2-5 s, +28 dB at
  10 s, +44 at 20 s, +60 at 50 s and +64 at 100 s. In the W band (1-10 mHz) the strong-motion rms is about 3,600
  times the broadband's (71 dB). Mwp of noise alone (5 samples/s, 120 s, baseline removed): the noise-equivalent Mwp
  at 5-30° is 6.2-6.7 on broadbands and 9.0-9.5 on accelerometers (a triple integral). Mwp and W-phase on
  accelerometers are unusable. ElarmS integrates acceleration once, to velocity, and notes that double integration
  "introduces errors" (Brown et al. 2011, Soil Dyn. Earthq. Eng. 31:188).
- **Volume, if V3.1 fetches them.** About 16 GB of continuous strong motion for the 73 days (AK 4.5, NZ 12, G 1.6,
  the others under 1), plus 0.9 GB of LNZ. Not downloaded.
- **Licences.** These are the same networks and terms as the broadbands (section 5.6): IU, II, US, AK, AT and C1 CC
  BY 4.0 by EarthScope's default (credit the network and the NSF NGF operated by EarthScope); AU, G and GE CC BY 4.0;
  NZ CC BY 3.0 NZ with GeoNet's acknowledgement; CN held back. Both summary files are derived data under those terms
  and carry the credit (`credit`), with the citations in `hub/v3/networks.json`.

## 6. Licences of the tools

| Program | Pin | Licence (file, SHA-256) | Use |
|---|---|---|---|
| ga-wphase | commit 82d01638e197336fbfab8b4182ffbd015a419c85 (0.3.14) | **GPL-2.0-or-later** (below): the grant in `README.md` (`c8767319…6d3a`) with the GPL-2 text in `LICENSE` (`d8c320ff…0388`); `pyproject.toml` (`2757f8fb…0a21`) labels it MIT; bundled libtau notes LGPL (`wphase/psi/libtau.txt`, `bca61df0…c542`) | separate program (`wphase_runner.py`, run with `python -I`) |
| Mineos | commit 26f842db | GPL-2 or later (`COPYING`, `32b1062f…1670`); model `prem_ocean.txt` `1717c914…03bb` | separate program, builds the database |
| ga-wphase's test events | `ga-wphase` test datasets tarball `985d454f…2bf3` | as ga-wphase | the 12-event check only |
| Pyrocko | 2026.11.20 | GPL-3.0-or-later (README's notice; `LICENSE.md` is the GPL-3 text, `982b4aa1…` on master, 2026-12-26) | separate programs (below) |
| QSSP (fomosto-qssp) | as built into the stores | GPL-3.0 (`LICENSE`, `8ceb4b9e…` on master, 2026-12-26; the README states no licence) | run by Pyrocko's `fomosto` to build the stores, not by this repository's code |
| ObsPy | 1.5.2 | LGPL-3 | library (TauP, miniSEED, StationXML, SeedLink) |

**Files of this repository that import a GPL program** (2026-12-26, for decision T15; nothing relicensed). All are
Apache-2.0 like the rest of the code, by the repository's `LICENSE` and `pyproject.toml` (`license = "Apache-2.0"`);
none carries its own licence line.

| File | Imports (licence) | How it runs | Shipped in the wheel |
|---|---|---|---|
| `src/tsunamisim_v3/seismic/tools/wphase_runner.py` | ga-wphase: `wphase.runwphase`, `wphase.psi.model.Event` (GPL-2.0-or-later); ObsPy (LGPL-3.0) | a separate process: `wphase.run_job` starts `python -I wphase_runner.py job.json` with the interpreter of ga-wphase's own installation; input and output are files (miniSEED, StationXML, JSON) | yes (`src/tsunamisim_v3` is in the wheel since 1a258faa) |
| `scripts/v3_seis_rt_pyrocko.py` | Pyrocko `gf`, `moment_tensor` (GPL-3.0-or-later) | by hand, with the Python of a Pyrocko installation; round-trip records only | no |
| `scripts/v3_seis_npy2store.py` | Pyrocko `gf`, `fomosto.qssp`, `guts` (GPL-3.0-or-later) | by hand, as above; rebuilds a store from exported arrays | no |
| `scripts/v3_seis_engine_check.py` (the likelihood's) | Pyrocko `gf`, `orthodrome`, `moment_tensor` | by hand, as above; checks the generator against Pyrocko | no |
| `scripts/v3_seis_ptimes.py` (the likelihood's) | Pyrocko `gf`; starts `fomosto ttt` as a process | by hand, as above; the store's first-P table | no |

No other file imports them, and the package itself (`wphase.py` and the rest) talks to ga-wphase only through the
runner's process and files. Mineos and QSSP are run only as programs, by hand or by `fomosto`, to build data.

What the GNU project says (its GPL FAQ, a copy read 2026-12-22, and its licence list, read 2026-12-26):

- #IfLibraryIsGPL: "If a library is released under the GPL (not the LGPL), does that mean that any software which
  uses it has to be under the GPL or a GPL-compatible license? Yes, because the program actually links to the
  library. As such, the terms of the GPL apply to the entire combination. The software modules that link with the
  library may be under various GPL compatible licenses, but the work as a whole must be licensed under the GPL."
- #MereAggregation: "If modules are designed to run linked together in a shared address space, that almost surely
  means combining them into one program. By contrast, pipes, sockets and command-line arguments are communication
  mechanisms normally used between two separate programs."
- Licence list, Apache 2.0: "This is a free software license, compatible with version 3 of the GNU GPL. Please note
  that this license is not compatible with GPL version 2".
- FAQ, compatibility: "if code is released under GPL “version 2 or later,” that is compatible with GPLv3 because
  GPLv3 is one of the options it permits."

Our reading (not legal advice): the runner and the four scripts each form one program with the GPL code they import,
at run time. Each such program may be distributed only under the GPL; its own Apache-2.0 part is allowed in it
because Apache-2.0 is compatible with GPL-3, and ga-wphase (2-or-later) and Pyrocko (3-or-later) both allow GPL-3.
GPL-2-only code would not allow it; none is imported. The rest of the package is a separate program from ga-wphase
(process and files). This repository distributes none of the GPL programs. Options and a recommendation are in
decision T15.

**ObsPy is declared** as the package's `seismic` extra (`pyproject.toml`: `obspy>=1.5.2,<1.6`, 2026-12-26): the
arrivals tool, the W-phase job writer and the noise downloader import it when called, and say which extra to install
when it is missing (`tools.require_obspy`). ga-wphase, Mineos and Pyrocko are not dependencies: they are separate
programs in their own installations. The wheel includes `tsunamisim_v3` (since 1a258faa), so ObsPy is needed there
only for these tools.

**ga-wphase's licence (2026-12-26).** The pinned commit carries three statements:

- `README.md`, section "License" (present since the public history's first commit, 13a5abf, 2020-12-18):
  "Copyright (C) 2021 Geoscience Australia. This program is free software; you can redistribute it and/or modify it
  under the terms of the GNU General Public License as published by the Free Software Foundation; either version 2
  of the License, or (at your option) any later version."
- `LICENSE`: the verbatim text of the GNU General Public License, Version 2, June 1991 (no appendix, no program
  name).
- `pyproject.toml`, line 26: `license = {text = "MIT"}`, added in a5a78e7 (2024-12-06, "Modernize metadata + build
  system"), which replaced `setup.py`; that file had no licence field. No MIT licence text or MIT permission notice
  exists anywhere in the repository.

Also: `wphase/psi/libtau.txt`, "The code in libtau.f was previously included in obspy, licensed under the LGPL";
and the README's to-do list, "Look into replacing the libtau fortran code with obspy's travel time model ... I think
this would allows us to relicense under the more permissive Apache license (GA's preference)."

**Which governs: GPL-2.0-or-later.** The README's notice is the only licence grant (a copyright holder, the terms, the
version), and `LICENSE` is the text it refers to. The MIT field is a package-metadata label: it carries no MIT text or
notice, so MIT's own condition (keep the copyright and permission notice) could not even be met. It came with a
build-system change, not a relicensing. The authors' to-do list says the code could be relicensed only after libtau
is replaced, which has not happened. Where two statements disagree, the more restrictive is the safe reading anyway.
The desk's use satisfies either: ga-wphase runs unmodified, as a separate program in its own installation, and this
repository does not distribute it. This is our reading, not legal advice; the mismatch is for Geoscience Australia to
fix in its metadata.

## 7. Box-hours

Two c7i.16xlarge boxes (32 cores each), started and stopped by this work (UTC). Phase 1, 2026-12-24:

| Box | Up | Hours | Work |
|---|---|---|---|
| season-8 | 00:58–05:46 | 4.8 | ga-wphase and Mineos build, the Mineos database, the 12-event check, the round trip at 30–80 km, the station book, the EarthScope latency capture, pilot days 2021–2025, the shallow round trip at 16–25 km |
| season-9 | 01:14–05:40 | 4.4 | the database rebuilt (same SHA-256), the round trip at 31–71 km, the station book, the four other latency captures, pilot days 2016–2020, the store-rebuild check, the shallow round trip at 4–13 km |

Phase 2, 2026-12-25 and 26:

| Box | Up | Hours | Work |
|---|---|---|---|
| season-8 | 12-25 00:51–05:53; 12-26 02:38–03:42 | 5.03 + 1.07 | 22 + 4 real days of the full build, the k06 round trip, the P-window store check (section 3.1) |
| season-9 | 12-25 00:51–05:53; 12-26 02:38–03:42 | 5.03 + 1.07 | 23 + 4 real days of the full build, the k05 round trip (run twice) |

Phase 3, 2026-12-26 (cap 10): season-8 19:19–20:17 (0.95 h): the T13 runs `f1`, `f2_window` and `f0_lead10`, their
diagnostics (section 3.2) and the real-earthquake Mwp (section 3.3). season-9 was not started.

Strong-motion job, 2026-12-27 (cap 10): season-8 16:12-17:05 (about 0.9 h): the 3-day noise sample, the strong-motion
counts and Mwp-of-noise runs, and the full-scale check of all 73 real days; 17:20-17:25 (0.08 h): the tool tests
with ObsPy (section 5.10). season-9 was not started.

Phase 1 took 9.2 box-hours, phase 2 12.2 (cap 110), phase 3 0.95 (cap 10) and the strong-motion job about 1.0
(cap 10), 23.4 in all. The station rule and the tool-error fit ran
on the workstation. Uploads went to the bucket as presigned PUTs from the boxes and copies from the workstation;
nothing was deleted there. Both boxes were stopped at the end of each session (confirmed stopped).

## 8. Open problems

1. **EarthScope limits the download to about 55 GB per box per day** (section 5.7): 429 with a Retry-After to
   00:00 UTC, after shorter 429s each hour from the second hour on. The 292 anchor days not held need about
   715–730 GB from EarthScope (decision T10 B: not fetched for V3). The limit looks like one per address, so the likelihood stream's
   event downloads from the same boxes share it. EarthScope's SeedLink server also refused connections from season-9
   after its first large stream negotiation (TCP time-outs for at least 20 minutes, 2026-12-24); a repeat survey
   should ask fewer streams per connection or agree it with EarthScope.
2. **Archive availability is not real-time availability:** the archive holds data backfilled after outages, so the
   gaps understate what a desk saw live (decision T7 B is the only measure of it here).
3. **ga-wphase's licence metadata** (GPL-2 text, MIT in `pyproject.toml`) is unchanged; to raise with its authors.
   Which governs is settled in section 6 (GPL-2.0-or-later).
4. **ObsPy** is now the package's `seismic` extra (section 6); closed.
5. **AU's archive at EarthScope is incomplete, and Geoscience Australia offers no public archive service**
   (section 5.9). AU has no data at EarthScope on 24 % of its station-days over the 73 days (26–36 % a year to 2022,
   9–13 % in 2023–2025). Some stations (BN2S, GLAD, CORO) reach GA's live feed but not EarthScope's archive. The
   station rule keeps such stations out of the fixed set (decision T8 B), but an AU station in the set still loses
   the days EarthScope lacks. Dead epochs elsewhere (C1.AY01, AK.BAGL: data in 2016, none from 2018, epochs still
   open) stay as they are, because a desk reading the same metadata would find them silent too.
6. **The P-window store's pre-P numerical content** (section 3.1): closed by C9 B (a 2 s lead and 2 s taper); early
   picks on the world's records are 1.5 % (section 3.2).
7. **The picker's threshold of 4 fires on real noise** in 30–33 % of 60 s windows: closed by `v3pick-2` (threshold 6).
8. **Mwp on the world's records reads 0.1–0.2 lower than a real desk's at Mw 7.5–8.4** and about 0.1 lower at
   Mw ≥ 8.4 (sections 3.2, 3.3). Disclosed, not tuned.
9. **The boxes' unattended upgrades restart running services** (needrestart), which kills transient systemd units;
   the apt timers were stopped at run time only, so they come back at the next boot. Disabling the automatic restart
   in the box image is for whoever owns the boxes.
10. **Timing slips of up to 2.97 s** on four AK BHZ channels on four days (section 5.7): harmless for noise. A
    tolerance tighter than 100 ppm would resample such channels at their record rate instead.
11. **The station set rests on the 73 days held** (section 5.8); adding days may change it (a new version of the set,
    not an edit).
12. **W-phase Mww reads low on the largest ruptures** (−0.2 to −0.33 at Mw ≥ 8.7, section 3.2); about half of the
    overall −0.15 is the dip–moment trade-off. The rest is not explained.
    *Update 2026-12-30 (world 7, 200 episodes, section 4.3):* at 60 minutes the tool reads 0.13 below the true Mw
    and 0.12 below the official Mww. The shortfall now grows with shallowness rather than size: −0.28 against the
    official Mww for centroids at 0–15 km, +0.02 at Mw 8.5 and above. About 70 % of it is the dip–moment trade-off.
    The rest (about −0.04) is the Earth-model difference measured in 4.2. It stays as it is and is disclosed in
    known-gaps.md.
13. **The generator must release the P band continuously** from the origin (or earlier): Mwp needs the 360 s before
    P, and with the band blank outside its window Mwp fails at every station (section 3.2, `f2_window`).

## 9. Decisions for the maintainer

Decided on 2026-12-24 (PLAN.md, "Decided 2026-12-24"): T1–T9 as recommended (T3 B, the others A). T2 A ended at T2 B
(section 5.7). T8 A could not be done from public services (section 5.9), so its fallback B applies through the
station rule. Decided on 2026-12-26 (PLAN.md at e9f78d7a): T10 B (V3 ships on the 73 days held; the other 292 go to
V3.1, so no more downloads), T12 A (`v3pick-2`), T13 A (section 3.2), T14 B. T11 is settled by the likelihood's C9 B
(a 2 s lead before P with a 2 s taper in both bands, `seis-pwindow-3`), not by its options below. T15 A (maintainer, 2026-12-26):
the five files stay Apache-2.0, with a note in each and in `NOTICE`.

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
*Recommend A*. Decided A on 2026-12-24; raised again as T15, now that the runner ships in the wheel and three more
scripts import Pyrocko.

T6. **ga-wphase's centroid grid never contains the hypocentre** (section 4.1: a 26–31 km floor on the centroid error).
(A) Keep ga-wphase as Geoscience Australia runs it, and report the asymmetry to its authors; (B) patch the grid in the
runner (symmetric about the hypocentre); (C) both: keep A as the agent's tool, run B as a check. *Recommend A*: the
agent's tool should behave as the operational code does, and the model-error term absorbs it.

T7. **Latency.** (A) The live capture's packet spans and delays (section 5.5), applied to every real day; (B) A plus
the live feed's station coverage as extra outages (the archived streams not heard live: 322 of 1,417, 23 %; of the W
streams, AT 15 of 17 and AK 82 of 205), drawn per network at the measured rate; (C) no latency (samples released at
their own time). *Recommend A*; B mixes 2026's real-time coverage into 2016–2025 days, and C hands the agent W-phase
data minutes before any desk had them.

T8. **AU's missing archive** (open problem 5). (A) Fetch AU from Geoscience Australia's own archive where EarthScope
has nothing (to be found and its terms checked; CC BY 4.0 per the DOI), then re-extract; (B) drop from the book the AU
stations EarthScope never holds, so they are neither used nor counted as outages; (C) keep them as outages. *Recommend
A*, with B until it is done: C keeps 24 % of AU's station-days silent, at least some of them for a reason no desk had. Dead
epochs elsewhere (C1, AK) stay as they are: a desk reading the same metadata found them silent too.

T9. **The tool's error in the model-error term** (section 4.1; seismic.md, 5). (A) Fit the tool's Mww error with depth
(≤ 25 km, > 25 km) and mechanism class as covariates from the 3,420 round-trip jobs; (B) one distribution from all
jobs; (C) the shallow spread (sd 0.067) everywhere. *Recommend A*: the bias runs from −0.035 (thrusts) to +0.057
(shallow normal faults) and the spread from 0.017 to 0.084, so one number misstates both; the oracle's posterior holds
depth and mechanism, so it can use them.

T10. **The rest of the 365 days.** EarthScope answers 429 with a Retry-After that runs to 00:00 UTC once a box has
fetched about 55 GB in a day (section 5.7); the 292 days left need about 715–730 GB from EarthScope. (A) Build them
at that limit in the background: each box runs until EarthScope says stop (about 5 hours, 22–23 days), then stops
until 00:00 UTC; about seven days on two boxes and 65–70 box-hours, and nothing else waits for it (until a day is in,
an episode on it takes its block's first anchor day); (B) stop at one anchor day per block (done: 73 days), so a
seismic episode's noise comes from its block's first anchor day, up to four days from the day of its DART and gauge
records; (C) ask EarthScope for a larger allowance or a bulk transfer first, then A faster. *Recommend A*, with B as
the interim it already is: it puts an episode's records on one real day at no cost to the schedule. Whether the
limit is per address (each box hit it after its own 55 GB) matters for the likelihood stream's own downloads; it was
not tested further.

T11. **The P-window store's pre-P numerical content** (section 3.1). store.py's P window keeps the store's numerical
signal from P − 40 s to P, and on large regional records it makes picks up to 40 s early. (A) For the P-window store,
start the window at P − 1 s (zero before, a 1 s taper), in the generator and the oracle alike (store.py's
`WINDOW_VERSION`), and rerun section 3.1; (B) remove the drift and the alternation from the store's traces (a fitted
baseline and a low-pass) and keep the window; (C) keep it and state it. *Recommend A*: nothing physical arrives before
the store's own first arrival, and cutting there brought early picks to the rate the noise alone gives. It belongs to
the P-store stream and the oracle's likelihood, which share store.py.

T12. **The picker's threshold** (section 3.1). (A) STA/LTA ≥ 6 (false triggers in 3–5 % of 60 s windows on real noise;
P within 1 s on 41–87 % of records by distance); (B) keep 4 (30–33 % false triggers; more picks of small distant
events); (C) 10 (1 % or fewer; fewer picks again). *Recommend A* (a new picker version, `v3pick-2`); the agent can
still pass its own threshold.

T13. **Mwp reads 0.2–0.3 high after the Whitmore correction on the store's point sources** (section 3.1), where
PTWC's corrected Mwp is unbiased on real quakes on average. (A) Measure it again on the world's own rows (finite
faults, synth.py) once the generator synthesises on the P-window store, and decide then; (B) refit the Whitmore
constants to these point sources now; (C) nothing. *Recommend A*: the bias comes from how little these simple sources
saturate, which the world's longer ruptures should change.

T14. **AU from Geoscience Australia** (section 5.9). (A) Ask GA (the maintainer, not an agent) for access to its
archive, or for when its public FDSN service opens; (B) keep the station rule's availability floor, which leaves out
AU stations EarthScope misses on too many days (current); (C) drop AU. *Recommend B now and A in parallel*.

T15. **Apache-2.0 files that import GPL programs** (section 6: the facts, the files and what the GNU project says).
The release review found `wphase_runner.py` (imports ga-wphase, GPL-2.0-or-later; shipped in the wheel) and
`v3_seis_rt_pyrocko.py` (imports Pyrocko, GPL-3.0-or-later) marked Apache-2.0; three more scripts import Pyrocko
(`v3_seis_npy2store.py`, and the likelihood's `v3_seis_engine_check.py` and `v3_seis_ptimes.py`). (A) Keep all five
Apache-2.0 and say so in each file and in `NOTICE`: "imports X (licence); run only with X's own installation; the
program it forms with X is under GPL-3.0" (Apache-2.0 is GPL-3-compatible and both GPL programs allow GPL-3), and
correct `NOTICE`'s "Pyrocko ... GPL-3.0" to GPL-3.0-or-later; (B) license the five files GPL-3.0-or-later with SPDX
lines, making the wheel "Apache-2.0 AND GPL-3.0-or-later" because the runner is in it; (C) as B, but move the runner
out of the wheel (to `scripts/`, given to `run_job` by path), so the wheel stays Apache-2.0 only; (D) move the five
files to a separate GPL repository. *Recommend A*: by the GNU project's own compatibility rules nothing in it
conflicts, the wheel keeps one licence, and the notes tell a reader exactly what runs with what. If the maintainer
prefers no Apache-2.0 file that imports GPL code at all, C is the smallest change that does it.

## 10. The tools as the agent sees them (audit, 2026-12-26)

Checked: the tool modules' docstrings and messages (`seismic/tools/`), what each tool returns, and how the records
they read are made (`v3_seis_lik_bench.py`, the generator as built; the season generator does not exist yet). Asked:
do they mention the W band's 10 mHz low-pass, describe the data as the desk would see it, avoid wording about
simulations, benchmarks or oracles, and leak nothing of the truth through errors, station choice or timing?

**Fixed in the tools:**

1. No docstring described the bands or the W band's 10 mHz low-pass. Now `tools/__init__.py`, `wphase.py`,
   `picker.py` and `mwp.py` say what each band carries, and `wphase.py` that ga-wphase's own passband reaches the
   low-pass's roll-off only below about Mw 7 (4–10 mHz at Mw 6.5).
2. "Virtual time" (`tools/__init__.py`, `picker.py`) is now "the time of the call", and "real P-band noise"
   (`picker.py`) is now "background noise".
3. The W-phase job's StationXML named the environment ("TsunamiSimEnv"); it now names the tool.
4. A failed W-phase run returned the runner's stderr with the job's directory and the Green's-function path, which
   would show whatever the environment names them after (a season, an episode). `run_job` now replaces both with
   placeholders in everything it returns (test `test_wphase_errors_hide_local_paths`).
5. A missing ObsPy now says which extra to install (without naming the package).

**Fixed after the release review (2026-12-26):**

6. **Design notes, decisions and "simulation" wording.** The tool modules cited this document and the decisions
   (T12, S3) in their docstrings; all such references are gone from every file under `seismic/tools/`. The bands'
   text follows the release checklist: "the long-period channel; use it below 10 mHz only" (no longer "the
   earthquake's signal ... above 10 mHz the station's recorded noise", which says the signal was added) and
   "Amplitudes and times at single stations are often off by tens of percent and some seconds". `wphase.py` no longer
   says "agent"; the missing-ObsPy message no longer names the package. "Virtual time" had already gone (item 2).
   `tools.TOOL_DESCRIPTIONS` holds the text to show for each tool (below). Test
   `test_tool_texts_name_no_design_notes_simulation_or_test` reads every tool module's whole source and the
   descriptions and fails on any of: docs/, .md, seismic_tools, design note, decision, virtual, simulat, synthetic,
   oracle, benchmark, episode, season, generator, store, gate, scor, truth, hidden, stand-in, made-up, world, agent,
   exercise, likelihood, tsunamisim (outside import lines), and the whole words test, row and reference.
7. **W-phase processing time.** `wphase.processing_time_s(session_key, call_index)` gives the desk time the n-th
   W-phase run of a session takes: a draw from the measured run time of this runner, as quantiles
   (`RUN_TIME_QUANTILES_S`, 5.4–16.4 s, median 11.5 s; 192 runs of `f1`, section 3.2, 4 ga-wphase workers each, 8 at a
   time on 64 cores, from the runner's first imports to its result; writing the job's files is not included), by
   HMAC-SHA256 of the call index under the session's key, in 0.1 s steps. It depends on nothing else: not the data,
   the stations, the release time or the source. The measured times do depend on the data (correlation 0.93 with
   the number of channels used; median 9.8 s with data to 1,200 s, 13.2 s to 7,200 s), so a version that scaled with
   the channel count, which the result reports anyway, would be closer to a real program; it was left out so that the
   time carries nothing at all. The basis is this box's measurement; how long an operational centre's W-phase run
   takes was not measured or sourced, so the range is an assumption for any other machine. The key must be private
   to the session (16 bytes or more, never published, e.g. derived from the season's private seed): with a guessable
   key an agent could match the times against candidate episodes. Test
   `test_wphase_processing_time_varies_deterministically_and_only_with_key_and_call`. The session (the integration
   stream) must charge this time instead of a constant.
8. **`predicted_arrivals` refuses without the caller's hypocentre** (`arrivals.py`, `v3arr-3`). `predicted_arrivals`
   has no defaults and checks lat, lon and depth_km (each given, a finite number, in range) before anything else;
   `arrivals.call(args, station_coords)` is the tool as called with the agent's JSON (`lat`, `lon`, `depth_km`,
   `stations`) and refuses a missing, null, non-numeric or out-of-range value, an empty station list or a station not
   on the list. There is no other source for the hypocentre in the module. Tests
   `test_predicted_arrivals_refuses_without_the_callers_hypocentre` and
   `test_predicted_arrivals_call_uses_the_given_hypocentre`. The stand-in replay's call with stations only
   (`tests/fixtures/v3_seismic_toy.py`) is a typed-in log entry, not a call of this function; the integration stream
   fixes it and checks the same rule at the session level.
9. **Clipped records** (2026-12-27, section 5.10). `mwp` and `wphase` leave out clipped channels and list them the
   way a desk tool does ("IU.MAJO BHZ: clipped (2 samples at full scale), not used"); `pick_p` is unchanged. The
   rule (0.98 of `full_scale_counts`) and the windows are in the tool text. `clip.py` and the new text pass the
   leak-word test.

**Found outside the tools (for the generator's and the environment's owners):**

- **The P band shows the origin time to the sample** (as the bench builds it). Each P-band channel releases the
  real hour before the origin, then nothing until its window opens (the zone's earliest first P at that station
  minus 60 s), so every station's P band stops at the same instant: the origin. Fix in the generator: release the
  P band continuously from the origin, with the noise model's run filling the time before the window. Those samples
  carry no signal, so the likelihood does not change.
- **The noise character changes at the origin.** After the origin both bands' noise is the AR model's Gaussian draw
  (decision L1 A), so the real record's transients stop on every station at once. A detector of non-Gaussian
  features might place the origin time before the first arrival; not measured.
- **The released station set names the zone before the first arrival.** A station is used for a zone only if every
  unit source of the zone is within 5–90°, and the hour before the origin is released for those stations, so the
  set of stations with data identifies the zone at the start. Harmless only if the episode states its zone anyway.
- **The tools' docstrings pointed at the design notes**; fixed (item 6). The module docstrings now carry no such
  reference, but the session should still show `TOOL_DESCRIPTIONS`, not the docstrings.
- **Units:** the tools are documented for the desk's data, counts with each channel's response; the bench writes
  ground displacement in metres. The season generator should release counts (the T13 check, section 3.2, does).
- **Latency** in the bench is uniform 5–30 s per network, not the measured model (`realnoise.draw_stream_latency`):
  a realism gap, not a leak.
- No row dependence was found in the station set (fixed by the rule of section 5.8, then the zone's range), in the
  P band's windows (zone and station only) or in the tools' outputs (functions of the released data and the caller's
  hypocentre). The W-phase tool's run time is now a function of the session's key and the call index only (item 7).

**Text for the agent (tool descriptions)**, as in `tools.TOOL_DESCRIPTIONS` (the source of truth; this copy is for
reading, brought up to date on 2026-12-30: the call signatures of the integration and the finished-window rule of
`v3-desk-6`):

> **predicted_arrivals(lat, lon, depth_km, stations)**: first-arrival times (seconds after the origin) of P, p, pP,
> sP, PcP, PP, S, s, ScS and SS from your hypocentre to each station, with distance and azimuths, on the iasp91
> Earth model. lat, lon and depth_km are required. Amplitudes and times at single stations are often off by tens of
> percent and some seconds.
>
> **pick_p(station, search_from_utc, search_to_utc, threshold=6)**: the first P onset in a search window on a
> station's P-band vertical (5 samples/s): an STA/LTA trigger (2 s / 60 s, 0.5-2 Hz) refined by an AIC onset, with
> its SNR. It reads only released samples, so a pick does not change as more data arrive. Lower thresholds pick
> weaker arrivals and trigger on noise more often (at 4, in about a third of 60 s windows of background noise).
> Clipping after the onset does not move the pick.
>
> **mwp(picks, lat, lon, depth_km)**: Mwp (Tsuboi et al. 1995) as PTWC computes it: the P-band velocity (counts
> divided by the channel's sensitivity), double-integrated from your P onset to S or P + 120 s, per station with SNR
> above 5, the network mean and the Whitmore et al. (2002) correction. Distances and the S time come from your
> hypocentre. A station with a clipped sample (|counts| at 0.98 of the channel's full_scale_counts or more) between
> P - 360 s (the start of its baseline) and the end of its windows is not used; the result lists the stations left
> out and why.
>
> **wphase(lat, lon, depth_km, origin_utc, stations)**: Geoscience Australia's W-phase inversion (ga-wphase) from
> your hypocentre and origin time on the W band's verticals (1 sample/s): Mww, the moment tensor, the centroid and
> the channels used. Use the long-period channel below 10 mHz only. ga-wphase chooses its passband from a
> preliminary magnitude (1-5 mHz at Mw 8 and above). Channels clipped (|counts| at 0.98 of full_scale_counts or
> more) before the end of their W-phase window (P + 15 s per degree) are not used; the result lists them. Only
> stations whose whole W-phase window (P to P + 15 s per degree of distance, from your hypocentre and origin time)
> has arrived are inverted; with fewer than 10 the reply says it is too early, how many are ready and when enough
> windows close, and runs nothing (10 s). A run takes some seconds of desk time.
