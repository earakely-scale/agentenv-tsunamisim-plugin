# The seismic desk (V3 M8): design and tooling (draft, 2026-12-23)

Status: design draft; decisions S1–S6 made 2026-12-23 (below). Settled: the seismic desk is V3's headline feature (maintainer, 2026-12-21, option A), and its
fairness rules are in `PLAN.md`, "The seismic desk". It starts first, beside V2's oracle calibration fix; its SBC
gate waits for that fix (`PLAN.md`, "Order of work"). This file covers the tooling, the data and their licences, and
the open decisions S1 to S5 at the end. Nothing here is built yet except a timing pilot of the generator.

Sources were read on 2026-12-22. "Unverified" marks what could not be confirmed from a primary source.

## What the desk adds

The agent, as PTWC's duty scientist, gets broadband seismograms from real global stations and three tools: arrival
picks, an early magnitude (Mwp) and a W-phase moment-tensor inversion on stations and a time window it chooses. The
oracle conditions on every released waveform, so regret stays exact (`PLAN.md`, rules 1 to 5).

## The pieces

### 1. The seismic store (the generator)

- **Code: QSSP2017** (R. Wang; Wang et al. 2017, GJI 210:1739), run as a separate program through Pyrocko's
  `fomosto` builder, never imported. It models a spherical, self-gravitating Earth with attenuation, from DC to about
  2 Hz. Self-gravitation matters in the W-phase band (about 1–10 mHz).
- **Earth model:** `ak135-f-average` (with its ocean layer). The agent's tools use PREM (section 3), so the two sides
  differ in both the method and the model.
- **Layout: a depth × distance table, shared by every zone.** In a 1-D Earth a Green's function depends only on the
  source depth and the distance. Pyrocko's `elastic10` scheme keeps 10 traces per node and rotates them for any
  moment tensor and azimuth. Proposed grid: depths 4–80 km every 1 km (decision S6), distances 5–90° every 0.1°, 1 sample/s,
  0–7,200 s after the origin. That is 77 × 851 × 10 traces, about 18 GB as float32.
- **QSSP runs once per source depth** and synthesises every distance in that run, on one core. The store is 77
  independent runs (decision S6).
- **Per patch and station:** a fault patch's seismogram at a station is interpolated from the table at the patch's
  depth and distance, and rotated, in this repository's own code. The oracle and the generator use the same table and
  the same code, so the oracle's likelihood is exact over the catalogue. V2's unit sources give 468 (Japan Trench) to
  2,800 (Peru-Chile) patches per zone, about 7,700 over the six zones.
- **Physical dispersion on.** `ak135-f` is referenced at 1 Hz, and at W-phase periods attenuation slows the waves
  by about 1–2 %: hundreds of kilometres of travel make that tens of seconds of phase. The fomosto default for QSSP
  is `include_physical_dispersion: false`. The production store sets it to `true`; the pilot left it at the default,
  which does not change the cost.
- **Pilot** (2026-12-23, one depth, 20 km, the grid above, self-gravitation below 0.05 Hz up to degree 300), and a
  twin with self-gravitation off, to measure what it changes in the W-phase band and what it costs: see "Pilot
  timing" below.

### 2. A higher band for picks and Mwp

W-phase needs only 1 sample/s. Arrival picks and Mwp need the P wave up to about 0.5–1 Hz. Decision S3 sets the
scope; the proposal is a second, smaller table: vertical component only, P − 60 s to P + 600 s, 5 samples/s, from the
same QSSP runs.

### 3. The agent's tools

- **Predicted arrivals:** TauP (ObsPy, LGPL-3) on iasp91.
- **Picks:** an STA/LTA picker on the released vertical traces, a fixed function of the traces, written here.
- **Mwp:** written here (Apache-2.0) from the published formula (Tsuboi et al. 1995).
- **W-phase:** decision S2. Proposed: `ga-wphase` (Geoscience Australia; licence below) run as a separate program
  on a Green's-function database built here with Mineos (CIG; GPL-2 or later) on PREM. A probe on a compute box
  (2026-12-23, ga-wphase at commit 82d01638, version 0.3.14) found:
  - **It runs offline.** Its command-line tool imports SeisComP at load, so the tool calls its Python entry point,
    `runwphase(eqinfo, waveforms, inventory, greens_functions_dir, ...)`, in a separate process, on local miniSEED and
    StationXML. With the box's network cut (`PrivateNetwork=yes`) it ran.
  - **The database it reads:** one HDF5 file, `H{depth}/{RR,PP,TT,TP,RT,RP}/GF.{tenths}.SY.LH{Z,L,T}.SAC`, every 0.1°
    from 0 to 90° (ga-wphase requires the full 0.1° grid; the reference W-phase code's own default build is every 0.2°
    at odd tenths), each trace from the origin time. Built from Mineos's `green` with stations due north, integrated
    twice in time: one depth (900 distances, 4,000 s at 1 sample/s) takes 72 s on one core and 148 MB; 49 depths took
    under 5 minutes on 30 cores and 6.8 GiB. The PREM mode catalogue to 20 mHz (2,793 spheroidal, 1,662 toroidal and
    24 radial modes, with gravity) takes 13 s.
  - **It reproduces Geoscience Australia's published solutions** for the 12 events bundled with it (their waveforms
    and inventories), offline in 93 s for all 12: Mww within −0.08 to +0.004, the same centroids, tensor correlation
    ≥ 0.99. The two large shallow thrusts (Tohoku, Loyalty) come out 0.08 low on PREM without its ocean layer and
    0.01–0.03 low with it, so the agent's database keeps the ocean layer (decision S2).
  - **Vertical components only**, its default. Its synthesis of the horizontals did not match Mineos at oblique
    azimuths in the probe, so the tool does not offer them.
  - **To do:** a synthetic round trip (records from the store, with a known source, through the tool) to measure the
    tool's own error before the model-error term (section 5) is fitted.
- Every tool is a fixed function of the waveforms visible at the call: the same call on the same data gives the same
  answer.

### 4. Real noise and outages

Noise comes from the same real days as V2's DART and gauge records (the real-day pool's blocks), at real stations.
Outages are the records' own gaps. Channels whose noise is under 3 counts, or flat before the hidden switch, are left
out and look like outages. EarthScope's availability service was retired in July 2026, so the gaps are read
from the downloaded data (MUSTANG metrics and the GEOFON and RESIF availability services are cross-checks).

| Network | Licence or terms | Use |
|---|---|---|
| G (GEOSCOPE) | CC BY 4.0 (DataCite 10.18715/GEOSCOPE.G) | yes |
| GE (GEOFON) | CC BY 4.0; data of the GEOFON-BMKG stations stay restricted | yes, without the restricted stations |
| AU | CC BY 4.0 (DataCite 10.26186/144675) | yes |
| CN | CC BY 4.0 (DataCite 10.7914/SN/CN) | yes |
| NZ (GeoNet) | CC BY 3.0 New Zealand | yes, credited under 3.0 NZ |
| IU, II, US, AK, AT, C1 | no licence declared; EarthScope distributes undeclared data under CC BY 4.0; USGS-produced data are US public domain | yes |
| CX (IPOC), C (Chile), JP (JMA), PS | rights unknown or unverified | no, until verified |
| NIED (F-net, Hi-net) | "the re-distribution (secondary distribution), selling or alteration of data files is prohibited" | no |

Derived noise segments may be redistributed under CC BY with attribution, which the dataset's NOTICE will carry.

### 5. The model-error term

Synthetic records carry a per-station amplitude error (log-normal) and a timing error, so that the tools' errors on
synthetic episodes match their errors on real events (the error-calibration gate). Calibration targets:

- **ComCat product history** (2012 onward; times are ComCat's ingestion times): for example Iquique 2014 (PTWC Mi 8.0
  at 8.6 min, Mww 8.2 at 53 min, final 8.2), Illapel 2015 (Mwp 7.9 at 18 min, Mww 8.3 at 27 min), Chignik 2021
  (Mww 8.2 at 17 min) and Kamchatka 2025 (PTWC Mi 8.0 at 9.3 min, Mww 8.7 at 58 min, 8.8 at 128 min).
- **ITIC event lists** (PTWC's magnitude in each message) for the earlier events: Kuril 2006 and 2007, Samoa 2009,
  Maule 2010 and Mentawai 2010 (a tsunami earthquake: 7.5 early against GCMT 7.8).
- **Duputel et al. 2012, GJI 189:1125, Table 3:** the preliminary W-phase Mw has σ = 0.15 against GCMT; the first
  full solution (about 22 min) 0.05; the second 0.04.

### 6. The oracle's seismic likelihood

Seismograms are linear in slip, so for a catalogue row the predicted waveform is a sum over its patches. With
Gaussian noise the log-likelihood needs, per row, the cross-products of the patch responses with the data and with
each other, over the released windows. Rupture timing shifts each patch's response, which the cross-products must
carry. The design and its cost are the next step after the store.

A first estimate, to be replaced by a measurement: forming every row's predicted waveform directly costs about
rows × patches per row × stations × components × samples multiply-adds. The W-phase band is below 10 mHz, so for the
likelihood the store can be low-passed and kept at one sample per 10 s (720 samples over 2 h). Rupture-time shifts
are then whole samples of that lattice, and the generator must use the same lattice so that the oracle stays exact.
At 20,000 rows, 200 patches, 100 stations and 3 components that is about 9 × 10^11 per episode; the P window
(vertical, 5 samples/s, 660 s) adds about 1.3 × 10^12. At an assumed 5 × 10^9 per core-second (memory traffic, not
arithmetic, sets it) that is about 7 core-minutes per episode, under 10 box-hours per 2,000-episode season, against
about 30 for V2's labelling.
This needs checking against the real catalogue's patch counts.

## Licences

| Tool or data | Licence | How it is used |
|---|---|---|
| QSSP2017 (Pyrocko packaging, `pyrocko/fomosto-qssp2017`) | GPL-3 (the upstream GFZ copy: unverified) | separate program; its output is data |
| Pyrocko / fomosto | GPL-3 | separate program, to build the table |
| Mineos | GPL-2 or later (`COPYING`, source headers) | separate program, to build the agent's database |
| ga-wphase | GPL-2 or later (`LICENSE` is the GPL-2 text; README: "either version 2 of the License, or (at your option) any later version"; `pyproject.toml` says MIT, a conflict to raise with the authors; its bundled libtau notes LGPL) | separate program, called by the tool |
| ObsPy (TauP) | LGPL-3 | library |
| Instaseis | non-commercial clause | excluded |
| IRIS Syngine, Pyrocko's public GF stores | no terms found; no self-gravitation | not used |

The GPL FAQ: "The output of a program is not, in general, covered by the copyright on the code of the program", so
running GPL programs separately and keeping their output fits the repository's Apache-2.0 code.

## Pilot timing

One depth (20 km), the full grid (851 distances, 10 traces each, 1 sample/s, 0–7,200 s), on a 64-vCPU box
(2026-12-23):

| | Self-gravitation on (< 0.05 Hz, degree ≤ 300) | Off |
|---|---|---|
| Step 1, the Green's functions (one QSSP run, one core) | 30.8 min | 21.7 min |
| Step 2, the synthesis (17 blocks) | 27.9 min wall, the 17 blocks in parallel; 7.7 core-hours | about 6 core-hours (16 of 17 blocks: 5.7) |
| Whole build, wall | 58.7 min | |
| The stored traces | 234 MB | |
| Scratch while it runs (step 1's spectra, deleted at the end) | 11 GB | 11 GB |

- **The table:** 234 MB per depth, so 77 depths make about 18 GB, as estimated.
- **What self-gravitation changes:** a Mw 8 thrust at 20 km, vertical displacement band-passed to 1–10 mHz,
  relative rms difference between the two pilots over the W window (P to P + 15 s/°): 0.11–0.13 at 20–60°, 0.22 at
  75–89°, 1.1 at 10° (a 150 s window, mostly the long-period near field). So gravity changes the W phase by 10–20 %
  (were it all amplitude, 0.03–0.05 in Mww); the store keeps it, and AxiSEM (no gravity) stays out (S1). The
  horizontals are not compared, being wrong in both pilots (below).
- **The cost of 77 depths:** the depths are independent. With gravity a depth costs 8.2 core-hours (step 1 0.5,
  step 2 7.7); without it about 6.4. The store is about 630 core-hours, roughly 10–13 box-hours on boxes like the
  pilot's (64 vCPUs): about an hour and a half of wall time on ten of the kept boxes.
- **Scratch limits the parallelism:** each running depth needs 11 GB of scratch, so a box with about 140 GB free runs
  at most a dozen depths at once.
- **A fault found and traced: the pilot's receivers were in the ocean.** Its horizontal traces were 20–70 times too
  small (gravity on) or near zero (gravity off), while the verticals were right. `ak135-f-average` starts with 3 km
  of water, and the default `receiver_depth: 0` puts every receiver at the sea surface, inside it. Water carries no
  transverse motion and, at a free surface, almost no horizontal motion, so QSSP's north and east outputs come out
  near zero (gravity off) or wrong (gravity on, through another variable). Pyrocko's reading of them is right. On a
  test store (2026-12-23; notes in the session's scratch), compared with Mineos at 25° and 35° in 2–10 mHz (rms
  ratio QSSP / Mineos):

  | Store | Z | R | T |
  |---|---|---|---|
  | as the pilot: ocean, receivers at 0 km, gravity on | 1.01, 1.22 | 0.075, 0.092 | 0.004, 0.003 |
  | ocean, receivers at 3 km (the seafloor), gravity and dispersion on | 1.03, 1.25 | 0.91, 1.10 | 0.92, 0.86 |
  | PREM without ocean, receivers at 0 km (the same model as Mineos) | 0.92, 0.93 | 0.84, 0.89 | 0.99, 1.09 |

  The last row checks QSSP itself against Mineos on one model: within about 15 %. Two more limits on the grid:
  - **Sources in or at the bottom of the water are wrong:** a source at 2 km comes out at about 10⁻⁸ of Mineos, and
    one at 3 km (the seafloor) is also off. Sources at 4 and 6 km are right. With the ocean layer the grid starts at
    4 km (77 depths, 4–80 km). V2's faults start 5 km below sea level (Slab2 depths), so every patch is below it.
  - **Physical dispersion:** with it off, Rayleigh waves arrive 12–17 s early against Mineos; with it on, 3–5 s.
  - The choice between keeping the ocean and dropping it is decision S6.

## The W-phase store, v1 (built 2026-12-23)

Built as decided (S1, S5, S6): QSSP2017 through fomosto, `ak135-f-average` with its ocean, receivers at the seafloor,
physical dispersion and self-gravitation on, 77 depths (4–80 km), 851 distances (5–90°), 0–7,199 s at 1 sample/s.
One float32 file per depth, [851, 10, 7200] in fomosto's elastic10 order, metres per N·m for a step moment at t = 0,
with an index of the grid, model, code versions, configs and checksums (18 GB; kept on a compute box and in the
private transfer bucket, not in the repository). Ten boxes, 17:22–20:30 UTC, about 31.5 box-hours: twice the estimate
above, since each box has 32 physical cores and hyperthreads added nothing.

Checks:
1. **Against Mineos** (depths 10, 30, 60 km; 25°, 50°, 80°; Z, R, T; 2–10 mHz): rms ratio 0.83–0.98 over 0–3,600 s
   and 0.81–1.13 over the W window, cross-correlation ≥ 0.96 and ≥ 0.98. Passes.
2. **Smoothness: fails for shallow sources near the source.** From about 26 km down, neighbouring distances correlate
   ≥ 0.97 and neighbouring depths ≥ 0.998. Above it, at 5–20°, the traces carry numerical noise, mostly in the
   near-field static offset, which alternates by about ±20 % between neighbouring 0.1° distances: on the vertical up
   to 0.14–0.37 of a station's largest component at 4–17 km, 0.06 at 25 km; more on the horizontals. Raising QSSP's
   minimum harmonic degree cut-off (its notes ask for ≥ 2,000 when the static near field matters) did not remove it.
   Cause not yet found; the shallow store is not used until it is.
3. **The files equal Pyrocko's store** at every node checked (3,000 random nodes after the merge, every node per box).

Smaller: at 5° the record drifts late (energy after 3,600 s up to 8 times the early part), and two moment groups'
components match Mineos less well on their own (correlation 0.81–0.95) though the combined synthetics pass.

## The W-phase store, v1.1 (rebuilt 2026-12-24)

**Cause of v1's shallow noise.** At 10 km depth, the settings were changed one at a time.

- **Where the error sits.** It is in the high spherical-harmonic degrees at 0.1–0.5 Hz for shallow sources. It is
  present from t = 0. QSSP's sum from velocity to displacement turns it into the alternating static offsets and the
  drifts seen in the W band.
- **Ruled out:** the ocean, self-gravitation, receiver depth, the anti-aliasing setting, and the order-2 differential
  transform. Turning the transform off makes it worse.
- **Raising the slowness cut-off** from 0.4 to 0.7 or 1.0 s/km also makes it worse: more degrees bring more error.
- **The fix.** Spreading the source over a 10 km radius (QSSP's `source_patch_radius`) removes it: Z/T noise at
  10 km falls from 0.308/0.918 to 0.014/0.025. A 5 km radius cuts it only about threefold.
- **What the radius costs the signal.** The W band keeps ≥ 99.6 % of its amplitude. Surface waves are scaled by 0.94
  at 0.05 Hz, 0.76 at 0.1 Hz and 0.29 at 0.2 Hz; P by 0.87 at 0.2 Hz. So this store is for the W band only. The P
  window uses a radius of 0 (`pstore.md`).

**Did v1's noise matter?** Yes, in the W band at 5–12° for sources down to about 17 km. Against a clean reference
with the same settings:

| Depth | Failing W-window traces at 5–8° |
|---|---|
| 4–6 km | 28–35 % |
| 7–11 km | 11–17 % |
| From 18 km | ≤ 1 % |

A failing trace has an amplitude ratio outside 0.75–1.3 or a correlation below 0.95. There were no failures at
12–20°. In a moment-tensor test with 8 stations at 5–12°, |ΔMw| p95 was 0.33–0.56 at 4–6 km.

**The rebuild.** Depths 4–30 km (27 depths) were rebuilt with the 10 km radius on 3 boxes, using 10.1 box-hours (14.6
with the diagnosis). Depths 31–80 km are unchanged. The bucket prefix `v3seis/wstore_v1_1/` holds the 77 files and
`index.json`, which records the change and every file's SHA-256.

**Checks on v1.1:**

- **Mineos at 25/50/80°:** unchanged from v1. The W ratio is 0.81–1.13 and the correlation ≥ 0.977.
- **Noise at 4–30 km:** Z 0.008–0.018 and T 0.005–0.045, against up to 0.37 and 1.56 in v1.
- **W band against the clean reference:** no failing traces from 5 km down, and 0.1 % at 4 km.
- **Thrust moment-tensor test:** |ΔMw| p95 is 0.25 at 4 km, 0.15 at 5 km, 0.09 at 6 km and ≤ 0.06 from 7 km. The
  reference store is itself rough at 4–5 km.
- **The 30/31 km seam:** band-passed correlation ≥ 0.998 and rms ratio 0.965–1.055, as between other neighbouring
  depths.
- **The files:** on 2,000 random nodes the files equal Pyrocko's `Store.get`. Synthesis from them matches Pyrocko's
  engine to within 3.1 × 10⁻⁷.

**Known issues** (also in `index.json`):

- **A late drift at 5–16°** after about 3,600 s, at every depth, 31–41× Mineos at 5°. It comes from the transform
  combined with QSSP's undamping of complex frequencies. The W window is unaffected.
- **G6**, the vertical from Mxz (0.3–2.6 % of the largest component), still decorrelates at 4–10 km.
- **The 5–8° difference from Mineos** is a difference between the two methods, not noise. It appears in clean test
  stores too, PREM without ocean included.
- **Strike-slip at 4–5 km** is poorly constrained in the inversion test (Kagan p95 77–88°).
- **The Moho seam.** The P-window pilot found that a source between 17 and 18 km interpolated across the Moho is off
  by about 20 % in the P band, because QSSP puts an 18 km source in the mantle. Whether the W store's 1 km grid has
  the same seam is not yet checked.

## Status of the parts (2026-12-24)

Each part has its own document on `v3-start`. A summary of each:

- **The agent's tools and real noise (`seismic_tools.md`).**
  - Built: arrivals (TauP on iasp91), an STA/LTA picker, Mwp, and W-phase through ga-wphase on our Mineos PREM-ocean
    database. The database is byte-identical when rebuilt.
  - Against Geoscience Australia's 12 events: Mww within 0.01 for 10 of them.
  - Round trip through Pyrocko's engine at 30–80 km: Mww error −0.013 (sd 0.038). At 4–25 km on v1.1: +0.008
    (sd 0.067).
  - Noise pilot: 20 real days, 614–843 stations a day.
  - Latency: one hour of live capture per server.
  - Mwp on real P waves waits for the P-window store.
- **The oracle's seismic likelihood (`seismic_likelihood.md`).**
  - Generator synthesis and an exact likelihood, with no data reduction.
  - The post-origin noise comes from an AR model fitted on the visible hour before the origin. The oracle fits the
    same model, so it cannot miss a residual the generator put in (V2's failure mode).
  - Matches brute force to 4.4 × 10⁻¹¹ nats.
  - Cost: 1.4 box-hours per 2,000-episode season with early stages, against a target under 10.
  - **The seismic data identify the true catalogue row by minute 2–4 in every episode run.** This is decision L9.
- **The P-window store pilot (`pstore.md`).**
  - One depth costs 11.2–11.8 core-hours at 1.25 Hz.
  - The anti-aliasing factor must be 0.001, not fomosto's 0.1: at 0.1, surface waves wrap into the P window.
  - Against ray theory: onsets within 0.15 s, correlation 0.96–0.99, 51 of 51 polarities agree.
  - Proposed full store (design B): 23–32 box-hours.

## Decisions for the maintainer

**Decided 2026-12-23 (maintainer): S1–S6 all as recommended.** QSSP2017 with self-gravitation (S1); ga-wphase run
separately on our Mineos database of PREM with its ocean layer (S2); the W-phase records at 1 sample/s plus a
vertical P window at 5 samples/s (S3); the networks as listed, NIED, JP, CX and PS out until their terms are verified
(S4); Pyrocko's GPL-3 packaging of QSSP2017, run separately (S5); the ocean in the W-phase store with seafloor
receivers and sources from 4 km, no ocean in the P-window store with receivers on land (S6).

S1. **The generator.** (A) QSSP2017 as above; (B) Mineos for the long periods plus ray-theory body waves; (C)
AxiSEM (no self-gravitation, so not for W-phase). *Recommend A*: one code covers both bands, with gravity.

S2. **The W-phase tool.** (A) ga-wphase as a separate program on our Mineos/PREM database, PREM with its ocean
layer; (B) a W-phase inversion written here on the same database; (C) both, B as the tool and A as a check.
*Recommend A*: an operational code (Geoscience Australia's) is the most realistic, the probe ran it offline and
reproduced its published solutions, about 8 s per event, and running it separately keeps the repository Apache-2.0.
The licence metadata conflict (GPL text, MIT in `pyproject.toml`) is noted in the licence file either way.

S3. **The band.** (A) the W-phase band only (1 sample/s; picks from it are poor); (B) plus a vertical P window at 5
samples/s for picks and Mwp; (C) full broadband, three components at 20 samples/s over the whole record (over 100 times B's samples per
station). *Recommend B.*

S4. **The networks:** the table above, with NIED, JP, CX and PS out until their terms are verified. *Recommend as
listed.*

S5. **QSSP's licence.** Pyrocko's packaging is GPL-3, and the author's own FTP copy states none that could be read.
(A) use Pyrocko's GPL-3 packaging, as a separate program; (B) also ask the author before the store is released.
*Recommend A*; the store is the program's output.

S6. **The ocean layer in the generator's Earth model.** The ocean matters at the source (shallow subduction events:
about 0.05–0.07 in Mww in the probe) but real stations are on land, and a 1-D model must put the same water over
both. (A) The W-phase store (1 sample/s) keeps `ak135-f-average`'s ocean, with receivers at the seafloor (3 km) and
sources from 4 km; the 5 samples/s P-window store uses the model without the ocean, with receivers on land, since a
seafloor receiver under 3 km of water rings at about 4 s, which land stations never show. (B) No ocean anywhere,
receivers on land, all depths from 0 km; simpler, but the source loses the ocean's effect while the agent's PREM
database (S2) has it. (C) The ocean everywhere, receivers at the seafloor; the P window would carry the water
ringing. *Recommend A*: the right water above each source for W-phase, and land-like P waves for picks and Mwp.

