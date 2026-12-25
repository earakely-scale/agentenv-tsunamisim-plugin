# The P-window store: pilot (2026-12-24) and v1 (2026-12-25)

Status: **v1 built** (design B, approved 2026-12-24): 79 depths in the bucket under `v3seis/pstore_v1/`, verified,
28.9 of the 40 box-hours allowed, the seven boxes stopped; section "The full store, v1" below. The pilot before it
(3.8 of its 10 box-hours, on one box) measured what the store would cost and whether it is right, for decision S3 (B)
in `seismic.md`: a second table, vertical only, P − 60 s to P + 600 s at 5 samples/s, on the Earth model without the
ocean and with receivers on land (S6, A). Everything was measured on `tsunamisim-v2-season-7` (c7i.16xlarge, 32
physical cores) with Pyrocko 2026.11.20 and fomosto-qssp2017. "P" is the first arrival in the store's own model
(fomosto's `{stored:begin}`).

## Summary

- **v1, built.** Design B: 79 depths (4–80 km every 1 km, plus 9.99 and 17.99 km), 5–30° every 0.1° and 30–90° every
  0.2°, one float32 file per depth (2.3 GB in all) and `index.json`. Every node equals Pyrocko's `Store.get`, the
  engine agrees to 2.5 × 10⁻⁷, and ray theory at 30–90° gives the pilot's result at every depth from 10 km down. The
  extra depths at 9.99 and 17.99 km work (about 3 % instead of 18–21 % across the interfaces, median). The long-period
  lead is explained: crustal reverberations the ray sum lacks. 942 vCPU-hours, 1.5 times the pilot's estimate per
  depth; 28.9 box-hours, within it. Pilot results follow.
- **Cost.** At the settings the P band needs, one depth of the full table (851 distances, 5–90° every 0.1°) takes
  11.2–11.8 core-hours, 96 % of it in QSSP's synthesis step. It grows as the square of the frequency cut-off and in
  proportion to the period, the slowness cut-off and the number of distances; depth, self-gravitation and the
  antialiasing factor cost nothing.
- **Settings.** 1.25 Hz (2.5 Hz changes the P window by 1.2 % or less and costs 4–6 times as much); source radius 0
  (the W store's 10 km leaves 0.14 of a 1 Hz P); toroidal modes and self-gravitation off (no effect on the vertical in
  the P band); 0.4 s/km, to keep regional S and surface waves; and **antialiasing 0.001**: at fomosto's default 0.1,
  surface waves wrap into the P windows at 50–90° (up to 124 % off) and onset picks jump by 10 s.
- **Correctness.** Against ray theory in the store's own model at 30–85°: onsets within 0.15 s, P amplitudes within
  12 % at most distances, waveforms correlated at 0.96–0.99, every polarity right, depth phases at 0.90–0.99; regional
  onsets within 0.2 s. Against a reference with twice the period: within 1.2 % in the P window and 2 % over the whole
  window, and an Mwp-like integral within 1 % beyond 15°. One consequence for the desk: the store's model (an 18 km
  crust) puts P 1.5 s (teleseismic) to 3 s (regional) earlier than iasp91 and ak135, so the desk's travel times must
  come from the same model.
- **Grid.** The W store's 1-km depth grid gives 1.5–3.6 % in the P window (5, 15 and 40 km), except across the model's
  Moho (18 km), where interpolation is off by 20 % unless a node sits just above it (likewise at 10 km, which v1
  tested). The W store's shallow near-field noise does not appear, from 5 km either. A 0.1° distance step gives 1–4 %
  at regional distances, 0.2° gives 0.4–2 % at teleseismic ones. No practical grid interpolates the regional later
  phases over the whole window (0.6 at 0.1°).
- **The full store.** Recommended, B: the stock layout, 0.1° to 30° and 0.2° beyond, 79 depths: about 630 core-hours,
  23–32 box-hours, 2.3–3.2 hours on ten boxes. A (0.1° throughout) costs 910 core-hours; C (B with a start time per
  receiver) 380, but its long periods late in the window are off by up to 46 %.

## What was run

Every store: QSSP2017 through fomosto, `ak135-f-average-no-ocean`, receivers at 0 km, `elastic10` displacement (the
vertical is 4 of its 10 traces), 5 samples/s, physical dispersion on, cut to P − 60 s … P + 600 s. Unless a row says
otherwise: frequency cut-off 1.25 Hz, slowness cut-off 0.4 s/km, toroidal modes off, self-gravitation off, source
patch radius 0, antialiasing factor 0.1, and fomosto's single start time for all receivers.

| Store | Depths (km) | Distances | What differs | Purpose |
|---|---|---|---|---|
| `s_*` (15 stores) | 15 (and 4, 40, 80) | 5–90° every 5° | a 204.8 s window, one setting changed each | what drives the cost |
| `p1` | 15, 40 | 5–90° every 0.1° (851) | — | the cost per depth at full size; smoothness |
| `r_p02` | 15, 40 | 5–90° every 5° | slowness cut-off 0.2 s/km | first checks; slowness cost |
| `r_f25p02` | 15, 40 | 5–85° every 10° | 2.5 Hz and 0.2 s/km | frequency cut-off |
| `r_sge` | 15 | 5–90° every 5° | self-gravitation on | gravity in the P band |
| `r_aa01`, `r_aa001` | 15 | 5–90° every 5° | antialiasing 0.01, 0.001 | wrap-around |
| `r_t16`, `r_t16a` | 15 | 5–90° every 5° | twice the period (16,384 samples); `r_t16a` also antialiasing 0.001 | wrap-around references |
| `r_red`, `r_red3` | 15 | 5–90° every 5° | a start time per receiver, half the period; antialiasing 0.01, 0.001 | the cheaper window |
| `r_red40` | 40 | 5–90° every 5° | as `r_red3` | the cheaper window at 40 km |
| `nA`, `nB` | 14, 16; 10, 20 | 5–90° every 5° | — | depth spacing at 15 km |
| `nA5` | 14.5, 15.5 | 5–90° every 5° | antialiasing 0.001 | depth spacing at 15 km |
| `nC5` | 39–41 every 0.5 | 5–90° every 5° | antialiasing 0.001 | depth spacing at 40 km |
| `nD5` | 17–19 every 0.5 | 5–90° every 5° | antialiasing 0.001 | depth across the model's Moho (18 km) |
| `nE5` | 4.5–5.5 every 0.5 | 5–90° every 5° | antialiasing 0.001 | depth spacing for shallow sources |
| `r_d5` | 5 | 5–15° every 0.1° | antialiasing 0.001 | smoothness and near-field noise for shallow sources |
| `r_d10`, `r_d60` | 15 | 10–15°, 60–65° every 0.1° | antialiasing 0.001 | distance spacing, smoothness |
| `r_d05a`, `r_d05b` | 15 | 5–8°, 10–13° every 0.05° | antialiasing 0.001 | the 0.1° grid's own midpoint |

The checks use three mechanisms (a 20° thrust, a vertical strike-slip and a 45° normal fault, each at one azimuth),
the vertical component and two bands: 0.05–1 Hz with a 1 s triangle source time function ("hf", the picks and Mwp
band) and 0.005–0.1 Hz with a 10 s triangle ("lf"); "raw" is the 1 s triangle alone, unfiltered. Differences are
relative rms, |a − b| / |b|, over P − 5 s … P + 60 s ("P window") or the whole 660 s ("full").

One caution for anyone repeating this: fomosto puts QSSP's source at 0.001 × the distance step from the pole, so every
distance in a store is long by that much: 11 m at 0.1°, 556 m in the 5° test stores. The 556 m delays P by
0.03–0.07 s, which alone makes a 5° store differ from `p1` by 0.05–0.15 in the hf P window at 5–45°. Stores on
different steps are therefore not compared directly here.

## The settings

- **Source patch radius: 0.** QSSP spreads the source over a disk of this radius, which scales harmonic degree l =
  R·2πf·p down. From QSSP's own formula (`qpgrnspec.f`), at 1 Hz a 10 km radius (the setting that removed the W-phase
  store's shallow near-field noise) leaves 0.14 of a 30° P wave and nothing of Pn; 2 km leaves 0.86 of Pn; 0.5 km
  leaves at least 0.97 of P, Pn and Sn. The W store's fix does not carry over: the P store keeps 0 (at most 0.5 km).
- **Toroidal modes: off.** They feed only the horizontals: on and off, the four vertical traces are bit-identical
  (`s_f125` against `s_f125t0`). Off saves 13 % of step 1.
- **Self-gravitation: off.** With and without it (`r_sge` against `r_aa01`, 10–45°): hf 0.002 or less in the P window
  and 0.006 or less over the full window; lf 0.01–0.05 over the full window. It costs 9 % more in step 1.
- **Frequency cut-off: 1.25 Hz** (fomosto's default is the Nyquist, 2.5 Hz). QSSP cuts its spectra sharply at it.
  Against the full 2.5 Hz (`r_f25p02` against `r_p02`, 15 and 40 km, 5–85°, with the 1 s triangle): 0.001–0.012 in the
  hf P window, 0.02 or less over the full window, onsets within 0.02 s. A source shorter than about 1 s would show the
  cut. 2.5 Hz costs 4.4 times as much in step 1 and 6.4 times per distance in step 2.
- **Slowness cut-off: 0.4 s/km.** The 660 s window holds S, Lg and surface waves at short and middle distances, which
  at 2.5–3 km/s need 0.35–0.4 s/km. At 0.2 s/km step 2 costs a half to a third, but the records lose those phases
  (picks and Mwp do not use them, but the agent would see records that no station records).
- **Antialiasing factor: 0.001, not the default 0.1.** The pilot's main finding; next section.
- **Time window.** fomosto gives every receiver one start time, P − 60 s at 5° (about 10 s after the origin), so
  QSSP's period must reach P + 600 s at 90°: about 1,370 s, which at 0.2 s rounds up to 8,192 samples (1,638.4 s).

## Wrap-around: the antialiasing factor

QSSP works in the frequency domain, so its records are periodic: whatever arrives more than one period after the
window start comes back at the start, damped only by the antialiasing factor. With the 0.4 s/km cut-off the records
carry surface waves, which on the vertical are much larger than P. At 50–90° they arrive 1,600–3,300 s after the
origin, beyond the 1,638 s period, and land in the P windows.

The reference is `r_t16a`: twice the period (16,384 samples, 3,277 s) and antialiasing 0.001, so what wraps into it
has travelled more than 3,277 s and is damped a thousandfold. Against it, 15 km, 5–90° every 5°, the three mechanisms,
relative rms:

| Store | Window | Antialiasing | hf, P window, 5–10° / 15–45° / 50–90° | hf, the whole window | lf, the whole window |
|---|---|---|---|---|---|
| `p1` | stock | 0.1 | 0.005–0.07 / 0.019 or less / 0.02–1.24 | up to 1.97 | up to 5.2 |
| `r_aa01` | stock | 0.01 | 0.0005 / 0.0003 / 0.002–0.12 | up to 0.20 | up to 0.52 |
| `r_aa001` | stock | 0.001 | 0.0006 / 0.0008 / 0.0006–0.012 | 0.020 or less | 0.053 or less |
| `r_t16` | stock, twice the period | 0.1 | 0.007 / 0.010 / 0.010 | 0.014 or less | 0.18 or less |
| `r_red` | per receiver, half the period | 0.01 | 0.0009 / up to 0.25 (30°) / 0.046 | up to 0.21 | up to 0.14 |
| `r_red3` | per receiver, half the period | 0.001 | 0.0012 / up to 0.025 (30°) / 0.0046 | 0.021 or less | 0.04–0.46 at 45–90° |

With the default 0.1 the stock store is wrong wherever surface waves wrap: at 50–90° the P window is off by up to
124 %, an onset picker on the unfiltered record triggers up to 10 s early, and at 5–10° a long-period ramp before P
reaches 0.2–0.8 of the P peak (`r_p02`, `r_sge`). At 0.01 the P window is still off by up to 12 % at 50–90°. At 0.001
the P window is within 1.2 % and the whole window within 2 % in hf and 5 % in lf, at no extra cost (step 1 1,413 s
against 1,422 s): this is the setting for the store. (Pyrocko's configuration for its QSSP-PPEG variant sets 1e-10.)

The per-receiver window (the cheaper layout, next sections) needs 0.001 as well: at 0.01 the short-period surface
waves at 30–45°, which arrive 760–1,000 s after P, wrap into the P window (0.25 at 30°). At 0.001 its P window is
right (hf 2.5 % at 30°, 1.2 % at 35°, 0.75 % or less elsewhere; lf 2.4 % or less), but late in the window its long
periods are not: lf 0.04–0.46 and unfiltered 0.8–3.4 at 45–90°, where the stock layout gives 0.053 and 0.19. `r_red40`
against `nC5` at 40 km shows the same (lf up to 0.32).

On the unfiltered record, below about 0.005 Hz, no two stores agree at 5–10° (up to 0.34–0.57 at 5°, and onset picks
that differ by 10 s for one mechanism, `r_t16a` included); every band above 0.005 Hz agrees.

**Mwp.** Mwp integrates the P displacement in time and takes its peak, which leans on the long periods. As a broadband
sensor would record it (the displacement through a causal two-pole high-pass at 1/120 Hz, STS-2-like), the peak of the
integral over P … P + 25, 60 or 120 s, against `r_t16a`: `r_aa001` 0.995–1.008 beyond 15° and 0.86–1.07 at 5–10°;
`r_red3` 0.984–1.017 and 0.91–1.06; `r_red40` against `nC5` 0.967–1.012 beyond 15°. With a 1/360 Hz high-pass
(STS-1-like), beyond 15°: `r_aa001` 0.98–1.006 to P + 60 s and up to 1.08 to P + 120 s; `r_red3` 0.98–1.04. Without
any high-pass the integral is unstable at 5–10° in every store, the reference included.

## Cost

**Per depth at full size** (`p1`: 851 distances, the 8,192-sample period; about 28 of the box's 32 cores busy):

| | 15 km | 40 km |
|---|---|---|
| Step 1, the spectra (one QSSP run on one core) | 1,422 s | 1,471 s |
| Step 2, the synthesis (17 blocks of up to 51 distances, 4 runs each) | 41,099 s | 38,676 s |
| Per depth | 11.8 core-hours | 11.2 core-hours |

A block of 51 distances took 2,333–2,520 s: 12.1 s per distance and run. `p1`'s two depths took 1 h 45 min on 20
workers. Each running depth holds 13 GB of scratch (step 1's spectra) until it finishes; the stored result is 112 MB
per depth (all ten traces; 45 MB for the four vertical ones); a worker needs about 200 MB of memory.

**What drives it.** One setting changed at a time, 15 km, 18 distances, a 204.8 s period (1,024 samples), about 15
runs sharing the box; seconds of step 1 and of step 2:

| Setting | Step 1 | Step 2 |
|---|---|---|
| Frequency cut-off 0.5 / 1.0 / 1.25 / 1.5 / 2.0 / 2.5 Hz | 35 / 133 / 202 / 283 / 484 / 727 | 12 / 49 / 74 / 108 / 179 / 345 |
| Slowness cut-off 0.2 / 0.3 / 0.4 s/km (at 2.5 Hz) | 640 / 704 / 727 | 177 / 295 / 345 |
| Slowness cut-off 0.2 s/km at 1.25 Hz | 170 | 38 |
| Toroidal modes off (1.25 Hz) | 175, against 202 | 74, the same |
| Self-gravitation on (2.5 Hz) | 743 | 325 |
| Depth 4 / 15 / 40 / 80 km (2.5 Hz) | 723 / 727 / 746 / 747 | 329 / 345 / 363 / 319 |

At the full period (1.25 Hz):

| Change | Step 1 | Step 2 |
|---|---|---|
| Period doubled (`r_t16` against `r_aa01`) | 2,995 against 1,416 s (×2.1) | 2,291 against 946 s (×2.4) |
| Period halved by a start time per receiver (`r_red` against `r_aa01`) | 818 against 1,416 s (×0.58) | 563 against 946 s (×0.60) |
| 2.5 Hz against 1.25 Hz at 0.2 s/km (`r_f25p02` against `r_p02`) | 5,362 against 1,206 s (×4.4) | 1,022–1,026 s for 9 distances against 635 s for 2 × 18: ×6.4 per distance |
| Slowness cut-off 0.2 against 0.4 s/km (`r_p02` against `r_aa01`) | 1,206–1,212 against 1,416 s (×0.85) | 635 s for 2 × 18 distances against 946 s for 18 (×0.34 per distance) |
| Antialiasing factor 0.01 and 0.001 against 0.1 | 1,416 and 1,413 against 1,422 s | — |

So the cost grows as about the square of the frequency cut-off, in proportion to the period (step 2 a little faster:
1.03 s per distance and run at 1,024 samples, 12.1–13.1 s at 8,192), and step 2 in proportion to the slowness cut-off
and to the number of distances. Depth, self-gravitation and the antialiasing factor cost little or nothing; toroidal
modes cost 13 % of step 1 and nothing on the vertical. Step 2 is 96 % of the total, so the distance grid, the period
and the slowness cut-off are the levers; the frequency cut-off is fixed by the band.

## Correctness

**Against ray theory.** Every node of `r_aa001` (15 km, antialiasing 0.001) against an independent calculation in the
store's own model (Pyrocko's cake): the direct P with its geometric spreading, radiation pattern, free-surface
conversion and the model's attenuation (t*, with its dispersion about 1 Hz), plus pP and sP with their reflection
coefficients; both convolved with the same triangle and filtered the same way. Onsets are picked the same way on both:
the 1 s triangle alone, no filter, the first sample above 10 % of the P peak. The 5° store's source offset (above)
makes QSSP 0.03–0.07 s late here. Over the three mechanisms:

| Distances | Onset, QSSP − ray | P peak, QSSP / ray (hf) | Correlation, P (hf) | Correlation, P + pP + sP (hf) | Polarity |
|---|---|---|---|---|---|
| 30–85° (12 nodes) | −0.14 … −0.04 s | 0.94–1.63; medians 1.01–1.10 | 0.96–0.99 | 0.90–0.99; rms ratio median 0.99–1.04 | 36 of 36 |
| 20–25° (2 nodes) | +0.02 … +0.17 s | 1.5–3.2 | 0.72–0.90 | 0.70–0.86 | 6 of 6 |
| 5–15° (3 nodes) | +0.03 … +0.17 s | 0.4–2.8 | 0.53–0.94 | 0.54–0.92 | 9 of 9 |

At teleseismic distances QSSP and ray theory agree: onsets within 0.15 s, P amplitudes within 12 % at 35–85° except
50° (1.25–1.63 at 30° and 50°, where the curvature of the travel-time curve, from which the ray amplitude comes, drops
to a third and to two thirds of its neighbours'; at 90°, excluded, the model's D'' kink makes it meaningless),
waveforms correlated at 0.96–0.99 and every polarity the same. The depth phases agree as a group (0.90–0.99); their
single peaks are within 0.8–1.5 for the thrust and the normal fault (the strike-slip's pP is near-nodal at this
azimuth, so its peak is not a fair test). At 5–25° a single ray is not a fair reference: the upper-mantle
triplications (15–30°) and the crustal phases Pn, Pg and PmP (5–15°) put several arrivals in the first seconds, which
QSSP has and one ray does not; there the onsets still agree to 0.2 s. On `p1`'s 0.1° nodes at 5–15° (15 km, thrust),
QSSP's onset minus cake's first-P time has a median of −0.02 s (5–95 %: −0.14 … +0.11 s). In lf the group correlates
at 0.91–0.98, with QSSP 1.3–1.5 s ahead of the ray sum (median); a P-only test at 40 km put it 0.7–0.9 s ahead of the
dispersive ray pulse. This pilot did not explain that lead (v1 did: the crust's reverberations, below); it is 1–10 %
of the periods in that band and does not reach the hf onsets.

At 40 km (`nC5`, antialiasing 0.001) the teleseismic numbers are the same: onsets 0.06–0.15 s ahead of the ray, P
amplitude 0.87–1.03 at 35–85° except 50° (1.08–1.16; 1.25–1.37 at 30°), correlation 0.97–0.99, P + pP + sP 0.90–0.97,
every polarity the same; regional onsets within 0.12 s. One regional case shows the record's floor: at 5° the normal
fault's direct P is near-nodal, and the 10 % onset picker triggers 8 s early on the level before P. That level is
acausal ringing from QSSP's sharp cut at 1.25 Hz, where the 1 s triangle still passes about a fifth of its spectrum:
on the unfiltered record it peaks 1.2–1.8 s before P at 2–5 % of a normal P peak (15 and 40 km, 5–10°, either window
layout). A longer rupture has less spectrum at 1.25 Hz and so less ringing (not measured here).

**Against iasp91 and ak135** (ObsPy's TauP). Both put the first P later than the store's model does: QSSP's onset
minus iasp91 is −1.56 … −1.76 s at 30–85° and −2.95 … −3.33 s at 5–15° from 15 km (ak135 within 0.1 s of iasp91), and
cake's P in the store's model minus iasp91 is −1.34 … −1.55 s and −2.99 … −3.44 s; from 40 km, below both models'
Moho, −0.64 … −0.81 s at 30–85°. So QSSP is right for its model and the difference is the model:
`ak135-f-average-no-ocean` has an 18 km crust (Moho at 18 km, 8.04 km/s below), iasp91 and ak135 a 35 km one. For V3
this matters wherever a tool turns picks into a location: if the seismic desk locates with iasp91 or ak135 tables
while the records follow the store's model, picks from a 15 km source are 1.5 s early teleseismically and 3 s
regionally: an origin-time shift plus a residual that depends on distance and depth. The desk's travel times should
come from the store's model (cake, which this pilot used), or the store should use a model with a continental crust.

## Grid spacing

The oracle and the generator read the same table through the same interpolation, so interpolation error does not break
exactness; it is a realism question: how far a station between two nodes is from what QSSP would give there.

**Distance.** Each neighbour shifted to the target's P time, then averaged ("P-aligned linear"; plain linear and
nearest-node are far worse, 0.5–1.4), on clean fine segments (15 km, 1.25 Hz, antialiasing 0.001): `r_d05a` and
`r_d05b` every 0.05°, `r_d10` and `r_d60` every 0.1°. A grid's worst case is its midpoint, so a 0.1° grid is tested by
rebuilding a node from the nodes 0.05° either side, and so on. Median (90th percentile) relative rms, hf:

| Distances, window | 0.1° grid | 0.2° grid | 0.4° grid | 1° grid |
|---|---|---|---|---|
| 5.15–7.85°, P − 5 … P + 25 s | 0.006 (0.012) | 0.023 (0.043) | — | — |
| 5.15–7.85°, P − 5 … P + 60 s | 0.022 (0.062) | 0.066 (0.18) | — | — |
| 10.15–12.85°, P − 5 … P + 25 s | 0.029 (0.045) | 0.103 (0.165) | — | — |
| 10.15–12.85°, P − 5 … P + 60 s | 0.040 (0.065) | 0.131 (0.213) | — | — |
| 10.5–14.5°, P − 5 … P + 25 s | — | 0.105 (0.162) | 0.28 | 0.42 |
| 10.5–14.5°, P − 5 … P + 60 s | — | 0.128 (0.207) | 0.31 | 0.44 |
| 60.5–64.5°, P − 5 … P + 25 s | — | 0.004 (0.004) | 0.014 | 0.066 |
| 60.5–64.5°, P − 5 … P + 60 s | — | 0.017 (0.022) | 0.055 | 0.148 |
| 60.5–64.5°, the whole 660 s | — | 0.068 (0.215) | 0.225 | 0.568 |
| 5–13°, the whole 660 s | 0.56–0.68 | 1.1–1.2 | — | — |

The two independent 0.2° tests at 10–14° agree (0.103 and 0.105). In lf the P windows are within 0.005 at 0.1° and
0.012 at 0.2°. So at regional distances a 0.1° grid reproduces the P window to 1–4 % (median) and a 0.2° grid to
2–13 %, while at teleseismic distances 0.2° is already within 2 %. Over the whole window no practical grid
interpolates the later phases at regional distances (S, Lg and surface waves move out at other speeds than P): 0.6 at
0.1°, about 1 at 0.2°. If the agent is to see those phases faithfully at 5–30°, the stations' records need a
phase-aware interpolation or a finer grid there; picks and Mwp use only the P window.

**Smoothness** (P-aligned, P − 5 … P + 60 s, neighbouring nodes): at 0.1°, correlation 0.92–0.996 at 10–15° and
0.997–0.999 at 60–65° in hf, 0.999 or more in lf; at 0.05° on 5–8°, median 0.992–0.997 (lowest 0.78–0.92) in hf and
0.998 or more in lf, with QSSP's onset 0.015–0.105 s after cake's P (5–95 %); from 5 km (`r_d5`, 5–15° every 0.1°),
median 0.98 (lowest 0.62–0.77) in hf and 0.996 or more in lf, onsets −0.05 … +0.18 s from cake's P (5–95 %). The W
store's shallow near-field noise (alternating ±20 % between 0.1° neighbours at 4–17 km) does not appear: the second
difference of the late level (P + 500 … P + 600 s) between neighbours is at most 0.0005 of the record's peak from 5 km
(`r_d5`), 0.0002 in `r_d10` and 0.014 in `p1` at 5–20° (15 and 40 km). In `p1` itself (antialiasing 0.1) the neighbour
correlation falls to 0.93–0.95 (median) at 60–88°, with pairs down to −0.2 at 50–60°: the wrapped surface waves, not
noise in the method.

**Depth.** Plain linear interpolation between depths (aligning on P first would misalign the depth phases, which move
the other way; it is 1.6–2 times as far off). A grid's worst case is again its midpoint. Relative rms, hf, median
(90th percentile):

| Depth grid | Where, stores | Distances | P − 5 … P + 25 s | The whole window |
|---|---|---|---|---|
| 1 km | 15 km: `r_aa001` from `nA5` (14.5, 15.5) | 5–30° / 30–90° | 0.023 (0.041) / 0.021 (0.025) | 0.005 / 0.011 |
| 1 km | 40 km: `nC5` (39.5, 40.5) | 5–30° / 30–90° | 0.016 (0.024) / 0.015 (0.019) | 0.003 / 0.008 |
| 1 km | 5 km: `nE5` (4.5, 5.5) | 5–30° / 30–90° | 0.036 (0.064) / 0.033 (0.050) | 0.013 / 0.021 |
| 1 km, nearest node instead | 5, 15 and 40 km | 5–90° | 0.11–0.18 | 0.03–0.09 |
| 2 km | 40 km: `nC5` (39, 41) | 5–30° / 30–90° | 0.062 (0.092) / 0.059 (0.072) | 0.011 / 0.031 |
| 2 km | 15 km: `r_aa01` from `nA` (14, 16) | 10–45° | 0.087–0.089 (0.11–0.16) | 0.017–0.030 |
| 10 km | 15 km: `r_aa01` from `nB` (10, 20) | 10–45° | 0.71–0.74 | — |
| 1 km, across the Moho | 17.5 km: `nD5` from 17 and 18 | 5–30° / 30–90° | 0.18 (0.27) / 0.21 (0.24) | 0.17 / 0.20 |
| 1 km, just below it | 18.5 km: `nD5` from 18 and 19 | 5–30° / 30–90° | 0.015 (0.025) / 0.016 (0.019) | 0.010 / 0.009 |

The error grows as the square of the spacing (×3.9 from 1 to 2 km at 40 km); P − 5 … P + 60 s gives the same numbers
(up to 0.049 at 5 km); in lf every case is 0.006 or less. So the W store's 1-km depth grid serves the P store too, at
1.5–3.6 % (median) in the P window, the most for shallow sources, whose depth phases follow P closely; a 2-km grid
would be 6–9 % at 15–40 km.

Except across a discontinuity of the model. A source's radiation depends on the rock around it, so the records jump
where the source depth crosses the Moho (18 km; 6.8 to 8.04 km/s), and QSSP puts a source at exactly 18 km below it. A
source at 17.5 km built from 17 and 18 km is off by 18–21 % (median) in hf and 12–20 % in lf; at 18.5 km, from 18 and
19, by 1.5 %. The model has a second jump at 10 km (5.8 to 6.8 km/s), not tested here (v1 tested it: the same, below).
The store therefore needs a depth just above each discontinuity in its source range (9.99 and 17.99 km, say: two more
depths, 3 % more cost) and a reader that never interpolates across one. The W store's 1-km grid crosses the same two
depths; this pilot did not check it.

## The full store: three designs

Common to all three: 79 depths, 4–80 km every 1 km (as the W store; 1.5–3.6 % in the P window, above) plus 9.99 and
17.99 km (the discontinuities, above); 5–90°; P − 60 … P + 600 s at 5 samples/s; 1.25 Hz, 0.4 s/km, toroidal modes and
self-gravitation off, source radius 0, antialiasing 0.001; per depth, the four vertical traces exported with a start
time per node, as the pilot's `pexport.py` does. Costs come from `p1` (step 1 0.40 core-hours per store and depth;
step 2 47 s per distance, four runs of 11.7 s, with about 28 cores busy) and the measured ratios for the per-receiver
window (×0.58 and ×0.60). Box-hours at 20–28 core-hours each: the W store ran at 20 on ten boxes, `p1` at 28 on one.

| | A: 0.1° throughout | B: 0.1° to 30°, 0.2° beyond | C: B with a start time per receiver |
|---|---|---|---|
| Distances per depth | 851, one store | 251 (5–30°) + 301 (30–90°), two stores | as B |
| Period | 8,192 samples | 8,192 samples | 4,096 samples |
| Core-hours per depth | 11.5 | 8.0 | 4.8 |
| The store, 79 depths | 910 core-hours; 32–45 box-hours | 630; 23–32 | 380; 14–19 |
| Wall time on ten boxes | 3.2–4.5 h | 2.3–3.2 h | 1.4–1.9 h |
| Scratch per running depth | 13 GB | 13 GB | 6.5 GB |
| Exported, vertical only | 3.5 GB | 2.3 GB | 2.3 GB |
| Distance interpolation, hf P window, median | 1–4 % regional; teleseismic at most B's | 1–4 % regional, 0.4–2 % teleseismic | as B |
| Against `r_t16a`, relative rms | `r_aa001`: hf 1.2 % or less in the P window, 2.0 % over the whole window; lf 5.3 % or less | as A | `r_red3`: hf 2.5 % or less in the P window, 2.1 % over the whole window; lf 4–46 % at 45–90° |
| Mwp-like peak (1/120 Hz high-pass, to P + 25 … 120 s), against `r_t16a` | within 1 % beyond 15°; 0.86–1.07 at 5–10° | as A | within 2 % beyond 15° (3.3 % at 40 km); 0.91–1.06 at 5–10° |
| New machinery | none | the export and its reader take two distance steps | B's, plus `pbuild_red.py`: a 20-line patch of two Pyrocko internals |

**Recommendation: B.** It is the cheapest design whose nodes are right over the whole window and in both bands: the
stock fomosto layout with antialiasing 0.001, which this pilot checked against the twice-as-long reference
(`r_aa001`), and the only change from A is a 0.2° step beyond 30°, which reproduces the teleseismic P window to
0.4–2 % (median) and saves 280 core-hours (10–14 box-hours, about an hour on ten boxes). The 0.1° step stays where the
regional phases change fastest (5–30°).

- **A** if the maintainer prefers one store per depth on the W store's 0.1° grid: 280 core-hours more for a smaller
  teleseismic interpolation error than B's 0.4–2 %.
- **C** only if the P store will be read in the P window alone (picks and Mwp): it is right there and 40 % cheaper
  than B (380 core-hours, 14–19 box-hours), but its long periods late in the window are off by up to 46 % at 45–90°,
  and it rests on a patch of two Pyrocko internals that a Pyrocko upgrade could break.

Levers not taken: a slowness cut-off of 0.2 s/km makes step 2 a half to a third as costly but drops regional S, Lg and
surface waves from the records; a 2-km depth grid halves any design but raises the depth-interpolation error from
1.5–2.3 % to 6–9 %; a shorter stored window does not help the stock layout, whose period is set by the spread of P
times across 5–90° (stores split into distance segments whose P times differ by less than 160 s would reach C's 4,096
samples, and presumably C's long-period error; not tested).

## The full store, v1 (built 2026-12-25)

Design B as the maintainer approved it on 2026-12-24, with the settings this pilot validated: 79 source depths
(4–80 km every 1 km, plus 9.99 and 17.99 km), 5–30° every 0.1° and 30–90° every 0.2°, P − 60 s … P + 600 s at 5
samples/s, vertical only; 1.25 Hz, slowness cut-off 0.4 s/km, toroidal modes and self-gravitation off, source patch
radius 0, antialiasing 0.001, `ak135-f-average-no-ocean`, receivers at 0 km. Built on seven boxes
(`tsunamisim-v2-season-3`, 4, 5, 6, 7, 10 and 11, c7i.16xlarge) from 00:54 to 05:36 UTC: 28.9 box-hours of the 40
allowed, verification included. In the bucket: `v3seis/pstore_v1/`.

### What is in the bucket

- **`v3seis/pstore_v1/`**: `pz_d{depth_m:05d}m.npy`, one per depth (`pz_d04000m.npy` … `pz_d80000m.npy`, with
  `pz_d09990m.npy` and `pz_d17990m.npy`), float32 `[551, 4, 3300]` = distance × component × time, 29 MB each, 2.3 GB
  in all; and `index.json` (the W store's layout: grid, component mapping, signs, synthesis formula, settings,
  versions, per-file SHA-256, per-node start times, the verification below and the known issues).
- **`v3seis/pstore_v1_build/`**: per depth, the sidecar `pz_d…m.json` (distances, start times, P times, every check),
  `rays_d…m.json` (the ray-theory rows), `meta_d…m.tgz` (both stores' config, `extra/qssp` and logs) and the
  post-processing log; `tests/` holds the discontinuity and lead tests below.

### Reading it

- **Distances:** indices 0–250 are 5.0–30.0° every 0.1° (store segment a), 251–550 are 30.2–90.0° every 0.2° (segment
  b). Angles on QSSP's sphere (6,371 km).
- **Time:** sample n of node i is at `t0_s[i] + 0.2 n` s after the origin. `t0_s` (in `index.json`) is the node's
  first P in the store's own model minus 60 s, on the nearest 0.2 s sample (within 0.1 s). Nodes start at different
  times, so interpolating between nodes means putting them on one time base first.
- **Components and signs:** the four vertical traces of Pyrocko's `elastic10` scheme (its 5, 6, 7 and 9), positive
  **down**, in metres per N·m for a step moment at t = 0. For a moment tensor (NED) and azimuth a: f0 = mnn cos²a +
  mee sin²a + mne sin 2a, f1 = mnd cos a + med sin a, f2 = mdd, f5 = mnn sin²a + mee cos²a − mne sin 2a; u_down = f0
  G0 + f1 G1 + f2 G2 + f5 G3 and u_up = −u_down.
- **Depth:** interpolate only within a layer: 4–9.99, 10–17.99 and 18–80 km. QSSP puts a source that sits exactly on
  an interface in the layer below, so 10 and 18 km are lower-crust and mantle sources.

### The 10 km discontinuity, tested first

The pilot had tested only the Moho. Before the full run, three test stores on season-7 (5–90° every 5°, the v1
settings): `nF5` (9–11 km every 0.5 km), `nG5` (9.99 and 17.99 km) and the pilot's `nD5` (17–19 km every 0.5 km).
Plain linear interpolation in depth against the store at the target depth, the three mechanisms, relative rms, median
(90th percentile), at 5–30° / 30–90°:

| Target, from | hf, P − 5 … P + 25 s | lf, the whole window |
|---|---|---|
| 9.5 km from 9 and 9.99 (the design) | 0.031 (0.060) / 0.029 (0.042) | 0.006 / 0.002 |
| 9.5 km from 9 and 10 (across the interface) | 0.187 (0.201) / 0.185 (0.205) | 0.193 / 0.142 |
| 10.5 km from 10 and 11 | 0.021 (0.037) / 0.022 (0.028) | 0.004 / 0.002 |
| 9.99 km taken as 10 (the jump itself) | 0.36 / 0.36 | 0.37 / 0.28 |
| 9.5 km taken as 9.99 (nearest node, for scale) | 0.17 / 0.13 | 0.04 / 0.04 |
| 17.5 km from 17 and 17.99 (the design) | 0.022 (0.039) / 0.021 (0.026) | 0.005 / 0.001 |
| 17.5 km from 17 and 18 (across the Moho) | 0.178 (0.271) / 0.207 (0.238) | 0.195 / 0.150 |
| 18.5 km from 18 and 19 | 0.015 (0.025) / 0.016 (0.019) | 0.002 / 0.002 |

The 10 km interface matters as much as the Moho: across it interpolation is off by 19 % (median; the Moho 18–21 %),
and the records jump by 36 % between 9.99 and 10 km. With the node just above it, 9.5 km comes out within about 3 %
(median), as close as inside a layer. So the design's two extra depths work, and a reader must keep to a layer.

### Verification

Every depth was checked on the box that built it, right after its two stores finished (`pv1post.py`), and all files
again on season-7 after download from the bucket (`pv1final.py`).

**Against Pyrocko.** Every node of every file equals `Store.get` on its store (exact). Pyrocko's engine (an `MTSource`
with a random moment tensor, a `Target` at the node's distance and a random azimuth, vertical up, nearest neighbour),
at 12 nodes per depth, equals the synthesis formula above on the exported file to 2.5 × 10⁻⁷ (relative maximum
difference; float32 rounding), which also fixes the sign.

**Integrity.** No missing, padded or non-finite trace; every node has exactly 3,300 stored samples. The SHA-256 that
season-7 recomputed after download matches the building box's for all 79 files, and every upload returned HTTP 200.

**The seam at 30°.** Segment a's last node against segment b's first (the same distance from two stores): at most
0.19 % (hf P window), 0.32 % (hf and unfiltered, whole window) and 0.09 % (lf), any depth and mechanism.

**Against ray theory** (the pilot's check, every 1° at 5–89°, the three mechanisms, 6,715 nodes of which 8 have no
usable ray), at 30–90°, 5–95 % range (median), number of node × mechanism pairs in brackets in the first column:

| Depths, distances | Onset, QSSP − ray (s) | Correlation, P (hf) | Correlation, P + pP + sP (hf) | P peak, QSSP / ray | Same polarity, all (P radiation over 0.2) | lf lag, P + pP + sP (s) |
|---|---|---|---|---|---|---|
| 4–7 km, 30–60° (270) | −0.16 … −0.03 (−0.10) | 0.65 … 0.83 (0.72) | 0.91 … 0.99 (0.97) | −1.59 … 1.77 (1.09) | 0.689 (0.533) | −1.58 … 0.11 (−1.00) |
| 4–7 km, 60–90° (270) | −0.18 … −0.04 (−0.14) | 0.62 … 0.89 (0.76) | 0.89 … 0.99 (0.97) | −1.20 … 1.72 (1.14) | 0.904 (0.856) | −1.43 … −0.74 (−1.01) |
| 7–10 km, 30–60° (360) | −0.16 … −0.09 (−0.14) | 0.76 … 0.95 (0.91) | 0.92 … 0.99 (0.97) | −1.20 … 1.37 (1.06) | 0.753 (0.996) | −1.87 … −0.00 (−1.34) |
| 7–10 km, 60–90° (360) | −0.18 … −0.12 (−0.15) | 0.75 … 0.96 (0.93) | 0.91 … 0.98 (0.97) | −1.26 … 1.29 (1.07) | 0.758 (1.000) | −1.90 … −0.81 (−1.34) |
| 10–18 km, 30–60° (810) | −0.17 … −0.09 (−0.14) | 0.94 … 0.98 (0.97) | 0.91 … 0.98 (0.96) | 0.68 … 1.30 (1.04) | 1.000 (1.000) | −1.85 … −0.14 (−1.44) |
| 10–18 km, 60–90° (810) | −0.18 … −0.12 (−0.16) | 0.95 … 0.99 (0.97) | 0.93 … 0.98 (0.96) | 0.70 … 1.24 (1.04) | 1.000 (1.000) | −1.82 … −1.03 (−1.42) |
| 18–41 km, 30–60° (2067) | −0.17 … −0.10 (−0.14) | 0.96 … 0.99 (0.98) | 0.90 … 0.97 (0.94) | 0.87 … 1.23 (1.00) | 1.000 (1.000) | −2.26 … −0.58 (−1.71) |
| 18–41 km, 60–90° (2070) | −0.18 … −0.14 (−0.16) | 0.97 … 0.99 (0.98) | 0.92 … 0.97 (0.95) | 0.80 … 1.16 (0.99) | 1.000 (1.000) | −2.09 … −1.01 (−1.73) |
| 41–80 km, 30–60° (3600) | −0.17 … −0.10 (−0.14) | 0.98 … 1.00 (0.99) | 0.91 … 0.97 (0.94) | 0.90 … 1.24 (0.97) | 1.000 (1.000) | −2.46 … −0.38 (−1.82) |
| 41–80 km, 60–90° (3591) | −0.18 … −0.14 (−0.16) | 0.99 … 1.00 (0.99) | 0.92 … 0.97 (0.95) | 0.82 … 1.08 (0.96) | 1.000 (1.000) | −2.18 … −1.23 (−1.77) |

From 10 km down this is the pilot's result at every depth: onsets 0.09–0.18 s ahead of the ray, P correlated at
0.94–1.00, P peak 0.68–1.30 times the ray's, every polarity the same. Above 10 km, pP and sP fall inside the 5.5 s hf
window, so P alone is not a fair comparison (the window's peak is often a depth phase, hence the polarity column); the
group P + pP + sP correlates at 0.89–0.99 there, as everywhere. Regionally (5–30°), where one ray is not a fair
reference, onsets agree within −0.16 … +0.20 s (5–95 %) down to 18 km. From 18–80 km at 5–15°, the 5th percentile of
QSSP − ray is −3.8 s (18–41 km) and −7.1 s (41–80 km). Of the 264 regional pairs (all depths) more than 0.5 s early,
241 are the normal fault where its P is near-nodal (radiation under 0.2), where the 10 % picker triggers on the pre-P
ringing (as the pilot saw at 40 km); 22 are the thrust at 5° and 10–14° from 18–29 km, 0.5–2.65 s early with its P
radiation at 0.43–0.58 (magnitude), which this build did not investigate; one is the normal fault at 18 km and 5°
(3.25 s early, radiation 0.29).

**Smoothness in distance** (neighbouring nodes, P-aligned, P − 5 … P + 60 s). Median correlation 0.983 in segment a
and 0.998 in segment b in hf, 0.9996 and 0.9999 in lf (medians over depths and mechanisms). The lowest values sit in
two places. At 5.0–5.3° they fall with source depth: the thrust's is 0.6–0.8 from 4–19 km, about 0.2 from 28–42 km and
0.1 or less below 47 km (−0.12 at 64–65 km), changing smoothly from depth to depth, so presumably physical (probably
where the first P leaves the source close to horizontally: at 65 km and 7.0° its take-off rounds past horizontal). At
30.2–31°, the end of the upper-mantle triplication just inside the 0.2° segment, the strike-slip's falls to 0.28
(59–62 km). The late level (the last 100 s, unfiltered) has a second difference between neighbours of 0.0006 of the
record's peak (median; 0.031 at most, at 20–39°): the W store's alternating near-field noise does not appear.

**Smoothness in depth.** Each depth against the mean of its two neighbours in the same layer: the second difference
over 1 km, which is the error of a 2-km grid at its midpoint (a 1-km grid's own midpoint error is about a quarter of
it; the pilot measured ×3.9 from 1 to 2 km). Median over distances (every 1°) and mechanisms:

| Depths | hf, P − 5 … P + 25 s | hf, the whole window | lf, the whole window |
|---|---|---|---|
| 5–9 km | 0.116–0.135 | 0.050–0.065 | 0.008 |
| 11–17 km | 0.082–0.086 | 0.033–0.047 | 0.006–0.007 |
| 19–68 km | 0.059–0.066 | 0.026–0.032 | 0.002–0.006 |
| 69–79 km | 0.032–0.057 | 0.030–0.031 | 0.002–0.007 |

No depth stands out from its layer, and the 80 km interface of the model (where Q drops) leaves no step (79 km:
0.032). A quarter of these is 3 %, 2 % and 1.5 % for the 1-km grid, the pilot's 3.6 % (5 km), 2.3 % (15 km) and 1.6 %
(40 km). The layers' end nodes (4, 9.99, 10, 17.99, 18 and 80 km), linearly extrapolated from the two nodes inside,
are off by 0.06–0.29 (hf P window): an extrapolation, not a defect.

### The long-period lead, explained

The pilot found QSSP's P group 1.3–1.5 s ahead of the ray sum (P + pP + sP) in lf and left it open. Two tests on
season-7, 15 km, 30–85° every 5°, the three mechanisms (`plead.py`; medians, range in brackets):

- **It is not the dispersion.** A store with QSSP's physical dispersion off (`r_nodisp`) against the same store with
  it on (`r_aa001`): dispersion delays lf by 0.78 s (0.66–0.96) and hf by 0.32 s (0.23–0.41). The Kanamori–Anderson
  operator at a 1 Hz reference, applied to the ray sum, delays it by 0.80 s (0.68–0.96) and 0.30 s (0.25–0.40): QSSP's
  dispersion is that operator (`qpqmodel.f`: velocities are 1 Hz velocities). With dispersion off, QSSP is still
  1.43 s (−1.73 … +0.36) ahead of the non-dispersive ray sum in lf (correlation 0.935) and 0.11 s in hf (0.976).
- **It is the crust.** The ray sum has no reverberations in the model's two crustal layers (0–10 km at 5.8 km/s,
  10–18 km at 6.8). At periods of 10–200 s the wavelength is 60–1,600 km, far longer than the layers, and the
  reverberations merge with P: the crust then delays P less than its ray travel time h/v, towards the layers' mass
  over the mantle's impedance (Σ ρh / ρ_m v_m) at zero frequency; at the receiver that is 1.69 s instead of 2.90 s. A
  one-dimensional check (normal incidence, the acoustic analogue of P, the exact layered response against a ray sum
  built the same way, the same filters and lag measure; `lead1d.py`) gives −1.21 s in lf (correlation 0.93) and
  −0.03 s in hf from 15 km, source and receiver sides together (−0.74 s receiver, −0.64 s source), against QSSP's
  −1.43 s (0.935) and −0.11 s. The rest is within what normal incidence without P–SV conversion (no sP) leaves out.

So the lead is physics the ray sum lacks, not an error of the store: long-period P in this model arrives about 1–1.8 s
before the ray time, short-period P within 0.2 s of it. A desk tool that aligns long-period records on ray-theory P
times from this model should expect that offset; hf picks are unaffected.

### What went wrong during the build, and the fixes

- **Holes in the first-P table.** fomosto's `{stored:begin}` (cake's first P) is undefined at isolated distances for
  some depths, and fomosto then refuses to build ("determination of time window failed"); `fomosto tttlsd`, its own
  filler, fails on a one-depth store. `pv1fill.py` fills such a hole by linear interpolation in distance between the
  nearest defined nodes before the build; every fill is listed in the sidecar and in `index.json`
  (`begin_holes_filled`): two depths, 8 km (49.6° and 49.8°) and 73 km (55.2° and 55.4°).
- **A ray-theory row that crashed.** At 65 km the first P at one distance leaves the source horizontally (sin i rounds
  to just over 1) and the post-processing stopped; such a node is now recorded as having no ray, and the depth was
  post-processed again (its export had already passed).
- **Unattended upgrades.** At 01:09 Ubuntu's daily upgrade on season-11 re-executed systemd and restarted every
  service, the ten running builds among them; they were relaunched clean at 01:19. The `apt-daily` and
  `apt-daily-upgrade` timers were then stopped (not disabled) on all seven boxes; they come back at the next boot.
- **Two script errors of this build's own.** The build wrapper (`pv1build.py`) first lacked a main guard, so QSSP's
  worker processes re-imported it and the build aborted at once (season-11's ten stores and one on season-7,
  relaunched within minutes). And `pv1run.sh` was updated while its first copies ran; bash reads a script as it goes,
  so those copies stopped with a syntax error after the build had finished (exit status 0 in the build log) and never
  marked the store done. A watcher (`pv1fin.sh`) marked such a store done once its unit had stopped and its build log
  ended with exit status 0: 51 stores.
- **The disk.** The boxes' gp3 volumes give 125 MB/s. Each running store keeps 13.4 GB of spectra, which every one of
  its 4 × 5–6 step-2 runs reads in full; with 11–12 stores on a box (150 GB and more) they no longer fit in the page
  cache, and step 2 reads at the volume's limit (season-11: 125 MB/s, 9 % I/O wait). The 200 GB disk also caps a box
  at 10–12 stores at once. The volumes were not changed. On season-7 the three test stores starved the builds of I/O,
  and its builds were paused for the 19 minutes the tests needed.

### Cost

942 vCPU-hours for the 158 stores (a store: median 5.7 for segment a, 6.6 for b; 11.9 per depth) and 28.9 box-hours on
seven boxes (3.85–4.70 each; all started at 00:54 UTC, stopped from 04:45 to 05:36 as their depths were uploaded), so
about 33 of a box's 64 vCPUs busy on average. A store took 1.6 h from launch to done (median; 0.9–2.0 h), 22–45 min of
it in step 1, which is a single QSSP process. The disk capped a box at 10–12 stores, and while most of a box's stores
were in step 1 its CPUs idled. Against the pilot's estimate (8.0 core-hours per depth, 23–32 box-hours): per depth 1.5
times the CPU time, presumably because with 10–12 stores most physical cores ran two QSSP processes (the pilot
measured with about 28 of the 32 cores busy, one process each); the box-hours fell within the estimate. The
verification on season-7 (download, `pv1final.py`) took about 6 minutes.

## Box-hours and where things are

- **v1 box-hours:** 28.86 of the 40 allowed, verification included, on seven boxes, all started at 00:54 UTC on
  2026-12-25: season-4, 5 and 10 3.85 each (stopped 04:45), season-6 4.04 (04:56), season-11 4.14 (05:02), season-3
  4.42 (05:19) and season-7 4.70 (05:36). All seven are stopped. The W store under `/opt/seis/wbuild/` is untouched.
  The `apt-daily` and `apt-daily-upgrade` timers are stopped on all seven, not disabled: they come back at the next
  boot.
- **v1 on each box, `/opt/seis/pstore/v1/`:** the box's stores `pv1_z{depth_m:05d}_{a|b}` (built, scratch removed)
  with their `.log`, `.build.log` and `.ttt.log`; `out/`, the exported files, sidecars, ray rows, metadata tarballs
  and post-processing logs (all uploaded to `v3seis/pstore_v1_build/`); `queue.txt`, `params` and `fin.log` (the
  scheduler's queue and overrides, the watcher's log). The scripts are in `/opt/seis/pstore/` (`pv1run.sh`,
  `pv1sched.sh`, `pv1build.py`, `pv1fill.py`, `pv1post.sh`, `pv1post.py`, `pv1fin.sh`, `pv1final.py` and the rest),
  and all 24 of this build's scripts are in `v3seis/pstore_v1_build/scripts_v1.tgz`.
- **v1 on season-7 also:** `/opt/seis/pstore/t/`, the test stores (`nF5`, `nG5`, `r_nodisp`), and
  `/opt/seis/pstore/an/`, their results; `/opt/seis/pstore/v1/all/`, the 79 files as downloaded from the bucket, and
  `pv1final.py`'s result.
- **Pilot box-hours:** 3.8 on `tsunamisim-v2-season-7` alone (started 01:02 UTC, stopped 04:50 UTC), of the 10
  allowed; season-10 and season-11 were not started. The W store under `/opt/seis/wbuild/` is untouched.
- **On that box, `/opt/seis/pstore/`:**
  - `pcfg.py` (a store's config from arguments), `prun.sh` (init, configure, travel-time tables and build one store,
    timed with `/usr/bin/time -v`), `prun_red.sh` and `pbuild_red.py` (the same with a start time per receiver),
    `waves*.sh` (the disk-gated schedules), `guard.sh` (would have paused a build had the disk run low; it never did);
  - `plib.py` (loading, rotation to a moment tensor and azimuth, filters, ray theory on cake), `pcheck.py` (ray
    theory, TauP, onsets, smoothness), `pcmp.py` (store against store, with the source-offset correction),
    `pinterp.py` (distance and depth interpolation), `pmwp.py` (the Mwp-like integral), `ptaup.py` (iasp91 and ak135
    tables, in the ObsPy venv `tvenv/`), `pexport.py` (the vertical export with a start time per node), `wraptab.py`
    and `summ_*.py` (summaries);
  - `t/`: every store (built, scratch removed) with `NAME.log` and `NAME.build.log`; `an/`: every result as JSON.
- **This file:** branch `v3-seis-pstore`. `seismic.md` and `PLAN.md` are unchanged here: `PLAN.md` records the
  decision for design B (2026-12-24), and `seismic.md`'s pilot lines can now point to v1 above.
