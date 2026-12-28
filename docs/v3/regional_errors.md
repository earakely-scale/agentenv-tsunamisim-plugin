# Regional correlated errors in the seismic world (C8): design

Status: **decided 2026-12-28: option C** (no change; disclosed in `docs/v3/known-gaps.md`). The maintainer chose C
together with faster ruptures (seismic world 7, `docs/v3/seismic_likelihood.md`, "World 7"). The design below is kept
as the record and as the starting point if regional errors are modelled later. Design written 2026-12-28. Nothing is
built. The numbers up to the toy come from laptop runs on the calibration data already measured
(`docs/v3/seismic_likelihood.md`, "Model-error calibration on real earthquakes"). The exact-row measurement ("Expected
effect on desk decisiveness") ran the same day on m3-2, with no change to the generator or the oracle; it found no
material difference between world 6 and law B.

## What changes and why

World 6 gives every station its own error: an amplitude factor A (a mixture of truncated normals) and a time shift τ
on a lattice. The W band and the P window each have their own law. On top of that, one event error (a_e, τ_e) is
shared by every station and band (`lik.EVENT_ERROR_C5`). Given the event error, two stations' errors are
independent, however close they are.

Real errors are not independent. Paths through the same 3-D structure give nearby stations similar amplitude and
timing errors. C8 asks whether the generator should draw errors that are shared within a region, and whether the
oracle can still integrate them exactly.

## What the calibration data say

**Data.** The 22 calibration events and their residuals per station (log Â, τ̂), in the W band and the P band. The
window is the one the oracle scores ("all"), and the source is the USGS finite-fault model. Each event's mean is
removed (the event term). Residuals are clipped at 3 robust sd, edge rows are left out, and two sensors of one
station are never paired. The pair correlation is pooled over events in each separation bin. The 95 % intervals come
from 2,000 bootstrap resamples of whole events. The analysis scripts are not in the repository yet. If A or B is
chosen, they go in with the build.

Pair correlation by station separation, as estimate [95 % interval]:

| band, quantity | 0–2° | 2–5° | 5–10° | 10–20° | 20–40° | 40–180° |
|---|---|---|---|---|---|---|
| W, log A | 0.85 [0.42, 0.95] | 0.74 [0.31, 0.89] | 0.45 [0.17, 0.71] | 0.53 [0.26, 0.64] | −0.20 [−0.31, 0.05] | −0.02 [−0.09, 0.05] |
| W, τ | 0.60 [0.41, 0.77] | 0.54 [0.38, 0.70] | 0.44 [0.31, 0.58] | 0.29 [0.19, 0.39] | 0.07 [−0.03, 0.15] | −0.10 [−0.13, −0.07] |
| P, log A | 0.79 [0.72, 0.85] | 0.61 [0.52, 0.73] | 0.42 [0.30, 0.54] | 0.32 [0.21, 0.43] | 0.07 [−0.08, 0.23] | −0.15 [−0.19, −0.10] |
| P, τ | 0.65 [0.54, 0.74] | 0.54 [0.40, 0.65] | 0.41 [0.28, 0.58] | 0.20 [0.01, 0.44] | 0.03 [−0.07, 0.13] | −0.14 [−0.20, −0.09] |

Pairs per bin: W 5,911 to 177,763; P 15,019 to 433,483 (3,064 W records and 4,592 P records). The negative values
at 40–180° come from removing the event mean, which forces the residuals of an event to sum to zero. The simulated
laws below reproduce them.

- **Range.** The correlation is strong under 5°, still 0.2–0.5 at 10–20°, and gone by 20–40°. That holds for both
  bands and both quantities.
- **The phase windows alone** (W window, P window) give lower but similar numbers. W log A: 0.55 at 0–2°, 0.19 at
  10–20°. P τ: 0.73 at 0–2°, 0.13 at 10–20°.
- **Across bands.** Amplitude errors are shared across bands; timing errors are not.
  - The W log A of one station against the P log A of another station in the same cell: 0.54 / 0.48 / 0.47 for
    10° / 15° / 20° cells.
  - The same station's W against P: 0.46.
  - Timing across bands is near zero: 0.00–0.04 between stations, 0.18 at one station.
- **Source model against Earth.** With the moment-tensor point source instead of the finite fault, the residuals are
  larger (P τ sd 5.2 s against 2.1 s). Their correlation is about the same under 10°:
  - P log A: 0.84 / 0.65 / 0.57;
  - P τ: 0.67 / 0.49 / 0.44;
  - W τ: 0.61 / 0.55 / 0.52.

  Beyond 10° it is higher (P τ: 0.50 at 10–20°, 0.16 at 20–40°). So the short-range correlation does not come from
  the source details, while the long-range part grows with source error. As with the station law itself, the
  finite-fault numbers are an upper bound on the Earth's part.

**What a law of fixed cells reproduces.** The law tried here cuts the sphere into equal-area cells: latitude bands of
height h, each cut into round(360 cos(mid-latitude) / h) cells. Each cell carries one regional term with a share ρ of
the station variance. The rest of the variance is the station's own. The law is simulated on the events' own station
sets with the event mean removed, and the result compared with the table above.

- **ρ estimated inside cells** (the pooled correlation of same-cell pairs) comes out at 0.54–0.70 for log A and
  0.41–0.56 for τ. Put into the simulation, those values reproduce the table badly (χ² 28–108 over 12 bins, in units
  of the interval half-width). The reason: removing the event mean takes out much of a cell's term when most of an
  event's stations sit in a few cells, so the estimate inside cells is biased low.
- **ρ fitted to the table** goes to the edge of the grid, 0.9, for log A in both bands and for P τ, with 20° or 30°
  cells. With two nested levels the fine share comes out near zero for log A. In the phase windows the split is
  fine 0.14–0.44 and coarse 0.44–0.66.
- **What the data support:** a large share (at least 0.6) of the station variance is common over 10–30°. They do not
  fix the share much closer than that, nor the split between levels. Fixed cells also cannot represent a smooth
  decay: two stations 1° apart across a cell edge are uncorrelated.

**The data limit (accepted for the measurement).** The 22 calibration events pin the regional share only loosely:
at least 0.6, with fits running to the 0.9 edge of the grid. The finite-fault residuals are also an upper bound on the
Earth's part, since some of the shared error is source-model error. Results below are therefore given at both ends,
ρ 0.6 and 0.9, and at cell heights 15°, 20° and 30°, so the range is visible. More events, not a finer fit, would
narrow it.

## Candidate laws

Notation, all as built in world 6 except the regional terms:
- the event error (a_e, τ_e) on its grids: 21 × 25 points, σ 0.19 and 4.1 s;
- the station law per band, with A integrated exactly (closed form, clipping thresholds scale with exp(−a)) and τ on
  the band's lattice (W: 1 s steps; P: 0.2 s);
- r(s), the equal-area cell of height h containing station s. It depends on the station's position only, so the
  cell layout is fixed and published.

### A. Regional terms per band

Each cell r and band b gets (a_rb, τ_rb), drawn by the generator from discrete normals on fixed lattices:
- a on the event grid's 0.05 step, out to ±3σ;
- τ on the band's own lattice.

The generator's signal at station s is exp(a_e + a_rb) · A_s · x_row[k − τ_e − τ_rb − τ_s], then noise and clipping
as now.

The oracle's term for a row:

    L(row) = log Σ_{a_e, τ_e} w_e · Π_r Π_b R_rb(a_e, τ_e)
    R_rb   = Σ_{a, t} w_rb(a, t) · Π_{s ∈ r, band b} S_s(a_e + a, τ_e + t)

S_s(a, t) is the station term world 6 already computes on its extended lattice: the station's τ summed, A integrated
in closed form, and the clipped set fixed by (row, total shift, total amplitude, A). Only the range of (a, t) is
wider. **Exactness:** every sum is finite and the A integral is the existing closed form, so the term is exact to
the same floating-point standard as world 6 (log-sum-exp with the maximum taken out). The regional prior separates
(a ⟂ t), so R_rb is two 1-D sums. That costs about 4 × 10⁴ multiply-adds per cell, band, row and minute, which is
negligible.

**Cost per label.** The marginal variance stays at the calibrated value, so the station's own share shrinks as the
regional share grows. At ρ = 0.75, the middle of the supported range:

| band | amplitude grid (a_e + a_r) | time lattice (τ_s + τ_r + τ_e) | station-term work |
|---|---|---|---|
| W | 43 points, against 21 | 97 points, against 79 | ×2.5 |
| P | 55 points, against 21 | 219 points, against 193 | ×3.0 |

- **Seismic term.** The station terms are 64 % of the seismic term's time, the synthetics 31 % and the rest 5 %. With
  the synthetics unchanged, the whole seismic term grows about ×2.0–2.3.
- **Label.** The seismic part of a world-6 label is 10–26 % (Japan Trench 10 %, Kuril–Kamchatka 13 %, Aleutians 22 %,
  Peru–Chile 24 %, Cascadia 26 %; from the world-6 projection). A label therefore grows by 10–34 % depending on the
  zone, or 19–25 % over the five seasons. That is +1,090–1,420 core-hours, about +27–35 box-hours.
- **The grids depend on the fitted shares.** The sizes above are estimates at ρ = 0.75; the fit (R1) fixes them.
- **Memory.** The station-term arrays grow ×2.5–3. The oracle already processes rows in chunks; the chunk size has
  to come down.

### B. As A, with one amplitude term per cell shared by both bands

The data say amplitude errors are shared across bands and timing errors are not (0.47–0.54 against 0.00–0.04). In B
a cell draws one a_r for both bands and one τ_rb per band:

    R_r = Σ_a w(a) · Π_b [ Σ_t w_b(t) · Π_{s ∈ r, band b} S_s(a_e + a, τ_e + t) ]

The τ sums still factor per band given a, so B is exact by the same argument as A, and costs the same within about
5 %. B also covers most of the same-station cross-band amplitude correlation (0.46), which world 6 leaves out. The
event error is already shared by both bands, so B extends a structure the code already has.

### C. A smooth correlation (rejected), or no change with a disclosure

A smooth law could be a field over the sphere, or azimuthal harmonics around the source. It would follow the
measured decay better than cells. But the station terms are not Gaussian in (a, τ): lattices, a mixture of truncated
normals, and clipping. A field shared by all stations therefore has no closed-form integral, and a lattice over K
field coefficients costs (lattice size)^K. It cannot be made exact at a cost we can pay. **C** therefore means:
change nothing, and state the gap in `known-gaps.md` with the numbers above.

## Interactions (A and B)

- **Clipping:** stays exact. A clipped sample is still determined by (row, total shift, total amplitude, A), with
  the total amplitude now a_e + a_r. The A interval and its thresholds are evaluated at each grid point as now.
  `clip_check` (the truth row's A inside its interval at its true shift and grid point) adds the regional grid
  point.
- **The shared event error:** the regional terms nest inside it, on the same 0.05 step for amplitude and on the
  band's lattice for time. Where every station of a row sits in one cell, a_r and a_e cannot be told apart. That
  costs nothing in exactness; the oracle sums over both, and the effect is a wider effective event prior.
- **Pruning and screening:** unchanged rules. Rows are screened on the exact L_cc (ComCat plus the seismic term) and
  the gauge stations' upper bounds, and pruned at 50 nats. The seismic term stays exact, so the rule stays valid. G7
  (50 against 150 nats) has to pass again, because the spread of the term changes.
- **The station law:** it has to be refitted to the residuals within cells, so that station plus region keeps the
  calibrated variance. That means the 12 fitting events, then the 10 held-out events, with the protocol's checks.
- **Tools, noise and other files:** the tools never see the law. The regional draws need their own random stream,
  so that no world-6 draw moves. As for world 6, `v3_season.py compare` must show every non-seismic file
  byte-identical.
- **Published layout:** the cell formula is in the docs. An agent that knows two stations share a cell can lean on
  their time differences. That is realistic (it is how double-difference location works) and gives away nothing
  about the truth.
- **Exactness is lost nowhere in A or B.** Only C's smooth law would lose it, which is why it is rejected.

## Expected effect on desk decisiveness

**The toy** is a linear-Gaussian stand-in for one part of the evidence: P onset timing, used to tell the threat
episode's epicentre (42.15° N, 145.69° E) from a source 37 km away in each of 16 directions. Its inputs:
- the desk's real station list and latencies, with iasp91 ray parameters; a station counts from 20 s after its P data
  arrive;
- station timing sd 2.372 s plus the event shift (sd 4.1 s);
- independent errors (world 6) against cells with a share ρ, at the same total variance.

The figure is the expected log-likelihood ratio (median over the 16 directions):

| minute | P stations | world 6 | ρ 0.6, 15° | ρ 0.9, 15° | ρ 0.6, 30° | ρ 0.9, 30° |
|---|---|---|---|---|---|---|
| 3 | 4 | 1.9 | 1.6 | 1.5 | 4.5 | 17.6 |
| 4 | 5 | 3.7 | 3.2 | 3.0 | 9.1 | 36.2 |
| 5 | 7 | 4.9 | 3.9 | 5.7 | 11.4 | 44.4 |
| 6 | 9 | 5.4 | 4.5 | 6.4 | 12.0 | 45.0 |
| 10 | 41 | 17.0 | 11.8 | 13.1 | 17.8 | 53.6 |
| 15 | 100 | 27.3 | 18.3 | 19.3 | 20.9 | 58.8 |

**How to read it.** With the total variance fixed, a cell holding several stations becomes a better array for
relative timing, because their shared error cancels in the differences. Contrasts between cells get noisier.

- In the first minutes the nearest stations sit in one or two cells. With 30° cells the timing evidence grows about
  2.3 times at minutes 3–6 with ρ 0.6, and 8–10 times with ρ 0.9.
- With 15° cells it falls by 14–20 % at minutes 3–4. With ρ 0.9 it rises by 15–20 % at minutes 5–6. At minutes 10–15
  it falls by 23–33 %, as more cells contribute.
- **The law will not by itself make the desk less decisive at minutes 3–5, and with coarse cells it can make it more
  decisive.**
- The toy leaves out the W band, amplitudes, waveform shape and the lattice laws. It shows direction and size, not
  the oracle's numbers.

**The exact-row measurement (run 2026-12-28, pre-registered).** The toy only covers nearby epicentres and P
timing. The measurement uses the oracle's real competitors instead.

- **Episodes and rows:** the first 20 Kuril–Kamchatka world-6 pilot episodes with seismic data and a G6 output. At
  each of minutes 2, 3, 4, 5, 6, 10, 15 and 30, the 30 alive rows with the highest exact seismic term L_m (world 6's
  oracle output, pruning 50 nats), the truth left out.
- **Estimator:** each row's synthetics from the store, on every modelled channel of both bands with released data
  (gaps and clipped samples masked). Per channel, the whitened least-squares time shift and amplitude of the row's
  record against the truth row's, as in the calibration. Then the Gaussian expected log-likelihood ratio
  E = ½ Σ residual²/σ² + ½ dᵀ(Σ_law + Σ_meas)⁻¹ d, where d holds the per-channel (log A, τ) differences and Σ_law is
  world 6's covariance (station terms plus the event term) or law B's at (h, ρ).
- **Read-out:** P(truth) = 1/(1 + Σ e^−E); the settling minute is the first with P ≥ 0.99. **Material** if, for any
  (h, ρ), (i) the settling minute differs from world 6's in at least 5 of 20 episodes, or (ii) the median ratio
  B / world 6 of the nearest competitor's E is ≥ 2 or ≤ 0.5 at any minute.

Results:

| law | episodes whose settling minute moves | median E ratio, nearest competitor (minutes 2 / 3 / 4) | material |
|---|---|---|---|
| B, 15°, ρ 0.6 | 0 of 20 | 1.000 / 1.000 / 1.000 | no |
| B, 15°, ρ 0.9 | 0 of 20 | 1.000 / 1.000 / 1.000 | no |
| B, 20°, ρ 0.6 | 0 of 20 | 1.000 / 1.000 / 1.000 | no |
| B, 20°, ρ 0.9 | 0 of 20 | 1.000 / 1.000 / 1.000 | no |
| B, 30°, ρ 0.6 | 0 of 20 | 1.000 / 1.000 / 1.000 | no |
| B, 30°, ρ 0.9 | 0 of 20 | 1.000 / 1.000 / 1.000 | no |

- **Settling minutes, world 6 and every B cell alike:** minute 2 in 1 episode, 3 in 13, and 4 in 6. From minute 5 on,
  no competitor is left alive in any of the 20 episodes, so nothing can move there. The ratio at minutes 2–4 is over
  the episodes with a competitor that has any evidence against it (1, 13 and 6 episodes).
- **Why nothing moves:** the evidence against the nearest competitor is almost all waveform shape, the residual
  left after the best shift and amplitude per channel. That part does not depend on the error law. The (log A, τ)
  part, the only part B changes, is at most 1.3 % of the nearest competitor's E at minutes 2–4 (median 0). The
  surviving rows are other ruptures in the catalogue, with a different extent and slip, so their waveforms differ in
  shape and not only in amplitude and timing at each station.
- **The approximation:** pooled over episodes, E ranks the competitors like the exact oracle term from minute 3
  (Spearman 0.30 at minute 2, before most signals arrive; 0.86 at minute 3; 0.99 at minute 4). Within one episode
  the agreement is weaker (median 0.24 at minute 3, 0.52 at minute 4), and E overstates the size of the evidence:
  about 10 times the exact log-likelihood ratio on one strong episode. The conclusion rests on the share of the
  evidence B can touch, not on its size or ranking.
- **What this does not cover:** rows already pruned at 50 nats are left out, the episodes are from one zone, and the
  error laws enter only through their Gaussian covariance. None of these could turn a 1.3 % share into a moved
  settling minute.
- **So B, at any (h, ρ) in the supported range, would not change how fast the desk's evidence settles.** Its value
  is realism in what the tools show (nearby stations with similar amplitude and timing errors), not the oracle's
  decisiveness.

## Redo list

| step | where | box-hours | cost | wall time |
|---|---|---|---|---|
| fit (h, ρ) and refit the station law within cells; gate R1; held-out checks | laptop | 0 | 0 | 0.5 day |
| exact-row decisiveness measurement (above): done 2026-12-28, not material | m3-2 | under 0.5, in a shared session | under $1 | done |
| generator draws and oracle terms (A or B), unit tests, brute force on toy stores (R3) | laptop | 0 | 0 | 1.5–2 days |
| pilot: rebuild the world-6 pilot's seismic files (500 Kuril–Kamchatka + 4 × 20), then G6/G7/G8, `clip_check`, dense check and compare | m3-2 | about 8 (world 6's pilot took 4.0, with the seismic term about ×2) | $8–25 (spot to on-demand) | 0.5–1 day |
| brute-force runs on the new world (as for world 6) | m3-2 | 1–2 | $2–5 | included above |
| final labelling, five seasons of 2,000 | labelling budget | +27–35 on top of the projected 140–147 | +$29–61 (labelling $238–362, under the $600 cap) | +19–25 % of the labelling's wall time |

- **Before the final seasons:** if C8 lands before the final seasons are built, nothing else is rebuilt. If it lands
  after, the seismic files of every built season are rebuilt too: about 66 min per season at one worker, $8.72 spot
  for the last full build.
- **My box budget:** about 42.2 of 60 box-hours are used. The pilot steps (10–12) would take it to about 52–54,
  past the 50 at which I check with the coordinator.

## Gates and pass marks (fixed now, before any fit or build)

A failure under any of these stops the work and goes to the coordinator.

- **R1, the law against the data (laptop).**
  - **Choosing h and the shares:** h ∈ {15, 20, 30}° and the per-band shares on a 0.05 grid, chosen to minimise χ²
    against the table (24 bins: W and P, log A and τ, 6 bins each), simulated on the 22 events' own station sets
    with the event mean removed and the same clipping (200 replicates).
  - **Pass:** at least 22 of the 24 simulated values inside their 95 % intervals, and none outside by more than
    0.10.
  - **Law B also:** the same-cell, other-station W–P log A correlation inside its event-bootstrap 95 % interval
    (computed with the same script before the fit).
- **R2, the refitted station law:** the calibration protocol's held-out checks, with the same rules.
- **R3, exactness (laptop):** on toy stores with at least 3 cells, one cell holding a single station, and clipping on
  and off (and for law B, W and P coupled), the oracle's L equals brute-force enumeration over (a_e, τ_e, a_r, τ_r,
  τ, the A integral). **Pass:** within 10⁻¹⁰ relative.
- **R4, the pilot:** world 6's rules and pass marks unchanged: G6, G7, G8, `clip_check` (0 outside, 0 bad), the
  dense check (within 10⁻¹⁰), and the non-seismic files byte-identical. If G8 (under 10 box-hours per 2,000-episode
  season) fails because of the larger term, it stops and goes to the coordinator; it is not relaxed here.
- **R5, decisiveness (reported, not a pass mark):** for the same pilot seeds, with and without the law, the minute
  at which the joined posterior's warning decisions settle. It is measured the same way as the seismic desk's
  acceptance ("uncertain at minute 3, settled from minute 4"). Any move, either way, goes to the coordinator before
  the final seasons.

## Options

**Decided 2026-12-28: C.** Regional station errors stay out of V3. `known-gaps.md` states that each station's error is
independent given the event error, while real errors are correlated over 10–20°, and that the exact-row measurement
found no change in how fast the oracle settles. The options as they were put:

- **A. Regional terms per band.** Exact. Labelling +19–25 % (+27–35 box-hours, +$29–61). About 3–4 days before the
  final seasons.
- **B. As A, with the amplitude term shared by both bands (recommended).** Exact, with about the same cost and time
  as A (+0.5 day for the coupled refit). It follows the one cross-band fact the data show clearly (amplitude shared,
  timing not) and extends the event error's existing structure.
- **C. No change, with a disclosure.** No cost. `known-gaps.md` would state that station errors are independent
  given the event error, while real ones are correlated over 10–20° (the table above). The exact-row measurement
  says this does not change how fast the oracle settles; what an agent sees is less realistic (nearby stations'
  errors do not agree as they would on the real Earth).

**Recommendation: B**, on two conditions:
1. The exact-row measurement first: done. It found no material difference at any (h, ρ); see above.
2. Treat any R5 move as a decision for the maintainer, not a pass or fail.

Say plainly to the maintainer: B is a realism gain (between-region contrasts noisier, no free averaging over many
stations later in the episode) and keeps the verifier exact, but it is not a way to make minutes 3–5 less decisive.
The exact-row measurement found it moves the oracle's settling neither way, because the evidence that settles it is
waveform shape.
