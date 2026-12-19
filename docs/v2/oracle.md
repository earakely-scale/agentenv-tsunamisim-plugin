# V2 Tier-1 oracle, event directories, regret and seasons (M2)

This note covers the last M2 components: `src/tsunamisim_v2/oracle.py`, `eventdir.py` and `regret.py`, and the
scripts `scripts/v2_generate_season.py` and `scripts/v2_season_report.py`. It records every choice made where the
plan left room, and decision 15 (continuous truth and a hidden final-solution error layer). Numbers marked DRY RUN
come from a small stand-in catalogue. They are not gate results.

## What each piece does

- **oracle.py.** It computes the exact posterior over a scenario catalogue, by enumeration, at every scored minute
  of an episode. The posterior uses everything an agent could have read by that minute. From it the oracle builds
  the zone-minute tables. Any V1 cost weights turn those tables into posterior expected costs and the Bayes action.
  The same file holds the SBC helpers.
- **eventdir.py.** It writes one episode as a V1 event folder inside a season data root, which V1's `Session` plays
  unchanged. It also holds the audit that checks the agent-visible files.
- **regret.py.** It turns a policy's level matrix, taken from a V1 episode log, into regret against the oracle. It
  pools regret over a season into ρ and checks realised cost against expected cost.
- **v2_generate_season.py.** Each episode is a deterministic function of (season seed, episode index). The script
  writes the event folder, the oracle tables and one hidden manifest row per episode. A `catalogue` stage builds
  the oracle's catalogue file from the physics catalogue.
- **v2_season_report.py.** It plays R0–R3 and the Bayes policy through V1's `Session` (`play`). It then computes ρ,
  the headroom gate, skill and the cost check (`report`), and the SBC reliability (`sbc`).

## The oracle

**Prior.** The prior is uniform over the catalogue rows. A row is a source (slip on the unit sources) together with
its 62 site terms ε. The first 46 are the zone gauges, in zone order, and they are the terms the catalogue's
outcomes were computed with. The other 16 are the extra gauges.

**Information at minute t.** The oracle uses three sources:

- every ComCat row the session can show by t;
- every gauge sample visible by t (sample time + latency);
- every DART sample released by t: the 15-min samples, and the whole-minute event-mode samples.

**Likelihood.** It has two parts:

- **ComCat.** The magnitude-stream emulator's exact density, `magstream.logpdf`. It is re-implemented over the whole
  catalogue at once, and the tests check it against `logpdf` to 1e-10.
- **Stations.** For each station, the conditional AR(2) likelihood of `realday.ar_loglik` applied to the residual
  minus the scenario's signal:
  - At a gauge, the residual is raw − tide_agent and the signal is f_g·exp(ε_g)·Σ slip·G.
  - At a DART, the residual is height − tide and the signal is Σ slip·G minus its value at the origin, because a
    bottom-pressure sensor rides out the coseismic uplift, as the emulator models it.
  - The likelihood is a sum of one-step innovation terms. A term counts from the time its sample and the two
    samples before it are all visible. The tests check it against `ar_loglik` differences.

**Tables.** The tables, per zone, threshold and scored minute, are:

- **a1, a2, a3:** P(scored, Y ≥ θ and T_z − t in the lead bin [1,15], [16,30] or [31,60] min);
- **apost:** E[1(scored, Y ≥ θ, T_z ≤ t ≤ T_end) / N_post];
- **b:** P(scored and not ok);
- **p:** P(scored and Y ≥ θ).

They are stored as float32, with ESS and the importance-sampling standard error of p. The expected cost of level l
is linear in the tables. A test checks it against the posterior mean of V1's `scoring.zone_minute_cost` to 1e-10,
for random posteriors and for other weights and β.

**Bayes action.** The Bayes action is the level of least expected cost, with ties going to the lower level.

## Decision 15: continuous truth and the final-solution layer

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
3. **Calibrate it from data, not from guesses.** (a) Point-source spreads from independent solutions of the same
   M ≥ 7 events (USGS W-phase, GCMT, the USGS finite-fault centroid). (b) A tsunami-level check against
   σ_src ≈ 0.45. Report both, and do not tune one to the other. The calibration and both results are in
   [realworld.md](realworld.md), section "Final-solution error layer (decision 15)".

**Truth in continuous mode.** The truth is a fresh `Prior.scenario` draw with fresh ε, and its outcomes come from
`catalogue.outcomes`. The enumeration over the catalogue is then self-normalised importance sampling, and each
result carries the ESS and `p_se`, the delta-method error of p. When the store holds only some unit sources (dry
runs), prior draws are rejected until every unit of the draw is in the store, and the draw's unit ids are mapped
to store rows. Each attempt has its own named seed, so the result is still a function of (season seed, index).

**The layer in the likelihood.** With δ the seven-component draw, F = truth + δ and the stream is `sample(F)`.
Given F, the stream's log density is a sum of four kinds of term: terms in F's Mw (presence, first delays,
magnitudes and revisions, and the survival terms of channels still empty at t), terms in F's centroid and mechanism
(moment-tensor and finite-fault rows), terms in the hypocentre (origin rows, which the layer does not move) and
constants. The components of δ are independent, so the marginal over δ factorises:

- **Mw.** The Mw terms are evaluated on one grid shared by every catalogue row (step σ_Mw/32, reaching 8 σ_Mw past
  every row's Mw). The grid is convolved with the Gaussian kernel and interpolated at each row's Mw.
- **Centroid and mechanism,** one coordinate at a time. A released row's offset is r_i = δ + e_i with
  e_i ~ N(0, s_i²) and δ ~ N(0, σ²). With w_i = 1/s_i² and W = Σw_i, Sherman–Morrison gives
  log p(r) = −½[Σw_i r_i² − σ²(Σw_i r_i)²/(1 + σ²W)] − ½Σlog(2πs_i²) − ½log(1 + σ²W).

With every spread set to 0 this is magstream's own density, and a test checks that. Other tests check the marginal
against brute-force quadrature: in one dimension for each component, and on a 2-D grid for the horizontal centroid.

**The SE certificate** (`regret.se_certificate`). Decision 8 asks for SE ≤ 0.015 on every scored probability. The
delta-method `p_se` is exactly 0 when the weights sit on one row, which is the worst case, not the best. So each
(zone, threshold, minute) cell takes the larger of `p_se` and a Kish bound sqrt(q̃(1 − q̃)/ESS). Here q is the
cell's probability closest to ½ among a1, a2, a3, b and p, and q̃ = (q·ESS + ½)/(ESS + 1), which keeps the bound
above 0 at ESS = 1. A cell passes if its SE is ≤ 0.015. At q = ½ that needs ESS ≥ 1,111; at ESS = 500, every
cell with q between 0.13 and 0.87 fails. The season report gives the certificate for continuous seasons.

## Choices made where the plan left room

1. **Where truth comes from.** Continuous mode is the default (`--mode continuous`, decision 15 above).
   `--mode catalogue` takes the truth from a catalogue row with its ε, so the posterior is exact. It is a test and
   debug mode only, never used for a gate, and the season report labels it DEBUG. The "continuous refinement"
   (resample-move) of decision 8 is not built; see risk 1.
2. **apost and p instead of the plan's a4.** v1c-1 spreads the post-arrival miss share (1 − β) over the N_post
   scored minutes, and N_post differs from scenario to scenario. So the table needed is E[1/N_post · 1(...)], not a
   probability. The table p is not needed for the cost, but SBC uses it.
3. **What counts as scored.** "Scored" follows V1: the zone is observed, and a censored zone counts only at the
   thresholds it reached. Tier-1 truth is noise-free, so it has no noise band and no loss time.
4. **Every visible sample counts.** V1's `get_dart` thins samples to one a minute within a window. Shifting the
   window shows them all, so the oracle uses them all.
5. **DART 15-s samples are ignored.** In the emulator, a 15-s value between whole minutes is a linear interpolation
   of the whole-minute noise and signal, plus a background term that is the same for every scenario. So it says
   nothing about the scenario beyond its two whole-minute neighbours. It could add information only while it is
   visible and the next whole-minute sample is not.
6. **Triggers are ignored.** Whether and when a DART triggers depends on the scenario: the seismic trigger depends
   on Mw and distance, and the detector trigger on the signal. The oracle does not use this information. This is an
   approximation, and SBC judges it.
7. **Noise models.**
   - Gauges: AR(2) on raw − tide_agent over the 24 h before the origin.
   - DART 15-min samples: AR(2) over the 3 days before the origin.
   - DART 1-min samples: AR(2) fitted on the emulator's own 1-min background over the day before the origin, built
     from the station's AR model plus the background level, written to the millimetre.
   - Innovation sd floors: 1 mm for gauges and 15-min DART samples, 0.2 mm for 1-min DART samples.
   - DART tide: V1's `tide_fit` on the pre-origin samples visible at the page, kept fixed for the episode.
   - Decision 12 found the DART AR coverage too low (0.63). If SBC fails because of the DARTs, inflate their
     variance.
8. **Which stations are used.**
   - A gauge needs a receiver in the Green's-function store.
   - A DART needs a receiver within 50 km of its real-day position (V1's rule: the deployment in place, else the
     current position) and at least a day of 15-min data in the 3 days before the origin.
   - The generator and the oracle apply the same rules. A gauge whose samples are off the 60-s lattice would be
     dropped; none has been seen.
   - Six pool DARTs have no receiver: 21346, 21347, 21348, 46451, 46452 and 56001.
9. **What the agent can see in an episode folder.**
   - travel_times.json is not written. An ETA table from the true hypocentre would locate the source, and V1's
     tools never read it.
   - DART files hold only V1's loader fields and the trigger. Distance, event-mode episodes, coverage and quality,
     and the emulator's cause and trigger fields are left out.
   - events.json takes lat, lon, depth and mw_final from the last released synthetic origin solution, never from
     the true source. Its split is "eval", and its name and place are generic.
   - ComCat codes are "v2" followed by a hash.
   - No agent-visible text depends on V1 being published separately.
10. **Episode ids.** An episode id is a hash of (season, seed, index). It reveals nothing without the seed, so an
    evaluation season's seed must stay private.
11. **Site terms for the extra gauges.** The 16 extra gauges extend the catalogue's site-term stream to 62 draws.
    The first 46 draws are unchanged, and a test checks this.
12. **Regret.**
    - The level matrix comes from the episode log through V1's `level_matrix`: a product counts from its issue
      time.
    - ρ pools sums over the season and carries a delta-method standard error.
    - The Bayes policy is replayed through the Session with V1's privileged scheduling, as the clairvoyant is. Its
      regret is exactly 0, and a test checks this.
13. **SBC.** It takes p = P(scored and reached) at 13 fixed minutes after the origin (5 min to 12 h), for every zone
    and threshold. The plan asks for every decile within ±0.03. A decile with fewer than 200 pairs is reported but
    not judged, so the `pass` flag covers only the deciles with enough pairs. Pairs from one episode are correlated,
    so the binomial error understates the real error.
14. **Determinism.**
    - npz files are written with fixed zip dates (`hindcast._write_npz`).
    - Sparse products run in CSR order, and JSON keys keep a fixed order.
    - Each component has its own PCG64 stream: [season seed, index, stream] for draws, site terms and the
      final-solution draw, and named hashes for the emulator seeds and the continuous-mode prior attempts.
    - The manifest leaves out wall times.
    - A re-run, in any episode order, is byte-identical, and a test checks this.

## DRY RUN dry2: continuous mode with the layer (2026-12-18, local)

**Setup.**

- The full catalogue is not built yet: outcomes.npz and the packed greens.npz are missing. The dry store holds 255
  unit sources at 8′.
- The stand-in catalogue has 500 rows: the first scenarios of the physics catalogue whose units are all in the dry
  store. Mw 7.50–9.23, median 7.81.
- Truth is continuous (fresh prior draws, restricted to the dry store's units), and the layer comes from
  `data/v2/magstream/final_error.json`.
- 40 episodes, season seed 20261218, on the real-day pool. The events split into 7 threat, 15 advisory and 18 null.

**Results.** All numbers are DRY RUN.

| Quantity | DRY RUN value |
|---|---|
| ESS, median over episodes | 500 at 5 min, 15.5 at 10 min, 6.0 at 15 min, 1.04 at 20 min, 1.0 from 30 min on |
| ESS, 90th percentile | 500 at 5 min, 443 at 10 min, 248 at 15 min, 4.0 at 20 min, 2.1 at 30 min, 1.05 at 45 min, 1.0 from 60 min on |
| SE certificate (≤ 0.015) | 0 of 40 episodes pass; 0.5% of cells pass; every episode fails at its first scored minute (minute 3) |
| ρ(R1), ρ(R2), ρ(R3) | 175 (SE 93), 3.89 (SE 1.08), 1.17 (SE 0.07) |
| Bayes policy regret | 0 |
| Skill S | R3 0.092, Bayes 0.095, R2 −0.078, R1 −27.6 |
| Realised minus expected cost, R0 | +19.7 per episode (realised 23.8, expected 4.07; z = 1.38) |
| Realised minus expected cost, Bayes | +21.3 per episode (expected 0.18) |
| SBC | fails. Decile 0.9–1.0: mean p 0.999, frequency 0.686. Decile 0–0.1: mean p 0.002, frequency 0.024. The middle deciles are overconfident. |

The certificate fails, so this oracle is not the posterior, and the ρ values above say nothing about headroom.

**Why the weights collapse.** Two diagnostics, on 12 episodes (medians):

| Data used | ESS at 5 / 10 / 15 / 20 / 30 / 45 / 60 / 120 / 360 min |
|---|---|
| ComCat only | 500 / 499 / 8.8 / 1.1 / 1 / 1 / 1 / 1 / 1 |
| DARTs only | 500 / 500 / 492 / 451 / 303 / 1.1 / … |
| Gauges only | 500 / 130 / 115 / 80 / 45 / 38 / 1.7 / … |
| Gauges and DARTs | 500 / 132 / 124 / 54 / 7.4 / 1 / … |
| Everything | 500 / 9.7 / 5.0 / 1 / … |

| Log-likelihood of the truth minus the best catalogue row | 10 / 15 / 20 / 30 / 45 / 60 / 120 / 360 min |
|---|---|
| ComCat only | 0 / 0 / 3.0 / 5.0 / 5.1 / 6.5 / 6.5 / 14.5 |
| Gauges and DARTs | −0.6 / −0.7 / −1.1 / −0.3 / 245 / 599 / 1,965 / 11,000 |
| Everything | not recorded before 45 min; then 344 / 671 / 2,041 / 11,148 |

Once the waves reach the stations (about 45 min), their likelihood puts the fresh truth hundreds to thousands of
nats above every catalogue row. No catalogue of feasible size closes gaps of that size. The weights then sit on
the least-wrong row, which is a wrong source. The ComCat gap is small (3–15 nats), and the layer has removed most
of the identity pinning that ComCat caused in dry1, so a 20,000-row catalogue probably handles the ComCat part.

**Timing.** Generation took 2:00 wall for 40 episodes on 4 workers (the 500-row catalogue's outcomes took 60 s to
build). Playing five policies took 24 s.

## DRY RUN dry1 (superseded: catalogue mode, no layer)

dry1 took the truth from the catalogue, so its posterior was exact, and had no layer. It used a 300-row
catalogue (Mw 7.50–8.63, median 7.85) and 40 episodes. Kept for comparison only:

| Quantity | DRY RUN value |
|---|---|
| ESS, median over episodes | 300 at 5 min, 96 at 8 min, 6 at 10 min, 3 at 15 min, 1 at 20 min |
| First minute with ESS < 1.5 | median 17.5 min (range 7–32 min) |
| ρ(R3), ρ(R2), ρ(R1) | 1.00 (SE 0.002), 7.6, 396 |
| Skill S | Bayes 0.90, R3 0.00 |
| Realised minus expected cost | R0 −0.23 per episode (z = −2.2); Bayes −0.003 (z = −0.15) |
| SBC | the three deciles with ≥ 200 pairs were within 0.005 |

**Oracle cost.** 0.3–0.8 s per episode with 300 rows. On a 20,000-row probe with the catalogue's real sparsity
(583k non-zero slips), it takes 22–24 s per episode and peaks at 1.9 GB, plus the store. The layer adds the Mw grid
pass, which is small next to the station terms.

## Risks to the headroom gate

1. **Continuous truth defeats plain importance sampling over the catalogue.** This is the main risk, and as built
   M2 cannot pass the SE certificate (dry2 above). The fix has to change what the oracle integrates over, so it is
   the lead's decision. The options:
   - **Continuous refinement,** as decision 8 says: resample-move (MCMC moves on slip and ε, started from the
     weighted catalogue). Or a Rao-Blackwellised step: for a fixed footprint the station signals are linear in
     slip, so slip given the footprint can be sampled from a Gaussian conditional, with outcomes computed from the
     zone Green's functions for each sample. Either way the oracle needs the zone Green's functions as well as the
     station ones, and its cost grows a lot.
   - **A station discrepancy term,** drawn by the generator and integrated by the oracle, in the same way as the
     gauge site terms ε. For example, a per-DART log-amplitude term and a small timing term. Real forecasts do not
     fit DART records to the millimetre either, so it has a physical basis, and it would bring the gaps down to a
     size a large catalogue can cover. It needs calibrating against data, as the layer was.
   - **Reconsider the truth mode for the gate:** catalogue mode, with the catalogue-matching exploit handled some
     other way (for example, an evaluation catalogue that is never published).
2. **Check (b) falls short.** The layer as calibrated from data gives a released-solution error of 0.27 in DART log
   ratio, against σ_src ≈ 0.45 from M1 (details in realworld.md). The inter-catalogue spread is a lower bound on
   the error, so the true layer is probably wider. It was not tuned to close the gap.
3. **IOC gauges are missing for recent blocks.** The local real-day pool has no IOC gauge files for 27 of 73 blocks
   (2022-08 on), so those episodes carry only CO-OPS gauges. Another agent is re-fetching them.
4. **Trigger information is ignored** (choice 6), and **DART AR coverage is low** (choice 7). Both can bias SBC.
5. **The dry-run catalogue and store are not representative.** The store holds 255 of the 602 unit sources, and
   the catalogue rows are the first that fit it.

## Commands

The final-solution layer (fetch writes the pins to `data/v2/magstream/final_error_sources.json`; raw files go to
`raw/v2/final_error/`, which git ignores):

```
.venv/bin/python -I scripts/v2_final_error.py fetch
.venv/bin/python -I scripts/v2_final_error.py fit       # writes data/v2/magstream/final_error.json
.venv/bin/python -I scripts/v2_final_error.py check --store raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz
```

Real catalogue (once outcomes.npz and the packed greens.npz exist). `generate` uses continuous mode and the layer
by default:

```
.venv/bin/python -I scripts/v2_generate_season.py catalogue \
    --catalogue-dir raw/v2/catalogue/kuril_kamchatka_pacific_4m_c2_36h_n20000_s20261219 \
    --store raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz --out raw/v2/oracle/catalogue_n20000.npz
.venv/bin/python -I scripts/v2_generate_season.py generate --season m2t1 --seed <private> --n 2000 \
    --catalogue raw/v2/oracle/catalogue_n20000.npz --store raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz \
    --workers 60
.venv/bin/python -I scripts/v2_generate_season.py merge --season m2t1
.venv/bin/python -I scripts/v2_season_report.py play --season m2t1 --workers 60
.venv/bin/python -I scripts/v2_season_report.py report --season m2t1
.venv/bin/python -I scripts/v2_season_report.py sbc --season m2t1 --max-n 500
```

Run the season only after risk 1 is settled: with plain importance sampling, the certificate will fail.

**Cost estimate.** Each episode takes about 35 s of CPU: about 5 s to generate, 24 s for the oracle and 3–5 s to play.
So 2,000 episodes take about 20 CPU-hours: 20–30 min on 64 cores, if memory allows about 2 GB per worker. On Linux
the workers share the store and the catalogue through fork. SBC reuses the season's first 500 oracle files.
