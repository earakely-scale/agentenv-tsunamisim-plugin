# V2 scenario catalogue: Kuril-Kamchatka (M2)

20,000 draws from the Tier-1 prior (`docs/v2/prior.md`) with a fixed seed (20261219), and each draw's outcomes at
every V1 zone in V1's truth conventions. The oracle will use it as its scenario set (PLAN decision 8: an importance
sampling proposal, certified later by SE ≤ 0.015). Code: `src/tsunamisim_v2/catalogue.py`; runner:
`scripts/v2_build_catalogue.py`; committed outputs: `data/v2/catalogue/<tag>_manifest.json` and
`<tag>_stability.json`.

## Status

<!-- RESULTS -->

## Outcomes

A scenario is a source and its site terms. The source is `Prior.scenario(seed, index)`. The site terms are
ε_g ~ N(0, 0.38²), one per zone gauge, from a separate stream PCG64([seed, index, 1]), so adding them does not change
the source. For each scenario and V1 zone:

- **Series.** x(t) = f_g exp(ε_g) Σ_j s_j G_j(t) at the zone's truth gauge (at the zone point if the gauge has no
  receiver), from the packed Green's functions, every 60 s from the origin.
- **ETA.** Taken as `scripts/build_truth.py` takes it: V1's engine travel-time field for the scenario's epicentre
  (the surface point of its hypocentre) and Mw, read at the zone point, else at the zone's gauge, else origin +
  distance / 200 m/s.
- **Truth.** `tsunamisim_core.truth.zone_truth(t0, 60, x, tide = 0, origin, ETA)` with 3 h of zeros before the
  origin. This gives H2, Z, T_z, T_end per threshold, observed and censored. Y = H2 for 0.3 m and Z for 1 m and 3 m
  (decision D1).
- **Small signals.** Where max |x| < 0.07 m, V1's despiker cannot flag a sample, the pre-event mean is exactly 0, and
  no level is reached. The record is then H2 and Z of the window (`truth._window_stats`), with T_z = ETA and no T_end,
  computed directly. `tests/test_v2_catalogue.py` checks that this path and the full one give exactly what
  `zone_truth` gives on the whole series.

Storage, all under `raw/v2/catalogue/<tag>/` (git-ignored):

- `scenarios.npz`: the scalar draws and the slip in CSR form;
- `etas.npz`;
- `outcomes.npz`: H2, Z, T_z, T_end, eta, eps, observed, censored and peak, each (20,000 × 46) float32, with
  T_end × 3;
- `chunks/`: 250 scenarios each. Each chunk also holds the summed V1 zone-minute level costs used for the no-data
  Bayes risk.

The manifest in `data/v2/catalogue/` holds the hashes.

## Stability

The M2 gate is that the oracle's Bayes risk changes by less than 2 % from 10k to 20k scenarios. The oracle does not
exist yet, so `catalogue.bayes_risk_stability(risk_fn, outcomes)` takes it as a function, and the report checks two
stand-ins:

1. **Exceedance probabilities** P(Y_zk ≥ θ_k) per zone and threshold, from the first 10k scenarios against all 20k.
2. **The no-data oracle's Bayes risk.** At each zone-minute of the 24-h horizon this oracle holds the level with the
   least expected V1 cost under the catalogue (`scoring.zone_minute_cost`, v1c-1, M_de and A_de_per_hour from
   `zones.json`). Its expected cost per episode is reported at 2.5k, 5k, 10k, 15k and 20k.
