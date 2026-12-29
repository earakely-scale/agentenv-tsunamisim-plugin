# V3 flow depth on land (M4)

> **Closed for V3 (2026-12-29).** The maintainer decided to skip towns for V3, so V3 has no flow depth on land, no
> lethality per cell and no town traffic. The outcome of the work that followed this page is in
> [`towns.md`](towns.md). The page below is kept as written.

V3's behaviour track needs what the water does on land, not only at the tide gauge: depth and speed per cell in a
few towns, for the episodes whose waves reach them, turned into lethality per cell for the people the behaviour
model leaves there. This page is the design. Nothing here is built; it waits for the Tier-2 runs it extends
(`docs/v2/tier2.md`), and three choices are the maintainer's (end of page).

## Towns

| Town | Why | Tier-1/2 station | V1 zone |
|---|---|---|---|
| Hilo, Hawai'i | far-field reference town: 1946 and 1960 deaths; every Pacific zone reaches it | coops:1617760 (Tier 1 reads a 4′ cell 4.7 km out at 123 m; Tier 2 at the 15″ node) | HI-HILO |
| Crescent City, California | the US mainland's tsunami-prone harbour: 1964 deaths, 2006 and 2011 harbour damage; strong currents | coops:9419750 | (northern California) |
| One Japanese town | near and regional field, the 2011 data | see decision FD-1 | JP-SANRIKU, JP-HOKKAIDO-E, JP-BOSO or JP-KII |

## Grids

- **Nesting.** Two more GeoClaw levels inside the town box on top of Tier 2's 15″ level: level 5 at 3″ (ratio 5)
  and level 6 at 1″ (ratio 3), allowed only in a box around the town and its harbour (about 10 × 10 km), and
  forced from the first wave's arrival at the town's gauge. The brief's 1–2″ target is level 6.
- **Outputs.** A GeoClaw fgmax grid at 1″ over the town: maximum depth, maximum speed, maximum momentum flux
  (h v²), arrival time (first wet). An fgout grid every 30 s over the same box for the rise rate (one candidate
  function needs it) and for the behaviour model's timeline. Per episode a few MB.
- **Which episodes.** The town levels cost only where they run. A pre-screen on the Tier-1 linear prediction at the
  town's gauge (already in the store) decides; proposed: run the town nest when the linear peak at the gauge
  exceeds 0.3 m (the advisory threshold), recorded per episode so the rule is checkable.
- **GeoClaw build.** Town DEMs are more topography files, and for a near-field episode they lie under the moving
  seafloor (Japan's coast subsides or rises with the rupture), so the runs need the fixed build of
  `docs/v2/tier2.md` ("GeoClaw fix"); stock 5.14.0 misapplies the uplift as soon as there is more than one
  topography file.
- **Sea level.** Static, at the DEM's datum (the NCEI town DEMs are referenced to mean high water), no tide.

## Elevation data

| Town | Data | Resolution | Licence | State |
|---|---|---|---|---|
| Hilo | NOAA NCEI "Hilo, Hawaii 1/3 arc-second MHW Coastal Digital Elevation Model" (2011, doi:10.25923/t53r-vs76): integrated bathymetry and topography built for NOAA's tsunami forecast models | 1/3″ | U.S. Government work, public domain (NCEI: no warranty) | found; not downloaded or pinned |
| Crescent City | NOAA NCEI "Crescent City, California 1/3 arc-second MHW Coastal Digital Elevation Model" (2010; NCEI record gov.noaa.ngdc.mgg.dem:693; an NAVD 88 version is dem:724) | 1/3″ | public domain | found; not downloaded or pinned |
| Japan, land | GSI 基盤地図情報 数値標高モデル (5 m DEM5A/5B from laser survey; 10 m elsewhere) | 0.2″ (5 m) | GSI content: Public Data License 1.0 (attribution, and a separate note of any processing); the GSI terms page links a Survey Act (測量法) application for copying or using basic survey results and does not say whether a published derived grid needs one | open question (decision FD-2) |
| Japan, sea | no open nearshore bathymetry at 1–2″ found. Open: GEBCO 2024 (15″) and ETOPO 2022 (15″). Finer grids exist (the Cabinet Office's trench-model grids, JODC's J-EGG500 at 500 m, JHA's M7000 charts, which are sold) with terms not checked | 15″ open | — | open question (decision FD-2) |

Each file, when pulled, gets its URL, SHA-256 and licence in a manifest as the existing pins do.

## Lethality per cell: candidate functions (maintainer decision FD-3; none chosen)

| | Function | Needs | Evacuation inside? | Source |
|---|---|---|---|---|
| A | Mortality among the people **exposed** (still in the cell): breach-type zone F = 1 where h·v ≥ 7 m²/s and v ≥ 2 m/s; rapidly rising water (rise rate w ≥ 0.5 m/h and h ≥ 2.1 m) F = Φ((ln h − 1.46)/0.28); elsewhere F = Φ((ln h − 7.60)/2.75); h in m | depth, speed, rise rate | **No.** Exposure is a separate step, so the behaviour model supplies who is still there; fitted to river and coastal floods (1953 North Sea, 1959 Ise Bay), not tsunamis | Jonkman, Vrijling and Vrouwenvelder (2008), Natural Hazards 46:353–389, doi:10.1007/s11069-008-9227-5; equations from Jonkman (2007), PhD thesis, TU Delft, §7.4 |
| B | FEMA Hazus tsunami casualty model: evacuees leave on a lognormal departure-time distribution (preparedness level sets its mode and spread) and walk to safety (USGS Pedestrian Evacuation Analyst travel times, slower over 65); those caught where the depth exceeds 2 m die (99 %); injuries fall linearly from 99 % at the 2 m line to nil at the inundation limit | max depth (2 m contour), inundation extent, arrival time; walking travel times | **Yes, its own model**, which would replace or duplicate the behaviour track's | FEMA, Hazus Tsunami Model Technical Manual (Hazus 6.1), §6.3 (U.S. Government work) |
| C | Fatality ratio of the **whole** pre-event population of the inundated area against depth, 2011 Ishinomaki: FR = 1.26 H^1.23 (residential areas; FR in % by the paper's own 2 m figure of about 3 %, H in m) | depth only | **Implicitly yes**: the 2011 warning and evacuation are inside the ratio, so using it under the behaviour model double counts evacuation unless divided by the share who stayed | Suppasri, Hasegawa, Makinoshima, Imamura, Latcharote and Day (2016), Frontiers in Built Environment 2:32, doi:10.3389/fbuil.2016.00032 (CC BY 4.0) |

Also in the literature, not checked here: Koshimura, Oie, Yanagisawa and Imamura (2009), Coastal Engineering
Journal 51(3):243–273, fragility of the death ratio against depth (and current speed, force) from Banda Aceh 2004,
where there was almost no warning, so it is close to a mortality for people caught; its coefficients were not read.

## Validation (planned)

Hilo: 1960 inundation and the 2011 harbour currents; Crescent City: 1964 inundation and 2011 currents and
harbour damage; the Japanese town: the 2011 joint survey's inundation heights. Each a stated check against the
model's maximum depth and extent, before the town feeds the behaviour track.

## Decisions for the maintainer

- **FD-1. The Japanese town.** A: Ofunato (JP-SANRIKU; 2011 and 2010 Chile records; Japan Trench near field).
  B: Hanasaki/Nemuro (JP-HOKKAIDO-E; near field of the Kuril-Kamchatka zone, which has V2's fullest catalogue).
  C: Kushimoto (JP-KII; Nankai, outside V2's zones today). Recommendation: B if V3's near-field desk stays on
  Kuril-Kamchatka, else A.
- **FD-2. Japanese elevation data.** A: GSI 5 m land (PDL 1.0) with ETOPO/GEBCO 15″ sea, and ask GSI whether a
  published resampled grid needs a Survey Act application. B: request a finer nearshore grid (the Cabinet Office's
  trench-model grids) and use it only if its terms allow redistribution. C: model only the two US towns in V3 and
  add Japan when B is settled. Recommendation: A for land now, B for sea in parallel, C if neither clears in time.
- **FD-3. The lethality function.** Listed above, not chosen.
