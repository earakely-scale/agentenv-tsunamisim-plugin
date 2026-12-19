# V2 fault basis: Kuril-Kamchatka (M2)

The unit sources that the Green's functions (`docs/v2/greens.md`), the prior (`docs/v2/prior.md`) and the catalogue
(`docs/v2/catalogue.md`) are built on. Code: `src/tsunamisim_v2/faults.py`; runner: `scripts/v2_build_faults.py`;
data: `data/v2/faults/`.

## Result

**Gate: pass.** 602 unit sources, 7 rows down dip by 86 columns along strike, from off Aomori and south-east Hokkaido
(the trench at about 40.8°N) to the Commander Islands (55.0°N). Every rectangle matches Slab2 within 2 km.

| Check (602 sources) | Median | p95 | Max | Bar |
|---|---|---|---|---|
| Centre depth − Slab2 | 0.000 km | 0.000 km | 0.000 km | 2 km |
| Corner depth − Slab2 (on the slab) | 0.37 km | 0.75 km | **1.83 km** | 2 km |
| Length − quadrilateral edges | 0.18 km | 1.01 km | 1.46 km | 2 km |
| Width − quadrilateral edges | 0.15 km | 0.42 km | 0.61 km | 2 km |
| Dip − Slab2 dip | 0.01° | 0.10° | 0.54° | (reported) |
| Strike − Slab2 strike | 0.06° | 5.5° | 14.2° | (reported) |

Sizes: length 15.6–32.7 km (median 24.8), width 21.1–30.3 km (median 24.5); total area 370,103 km². Centre depths
8.4–55.2 km, bottom edges at 60 km. The top row starts at the trench: Slab2 ends there at 7.5–11 km depth, so the
5 km top limit is never reached. The short and long rectangles (15.6–32 km) are at the Hokkaido corner (columns 3–8),
where the reference curve bends; strike differs from Slab2's by up to 14° in the same place. 84 corner points at the
trench lie just seaward of Slab2's edge and are not compared.

![The basis on the 4′ grid, coloured by depth](faults_kuril_kamchatka.png)

`data/v2/faults/kuril_kamchatka.json` (318 KB, sha256 `76ee59d4…`) holds every source (centre, strike, dip, rake,
length, width, corners, along-strike and down-dip positions); `kuril_kamchatka_check.json` holds the gate. Rebuilding
from the pinned Slab2 files gives the same bytes (`tests/test_v2_faults.py`).

### The 14-row variant (`kuril_kamchatka_r14`)

The projection gate (`docs/v2/greens.md`) fails on the 7-row basis: 25 km down dip is too coarse for the uplift of
the 2006 and 2025 finite-fault models. The same construction with 14 rows (`scripts/v2_build_faults.py build --rows
14 --name kuril_kamchatka_r14`) gives 1,204 sources of 24.8 × 12.3 km (median), with the same columns. Each row is an
exact half of a 7-row row: widths add up within 0.1 m, lengths agree within 5 m. A pair's summed uplift is within
2 % (median L2; max 5 %) of the 7-row rectangle's, so 14-row Green's functions also stand in for the 7-row basis.

**Gate: pass.**

- Corner depth − Slab2: median 0.16 km, p95 0.54 km, max 1.89 km.
- Length − edges: max 0.73 km. Width − edges: max 0.30 km.
- Dip − Slab2: max 0.65°. Strike − Slab2: p95 5.6°, max 15.0°.

The file is `data/v2/faults/kuril_kamchatka_r14.json` (636 KB, sha256 `1a3b85ee…`), with its check in
`kuril_kamchatka_r14_check.json`. The 7-row file stays the zone's default, and `--basis kuril_kamchatka_r14` selects
the variant in the Green's-function, prior and catalogue scripts.

## Construction

Deterministic, in `faults.build_basis` (the module docstring has the details):

1. Reference curve: the 30-km Slab2 depth contour, smoothed along its length (Gaussian, 50 km).
2. Columns: nodes every 25 km along that curve between 41.0°N and 55.0°N.
3. Profiles: a great-circle line through each node, normal to the curve, traced on the slab from the trench (or 5 km)
   down to 60 km.
4. Rows: each trace cut into 7 pieces of equal slab arc length (7 = the median trace length, 171 km, over 25 km).
5. Each quadrilateral becomes one Okada rectangle: centre on the slab, strike from the dip direction, secant dip, length
   and width from the edges, rake 90° (pure thrust).
6. Index: column-major from the south-west, row 0 (shallowest) first: `index = col × 7 + row`.

## Data and licence

USGS Slab2 (Hayes et al. 2018, Science 362, 58–61; Hayes 2018, USGS data release doi:10.5066/F7PV6JNV). Public domain
(U.S. Government work); the release's metadata states no access or use constraints.

| File | Pin (sha256) |
|---|---|
| `Slab2Distribute_Mar2018.tar.gz` (140,213,438 bytes, ScienceBase item 5aa1b00ee4b0b1c392e86467) | `3f53a835…b7b1d` |
| `kur_slab2_dep_02.24.18.xyz` | `5521eb75…0c22` |
| `kur_slab2_dip_02.24.18.xyz` | `54d5ff73…d99c` |
| `kur_slab2_str_02.24.18.xyz` | `b77296b1…583c` |

The full hashes and the download URL are in `data/v2/faults/slab2_pins.json`. The archive and the extracted grids
stay under `raw/v2/slab2/`, which git ignores. `scripts/v2_build_faults.py fetch` downloads and checks them;
`build` checks the pins, builds the basis, runs the gate and draws the plot.

## For review

- **The 5–60 km band** spans 7 rows. The prior's ruptures use whole rows, so the narrowest rupture is 25 km wide and
  the widest 172 km (all 7 rows). Allen & Hayes widths saturate near 195 km, so Mw ≥ 8.8 ruptures fill the band.
- **Pure thrust (rake 90°)** everywhere. M1 round 3 used two rake components per patch; the M2 basis does not. Oblique
  slip in the northern Kurils and along the Commander segment would need a second rake per source, which doubles the
  Green's functions.
- **The southern end** stops at 41°N on the 30-km contour. It includes the 1952 and 2003 Tokachi-oki areas and the
  junction with the Japan Trench (the 1968 and 2025-12-08 events lie within 60 km of the basis), but not the Japan
  Trench itself.
