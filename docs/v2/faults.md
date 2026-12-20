# V2 fault bases: Kuril-Kamchatka (M2) and the M3 zones

The unit sources that the Green's functions (`docs/v2/greens.md`), the prior (`docs/v2/prior.md`) and the catalogue
(`docs/v2/catalogue.md`) are built on. Code: `src/tsunamisim_v2/faults.py`; runner: `scripts/v2_build_faults.py`;
data: `data/v2/faults/`. The M3 zones (Japan Trench, Cascadia, Aleutians, Tonga-Kermadec, Peru-Chile) are at the
end, under "M3 zones".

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

## M3 zones

The five M3 zones use Kuril-Kamchatka's construction and gate unchanged. The 30-km reference contour is smoothed over
50 km, with 25-km columns, the 5–60 km band and rake 90°. Each zone changes only its slab, its trench side and its
two ends; Kodiak–PWS also changes its reference contour (below). Each adopted basis has twice the default row count,
so its rows are about 12.5 km down dip, like `kuril_kamchatka_r14`. It is named `<zone>_r<rows>`.

Build: `scripts/v2_build_faults.py build --zone <zone> --double-rows`. The zone settings are constants in
`faults.py`. The code changes are additive: `kuril_kamchatka.json` and `kuril_kamchatka_r14.json` rebuild to the same
bytes.

- **Trench side.** Kuril-Kamchatka's trench is east of the arc. Cascadia and Peru-Chile have it to the west, and the
  Aleutians to the south. For those, the contour is scanned along the matching axis (by longitude for the Aleutians),
  and up dip is the curve's tangent turned the other way.
- **Ends.** Each end is set where the profiles still reach 60 km on Slab2, or at a tectonic boundary. The comments in
  `faults.py` give each reason.

| Basis | Slab2 | Trench (top row) | Units (cols × rows) | Corner − Slab2 (median / p95 / max) | Gate | sha256 |
|---|---|---|---|---|---|---|
| `japan_trench_r18` | kur | 35.1°N to 40.6°N | 468 (26 × 18) | 0.11 / 0.45 / 0.62 km | pass | `baa990e4…` |
| `cascadia_r20` | cas | 40.4°N to 48.6°N | 840 (42 × 20) | 0.29 / 1.61 / **4.17 km** | exception (decision 18) | `9afa1c8b…` |
| `aleutians_r12` | alu | 171.6°E to 155°W | 1,092 (91 × 12) | 0.28 / 0.76 / 1.93 km | pass | `9fd835fb…` |
| `aleutians_kodiak_pws_r30` | alu | 155°W to 145.4°W | 810 (27 × 30) | 0.30 / 1.47 / **6.49 km** | exception (decision 18) | `6c4a4b23…` |
| `tonga_kermadec_r14` | ker | 37.5°S to 15.0°S | 1,414 (101 × 14) | 0.16 / 0.69 / 1.21 km | pass | `31a06d95…` |
| `peru_chile_r14` | sam | 43.9°S to 2.9°S | 2,800 (200 × 14) | 0.11 / 0.29 / 0.76 km | pass | `9f9d0219…` |

Every basis is well inside the 2 km bar on the other gate checks:

- Centre depth − Slab2: 0.0001 km at most.
- Length − edges: 0.83 km at most. Width − edges: 0.68 km at most.

Each basis has its gate in `<basis>_check.json` and its plot in `docs/v2/faults_<basis>.png`. Sizes, dip and strike:

| Basis | Length, km (min–max, median) | Width, km (median) | Dip − Slab2, max | Area, km² |
|---|---|---|---|---|
| `japan_trench_r18` | 21.0–30.1 (25.0) | 12.3 | 0.38° | 143,561 |
| `cascadia_r20` | 9.5–37.9 (24.9) | 12.8 | 2.04° | 259,769 |
| `aleutians_r12` | 20.1–35.4 (26.4) | 13.0 | 0.76° | 408,922 |
| `aleutians_kodiak_pws_r30` | 14.2–37.9 (24.1) | 12.2 | 3.64° | 236,990 |
| `tonga_kermadec_r14` | 18.7–40.1 (25.2) | 11.8 | 0.68° | 420,444 |
| `peru_chile_r14` | 19.9–30.1 (25.1) | 13.0 | 0.15° | 905,965 |

Strike is reported, not gated. The check reads Slab2's strike through its unit vector: sin and cos are interpolated,
then combined with atan2, and differences are taken on the circle. Before 2026-12-20 it interpolated the angle
itself. Across 0°/360° that gives nonsense (359° and 1° average to 180°), and it flagged 34 Cascadia and 11
Peru-Chile units by mistake. Re-running the check on all eight bases changed no pass/fail flag. The worst strike
difference changed only in Cascadia (178.8° to 32.4°), Peru-Chile (179.7° to 8.2°) and, by 0.0001°, in
`kuril_kamchatka_r14`. Test: `tests/test_v2_faults_m3.py`. To re-run the check:
`scripts/v2_build_faults.py check --basis <name>`.

| Basis | Strike − Slab2, p95 / max |
|---|---|
| `japan_trench_r18` | 5.4° / 17.9° |
| `cascadia_r20` | 12.9° / 32.4° |
| `aleutians_r12` | 6.4° / 36.8° |
| `aleutians_kodiak_pws_r30` | 24.2° / 81.8° |
| `tonga_kermadec_r14` | 5.7° / 24.3° |
| `peru_chile_r14` | 2.7° / 8.2° |

Strike differences above 30° are all where the slab is nearly flat. Kodiak–PWS has 31 of them, 40–80° on the shelf
off Kodiak, where the slab dips 3–7°; its profiles follow the 20-km contour smoothed over 150 km, not the local
strike. The Aleutians have 4 at 155°W (dip 3–5°), and Cascadia 1 (32°, dip 6.6°).

### Japan Trench

Slab2 'kur' is the same model Kuril-Kamchatka uses. The reference curve runs from 35.5°N to 41.0°N, where
Kuril-Kamchatka's begins, so the two bases share that profile exactly. The first profile's top is at 35.1°N, since Slab2
'kur' stops at 35.0°N. The Boso segment south of that is not covered.

### Cascadia

Slab2 'cas', trench to the west. The reference curve runs from 40.4°N, just north of the Mendocino triple junction,
to 49.3°N; north of that the profiles do not reach 60 km. The top row runs from 40.4°N to 48.6°N. The trench north of
48.6°N, off Vancouver Island, is not covered.

**Gate: fails on corner depth in 26 quads.** They lie in the deepest 4 rows (16–19, whose top edges are at 37–52 km)
and in three groups of columns: 1–4 (40.6–41.3°N), 10–15 (42.8–43.9°N) and 30–31 (47°N). There the deep quads are up
to 30 km long, and the slab's depth is not linear across them. A flat rectangle misses it by up to 4.17 km.

The basis is adopted under the deep-row exception, decision 18 (below), which it passes.

- **Deeper reference contours were tried and not adopted.** Contours of 50–55 km pass the gate (worst 1.5–1.9 km).
  But they leave top-row units 2–7 km long at the Olympic bend (47.1–47.7°N), shorter than a 4′ cell there (about
  5 km). They also end the trench at 47.7°N instead of 48.6°N, which cuts the northern end of a full-margin
  (1700-type) rupture.
- **Contours of 35–45 km** fail by 2.2–3.7 km, and still leave short units.
- **The adopted basis's shortest top-row unit** is 9.5 km long, at the Olympic bend. 17 units are shorter than 15 km.

### Cascadia north (McCrory et al. 2012)

North of about 49.3°N, Slab2 'cas' no longer reaches 60 km. The maintainer chose to extend Cascadia there with McCrory
et al. (2012), the regional Juan de Fuca slab model (2026-12-20). The lead chose the join and the settings.

**The join is at 48.255°N, cascadia_r20's column-36 node,** not at 49.3°N. North of about 48.4°N, Slab2 flattens at
the edge of its coverage and runs 5–15 km shallower than McCrory at depth. South of that the two agree within about
2 km (table below). Cascadia's own basis is cut at that node; its first 36 columns do not change. The north basis's
first profile is the cut basis's last, traced on Slab2, so the two share it exactly.

**Settings search, written down before it was run.** The join is fixed. The search covers 60 settings:

- rows: 16, 17, 18, 19, 20;
- reference contour: 25, 30, 35, 40 km;
- smoothing: 30, 50, 70 km.

The other settings are Kuril-Kamchatka's (25 km columns, 5–60 km, rake 90°). The north end is where the smoothed
reference contour ends. If the profile there does not reach both 5 km and 60 km, the end moves south, in steps of
0.01° of latitude, to the first point where it does.

A setting is rejected if a profile fails, if any quad folds, or if any unit is narrower than 10 km or wider than
17 km down dip. Among the rest:

1. Settings that pass the 2 km gate outright come first. The one with the smallest worst error wins.
2. If none passes, the settings that pass decision 18 exactly as written come next. The one with the smallest (d)
   wins.

A tie means equal at the precision reported: 0.01 km for the gate, 0.01 percentage points for (d). Ties go to the
setting fewest grid steps from the defaults (18 rows, 30 km, 50 km), then to the one with fewer units. If nothing
passes, nothing is adopted and no units are run.

Results: below, once run.

### Aleutians: two bases meeting at 155°W

Slab2 'alu', trench to the south; the contour is scanned by longitude.

- **`aleutians_r12`** runs from 172.5°E to 205.0°E (155°W, the south-west end of Kodiak). West of about 171.5°E,
  Slab2 'alu' does not reach 60 km. The Commander segment, 163.5–172.5°E, is covered by neither this basis nor
  Kuril-Kamchatka.
- **`aleutians_kodiak_pws_r30`** covers Kodiak to Prince William Sound, the 1964 segment, from 155°W to 147°W on the
  curve. Its top row ends at 145.4°W. Here the 5–60 km band is 270–450 km wide and the 30-km contour wraps around
  Cook Inlet. With the zone's usual settings, one basis through Alaska had profiles up to 540 km long that crossed
  each other, and it failed the gate by 5–15 km.
  - So this basis's profiles are normal to the 20-km contour smoothed over 150 km.
  - Its first profile is `aleutians_r12`'s last: `join_profile` = `faults.end_profile(ALEUTIANS)`. The two bases meet
    edge to edge, with no gap or overlap.
  - Column lengths vary more than elsewhere: 14–38 km.

**For the prior:** the Aleutian zone is two bases that meet at 155°W. Ruptures may span the join. A rupture's
along-strike length must come from the units' own lengths, not from a count of columns.

**Gate of `aleutians_kodiak_pws_r30`: fails on corner depth in 33 quads.** They are in rows 25–29 (top edges at
32–53 km), columns 17–25, under Cook Inlet and Anchorage, with errors of 2.0–6.49 km. The basis is adopted under
decision 18, which it passes.

### Tonga-Kermadec

Slab2 'ker', trench to the east. The reference curve runs from 37.0°S, at the Kermadec-Hikurangi junction, to
15.5°S, at the northern end of the Tonga trench. Hikurangi is not included.

### Peru-Chile

Slab2 'sam', trench to the west. The reference curve runs from 44.0°S to 3.0°S (the Gulf of Guayaquil). South of
about 44.1°S the profiles do not reach 60 km on Slab2 'sam'. The basis therefore stops about 200 km short of the
Chile triple junction (46.5°S). It covers most of the 1960 Valdivia rupture zone, but not its southern end.

### The deep-row exception (decision 18)

The rule is in `docs/v2/PLAN.md`, decision 18. A basis that fails the gate only on corner depth is adopted if three
conditions hold:

- (1) Every failing quad lies in a row whose top depth is at least 30 km.
- (2) With 1 m of thrust slip, the built rectangles and the Slab2-following version differ by at most 2% (relative L2
  on the 4′ wet cells within 3°). In the Slab2-following version, each failing quad is replaced by 4 × 4 pieces made
  by the basis's own rectangle rule. This must hold for four patch sets, each containing all failing quads:
  - (a) the whole basis;
  - (b) every row of the failing columns;
  - (c) the failing columns in the deepest third of the rows;
  - (d) the failing quads alone.
- (3) The peak ratio is within [0.98, 1.02] for each of the same patch sets.

**Disclosure.** The 2% threshold was set after Kodiak–PWS's rupture-scale figure of 1.1% was known, and before
Cascadia was tested. Kodiak–PWS's patch set (c) was computed afterwards, at 1.85%.

Script: `scripts/v2_m3_slab_exception.py --basis <basis>`. Record: `data/v2/faults/<basis>_exception.json`.

| Patch set | Kodiak–PWS: rel. L2 / peak ratio | Cascadia: rel. L2 / peak ratio |
|---|---|---|
| (a) whole basis | 0.39% / 1.000 (810 units) | 0.03% / 1.000 (840 units) |
| (b) failing columns, all rows | 0.69% / 1.000 (270) | 0.06% / 1.000 (240) |
| (c) failing columns, deepest third | 1.85% / 1.000 (90; rows 20–29) | 0.57% / 1.000 (84; rows 13–19) |
| (d) failing quads alone | 1.08% / 0.992 (33) | 1.28% / 1.008 (26) |
| (1) top depth of the failing rows | 32.3–52.8 km | 37.1–52.0 km |
| **Rule** | **pass** | **pass** |

Per-quad numbers are for information only.

- **Kodiak–PWS, 33 failing quads tested one at a time:**
  - relative L2: median 3.4%, p90 7.0%, max 13.8%; peak ratio 0.94–1.14;
  - their wet uplift is small, 1–6 cm per metre of slip, against 19 cm for a top-row unit;
  - for comparison, the 102 passing quads in the same rows: median 0.7%, max 6.8%.
- **Cascadia, 26 failing quads:**
  - relative L2: median 1.0%, max 2.2%; peak ratio 0.98–1.02;
  - for comparison, the 142 passing quads in the same rows: median 0.9%, max 4.1%.
- **The Slab2-following pieces** themselves match Slab2 within 1.5 km (Kodiak–PWS) and 1.0 km (Cascadia).

### Slab2 pins (M3)

The models come from the same archive, with the same licence, as Kuril-Kamchatka's. Full hashes are in
`data/v2/faults/slab2_pins.json`.

| File | Pin (sha256) |
|---|---|
| `alu_slab2_dep_02.23.18.xyz` | `d845fcf6…aa4b` |
| `alu_slab2_dip_02.23.18.xyz` | `c6e9c3ed…1f50` |
| `alu_slab2_str_02.23.18.xyz` | `9944dd63…59b4` |
| `cas_slab2_dep_02.24.18.xyz` | `d67aebcb…b9a8` |
| `cas_slab2_dip_02.24.18.xyz` | `78a2709b…a443` |
| `cas_slab2_str_02.24.18.xyz` | `e82fa25e…7ce6` |
| `ker_slab2_dep_02.24.18.xyz` | `0cbb8155…dc79` |
| `ker_slab2_dip_02.24.18.xyz` | `6101d83a…5694` |
| `ker_slab2_str_02.24.18.xyz` | `2709ea9f…be83` |
| `sam_slab2_dep_02.23.18.xyz` | `0522c999…bbca` |
| `sam_slab2_dip_02.23.18.xyz` | `dcdd1c10…411c` |
| `sam_slab2_str_02.23.18.xyz` | `c138d970…7422` |

### Coverage limits

- Japan Trench stops at 35.1°N; the Boso segment is not covered.
- The Commander segment (163.5–172.5°E), between Kuril-Kamchatka and the Aleutians, is not covered.
- Peru-Chile stops about 200 km short of the Chile triple junction.
- Cascadia's trench is covered only to 48.6°N, and its reference curve to 49.3°N.
- Hikurangi, south of Tonga-Kermadec, is not covered.

### For the prior and the catalogue

- **The Aleutians are two bases** (above). Ruptures may span the join at 155°W.
- **Column lengths are not uniform** in Alaska (14–38 km) or Cascadia (9.5–38 km). Lengths and areas come from the
  units, not from column counts.
- **Rake is 90° everywhere.** This is a simplification on oblique margins: the western Aleutians, where convergence
  turns nearly parallel to the trench west of about 180°, and northern Tonga.
- **The Commander gap** means a Kamchatka–Aleutian rupture through 163.5–172.5°E cannot be drawn.
