"""Tracks detector: where tornadoes pass more (or less) often than their region predicts.

METHOD below is the reader-facing description, rendered once per report; this docstring
is for maintainers.

Why this detector exists: the user asked for "a tornado hitting the same spot 2-3 times"
and "this airport sees more tornados", found without anyone naming the place. Every other
engine missed it by design. Storm Events files a tornado once per county it crosses, so a
county corner collects double rows; the scan engine's null relabels types inside one
storm, so it can only ask which of two places one storm treated differently, never which
place gets more storms. This module counts whole SPC tracks (one row per tornado) against a
smooth regional background and asks the between-storm question directly.

Design notes that are not obvious from the code:

- **The null moves storms, not tornadoes, and the test counts storms.** 64 percent of the
  rated tracks in the Van Buren study region share a convective day with another track
  close enough that both could reach one window. A tornado family from one supercell is
  not three independent draws, so tracks are linked into storm blocks and each block is
  translated rigidly. Once storms move whole, counting tracks puts the null's maximum at
  single outbreaks (95th percentile 15.0 against 9.2 counting storms, on Van Buren), so a
  window's count is distinct storms: a storm counts once however many tornadoes it laid.

- **Single-track storms are exact; multi-track storms sit on the lattice.** A single track
  lands anywhere in its cell and its distances are computed per relocation (a precomputed
  box of lattice offsets per track, pruned to what the largest radius can reach). A storm
  of several tracks lands on a cell centre, and its union footprint -- for each era and
  lowest rating, the first rung any qualifying member reaches at each lattice offset -- is
  computed once in _build_storms and stamped per relocation. Deduplicating members inside
  every relocation instead costs a sort per relocation. The observed multi-track storms
  are moved onto the nearest lattice point to match (at most GRID/sqrt(2)); descriptive
  counts use exact positions, and a title pairs days and tracks from one geometry.

- **Expected counts are exact under the generator.** The chance that a storm reaches a
  centre is the anchor density convolved with its footprint: area-weighted capsules for
  single tracks (the jitter), point-evaluated union footprints for multi-track storms.
  Those kernels depend only on shapes and storm layouts, so they are built once and reused
  by every calibration draw; planted tracks are added to them, never rebuilt.

- **The background is fitted once and held fixed (no refit per relocation).** Refitting
  inside every relocation would make the null reproduce the absorption of a cluster by
  its own background, which removes a conservative effect and adds nothing where the
  background is right; where it is wrong (curvature at the bandwidth scale) it is the more
  anti-conservative of the two. Held fixed, it is also 20 times cheaper.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np

from wxledger.fdr import adjust, best_case_floor_factor, by_constant, floor_factor
from wxledger.findings import Finding

DETECTOR = "tracks"
# The family mixes excesses and deficits, which move in opposite directions under the
# null: negative dependence, so Benjamini-Hochberg's PRDS condition cannot be argued.
FDR = "by"

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320
KM_PER_MILE = 1.609344

MODERN_START = 1996  # Storm Events' modern schema; SPC records every end point from 1995
EF_START = dt.date(2007, 2, 1)  # Enhanced Fujita replaced Fujita

# The radius ladder: a fixed geometric ladder, ratio sqrt(2), so each rung doubles the
# window's area and a cluster of any size in range is within a factor sqrt(2) of a rung.
# The bottom rung is set by the data's own precision (see METHOD): about a quarter of the
# pre-1980 start points are given to 0.1 degree, and a track is a straight line between
# two recorded points, so below about 5 km the distance stops meaning anything.
R_MIN_KM = 5.0
N_RUNGS = 6
LADDER_KM = tuple(R_MIN_KM * 2.0 ** (k / 2.0) for k in range(N_RUNGS))
R_MAX_KM = LADDER_KM[-1]
# Lattice spacing: every point of the area lies within GRID/sqrt(2) = 2.5 km of a centre.
GRID_KM = R_MIN_KM / math.sqrt(2.0)
MARGIN_KM = 160.0  # the background is estimated from everything within 100 miles
# Candidate bandwidths (Gaussian sigma), as multiples of the largest radius. All are
# cross-validated and reported, and the best one wins outright.
#
# A background must never be narrower than twice the window it judges, or it absorbs a
# window-sized cluster. That constraint used to be imposed by refusing to CHOOSE a
# bandwidth below 2 x the largest radius -- which silently over-smoothed any region whose
# real structure is finer than 57 km, and then read the structure's own crests as
# hotspots. Measured on 300 fields carrying a 45 km ridge and no hotspot at all, the
# sweep's excess test rejected at 38.3 percent [33.0, 44.0] against a nominal 5, because
# cross-validation wanted 28 km on every one of the 300 and was overruled every time.
# The constraint is now met from the other side: the bandwidth is whatever predicts best,
# and the rungs it cannot judge (2 r > h) are dropped from the sweep. See _rung_mask.
H_FACTORS = (1.0, math.sqrt(2.0), 2.0, 2.0 * math.sqrt(2.0), 4.0, 4.0 * math.sqrt(2.0))
H_RUNG_FACTOR = 2.0  # a rung is testable when the bandwidth is at least twice its radius
# Same-day tracks are one storm block when both could reach a single window.
BLOCK_LINK_KM = 2.0 * R_MAX_KM
CONVECTIVE_DAY_SHIFT_H = 6  # SPC's convective day runs 12Z-12Z, 06:00-06:00 CST
POP_SCALE_KM = 5.0  # town scale for the population covariate
POP_FLOOR_PER_KM2 = 10.0  # rural Arkansas is 10-20 people per square km
# A track's population is the census nearest its year, a year ending in 5 going to the
# earlier one: 1995 takes 1990 and 1996 takes 2000, so no census straddles MODERN_START
# and every census belongs to one era (a test pins it). Each census is the latest tract
# map with every county scaled to its own count that year; see _population.
CENSUS_YEARS = tuple(range(1950, 2021, 10))
CENSUS_ERA = np.array([int(y >= MODERN_START) for y in CENSUS_YEARS], dtype=np.int64)
N_DENS = 3 * len(CENSUS_YEARS)  # generator densities: census times rating level
# Background and population coefficient, fitted alternately. Four is well past
# convergence: on the real Van Buren selection every beta moves under 1e-4 from
# the third round to the fortieth (measured 2026-09-24), and a test pins it.
POP_ITER = 4
# Printed wherever whole-record rated counts sit beside the modern half's.
RATING_CAVEAT = (
    "F-scale ratings before about 1975 were assigned years later from newspaper and "
    "damage accounts and run high, so the early decades carry more F1-and-up tornadoes "
    "than modern rating would give them: the whole record set against the years since "
    "1996 overstates any decline in strong tornadoes."
)
MIN_EXPECTED = 2.0  # a window must expect two tracks to be a cluster, either way
MAX_CLUSTERS = 3  # primary plus two secondaries, per model and direction
TITLE_Q = 0.05
HOLDOUT_P = 0.1
SUPERSAMPLE = 4  # sub-points per lattice cell side when rasterising capsules
ID_SAMPLE = 40
WORK = 4_000_000  # elements per vectorised batch; sets memory, not results

LEVELS = ("F0/EF0", "F1/EF1", "F2/EF2+")
# (lowest rating level, era) -> stratum. Era 0 is the whole record, 1 is 1996 onward.
STRATA = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))
STRATUM_LABEL = {0: "rated tornado", 1: "F1/EF1+ tornado", 2: "F2/EF2+ tornado"}
MODELS = ("bg", "pop")
MODEL_WORDS = {
    "bg": "the regional background",
    "pop": "the regional background and population",
}


METHOD = """\
**What this asks, and who chooses the place.** Where do tornadoes pass more often, or less \
often, than the region around them predicts? Every window this detector tests is generated \
mechanically -- a lattice centre or a county centroid, a radius from a fixed ladder, a rating \
stratum -- and nothing in the code names a place, a size or a span of years. The maximum over \
the whole sweep is what is tested, against the same maximum in relocated fields, so searching \
everywhere is paid for inside the p-value (Kulldorff's principle). This is the between-storm \
question the scan engine cannot ask: its null relabels types inside one storm, so it can only \
say which of two places one storm treated differently.

**The unit.** SPC's actual-tornadoes file, one row per tornado, never Storm Events' county \
pieces (a three-county corner once read as an eleven-fold hotspot that was five tornadoes). A \
track passes within r of a point when the distance from the point to the straight segment \
between its recorded start and end is at most r; a track with no recorded end (NULL, a third of \
the Arkansas and Oklahoma rows and two thirds of those before 1995) is its start point. Half the \
path width is not added to the reach: SPC changed the width field from mean to maximum width in \
1995 (the median rated track here is 50 yd wide before and 100 yd after), so a width-dependent \
reach would change with the convention, and even the 99th percentile's half-width (700 m) is a \
seventh of the smallest radius. Only rated tracks (F/EF 0 and up) are used; the 3 percent with \
an unknown rating are dropped.

**The test counts storm days, not tracks -- a departure from the brief, and why.** Tracks are \
linked into storm blocks: the same SPC convective day (06:00 to 06:00 CST, so an outbreak that \
runs past midnight stays one day) and close enough that both could reach one window (anchors \
within twice the largest radius plus both half-lengths, joined transitively). In the Van Buren \
study region 3,919 rated tracks form 2,040 storm blocks and 64 percent of the tracks share a \
block. A window's count is the number of distinct storm blocks with a qualifying track in reach: \
one storm counts once however many tornadoes it laid down there. Two things force this. The null \
has to move storms whole -- a tornado family from one supercell is not three independent draws, \
and relocating tracks one at a time turns every outbreak into a false hotspot. And once storms \
move whole, a track count's null maximum is set by single outbreaks landing in one window: \
measured on Van Buren over 200 relocations, the 95th percentile of the maximum log likelihood \
ratio is 15.0 counting tracks and 9.2 counting storm days, so a place hit on many separate days \
had to beat one outbreak's clump. The user asked about a place hit "2-3 times", which is days. \
Every line reports both: the strongest Van Buren window is 22 separate days holding 24 tracks.

**Area and enumeration.** The area is the selection's counties, built from their centroids and \
land areas (no polygons): a point belongs to the county whose centroid is nearest, kept where \
that county is selected and within 1.5 times its equal-area radius. Centres are a lattice every \
3.5 km over the area, so every point is within 2.5 km of one, anchored on sel.center when there \
is one, plus every county centroid. Radii are a fixed geometric ladder, 5, 7.1, 10, 14, 20 and \
28 km (ratio sqrt 2, so each rung doubles the window's area); the bottom is set by the data, not \
by a place: about a quarter of the start points before 1980 are given to 0.1 degree, and a track \
is a straight line between two recorded points. Strata are rating categories, not places: every \
rated tornado, F1/EF1 and above, F2/EF2 and above, each over the whole record and over 1996 \
onward. For Van Buren that is 1,768 centres times 6 radii times 6 strata, 63,648 windows.

**The background.** Estimated from the tracks themselves over the area plus a margin of 160 km, \
so the area's edge is not the background's edge: one Gaussian kernel intensity of track \
midpoints per era (before 1996, from 1996) and rating level, edge-corrected for the study \
region's boundary. The bandwidth is chosen by storm-blocked spatial cross-validation: the region \
is cut into squares twice the largest radius on a side, each square's count is predicted from \
everything outside it with every storm that touches the square also removed (so an outbreak \
cannot predict itself), and the bandwidth with the best held-out Poisson likelihood wins. \
Candidates run from 28 to 160 km and the best one wins outright. For Van Buren the \
cross-validated optimum is 56.6 km (held-out log likelihood 11,936 at 28 km, 11,959 at 40, \
11,963 at 57, 11,951 at 80, 11,939 at 113, 11,929 at 160); for Arkansas statewide it is also \
56.6 (25,373 / 25,435 / 25,459 / 25,440 / 25,398 / 25,365).

**Which windows that bandwidth is allowed to judge.** A background must never be narrower than \
twice the window it scores, or it is fitted through the window's own tracks and absorbs the \
cluster the sweep is looking for. That constraint used to be imposed by refusing to *choose* a \
bandwidth below 57 km -- which silently over-smoothed any region whose real structure is finer \
than that, and then read the structure's own crests as hotspots. Measured on 300 fields carrying \
a 45 km-wide ridge and no hotspot anywhere on it, the sweep's excess test rejected at 38.3 \
percent [33.0, 44.0] against a nominal 5, and 8 of the 300 runs titled a hotspot; \
cross-validation asked for 28 km on all 300 fields and was overruled on all 300. The constraint \
is now met from the other side: the bandwidth is whatever predicts best, and the rungs it cannot \
judge (radius more than half the bandwidth) are dropped from the sweep -- from the observed \
field and from every relocation alike, so the maximum is taken over the same windows in both and \
the Monte Carlo p stays exact. On the same 300 ridge fields that puts the excess test at 3.2 \
percent [2.0, 4.9] and the titles at 0 of 300; cross-validation then picks 28 km on 263 of the \
300 and 40 km on the other 37, and the rungs above half of that are dropped. The price is paid \
where it should be: in that region the record cannot separate a 28 km hotspot from the ridge it \
sits on, so the detector stops claiming it can. Every finding lists `rungs_tested_km` and \
`rungs_dropped_km`. Neither Van Buren nor Arkansas drops a rung: both cross-validate to 56.6 km, \
which covers the whole ladder, so this changes nothing about what either reports -- the Van \
Buren run is unchanged to the last digit (22 days within 10 km against 6.1 expected, p 0.003, \
q 0.022; Sallisaw p 0.01, q 0.049; the named point p 0.003, and 0.10 under population).

**The population term.** Rated tornadoes follow structures: a tornado has to damage something to \
earn F1. So every finding is tested twice, once against the background alone and once against the \
background times exp(beta z), where z is log(people per square km + 10) in the census nearest the \
tornado's year, smoothed at 5 km, minus its own regional average at the same bandwidth -- so the \
term can only explain town-scale variation the background cannot hold. The censuses run from 1950 \
to 2020, and a year ending in 5 takes the earlier one, so 1995 is set against 1990 and 1996 \
against 2000 and no census straddles the era split. From 1990, the first census to put the whole \
country in tracts, each census is its own tract map: 1990's tracts at the internal points of its \
STF1A summary files, 2000's onward at population-weighted centroids. Before 1990 there is no map, \
so 1990's is carried back: each county is scaled to its own count that year (Forstall's 1900-1990 \
county table), and inside the county each 1990 tract's share follows its 1990 population times the \
share of the housing around it that was already standing, from the 2017-2021 ACS count of units by \
year built in the 2020 tracts within a few km -- a tract whose houses all went up after 1970 held \
few people in 1960. A county with no count that year takes its state's ratio -- created or \
re-coded since, which is Alaska, Puerto Rico, a dozen Virginia cities and four counties elsewhere \
(Broomfield, Cibola, La Paz, Menominee), none of them in the Plains. Every finding carries \
`population_census_method`, how each census's map was built, and `population_county_share`, the \
share of the region's people scaled by their own county's count. Until 2026-09-25 the 2020 map \
stood in for every year, as it stood and then scaled county by county. *Checked against the \
censuses whose tracts are known* (`tracks.backcast_check`): built from the 2020 tracts as if 1990, \
2000 and 2010 had none, and compared with their real tracts on the covariate itself over \
Arkansas's 10,995 lattice centres, the root mean square error over the tenth of centres that \
changed most is 0.654 with housing age, 0.670 with county counts alone and 0.783 for the 2020 map \
as it stands at 1990; 0.426, 0.440 and 0.508 at 2000; 0.378, 0.383 and 0.396 at 2010 (Van Buren, \
1990: 0.634, 0.676 and 0.781). Housing age is the best of the three at every horizon, but only by \
1 to 6 percent over county counts: most of what a backcast can recover is each county's own \
growth, and the real tract maps are what remove the rest. So the censuses from 1990 carry no \
backcast error at all, and the four before reach back 10 to 40 years from a real map. beta is \
fitted per era and rating by conditional Poisson likelihood with the background as an offset, each \
track scored against its own census, alternating with a background re-estimated from tracks \
weighted by exp(-beta z), so that background cannot absorb the towns' own excess. Estimated once \
from all tracks instead, it did: it carried the towns' excess smeared over the bandwidth into \
their rural surroundings, and on fields that really follow population the population model's \
deficit test rejected at 7.0 percent [5.1, 9.6]. For Van Buren beta is 0.46, 0.69 and 0.62 for F0, \
F1 and F2 and above before 1996 and 0.31, 0.31 and 0.51 from 1996 (0.48, 0.62, 0.58, 0.30, 0.32 \
and 0.49 against the 2020 map alone: set against the people who were there, the old F1 and F2 \
reports follow population more closely), so ten times the region's population density multiplies \
the *anchor intensity* for F1/EF1+ by about five before 1996 and two after. A window's expected \
count moves much less than that, and the difference matters when reading a finding: the term \
multiplies the density at a storm's anchor, while a window's expectation integrates that density \
over every anchor a track of that shape could reach from, so a town-scale bump is averaged away, \
and the faster the longer the tracks. Measured on the real Van Buren selection, the anchor \
intensity taken over every F1/EF1+ track of every era and census: at Fort Smith, 28 times the \
region's rural density in 2020, it rises 3.8-fold but the whole-record window expectation rises \
1.81-fold at 5 km and 1.21-fold at 28 km; at Sallisaw, 4 times rural, it rises 1.58-fold and the \
window expectation 1.10-fold at 5 km and 0.99-fold at 28. So "it survives the population \
correction" means less at a small town than the beta suggests, and every window carries both \
expectations so the reader can see the size of the correction it actually got. Every tested window \
reports its expectation and p under both models, and `depends_on_population` says plainly when it \
is significant under one and not the other.

**The era split, on every whole-record window.** The two halves of the record are not equally \
good evidence, and a single p cannot say which half a finding came from. Every rated start point \
before 1995 sits on a 0.01 degree grid (a quarter of those before 1980 on a 0.1 degree one), \
and the older practice placed a report near the named place it was reported from, so an excess \
made mostly of pre-1996 rows can be a place that was written down often rather than one that was \
hit often. The null cannot see this: it holds each track's year but draws its position from a \
background that assumes the same smooth field in both halves. So every whole-record window \
carries `era_split` -- its days, tracks and expectation under both models before and from 1996 \
-- and its detail says which half carries the excess. On the real Van Buren selection this \
separates two findings that share a p-value: Sallisaw runs at 6.3 times expectation before 1996 \
and 2.2 after, while Van Buren runs at 4.0 and 3.3. The split is descriptive; it is never a test, \
and it never changes a p or a q.

**The null.** Every storm block is translated rigidly to an anchor drawn from its members' own \
era-and-rating backgrounds (mixed in proportion to the members' ratings), with the matching \
population term in the population model. Translation keeps each track's length, orientation, \
rating and year and the storm's internal layout, and because the backgrounds are per era, the \
2007 change from Fujita to Enhanced Fujita and the doubling of rated counts after 2011 are held \
in place and cannot create a spatial finding. Expected counts are exact under this generator, \
not simulated: the density convolved with each storm's footprint -- the area-weighted capsule of \
a single track, the union footprint of a storm of several. The mean of 300 relocations meets the \
expectation to within 1.3 percent in every stratum and radius. Single-track storms land anywhere \
inside their cell; storms of several tracks land on the cell centre, and the observed ones are \
moved onto the nearest lattice point to match (at most 2.5 km), which is what lets their union \
footprints be computed once. Descriptive counts use the exact positions. The background is \
fitted to the data once and held fixed across relocations; refitting inside each would remove a \
slightly conservative absorption effect and, where the background is wrong, add an \
anti-conservative one.

**Statistic and family.** For a window with c storm days where mu were expected, the Poisson log \
likelihood ratio c log(c / mu) - (c - mu), counted as an excess where c > mu and as a deficit \
where c < mu, only where mu is at least 2. Four sweep tests (excess and deficit, each against the \
background and against background and population) and, when the selection names a point, two tests \
at that point (the strongest of its 36 windows, either direction, against the same statistic at \
the same point in every relocation): at most six. p = (1 + #{relocated maximum >= observed}) / \
(n_sim + 1), 999 relocations by default. Deficits are their own tests with their own maximum: a \
place that gets fewer tornadoes than its surroundings is an answer too. The family is excesses and \
deficits together, negatively dependent, so `FDR = "by"` (Benjamini-Yekutieli), and a title names \
a hotspot or a hole only at a within-run q of 0.05 or less; otherwise it states the count and says \
it is not distinguishable. At 999 relocations six tests reach q 0.0025 with every test at the \
floor together and 0.015 for a lone window, so the p floor never blocks a title (`p_floor_q` and \
`lone_floor_q` say so on every finding). Up to two secondary windows per sweep, the best sharing \
no ground with any window already taken, are listed with their own p against the same maximum \
(conservative, as in SaTScan) and are not separate tests.

**The "hit here N times" line.** For sel.center and every county centroid, always, significant \
or not: how many distinct tracks, and on how many separate days, passed within each radius of \
the ladder, for each rating, over the whole record and from 1996, where the track count falls \
among the area's lattice centres (a percentile), and the days each model expects. Whether it is \
unusual is the test's answer, not the rank: the named point is itself tested (above), and each \
county centroid carries whether it lies inside a significant window, plus its own local p, \
uncorrected for the number of centroids and labelled so.

**Holdout.** For each rating, the best excess window on 1950-1995 alone -- chosen without seeing \
1996 onward -- is tested on 1996 onward against the same relocations. A whole-record excess is \
`confirmed` when that first-half window is the same place and its second half beats its \
expectation with p below 0.1.

**Calibration, measured.** Fields with no hotspot at all, drawn from the selection's own fitted \
background: every real Van Buren storm block relocated from it, so the fields keep the real \
shapes, years, ratings and outbreak structure. The detector then runs as run() does, backgrounds \
refitted to each field, 99 relocations per field; every rejection is false. Rejection rates at \
alpha 0.05 with Wilson 95 percent intervals, 500 fields each unless stated. The population rows \
were re-measured on 2026-09-26 on the within-county maps (each census's own tracts from 1990, \
housing age before), as they had been the day before on the decade maps; both times the background \
rows came back identical to the last digit, as they must, since that model did not change.

*Read the per-test rates below, not the "a title anywhere in the run" lines.* Those were measured \
at 99 relocations, where the smallest p a run can report is 0.01. Benjamini-Yekutieli over six \
tests turns a lone 0.01 into q = 0.147, so one false window alone can never be titled there; a \
title needs several tests near the floor together -- three at 0.01 (0.01 x 6 x 2.45 / 3 = 0.049), \
or all six at 0.02 or less -- which happens only when both models and the named point all catch \
one chance clump. So those lines count tests failing together, not one false window named. This \
paragraph used to call a six-test title at 99 relocations arithmetically impossible, reading the \
lone-test floor as the family's, and put the few that appeared down to families that shrank to two \
tests; a calibration family never shrinks (a direction with no window enters as p 1), and the \
titles are the correlated case. The detector ships at 999 relocations, where a lone window reaches \
q = 0.015 and a title is reachable; measured there on 300 independent-generator gradient fields \
with no hotspot -- all 300 producing a full six-test family, 12 seconds a field -- the run-level \
false-title rate is 1 of 300, 0.33 percent [0.06, 1.9], and the per-test rates are excess 2.0 \
percent [1.2, 3.5], deficit 3.2 [2.0, 4.9], named point 2.2 [1.3, 3.7]. Those are the family and \
per-test figures that mean something. `calibrate()` reports both floors beside the family rate -- \
every test at the floor (`q_floor`, which decides `title_reachable`) and one alone \
(`lone_q_floor`) -- so a vacuous run, or one that can title only on several tests together, says \
so on its face.

*At the chosen bandwidth, 56.6 km, 500 fields.* Against the regional background, excess 0.6 \
percent [0.2, 1.8], deficit 4.8 percent [3.2, 7.0], the named point 4.6 percent [3.1, 6.8]; \
against background and population, excess 1.0 percent [0.4, 2.3], deficit 4.4 percent [2.9, 6.6], \
the named point 4.0 percent [2.6, 6.1]. A title anywhere in the run: 0 of 500 [0.0, 0.8 percent].

*At half that bandwidth, 28.3 km, 500 fields*, where the rung rule tests the four rungs up to 14 \
km. Against the regional background, excess 0.0 percent [0.0, 0.8], deficit 3.2 percent [2.0, \
5.1], the named point 3.2 percent [2.0, 5.1]; against background and population, excess 0.0 \
percent [0.0, 0.8], deficit 3.2 percent [2.0, 5.1], the named point 3.2 percent [2.0, 5.1]. A \
title anywhere in the run: 0 of 500 [0.0, 0.8 percent]. These replace figures measured before the \
rung rule, with the whole ladder tested, which read 0.0, 1.8 and 3.6 against the background; this \
paragraph said the rule could only make them more conservative, and the deficit test's rise from \
1.8 to 3.2 percent shows that was asserted, not measured. Every rate is still under 0.05.

*At double, 113.1 km, 500 fields.* Against the regional background, excess 7.0 percent [5.1, 9.6], \
deficit 11.8 percent [9.3, 14.9], the named point 5.4 percent [3.7, 7.7]; against background and \
population, excess 6.2 percent [4.4, 8.7], deficit 9.4 percent [7.1, 12.3], the named point 6.2 \
percent [4.4, 8.7]. A title anywhere in the run: 1 of 500 [0.0, 1.1 percent].

*On fields that really follow population* (the truth is the fitted population model, so towns draw \
ratings the way Van Buren's did in each decade), 56.6 km, 500 fields. The population model's own \
tests are its null here: excess 1.2 percent [0.5, 2.6], deficit 5.0 percent [3.4, 7.3], the named \
point 4.4 percent [2.9, 6.6]. The background-only tests are not, and what they do on these fields \
is the reason the correction exists: excess 7.2 percent [5.2, 9.8], deficit 8.2 percent [6.1, \
10.9], the named point 16.6 percent [13.6, 20.1]. A title anywhere in the run: 4 of 500 [0.3, 2.0 \
percent]; see above for what that line can and cannot show. With 2020's people standing in for \
every year the same rows read 1.4, 7.6 and 3.8 for the population model and 20.0, 11.2 and 16.6 \
for the background alone; the truth is a different field now, and the population deficit's move \
from 7.6 to 5.0 lies inside the overlap of the two intervals, so it is not evidence that the newer \
maps fixed anything.

*The machinery on its own terms*, 300 and 300 fields: with the background (and the population \
coefficient with it) held at the truth rather than refitted, each field is exchangeable with its \
own relocations, so only the p-value arithmetic is on trial. Background: excess 3.3 percent [1.8, \
6.0], deficit 7.0 percent [4.6, 10.5], the named point 5.7 percent [3.6, 8.9]. Background and \
population: excess 6.0 percent [3.8, 9.3], deficit 4.3 percent [2.5, 7.3], the named point 5.0 \
percent [3.0, 8.1]. Every interval brackets 0.05.

Reproduce with, for example, `uv run python -c "import duckdb, json; from types import \
SimpleNamespace as N; from wxledger import tracks; con = duckdb.connect('data/wxledger.duckdb', \
read_only=True); con.execute('SET threads=4'); sel = N(counties='05033 05131 05047 05083 05127 \
05143 40001 40021 40061 40079 40135'.split(), states=['AR', 'OK'], center=(35.451176, -94.354003), \
stations=[], notes=[], area=N(label='Van Buren, AR (50 mi)')); \
print(json.dumps(tracks.calibrate(con, sel, n_draws=500, n_sim=99, truth='bg', \
bandwidth_factor=1.0)))"`, with `bandwidth_factor` 0.5 or 2.0, `truth='pop'`, or `refit=False` for \
the other rows. Each 500-field run takes about 70 minutes on one core with six running at once on \
six cores.

Read together. At the chosen bandwidth every test brackets 0.05 or sits below it, and the excess \
tests sit well below it (0.6 and 1.0 percent, mean p 0.65): a background fitted to the same tracks \
absorbs part of any window's own excess, most of it at the 28 km rung, where a 57 km kernel keeps \
an eighth of its weight inside the window. Halving the bandwidth makes everything more \
conservative -- a 28 km background soaks up exactly what the sweep is looking for, and the excess \
tests then reject nothing in 500 fields, which is the deaf end of the trade. Doubling it is \
anti-conservative, 7.0 percent for excesses and 11.8 for deficits, because a 113 km background \
flattens the regional gradient and the troughs it leaves read as holes. That is what the bandwidth \
decides, measured rather than asserted, and it is why a rung is tested only when the bandwidth is \
at least twice its radius. Benjamini-Yekutieli over the six tests is what keeps a whole run quiet: \
no field at the chosen bandwidth and one field in 500 at double produced a title.

*Checked a second time by an independent generator.* The rates above come from relocating the \
real storm blocks with the detector's own null, so a fault shared by the null and the harness \
could not show. They were re-measured on fields drawn instead from an *analytic* intensity by \
rejection sampling -- nothing in that generator touches the detector -- with storms of one to \
five tracks, real lengths, orientations, ratings, years and point tracks, and no hotspot \
anywhere. Measured after the rung rule above, at 99 relocations, with a test the run did not \
produce counted as a non-rejection. On 500 fields carrying an eight-fold west-to-east gradient: \
excess 1.7 percent [1.1, 2.7], deficit 5.3 [4.1, 6.9], named point 2.8 [1.9, 4.0]. On 300 fields \
carrying a 180-fold gradient: excess 0.7 [0.3, 1.7], deficit 3.0 [1.9, 4.7], named point 1.3 \
[0.7, 2.6]. On the 300 ridge fields: excess 3.2 [2.0, 4.9], deficit 0.2 [0.0, 0.9], named point \
2.8 [1.8, 4.5]. Every rate sits at or below 0.05 and every interval brackets it or lies under \
it. The generator is three lines of recipe, not a fixture: draw storm centres from the intensity \
by rejection sampling (uniform; exp(0.004 x); exp(0.010 x); or the 45 km ridge of \
`tests/test_tracks.py::_ridge_rows`), give each storm 1-5 tracks within 15 km on one day, \
lengths exponential(4 km), bearings 45 degrees +/- 20, ratings F0:F1:F2:F3 = 45:35:15:5, years \
uniform over 1950-2025, 30 percent of the pre-1995 ones with no end point; write them to a \
scratch store and call `run()`. `_ridge_rows` and the two tests beside it hold the shape that \
found the fault, so a future change that reintroduces it fails in CI rather than in a report.

*The year-preserving relocation, attacked on purpose.* Rated tornado counts in this region \
roughly doubled after 2011, which is survey practice, not weather. Two more sets of 300 \
independent fields test whether that can be turned into a place. With the doubling spread evenly \
over the whole region -- a pure reporting change -- excess 2.3 percent [1.4, 3.9], deficit 3.3 \
[2.2, 5.1], named point 3.3 [2.2, 5.1]: nothing. With the doubling confined to the eastern third \
of the region, excess 1.8 percent [1.0, 3.3], and not one of the rejections in 300 fields landed \
in the boosted third. The null preserves each track's year and fits a separate background per \
era, so a change in when tornadoes are recorded cannot become a change in where. The limit of \
that guarantee is scale: a third of a region is far coarser than the background's bandwidth, so \
the background absorbs it. A survey practice that changed in **one county only** is the same \
shape as a hotspot and this detector cannot tell them apart -- which is exactly why the \
reviewer's Van Buren and Charleston leads carry a reporting explanation, and why a finding here \
is a question to check on the ground, not a verdict.

*Power, re-measured by the same independent generator.* Gradient fields with the density matched \
to Van Buren (4.2 storm days expected within 10 km of the plant point, 14.1 within 20 km), extra \
single-track F1+ storms planted on separate days, detection = the sweep's primary excess has p \
at most 0.05 and is centred on the plant, 60 fields per cell. Within 10 km: 2.9x its expected \
share 22 percent [13, 34], 4.1x 88 percent [78, 94], 5.1x 100 percent [94, 100]. Within 20 km: \
2.0x 20 percent [12, 32], 3.0x 100 percent [94, 100], 4.0x 100 percent [94, 100]. That is the \
same shape as the builder's own curve and a little blunter at the margin (it reported 49 percent \
where this reports 20 at 20 km and 2x), on a field with two thirds the density. The conclusion \
is unchanged and is the honest answer to the question that started this: at 20 km a place has to \
see about three times its share before this record can show it, and "hit two or three more times \
than usual" over a town-sized 5 km circle is not separable from chance at all.

The gap between the machinery figures and the fitted ones is the price of fitting the background, \
and the population coefficient with it, to the same tracks the test then scores, and it is not \
symmetric. For excesses it is conservative: 3.3 percent held fixed against 0.6 fitted. For the \
population model's deficits on fields that really follow population it ran the other way while \
2020's people stood in for every year, 5.3 percent held fixed against 7.6 fitted, which was put \
down to beta being fitted once to the observed tracks and never refitted in the relocations; with \
a census per decade it read 5.7 held fixed against 5.2 fitted, and on the within-county maps 4.3 \
held fixed against 5.0 fitted. Both pairs sit inside overlapping intervals, so the honest reading \
is that a population-model hole has not been shown to run hot at the chosen bandwidth, not that it \
has been shown not to. With the mountain lean in Known limits, a hole is still the least-verified \
thing this detector reports.

**Power, measured.** A hotspot planted in the same fields: extra single-track storms (copies of \
real F1/EF1+ tracks, each on its own day) with midpoints inside a disk around the least \
populated lattice centre at least 38 km inside the area (5 km NW of Nicut, OK, 35.643, -94.5879, \
0 people within 10 km), as many as the background already expects there times the multiple. \
Detected means the sweep's primary excess against the regional background has p <= 0.05 and is \
centred within the planted disk. 100 fields per cell, 99 relocations, `tracks.power(con, sel)` \
with the same selection:

*Within 20 km*, where the background expects 20.2 storm days: 2.0 times (20 planted) 49 percent \
[39, 59]; 3.0 times (40 planted) 100 percent [96, 100]; 4.0 times (61 planted) 100 percent [96, \
100]; 5.0 times (81 planted) 100 percent [96, 100]. *Within 10 km*, where the background expects \
6.9 storm days: 2.0 times (7 planted) 4 percent [2, 10]; 3.0 times (14 planted) 61 percent [51, \
70]; 4.1 times (21 planted) 100 percent [96, 100]; 4.9 times (27 planted) 100 percent [96, 100]. \
*Within 5 km*, where the background expects 2.5 storm days: 2.2 times (3 planted) 0 percent [0, \
4]; 3.0 times (5 planted) 0 percent [0, 4]; 4.2 times (8 planted) 23 percent [16, 32]; 5.0 times \
(10 planted) 56 percent [46, 65].

The smallest planted hotspot found at least 80 percent of the time is three times the background's \
storm days over a 20 km circle (40 extra storms where 20 were expected: found every time; twice, \
49 percent) and four times over a 10 km circle (21 extra where 6.9 were expected: every time; \
three times, 61 percent). At the bottom rung it is blunt: within 5 km, where this region expects \
2.5 storm days in 76 years, five times that is found 56 percent of the time and three times never. \
So "a tornado hit this spot two or three more times than usual" is not something this record can \
separate from chance at town scale, and the conservative excess test is paid for exactly there. \
The population model costs nothing in open country (60 percent and 100 at the same two cells, \
against 59 and 100 for the background in the same fields; re-measured on 2026-09-26 on the \
within-county maps). On a town -- 5 km NE of Van Buren, 48,537 people within 10 km -- both models \
detect a planted excess at the same rate (three times: 36 percent against the background, 36 with \
population; four times: 97 and 97), because the population term only discounts what the rest of \
the region's towns justify: in a field where towns draw no extra ratings, beta stays near zero. In \
a field where they do, it discounts hard (tests/test_tracks.py plants eight such towns: the town \
window is p 0.0075 against the background and 0.97 with population, while an open-country plant is \
0.0025 under both).

**Runtime.** Measured with OMP, MKL, OpenBLAS and Polars capped at 4 threads and DuckDB at 4 \
(numpy and scipy's FFT run on one core here, and the relocations are where the time goes): Van \
Buren, 11 counties, 3,919 tracks and 1,768 centres, 39 seconds; Arkansas, 75 counties, 8,491 \
tracks and 11,070 centres, 3 minutes 30 seconds. Both at the default 999 relocations per model.

**Known limits.** Circles on a lattice, not county polygons. A track is a straight segment; a \
curving path is measured to its chord. Before 1990 a county's people are placed by the housing \
still standing when the ACS counted it: a house pulled down before then counts in no band, so \
where old farmhouses were abandoned or old town cores cleared, the early decades put too few of \
their people there and too many in what survived; and 1990's tracts sit at internal points, which \
in a large rural tract can lie well away from its people. F-scale ratings before about 1975 were \
assigned years later and run high, so the whole record holds more F1-and-up tornadoes per year \
than modern rating would give it. Each era is tested against its own era's background, which \
absorbs that wherever the old practice ran high evenly across the region, so it reaches the count \
lines -- where the whole record sits beside the years since 1996, and every such line says so -- \
and not, to first order, the p-values. The storm-block link is a rule, not an observation: two \
separate storms on one day within about 60 km become one block, which makes the test slightly more \
conservative, never less. The cross-validation, the population fit and the background see the same \
data as the test, and none of that is repeated inside the relocations. Calibration holds the \
bandwidth at the value cross-validation chose on the real data rather than re-choosing it per \
field. The Van Buren area's own tracks sit slightly below its 57 km background at the smallest \
radii (the Ouachita and Boston Mountains are sparser than the smoothing carries), which leans the \
deficit tests toward finding holes there, and the calibration's truth is smooth at that scale and \
cannot show it. That lean, and a population-model deficit rate that has not been shown either way \
(above), are why a hole is the least-verified thing here, and a mountain hole the least of it."""

# ----------------------------------------------------------------- small helpers


def _num(x: Any, nd: int = 3) -> float | None:
    """JSON-native rounded float; None for missing or non-finite."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd) + 0.0


def _pv(x: Any) -> float | None:
    """p-values keep three significant figures so 1e-4 does not round to 0."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.3g}")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials. (0.0, 1.0) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _seg_d2(
    px: np.ndarray,
    py: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    inv_l2: np.ndarray,
) -> np.ndarray:
    """Squared distance from points p to segments s + t u, t in [0, 1].

    inv_l2 is 1 / |u|^2, or 0 for a track with no end point, which makes t = 0 and the
    distance the distance to the start: a point, never a line to the equator.
    """
    wx = px - sx
    wy = py - sy
    t = (wx * ux + wy * uy) * inv_l2
    np.clip(t, 0.0, 1.0, out=t)
    wx -= t * ux
    wy -= t * uy
    return wx * wx + wy * wy


def track_distance_km(
    lat: float,
    lon: float,
    slat: float,
    slon: float,
    elat: float | None,
    elon: float | None,
) -> float:
    """Distance from a point to one track, in km, on a local flat projection.

    The descriptive twin of the vectorised counting: a track with no recorded end
    (elat/elon None) is its start point.
    """
    kx = KM_PER_DEG_LON * math.cos(math.radians(lat))
    sx, sy = (slon - lon) * kx, (slat - lat) * KM_PER_DEG_LAT
    if elat is None or elon is None:
        return math.hypot(sx, sy)
    ex, ey = (elon - lon) * kx, (elat - lat) * KM_PER_DEG_LAT
    ux, uy = ex - sx, ey - sy
    l2 = ux * ux + uy * uy
    d2 = _seg_d2(
        np.zeros(1),
        np.zeros(1),
        np.array([sx]),
        np.array([sy]),
        np.array([ux]),
        np.array([uy]),
        np.array([1.0 / l2 if l2 > 0 else 0.0]),
    )
    return float(math.sqrt(float(d2[0])))


# ------------------------------------------------------------------ the lattice


@dataclass
class _Frame:
    """Projection, lattice, study region and the area of interest.

    Local equirectangular projection about the area's mean county centroid: x east and y
    north in km. The lattice has spacing `g`; point (i, j) sits at (x0 + i g, y0 + j g).
    For a place the origin is the place itself, so the user's own point is a lattice
    centre and its expected counts need no interpolation.
    """

    lat0: float
    lon0: float
    kx: float
    g: float
    x0: float
    y0: float
    nx: int
    ny: int
    w_mask: np.ndarray  # (ny, nx) bool: the study region, area plus margin
    aoi_mask: np.ndarray  # (ny, nx) bool: the area of interest
    aoi_index: np.ndarray  # (ny, nx) int32: centre index, -1 outside the area
    aoi_i: np.ndarray  # centre lattice columns
    aoi_j: np.ndarray  # centre lattice rows
    extra_x: np.ndarray  # off-lattice centres (county centroids), km
    extra_y: np.ndarray
    extra_label: list[str]
    extra_fips: list[str]
    center_index: int | None  # lattice-centre index of sel.center, if any
    county_fips: list[str]
    county_label: dict[str, str]
    county_x: np.ndarray  # every selection county's centroid, aligned with county_fips
    county_y: np.ndarray

    @property
    def n_lattice(self) -> int:
        return int(self.aoi_i.size)

    @property
    def n_extra(self) -> int:
        return int(self.extra_x.size)

    def project(self, lat: Any, lon: Any) -> tuple[np.ndarray, np.ndarray]:
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * KM_PER_DEG_LAT

    def unproject(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return self.lat0 + y / KM_PER_DEG_LAT, self.lon0 + x / self.kx

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.rint((x - self.x0) / self.g).astype(np.int64),
            np.rint((y - self.y0) / self.g).astype(np.int64),
        )

    def bbox_latlon(self, pad_km: float = 0.0) -> tuple[float, float, float, float]:
        xa, xb = self.x0 - pad_km, self.x0 + (self.nx - 1) * self.g + pad_km
        ya, yb = self.y0 - pad_km, self.y0 + (self.ny - 1) * self.g + pad_km
        la, lo_a = self.unproject(xa, ya)
        lb, lo_b = self.unproject(xb, yb)
        return float(la), float(lb), float(lo_a), float(lo_b)


def _county_rows(con: duckdb.DuckDBPyConnection, fips: list[str]) -> list[tuple]:
    if not fips:
        return []
    return con.execute(
        "SELECT county_fips, name, state, lat, lon, land_sqkm FROM counties "
        f"WHERE county_fips IN ({', '.join('?' * len(fips))}) ORDER BY county_fips",
        fips,
    ).fetchall()


def _build_frame(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    margin_km: float = MARGIN_KM,
    g: float = GRID_KM,
) -> _Frame | None:
    """The lattice over the selection's counties and their margin.

    Counties have centroids and land areas here, not polygons, so the area is built as
    the Voronoi cells of every county centroid in the region (a point belongs to the
    county whose centroid is nearest), kept where the owner is a selection county and
    lies within 1.5 times its equal-area radius -- the same reach area.py uses to find a
    county's stations. The study region is the area dilated by the margin.
    """
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    fips = [str(f) for f in (getattr(sel, "counties", None) or [])]
    rows = _county_rows(con, fips)
    if not rows:
        return None
    lat = np.array([float(r[3]) for r in rows])
    lon = np.array([float(r[4]) for r in rows])
    land = np.array([float(r[5]) if r[5] else 1500.0 for r in rows])
    lat0, lon0 = float(lat.mean()), float(lon.mean())
    kx = KM_PER_DEG_LON * math.cos(math.radians(lat0))
    cx, cy = (lon - lon0) * kx, (lat - lat0) * KM_PER_DEG_LAT
    reach = 1.5 * np.sqrt(land / math.pi)
    center = getattr(sel, "center", None)
    if center is not None:
        ox = (float(center[1]) - lon0) * kx
        oy = (float(center[0]) - lat0) * KM_PER_DEG_LAT
    else:
        ox, oy = float(cx.mean()), float(cy.mean())
    xa, xb = float((cx - reach).min()) - margin_km, float((cx + reach).max()) + margin_km
    ya, yb = float((cy - reach).min()) - margin_km, float((cy + reach).max()) + margin_km
    i_lo, i_hi = math.floor((xa - ox) / g), math.ceil((xb - ox) / g)
    j_lo, j_hi = math.floor((ya - oy) / g), math.ceil((yb - oy) / g)
    x0, y0 = ox + i_lo * g, oy + j_lo * g
    nx, ny = i_hi - i_lo + 1, j_hi - j_lo + 1

    # Every county centroid in the lattice's box, for the Voronoi assignment.
    la0 = lat0 + (y0 - margin_km) / KM_PER_DEG_LAT
    la1 = lat0 + (y0 + ny * g + margin_km) / KM_PER_DEG_LAT
    lo0 = lon0 + (x0 - margin_km) / kx
    lo1 = lon0 + (x0 + nx * g + margin_km) / kx
    allc = con.execute(
        "SELECT county_fips, lat, lon FROM counties "
        "WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
        [la0, la1, lo0, lo1],
    ).fetchall()
    sel_set = {str(r[0]) for r in rows}
    others = [r for r in allc if str(r[0]) not in sel_set]
    all_x = np.concatenate([cx, (np.array([float(r[2]) for r in others]) - lon0) * kx])
    all_y = np.concatenate([cy, (np.array([float(r[1]) for r in others]) - lat0) * KM_PER_DEG_LAT])
    gx = x0 + np.arange(nx) * g
    gy = y0 + np.arange(ny) * g
    px, py = np.meshgrid(gx, gy)
    dist, owner = cKDTree(np.column_stack([all_x, all_y])).query(
        np.column_stack([px.ravel(), py.ravel()])
    )
    own_sel = owner < len(rows)
    ok = own_sel & (dist <= np.where(own_sel, reach[np.minimum(owner, len(rows) - 1)], 0.0))
    aoi = ok.reshape(ny, nx)
    if center is not None:
        ci, cj = int(round((ox - x0) / g)), int(round((oy - y0) / g))
        aoi[cj, ci] = True  # the user's own point is always a centre
    if not aoi.any():
        return None
    w = distance_transform_edt(~aoi) * g <= margin_km
    aoi_j, aoi_i = np.nonzero(aoi)
    index = np.full((ny, nx), -1, dtype=np.int32)
    index[aoi_j, aoi_i] = np.arange(aoi_i.size, dtype=np.int32)
    center_index = None
    if center is not None:
        center_index = int(index[int(round((oy - y0) / g)), int(round((ox - x0) / g))])
    labels = {str(r[0]): f"{r[1]}, {r[2]}" for r in rows}
    # County centroids are centres too, off the lattice. For a county selection the
    # centroid IS sel.center, which is already a lattice centre, so it is not repeated.
    keep = [
        k
        for k in range(len(rows))
        if center is None or math.hypot(float(cx[k]) - ox, float(cy[k]) - oy) > 0.5 * g
    ]
    return _Frame(
        lat0=lat0,
        lon0=lon0,
        kx=kx,
        g=g,
        x0=x0,
        y0=y0,
        nx=nx,
        ny=ny,
        w_mask=w,
        aoi_mask=aoi,
        aoi_index=index,
        aoi_i=aoi_i.astype(np.int64),
        aoi_j=aoi_j.astype(np.int64),
        extra_x=cx[keep].astype(np.float64),
        extra_y=cy[keep].astype(np.float64),
        extra_label=[labels[str(rows[k][0])] for k in keep],
        extra_fips=[str(rows[k][0]) for k in keep],
        center_index=center_index,
        county_fips=[str(r[0]) for r in rows],
        county_label=labels,
        county_x=cx.astype(np.float64),
        county_y=cy.astype(np.float64),
    )


# ------------------------------------------------------------------- the tracks


@dataclass
class _Tracks:
    """Rated tracks whose anchor (midpoint; the start for a track with no end) lies in
    the study region, in the frame's km coordinates, with their storm blocks."""

    track_id: list[str]
    om: list[str]
    date: list[dt.date]
    year: np.ndarray
    mag: np.ndarray
    level: np.ndarray  # 0 F0, 1 F1, 2 F2 and above
    modern: np.ndarray  # 1 for 1996 onward
    has_end: np.ndarray
    slat: np.ndarray
    slon: np.ndarray
    elat: np.ndarray  # equal to slat where no end was recorded
    elon: np.ndarray
    len_mi: np.ndarray
    wid_yd: np.ndarray
    ax: np.ndarray  # anchor, km
    ay: np.ndarray
    sx: np.ndarray  # start relative to the anchor
    sy: np.ndarray
    ux: np.ndarray  # end minus start
    uy: np.ndarray
    inv_l2: np.ndarray
    day: np.ndarray  # convective day ordinal
    census: np.ndarray  # index into CENSUS_YEARS: the census nearest the year
    block: np.ndarray  # storm block id
    n_blocks: int
    ox: np.ndarray  # anchor minus block centre
    oy: np.ndarray
    block_era: np.ndarray  # per block: 0 before 1996, 1 from 1996
    block_levels: np.ndarray  # per block: (n_blocks, 3) member counts by rating level
    n_end_inconsistent: int = 0
    block_size: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    block_census: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def n(self) -> int:
        return int(self.year.size)

    @property
    def category(self) -> np.ndarray:
        """0..5: era (0 before 1996, 1 from 1996) times three plus rating level."""
        return (self.modern * 3 + self.level).astype(np.int64)


_ARRAYS = (
    "year",
    "mag",
    "level",
    "modern",
    "has_end",
    "slat",
    "slon",
    "elat",
    "elon",
    "len_mi",
    "wid_yd",
    "ax",
    "ay",
    "sx",
    "sy",
    "ux",
    "uy",
    "inv_l2",
    "day",
    "census",
)


def _concat_tracks(a: _Tracks, b: _Tracks) -> _Tracks:
    """a then b, b's blocks kept apart from a's (planted tracks are their own storms)."""
    out = _Tracks(
        track_id=a.track_id + b.track_id,
        om=a.om + b.om,
        date=a.date + b.date,
        **{k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in _ARRAYS},
        block=np.zeros(a.n + b.n, dtype=np.int64),
        n_blocks=0,
        ox=np.zeros(a.n + b.n),
        oy=np.zeros(a.n + b.n),
        block_era=np.zeros(0, dtype=np.int64),
        block_levels=np.zeros((0, 3), dtype=np.int64),
        n_end_inconsistent=a.n_end_inconsistent + b.n_end_inconsistent,
    )
    _set_blocks(out, np.concatenate([a.block, b.block + a.n_blocks]))
    return out


_TRACK_SQL = """
SELECT track_id, om, yr, date, time, mag, slat, slon,
       (elat IS NOT NULL AND elon IS NOT NULL) AS has_end,
       coalesce(elat, slat) AS elat, coalesce(elon, slon) AS elon,
       coalesce(len_mi, 0) AS len_mi, coalesce(wid_yd, 0) AS wid_yd
FROM tornado_tracks
WHERE mag IS NOT NULL
  AND (slat + coalesce(elat, slat)) / 2 BETWEEN ? AND ?
  AND (slon + coalesce(elon, slon)) / 2 BETWEEN ? AND ?
ORDER BY date, time, track_id
"""


def _census_index(year: Any) -> np.ndarray:
    """Index into CENSUS_YEARS of the census nearest each year (see CENSUS_YEARS)."""
    c = (np.asarray(year, dtype=np.int64) + 4) // 10 * 10
    return (np.clip(c, CENSUS_YEARS[0], CENSUS_YEARS[-1]) - CENSUS_YEARS[0]) // 10


def _convective_day(d: dt.date, time: str | None) -> int:
    """SPC's convective day, 06:00 to 06:00 CST, as a date ordinal. An outbreak that
    runs past midnight stays one day; a missing time reads as noon."""
    hh = 12
    if time:
        try:
            hh = int(str(time).split(":")[0])
        except ValueError:
            hh = 12
    return d.toordinal() - (1 if hh < CONVECTIVE_DAY_SHIFT_H else 0)


def _load_tracks(con: duckdb.DuckDBPyConnection, frame: _Frame) -> _Tracks:
    la, lb, lo_a, lo_b = frame.bbox_latlon(pad_km=frame.g)
    rows = con.execute(_TRACK_SQL, [la, lb, lo_a, lo_b]).fetchall()
    slat = np.array([float(r[6]) for r in rows], dtype=np.float64)
    slon = np.array([float(r[7]) for r in rows], dtype=np.float64)
    has_end = np.array([bool(r[8]) for r in rows], dtype=bool)
    elat = np.array([float(r[9]) for r in rows], dtype=np.float64)
    elon = np.array([float(r[10]) for r in rows], dtype=np.float64)
    sxa, sya = frame.project(slat, slon)
    exa, eya = frame.project(elat, elon)
    ax, ay = (sxa + exa) / 2.0, (sya + eya) / 2.0
    ci, cj = frame.cell_of(ax, ay)
    inside = (ci >= 0) & (ci < frame.nx) & (cj >= 0) & (cj < frame.ny)
    inside[inside] = frame.w_mask[cj[inside], ci[inside]]
    keep = np.nonzero(inside)[0]
    ux, uy = (exa - sxa)[keep], (eya - sya)[keep]
    l2 = ux * ux + uy * uy
    len_km = np.array([float(r[11]) for r in rows], dtype=np.float64)[keep] * KM_PER_MILE
    seg_km = np.sqrt(l2)
    inconsistent = int((has_end[keep] & (seg_km > np.maximum(2.0 * len_km, len_km + 10.0))).sum())
    year = np.array([int(r[2]) for r in rows], dtype=np.int64)[keep]
    mag = np.array([int(r[5]) for r in rows], dtype=np.int64)[keep]
    tr = _Tracks(
        track_id=[str(rows[k][0]) for k in keep],
        om=[str(rows[k][1]) for k in keep],
        date=[rows[k][3] for k in keep],
        year=year,
        mag=mag,
        level=np.minimum(np.maximum(mag, 0), 2).astype(np.int64),
        modern=(year >= MODERN_START).astype(np.int64),
        has_end=has_end[keep],
        slat=slat[keep],
        slon=slon[keep],
        elat=elat[keep],
        elon=elon[keep],
        len_mi=len_km / KM_PER_MILE,
        wid_yd=np.array([float(r[12]) for r in rows], dtype=np.float64)[keep],
        ax=ax[keep],
        ay=ay[keep],
        sx=(sxa - ax)[keep],
        sy=(sya - ay)[keep],
        ux=ux,
        uy=uy,
        inv_l2=np.where(l2 > 0, 1.0 / np.where(l2 > 0, l2, 1.0), 0.0),
        day=np.array([_convective_day(rows[k][3], rows[k][4]) for k in keep], dtype=np.int64),
        census=_census_index(year),
        block=np.zeros(keep.size, dtype=np.int64),
        n_blocks=0,
        ox=np.zeros(keep.size),
        oy=np.zeros(keep.size),
        block_era=np.zeros(0, dtype=np.int64),
        block_levels=np.zeros((0, 3), dtype=np.int64),
        n_end_inconsistent=inconsistent,
    )
    _set_blocks(tr, _link_blocks(tr))
    return tr


def _link_blocks(tr: _Tracks, link_km: float = BLOCK_LINK_KM) -> np.ndarray:
    """Storm blocks: tracks on one convective day whose segments could both reach one
    window, joined transitively (single linkage). Two anchors closer than twice the
    largest radius plus both half-lengths are linked."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = tr.n
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    half = 0.5 * np.sqrt(tr.ux * tr.ux + tr.uy * tr.uy)
    order = np.argsort(tr.day, kind="stable")
    cuts = np.nonzero(np.diff(tr.day[order]))[0] + 1
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for grp in np.split(order, cuts):
        if grp.size < 2:
            continue
        dx = tr.ax[grp, None] - tr.ax[None, grp]
        dy = tr.ay[grp, None] - tr.ay[None, grp]
        reach = link_km + half[grp, None] + half[None, grp]
        a, b = np.nonzero(np.triu(dx * dx + dy * dy <= reach * reach, 1))
        rows.append(grp[a])
        cols.append(grp[b])
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    graph = coo_matrix((np.ones(r.size), (r, c)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.int64)


def _set_blocks(tr: _Tracks, labels: np.ndarray) -> None:
    tr.block = labels
    nb = int(labels.max()) + 1 if labels.size else 0
    tr.n_blocks = nb
    cnt = np.bincount(labels, minlength=nb).astype(np.float64)
    tr.block_size = cnt.astype(np.int64)
    bx = np.bincount(labels, weights=tr.ax, minlength=nb) / np.maximum(cnt, 1)
    by = np.bincount(labels, weights=tr.ay, minlength=nb) / np.maximum(cnt, 1)
    tr.ox = tr.ax - bx[labels]
    tr.oy = tr.ay - by[labels]
    first = np.full(nb, -1, dtype=np.int64)
    first[labels[::-1]] = np.arange(labels.size)[::-1]
    tr.block_era = tr.modern[first] if nb else np.zeros(0, dtype=np.int64)
    tr.block_census = tr.census[first] if nb else np.zeros(0, dtype=np.int64)
    lv = np.zeros((nb, 3), dtype=np.int64)
    np.add.at(lv, (labels, tr.level), 1)
    tr.block_levels = lv


# -------------------------------------------------------------- smoothing on the lattice


class _Smoother:
    """Gaussian smoothing by FFT, zero outside the lattice (padding of 4 sigma)."""

    def __init__(self, shape: tuple[int, int], sigma_cells: float):
        from scipy import fft

        self._fft = fft
        ny, nx = shape
        pad = int(math.ceil(4.0 * sigma_cells)) + 1
        self.shape = shape
        self.pshape = (fft.next_fast_len(ny + pad), fft.next_fast_len(nx + pad))
        py, px = self.pshape
        yy = np.minimum(np.arange(py), py - np.arange(py)).astype(np.float64)
        xx = np.minimum(np.arange(px), px - np.arange(px)).astype(np.float64)
        s2 = 2.0 * max(sigma_cells, 1e-6) ** 2
        ker = np.exp(-(yy[:, None] ** 2) / s2) * np.exp(-(xx[None, :] ** 2) / s2)
        self.hat = fft.rfft2(ker / ker.sum())

    def __call__(self, a: np.ndarray) -> np.ndarray:
        ny, nx = self.shape
        f = self._fft
        out = f.irfft2(f.rfft2(a, s=self.pshape) * self.hat, s=self.pshape)[:ny, :nx]
        return np.maximum(out, 0.0)


def _grid_counts(
    frame: _Frame, x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None
) -> np.ndarray:
    i, j = frame.cell_of(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    ok = (i >= 0) & (i < frame.nx) & (j >= 0) & (j < frame.ny)
    flat = j[ok] * frame.nx + i[ok]
    wt = None if w is None else np.asarray(w, dtype=np.float64)[ok]
    out = np.bincount(flat, weights=wt, minlength=frame.nx * frame.ny)
    return out.reshape(frame.ny, frame.nx).astype(np.float64)


def _intensity(frame: _Frame, smooth: _Smoother, grid: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Edge-corrected kernel intensity on the study region (tracks per cell)."""
    return np.where(frame.w_mask, smooth(grid * frame.w_mask) / np.maximum(edge, 1e-12), 0.0)


def _rung_mask(h: float) -> np.ndarray:
    """Which rungs of the ladder a background of bandwidth `h` is entitled to judge.

    A window of radius r is testable only when h >= 2 r: a narrower background is fitted
    through the window's own tracks and absorbs the very cluster the sweep is looking
    for, and a background that cannot resolve the region's real structure at scale r
    reports that structure as a cluster. Cross-validation picks h from the data, so this
    is the constraint that keeps the two honest. The smallest rung is always kept, so a
    selection whose structure is finer than 10 km still gets its descriptive counts and
    one testable scale rather than silence.
    """
    m = np.array([H_RUNG_FACTOR * r <= h * (1.0 + 1e-9) for r in LADDER_KM])
    if not m.any():
        m[0] = True
    return m


def _choose_bandwidth(
    frame: _Frame, tr: _Tracks, factors: tuple[float, ...] = H_FACTORS
) -> tuple[float, list[dict[str, Any]]]:
    """Gaussian bandwidth by storm-blocked spatial cross-validation.

    The study region is cut into squares twice the largest radius on a side. Each square's
    track count is predicted from every track outside it, with every storm block that has
    a member inside it also removed (so an outbreak cannot predict itself), the square
    treated as unobserved in the edge correction, and the thinning from the removed blocks
    undone. The bandwidth with the best held-out Poisson log likelihood wins. Squares the
    size of the largest window mean the choice is made on how well the regional field
    predicts window-sized counts it never saw.
    """
    side = max(1, int(round(2.0 * R_MAX_KM / frame.g)))
    per_row = (frame.nx + side - 1) // side
    ci, cj = frame.cell_of(tr.ax, tr.ay)
    sq_of_track = (cj // side) * per_row + (ci // side)
    grid_all = _grid_counts(frame, tr.ax, tr.ay)
    wm = frame.w_mask.astype(np.float64)
    jj, ii = np.nonzero(frame.w_mask)
    sq_cell = (jj // side) * per_row + (ii // side)
    squares = np.unique(sq_cell)
    n_total = tr.n
    scores: list[dict[str, Any]] = []
    best_h, best_ll = R_MAX_KM * max(factors), -np.inf
    for f in factors:
        h = R_MAX_KM * f
        smooth = _Smoother((frame.ny, frame.nx), h / frame.g)
        g_all = smooth(grid_all * wm)
        g_w = smooth(wm)
        ll = 0.0
        for sq in squares:
            members = sq_of_track == sq
            n_b = int(members.sum())
            ex = np.isin(tr.block, np.unique(tr.block[members])) if n_b else members
            n_ex = int(ex.sum())
            cells = sq_cell == sq
            bmask = np.zeros_like(wm)
            bmask[jj[cells], ii[cells]] = 1.0
            num = g_all
            if n_ex:
                num = g_all - smooth(_grid_counts(frame, tr.ax[ex], tr.ay[ex]) * wm)
            den = g_w - smooth(bmask)
            lam = np.maximum(num[jj[cells], ii[cells]], 0.0) / np.maximum(
                den[jj[cells], ii[cells]], 1e-9
            )
            n_out_train = n_total - n_ex
            scale = (n_total - n_b) / n_out_train if n_out_train > 0 else 1.0
            mu = max(float(lam.sum()) * scale, 1e-9)
            ll += n_b * math.log(mu) - mu
        scores.append(
            {
                "bandwidth_km": _num(h, 1),
                "heldout_loglik": _num(ll, 2),
                "rungs_testable": int(_rung_mask(h).sum()),
            }
        )
        if ll > best_ll:
            best_h, best_ll = h, ll
    return best_h, scores


# ------------------------------------------------------------------- population


def _population(
    con: duckdb.DuckDBPyConnection, frame: _Frame
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """(z, tracts). z is log(people per square km + floor) on the lattice, smoothed at
    town scale, one map per census in CENSUS_YEARS (population.census_maps: a census's
    own tracts from 1990 on, the decades before carried back from 1990 by county
    counts and the age of the housing). tracts holds each census's points and people,
    how each map was built and the share of its people scaled by their own county's
    count, with the latest census's points also as x, y and pop. (None, empty) when
    no tract populations are loaded."""
    from wxledger import population

    none: dict[str, Any] = {"x": np.zeros(0), "y": np.zeros(0), "pop": np.zeros(0)}
    maps = population.census_maps(con, frame.bbox_latlon(pad_km=3.0 * POP_SCALE_KM), CENSUS_YEARS)
    if not maps:
        return None, none
    have = sorted(maps)
    smooth = _Smoother((frame.ny, frame.nx), POP_SCALE_KM / frame.g)
    z, points, method, share = [], [], [], []
    for year in CENSUS_YEARS:
        # a census no tract of which reaches the box takes the nearest one that does
        m = maps.get(year) or maps[min(have, key=lambda v: abs(v - year))]
        x, y = frame.project(m["lat"], m["lon"])
        points.append((x, y, m["pop"]))
        people = smooth(_grid_counts(frame, x, y, m["pop"])) / (frame.g * frame.g)
        z.append(np.log(people + POP_FLOOR_PER_KM2))
        method.append(m["method"])
        share.append(m["own_share"])
    x, y, pop = points[-1]
    return np.stack(z), {
        "x": x,
        "y": y,
        "pop": pop,
        "by_census": points,
        "method": method,
        "own_share": np.array(share),
    }


BETA_BOUND = 5.0


def _fit_beta(lam: np.ndarray, zt: np.ndarray, z_obs: np.ndarray, n_per: np.ndarray) -> float:
    """Population coefficient by conditional Poisson likelihood, the background held as
    an offset. zt is (census, cell) and a track of census k is drawn from lam(s) exp(b
    zt_k(s)), so maximise b * sum z_i - sum_k n_k log sum_s lam(s) exp(b zt_k(s)), where
    n_k counts the tracks of census k.

    The likelihood is concave, so its score, sum z_i - sum_k n_k E_b,k[z], falls
    monotonically in b and the root is bracketed and bisected. Plain Newton from 0 is not
    safe here: the covariate is near zero across open country and spikes at towns, so the
    first step overshoots and the iteration oscillates between the bounds (measured on a
    synthetic field with eight towns: it returned -5 for the one rating the towns were
    planted in).
    """
    n = z_obs.size
    use = np.nonzero(n_per)[0]
    zu = zt[use]
    if n < 5 or not use.size or float(np.ptp(zu, axis=1).max()) <= 0:
        return 0.0
    nu = n_per[use].astype(np.float64)
    zsum = float(z_obs.sum())
    zmax = float(np.abs(zu).max())

    def score(b: float) -> float:
        a = b * zu
        w = lam[None, :] * np.exp(a - a.max(axis=1, keepdims=True))
        s = w.sum(axis=1)
        mean = np.where(s > 0, (w * zu).sum(axis=1) / np.where(s > 0, s, 1.0), 0.0)
        return zsum - float((nu * mean).sum())

    lo, hi = -BETA_BOUND, BETA_BOUND
    if score(lo) <= 0:
        return lo
    if score(hi) >= 0:
        return hi
    tol = 1e-6 / max(zmax, 1e-9)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------ expected-count kernels


@dataclass
class _Kernels:
    """Area-weighted capsule coverage, summed per (track category, generator density).

    k[p, r, dy + ky, dx + kx] is the expected number of category-c tracks first reached
    at rung r (inside LADDER[r], outside LADDER[r-1]) from a centre (dx, dy) cells from
    a block anchor drawn from density d, where p indexes the pair (c, d).
    """

    ky: int
    kx: int
    pairs: list[tuple[int, int]]
    k: np.ndarray  # (n_pairs, N_RUNGS, 2 ky + 1, 2 kx + 1) float64


def _track_rows(tr: _Tracks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(track, generator density, weight) rows. A block is placed by one of its members'
    rating densities, chosen in proportion to the members of each rating. Densities are
    per census and rating (N_DENS), so the population model can place a 1955 storm by
    1950's people; the background model repeats its era's density for every census."""
    size = tr.block_levels.sum(axis=1).astype(np.float64)
    ts, ds, ws = [], [], []
    for lv in range(3):
        share = tr.block_levels[:, lv] / np.maximum(size, 1.0)
        t = np.nonzero(share[tr.block] > 0)[0]
        ts.append(t)
        ds.append(tr.block_census[tr.block[t]] * 3 + lv)
        ws.append(share[tr.block[t]])
    return np.concatenate(ts), np.concatenate(ds).astype(np.int64), np.concatenate(ws)


def _build_kernels(tr: _Tracks, g: float, s: int = SUPERSAMPLE) -> _Kernels:
    r2 = np.array(LADDER_KM) ** 2
    qx = tr.ox + tr.sx  # track start relative to its block anchor
    qy = tr.oy + tr.sy
    lo_x = np.ceil((np.minimum(qx, qx + tr.ux) - R_MAX_KM - g / 2) / g).astype(np.int64)
    hi_x = np.floor((np.maximum(qx, qx + tr.ux) + R_MAX_KM + g / 2) / g).astype(np.int64)
    lo_y = np.ceil((np.minimum(qy, qy + tr.uy) - R_MAX_KM - g / 2) / g).astype(np.int64)
    hi_y = np.floor((np.maximum(qy, qy + tr.uy) + R_MAX_KM + g / 2) / g).astype(np.int64)
    kx = int(max(np.abs(lo_x).max(initial=0), np.abs(hi_x).max(initial=0)))
    ky = int(max(np.abs(lo_y).max(initial=0), np.abs(hi_y).max(initial=0)))
    rt, rd, rw = _track_rows(tr)
    cat = tr.category
    pair_keys = sorted({(int(cat[t]), int(d)) for t, d in zip(rt, rd, strict=True)})
    pair_of = {p: i for i, p in enumerate(pair_keys)}
    rp = np.array([pair_of[(int(cat[t]), int(d))] for t, d in zip(rt, rd, strict=True)])
    rp = rp.astype(np.int64) if rp.size else np.zeros(0, dtype=np.int64)
    wy, wx = 2 * ky + 1, 2 * kx + 1
    nbx = hi_x[rt] - lo_x[rt] + 1
    nby = hi_y[rt] - lo_y[rt] + 1
    per = nbx * nby * s * s
    acc = np.zeros(len(pair_keys) * N_RUNGS * wy * wx, dtype=np.float64)
    sub = ((np.arange(s) + 0.5) / s - 0.5) * g
    start = 0
    while start < rt.size:
        csum = np.cumsum(per[start:])
        stop = start + max(1, int(np.searchsorted(csum, WORK, side="right")))
        rows = np.arange(start, stop)
        sizes = per[rows]
        e_row = np.repeat(rows, sizes)
        local = np.arange(int(sizes.sum())) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        cell, sp = local // (s * s), local % (s * s)
        bx = nbx[e_row]
        ix = lo_x[rt[e_row]] + cell % bx
        iy = lo_y[rt[e_row]] + cell // bx
        t = rt[e_row]
        px = ix * g + sub[sp % s]
        py = iy * g + sub[sp // s]
        d2 = _seg_d2(px, py, qx[t], qy[t], tr.ux[t], tr.uy[t], tr.inv_l2[t])
        rung = np.searchsorted(r2, d2, side="left")
        ok = rung < N_RUNGS
        key = ((rp[e_row[ok]] * N_RUNGS + rung[ok]) * wy + (iy[ok] + ky)) * wx + (ix[ok] + kx)
        acc += np.bincount(key, weights=rw[e_row[ok]] / (s * s), minlength=acc.size)
        start = stop
    # Per rung, not cumulative: expectations then go through _to_strata exactly as the
    # counts do, so the two can never disagree about which rungs a window includes.
    k = acc.reshape(len(pair_keys), N_RUNGS, wy, wx)
    return _Kernels(ky=ky, kx=kx, pairs=pair_keys, k=k)


@dataclass
class _Conv:
    pshape: tuple[int, int]
    khat: np.ndarray  # (n_pairs, N_RUNGS, py, px // 2 + 1) complex
    ky: int
    kx: int
    pairs: list[tuple[int, int]]


def _prepare_conv(frame: _Frame, kern: _Kernels) -> _Conv:
    from scipy import fft

    py = fft.next_fast_len(frame.ny + 2 * kern.ky + 1)
    px = fft.next_fast_len(frame.nx + 2 * kern.kx + 1)
    khat = fft.rfft2(kern.k, s=(py, px), axes=(-2, -1)).astype(np.complex64)
    return _Conv(pshape=(py, px), khat=khat, ky=kern.ky, kx=kern.kx, pairs=kern.pairs)


def _bilinear(grid: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """grid[..., y, x] at fractional lattice coordinates."""
    ny, nx = grid.shape[-2:]
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, ny - 2)
    tx, ty = fx - x0, fy - y0
    return (
        grid[..., y0, x0] * (1 - tx) * (1 - ty)
        + grid[..., y0, x0 + 1] * tx * (1 - ty)
        + grid[..., y0 + 1, x0] * (1 - tx) * ty
        + grid[..., y0 + 1, x0 + 1] * tx * ty
    )


def _expected(frame: _Frame, conv: _Conv, dens: np.ndarray) -> np.ndarray:
    """Expected count per (centre, rung, category) under a generator whose block
    anchors follow `dens` (N_DENS, ny, nx), census times rating level, each slice
    summing to 1 over the study region."""
    from scipy import fft

    n_c = frame.n_lattice + frame.n_extra
    out = np.zeros((n_c, N_RUNGS, 6), dtype=np.float64)
    if not conv.pairs:
        return out
    phat = fft.rfft2(dens, s=conv.pshape, axes=(-2, -1))
    fx = (frame.extra_x - frame.x0) / frame.g
    fy = (frame.extra_y - frame.y0) / frame.g
    for c in range(6):
        idx = [i for i, (pc, _) in enumerate(conv.pairs) if pc == c]
        if not idx:
            continue
        acc = np.zeros(conv.khat.shape[1:], dtype=np.complex128)
        for i in idx:
            acc += phat[conv.pairs[i][1]][None, :, :] * conv.khat[i]
        full = fft.irfft2(acc, s=conv.pshape, axes=(-2, -1))
        grid = full[:, conv.ky : conv.ky + frame.ny, conv.kx : conv.kx + frame.nx]
        out[: frame.n_lattice, :, c] = grid[:, frame.aoi_j, frame.aoi_i].T
        if frame.n_extra:
            out[frame.n_lattice :, :, c] = _bilinear(grid, fx, fy).T
    return np.maximum(out, 0.0)


# ------------------------------------------------------------------- counting


@dataclass
class _Elements:
    """Per track, the lattice offsets its capsule at the largest radius can reach,
    relative to the lattice column/row at the lower-left corner of its box.

    Offsets that cannot come within the largest radius wherever the anchor falls inside
    its cell are pruned once, here: the corners of a short track's box and most of a
    long diagonal track's. `eoff` is the offset as a flat index into the padded lookup.
    """

    xmin: np.ndarray
    ymin: np.ndarray
    nbx: np.ndarray
    nby: np.ndarray
    start: np.ndarray
    size: np.ndarray
    eoff: np.ndarray  # int64 flat offset into the padded lattice
    dxg: np.ndarray  # float32 offset in km from the box corner
    dyg: np.ndarray
    pad: int
    nxp: int
    lookup: np.ndarray  # padded flat centre index, -1 outside the area
    ux: np.ndarray  # float32 copies of the segment for the hot loop
    uy: np.ndarray
    inv_l2: np.ndarray


def _elements(tr: _Tracks, frame: _Frame, pad: int | None = None) -> _Elements:
    g = frame.g
    xmin = np.minimum(tr.sx, tr.sx + tr.ux) - R_MAX_KM
    xmax = np.maximum(tr.sx, tr.sx + tr.ux) + R_MAX_KM
    ymin = np.minimum(tr.sy, tr.sy + tr.uy) - R_MAX_KM
    ymax = np.maximum(tr.sy, tr.sy + tr.uy) + R_MAX_KM
    nbx = (np.floor((xmax - xmin) / g) + 1).astype(np.int64)
    nby = (np.floor((ymax - ymin) / g) + 1).astype(np.int64)
    box = nbx * nby
    bstart = np.cumsum(box) - box
    t = np.repeat(np.arange(tr.n), box)
    local = np.arange(int(box.sum())) - np.repeat(bstart, box)
    dix = local % nbx[t]
    diy = local // nbx[t]
    # The lattice point lies in [corner + d g, corner + d g + g) whatever the sub-cell
    # position; keep it unless even the nearest point of that square is out of reach.
    cxr = xmin[t] - tr.sx[t] + dix * g + g / 2
    cyr = ymin[t] - tr.sy[t] + diy * g + g / 2
    d2 = _seg_d2(cxr, cyr, 0.0, 0.0, tr.ux[t], tr.uy[t], tr.inv_l2[t])
    keep = np.sqrt(d2) - g / math.sqrt(2.0) <= R_MAX_KM
    t, dix, diy = t[keep], dix[keep], diy[keep]
    size = np.bincount(t, minlength=tr.n).astype(np.int64)
    start = np.cumsum(size) - size
    need = int(max(nbx.max(initial=1), nby.max(initial=1))) + 2
    pad = need if pad is None else max(int(pad), need)
    nxp = frame.nx + 2 * pad
    lookup = np.full((frame.ny + 2 * pad) * nxp, -1, dtype=np.int32)
    lookup[(frame.aoi_j + pad) * nxp + (frame.aoi_i + pad)] = np.arange(
        frame.n_lattice, dtype=np.int32
    )
    return _Elements(
        xmin=xmin,
        ymin=ymin,
        nbx=nbx,
        nby=nby,
        start=start,
        size=size,
        eoff=(diy * nxp + dix).astype(np.int64),
        dxg=(dix * g).astype(np.float32),
        dyg=(diy * g).astype(np.float32),
        pad=pad,
        nxp=nxp,
        lookup=lookup,
        ux=tr.ux.astype(np.float32),
        uy=tr.uy.astype(np.float32),
        inv_l2=tr.inv_l2.astype(np.float32),
    )


def _count_tracks(frame: _Frame, tr: _Tracks, el: _Elements, ax: np.ndarray, ay: np.ndarray):
    """Distinct tracks per (centre, rung, category) for tracks anchored at (ax, ay):
    non-cumulative over rungs, lattice centres then county centroids. Exact geometry:
    point-to-segment distance from every centre a track can reach."""
    g = frame.g
    n_lat = frame.n_lattice
    n_c = n_lat + frame.n_extra
    r2 = (np.array(LADDER_KM) ** 2).astype(np.float32)
    i0 = np.ceil((ax + el.xmin - frame.x0) / g).astype(np.int64)
    j0 = np.ceil((ay + el.ymin - frame.y0) / g).astype(np.int64)
    ai_lo, ai_hi = int(frame.aoi_i.min()), int(frame.aoi_i.max())
    aj_lo, aj_hi = int(frame.aoi_j.min()), int(frame.aoi_j.max())
    rel = (i0 <= ai_hi) & (i0 + el.nbx - 1 >= ai_lo) & (j0 <= aj_hi) & (j0 + el.nby - 1 >= aj_lo)
    t_sel = np.nonzero(rel)[0]
    cat = tr.category
    out = np.zeros(n_c * N_RUNGS * 6, dtype=np.int64)
    if not t_sel.size:
        return out.reshape(n_c, N_RUNGS, 6)
    qx = ax + tr.sx  # segment start
    qy = ay + tr.sy
    sizes = el.size[t_sel]
    total = int(sizes.sum())
    ends = np.cumsum(sizes)
    e = np.arange(total) + np.repeat(el.start[t_sel] - (ends - sizes), sizes)
    t = np.repeat(t_sel, sizes)
    base = (j0 + el.pad) * el.nxp + (i0 + el.pad)
    centre = el.lookup[base[t] + el.eoff[e]]
    ok = centre >= 0
    e, t, centre = e[ok], t[ok], centre[ok]
    bx = (frame.x0 + i0 * g - qx).astype(np.float32)
    by = (frame.y0 + j0 * g - qy).astype(np.float32)
    d2 = _seg_d2(bx[t] + el.dxg[e], by[t] + el.dyg[e], 0.0, 0.0, el.ux[t], el.uy[t], el.inv_l2[t])
    rung = np.searchsorted(r2, d2, side="left")
    ok = rung < N_RUNGS
    key = (centre[ok].astype(np.int64) * N_RUNGS + rung[ok]) * 6 + cat[t[ok]]
    out += np.bincount(key, minlength=out.size)
    if frame.n_extra:
        px = frame.extra_x[None, :] - qx[t_sel, None]
        py = frame.extra_y[None, :] - qy[t_sel, None]
        d2 = _seg_d2(
            px, py, 0.0, 0.0, tr.ux[t_sel, None], tr.uy[t_sel, None], tr.inv_l2[t_sel, None]
        )
        rung = np.searchsorted(r2, d2.ravel(), side="left").reshape(d2.shape)
        tt, xx = np.nonzero(rung < N_RUNGS)
        key = ((n_lat + xx) * N_RUNGS + rung[tt, xx]) * 6 + cat[t_sel[tt]]
        out += np.bincount(key, minlength=out.size)
    return out.reshape(n_c, N_RUNGS, 6)


def _strata_matrix() -> np.ndarray:
    """(6 categories, 9 columns): the six swept strata, then three pre-1996 strata
    (rated, F1+, F2+) used only by the holdout."""
    m = np.zeros((6, 9), dtype=np.int64)
    for c in range(6):
        era, lv = divmod(c, 3)
        for s, (low, scope) in enumerate(STRATA):
            if lv >= low and (scope == 0 or era == 1):
                m[c, s] = 1
        for low in range(3):
            if lv >= low and era == 0:
                m[c, 6 + low] = 1
    return m


_SM = _strata_matrix()


def _to_strata(per_cat: np.ndarray) -> np.ndarray:
    """(n, R, 6) non-cumulative per category -> (n, R, 9) cumulative per stratum."""
    cum = np.cumsum(per_cat, axis=1)
    n = cum.shape[0]
    return (cum.reshape(n * N_RUNGS, 6) @ _SM.astype(cum.dtype)).reshape(n, N_RUNGS, 9)


def _era_cols_to_strata(per_col: np.ndarray) -> np.ndarray:
    """(n, R, 6) non-cumulative per (era, lowest rating) -> (n, R, 9) cumulative strata.

    A storm block lies inside one convective day, so it belongs to one era, and the
    whole-record count is the sum of the two eras' counts.
    """
    cum = np.cumsum(per_col, axis=1)
    pre, mod = cum[:, :, 0:3], cum[:, :, 3:6]
    return np.concatenate([pre + mod, mod, pre], axis=2)


@dataclass
class _Storms:
    """Storm blocks of more than one track.

    Their anchors sit on lattice points -- in the null by construction, in the observed
    data after a shift of at most GRID/sqrt(2) -- so each block's union footprint (for
    each era and lowest rating, the first rung ANY qualifying member reaches at each
    lattice offset) is computed once. A relocation then stamps footprints: a storm counts
    once per window however many of its tornadoes the window holds.
    """

    blocks: np.ndarray  # block ids
    first: np.ndarray  # one member per block, to recover the block anchor
    start: np.ndarray  # entries per block
    size: np.ndarray
    offx: np.ndarray  # lattice offset of each entry from the anchor's cell
    offy: np.ndarray
    rk: np.ndarray  # rung * 6 + (era * 3 + lowest rating)
    dlo_x: np.ndarray  # per block, the offset box
    dhi_x: np.ndarray
    dlo_y: np.ndarray
    dhi_y: np.ndarray
    mem: np.ndarray  # member tracks grouped by block, in `blocks` order
    mem_start: np.ndarray
    mem_size: np.ndarray
    kern: _Kernels  # pairs (column, generator density), per rung first reached
    eoff: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def need(self) -> int:
        """Lookup padding the footprints need."""
        if not self.blocks.size:
            return 1
        return (
            int(
                max(
                    np.abs(self.dlo_x).max(),
                    np.abs(self.dhi_x).max(),
                    np.abs(self.dlo_y).max(),
                    np.abs(self.dhi_y).max(),
                )
            )
            + 2
        )

    def bind(self, nxp: int) -> None:
        self.eoff = self.offy.astype(np.int64) * nxp + self.offx.astype(np.int64)


def _build_storms(tr: _Tracks, g: float) -> _Storms:
    r2 = np.array(LADDER_KM) ** 2
    blocks = np.nonzero(tr.block_size > 1)[0] if tr.n else np.zeros(0, dtype=np.int64)
    order = np.argsort(tr.block, kind="stable")
    bstart = np.searchsorted(tr.block[order], blocks)
    qx_all = tr.ox + tr.sx
    qy_all = tr.oy + tr.sy
    offx: list[np.ndarray] = []
    offy: list[np.ndarray] = []
    rks: list[np.ndarray] = []
    sizes = np.zeros(blocks.size, dtype=np.int64)
    box = np.zeros((blocks.size, 4), dtype=np.int64)
    k_pid: list[np.ndarray] = []
    k_rung: list[np.ndarray] = []
    k_ox: list[np.ndarray] = []
    k_oy: list[np.ndarray] = []
    k_w: list[np.ndarray] = []
    pair_index: dict[tuple[int, int], int] = {}
    mem_all = []
    for bi, b in enumerate(blocks):
        mem = order[bstart[bi] : bstart[bi] + tr.block_size[b]]
        mem_all.append(mem)
        era = int(tr.block_era[b])
        census = int(tr.block_census[b])
        qx, qy = qx_all[mem], qy_all[mem]
        ux, uy, il = tr.ux[mem], tr.uy[mem], tr.inv_l2[mem]
        d0x = math.ceil((float(np.minimum(qx, qx + ux).min()) - R_MAX_KM) / g)
        d1x = math.floor((float(np.maximum(qx, qx + ux).max()) + R_MAX_KM) / g)
        d0y = math.ceil((float(np.minimum(qy, qy + uy).min()) - R_MAX_KM) / g)
        d1y = math.floor((float(np.maximum(qy, qy + uy).max()) + R_MAX_KM) / g)
        box[bi] = (d0x, d1x, d0y, d1y)
        gx, gy = np.meshgrid(np.arange(d0x, d1x + 1), np.arange(d0y, d1y + 1))
        fx, fy = gx.ravel(), gy.ravel()
        d2 = _seg_d2(
            (fx * g)[None, :],
            (fy * g)[None, :],
            qx[:, None],
            qy[:, None],
            ux[:, None],
            uy[:, None],
            il[:, None],
        )
        rung = np.searchsorted(r2, d2.ravel(), side="left").reshape(d2.shape)
        lv = tr.level[mem]
        share = tr.block_levels[b] / float(tr.block_size[b])
        n_b = 0
        for low in range(3):
            m = lv >= low
            if not m.any():
                continue
            rmin = rung[m].min(axis=0)
            ok = np.nonzero(rmin < N_RUNGS)[0]
            if not ok.size:
                continue
            col = era * 3 + low
            offx.append(fx[ok])
            offy.append(fy[ok])
            rks.append(rmin[ok] * 6 + col)
            n_b += ok.size
            for lvl in range(3):
                if share[lvl] <= 0:
                    continue
                pid = pair_index.setdefault((col, census * 3 + lvl), len(pair_index))
                k_pid.append(np.full(ok.size, pid, dtype=np.int64))
                k_rung.append(rmin[ok])
                k_ox.append(fx[ok])
                k_oy.append(fy[ok])
                k_w.append(np.full(ok.size, share[lvl]))
        sizes[bi] = n_b
    cat = np.concatenate
    ox_e = cat(offx) if offx else np.zeros(0, dtype=np.int64)
    oy_e = cat(offy) if offy else np.zeros(0, dtype=np.int64)
    pairs = sorted(pair_index, key=pair_index.get)
    if k_pid:
        pid, rg, kx_, ky_, w = cat(k_pid), cat(k_rung), cat(k_ox), cat(k_oy), cat(k_w)
        kx = int(np.abs(kx_).max())
        ky = int(np.abs(ky_).max())
        wy, wx = 2 * ky + 1, 2 * kx + 1
        key = ((pid * N_RUNGS + rg) * wy + (ky_ + ky)) * wx + (kx_ + kx)
        k = np.bincount(key, weights=w, minlength=len(pairs) * N_RUNGS * wy * wx)
        kern = _Kernels(ky=ky, kx=kx, pairs=pairs, k=k.reshape(len(pairs), N_RUNGS, wy, wx))
    else:
        kern = _Kernels(ky=0, kx=0, pairs=[], k=np.zeros((0, N_RUNGS, 1, 1)))
    mem = cat(mem_all) if mem_all else np.zeros(0, dtype=np.int64)
    mem_size = tr.block_size[blocks] if blocks.size else np.zeros(0, dtype=np.int64)
    return _Storms(
        blocks=blocks,
        first=order[bstart] if blocks.size else np.zeros(0, dtype=np.int64),
        start=np.cumsum(sizes) - sizes,
        size=sizes,
        offx=ox_e.astype(np.int32),
        offy=oy_e.astype(np.int32),
        rk=(cat(rks) if rks else np.zeros(0, dtype=np.int64)).astype(np.int64),
        dlo_x=box[:, 0],
        dhi_x=box[:, 1],
        dlo_y=box[:, 2],
        dhi_y=box[:, 3],
        mem=mem,
        mem_start=np.cumsum(mem_size) - mem_size,
        mem_size=mem_size,
        kern=kern,
    )


def _ragged(starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Concatenated ranges [start, start + size) as one index array."""
    total = int(sizes.sum())
    ends = np.cumsum(sizes)
    return np.arange(total) + np.repeat(starts - (ends - sizes), sizes)


def _count_multi(
    frame: _Frame, st: _Storms, el: _Elements, tr: _Tracks, ax: np.ndarray, ay: np.ndarray
) -> np.ndarray:
    """Distinct multi-track storms per (centre, rung, era column), non-cumulative."""
    n_lat = frame.n_lattice
    n_c = n_lat + frame.n_extra
    out = np.zeros(n_c * N_RUNGS * 6, dtype=np.int64)
    if not st.blocks.size:
        return out.reshape(n_c, N_RUNGS, 6)
    g = frame.g
    bx = ax[st.first] - tr.ox[st.first]
    by = ay[st.first] - tr.oy[st.first]
    ci = np.rint((bx - frame.x0) / g).astype(np.int64)
    cj = np.rint((by - frame.y0) / g).astype(np.int64)
    ai_lo, ai_hi = int(frame.aoi_i.min()), int(frame.aoi_i.max())
    aj_lo, aj_hi = int(frame.aoi_j.min()), int(frame.aoi_j.max())
    rel = (
        (ci + st.dhi_x >= ai_lo)
        & (ci + st.dlo_x <= ai_hi)
        & (cj + st.dhi_y >= aj_lo)
        & (cj + st.dlo_y <= aj_hi)
    )
    rb = np.nonzero(rel)[0]
    if not rb.size:
        return out.reshape(n_c, N_RUNGS, 6)
    e = _ragged(st.start[rb], st.size[rb])
    b = np.repeat(rb, st.size[rb])
    base = (cj + el.pad) * el.nxp + (ci + el.pad)
    centre = el.lookup[base[b] + st.eoff[e]]
    ok = centre >= 0
    out += np.bincount(
        centre[ok].astype(np.int64) * (N_RUNGS * 6) + st.rk[e[ok]], minlength=out.size
    )
    if frame.n_extra:
        m_idx = _ragged(st.mem_start[rb], st.mem_size[rb])
        mem = st.mem[m_idx]
        mb = np.repeat(np.arange(rb.size), st.mem_size[rb])
        qx = frame.x0 + ci[rb][mb] * g + tr.ox[mem] + tr.sx[mem]
        qy = frame.y0 + cj[rb][mb] * g + tr.oy[mem] + tr.sy[mem]
        d2 = _seg_d2(
            frame.extra_x[None, :] - qx[:, None],
            frame.extra_y[None, :] - qy[:, None],
            0.0,
            0.0,
            tr.ux[mem, None],
            tr.uy[mem, None],
            tr.inv_l2[mem, None],
        )
        rung = np.searchsorted(np.array(LADDER_KM) ** 2, d2.ravel(), side="left").reshape(d2.shape)
        seg = np.cumsum(st.mem_size[rb]) - st.mem_size[rb]
        era = tr.block_era[st.blocks[rb]]
        lv = tr.level[mem]
        for low in range(3):
            r_l = np.where((lv >= low)[:, None], rung, N_RUNGS)
            rmin = np.minimum.reduceat(r_l, seg, axis=0)
            bb, xx = np.nonzero(rmin < N_RUNGS)
            key = ((n_lat + xx) * N_RUNGS + rmin[bb, xx]) * 6 + era[bb] * 3 + low
            out += np.bincount(key, minlength=out.size)
    return out.reshape(n_c, N_RUNGS, 6)


def _snap(tr: _Tracks, st: _Storms, frame: _Frame, ax: np.ndarray, ay: np.ndarray):
    """Move every multi-track storm so its anchor sits on the nearest lattice point
    (at most GRID/sqrt(2) away); single tracks keep their exact position."""
    ax, ay = ax.copy(), ay.copy()
    if not st.blocks.size:
        return ax, ay
    g = frame.g
    bx = ax[st.first] - tr.ox[st.first]
    by = ay[st.first] - tr.oy[st.first]
    dx = np.zeros(tr.n_blocks)
    dy = np.zeros(tr.n_blocks)
    dx[st.blocks] = frame.x0 + np.rint((bx - frame.x0) / g) * g - bx
    dy[st.blocks] = frame.y0 + np.rint((by - frame.y0) / g) * g - by
    return ax + dx[tr.block], ay + dy[tr.block]


# ------------------------------------------------------------------- the null


@dataclass
class _Gen:
    """Where the null puts block anchors: a cumulative distribution over study-region
    cells per generator density, each block's group (the density set it draws from),
    and each block's mix of member ratings."""

    cum: list[np.ndarray]
    cell_x: np.ndarray
    cell_y: np.ndarray
    block_group: np.ndarray
    cum_pi: np.ndarray  # (n_blocks, 3) cumulative rating shares


def _make_gen(frame: _Frame, dens: np.ndarray, tr: _Tracks, group: np.ndarray) -> _Gen:
    """`dens` holds three densities (one per rating level) for each group, and `group`
    names each block's: its era for the background model, whose densities are per era,
    and its census for the population model. Drawing the background per era keeps its
    relocations the same random draws they were before the population term had a census
    per decade, so the background model's p-values did not move by a digit."""
    jj, ii = np.nonzero(frame.w_mask)
    cum = []
    for d in range(dens.shape[0]):
        c = np.cumsum(dens[d][jj, ii])
        cum.append(c / c[-1] if c.size and c[-1] > 0 else np.linspace(0, 1, max(c.size, 1)))
    size = tr.block_levels.sum(axis=1, keepdims=True).astype(np.float64)
    return _Gen(
        cum=cum,
        cell_x=frame.x0 + ii * frame.g,
        cell_y=frame.y0 + jj * frame.g,
        block_group=group,
        cum_pi=np.cumsum(tr.block_levels / np.maximum(size, 1.0), axis=1),
    )


def _relocate(
    rng: np.random.Generator, gen: _Gen, tr: _Tracks, g: float
) -> tuple[np.ndarray, np.ndarray]:
    """One draw of the null: every storm block translated rigidly to an anchor drawn
    from its generator density. Length, orientation, rating, year and the block's
    internal layout are untouched by construction."""
    nb = tr.n_blocks
    u = rng.random(nb)
    lv = (u[:, None] >= gen.cum_pi[:, :2]).sum(axis=1)
    d = gen.block_group * 3 + lv
    bx = np.empty(nb)
    by = np.empty(nb)
    for k in range(len(gen.cum)):
        m = np.nonzero(d == k)[0]
        if not m.size:
            continue
        idx = np.searchsorted(gen.cum[k], rng.random(m.size), side="right")
        idx = np.minimum(idx, gen.cell_x.size - 1)
        bx[m] = gen.cell_x[idx]
        by[m] = gen.cell_y[idx]
    # Single tracks land anywhere in the cell; multi-track storms on its centre, which
    # is what lets their union footprints be computed once (see _Storms).
    jit = (tr.block_size == 1).astype(np.float64) * g
    bx += (rng.random(nb) - 0.5) * jit
    by += (rng.random(nb) - 0.5) * jit
    return bx[tr.block] + tr.ox, by[tr.block] + tr.oy


@dataclass
class _Fit:
    h: float
    dens: dict[str, np.ndarray]
    beta: list[float] | None
    expect: dict[str, np.ndarray]  # model -> (n, R, 9)
    gen: dict[str, _Gen]


def _fit(
    prob: _Problem,
    ax: np.ndarray,
    ay: np.ndarray,
    h: float,
    models: tuple[str, ...] = MODELS,
) -> _Fit:
    """Backgrounds, population coefficients and expected counts for anchors (ax, ay).

    One kernel intensity per category (era x rating level), at bandwidth h, edge-
    corrected. The population model multiplies each by exp(beta z~), where z~ is log
    population density minus its own regional average at the same bandwidth, so the
    population term can only explain town-scale variation the background cannot hold.
    z~ is per census and a track takes its own census's, so a 1955 tornado is set
    against 1950's people; beta stays one number per era and rating.
    """
    frame, tr, z = prob.frame, prob.tr, prob.z
    smooth = _Smoother((frame.ny, frame.nx), h / frame.g)
    wm = frame.w_mask.astype(np.float64)
    edge = smooth(wm)
    cat = tr.category
    lam = np.zeros((6, frame.ny, frame.nx))
    for c in range(6):
        m = cat == c
        if m.any():
            lam[c] = _intensity(frame, smooth, _grid_counts(frame, ax[m], ay[m]), edge)
    pooled = [lam[e * 3 : e * 3 + 3].sum(axis=0) for e in range(2)]
    dens_bg = np.zeros_like(lam)
    for c in range(6):
        base = lam[c] if lam[c].sum() > 0 else pooled[c // 3]
        if base.sum() <= 0:
            base = wm
        dens_bg[c] = base / base.sum()
    # The generator draws the background per era and the population model per census;
    # the expected-count kernels are keyed by census, so the background's era densities
    # are repeated across each era's censuses for them.
    dens = {"bg": dens_bg}
    groups = {"bg": tr.block_era}
    by_census = {
        "bg": dens_bg[np.repeat(CENSUS_ERA, 3) * 3 + np.tile(np.arange(3), CENSUS_ERA.size)]
    }
    beta = None
    if "pop" in models and z is not None:
        zt = np.stack(
            [
                np.where(frame.w_mask, zk - smooth(zk * wm) / np.maximum(edge, 1e-12), 0.0)
                for zk in z
            ]
        )
        ci, cj = frame.cell_of(ax, ay)
        ci = np.clip(ci, 0, frame.nx - 1)
        cj = np.clip(cj, 0, frame.ny - 1)
        jj, ii = np.nonzero(frame.w_mask)
        zt_cells = zt[:, jj, ii]
        beta = []
        dens_pop = np.zeros((N_DENS, frame.ny, frame.nx))
        for c in range(6):
            era, lv = divmod(c, 3)
            m = cat == c
            base, b = dens_bg[c], 0.0
            if m.any():
                k_i = tr.census[m]
                zi = zt[k_i, cj[m], ci[m]]
                n_per = np.bincount(k_i, minlength=len(CENSUS_YEARS))
                # The background of this model is the smooth part of lam / exp(b z), so
                # it is re-estimated from tracks weighted by exp(-b z_i), alternating with
                # b. Estimated once from all tracks instead, it absorbs the towns' excess
                # smeared over the bandwidth and over-expects their rural surroundings:
                # measured on fields that really follow population, that put the deficit
                # test at 7.0 percent [5.1, 9.6] against a nominal 5.
                for _ in range(POP_ITER):
                    b = _fit_beta(base[jj, ii], zt_cells, zi, n_per)
                    g = _grid_counts(frame, ax[m], ay[m], np.exp(np.clip(-b * zi, -50, 50)))
                    adj = _intensity(frame, smooth, g, edge)
                    if adj.sum() <= 0:
                        break
                    base = adj / adj.sum()
            beta.append(b)
            for k in np.nonzero(CENSUS_ERA == era)[0]:
                p = base * np.exp(np.clip(b * zt[k], -50, 50)) * wm
                dens_pop[k * 3 + lv] = p / p.sum()
        dens["pop"] = dens_pop
        groups["pop"] = tr.block_census
        by_census["pop"] = dens_pop
    expect = {
        m: _to_strata(_expected(frame, prob.conv, by_census[m]))
        + _era_cols_to_strata(_expected(frame, prob.storms_conv, by_census[m]))
        for m in dens
    }
    gen = {m: _make_gen(frame, d, tr, groups[m]) for m, d in dens.items()}
    return _Fit(h=h, dens=dens, beta=beta, expect=expect, gen=gen)


# ------------------------------------------------------------------- the statistic


def _xlogx_table(n: int) -> np.ndarray:
    c = np.arange(n + 1, dtype=np.float64)
    return np.where(c > 0, c * np.log(np.where(c > 0, c, 1.0)), 0.0)


class _Scorer:
    """Poisson log likelihood ratio of every window against fixed expectations.

    With the expectation known, LLR = c log(c / mu) - (c - mu), counted as an excess
    where c > mu and as a deficit where c < mu, and only where mu >= MIN_EXPECTED and the
    rung is one the background is wide enough to judge (`rungs`, from _rung_mask). The
    same mask is applied to the observed field and to every relocation, so the maximum is
    taken over the same set of windows in both and the Monte Carlo p stays exact.
    """

    def __init__(self, expect: np.ndarray, rungs: np.ndarray | None = None):
        e = expect[:, :, :6]
        self.e = e
        self.loge = np.log(np.maximum(e, 1e-300))
        self.rungs = np.ones(N_RUNGS, dtype=bool) if rungs is None else np.asarray(rungs, bool)
        self.elig = (e >= MIN_EXPECTED) & self.rungs[None, :, None]
        self.tab = _xlogx_table(4096)

    def llr(self, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = counts[:, :, :6]
        ci = np.minimum(c, self.tab.size - 1).astype(np.int64)
        t = self.tab[ci] - c * self.loge - c + self.e
        high = np.where(self.elig & (c > self.e), t, 0.0)
        low = np.where(self.elig & (c < self.e), t, 0.0)
        return high, low


# ------------------------------------------------------------------- the engine


@dataclass
class _Problem:
    """Everything that depends on the selection and the track shapes, not on where the
    tracks happen to be: built once per run and reused by every calibration draw."""

    frame: _Frame
    tr: _Tracks  # every track
    s_idx: np.ndarray  # tracks that are storms of their own
    tr_s: _Tracks  # those tracks, each its own block
    el: _Elements  # counting boxes for tr_s, and the padded lookup
    conv: _Conv  # expected-count kernels for tr_s, per category
    kern: _Kernels
    storms: _Storms  # the multi-track storms
    storms_conv: _Conv
    z: np.ndarray | None  # (census, ny, nx) log population density, see _population
    places: dict[str, Any]
    tracts: dict[str, Any]
    cx: np.ndarray  # every centre, lattice then county centroids, km
    cy: np.ndarray

    @property
    def named(self) -> np.ndarray:
        """Centres a person can name: sel.center, then each county centroid."""
        f = self.frame
        head = [] if f.center_index is None else [f.center_index]
        return np.array(head + list(range(f.n_lattice, f.n_lattice + f.n_extra)), dtype=np.int64)


def _load_places(con: duckdb.DuckDBPyConnection, frame: _Frame) -> dict[str, Any]:
    la, lb, lo_a, lo_b = frame.bbox_latlon()
    try:
        rows = con.execute(
            "SELECT name, state, lat, lon FROM places "
            "WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
            [la, lb, lo_a, lo_b],
        ).fetchall()
    except duckdb.Error:
        rows = []
    names = []
    for name, state, _, _ in rows:
        short = str(name)
        for suffix in (" city", " town", " CDP", " village", " municipality"):
            if short.endswith(suffix):
                short = short[: -len(suffix)]
                break
        names.append(f"{short}, {state}")
    lat = np.array([float(r[2]) for r in rows], dtype=np.float64)
    lon = np.array([float(r[3]) for r in rows], dtype=np.float64)
    x, y = frame.project(lat, lon)
    return {"name": names, "x": x, "y": y}


def _build_problem(
    con: duckdb.DuckDBPyConnection, sel: Any, *, margin_km: float = MARGIN_KM
) -> _Problem | None:
    frame = _build_frame(con, sel, margin_km=margin_km)
    if frame is None:
        return None
    tr = _load_tracks(con, frame)
    z, tracts = _population(con, frame)
    return _problem_from(frame, tr, z, _load_places(con, frame), tracts)


def _subset(tr: _Tracks, idx: np.ndarray) -> _Tracks:
    """The tracks at idx, each made a storm of its own."""
    out = _Tracks(
        track_id=[tr.track_id[i] for i in idx],
        om=[tr.om[i] for i in idx],
        date=[tr.date[i] for i in idx],
        **{key: getattr(tr, key)[idx] for key in _ARRAYS},
        block=np.zeros(idx.size, dtype=np.int64),
        n_blocks=0,
        ox=np.zeros(idx.size),
        oy=np.zeros(idx.size),
        block_era=np.zeros(0, dtype=np.int64),
        block_levels=np.zeros((0, 3), dtype=np.int64),
    )
    _set_blocks(out, np.arange(idx.size, dtype=np.int64))
    return out


def _box_need(tr: _Tracks, g: float) -> int:
    if not tr.n:
        return 1
    w = np.abs(tr.ux) + 2.0 * R_MAX_KM
    h = np.abs(tr.uy) + 2.0 * R_MAX_KM
    return int(max(np.floor(w / g).max(), np.floor(h / g).max())) + 3


def _problem_from(
    frame: _Frame,
    tr: _Tracks,
    z: np.ndarray | None,
    places: dict[str, Any],
    tracts: dict[str, Any],
) -> _Problem:
    s_idx = np.nonzero(tr.block_size[tr.block] == 1)[0] if tr.n else np.zeros(0, dtype=np.int64)
    tr_s = _subset(tr, s_idx)
    storms = _build_storms(tr, frame.g)
    el = _elements(tr_s, frame, pad=max(storms.need, _box_need(tr_s, frame.g)))
    storms.bind(el.nxp)
    kern = _build_kernels(tr_s, frame.g)
    cx = np.concatenate([frame.x0 + frame.aoi_i * frame.g, frame.extra_x])
    cy = np.concatenate([frame.y0 + frame.aoi_j * frame.g, frame.extra_y])
    return _Problem(
        frame=frame,
        tr=tr,
        s_idx=s_idx,
        tr_s=tr_s,
        el=el,
        conv=_prepare_conv(frame, kern),
        kern=kern,
        storms=storms,
        storms_conv=_prepare_conv(frame, storms.kern),
        z=z,
        places=places,
        tracts=tracts,
        cx=cx,
        cy=cy,
    )


def _count(prob: _Problem, ax: np.ndarray, ay: np.ndarray) -> np.ndarray:
    """Distinct storms per (centre, rung, stratum), cumulative: the test's count.

    A single-track storm is its track, at its exact position; a multi-track storm is
    counted once per window, from its precomputed union footprint.
    """
    s = prob.s_idx
    single = _to_strata(_count_tracks(prob.frame, prob.tr_s, prob.el, ax[s], ay[s]))
    multi = _era_cols_to_strata(_count_multi(prob.frame, prob.storms, prob.el, prob.tr, ax, ay))
    return single + multi


@dataclass
class _Result:
    fit: _Fit
    counts: np.ndarray  # observed, (n_centres, R, 9) cumulative per stratum
    llr: dict[str, tuple[np.ndarray, np.ndarray]]  # model -> (high, low), (n, R, 6)
    max_null: dict[str, np.ndarray]  # model -> (n_sim, 2): max excess, max deficit
    local_null: dict[str, np.ndarray]  # model -> (n_sim, n_named, 2)
    hold: list[dict[str, Any]]
    n_sim: int
    # Exact per-track counts at the observed positions, (n, R, 9) cumulative. The
    # test counts storms; the 'tornado hit here N times' line counts tracks too.
    track_counts: np.ndarray | None = None
    # The same, but with multi-track storms where the test puts them (on the lattice,
    # at most GRID/sqrt(2) from where they were), so a title's days and tracks come
    # from one geometry and days can never exceed tracks.
    test_tracks: np.ndarray | None = None


def _holdout_windows(
    counts: np.ndarray, expect: np.ndarray, rungs: np.ndarray | None = None
) -> list[dict[str, Any]]:
    """Per rating level, the best excess window on 1950-1995 alone, chosen without
    seeing 1996 onward. Restricted to the rungs the sweep itself may test, so the
    holdout can never confirm a window at a scale the background cannot judge."""
    ok_rung = np.ones(N_RUNGS, dtype=bool) if rungs is None else np.asarray(rungs, bool)
    out = []
    for low in range(3):
        e = expect[:, :, 6 + low]
        c = counts[:, :, 6 + low]
        ok = (e >= MIN_EXPECTED) & (c > e) & ok_rung[None, :]
        if not ok.any():
            out.append({"level": low, "window": None})
            continue
        t = np.where(ok, c * np.log(np.where(c > 0, c, 1.0) / np.maximum(e, 1e-300)) - (c - e), 0.0)
        centre, rung = np.unravel_index(int(np.argmax(t)), t.shape)
        out.append(
            {
                "level": low,
                "window": (int(centre), int(rung)),
                "pre_observed": int(c[centre, rung]),
                "pre_expected": float(e[centre, rung]),
                "late_observed": int(counts[centre, rung, 3 + low]),
                "late_expected": float(expect[centre, rung, 3 + low]),
            }
        )
    return out


def _analyse(
    prob: _Problem,
    ax: np.ndarray,
    ay: np.ndarray,
    h: float,
    n_sim: int,
    seed: Any,
    *,
    models: tuple[str, ...] = MODELS,
    fit: _Fit | None = None,
) -> _Result:
    """Fit the backgrounds to anchors (ax, ay), score every window, and run the null."""
    frame, tr = prob.frame, prob.tr
    if fit is None:
        fit = _fit(prob, ax, ay, h, models)
    models = tuple(m for m in models if m in fit.expect)
    counts = _count(prob, ax, ay)
    rungs = _rung_mask(h)
    scorers = {m: _Scorer(fit.expect[m], rungs) for m in models}
    llr = {m: scorers[m].llr(counts) for m in models}
    named = prob.named
    hold = _holdout_windows(counts, fit.expect["bg"], rungs)
    max_null: dict[str, np.ndarray] = {}
    local_null: dict[str, np.ndarray] = {}
    for mi, m in enumerate(models):
        rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 101 + mi])
        mx = np.zeros((n_sim, 2))
        loc = np.zeros((n_sim, named.size, 2))
        late = np.zeros((n_sim, 3))
        for s in range(n_sim):
            rx, ry = _relocate(rng, fit.gen[m], tr, frame.g)
            cs = _count(prob, rx, ry)
            hi, lo = scorers[m].llr(cs)
            mx[s, 0] = hi.max(initial=0.0)
            mx[s, 1] = lo.max(initial=0.0)
            if named.size:
                loc[s, :, 0] = hi[named].reshape(named.size, -1).max(axis=1)
                loc[s, :, 1] = lo[named].reshape(named.size, -1).max(axis=1)
            if m == "bg":
                for k, hw in enumerate(hold):
                    if hw["window"] is not None:
                        c0, r0 = hw["window"]
                        late[s, k] = cs[c0, r0, 3 + hw["level"]]
        max_null[m] = mx
        local_null[m] = loc
        if m == "bg":
            for k, hw in enumerate(hold):
                if hw["window"] is not None:
                    hw["late_null"] = late[:, k]
    return _Result(
        fit=fit,
        counts=counts,
        llr=llr,
        max_null=max_null,
        local_null=local_null,
        hold=hold,
        n_sim=n_sim,
    )


def _mc_p(obs: float, null: np.ndarray) -> float:
    """(1 + #{null >= obs}) / (n + 1); ties count against the observation."""
    return (1.0 + float((null >= obs - 1e-9).sum())) / (null.size + 1.0)


def _pick_clusters(
    llr: np.ndarray, cx: np.ndarray, cy: np.ndarray, k: int = MAX_CLUSTERS
) -> list[tuple[int, int, int, float]]:
    """(centre, rung, stratum, llr) for the best window and the best ones that share no
    ground with any already taken (circles that do not overlap), in any stratum."""
    flat = llr.ravel()
    pos = np.nonzero(flat > 0)[0]
    if not pos.size:
        return []
    order = pos[np.argsort(-flat[pos], kind="stable")]
    taken: list[tuple[int, int, int, float]] = []
    for f in order:
        c, r, s = np.unravel_index(int(f), llr.shape)
        rad = LADDER_KM[r]
        if any(
            math.hypot(cx[c] - cx[t[0]], cy[c] - cy[t[0]]) < rad + LADDER_KM[t[1]] for t in taken
        ):
            continue
        taken.append((int(c), int(r), int(s), float(flat[f])))
        if len(taken) >= k:
            break
    return taken


# ------------------------------------------------------------------- words


def _compass(dx: float, dy: float) -> str:
    ang = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int((ang + 22.5) // 45) % 8]


def _place_label(prob: _Problem, x: float, y: float) -> str:
    """The nearest named place, or how far and which way from it."""
    pl = prob.places
    if pl["name"]:
        d = np.hypot(pl["x"] - x, pl["y"] - y)
        k = int(np.argmin(d))
        if d[k] <= 2.5:
            return str(pl["name"][k])
        return f"{d[k]:.0f} km {_compass(x - pl['x'][k], y - pl['y'][k])} of {pl['name'][k]}"
    f = prob.frame
    if f.county_fips:
        d = np.hypot(f.county_x - x, f.county_y - y)
        k = int(np.argmin(d))
        return f"{d[k]:.0f} km from the {f.county_label[f.county_fips[k]]} centroid"
    lat, lon = f.unproject(x, y)
    return f"{float(lat):.3f}, {float(lon):.3f}"


def _nearest_county(prob: _Problem, x: float, y: float) -> str | None:
    f = prob.frame
    if not f.county_fips:
        return None
    return f.county_fips[int(np.argmin(np.hypot(f.county_x - x, f.county_y - y)))]


def _rating_words(s: int) -> str:
    return ("rated", "F1/EF1+", "F2/EF2+")[STRATA[s][0]]


def _span(s: int, years: tuple[int, int]) -> tuple[int, int]:
    return years if STRATA[s][1] == 0 else (max(MODERN_START, years[0]), years[1])


def _km(r: float) -> str:
    return f"{r:.0f}" if r >= 10 else f"{r:.1f}".rstrip("0").rstrip(".")


def _pct(values: np.ndarray, v: float) -> float:
    """Mid-rank percentile of v among values (ties count half)."""
    if not values.size:
        return 50.0
    return 100.0 * (float((values < v).sum()) + 0.5 * float((values == v).sum())) / values.size


def _window_tracks(prob: _Problem, x: float, y: float, r: float, s: int):
    """Observed tracks of stratum s within r of (x, y), nearest first, with distances."""
    tr = prob.tr
    d2 = _seg_d2(x - (tr.ax + tr.sx), y - (tr.ay + tr.sy), 0.0, 0.0, tr.ux, tr.uy, tr.inv_l2)
    low, era = STRATA[s]
    m = (d2 <= r * r) & (tr.level >= low) & ((era == 0) | (tr.modern == 1))
    idx = np.nonzero(m)[0]
    d = np.sqrt(d2[idx])
    order = np.argsort(d, kind="stable")
    return idx[order], d[order]


def _people_within(prob: _Problem, x: float, y: float, r: float) -> int | None:
    t = prob.tracts
    if not t["pop"].size:
        return None
    return int(t["pop"][np.hypot(t["x"] - x, t["y"] - y) <= r].sum())


def _people_by_census(prob: _Problem, x: float, y: float, r: float) -> dict[str, int] | None:
    """People within r at each census, as the population model saw them."""
    maps = prob.tracts.get("by_census")
    if not maps:
        return None
    out = {}
    for year, (px, py, pop) in zip(CENSUS_YEARS, maps, strict=True):
        near = np.hypot(px - x, py - y) <= r
        out[str(year)] = int(round(float(pop[near].sum())))
    return out


def _track_rows_json(prob: _Problem, idx: np.ndarray, dist: np.ndarray) -> list[dict[str, Any]]:
    tr = prob.tr
    out = []
    for k, d in zip(idx[:ID_SAMPLE], dist[:ID_SAMPLE], strict=True):
        out.append(
            {
                "date": tr.date[k].isoformat(),
                "om": tr.om[k],
                "rating": int(tr.mag[k]),
                "scale": "EF" if tr.date[k] >= EF_START else "F",
                "distance_km": _num(d, 1),
                "length_mi": _num(tr.len_mi[k], 1),
                "has_end_point": bool(tr.has_end[k]),
                "track_id": tr.track_id[k],
            }
        )
    return out


# ------------------------------------------------------------------- the family


@dataclass
class _Row:
    """One tested window, before the family's q is known."""

    kind: str  # 'cluster' | 'local'
    model: str
    high: bool
    rank: int
    centre: int
    rung: int
    stratum: int
    llr: float
    p: float
    ev: dict[str, Any] = field(default_factory=dict)


def _cross_p(res: _Result, other: str, high: bool, c: int, r: int, s: int) -> float | None:
    if other not in res.llr:
        return None
    v = float(res.llr[other][0 if high else 1][c, r, s])
    return 1.0 if v <= 0 else _mc_p(v, res.max_null[other][:, 0 if high else 1])


def _window_evidence(
    prob: _Problem,
    res: _Result,
    sens: dict[str, _Fit],
    years: tuple[int, int],
    c: int,
    r: int,
    s: int,
) -> dict[str, Any]:
    x, y = float(prob.cx[c]), float(prob.cy[c])
    lat, lon = prob.frame.unproject(x, y)
    rad = LADDER_KM[r]
    idx, dist = _window_tracks(prob, x, y, rad, s)
    tr = prob.tr
    obs = int(res.counts[c, r, s])
    ev: dict[str, Any] = {
        "centre_lat": _num(float(lat), 4),
        "centre_lon": _num(float(lon), 4),
        "centre_label": _place_label(prob, x, y),
        "nearest_county_fips": _nearest_county(prob, x, y),
        "radius_km": _num(rad, 2),
        "stratum": f"{_rating_words(s)} tornadoes",
        "min_rating": int(STRATA[s][0]),
        "years": list(_span(s, years)),
        "unit": "storm days: distinct storm blocks with a qualifying track in reach",
        "observed": obs,
        "tracks_within": int(res.test_tracks[c, r, s])
        if res.test_tracks is not None
        else int(idx.size),
        "tracks_within_exact": int(idx.size),
        "storm_days_within_exact": int(np.unique(tr.day[idx]).size),
        "people_within": _people_within(prob, x, y, rad),
        "people_within_by_census": _people_by_census(prob, x, y, rad),
        "tracks": _track_rows_json(prob, idx, dist),
        "n_tracks_listed": int(min(idx.size, ID_SAMPLE)),
    }
    for m in MODELS:
        key = "background" if m == "bg" else "population"
        if m in res.fit.expect:
            e = float(res.fit.expect[m][c, r, s])
            ev[f"expected_{key}"] = _num(e, 2)
            ev[f"ratio_{key}"] = _num(obs / e if e > 0 else None, 3)
        for f, fit in sens.items():
            if m in fit.expect:
                ev[f"expected_{key}_{f}_bandwidth"] = _num(float(fit.expect[m][c, r, s]), 2)
    lat_n = prob.frame.n_lattice
    ev["percentile_in_area"] = _num(_pct(res.counts[:lat_n, r, s], obs), 1)
    if res.track_counts is not None:
        ev["track_percentile_in_area"] = _num(
            _pct(res.track_counts[:lat_n, r, s], float(res.track_counts[c, r, s])), 1
        )
    if STRATA[s][1] == 0:
        ev["era_split"] = _era_split(prob, res, c, r, s, idx, obs, int(ev["tracks_within"]))
    return ev


def _era_split(
    prob: _Problem,
    res: _Result,
    c: int,
    r: int,
    s: int,
    idx: np.ndarray,
    obs: int,
    tracks: int,
) -> dict[str, Any]:
    """A whole-record window's count and expectation split at 1996, per model.

    Why this is on every whole-record finding. The two halves are not equally good
    evidence. SPC's pre-1996 location field is coarse -- every rated start point before
    1995 is on a 0.01 degree grid, a quarter of those before 1980 on a 0.1 degree one,
    and the old practice placed a report near the named place it was reported from --
    so a window whose excess is almost entirely pre-1996 is as likely to be a place that
    got *written down* often as one that got hit often. The null cannot see this: it
    preserves each track's year but draws its position from a background that assumes
    the same smooth field in both halves. Measured on the real Van Buren selection, the
    Sallisaw window's pre-1996 half runs at 6.3 times its expectation and its modern
    half at 2.2, while the Van Buren window's two halves run at 4.0 and 3.3 -- the same
    p-value, two different kinds of claim. The split is descriptive, never a test.
    """
    tr = prob.tr
    yrs = tr.year[idx]
    old, mod = idx[yrs < MODERN_START], idx[yrs >= MODERN_START]
    s_mod = s + 3
    obs_mod = int(res.counts[c, r, s_mod])
    t_mod = int(res.test_tracks[c, r, s_mod]) if res.test_tracks is not None else int(mod.size)
    split: dict[str, Any] = {
        "pre_1996": {
            "storm_days": obs - obs_mod,
            "tracks": tracks - t_mod,
            "storm_days_exact": int(np.unique(tr.day[old]).size),
            "tracks_exact": int(old.size),
        },
        "from_1996": {
            "storm_days": obs_mod,
            "tracks": t_mod,
            "storm_days_exact": int(np.unique(tr.day[mod]).size),
            "tracks_exact": int(mod.size),
        },
    }
    for m in MODELS:
        if m not in res.fit.expect:
            continue
        key = "background" if m == "bg" else "population"
        e_mod = float(res.fit.expect[m][c, r, s_mod])
        e_old = float(res.fit.expect[m][c, r, s]) - e_mod
        split["from_1996"][f"expected_{key}"] = _num(e_mod, 2)
        split["pre_1996"][f"expected_{key}"] = _num(e_old, 2)
        split["from_1996"][f"ratio_{key}"] = _num(obs_mod / e_mod if e_mod > 0 else None, 3)
        split["pre_1996"][f"ratio_{key}"] = _num((obs - obs_mod) / e_old if e_old > 0 else None, 3)
    return split


def _era_verdict(split: dict[str, Any], model: str, high: bool) -> str | None:
    """One sentence when a whole-record window's two halves disagree: which half carries
    the excess (or the hole), and what that means for believing it."""
    key = "background" if model == "bg" else "population"
    a = split["pre_1996"].get(f"ratio_{key}")
    b = split["from_1996"].get(f"ratio_{key}")
    if a is None or b is None:
        return None
    if high and a >= 2.0 * max(b, 1e-9) and a > 1.0:
        return (
            "Most of the excess is in the pre-1996 half of the record, where SPC's "
            "coordinates are coarsest (every rated start point before 1995 sits on a "
            "0.01 degree grid and older reports were placed near the place they were "
            f"reported from): {a:.1f} times expected before 1996 against {b:.1f} times "
            "from 1996. A place that was written down often and a place that was hit "
            "often look the same to this test, and the modern half is the better half "
            "to judge it on."
        )
    if high and b >= 2.0 * max(a, 1e-9) and b > 1.0:
        return (
            f"The excess is in the modern half: {b:.1f} times expected from 1996 "
            f"against {a:.1f} times before it. Survey effort in this region roughly "
            "doubled after 2011, and the null holds each track's year but not the "
            "chance that a tornado in a given year was surveyed at all."
        )
    return (
        f"The two halves of the record agree: {a:.1f} times expected before 1996 and "
        f"{b:.1f} times from 1996."
    )


def _local_stat(res: _Result, m: str, c: int) -> tuple[float, int, int, bool]:
    """(llr, rung, stratum, is_excess) of the strongest window at centre c, model m."""
    hi, lo = res.llr[m]
    a = np.stack([hi[c], lo[c]])  # (2, R, 6)
    k = int(np.argmax(a))
    d, r, s = np.unravel_index(k, a.shape)
    return float(a.ravel()[k]), int(r), int(s), d == 0


def _ordinal(v: float) -> str:
    n = int(round(v))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _pq(p: float, q: float | None) -> str:
    return f"p {_pv(p)}" + ("" if q is None else f", q {_pv(q)}")


def _title_cluster(row: _Row, ev: dict[str, Any], named: bool, q: float | None) -> str:
    key = "background" if row.model == "bg" else "population"
    e = ev.get(f"expected_{key}") or 0.0
    span = f"{ev['years'][0]}-{ev['years'][1]}"
    what = (
        f"{_rating_words(row.stratum)} tornadoes within {_km(ev['radius_km'])} km on "
        f"{ev['observed']} separate days in {span} ({ev['tracks_within']} tracks) against "
        f"{e:.1f} expected from {MODEL_WORDS[row.model]}"
    )
    where = str(ev["centre_label"])
    if named:
        at = "" if where[:1].isdigit() else "at "
        kind = "hotspot" if row.high else "hole"
        return f"Tornado {kind} {at}{where}: {what} ({_pq(row.p, q)})"
    return f"{where}: {what}; not distinguishable from it ({_pq(row.p, q)})"


def _short_label(label: str) -> str:
    """'Van Buren, AR (50 mi)' -> 'Van Buren, AR': the radius is the search area, not
    the point being counted around."""
    return re.sub(r"\s*\([^)]*\bmi\)\s*$", "", label).strip() or label


def _title_local(
    row: _Row, ev: dict[str, Any], label: str, named: bool, q: float | None, m_tests: int
) -> str:
    key = "background" if row.model == "bg" else "population"
    e = ev.get(f"expected_{key}") or 0.0
    span = f"{ev['years'][0]}-{ev['years'][1]}"
    pct = _ordinal(ev["percentile_in_area"])
    verdict = (
        f"{'more' if row.high else 'fewer'} than {MODEL_WORDS[row.model]} predicts "
        f"({_pq(row.p, q)})"
        if named
        else f"not significant once the run's {m_tests} tests are counted ({_pq(row.p, q)})"
    )
    return (
        f"{_short_label(label)}: {_rating_words(row.stratum)} tornadoes passed within "
        f"{_km(ev['radius_km'])} km on {ev['observed']} separate days in {span} "
        f"({ev['tracks_within']} tracks; {pct} percentile of the area), {e:.1f} days "
        f"expected from {MODEL_WORDS[row.model]}; {verdict}"
    )


def _count_table(prob: _Problem, res: _Result, c: int) -> dict[str, Any]:
    """Every rung and rating for both eras at centre c, in exact geometry: how many
    distinct tracks passed within each radius and on how many separate days, where the
    track count falls among the area's centres, and the days each model expects. The
    test's own day count (storms on the lattice) is carried beside the exact one."""
    lat = prob.frame.n_lattice
    tc = res.track_counts if res.track_counts is not None else res.counts
    x, y = float(prob.cx[c]), float(prob.cy[c])
    out: dict[str, Any] = {"radii_km": [_num(r, 2) for r in LADDER_KM]}
    for s in range(6):
        key = f"{_rating_words(s)} {'1996+' if STRATA[s][1] else 'all years'}"
        days = []
        for r in range(N_RUNGS):
            idx, _ = _window_tracks(prob, x, y, LADDER_KM[r], s)
            days.append(int(np.unique(prob.tr.day[idx]).size))
        row: dict[str, Any] = {
            "tracks": [int(tc[c, r, s]) for r in range(N_RUNGS)],
            "track_percentile": [
                _num(_pct(tc[:lat, r, s], float(tc[c, r, s])), 1) for r in range(N_RUNGS)
            ],
            "storm_days": days,
            "storm_days_tested": [int(res.counts[c, r, s]) for r in range(N_RUNGS)],
            "expected_background": [
                _num(float(res.fit.expect["bg"][c, r, s]), 2) for r in range(N_RUNGS)
            ],
        }
        if "pop" in res.fit.expect:
            row["expected_population"] = [
                _num(float(res.fit.expect["pop"][c, r, s]), 2) for r in range(N_RUNGS)
            ]
        out[key] = row
    return out


def _f1_line(table: dict[str, Any]) -> str:
    """The F1/EF1+ rows of a count table as one sentence."""
    radii = "/".join(_km(r) for r in LADDER_KM)
    a = table["F1/EF1+ all years"]
    b = table["F1/EF1+ 1996+"]

    def seq(v: list[Any], fmt: str = "{}") -> str:
        return "/".join(fmt.format(x) for x in v)

    return (
        f"F1/EF1+ tornadoes within {radii} km: {seq(a['tracks'])} tracks on "
        f"{seq(a['storm_days'])} separate days over the whole record (track percentiles "
        f"{seq(a['track_percentile'], '{:.0f}')}), {seq(b['tracks'])} tracks on "
        f"{seq(b['storm_days'])} days since 1996 (percentiles "
        f"{seq(b['track_percentile'], '{:.0f}')}); the regional background expects "
        f"{seq(a['expected_background'], '{:.1f}')} and "
        f"{seq(b['expected_background'], '{:.1f}')} days. "
        # The counts invite a before-and-after reading the test never makes: set the
        # whole record against the years since 1996 and the early decades look far
        # more violent. Part of that is how they were rated, not how they were.
        f"{RATING_CAVEAT}"
    )


def _holdout_for(res: _Result, prob: _Problem, row: _Row) -> dict[str, Any]:
    # Each skip has its own reason. The old single note claimed "whole-record excesses
    # only" for a population-model whole-record excess too, which is false and hides the
    # real gap: the first-half window and its relocated null are built against the
    # background model alone (see _analyse), so a finding that only the population model
    # calls significant -- the one a reader most wants split-sample evidence for -- gets
    # no holdout at all.
    if row.kind != "cluster":
        return {"status": "n/a", "note": "the holdout is run on sweep windows only"}
    if not row.high:
        return {"status": "n/a", "note": "the holdout is run on excesses only"}
    if STRATA[row.stratum][1]:
        return {
            "status": "n/a",
            "note": "this window is already the 1996-onward stratum; there is no later "
            "half to hold out",
        }
    if row.model != "bg":
        return {
            "status": "n/a",
            "note": "the first-half window and its null are built against the regional "
            "background only, so a population-model window is not held out; judge it on "
            "the era split instead",
        }
    hw = res.hold[STRATA[row.stratum][0]]
    if hw.get("window") is None or "late_null" not in hw:
        return {"status": "n/a", "note": "no 1950-1995 window expects two tracks"}
    c0, r0 = hw["window"]
    p = _mc_p(float(hw["late_observed"]), hw["late_null"])
    overlaps = (
        math.hypot(prob.cx[c0] - prob.cx[row.centre], prob.cy[c0] - prob.cy[row.centre])
        < LADDER_KM[r0] + LADDER_KM[row.rung]
    )
    ok = overlaps and p < HOLDOUT_P and hw["late_observed"] > hw["late_expected"]
    lat, lon = prob.frame.unproject(prob.cx[c0], prob.cy[c0])
    return {
        "status": "confirmed" if ok else "unconfirmed",
        "first_half_years": [int(prob.tr.year.min()), MODERN_START - 1],
        "second_half_years": [MODERN_START, int(prob.tr.year.max())],
        "first_half_window": {
            "centre_lat": _num(float(lat), 4),
            "centre_lon": _num(float(lon), 4),
            "centre_label": _place_label(prob, float(prob.cx[c0]), float(prob.cy[c0])),
            "radius_km": _num(LADDER_KM[r0], 2),
            "observed": int(hw["pre_observed"]),
            "expected": _num(hw["pre_expected"], 2),
        },
        "same_place_as_finding": bool(overlaps),
        "second_half_observed": int(hw["late_observed"]),
        "second_half_expected": _num(hw["late_expected"], 2),
        "p_value": _pv(p),
    }


def _secondary_evidence(
    prob: _Problem,
    res: _Result,
    years: tuple[int, int],
    m: str,
    d: int,
    c: int,
    r: int,
    s: int,
    v: float,
) -> dict[str, Any]:
    """A secondary window: the best one sharing no ground with any window already taken,
    with its own p against the same maximum distribution (conservative, as in SaTScan).
    Listed, never titled: it is not a separate test in the run's family."""
    x, y = float(prob.cx[c]), float(prob.cy[c])
    lat, lon = prob.frame.unproject(x, y)
    e = float(res.fit.expect[m][c, r, s])
    obs = int(res.counts[c, r, s])
    return {
        "centre_lat": _num(float(lat), 4),
        "centre_lon": _num(float(lon), 4),
        "centre_label": _place_label(prob, x, y),
        "radius_km": _num(LADDER_KM[r], 2),
        "stratum": f"{_rating_words(s)} tornadoes",
        "years": list(_span(s, years)),
        "observed": obs,
        "tracks_within": int(res.test_tracks[c, r, s] if res.test_tracks is not None else obs),
        "expected": _num(e, 2),
        "ratio": _num(obs / e if e > 0 else None, 3),
        "log_likelihood_ratio": _num(v, 3),
        "p_value": _pv(_mc_p(v, res.max_null[m][:, d])),
    }


# ------------------------------------------------------------------- run


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    n_sim: int = 999,
    seed: int = 0,
    bandwidth_km: float | None = None,
    margin_km: float = MARGIN_KM,
    population: bool = True,
) -> list[Finding]:
    """Tested windows (clusters, holes, and the user's own point) plus one descriptive
    count table per county centroid. See METHOD. Reads only; writes nothing."""
    if n_sim < 1:
        raise ValueError("n_sim must be at least 1: the p-value is the Monte Carlo")
    area = sel.area.label
    prob = _build_problem(con, sel, margin_km=margin_km)
    if prob is None or prob.tr.n < 10:
        return []
    tr, frame = prob.tr, prob.frame
    if bandwidth_km is None:
        h, cv = _choose_bandwidth(frame, tr)
    else:
        h, cv = float(bandwidth_km), []
    rungs = _rung_mask(h)
    models = MODELS if (population and prob.z is not None) else ("bg",)
    ax, ay = _snap(tr, prob.storms, frame, tr.ax, tr.ay)
    res = _analyse(prob, ax, ay, h, n_sim, [seed, 7], models=models)
    el_all = _elements(tr, frame)
    res.track_counts = _to_strata(_count_tracks(frame, tr, el_all, tr.ax, tr.ay))
    res.test_tracks = _to_strata(_count_tracks(frame, tr, el_all, ax, ay))
    sens = {name: _fit(prob, ax, ay, h * f, models) for name, f in (("half", 0.5), ("double", 2.0))}
    years = (int(tr.year.min()), int(tr.year.max()))
    rows: list[_Row] = []
    secondaries: dict[int, list[dict[str, Any]]] = {}
    for m in models:
        for d, high in ((0, True), (1, False)):
            picked = _pick_clusters(res.llr[m][d], prob.cx, prob.cy)
            if not picked:
                continue
            c, r, s, v = picked[0]
            rows.append(_Row("cluster", m, high, 0, c, r, s, v, _mc_p(v, res.max_null[m][:, d])))
            secondaries[len(rows) - 1] = [
                _secondary_evidence(prob, res, years, m, d, *w) for w in picked[1:]
            ]
    if frame.center_index is not None:
        for m in models:
            v, r, s, high = _local_stat(res, m, frame.center_index)
            p = _mc_p(v, res.local_null[m][:, 0, :].max(axis=1)) if v > 0 else 1.0
            rows.append(_Row("local", m, high, 0, frame.center_index, r, s, v, p))
    if not rows:
        return _descriptive(prob, res, area, years, [], {}, models)
    qs = adjust([r.p for r in rows], FDR)
    m_tests = len(rows)
    named = [q <= TITLE_Q for q in qs]
    p_cut = max((r.p for r, n in zip(rows, named, strict=True) if n), default=None)
    if p_cut is None:
        p_cut = TITLE_Q / (m_tests * by_constant(m_tests))
    # Two floors, as sweep and ocean publish them: every test at the Monte Carlo floor
    # together is the smallest q this family can reach, so it says whether any window
    # could be titled; one test alone at the floor says whether a lone real one could.
    p_floor = 1.0 / (n_sim + 1.0)
    floor_q = p_floor * best_case_floor_factor(m_tests, FDR)
    lone_q = p_floor * floor_factor(m_tests, FDR)
    run_ev = {
        "bandwidth_km": _num(h, 1),
        "bandwidth_cv": cv,
        "bandwidth_rule": "storm-blocked spatial cross-validation"
        if bandwidth_km is None
        else "given",
        "population_beta": None
        if res.fit.beta is None
        else {
            f"{LEVELS[c % 3]} {'1996+' if c >= 3 else 'pre-1996'}": _num(b, 3)
            for c, b in enumerate(res.fit.beta)
        },
        # Per census, how its map was built ("1990 tracts" for a census's own, else
        # the tracts it was carried from and what moved them), and the share of the
        # region's people scaled by their own county's count: 1 is the normal case,
        # below 1 some counties took their state's ratio, 0 means no county counts
        # were loaded and the tracts stood in unscaled.
        "population_census_method": None
        if res.fit.beta is None or "method" not in prob.tracts
        else dict(zip((str(y) for y in CENSUS_YEARS), prob.tracts["method"], strict=True)),
        "population_county_share": None
        if res.fit.beta is None or "own_share" not in prob.tracts
        else {
            str(y): _num(float(v), 3)
            for y, v in zip(CENSUS_YEARS, prob.tracts["own_share"], strict=True)
        },
        "n_sim": int(n_sim),
        "seed": int(seed),
        "grid_km": _num(frame.g, 3),
        "ladder_km": [_num(r, 2) for r in LADDER_KM],
        # The rungs this background is wide enough to judge (2 r <= h). When the
        # cross-validated bandwidth is small -- a region whose real structure is finer
        # than the top of the ladder -- the large windows are dropped rather than
        # tested against a background that cannot resolve the structure around them.
        "rungs_tested_km": [_num(r, 2) for r, ok in zip(LADDER_KM, rungs, strict=True) if ok],
        "rungs_dropped_km": [_num(r, 2) for r, ok in zip(LADDER_KM, rungs, strict=True) if not ok],
        "margin_km": _num(margin_km, 1),
        "n_tracks_region": int(tr.n),
        "n_storm_blocks_region": int(tr.n_blocks),
        "n_point_tracks_region": int((~tr.has_end).sum()),
        "n_tracks_end_inconsistent": int(tr.n_end_inconsistent),
        "n_centres": int(frame.n_lattice + frame.n_extra),
        "n_windows": int((frame.n_lattice + frame.n_extra) * N_RUNGS * 6),
        "era": list(years),
        "models": list(models),
        "fdr": FDR,
        "n_within_run": m_tests,
        "p_floor_q": _pv(floor_q),
        "lone_floor_q": _pv(lone_q),
        "p_floor_blocks_title": bool(floor_q > TITLE_Q),
    }
    findings: list[Finding] = []
    sig_windows: list[dict[str, Any]] = []
    for i, (row, q, nm) in enumerate(zip(rows, qs, named, strict=True)):
        ev = _window_evidence(prob, res, sens, years, row.centre, row.rung, row.stratum)
        other = "pop" if row.model == "bg" else "bg"
        p_other = _cross_p(res, other, row.high, row.centre, row.rung, row.stratum)
        if row.kind == "local":
            null = res.local_null[other][:, 0, :].max(axis=1) if other in res.local_null else None
            if null is not None:
                v_other, *_ = _local_stat(res, other, row.centre)
                p_other = _mc_p(v_other, null) if v_other > 0 else 1.0
        sig_other = None if p_other is None else bool(p_other <= p_cut)
        depends = None
        if sig_other is not None and nm != sig_other:
            depends = True
        elif sig_other is not None:
            depends = False
        hold = _holdout_for(res, prob, row)
        ev.update(
            {
                "kind": row.kind,
                "model": row.model,
                "model_description": MODEL_WORDS[row.model],
                "direction": "high" if row.high else "low",
                "rank": row.rank + 1,
                "log_likelihood_ratio": _num(row.llr, 3),
                "p_value": _pv(row.p),
                f"p_{'background' if other == 'bg' else 'population'}": _pv(p_other),
                "significant": bool(nm),
                "significant_other_model": sig_other,
                "depends_on_population": depends,
                "q_within_run": _pv(q),
                "names_cluster": bool(nm),
                "holdout_detail": hold,
                **run_ev,
            }
        )
        key = "background" if row.model == "bg" else "population"
        e = ev.get(f"expected_{key}") or 0.0
        if row.kind == "local":
            ev["counts_here"] = _count_table(prob, res, row.centre)
            title = _title_local(row, ev, area, nm, q, m_tests)
            subject = area
        else:
            ev["secondary_clusters"] = secondaries.get(i, [])
            title = _title_cluster(row, ev, nm, q)
            subject = f"{ev['centre_lat']:.3f},{ev['centre_lon']:.3f} r={_km(ev['radius_km'])}km"
            if nm:
                sig_windows.append(
                    {
                        "x": float(prob.cx[row.centre]),
                        "y": float(prob.cy[row.centre]),
                        "r": LADDER_KM[row.rung],
                        "title": title,
                        "high": row.high,
                        "model": row.model,
                    }
                )
        findings.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=subject,
                title=title,
                detail=_detail(row, ev, prob, res),
                effect_size=_num(ev["observed"] / e if e else None, 3),
                p_value=_pv(row.p),
                begin_date=dt.date(int(ev["years"][0]), 1, 1),
                end_date=dt.date(int(ev["years"][1]), 12, 31),
                holdout=str(hold.get("status", "n/a")),
                evidence=ev,
            )
        )
    return findings + _descriptive(prob, res, area, years, sig_windows, run_ev, models)


def _detail(row: _Row, ev: dict[str, Any], prob: _Problem, res: _Result) -> str:
    key = "background" if row.model == "bg" else "population"
    other_key = "population" if key == "background" else "background"
    parts = [
        f"{'Excess' if row.high else 'Deficit'} window "
        f"({'the strongest at the named point' if row.kind == 'local' else 'best in the sweep'}) "
        "at "
        f"{ev['centre_label']} ({ev['centre_lat']}, {ev['centre_lon']}), radius "
        f"{_km(ev['radius_km'])} km, {ev['stratum']} {ev['years'][0]}-{ev['years'][1]}: "
        f"{ev['observed']} separate storm days ({ev['tracks_within']} distinct tracks); "
        f"expected {ev.get(f'expected_{key}')} days from "
        f"{MODEL_WORDS[row.model]}, log likelihood ratio {ev['log_likelihood_ratio']}, p "
        f"{ev['p_value']} against the maximum over {ev['n_windows']:,} windows in "
        f"{ev['n_sim']} relocations of {ev['n_storm_blocks_region']:,} storm blocks.",
    ]
    if row.kind == "local":
        parts[0] = parts[0].replace(
            f"against the maximum over {ev['n_windows']:,} windows",
            f"against the maximum over the {N_RUNGS * 6} windows at this point",
        )
    # The test moves multi-track storms onto the lattice (at most GRID/sqrt(2)), so its
    # day count can differ by one from the calendar's. Say which is which rather than
    # leaving the reader to find the discrepancy in the evidence dict.
    exact = ev.get("storm_days_within_exact")
    if exact is not None and exact != ev["observed"]:
        parts.append(
            f"The tested count puts storms of several tornadoes on the lattice (at most "
            f"{_km(GRID_KM / math.sqrt(2.0))} km from where they were); counted where "
            f"they actually are, the window holds {exact} separate days, not "
            f"{ev['observed']}."
        )
    pv = ev.get(f"p_{other_key}")
    if f"expected_{other_key}" in ev:
        parts.append(
            f"With{'out' if key == 'population' else ''} the population term: expected "
            f"{ev[f'expected_{other_key}']}, p {pv}."
        )
    if ev.get("depends_on_population"):
        parts.append(
            "Its significance depends on the population correction: it is significant "
            f"under one model and not the other ({ev['p_value']} here, {pv} there)."
        )
    split = ev.get("era_split")
    if isinstance(split, dict):
        a, b = split["pre_1996"], split["from_1996"]
        parts.append(
            f"By era: {a['storm_days']} days ({a['tracks']} tracks) before 1996 against "
            f"{a.get(f'expected_{key}')} expected, and {b['storm_days']} days "
            f"({b['tracks']} tracks) from 1996 against {b.get(f'expected_{key}')}."
        )
        verdict = _era_verdict(split, row.model, row.high)
        if verdict:
            parts.append(verdict)
    for f in ("half", "double"):
        v = ev.get(f"expected_{key}_{f}_bandwidth")
        if v is not None:
            parts.append(f"At {f} the bandwidth the expectation is {v}.")
    if ev.get("people_within") is not None:
        then = (ev.get("people_within_by_census") or {}).get(str(CENSUS_YEARS[0]))
        share = (ev.get("population_county_share") or {}).get(str(CENSUS_YEARS[0])) or 0.0
        # Two figures: county scaling places 1950's people where 2020's live, so the
        # number is an estimate and must not print as a count.
        was = (
            f", about {int(float(f'{then:.2g}')):,} in {CENSUS_YEARS[0]} by its counties' "
            "census counts"
            if then and share > 0
            else ""
        )
        parts.append(f"{ev['people_within']:,} people (2020 census) live inside the window{was}.")
    h = ev.get("holdout_detail") or {}
    if h.get("status") in ("confirmed", "unconfirmed"):
        w = h["first_half_window"]
        parts.append(
            f"Holdout: the best {h['first_half_years'][0]}-{h['first_half_years'][1]} window "
            f"at this rating is {_km(w['radius_km'])} km around {w['centre_label']} "
            f"({w['observed']} against {w['expected']}); in {h['second_half_years'][0]}-"
            f"{h['second_half_years'][1]} it holds {h['second_half_observed']} against "
            f"{h['second_half_expected']}, p {h['p_value']}"
            f"{'' if h['same_place_as_finding'] else ', and it is not where this window is'}: "
            f"{h['status']}."
        )
    sec = ev.get("secondary_clusters") or []
    if sec:
        parts.append(
            "Secondary windows (not separate tests): "
            + "; ".join(
                f"{w['observed']} days ({w['tracks_within']} tracks) against {w['expected']} "
                f"within {_km(w['radius_km'])} km of "
                f"{w['centre_label']} ({w['stratum']}, {w['years'][0]}-{w['years'][1]}, "
                f"p {w['p_value']})"
                for w in sec
            )
            + "."
        )
    if row.kind == "local" and "counts_here" in ev:
        parts.append(_f1_line(ev["counts_here"]))
    return " ".join(parts)


def _descriptive(
    prob: _Problem,
    res: _Result,
    area: str,
    years: tuple[int, int],
    sig_windows: list[dict[str, Any]],
    run_ev: dict[str, Any],
    models: tuple[str, ...],
) -> list[Finding]:
    """One count table per county centroid: how many tracks, and on how many separate
    days, passed within each radius in both eras, where that falls in the area, and
    what the test says about it."""
    f = prob.frame
    out: list[Finding] = []
    offset = 0 if f.center_index is None else 1
    for k, fips in enumerate(f.extra_fips):
        c = f.n_lattice + k
        x, y = float(prob.cx[c]), float(prob.cy[c])
        table = _count_table(prob, res, c)
        local = {}
        for m in models:
            v, r, s, high = _local_stat(res, m, c)
            null = res.local_null[m][:, offset + k, :].max(axis=1)
            local[m] = {
                "p": _mc_p(v, null) if v > 0 else 1.0,
                "rung": r,
                "stratum": s,
                "high": high,
            }
        inside = [w for w in sig_windows if math.hypot(w["x"] - x, w["y"] - y) <= w["r"]]
        best = local["bg"]
        r, s = best["rung"], best["stratum"]
        obs = int(res.counts[c, r, s])
        pct = _pct(res.counts[: f.n_lattice, r, s], obs)
        n_tracks = int(res.test_tracks[c, r, s]) if res.test_tracks is not None else obs
        e = float(res.fit.expect["bg"][c, r, s])
        verdict = (
            "inside " + "; ".join(w["title"].split(":")[0] for w in inside)
            if inside
            else "not inside any significant window"
        )
        label = f.county_label.get(fips, fips)
        span = _span(s, years)
        title = (
            f"{label} centroid: {_rating_words(s)} tornadoes within {_km(LADDER_KM[r])} km on "
            f"{obs} separate days in {span[0]}-{span[1]} ({n_tracks} tracks; "
            f"{_ordinal(pct)} percentile of the area), {e:.1f} days expected; {verdict}"
        )
        ev = {
            "kind": "centroid",
            "county_fips": fips,
            "centre_label": label,
            "centre_lat": _num(float(f.unproject(x, y)[0]), 4),
            "centre_lon": _num(float(f.unproject(x, y)[1]), 4),
            "counts_here": table,
            "strongest_window": {
                "radius_km": _num(LADDER_KM[r], 2),
                "stratum": f"{_rating_words(s)} tornadoes",
                "years": list(_span(s, years)),
                "observed": obs,
                "tracks_within": n_tracks,
                "expected_background": _num(e, 2),
                "percentile_in_area": _num(pct, 1),
                "direction": "high" if best["high"] else "low",
            },
            "local_p_background": _pv(local["bg"]["p"]),
            "local_p_population": _pv(local["pop"]["p"]) if "pop" in local else None,
            "local_p_note": (
                f"uncorrected: one of {f.n_extra} county centroids, each tested on its own; "
                "the sweep's p already pays for searching every centre"
            ),
            "inside_significant": [w["title"] for w in inside],
            **{k2: v2 for k2, v2 in run_ev.items() if k2 not in ("bandwidth_cv",)},
        }
        out.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=fips,
                title=title,
                detail=_f1_line(table)
                + f" Local p at this centroid {_pv(local['bg']['p'])} against the regional "
                "background (uncorrected for the number of centroids); the test's verdict is "
                f"the sweep's: {verdict}.",
                begin_date=dt.date(years[0], 1, 1),
                end_date=dt.date(years[1], 12, 31),
                evidence=ev,
            )
        )
    return out


# ------------------------------------------------------- calibration and power


def _planted_tracks(
    prob: _Problem,
    rng: np.random.Generator,
    k: int,
    px: float,
    py: float,
    radius: float,
    level_min: int = 1,
) -> _Tracks:
    """k copies of real track shapes (rating, year, length, orientation) at least
    `level_min`, midpoints uniform in the disk, each its own storm."""
    tr = prob.tr
    pool = np.nonzero(tr.level >= level_min)[0]
    pick = rng.choice(pool, size=k, replace=True)
    ang = rng.uniform(0.0, 2.0 * math.pi, k)
    rad = radius * np.sqrt(rng.random(k))
    ax = px + rad * np.cos(ang)
    ay = py + rad * np.sin(ang)
    arrays = {key: getattr(tr, key)[pick].copy() for key in _ARRAYS}
    arrays["ax"], arrays["ay"] = ax, ay
    arrays["day"] = -1 - np.arange(k, dtype=np.int64)
    out = _Tracks(
        track_id=[f"planted-{i}" for i in range(k)],
        om=["planted"] * k,
        date=[tr.date[i] for i in pick],
        **arrays,
        block=np.zeros(k, dtype=np.int64),
        n_blocks=0,
        ox=np.zeros(k),
        oy=np.zeros(k),
        block_era=np.zeros(0, dtype=np.int64),
        block_levels=np.zeros((0, 3), dtype=np.int64),
    )
    _set_blocks(out, np.arange(k, dtype=np.int64))
    return out


def _concat_elements(a: _Elements, b: _Elements) -> _Elements:
    assert a.pad == b.pad and a.nxp == b.nxp
    total = int(a.size.sum())
    return _Elements(
        xmin=np.concatenate([a.xmin, b.xmin]),
        ymin=np.concatenate([a.ymin, b.ymin]),
        nbx=np.concatenate([a.nbx, b.nbx]),
        nby=np.concatenate([a.nby, b.nby]),
        start=np.concatenate([a.start, b.start + total]),
        size=np.concatenate([a.size, b.size]),
        eoff=np.concatenate([a.eoff, b.eoff]),
        dxg=np.concatenate([a.dxg, b.dxg]),
        dyg=np.concatenate([a.dyg, b.dyg]),
        pad=a.pad,
        nxp=a.nxp,
        lookup=a.lookup,
        ux=np.concatenate([a.ux, b.ux]),
        uy=np.concatenate([a.uy, b.uy]),
        inv_l2=np.concatenate([a.inv_l2, b.inv_l2]),
    )


def _add_kernels(a: _Kernels, b: _Kernels) -> _Kernels:
    ky, kx = max(a.ky, b.ky), max(a.kx, b.kx)
    pairs = sorted(set(a.pairs) | set(b.pairs))
    out = np.zeros((len(pairs), N_RUNGS, 2 * ky + 1, 2 * kx + 1))
    for src in (a, b):
        for i, pr in enumerate(src.pairs):
            j = pairs.index(pr)
            out[j, :, ky - src.ky : ky + src.ky + 1, kx - src.kx : kx + src.kx + 1] += src.k[i]
    return _Kernels(ky=ky, kx=kx, pairs=pairs, k=out)


def _with_planted(prob: _Problem, planted: _Tracks) -> _Problem:
    """The problem with extra single-track storms appended. Kernels are additive over
    tracks and the elements share the base lookup, so nothing of the base is rebuilt."""
    frame = prob.frame
    el_b = _elements(planted, frame, pad=prob.el.pad)
    if el_b.pad != prob.el.pad:
        raise ValueError("a planted track reaches further than the lookup's padding")
    kern = _add_kernels(prob.kern, _build_kernels(planted, frame.g))
    return _Problem(
        frame=frame,
        tr=_concat_tracks(prob.tr, planted),
        s_idx=np.concatenate([prob.s_idx, prob.tr.n + np.arange(planted.n)]),
        tr_s=_concat_tracks(prob.tr_s, planted),
        el=_concat_elements(prob.el, el_b),
        conv=_prepare_conv(frame, kern),
        kern=kern,
        storms=prob.storms,
        storms_conv=prob.storms_conv,
        z=prob.z,
        places=prob.places,
        tracts=prob.tracts,
        cx=prob.cx,
        cy=prob.cy,
    )


def _plant_point(prob: _Problem, where: str) -> int:
    """The lattice centre to plant around: the least ('open') or most ('town') densely
    populated centre at least the largest radius plus 10 km inside the area."""
    from scipy.ndimage import distance_transform_edt

    f = prob.frame
    inner = distance_transform_edt(f.aoi_mask) * f.g
    depth = inner[f.aoi_j, f.aoi_i]
    ok = np.nonzero(depth >= R_MAX_KM + 10.0)[0]
    if not ok.size:
        ok = np.array([int(np.argmax(depth))])
    if prob.z is None:
        return int(ok[np.argmax(depth[ok])])
    z = prob.z[-1][f.aoi_j[ok], f.aoi_i[ok]]  # the latest census: people there now
    return int(ok[np.argmin(z) if where == "open" else np.argmax(z)])


def _rate(ps: list[float], alpha: float) -> dict[str, Any]:
    arr = np.array(ps, dtype=np.float64)
    k = int((arr <= alpha).sum())
    lo, hi = wilson(k, arr.size)
    return {
        "rejections": k,
        "draws": int(arr.size),
        "rate": _num(k / arr.size if arr.size else None, 4),
        "wilson_95": [_num(lo, 4), _num(hi, 4)],
        "mean_p": _num(float(arr.mean()) if arr.size else None, 4),
    }


def _calibrate_problem(
    prob: _Problem,
    *,
    n_draws: int,
    n_sim: int,
    truth: str,
    bandwidth_factor: float,
    refit: bool,
    seed: int,
    alpha: float,
    h_star: float | None = None,
) -> dict[str, Any]:
    frame, tr = prob.frame, prob.tr
    cv: list[dict[str, Any]] = []
    if h_star is None:
        h_star, cv = _choose_bandwidth(frame, tr)
    models = MODELS if prob.z is not None else ("bg",)
    if truth not in models:
        raise ValueError(f"truth {truth!r} needs population data")
    ox, oy = _snap(tr, prob.storms, frame, tr.ax, tr.ay)
    truth_fit = _fit(prob, ox, oy, h_star, models)
    gen = truth_fit.gen[truth]
    h = h_star * bandwidth_factor
    rng = np.random.default_rng([seed, 1])
    tallies: dict[str, list[float]] = {}
    any_named = 0
    for draw in range(n_draws):
        ax, ay = _relocate(rng, gen, tr, frame.g)
        res = _analyse(
            prob,
            ax,
            ay,
            h,
            n_sim,
            [seed, 2, draw],
            models=models,
            fit=None if refit else truth_fit,
        )
        ps = []
        for m in models:
            for d, name in ((0, "high"), (1, "low")):
                v = float(res.llr[m][d].max(initial=0.0))
                p = _mc_p(v, res.max_null[m][:, d]) if v > 0 else 1.0
                tallies.setdefault(f"{m}_{name}", []).append(p)
                ps.append(p)
            if frame.center_index is not None:
                v, *_ = _local_stat(res, m, frame.center_index)
                p = _mc_p(v, res.local_null[m][:, 0, :].max(axis=1)) if v > 0 else 1.0
                tallies.setdefault(f"local_{m}", []).append(p)
                ps.append(p)
        any_named += int(any(q <= TITLE_Q for q in adjust(ps, FDR)))
    out: dict[str, Any] = {
        "n_draws": int(n_draws),
        "n_sim": int(n_sim),
        "truth": truth,
        "truth_bandwidth_km": _num(h_star, 1),
        "test_bandwidth_km": _num(h, 1),
        "bandwidth_factor": _num(bandwidth_factor, 3),
        "refit": bool(refit),
        "alpha": alpha,
        "seed": int(seed),
        "n_tracks": int(tr.n),
        "n_storm_blocks": int(tr.n_blocks),
        "bandwidth_cv": cv,
        "rungs_tested_km": [
            _num(r, 2) for r, ok in zip(LADDER_KM, _rung_mask(h), strict=True) if ok
        ],
        "tests": {k: _rate(v, alpha) for k, v in tallies.items()},
    }
    lo, hi = wilson(any_named, n_draws)
    # A family rate is evidence only when the Monte Carlo floor lets a title through. With
    # n_sim relocations the smallest p is 1 / (n_sim + 1), and two floors follow from it:
    # every test there together is the smallest q the family can reach (whether a title
    # is possible at all), and one test there alone the q a lone window reaches. At 99
    # relocations over six tests they are 0.0245 and 0.147: a title is reachable, but only
    # when several tests sit at the floor together, so the family line then counts tests
    # failing together, not one false window named.
    n_tests = len(tallies)
    p_floor = 1.0 / (n_sim + 1.0)
    q_floor = p_floor * best_case_floor_factor(max(n_tests, 1), FDR)
    lone_q = p_floor * floor_factor(max(n_tests, 1), FDR)
    note = None
    if q_floor > TITLE_Q:
        note = (
            f"vacuous: at n_sim={n_sim} over {n_tests} tests even every test at the floor "
            f"reaches only q {q_floor:.3f}, above the {TITLE_Q} title gate, so no field "
            "could be titled"
        )
    elif lone_q > TITLE_Q:
        note = (
            f"at n_sim={n_sim} a lone window reaches only q {lone_q:.3f}, so a title here "
            "needs several tests at the floor together: this counts tests failing together, "
            "not one false window named"
        )
    out["family_any_named"] = {
        "rejections": any_named,
        "rate": _num(any_named / n_draws, 4),
        "wilson_95": [_num(lo, 4), _num(hi, 4)],
        "n_tests": n_tests,
        "q_floor": _pv(q_floor),
        "lone_q_floor": _pv(lone_q),
        "title_reachable": bool(q_floor <= TITLE_Q),
        "lone_title_reachable": bool(lone_q <= TITLE_Q),
        "note": note,
    }
    return out


def calibrate(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    n_draws: int = 500,
    n_sim: int = 99,
    truth: str = "bg",
    bandwidth_factor: float = 1.0,
    refit: bool = True,
    seed: int = 20260911,
    alpha: float = 0.05,
    margin_km: float = MARGIN_KM,
) -> dict[str, Any]:
    """Rejection rates on fields drawn from a smooth background alone.

    The truth is the selection's own fitted background at the cross-validated bandwidth
    (`truth='bg'`), or that background times the fitted population term (`'pop'`): every
    real storm block is relocated from it, so the fields have the real shapes, years,
    ratings and outbreak structure and no hotspot at all. The detector then runs exactly
    as run() does -- backgrounds refitted to each field at `bandwidth_factor` times the
    truth's bandwidth, n_sim relocations -- and every rejection is false. `refit=False`
    tests with the truth's own background, which makes the observed field exchangeable
    with the relocations and checks the Monte Carlo machinery on its own terms.
    Reads the store; writes nothing.
    """
    prob = _build_problem(con, sel, margin_km=margin_km)
    if prob is None:
        raise ValueError("the selection has no counties in the store")
    return _calibrate_problem(
        prob,
        n_draws=n_draws,
        n_sim=n_sim,
        truth=truth,
        bandwidth_factor=bandwidth_factor,
        refit=refit,
        seed=seed,
        alpha=alpha,
    )


def _power_problem(
    prob: _Problem,
    *,
    radii_km: tuple[float, ...],
    multiples: tuple[float, ...],
    n_draws: int,
    n_sim: int,
    where: str,
    level_min: int,
    models: tuple[str, ...],
    seed: int,
    alpha: float,
    h_star: float | None = None,
) -> dict[str, Any]:
    frame, tr = prob.frame, prob.tr
    if h_star is None:
        h_star, _ = _choose_bandwidth(frame, tr)
    models = tuple(m for m in models if m == "bg" or prob.z is not None)
    ox, oy = _snap(tr, prob.storms, frame, tr.ax, tr.ay)
    truth_fit = _fit(prob, ox, oy, h_star, ("bg",))
    gen = truth_fit.gen["bg"]
    centre = _plant_point(prob, where)
    px, py = float(prob.cx[centre]), float(prob.cy[centre])
    s_plant = STRATA.index((level_min, 0))
    rng = np.random.default_rng([seed, 3])
    lat, lon = frame.unproject(px, py)
    out: dict[str, Any] = {
        "n_draws": int(n_draws),
        "n_sim": int(n_sim),
        "alpha": alpha,
        "seed": int(seed),
        "where": where,
        "point": {
            "lat": _num(float(lat), 4),
            "lon": _num(float(lon), 4),
            "label": _place_label(prob, px, py),
            "people_within_10km": _people_within(prob, px, py, 10.0),
        },
        "bandwidth_km": _num(h_star, 1),
        "planted": f"copies of real tracks rated {LEVELS[level_min]} or above, each its own storm",
        "cells": [],
    }
    for radius in radii_km:
        rung = int(np.argmin([abs(r - radius) for r in LADDER_KM]))
        e0 = float(truth_fit.expect["bg"][centre, rung, s_plant])
        for f in multiples:
            k = max(1, int(round(f * e0)))
            hits = dict.fromkeys(models, 0)
            where_ok = dict.fromkeys(models, 0)
            for draw in range(n_draws):
                ax, ay = _relocate(rng, gen, tr, frame.g)
                planted = _planted_tracks(prob, rng, k, px, py, radius, level_min)
                prob2 = _with_planted(prob, planted)
                res = _analyse(
                    prob2,
                    np.concatenate([ax, planted.ax]),
                    np.concatenate([ay, planted.ay]),
                    h_star,
                    n_sim,
                    [seed, 4, draw],
                    models=models,
                )
                for m in models:
                    best = _pick_clusters(res.llr[m][0], prob.cx, prob.cy, k=1)
                    if not best:
                        continue
                    c, r, _, v = best[0]
                    near = math.hypot(prob.cx[c] - px, prob.cy[c] - py) <= max(LADDER_KM[r], radius)
                    sig = _mc_p(v, res.max_null[m][:, 0]) <= alpha
                    hits[m] += int(sig and near)
                    where_ok[m] += int(near)
            cell: dict[str, Any] = {
                "radius_km": _num(radius, 2),
                "expected_in_disk": _num(e0, 2),
                "planted": k,
                "ratio": _num((e0 + k) / e0 if e0 > 0 else None, 2),
            }
            for m in models:
                lo, hi = wilson(hits[m], n_draws)
                cell[f"power_{m}"] = _num(hits[m] / n_draws, 3)
                cell[f"wilson_95_{m}"] = [_num(lo, 3), _num(hi, 3)]
                cell[f"primary_at_plant_{m}"] = _num(where_ok[m] / n_draws, 3)
            out["cells"].append(cell)
    return out


def power(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    radii_km: tuple[float, ...] = (LADDER_KM[0], LADDER_KM[2], LADDER_KM[4]),
    multiples: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
    n_draws: int = 100,
    n_sim: int = 99,
    where: str = "open",
    level_min: int = 1,
    models: tuple[str, ...] = ("bg",),
    seed: int = 5150,
    alpha: float = 0.05,
    margin_km: float = MARGIN_KM,
) -> dict[str, Any]:
    """Detection rate for a planted hotspot of known size in a field that is otherwise
    the selection's own smooth background.

    `multiples` sets how many extra tracks are planted, as multiples of what the
    background already expects in the disk, so a multiple of 2 is a place that saw three
    times its expected share. Detection means the sweep's primary excess has p <= alpha
    and is centred within the planted disk (or the planted disk within it).
    Reads the store; writes nothing.
    """
    prob = _build_problem(con, sel, margin_km=margin_km)
    if prob is None:
        raise ValueError("the selection has no counties in the store")
    return _power_problem(
        prob,
        radii_km=radii_km,
        multiples=multiples,
        n_draws=n_draws,
        n_sim=n_sim,
        where=where,
        level_min=level_min,
        models=models,
        seed=seed,
        alpha=alpha,
    )


def backcast_check(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    truths: tuple[int, ...] = (1990, 2000, 2010),
    base: int = 2020,
    bandwidth_km: float = 2.0 * R_MAX_KM,
    margin_km: float = MARGIN_KM,
) -> dict[str, Any]:
    """How well a census map built without its own tracts matches the real one.

    For each census in `truths`, three maps are built from the `base` census's tracts
    as population.census_maps builds a census that has none: the base as it stands,
    scaled to county counts, and scaled then moved by housing age. Each is compared
    with the truth's own tracts on the covariate the population model uses -- log
    density smoothed at POP_SCALE_KM less its regional average at `bandwidth_km` --
    over the area's lattice centres: the correlation and the root mean square
    difference over every centre, and over the tenth of centres where the truth
    differs most from the base as it stands, which is where the methods can differ
    at all. Reads the store; writes nothing.
    """
    from wxledger import population

    frame = _build_frame(con, sel, margin_km=margin_km)
    if frame is None:
        raise ValueError("the selection has no counties in the store")
    box = frame.bbox_latlon(pad_km=3.0 * POP_SCALE_KM)
    shape, g = (frame.ny, frame.nx), frame.g
    town, wide = _Smoother(shape, POP_SCALE_KM / g), _Smoother(shape, bandwidth_km / g)
    wm = frame.w_mask.astype(np.float64)
    edge = wide(wm)

    def zt(m: dict[str, Any]) -> np.ndarray:
        x, y = frame.project(m["lat"], m["lon"])
        z = np.log(town(_grid_counts(frame, x, y, m["pop"])) / (g * g) + POP_FLOOR_PER_KM2)
        full = np.where(frame.w_mask, z - wide(z * wm) / np.maximum(edge, 1e-12), 0.0)
        return full[frame.aoi_j, frame.aoi_i]

    def score(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        return {
            "r": _num(float(np.corrcoef(a, b)[0, 1]), 3),
            "rmse": _num(float(np.sqrt(np.mean((a - b) ** 2))), 3),
        }

    real = population.census_maps(con, box, truths)
    as_is = population.census_maps(con, box, [base]).get(base)
    if as_is is None:
        raise ValueError(f"no {base} tracts in the area")
    z_base = zt(as_is)
    out: dict[str, Any] = {
        "base": base,
        "bandwidth_km": _num(bandwidth_km, 1),
        "centres": int(frame.n_lattice),
        "truths": {},
    }
    for year in truths:
        if real.get(year, {}).get("method") != f"{year} tracts":
            continue  # no tracts of its own to check against
        z_true = zt(real[year])
        changed = np.abs(z_true - z_base) >= np.quantile(np.abs(z_true - z_base), 0.9)
        rows = {}
        for name, m in (
            ("as_is", as_is),
            ("county", population.census_maps(con, box, [year], base=base, housing=False)[year]),
            ("housing", population.census_maps(con, box, [year], base=base)[year]),
        ):
            z = zt(m)
            rows[name] = {"all": score(z, z_true), "changed": score(z[changed], z_true[changed])}
        out["truths"][str(year)] = rows
    return out
