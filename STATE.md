# State

*Keep this current. A stale state block is worse than none, because the agent
believes it.*

## What's done
- 2026-09-04: Scaffolded from the house template: uv + ruff + pytest + CI + pre-commit.
- 2026-09-04: Pipeline end to end. `store.py` (DuckDB schema), `area.py`
  (place/county/state to stations and counties), `ghcn.py`, `storm_events.py`,
  `fdr.py`, `findings.py`, `report.py`, CLI.
- 2026-09-05: First ledger reviewed by 44 agents, and the review rewrote the
  science. `homogeneity.py` screens each station against its twelve nearest
  long-record neighbours and separates steps from drift. `trend.py` is new.
  `records`, `anomaly` and `seasonality` were rebuilt to the review's findings.
  `report.py` renders per detector.
- 2026-09-05 second run, Van Buren AR at 50 mi: 614 findings, 57 tested,
  report 124 KB (was 1.3 MB). Scan 47 s. 196 tests, CI green.
- 2026-09-05: 40-agent audit; trend and seasonality recalibrated, a title gate
  that could never fire fixed, 1,416 lost Arkansas zone rows recovered.
- 2026-09-10: Three unled discovery engines, which enumerate their own
  questions instead of answering ones a person chose. `scan` (Kulldorff
  space-time scan, episode-blocked null, 5.3 percent under no signal where the
  textbook null gave 13.4), `sweep` (every element x statistic x percentile
  threshold x window, about 324 series per area), `motifs` (stumpy matrix
  profile, surrogate null). All three run by default. 452 tests.
- 2026-09-10: First real run of the engines (Van Buren, 4 min 39 s for all
  seven detectors) and a 33-agent review of what they found. See below.
- 2026-09-11: `tracks.py`, the tornado detector the engines could not reach:
  whole SPC paths, distinct storm days, population control. `spc.py` and
  `population.py` feed it.
- 2026-09-11: `ersst.py` and `sst_grid`, the first source here that is not a
  point on land. NOAA ERSST v5, 2-degree monthly SST, 1854 on, ASCII so no
  netCDF dependency. `regional_series` gives an area-weighted anomaly for a
  named box or any lat/lon box against a stated baseline. Ocean state is now
  available as a covariate the detectors can pick up on their own, rather than
  a mechanism a person asserts. 495 tests. Validated end to end against
  NOAAGlobalTemp v6's published ocean series: r 0.9978 over 2,064 months, and
  the independent structural claim that prompted this ("the 20 warmest months
  on record have all come since 2023") reproduces exactly. Level runs +0.083 C
  above NOAA's for documented reasons; see CLAUDE.md before quoting a number.

- 2026-09-12: `ocean.py`, the covariate engine, and `surrogate.py` holding the
  phase-randomisation both it and motifs use. Every local series against every
  basin at every lag, both sides detrended, the lag search absorbed into the
  statistic, Benjamini-Yekutieli across the family. 517 tests. Calibration
  found three real bugs before the engine ever ran: independent surrogates per
  candidate (mean p 0.60 against 0.50), detrending over the index's full span
  rather than the tested window (0.0708 against nominal 0.05), and a
  common-year intersection that deleted every candidate when one December put
  winter a year behind. Final: **0.0608 [0.0487, 0.0758]**, mean p 0.4986.

- 2026-09-12: 90-agent adversarial review of the ERSST + ocean diff, nine
  lenses, three verifiers per finding, 26 confirmed and 1 refuted. Fixed: the
  month-vs-year staleness bug that froze every ERSST year at eleven months
  forever; the KeyError that bug then triggered in `build_candidates`, which
  killed the whole detector; `_reachable` overstating the smallest reachable q
  by a factor of m; a silent title that never said why; the unbalanced
  composite (`trend._restrict` was never applied); `n_stations` reporting its
  luckiest year; a z-score slope printed as though it were degrees; and a
  calibration harness whose committed default could not reproduce the numbers
  METHOD published. Review also caught that the test fixture's precipitation
  never reached 25.4 mm, so `days_prcp_ge_25.4` silently never built and every
  claim about FDR coverage rested on a family of two.
  After the fixes the Van Buren tmin/Gulf lead STRENGTHENED -- r +0.370 to
  +0.403, p 0.0073 to 0.0028 -- because dropping short-record stations removed
  roster churn from the composite. Still q 0.257, still unnamed.

- 2026-09-12: ocean asks seasonal questions. Precipitation and mean daily high
  and low for DJF, MAM, JJA and SON beside every annual series, the winter named
  for its January on land exactly as on the ocean; the null became adaptive
  (2,000 draws escalating to 512,000, discard and redraw) because at a family of
  ~96 the fixed 6,000 draws could never name a lone genuine link. On Van Buren
  the family went from 24 tests to 72 and **three findings were named for the
  first time**, all mean daily low against warm-half ocean temperature: autumn
  (SON) low with Gulf of Mexico SON, r +0.545, p 3.1e-5, q 0.010; autumn low
  with global DJF, r +0.533, q 0.010; summer (JJA) low with Gulf JJA, r +0.487,
  p 3.4e-4, q 0.039. Spring low with the Gulf missed at q 0.055. The prediction
  before the run was that asking more questions would make naming HARDER; it
  was wrong, because the signal is seasonal and several seasons carry it at
  once, which BY's step-up rewards. Calibration at the new defaults: 0.0600
  [0.0479, 0.0749], mean p 0.4982. Runtime went from 32 s to 365 s; see next
  steps.

- 2026-09-13: **Oklahoma replicates the autumn half, and rules out the obvious
  mechanism.** Scanned statewide with ocean alone and nothing changed (`wxledger
  scan --state OK --detectors ocean`: 265 stations, 108 tests, 466 s), against a
  replication rule written down before the run -- a named summer or autumn
  mean-daily-low link, positive, to the Gulf of Mexico or a box carrying its
  moisture. **Autumn replicated:** SON mean daily low with Gulf of Mexico SON,
  the basin and lag Van Buren named, r +0.522, p 1.9e-4, q 0.035 (Van Buren
  r +0.545). **Summer did not:** JJA low with the Gulf r +0.337, p 0.049, q 1.0.
  Summer was the question we went looking for; autumn was the one nobody did.
  Oklahoma borders Van Buren and shares its weather, so this is good evidence
  but not an independent climate; no station overlaps Van Buren's TMIN panel.
  Oklahoma can build daytime highs, which Van Buren cannot, so the mechanism
  test stated before the run was possible. On one identical 8-station panel,
  1959-2025, autumn low tracks Gulf SON at r +0.462 (p 5e-5), autumn high at
  r +0.355 (p 0.03), and the autumn diurnal range at **r +0.015, p 0.93**.
  Humidity keeping nights warm predicted a clearly negative range correlation;
  the range does not move. Warm-Gulf autumns warm Oklahoma's days and nights by
  about the same number of degrees -- lows only score the higher r because they
  are less noisy -- which is the signature of one large-scale warm pattern over
  the Gulf and the southern plains together, not of Gulf moisture. Nor is the
  direction established: a warm, settled autumn pattern heats the Gulf's surface
  too. That diagnostic was a one-off script (fixed lag, one comparison,
  uncorrected p, the detector's phase-randomised null), not a detector run.
  Oklahoma's strongest finding is separate and was not pre-registered: autumn
  mean daily HIGH with North Atlantic spring SST, r +0.564, q 0.003, a six-month
  lead that may be the Atlantic's multidecadal phase, which detrending damps.

- 2026-09-13: **Washington, across the Rockies, shows no autumn nights-Gulf
  link, and the detector found El Nino there on its own.** Fetched statewide
  (352 stations) and scanned with ocean alone, nothing changed (48 tests,
  194 s), against a rule written before the run: a named positive autumn-low
  link to the Gulf would mean the Gulf stands in for something hemispheric
  rather than a regional pattern. It did not appear. Autumn (SON) mean daily
  low with the Gulf of Mexico, best lag JJA, r +0.284, p 0.23, q 1.0 -- about
  what the best of eight lags gives by chance over 61 years. So far the
  nights-Gulf link is regional: Van Buren and Oklahoma, not Washington. A
  non-result is weaker than a result, since a true r of 0.34 is found about
  half the time.
  The same run named spring (MAM) mean daily low with Nino 3.4 MAM, r +0.560,
  q 0.002, consistent with the well-documented El Nino warmth of the Pacific
  Northwest, and found without being pointed at it. That is this detector's
  first positive control on real data, and it is what gives Washington's
  silence on the Gulf some weight: the engine is not deaf there. Not counted
  either way, as stated before the run: autumn low with the global box, r
  +0.451, p 0.003, q 0.32, because the global box is mostly Pacific. The
  day-night check had nothing to decompose -- on the 40-station panel it could
  build (1996-2025, only 30 years, much shorter than the detector's 61) autumn
  low against Gulf SON is r -0.09. Washington's own ocean, the northeast
  Pacific, is not one of the six boxes, so its likeliest local driver cannot
  appear at all.

- 2026-09-14: **North Dakota is inconclusive: a similar-sized hint its family
  cannot name.** Fetched (195 stations) and scanned with ocean alone, six boxes,
  nothing changed (108 tests, 155 s), against a rule written before the run.
  Autumn (SON) mean daily low with the Gulf of Mexico, r +0.455, p 0.0010,
  q 0.29 -- under p 0.05 but not named, which the rule calls inconclusive; with
  the Caribbean, r +0.430, p 0.0025, q 0.36. Nothing in North Dakota was named
  at all. The size is close to Oklahoma's (+0.52) and Van Buren's (+0.55), but
  the lag is not: North Dakota's autumn nights pick the Gulf's SUMMER, where both
  southern areas named the same autumn. At the southern areas' own lag, SON Gulf
  same year, the day-night panel (12 stations, 1944-2025) gives autumn low
  r +0.254 (p 0.056), high +0.134, diurnal range -0.098 (p 0.44): weaker, and
  nothing to decompose. Autumn highs and lows there move almost as one
  (detrended r +0.81). Read: the pattern may reach the northern plains weakened
  or shifted; this run can neither confirm that nor rule it out. These numbers
  are the six-box run; re-running with more boxes changes every q.

- 2026-09-14: **A seventh box, the northeast Pacific, and every area re-run.**
  Added `northeast_pacific` (40-60 N, 160-125 W; 177 ocean cells) because no box
  touched the Pacific Northwest's own coast, its edges fixed from the ocean mask
  before any correlation with it was computed. Van Buren, Oklahoma, Washington
  and North Dakota re-scanned through `scan`, which also put Van Buren's ocean
  findings in the ledger for the first time; they had come from a script.
  Families grew by a sixth (84, 126, 56 and 126 tests), and q was predicted
  beforehand to rise about 20 percent at unchanged p. It did: Van Buren summer
  nights with the Gulf 0.039 to 0.047, Oklahoma autumn nights with the Gulf
  0.035 to 0.043. Every previously named finding survived, those two only just.
  P-values were unchanged except the tropical Atlantic box's, whose seeds moved
  with its place in the sorted box list. The new box named nothing anywhere.
  Its strongest row is Washington's spring nights against their own coast,
  r +0.459, p 0.0017, q 0.22, beside the El Nino link already named for that
  season (r +0.560, q 0.002); El Nino also reaches northeast Pacific
  temperature, so the two are not independent readings. For the south-central
  autumn pattern it adds nothing: autumn nights against the northeast Pacific
  are r +0.22, p 0.33 at Van Buren and r +0.34, p 0.029, q 1.0 in Oklahoma, so
  the pattern is not visibly tied to the Pacific. Correction to earlier notes:
  Van Buren's named seasonal findings rest on 5 stations over 59 years; the
  "four stations" quoted before is its annual panel. 535 tests.

- 2026-09-23: **ocean's null is vectorised, and not one p moved.** `_null_p`
  drew one surrogate per Python iteration; it now scores them 64 at a time
  from `surrogate.phase_randomize_ensemble`, which fills its uniforms row by
  row -- each draw's phases, then its Nyquist coin -- and so hands out the
  same surrogates in the same order at any block size. The generator order
  the plan expected to change did not change, so the calibration carried over
  by identity -- and the harness, re-run on the new null in 40 s, reproduced
  METHOD's figures exactly: 72 of 1,200 at 0.0600, mean p 0.4982, power 13, 33
  and 51 of 60. A test keeps a copy of the old loop and requires the same
  (p, draws) at block sizes 1, 7, 64 and 5,000, and a read-only re-run of all
  four scanned areas reproduced every p, draw count, r and q the old loop had
  written to the ledger. Old loop against new, same data, same session: Van
  Buren 300 s to 45 s, Oklahoma 362 s to 82 s,
  Washington 196 s to 74 s, North Dakota 143 s to 45 s; the null itself
  about 210 to 30 us a draw. Blocks of 64 beat 1,024, which outgrow the
  cache. The inverse transform is scipy's, bit-identical to numpy's here and
  twice as fast at this project's basin length: 146 years is 2 x 73, and that
  large prime factor makes the transform three times slower than at 147, so
  the null's cost moves with the calendar. The null is no longer most of a
  scan: building the local composites, one query per station and element, is
  now about 35 s of Oklahoma's 82 and 53 s of Washington's 74. The venv's
  console-script launchers still pointed at `C:\Users\bradl\weather`, the
  project's old directory name, so `uv run pytest` -- and the pre-commit hook
  with it -- failed until the packages were reinstalled. 537 tests.

- 2026-09-23: **The day-night check is in the detector.** Beside every named
  link on a mean daily low or high, ocean now puts the stations that report
  both on one panel over the same years, averages them in degrees rather than
  z-scores, and sets the lows, the highs and the day-night range against the
  same basin at the same lag, each with a slope in degrees per degree. It is
  description: it runs after the family is settled, never joins it, and its
  p-values are uncorrected. Where no paired panel reaches 40 years it says it
  cannot tell night from day, rather than dropping out. On real data, with every
  p and q in the ledger unchanged, and the four areas re-scanned so the ledger
  carries it:
  Oklahoma's autumn nights with the Gulf land on the same 8-station 1959-2025
  panel the one-off script used and reproduce it -- low r +0.47, high +0.35,
  range +0.01, p 0.95 -- now in degrees: lows +1.44 C and highs +1.49 C per
  degree of Gulf anomaly. Oklahoma's autumn nights with the previous autumn's
  global SST read the same way (range r +0.06). Van Buren cannot build it and
  says so: 13 stations report both, but no 40-year span has 3 of them together.
  Two things it showed that nobody asked. Oklahoma's autumn HIGHS with North
  Atlantic spring SST widen the range -- highs +3.7 C per C, lows +1.3, range
  +2.4, r +0.46, p 0.001 -- the pattern of drier, sunnier autumns rather than
  of one air mass. Washington's spring nights with El Nino widen it slightly
  too, days +1.17 C per C against nights +0.79 (range r +0.32, p 0.06; 23
  stations, 1986-2025). Both uncorrected. 541 tests.

- 2026-09-23: **CI was red for twelve days and nobody could see it locally.**
  Every push from 55ee40a (2026-09-11) failed the same test: spc de-duplicated
  a track's counties with DuckDB's list_distinct, which promises no order and
  reversed the list on Linux while keeping it on Windows. The commit hook runs
  a fast subset without test_spc and CI is advisory, so it never blocked.
  Fixed in 8d8dd3f by keeping first appearances in f1..f4 order; nothing reads
  that column, so no finding moved. CI green again. The three dependabot PRs
  opened 2026-09-18 failed on it too and need a rebase.

- 2026-09-23: **`stated`, the confirmatory half of the ocean engine.** It asks
  only the questions given with `--ask` -- a series, a basin, ONE lag and the
  sign expected -- through ocean's own composite and null, one-sided in the
  stated direction, the questions asked together one BY family. It runs alone
  and only when named, never under `all`, whose later scans would replace its
  rows, and its questions are recorded with the scan parameters, so the same
  area asked something else is refused without --overwrite. A question the
  area cannot answer comes back as not asked, with the reason. Measured
  through the production path: 0.0450 [0.0347, 0.0583] under no link, mean p
  0.512; power 0.53 / 0.83 / 0.97 at median r 0.23 / 0.33 / 0.45, against the
  ocean search's 0.22 / 0.55 / 0.85. Checked on Oklahoma, already scanned, so
  as machinery only: asked Oklahoma's two named links back as stated
  questions, it returns their r exactly (+0.522, +0.564) on the same panels.
  559 tests.

- 2026-09-23: **Kansas confirms both stated questions, and both day-night
  predictions with them.** Stated and pushed in f1d4485 at 19:05 CDT, before
  `fetch --state KS` ran (395 stations, no errors); then the registered command
  exactly, and nothing else on Kansas. **Q1**, autumn nights with Gulf of Mexico
  SON, same year: r +0.417 on 52 stations, 1956-2025, one-sided p 1.8e-4,
  q 2.7e-4 -- confirmed. **Q2**, autumn highs with North Atlantic MAM, same
  year: r +0.454 on 39 stations, 1923-2025, p 2.1e-5, q 6.4e-5 -- confirmed.
  The day-night split, described beforehand as a flat range for Q1 and a
  widening one for Q2, came back exactly so, on one 34-station 1951-2025 panel:
  Q1 lows +1.21 and highs +1.27 C per degree of Gulf anomaly, range +0.06
  (r +0.02, p 0.92) -- one warm air mass, as in Oklahoma, not moisture; Q2
  highs +3.45 and lows +1.31 C per degree of North Atlantic anomaly, range
  +2.14 (r +0.41, p 0.002) -- the drier, sunnier-autumn pattern Oklahoma showed.
  The south-central link weakens northward, Van Buren +0.55, Oklahoma +0.52,
  Kansas +0.42, North Dakota +0.25 on its own panel at this lag, which is what
  "a southern-plains pattern fading northward" predicts. Q2's window opens in
  1923, inside ERSST's interpolated era, so the output now says so on every
  finding that opens before 1950; on the post-1951 panel Kansas highs still
  track the North Atlantic at r +0.53, so the confirmation does not rest on the
  filled decades. Two output fixes went in with the record, and the registered
  command was re-run to write them, returning identical numbers: the day-night
  text said "the lag the search chose" over a stated lag, and neither detector
  carried the pre-1950 caveat CLAUDE.md requires. 560 tests.

- 2026-09-24: **South Dakota confirms the autumn-nights question too, and more
  strongly than the transect predicted.** Stated and pushed in 1b8d0bc before
  `fetch --state SD` ran (206 stations, no errors); then the registered command
  exactly, and nothing else. Autumn (SON) mean daily low with Gulf of Mexico
  SON, same year: r +0.382 on 32 stations, 1961-2025, one-sided p 0.0021 --
  confirmed, above the +0.23 to +0.31 stated for the record. Along the plains
  the link now reads Oklahoma +0.52 (found by search, so likely inflated),
  Kansas +0.42 and South Dakota +0.38 (both stated), North Dakota about +0.25 on
  a small panel. It barely fades from 38.6 N to 44.4 N: Nebraska, between two
  confirmed states, needs no run of its own, and any edge lies north of South
  Dakota. The day-night split did not come back flat as Oklahoma and Kansas
  predicted. On the 34 stations reporting both -- 1986-2025 only, a short
  panel -- nights move +1.20 C per degree of Gulf anomaly and days +0.40, range
  -0.80 (r -0.20, p 0.21). Not significant, uncorrected, and description only,
  but it leans the way moisture would rather than one air mass: a hint that
  the northern end of the pattern works differently.

- 2026-09-24: **Snow is visible: a `snow` detector, and why most snow records
  lie.** SNOW and SNWD were loaded all along (32 and 28 million rows) and no
  detector read them. `snow` builds, per station and snow year (July to June,
  named for the June): total snowfall, days with an inch of new snow, and days
  with an inch on the ground, and composites each exactly as trend does, through
  trend's own `_regional_finding` under its own name and family (trend now takes
  a spec and a detector name; with DuckDB on one thread it returns identical
  findings on Van Buren and Oklahoma, 34 and 209). Two traps, both measured. A
  quarter of snow rows are MFLAG P, "missing, presumed zero", 60-77 percent of
  winter rows in 1980-2009: on P days cold precipitation fell no more often than
  on reported zeros (0.09-0.12 percent against 0.15-0.27; reported snow days
  27-29), so P is a zero. A day with NO snow row is not: 4.4-12.1 percent,
  25-45 times a reported zero, and such blanks rose from 7 percent of winter
  station-days before 1980 to a third since 2010. Blanks are missing, never
  guessed, and because missing days lean snowy, every series is rebuilt with no
  missing day allowed and a title names a direction only if that check agrees.
  Results: **Kansas snowfall fell about 22 percent since 1990** (q 0.045, 213 of
  267 stations, all 70 start years, both halves), and 1-inch snow days 0.3 per
  decade; with no missing day allowed it is -17 percent on 4 composite stations,
  138 of 193 falling -- smaller, the same way. Oklahoma, Arkansas and both
  Dakotas show no trend they can name (the Dakotas lean up). Van Buren and
  Washington cannot build a composite and say so: in Van Buren most stations'
  snow records stop covering in 2010, when the P fill ended. 567 tests.

- 2026-09-24: **The storms themselves.** `snow` now ranks each area's ten
  biggest snowstorms. A storm day is one on which a fifth of the reporting
  stations (three at least) measured an inch or more; consecutive storm days are
  one storm; a station's storm total counts only if it reported every day of the
  storm, because a blank is not a zero; storms rank by the median total, so a
  storm that covered the area outranks one gauge's heavy day; and each is matched
  to Storm Events' winter reports in the area's counties, which exist only from
  1996 -- an older storm says there is nothing to match. Van Buren's list opens
  with 18-19 Feb 1921 (typically 18.0 in over 10 stations, 24.5 at Subiaco) and
  6-7 Jan 1988 (11.0 in over 19), the storm the motifs engine paired from snow
  depth on 2026-09-10; 9-10 Jan 2025 and 23-25 Jan 2026 each match 11-12 Storm
  Events Winter Storm reports. Kansas's opens with the 12-17 Mar 1924 blizzard
  (13.7 in typical over 86 stations, 29.0 at Hoxie), then Feb 1980 and the
  21-22 Feb 2013 blizzard (84 Winter Storm and 17 Heavy Snow reports).
  Descriptive, never tested. 570 tests.

- 2026-09-24: **Six places the reports printed a wrong or unstable number,
  fixed.** (1) trend's per-station Mann-Kendall statistics moved between
  identical runs, because DuckDB sums a year in parallel and tenths are not
  exact in floating point; sums are now rounded to 0.01 before any comparison,
  three multi-threaded runs agree, and Van Buren's regional titles and p are
  unchanged. (2) sweep quoted the rank-1 floor as "the smallest q this family
  could reach", m times too large; it now publishes both figures, as ocean
  does. The one sweep census in the ledger (Van Buren) had printed 0.011 where
  the best case is 1.4e-5, but its verdict, "reachable", was right, so no false
  "nothing could have been significant" ever went out. (3) The report called
  every q Benjamini-Hochberg; it now names each detector's own procedure, BY
  for sweep, ocean, stated and tracks. (4) scan titles quoted the share of
  units inside against outside as a relative risk -- "10.923x the local
  reporting rate" for 18 reports against 5.27 expected -- while the report's
  own legend called that column observed over expected. Relative risk is now
  the scan statistic's own, observed over expected inside against the same
  outside (about 3.5 there), and the share ratio is kept as `share_ratio`.
  (5) Tied q-values fell to station-name order, so motifs' lowest-p row ranked
  273rd; p now breaks the tie, in one shared ordering the summary no longer
  copies. (6) ocean decided naming on a q rounded to four places, so 0.05004
  would have been named; it now stores eight and prints four figures. All the
  areas carrying those detectors were re-scanned. 577 tests.

- 2026-09-24: **Nebraska confirms the rain question, narrowly.** Stated and
  pushed in 4052984 at 18:27 CDT before `fetch --state NE` ran (290 stations,
  no errors); then the registered command exactly, and nothing else. Autumn
  (SON) precipitation with North Atlantic MAM SST, same year: r -0.21 on 72
  stations, 1946-2025, one-sided p 0.034 (2,000 draws, so +/- about 0.004) --
  confirmed, at the weak end of the -0.2 to -0.3 stated for the record. Warm
  Atlantic springs do precede drier autumns in the central plains, but the rain
  link explains about 4 percent of the variance where the highs link explained
  about a fifth (Kansas r +0.45): the pattern warms autumn afternoons far more
  than it dries them. The window opens in 1946, and the finding says so.

- 2026-09-24: **The tornado detector is in the ledger at last, and says what
  its counts cannot.** tracks was built on 2026-09-11 but only ever run from
  scripts, so no report had carried it. Scanned for Van Buren (37 s): F1/EF1+
  tornadoes passed within 10 km of Van Buren on 19 separate days in 1950-2025
  against 6.2 the regional background expects (p 0.003, q 0.022, 100th
  percentile of the area), in both halves of the record (3.9 times expected
  before 1996, 2.4 since); a hotspot 4 km south of town (22 days against 6.1)
  and one at Sallisaw, OK (17 against 4.2, q 0.049). Against the population
  model the Van Buren excess is p 0.099: a tornado must damage something to be
  rated, and 75,000 people live in that window, so it is a place that is hit
  AND recorded more, and the ledger says it depends on the population term.
  Two loose ends closed. POP_ITER is now tested: the alternating population fit
  moves under 1e-4 from round three to forty on the real selection. And every
  count line now says that F-scale ratings before about 1975 were assigned
  later and run high, so the whole record set against the years since 1996
  overstates any decline in strong tornadoes; METHOD says why that reaches the
  count lines and not, to first order, the p-values. 579 tests.

- 2026-09-24: **Arkansas statewide tornado map.** tracks over all 75 counties
  (8,491 tracks, 210 s). One region stands out, just east and southeast of
  Little Rock, seen two ways. Against the smooth regional background the best
  window is 20 km around Scott: 59 separate days in 1950-2025 against 25.3
  expected (p 0.001, q 0.008), holdout-confirmed (chosen on 1950-1995, it holds
  27 against 13.7 in 1996-2025, p 0.003), but the population term explains it
  entirely (p 0.87; 151,612 people in the window). Against the population model
  the best window slides into open country 8 km east of Keo, 17 km away and
  overlapping: 52 days against 23.4, p 0.012, q 0.050, at the bar, 2.3 and 2.2
  times expected in the two halves. So that is the one place in the state that
  looks hit more rather than only recorded more -- just. The quietest ground is
  the mountains (Madison, Montgomery, Carroll) and Phillips County in the
  Delta; the deepest hole, 24 km west of Rover in the Ouachitas (9 days against
  32.6), is not named (q 0.083), and holes there are the least-verified thing
  tracks reports. Pulaski County's centroid sits at the state's 100th
  percentile. Barling, beside Fort Smith, carries a secondary window (49 days
  against 22.7).

- 2026-09-25: **Each tornado is set against its own decade's people.** The
  population term used the 2020 census for every year since 1950, so a 1955
  tornado was judged against suburbs built in the 1990s. `county_population`
  now holds every county's census count, 1900-2020: Forstall's 1900-1990 table
  (census.gov removed it about 2020 with no replacement; fetched from the
  Internet Archive's 2009 capture), then the 2000, 2010 and 2020 county files.
  Every national total matches the census exactly, and 2020 matches the tract
  map county by county. A track takes the census nearest its year (1995 takes
  1990, 1996 takes 2000, so no census straddles the era split), and each
  census is the 2020 tract map with every county scaled to its own count; a
  county with no count that year takes its state's ratio (Alaska, Puerto Rico,
  Virginia cities, four others; none in the Plains). The background model is
  identical to the last digit on Van Buren and Arkansas and in every
  background calibration row. The population model moved a little: the
  pre-1996 betas rose (Van Buren F1 0.62 to 0.71), because the old reports
  follow the people who were there more closely than today's. **Keo holds,
  narrowly**: 52 days against 23.2 expected (23.4 on the 2020 map), and at
  9,999 relocations p 0.0088 against 0.0112 on the 2020 map, q about 0.037.
  The ledger's 999-relocation run happens to draw p 0.014, q 0.058, just over
  the bar and within Monte Carlo error of 0.009 (see What's next). Scott
  stays explained by population (p 0.92). Calibration re-measured on 2,300
  fields and power on 400: at the chosen bandwidth every population-model rate
  still brackets 0.05 or sits under it; on fields that really follow
  population its deficit test reads 5.2 percent [3.6, 7.5] against 7.6 [5.6,
  10.3] on the 2020 map, an overlap too wide to call a fix; doubling the
  bandwidth is still anti-conservative for deficits (9.8 percent), as it was,
  and a town plant is found at the same rate by both models (36 and 35
  percent at three times). The half-bandwidth rows, measured under the rung rule
  for the first time, showed that METHOD's claim that the rule could only make
  them more conservative was asserted, not measured: the deficit test rose
  from 1.8 to 3.2 percent, still under 0.05. METHOD's Fort Smith example
  (4.5-fold) dated from the first build and could not be reproduced; it is
  re-measured with its definition stated. Windows now also say about how many
  people lived there in 1950. 586 tests.

- 2026-09-25: **Inside the county too, and Keo falls away.** The decade maps
  scaled the 2020 tract map county by county, so a county's growth moved
  back in time but where inside it its people lived did not. Now every census
  from 1990 is its own tract map: 1990 from each state's STF1A summary file
  (62,113 tracts at internal points, 830 MB fetched once), 2000 and 2010 from
  the centers-of-population files; every national total matches the census.
  The decades before 1990 carry the 1990 map back: counties scaled to their
  own counts, and inside each county a tract's share follows its 1990 people
  times the share of the housing around it already standing (the 2017-2021
  ACS's units by year built, `tract_housing`). Checked against censuses whose
  tracts are known (`tracks.backcast_check`, Arkansas, backcast from 2020):
  over the tenth of lattice centres that changed most, root mean square error
  0.654 with housing age, 0.670 with county counts alone, 0.783 for the 2020
  map as it stands at 1990 (0.426/0.440/0.508 at 2000, 0.378/0.383/0.396 at
  2010). Housing age wins at every horizon but by 1-6 percent; the real maps
  do most of the work. It moved exactly the finding the question was about.
  County scaling had shrunk all of Lonoke County uniformly, but its growth
  was Cabot's, so it emptied Keo's stable farm country: 5,870 people within
  the window in 1950 and 9,201 in 1990, where the real 1990 tracts hold
  13,024 and the backcast puts 15,487 in 1950. With those people back, Keo's
  expected storm days rise from 23.2 to 24.1 (52 seen), and at 9,999
  relocations p goes from 0.0088 to 0.023, q about 0.082: not named.
  Sallisaw's population-model window goes the same way (17 days against 4.4,
  p 0.020, q about 0.090; q 0.049 in the ledger two days ago). So the one
  Arkansas place that looked hit more rather than only recorded more, and its
  Van Buren counterpart, were both made by the population shortcut. The
  background model is again identical to the last digit, so Scott and Van
  Buren's 22 days against 6.1 stand as they were: places hit and recorded
  more. Recalibrated on 2,300 fields and power on 400 (the first attempt was
  stopped overnight when the machine ran short of memory; the runs themselves
  hold about 450 MB each). At the chosen bandwidth the population model's
  tests read 1.0, 4.4 and 4.0 percent; on fields that really follow
  population 1.2, 5.0 and 4.4, the best-centred set yet; a town plant is
  found at the same rate by both models (36 percent at three times). The
  background rows reproduced to the last digit again. 593 tests.

- 2026-09-26: **tracks and scan quoted the lone-test floor as the family's.**
  Reading the recalibration's "a title anywhere in the run" lines turned up
  the trap CLAUDE.md names: tracks' METHOD called a six-test title at 99
  relocations arithmetically impossible (it used the lone-test floor, q
  0.147) and blamed the few titles that appeared on families shrinking to two
  tests. A calibration family never shrinks; three tests at 0.01 together
  (or all six at 0.02) reach q 0.049, and 4 of 500 pop-truth fields did.
  `calibrate()` called 99-relocation runs vacuous for the same reason, and
  scan's METHOD called m / (n_sim + 1) "the best q anything can reach". Both
  now publish both floors, `p_floor_q` (every test at the floor, which gates
  `p_floor_blocks_title` and `title_reachable`) and `lone_floor_q`, as sweep
  and ocean already did. No published title changed: every real run's floors
  were already under 0.05 either way. 593 tests.

- 2026-09-26: **Oklahoma statewide tornado map, and Moore.** tracks over all 77
  counties (11,726 tracks, 5,857 storm blocks, 328 s), on the within-county
  population maps. Against the regional background the best window is 10 km
  around a point 5 km west of Oklahoma City: 47 separate days in 1950-2025
  against 12.9 expected (p 0.001, q 0.008), 4.4 and 2.7 times expected in the
  two halves, holdout-confirmed; 321,430 people live in it and the population
  model explains it entirely (p 1.0). A secondary window takes in the Moore
  corridor (25 days within 14 km of 6 km east of Newcastle, against 5.8).
  Against the population model the best window is 6 km south of Blackwell (31
  days against 10.5, p 0.014, q 0.058), but 27 of the 31 fall before 1996 (4.3
  times expected, then 0.9): the old-coordinate pattern, and on the bar. The
  deficits (north of Gate, the Wichita Mountains) are not named. Moore itself,
  in a Moore-centred pass that is not a fair test (it was chosen for being
  hit): EF2+ tornadoes passed within 10 km on 9 separate days since 1996
  against 1.3 expected from the background and 1.8 with population, and that
  area's population-model sweep names the Moore corridor (F1+ within 14 km on
  25 days in 1996-2025 against 7.6, p 0.005, q 0.025), the modern half where
  the coordinates are good. Statewide it is not the top population-model
  window; Blackwell, an old-record excess, outranks it.

## What survived, and what did not
*Numbers below are after the 2026-09-05 audit recalibrated trend and seasonality.
Several claims from before it did not survive; they are listed so the change is
visible rather than quietly overwritten.*

- **Nights are warming, and it is the most durable result here.** Arkansas annual
  mean daily low rose 0.2 C per decade, q 0.003, 44 of 50 start-year windows
  agreeing, holdout confirmed. Van Buren agrees at q 0.003 with 8 of 8 windows.
  This has now survived a wrong composite window, an anti-conservative bootstrap,
  a coherence-denominator bug and a full recalibration.
- **Precipitation is up locally but not provably statewide.** Van Buren annual
  precipitation rose about 17 percent (1990 onward against before), q 0.019, 27 of
  28 stations agreeing; 1-inch rain days rose 0.7 per decade, q 0.019; frost days
  fell 2.1 per decade, q 0.029. Statewide Arkansas lands at q 0.0525 for both
  precipitation and 1-inch rain days: all 60 of 60 windows agree on the direction,
  so the sign is solid, but the significance was resting on the bootstrap the audit
  corrected. Oklahoma reaches nothing significant on trend at all, though 59 of 64
  windows agree precipitation is rising there too.
- **One county-level storm-timing finding is real.** Woodruff County, Arkansas gets
  fewer flood days than its neighbours within 200 km in early April, q 0.010,
  holdout confirmed. It was suppressed until the audit: the title gate required
  q <= 0.05, but at 2000 permutations the p floor capped the best attainable q at
  0.054 over 216 tests, so no seasonality finding could ever be named.
- **Everything else in seasonality is nothing.** 227 Oklahoma tests and 216
  Arkansas tests produce one named finding between them. A power probe confirms the
  detector finds a planted 15-day shift reliably, so this is an answer, not a
  failure to look.
- **Daytime highs and 100 F days show no coherent direction anywhere.** Nights warm
  while afternoons do not, which is the documented Southeast warming hole, reached
  from raw station files without being told to look for it.

## What the engines found on real data, and what they did not
*Van Buren, 2026-09-10. 1,157 tests across the three engines; six cleared
q 0.05, all from scan; none survived review.*

- **Every significant scan cluster was bookkeeping.** Measured thunderstorm
  wind at 10.9 times the local rate in one cell is the Fort Smith airport ASOS:
  19 of its 20 rows are the airport's own sensor, and all thunderstorm wind in
  that cell is at expectation (41 against 38.6). A tornado excess at the
  Adair/Washington/Crawford corner is five tornadoes, each filed in two or three
  county pieces; counted as whole paths, five within six miles in 31 years is
  ordinary, and it did not repeat on 2011 onward alone (p 0.24). A tornado
  deficit near Ozark is a town, and its title is false: two F1+ tornadoes
  began within 10 km of its centre. "No floods in Sequoyah County 2019-2021" is
  a place with no river gauge.
- **sweep and motifs named nothing.** sweep's best q was 0.11; it re-found the
  known nightly warming and wetter years but could not declare either (q 0.22
  and 0.70). Its top result by p was an observation-time artifact, and
  Benjamini-Yekutieli is what kept it from being titled; under BH, 17 series
  would have been. motifs sat at its own null: 360 tests, lowest q 0.816.
- **Real but not significant, and new because nothing else reads them:** two
  stations' snow-depth motifs independently pair the Jan 1988 and Jan 2000
  storms; Fort Smith's 2011-2012 wind year was missing its usual spring gust
  peak, traced 90 km away at Drake Field too.
- **What the user asked for, and why the engines could not answer it.** Repeat
  tornado strikes need whole tracks counted against land area with a population
  control; scan by design only asks which of two places one storm treated
  differently. Snow storms were invisible: every winter Storm Events row here is
  a zone row with no location (239 Winter Storm rows, all skipped), no winter
  (DJF) snow series was tested, and motifs misses multi-day events -- snow trends
  now have their own detector (2026-09-24); storms are next. Lightning cannot be
  answered from this data: 39 reports in 30 years, logged only on damage.
- **Lead, not finding** (a reviewer's own track count, no engine): Van Buren is
  in the top 3 percent of the area for distinct F1+ tornadoes within six miles,
  9 since 1996 and 17 since 1950 -- which is also where the buildings are, and a
  tornado must damage something to be rated.

## What's next
1. **tracks: a title within Monte Carlo error of the bar.** Keo sat on the bar
   for a day (p 0.014 at the shipped 999 relocations, 0.0088 at 9,999) before
   within-county population moved it clearly off (see What's done), but nothing
   stops the next knife-edge window from being named or dismissed by its seed.
   A test whose p lies within a few standard errors of the title cut should be
   run deeper first; a sequential Monte Carlo that stops on exceedances
   (Besag-Clifford) keeps the p exact. Also open: the decades before 1990 lean
   on housing that survived to about 2019, so where old farmhouses were
   abandoned or town cores cleared they place too few people; and tracks has
   been scanned only for Van Buren, Arkansas and Oklahoma.
2. **Snow where no composite reaches the present.** Trends and storms are done
   (see What's done). Van Buren and Washington cannot build a snow composite
   ending in the latest year, because most stations' snow records stop covering
   in 2010; a window allowed to end earlier would give them a trend over the
   years their stations do cover, labelled as ending there.
3. **What still misleads the reader:** `_wind_stations` cannot see the
   Oklahoma Mesonet, so a measured-wind excess there reads as weather; and the
   break screen misses observation-time changes that alter variability without
   moving the mean. (The rest of this item was fixed on 2026-09-24; see What's
   done.)
4. **motifs is nearly deaf.** Conservative (0.006 under the null) but it finds
   an 8-sigma 5-day spike 6 percent of the time, flat in the spike's size.
   Profile short windows at full resolution rather than after downsampling to
   6,000 points, and add stumpy's non-normalised mode so amplitude counts.
5. **sweep traded power for its guarantee.** Benjamini-Yekutieli took its
   null discoveries from 0.106 to 0 of 500, and a July-only trend of 1.2 C per
   decade is now found a third of the time. A dependence-aware procedure that
   is less conservative than BY (a resampling-based FDR over the whole family)
   would recover some power without giving up the guarantee.
6. The anomaly detector is still descriptive only (459 findings for Van Buren)
   and the largest part of the report. Decide whether it earns its space or
   should collapse to a per-station table; motifs overlaps it once it can see
   amplitude.
7. The `station-break` tag fires on a break anywhere in the record, which is
   right for a record comparison but blunt. Distinguish a break inside the
   recent window from one decades earlier.
8. **The autumn nights-ocean link is confirmed outside the search, and it is
   not Gulf humidity in the south.** Named by search in Van Buren, replicated
   in Oklahoma, confirmed as stated questions in Kansas and South Dakota,
   absent in Washington, a hint in North Dakota; in the three south-central
   areas days warm with the nights.
   Its North Atlantic companion -- warm Atlantic springs, drier and sunnier
   southern-plains autumns -- is confirmed in Kansas too. What remains:
   **(a) Where it stops -- north of South Dakota, if anywhere.** Confirmed at
   +0.42 in Kansas and +0.38 in South Dakota; only North Dakota's weaker hint,
   at a shifted lag, suggests an edge, and North Dakota is scanned, so it
   cannot be asked again. Whether the pattern changes character northward
   matters more now than where it ends; see (c).
   **(b) What the North Atlantic link is.** Highs move nearly three times as
   far as lows, and Oklahoma's autumn rain falls with the Atlantic (r -0.33,
   p 0.052, unnamed). If this is the Atlantic's multidecadal phase drying
   southern-plains autumns, SON precipitation should fall with it wherever
   the highs rise -- a stated question for the next new area. Detrending damps
   a 60-70 year swing, so any AMO-shaped link here is a floor, not an estimate.
   Stated for Nebraska on 2026-09-24 and confirmed narrowly (r -0.21, p 0.034):
   the pattern dries central-plains autumns a little and warms them a lot.
   **(c) Does the mechanism change northward?** Oklahoma and Kansas warm days
   and nights together; South Dakota's short paired panel leans toward nights
   alone (range r -0.20, p 0.21, 1986-2025). A longer paired panel there, or
   the range asked as a stated question in a new northern area, would say
   whether moisture takes over where the air-mass pattern fades.
   **(d) Kansas and South Dakota are open now.** Their stated answers are
   recorded, so a full scan of either is exploration again, and none of it can
   change those rows.
9. More sources: SPC reports with lat/lon, IEM Local Storm Reports and the
   VTEC warning archive for the near-real-time side.
10. County polygons instead of centroid radii; Connecticut counties and Puerto
   Rico in the gazetteer. (Retired NWS zones are handled: the CZ_NAME fallback
   was built in the 2026-09-05 audit fixes and unmapped rows are now counted.)
11. A second area, to see what the pipeline does somewhere it was not tuned.

## What's blocked
Nothing.

## Decisions worth remembering
<!-- Append-only, newest first, dated. Record what you REJECTED and why -- that
     is the part that stops an idea being silently retried in six months. -->
- 2026-12-14: **DuckDB 2.0.1, fixed rather than pinned below 2.** Three
  breaks: `x -> ...` lambdas are off by default (now `lambda x: ...`, valid
  since 1.3), an unread `fetchone()` result blocks `register()` and
  `create_function()` (now `con.complete()` first, so the floor is 2.0), and
  Storm Events needs `parallel=false` because narratives hold quoted line
  breaks. Checked by loading every cached raw file under 1.5.6 and 2.0.1:
  events, event_counties, tornado_tracks and zone_counties came out
  identical, row for row. The single-threaded read made the nationwide
  Storm Events load 7% slower (134 s to 144 s). Rejected: pinning
  `duckdb<2`, which only defers the same work to DuckDB 2.1, where the old
  lambda syntax is removed outright.
- 2026-09-24: **Stated before Nebraska was fetched: does autumn rain fall when
  the North Atlantic's spring is warm?** Nebraska has no station data in the
  store and no finding of any kind, so nothing below was chosen by looking at
  it. The question tests the mechanism behind a confirmed link: Oklahoma's
  autumn highs rise with North Atlantic spring SST (named) and Kansas confirmed
  it as a stated question, with highs moving about three times as far as lows,
  which reads like drier, sunnier autumns. If that is the mechanism, autumn rain
  should fall with the same basin at the same lag. Nebraska sits beside Kansas in
  the central plains, where warm Atlantic phases go with drought, and has 121
  rain stations spanning 1960-2020. Run exactly this, and nothing else on
  Nebraska until the answer is recorded: `wxledger fetch --state NE`, then
  `wxledger scan --state NE --detectors stated --ask
  prcp_total_SON:north_atlantic:MAM:-` (default --min-years 30, stated as of
  277672b).
  **Q.** Nebraska autumn (SON) precipitation FALLS with North Atlantic MAM SST,
  same year.
  **Rule.** Ocean's composite and null at that one lag, one-sided in the stated
  direction; a family of one, so confirmed when one-sided p <= 0.05 with r
  negative. Expected r, stated for the record and not tested: about -0.2 to -0.3
  (Oklahoma's autumn rain reached r -0.33 at a lag its search chose, so likely
  inflated), where one stated question's measured power is about 0.5 to 0.8: a
  miss reads "not demonstrated", never "absent". There is no day-night split for
  a precipitation question.
  **What each outcome means.** Confirmed: warm Atlantic springs precede drier
  autumns in the central plains, and the highs link is at least partly a dry,
  sunny-autumn pattern rather than warm air alone. Not confirmed: the highs link
  stands, but whether it works through rain stays open.
  **Rejected.** The autumn lag Oklahoma's rain search chose (SON same year): it
  was picked from eight, and it is not the lag of the link being explained.
  Asking the highs link again as a second question: it is already confirmed in
  Kansas, and a family of two would cut this question's power from about 0.83
  to 0.70 at r 0.33. Kansas or Oklahoma themselves: their data are already
  fetched, so a question put to them now would not be stated beforehand.
- 2026-09-24: **Stated before South Dakota was fetched: one question, one rule.**
  South Dakota has no station data in the store and no finding of any kind, so
  nothing below was chosen by looking at it. The question is where the autumn
  nights-Gulf link fades: confirmed in Kansas (38.6 N, r +0.42), a hint in North
  Dakota (47.5 N, about +0.25 at this lag on a 12-station panel), and South
  Dakota (44.4 N) between them on the same plains transect. Run exactly this,
  and nothing else on South Dakota until the answer is recorded:
  `wxledger fetch --state SD`, then `wxledger scan --state SD --detectors
  stated --ask tmin_mean_SON:gulf_of_mexico:SON:+` (default --min-years 30,
  stated as of 7830f64).
  **Q.** South Dakota autumn (SON) mean daily low rises with Gulf of Mexico SON
  SST, same year: the basin and lag Van Buren, Oklahoma and Kansas share.
  **Rule.** Ocean's composite and null at that one lag, one-sided; a family of
  one, so confirmed when one-sided p <= 0.05 with r positive. Expected r from
  the transect, stated for the record and not tested: about +0.23 to +0.31,
  where the measured power of one stated question is about 0.5 to 0.8 -- so a
  miss happens about one time in three even if the link is there at +0.25, and
  reads "not demonstrated", never "absent". If South Dakota cannot answer, the
  question is not asked rather than failed. Read beside it and never tested:
  the day-night split, where Oklahoma and Kansas predict a flat range.
  **What each outcome means.** Confirmed: the pattern reaches about 44 N,
  Nebraska lies between two confirmed states, and with North Dakota's weak
  hint just beyond, the fade is gradual across the northern plains rather than
  an edge. Not confirmed: the link is not demonstrated at 44 N -- either it
  fades out between Kansas and South Dakota or it is too weak there for this
  test -- and Nebraska, stated the same way, is the next run to bracket it.
  **Rejected.** Nebraska first: at an expected r of about +0.35 it would almost
  surely confirm and leave the question where it is, so placing the fade would
  take two runs where South Dakota most likely takes one. Asking North
  Dakota's summer lag beside the autumn one: a lag shift northward is its own
  question, and as a family of two it would cut this question's power from
  about 0.83 to 0.70 at r 0.33. A combined Nebraska and South Dakota panel,
  which would blur the very latitude being placed.
- 2026-09-23: **Stated before Kansas was fetched: two questions and one rule.**
  Kansas has no station data in the store and no finding of any kind, so
  nothing below was chosen by looking at it. It sits between Oklahoma, where
  both links were named, and North Dakota, where the first was only a hint: one
  state that tests both how far the south-central autumn pattern reaches and
  whether Oklahoma's North Atlantic lead is more than one state's. Run exactly
  this, and nothing else on Kansas until the answer is recorded:
  `wxledger fetch --state KS`, then `wxledger scan --state KS --detectors
  stated --ask tmin_mean_SON:gulf_of_mexico:SON:+ --ask
  tmax_mean_SON:north_atlantic:MAM:+` (default --min-years 30, stated as of
  007e24f).
  **Q1.** Kansas autumn (SON) mean daily low rises with Gulf of Mexico SON SST,
  same year: the basin and lag Van Buren and Oklahoma both named.
  **Q2.** Kansas autumn (SON) mean daily high rises with North Atlantic MAM SST,
  same year: Oklahoma's strongest named row, never asked anywhere else.
  **Rule.** Each is ocean's composite and null at one lag, one-sided; the two
  are one BY family, and a question is confirmed when q <= 0.05 in the stated
  direction -- one-sided p <= 0.017 for one alone, or <= 0.033 for both.
  Measured power at that bar, one alone: 0.32 / 0.70 / 0.93 at a true r near
  0.23 / 0.33 / 0.45, so a miss at r near 0.3 happens about a third of the time
  and reads "not demonstrated", never "absent". A question Kansas cannot
  answer is not asked rather than failed; a correlation the other way is a
  failure to confirm. Read beside them and never tested: each question's
  day-night split, where Oklahoma predicts a flat range for Q1 and a widening
  one for Q2.
  **What each outcome means.** Q1 confirmed: the autumn pattern reaches about
  38.5 N, and with North Dakota's weaker hint at another lag, the working
  reading becomes a southern-plains pattern fading northward. Q1 not
  confirmed: it stops between Oklahoma and Kansas, or is weaker there than
  this test can see. Q2 confirmed: the North Atlantic link is regional, not one
  state's search result. Q2 not confirmed: Oklahoma's row stays a lead.
  **Rejected.** Running ocean's full scan on Kansas first, whose family would
  contain both questions and whose answer would be read after looking.
  Two-sided tests, when two areas already fix the sign. Asking the range as a
  third tested question: Oklahoma only described it, and a third test would
  dilute two that have reasons behind them.
- 2026-09-12: **Seasonal questions are ALL four seasons for every series, never
  summer alone.** The annual summer result is what prompted asking; adding only
  summer would have chosen the test after seeing where the data pointed, which
  makes its p meaningless and is the leading this project exists to avoid. Every
  season of every series joins the family and is paid for. The autumn findings,
  which nobody went looking for, are the part of the result this rule protects.
- 2026-09-12: **ocean's null is adaptive, discard-and-redraw.** Rejected keeping
  6,000 fixed draws: at the seasonal family size a lone genuine link could never
  be named. Rejected topping up an existing sample until it looks resolved,
  which makes the p depend on the decision to keep sampling. Same rule sweep
  already follows.
- 2026-09-12: **ocean detrends both sides and tests only the departures.**
  Rejected testing the raw correlation: two warming series co-trend by
  construction, so the answer is near 1 and means nothing, while looking
  exactly like a mechanism. Rejected a high-pass filter, which would also
  remove the multidecadal band where a real basin signal lives; linear only,
  at the measured cost that a swing as long as the record keeps as little as
  63 per cent of its amplitude. Rejected AAFT surrogates of the raw series:
  a trend is not periodic, so phase randomisation of a trending series yields
  surrogates with no trend and a null that is too easy to beat.
- 2026-09-12: **One phase screen per draw, shared across a basin's seasons.**
  Rejected an independent surrogate per lag candidate: the eight candidates are
  one basin sliced four ways and shifted, so they are strongly correlated, and
  a maximum over eight independent null draws sits far above a maximum over
  eight correlated ones. Measured mean p 0.60 where a calibrated null gives
  0.50. Shared phases leave every cross-spectrum untouched. Uses the plain
  Fourier surrogate, not the amplitude-adjusted one, because rank-mapping each
  channel back onto its own marginal is what would break that cross-structure.
- 2026-09-12: **ocean is a separate detector, not a covariate bolted into
  trend and sweep.** The earlier note here proposed the latter. Rejected on
  contact: trend and sweep are 61 KB and 83 KB, the covariate question needs
  its own null and its own family for FDR, and mixing it into either would
  have made two already-audited calibrations depend on a third.
- 2026-09-11: **`sst_grid` stores absolute SST; the baseline lives in the
  query.** Rejected storing anomalies: an anomaly is only meaningful against a
  stated reference, and a table of them inherits whatever baseline the file's
  author picked, which then propagates into findings unlabelled. Anomalies are
  computed per cell against that cell's own calendar-month mean. Rejected the
  box mean minus one box-wide number, which folds the seasonal cycle into the
  departure, and rejected an unweighted cell mean, which is 4.5 C wrong
  globally because polar cells are the most numerous and the smallest.
- 2026-09-11: **ERSST comes from the ASCII edition, not netCDF.** Same field
  either way; netCDF would add xarray and netCDF4 to the core import for an
  89 x 180 grid that numpy parses in one line. Rejected also pulling a
  ready-made index series (Nino 3.4 from PSL, the NCEI global ocean CSV): the
  grid gives every box including the Gulf of Mexico, and a prepackaged index
  would have fixed someone else's region and baseline for us. The cost is a
  200 MB one-time download, which is why `fetch --sst` is opt-in.
- 2026-09-11: **`_ArrowStream` moved from area.py to `store.ArrowStream`.**
  It is the store's half of the no-pyarrow bridge, and ersst.py needed it too;
  a private cross-module import would have been the alternative.
- 2026-09-10: **sweep uses Benjamini-Yekutieli, not Hochberg.** Its family tests
  both tails of every statistic, which is negative dependence, and BH's guarantee
  needs positive. Under BH, 0.106 of null draws produced a discovery; under BY,
  0 of 500. Rejected the builder's defence that clumped false discoveries are
  what a family-wise reading of FDR must expect: under a global null the
  false-discovery rate and the chance of any rejection are the same number.
  Each detector now declares its own `FDR`, the CLI reads it, and the sweep's
  within-run title gate calls `fdr.adjust` with the same constant.
- 2026-09-10: **All three engines are in the default `--detectors`.** Rejected
  making them opt-in: an engine a person has to ask for only answers questions
  that person already had, which is the thing this project exists to avoid.
  They cost minutes; `--detectors records,anomaly,seasonality,trend` is the
  quick path.
- 2026-09-04: **Station homogeneity screen before trusting a step.** The
  first review found the strongest records finding (Ozark 101 lows to 6
  highs, 1985 to 1994) was a 2 C TMIN step after a nine-month gap in 1984,
  Drake Field's 110 to 21 was a 1 C TMAX step around 2020, and Subiaco 2001,
  Sallisaw 2009 to 2014, Wister 2015 and Webbers Falls 2002 all carry steps
  against their neighbours. `homogeneity.py` compares each station with its
  nearest long-record neighbours and writes `station_breaks`; findings whose
  window straddles a break are tagged, not counted. Rejected relying on the
  Fort Smith caveat text alone.
- 2026-09-04: **Seasonality baseline is a neighbour ring, on distinct storm
  days.** Other counties whose centroid lies within 200 km, limited to the
  states already loaded, and events collapsed to one row per county and day.
  Rejected the pooled two-state baseline: Oklahoma supplied 69 percent of it
  and its later hail season made every Arkansas county "peak earlier".
  Rejected raw rows: one Sebastian County flood logged eleven times produced a
  q of 0.0075.
- 2026-09-04: **Seasonality holdout is sign agreement plus a second-half
  permutation p below 0.1.** Rejected sign-only: it agrees under the null half
  the time, and 78 percent of findings with q above 0.1 were "confirmed".
- 2026-09-04: **Records are tested on episodes, not days.** Consecutive record
  days from one spell count once in the binomial; day counts stay as the
  effect size. The years-before-candidate count must reach the minimum, not
  the total years on the date. One pooled regional finding per window with a
  season split; a station whose window ended more than five years before the
  area's latest year is descriptive only. Rejected per-station tests for
  closed stations: they reproduce the regional decade curve.
- 2026-09-04: **Anomaly lead events pass a neighbour-gap screen** (5 C against
  at least three stations the same day), multi-day return periods count
  distinct years, ranking is by return period then absolute anomaly, and the
  absolute extremes are listed beside the standardized ones. Rejected z-only
  ranking: "coldest days" came out as rainy July afternoons.
- 2026-09-04: **New trend detector.** Annual precipitation, mean temperature
  and threshold-day counts with Theil-Sen slope, Mann-Kendall p, a two-segment
  changepoint and a neighbour-coherence count. The area is about 19 percent
  wetter since 1990 at four stations and the ledger could not say so.
- 2026-09-04: **Report renders per detector; the summary lists tested findings
  only.** Rejected the generic JSON walker: 64 percent of 1.3 MB was 420
  identical anomaly blocks.
- 2026-09-04: **DuckDB reads the raw gz files directly; no Parquet
  intermediate.** The plan said Parquet partitioned by station and year.
  DuckDB's read_csv takes the .csv.gz straight from the cache, so a second
  copy buys nothing at this scale. Revisit when nationwide, where Parquet
  partitions make backfills resumable.
- 2026-09-04: **daily_obs has no primary key; events does.** A key index on
  two billion observation rows would not fit in RAM, so loaders delete a
  station's rows and re-insert in one transaction. Events are two million
  rows and keep (source, source_id) with INSERT OR REPLACE.
- 2026-09-04: **Holdout split is 1900 to 2000 against 2001 onward.** GHCN-Daily
  has no Fort Smith data before October 1900; the June 1882 start belongs to
  the ACIS threaded record, which is not a planned source yet. Rejected 1882
  as the split start.
- 2026-09-04: **Area-scoped loading.** `fetch` takes a city plus radius, a
  county, or a state and loads only that; the store accumulates across areas.
  Rejected nationwide-first: two billion station rows before the first scan
  is days of download for no gain, and GHCN ships per-station files so area
  loads are cheap. Storm Events ships as nationwide yearly CSVs, so events
  get cached nationwide anyway and filtered at load time.
- 2026-09-04: **Two-half design.** The program generates candidates; a separate
  review pass, agents each trying to refute a candidate, decides what is real.
  Rejected "let the scanner decide": with thousands of tests its raw output is
  mostly noise.
- 2026-09-04: **DuckDB over pandas.** Eventual target is every US event and
  every US station, roughly 2 billion daily rows, on a 32 GB machine. Rejected
  pandas-in-memory: fine for one station, a rewrite at nationwide.
- 2026-09-04: **Unified event table from the first commit.** Rejected one table
  per source: the point is cross-source queries at a point, and the same event
  arrives from up to three sources.
- 2026-09-04: **Location is a parameter.** Rejected hardcoding Fort Smith or
  Crawford County anywhere, even for the first pass.
- 2026-09-04: **Python 3.12.** The template's middle choice, kept as the
  floor. Not forced by any dependency: the lock shows numba and llvmlite ship
  identical wheels for 3.12 and 3.13, and xclim and stumpy are pure Python.
  3.13 is viable; move if a reason appears. Not installed locally; uv
  downloads its own managed build.
