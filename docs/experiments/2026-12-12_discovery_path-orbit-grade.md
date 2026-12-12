---
date: 2026-12-12
line: discovery
arm: path-orbit-grade
status: completed
result: "39589/90 resolved−repeat RR25 −.000001 [−.001328,+.001325] on 18,038 supplied, +.001584 [−.004716,+.007883] on mixed historical 845. Joint −.00568 historical. Mixed activation joint +.01308 [−.00460,+.03077]."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/path_orbit_grade.py
scratch: data/tmp/discovery_event_grade_20261212/path_orbit/
---

## 2026-12-12 · Does multiplicity explain the heavy errors?

Search for path-orbit and yield-grade found the [trial](2026-12-12_discovery_path-orbit.md), [39431 count correction](2026-12-12_discovery_path-multiplicity.md), [39347 activation](2026-12-12_discovery_path-opportunity.md) and [39268–69 inventory projection](2026-12-12_discovery_yield-grade.md). Use the frozen event-grade procedure on the already issued 39574 receiver and historical, 39564 fit f115f330. Primary resolved vs repeat. Honor all twelve declared contrasts. Expect +.006 supplied, .786 with public, historical .555 with public, greatest benefit on above-median multiplicity and +.028 on heavy. Compare resolved, exponent-only, square-root, erased, mixed activation and public-trained arms at fixed offsets. Verify reissue against repeat from 39313–14. No protected labels or raw evaluation.

For each reached answer take the strongest non-answer rival of the 39313 repeat model at both transfer and public offsets. Measure total paths minus distinct unshifted inventory counts and their ratio, preferably on combined K1 and K2 support, plus K2 separately on the signed earlier projection. Compare mass and count changes by the sign of the opportunity difference. Distinguish heavy550_notwin historical and same-coverage pairs. Because choosing the old strongest rival favors the old policy, also compare all historical competitors where feasible. No threshold searches or parameter changes.

Only CPU via cpujob. Primary grades 2 CPUs 4 GiB 53s per role, expected 15–24 CPU-s and 3.2 GiB mapped RSS, 1.3 GiB anonymous vs 39451–52 14s and ~1.2 anonymous minimum. Supplementary diagnostic and fixtures 2 CPUs 5 GiB 52s per role and 3 GiB 35s fixtures. Expected 12–20 CPU-s per diagnostic and 4–8 fixtures, 3 GiB and .7 GiB RSS vs 39320/21 8–10s and .8–1 GiB anonymous. Reuse previous fixed projections and signed count releases, with no new persistent data.

### 2026-12-12 · 39589/90 locked results

[Supplied](../../data/tmp/discovery_event_grade_20261212/path_orbit/receiver/grade.json) pin 7e584d2e7a323ecb3018a1cfa74177900713cd723022420b5b570af77b72df63, [historical](../../data/tmp/discovery_event_grade_20261212/path_orbit/historical/grade.json) e2fcd3010aaa589fdf3d5e2bac7dcefe67297bfbfb669b5ef18fc6ebe3ae9b79. Both issues predate grading. Fixed offered drawings, common corrections at both offsets and unchanged outside odds. Exposed historical mixture weights members .85 and masked C3 .15. Other subgroup averages and NLL use ordinary per-owner means. These panels measure ranking on retained menus. See [39598–99](2026-12-12_discovery_observed-orbit.md) for different upstream coverage. No leaderboard inference.

| Reader | Supplied | Supplied joint | Historical | Historical joint | Historical joint NLL |
|---|---:|---:|---:|---:|---:|
| Repeat | .741944 | .778920 | .267572 | .537477 | 3.466 |
| Square-root | .740901 | .778651 | .275430 | .536761 | 3.438 |
| Learned powers | .741503 | .779110 | .271911 | .532650 | 3.467 |
| Powers plus count marks (resolved) | .741943 | .779467 | .269156 | .531797 | 3.504 |
| Count marks trained with catalogue offsets | .740826 | .779669 | .265224 | .531801 | 3.468 |
| Resolved with shared activation integrated (mixed) | .740316 | .777443 | .266882 | .550560 | 3.219 |

The +.006 and +.018 predictions exceeded the upper simultaneous 95% paired family bounds. Resolved−repeat with joint offsets +.000548 [−.000633,+.001728] supplied and −.005680 [−.015878,+.004518] historical. Without offsets from catalogue sources, 109 top choices rescued and 115 lost supplied, 10 rescued and 2 lost historical. Resolved−powers +.000440 [−.000771,+.001650] and −.002754 [−.009722,+.004213]. Erasing both powers and count marks at the resolved weights reduced RR by .000278 and .000487. Same K1 peak support AUC .811295→.811386 over 70,096 supplied pairs, .672801→.674784 over 10,437 historical. Exact K1 aliases Δ−.00173 and −.00477.

Historical masked C3 .31400→.32009, joint .24908→.25222. Mixed joint .24869. Its gains concentrate on C1 .64042→.71318 and C2 .58390→.59444. Mixed joint on supplied loses .00148 [−.00328,+.00032]. Neither mixed nor count treatment shows a reliable average gain across both menus.

### 2026-12-12 · 39646 and 39649–50, fixed competitors

[Supplement](../../scripts/discovery/path_orbit_grade.py) db7d31ed runs via `python -m scripts.discovery.path_orbit_grade ROLE`. Reopening the frozen 39313–14 repeat showed nondeterministic differences up to .012457 on supplied and .000406 historical. No resulting top-25 order or answer rank changed. Take the old strongest nonanswer on the original tie rule. Exclude outside and singleton menus. K1+K2 paths minus distinct unshifted inventories defines excess. Sum 1/m over routes of multiplicity m to recover the exact distinct count from signed projections. The union of compared drawings covered 11,296,026 paths and 7,146,270 distinct products on 91,675 supplied drawings, 10,156,488 and 4,217,402 on 32,267 historical.

| Answer excess vs old transfer rival | Owners | Resolved−repeat RR25 | Resolved−powers RR25 | Resolved−powers margin | Square-root−repeat RR25 |
|---|---:|---:|---:|---:|---:|
| Supplied, fewer | 7,338 | +.00054 | +.00243 | +.0218 | −.00169 |
| Supplied, equal | 2,468 | −.00156 | −.00133 | +.0007 | −.00392 |
| Supplied, more | 7,037 | −.00002 | −.00095 | −.0359 | +.00046 |
| Historical, fewer | 310 | +.00402 | +.00326 | +.0735 | −.00772 |
| Historical, equal | 104 | +.00371 | −.00065 | +.0023 | −.00918 |
| Historical, more | 378 | +.00078 | −.00750 | −.1367 | +.02416 |
| Heavy historical, more | 45 | +.00024 | −.03450 | −.3376 | +.06516 |

The projected K2-only subset covers 15,805 of 16,843 supplied and all 792 historical rivals. Resolved−powers among answers with more K2 excess −.00119 and −.00758. Using the full path/distinct ratio instead, −.00100 and −.00655. Above the median answer ratio 1.565 supplied and 1.763 historical, resolved−repeat +.00004 and −.00041. With all 31,650 historical alternatives, owner-balanced AUC resolved−powers −.00558 on more and +.00390 on fewer. With identical K1 coverage −.00283 and +.00981. The mark comparison includes refitting the rates and powers. It cannot assign this effect exclusively to count marks. On historical higher-excess pairs, erasing all count effects from the fitted resolved model actually increases log loss by .01353.

On 79 heavy historical owners repeat joint .53298, square-root .55793, powers .53929, resolved .53191, catalogue-trained .52554, mixed .59357. Mixed added six firsts. Joint NLL 3.328→2.575. Mixed−repeat Δ+.06058 [−.01278,+.13394] over four contrasts in that cell. When comparing to the old joint rival, the higher-excess 43 explain five of those six firsts and gain .10181. Across the 385 higher-excess historical menus Δ+.02430 [+.00161,+.04699] vs −.00450 on the 292 lower. Supplied higher-excess n=6,992 Δ−.00189 [−.00446,+.00068]. Subgroup bands cover four comparisons within a cell only. Selecting competitors by old scores can advantage alternatives. Across all historical rivals mixed joint reduces mean margin 10.478→8.842 and pair log loss .510→.466, but AUC .87333→.87259. This points to a change in confidence with shared activity, with weak evidence for better discrimination. The results caution against treating the heavy subset as a basis for a serving switch.

Primary jobs used 14.13/12.74 CPU-s, 3.06/2.46 GiB RSS and 1.23/1.10 anonymous. [Four tests](../../tests/test_discovery_path_orbit_grade.py) passed in 4.30s, .51 GiB anonymous. Supplement 11.16/10.49 CPU-s, 1.55/2.36 GiB RSS, .94/1.08 GiB anonymous. The signed axes and compressed counts suffice, so no K2 event payload or new cache was needed.
