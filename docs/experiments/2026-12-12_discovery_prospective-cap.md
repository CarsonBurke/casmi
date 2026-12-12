---
date: 2026-12-12
line: discovery
arm: prospective-cap
status: completed
result: "40207, 40216. Current same-formula errors 171 history and 265 prospective. Measured product sets differ from winner on 152 and 236. Best positive intervention weight per query rescues only 13 and 52."
topics: architecture, inverse, eval-protocol, dev-panels
code: scripts/discovery/prospective_cap*.py
scratch: data/tmp/discovery_prospective_probes_20261212/
---

## 2026-12-12 · Information available when the correct drawing is present

Searches for perfect conditional, indistinguishable, path alias, chemical prior and public offsets found [38882/3 binary alias](2026-12-12_discovery_cleavage-alias.md), [39784 trajectory alias](2026-12-12_discovery_trajectory-site-alias.md), [39838 isotope outcomes](2026-12-12_discovery_path-isotope.md), [39925 precision](2026-12-12_discovery_prospective-precision.md) and [40072/73 paired acquisition](2026-12-12_discovery_prospective-probes.md). Next diagnostic for [measured contrasts](../ideas/measured-contrast-probes.md). Follow through every exposed error of the same 39151 products menus to separate a scalar decision bottleneck, a prior gap and a measurement bottleneck. Keep missing responses in denominator. No new gradeable interventions. Everything conditional on retained labels is descriptive. Never use the reserve or test observations.

First calculate paired intervals for all existing cells with shared family draws across interventions. Reproduce original scores and historic grade. No additional candidate issuance. Examine how often an oracle can correct a wrong first by choosing among the registered interventions at their fixed scale. Exclude standalone and the null from this hypothetical menu. Also allow any scalar on the primary correction, each case optimized in hindsight. For each competitor require a strict positive margin. Distinguish a head-to-head win from satisfying all constraints simultaneously, with nonnegative scale, restricted to [0,1] or unrestricted signed. Repeat on the same menu without the signed public-price contribution. Check the exact decomposition against the independently signed sweep and separate additional product and structure terms. No selection changes or new prior fit. Removing this explicit contribution cannot undo gate selection. Predict a hindsight action gain exceeding .003 RR on both, at least 60% of missed same-formula firsts unreachable even at arbitrary positive primary scale, and fewer than 20% of all retained misses corrected solely by removing the public term.

Measure limiting cases. Perfect retrieval of the right formula leaves the original within-formula order. Perfect conditional ordering either promotes the correct answer to the highest price in its current formula or assigns the entire formula probability to it. A perfect prior-free identification of the true measurement class, indifferent among its members, earns the expected credit uniformly over that class. Compare to perfect class identification retaining current order and explicit public-price order inside ties, then to true retained reach. These use known answers in the judge and are restricted policy ceilings, not attainable scores.

Start with exact classes of the 96 binary K1 and K2 signatures among equal formulas. Test all comparison pairs within the answer's class for additional exact physical evidence. Use every recorded original and omitted physical peak. Compare broad binary path presence, 5 ppm joint presence, exact measured product and complementary residual ticks, product elemental inventory after carrier and H shift including retained isotope elements/counts, path multiplicities and total opportunity inventory. No local atom or bond indices in equivalence keys. No probabilistic hashes or cut regeneration. Check which additions actually expose a difference on a prior first-place loss. Expect >25% of initial signatures to split under the added broad evidence; adding residual sets or composition to broad binary signatures should split fewer additional cases than adding multiplicity and exposure. Expect at least ten originally misranked same-formula answers still sharing complete chemical sets with a higher competitor. Inspect differences that the registered scalar intervention cannot reverse even though measured support differs.

Supplementary intervals budget in [40072/73](2026-12-12_discovery_prospective-probes.md). Additional class census per role with CPUjob 2 CPUs 5 GiB 107s, 25–66 CPU-s (.0184 CPU-h), 2.0 GiB anonymous and 4.2 GiB RSS vs floor 14s earlier signed reconstruction and 6s fresh physical inputs. Process only equal-prefix pairs, resolving directed exposure on those registered assignments. Fixtures 1 CPU 2 GiB 39s per file, .004 CPU-h and 1.0 GiB RSS vs .45 GiB imports and 3s JIT. Zero GPU. No per-owner or candidate output.

## 2026-12-12 · 40144/45, leading mistakes and scalar feasibility

[Historical](../../data/tmp/discovery_prospective_probes_20261212/verified/history_supplement.json) and [prospective](../../data/tmp/discovery_prospective_probes_20261212/verified/prospective_supplement.json) receipts include [the complete earlier cell intervals](2026-12-12_discovery_prospective-probes.md). All RR figures include unreached truths as zero. Historical averages weight C1/C2 at .85 and C3 at .15. Prospective averages over all 1,438. Counts are unweighted. These two development cohorts differ substantially in composition and masking.

| Restriction or hypothetical policy | History 845 | Prospective 1,438 |
|---|---:|---:|
| 39151 fixed baseline | .48120 | .71807 |
| Perfect known formula with unchanged within-formula order | .51909 | .72855 |
| Perfect within-formula order, best existing slot | .66414 | .84235 |
| Perfect within-formula order, all correct formula weight assigned to answer | .66866 | .84337 |
| Retained reach | .72677 | .85744 |
| Best fixed intervention or unchanged, selected per owner after grading | .48687 | .73249 |
| Baseline with explicit public term erased, same candidates | .34216 | .58732 |
| Hindsight intervention after erasure | .35312 | .60752 |
| Entire correct formula weight on answer after erasure | .65655 | .83779 |

Hindsight increases RR by .00567 and .01442, as predicted over .003. On the actual menus it improves 37 and 95 queries, with 3 and 27 additional firsts. Erasure alone creates 4/9 new firsts but loses 112/250. The 12 explicit catalogue inputs therefore matter under these menus. Gate influence survives erasure. The conditional weight oracle sums the exponentiated scores of every retained structure in the correct formula and preserves each other structure’s mass.

For a missed answer and each competitor, the required dose times the difference between their correction terms must exceed the original deficit. Intersect the resulting open intervals, disallowing equal correction with a nonnegative deficit. At a clipped boundary a singleton never passes this strict test. The full list can forbid a win even after the original winner is beatable. Rank ties are credited with the usual metric in the RR table.

| Missed firsts among retained answers | History | Prospective |
|---|---:|---:|
| All errors | 228 | 294 |
| Primary moves closer to leader / further / unchanged | 52 / 52 / 124 | 99 / 87 / 108 |
| First feasible at some dose in [0,1] | 1 | 15 |
| First feasible at any positive dose | 14 | 52 |
| First feasible at any signed dose | 34 | 91 |
| Same-formula winner | 171 | 265 |
| Same-formula errors recoverable by any positive / signed weight | 13 / 31 | 52 / 91 |
| Identical K1/K2 96 and formula, recoverable by positive / signed weight | 3 / 6 of 41 | 4 / 10 of 53 |

At least 60% of same-formula errors remain unreachable on both cohorts as predicted. Median gap to the same-formula winner was 2.824/1.812 log units. Medians of the individual native, graph, public and 39151 physical contributions were 1.525/.107/.000/.641 in history and 1.754/.176/.000/.165 prospective. Separate component medians need not sum to the total. The formula term is constant within the group to 1e−7. These magnitudes condition on errors and give no standalone evidence of miscalibration. Removing the public term reverses the leading pair in 16/171 and 17/265, yielding only 3/171 and 8/265 correct firsts across all competitors. Among helpful movements the median change was .263/.428, and median required dose to match the leading rival was 13.14/4.82.

## 2026-12-12 · 40207/16, exact physical classes and residual ambiguity

[History](../../data/tmp/discovery_prospective_probes_20261212/verified/history_ceilings.json) SHA-256 197c7e6a74fa475c61f117ac4e6df83380d48c024ccd7fc466a534b868c12f95. [Prospective](../../data/tmp/discovery_prospective_probes_20261212/verified/prospective_ceilings.json) 6d233edb1dd50021c542b9cf399c3da4d0dc08dcabf0dbadcb86fd106d5797aa. Both validate the earlier signed comparison, menu, active prices, ownership and increments before using the exposed outcomes. [Chemical witnesses](../../scripts/discovery/prospective_cap_chemistry.py) compare sorted literal bytes of the physical occurrence, K1/K2, 10 μDa product and loss residuals, product formula including hydrogen and carrier adjustment and retained isotope type and count. Multiplicity compares multisets. Context adds K1, two-bridge or ring, unordered bond types, carrier, and H shift. Opportunities add total primary and secondary counts. No orientation-specific indices, atom numbers or local bond IDs. The 5 ppm condition requires a direct match at 5 ppm of the observed product and a loss error ≤5 ppm of the quadrature sum of product and parent masses.

Count a pair for every same-formula competitor indistinguishable from the answer. Count an error only when the actual winning competitor is indistinguishable. For the last three columns, assume a perfect classifier of the correct equivalence class. Rank inside that class either uniformly, by the unchanged system, or solely by explicit public prices. Uniform credit with m class members equals the sum of 1/r from 1 to min(25,m) divided by m. Values below are history / prospective.

| Recorded evidence | Equal pairs | Top errors still identical | Uniform RR | Existing order | Public order |
|---|---:|---:|---:|---:|---:|
| 96 binary | 1045 / 1434 | 41 / 53 | .59476 / .74375 | .67191 / .83128 | .67688 / .82807 |
| All broad measured support | 901 / 917 | 29 / 34 | .61962 / .78618 | .68237 / .84105 | .68916 / .84291 |
| Broad plus joint 5 ppm footprint | 857 / 810 | 26 / 31 | .62563 / .79477 | .68494 / .84228 | .69185 / .84544 |
| Broad plus full residual sets, product formula sets, or both | 728 / 682 | 19 / 29 | .64427 / .80373 | .69702 / .84367 | .69929 / .84649 |
| Plus path multiplicity | 317 / 402 | 7 / 12 | .69199 / .83451 | .71063 / .85167 | .71580 / .85345 |
| Plus context | 289 / 382 | 6 / 12 | .69551 / .83669 | .71205 / .85167 | .71792 / .85380 |
| Plus total opportunities | 162 / 292 | 5 / 11 | .70012 / .83801 | .71540 / .85190 | .71935 / .85410 |

Broad support removes 13.8% and 36.1% of original ties, below the 25% forecast on history. The residual and elemental views preserve identical comparison sets, confirmed by the same counts after taking their intersection with the compound witness. Multiplicity removes 411/280 additional pairs versus 173/235 for full residual sets beyond broad support. At least ten actual leading errors remain after full chemical sets on both cohorts. Identical emitted compositions can occupy different numbers of paths. A different path count or potential product inventory is not itself evidence of the right drawing. Emission probability and its calibration are the missing link.

On 152/236 same-formula errors where measured product signatures already differ, the paired intervention improves the leading margin on 39/92, worsens it on 43/82 and leaves it unchanged on 70/62. Even on those improved, 26/40 cannot become first at any positive scale due to competitors elsewhere. Among the 12/19 mistakes newly separated by broad omitted evidence the helpful, adverse and unchanged counts are 4/4/4 and 6/9/4. None of the remaining 10/5 mistakes separated only by residuals and exact chemistry move in the right direction. This favors learning the competitive value of pathways before further adjusting a common scalar.

Fixtures 40142, 40189 and 40204 passed 2, 2 and 3 tests. 40171 initially caught an unsigned shift in the compiled context code, corrected to signed int64. Chemistry fixtures peaked at .50 GiB anonymous and grade fixtures .62. The two full passes use 23.83/19.71 CPU-s, 1.24/1.42 GiB anonymous and 2.90/2.87 GiB RSS. They compare only 1,271/1,854 relevant candidates over 639,687/1,335,130 path occurrences, so transient memory remains below projection. [Source and outputs](../../scripts/discovery/prospective_cap_assess.py) emit aggregates only. Scratch total for this and [the earlier experiment](2026-12-12_discovery_prospective-probes.md) 39,720,171 bytes. No GPU, no new holdout scores, no trained intervention, no public estimate.
