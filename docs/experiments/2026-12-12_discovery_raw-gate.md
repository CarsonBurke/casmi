---
date: 2026-12-12
line: discovery
arm: raw-gate
status: running
result: unknown
topics: eval-protocol, formula-adduct, retrieval-recall, dev-panels
code: scripts/discovery/raw_gate.py, tests/test_discovery_raw_gate.py
scratch: data/tmp/discovery_raw_gate_20261212/
---

## 2026-12-12 · Does the supplied inventory survive measured precursor selection?

Search for 18,038 + ppm and 18038 + precursor found no matching test. [37971](2026-12-11_discovery_refit-catalogue.md) had a metric witness for 17,592 of 18,038 given correct formula. [37623](2026-12-11_discovery_c3-survival.md) found a correct formula on at least one route on all 238 masked development cases. [36501](2026-12-11_discovery_precursor-rescue.md) exposed poor metadata in 33 public controls. [38420](2026-12-12_discovery_join-grade.md) and [38424](2026-12-12_discovery_join-decisions.md) give the current Structure control and the answer ledger of its one-checkpoint discovery. Test the assumption behind [formula allocation](../ideas/formula-action-value.md) with no network fitting or score selection.

Before opening outcomes, use exactly the signed fold-0 physical scans, their recorded adducts, exact precursors and the indexed isomer group masses and representative counts. Require complete owner, scan and formula axes. Use every approved acquisition, without deduplicating or selecting a charge because a different charge is also present. Cluster inferred neutrals with the historical 10 ppm/4 mDa adjacency rule, use the main cluster, all clusters, and the historical radical/Na/isotope hypotheses with elemental constraints. The latter use the same carrier priority but these measured TRAIN bags need not match historical serving. No truth reaches the proposal stage. Count unique groups and representative slots at ±max(20 ppm, 4 mDa), compare a ±max(5 ppm, 1 mDa) gate and all individual 20 ppm scan windows. Rank declared-cluster formulas by the nearest mass center and by log group size minus half squared standardized error (3 ppm, 1 mDa floor). Evaluate 1, 3, 5, and all groups. Do not tune. Freeze compact routes in memory before opening the catalogue and score witnesses. No scoring at alternative formulas. Include exact declared-formula addresses only, without different-formula aliases, a curated fallback or charge correction outside the ion hypotheses.

Readouts include formula recall, hit ceiling after the exact indexed witness constraint, opportunity after including known generated witnesses, surviving indexed RR@25 assuming every newly admitted off-formula competitor loses, and cost in unique owner-representative comparisons. Report cases without any window, multiple adducts and scans, inconsistent masses, and aggregate examples. These are conditional opportunity calculations on adaptively reused TRAIN, no raw system grade. The 992 reserve, external labels and hidden sets remain closed.

Predict main 20 ppm formula recall .975, full declared .985, alternate lift below .005, nearest one .68, nearest five .925, group-size-weighted five .95. Predict ≥2× more queries times candidates than under supplied formulas, >50% of formulas in the declared windows adding fewer than 16 candidates each. Predict .56 indexed RR upper bound for Structure under declared gates and original within-formula order.

CPU via cpujob 2 CPUs 5 GiB 61s for the physical audit. [37681](2026-12-11_board_panel-spectra.md) measured 1.98 CPU-s and 3.22 GiB mapped RSS to authenticate all 348 blocks. Floor 3 CPU-s/.45 GiB anonymous including import, compact index and that pass, estimated 9–27 CPU-s (.0075 CPU-h), 3.9 GiB process RSS, .92 GiB sampled anonymous. Synthetic fixtures via cpujob 1 CPU 3 GiB 31s, 2–7 CPU-s (.002 CPU-h), 1 GiB RSS vs imports 1.6s and .45 GiB. Zero GPU. Use one verified grouped-index lookup per window and only compact aggregates on disk.

### 2026-12-12 · 38461 and 38464

Four fixtures passed including an overlapping-window example, a linked-cluster endpoint loss and a nearest-mass vs population reversal. 38461 .48 GiB sampled anonymous. [38464 report](../../data/tmp/discovery_raw_gate_20261212/grade.json) SHA-256 16efb6e17a12dd88e0ed399b121493763bbf139f7919bdb4a181becb36b6b454. Complete 106,004 receiver scans, 18,038 owners in 10,668 families. [Script](../../scripts/discovery/raw_gate.py). Same receiver axis and witnesses as 38420 and 38424. No new weights or candidate scores. Time 2.007s authenticated input, 3.725s routing and 1.076s post-freeze evaluation, 9.34 process CPU-s including imports, 6.76 scoped CPU-s, 3.95 GiB process RSS and 1.00 GiB scope anonymous.

| Declared mechanism | Formulas hit | DB witnesses | Additional generated witnesses | Comparisons before caps | Fixed within-formula DB RR upper |
|---|---:|---:|---:|---:|---:|
| Supplied | 18,038 | 17,592 | 260 | 88,171,434 | .576972 |
| Main 20 ppm | 18,038 | 17,592 | 260 | 316,708,351 | .576972 |
| All clusters 20 ppm | 18,038 | 17,592 | 260 | 316,748,780 | .576972 |
| Every scan 20 ppm | 18,038 | 17,592 | 260 | 321,094,081 | .576972 |
| Earlier alternate policy | 18,038 | 17,592 | 260 | 1,292,714,829 | .576972 |
| All clusters 5 ppm | 17,999 | 17,557 | 260 | 127,472,939 | .576622 |
| Nearest 1 | 4,670 | 4,558 | 61 | 27,871,857 | .124709 |
| Nearest 3 | 7,941 | 7,747 | 117 | 52,000,326 | .226794 |
| Nearest 5 | 10,920 | 10,633 | 173 | 74,521,982 | .326366 |
| Size 1 | 13,219 | 12,901 | 187 | 98,210,830 | .409609 |
| Size 3 | 16,523 | 16,120 | 238 | 138,647,979 | .521141 |
| Size 5 | 17,346 | 16,928 | 247 | 160,450,344 | .551344 |

The 20 ppm rule had full support. Median 62 groups and p90 157 across declared windows, 839,108/1,422,425 owner-formula pairs below 16 representatives. The 5 ppm gate preserved more answers at lower cost than taking five formulas with the size prior. Only 9 bags had more than one mass cluster, 6,979 had multiple adducts. Every receiver had only high-resolution scans. At 5 ppm 21/506 single-scan and 18/17,532 multi-scan owners lost support. Only 87 owners had a neutral center within one microdalton of their formula mass. Median absolute error 1.679 ppm and max 19.865 ppm.

A structural selection concern follows the TRAIN source chain through [allowlist](../../scripts/discovery/panel_allowlist_export.py), [cohort](../../scripts/discovery/panel_capacity_cohort.py), [intersection](../../scripts/discovery/natural_incidence_census.py) and [pack](../../src/casmi/aligned/pack.py). The pack training selection requires high resolution and recorded ion error ≤20 ppm, where [corpus](../../src/casmi/data/corpus.py) computes error from the known molecule. This can truncate errors upstream of family splitting. The early gate result is conditional on curated acquisition eligibility.

### 2026-12-12 · Transfer control before any narrow windows on the historical 845

Search for 5 ppm + acquisition found no counterpart on this roster. Measure the same interventions on all 845 previously inspected raw owners under the signed 238-owner global exclusion. Deduct every removed physical representative from the formula's size, and drop zero-size branches when ordering by database size. Score formula presence in the visible isomer catalogue only. Preserve a separate measured-window compatibility count when the roster has a formula with no visible member. Assess 5 ppm for the 496 timsTOF and the remainder. Count how often a rule widening to 20 ppm on a single scan or multiple inferred mass clusters recovers narrow-gate losses. This selective rule is a diagnostic motivated by the previous TRAIN result, no transfer guarantee. Expect 5 ppm to remove >10 additional observable formulas vs 20 ppm over 845, ≤6 timsTOF losses, and adaptive widening to recover at least half the gap. The absolute prior comparison is conditional on an exposed panel and acquisition process.

cpujob 2 CPUs 4 GiB 39s, estimate 4–13 CPU-s (.0037 CPU-h), 1.7 GiB process RSS and .75 GiB anonymous against 2.4s, .5 GiB imports, signed raw bags and grouped index. No GPU, no training or labels outside historical 845. Retain aggregates only.
