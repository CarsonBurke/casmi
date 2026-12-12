---
date: 2026-12-12
line: discovery
arm: raw-gate
status: completed
result: "38464 supply 18,038/18,038 formulas in already ppm-selected TRAIN for 316.75M slots vs 88.17M given formula. 38480 exposed 845 visible formulas 823→782 from 20 to 5 ppm, 496→492 timsTOF. 38481 isolated bin center retains 114/823."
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

### 2026-12-12 · 38480 shift

[Raw replay](../../scripts/discovery/raw_gate_shift.py) projected [historical evidence](../../data/tmp/discovery_raw_gate_20261212/historical.json), SHA-256 51152e0b01004e1816d3f7109a5351933f9bbfceccd65bcad3d235e8e92fb98b. Compared with TRAIN, these 845 bags pass through the actual historical raw parser and production hypothesis deduplication. All 238 globally withheld cases retain visible candidate formulas, only 603 of 607 historical controls do. Four controls have no exact visible catalogue formula. This comparison omits charge-corrected curated fallback. For formulas in the index, 20 ppm eligibility checked exactly against [36391](2026-12-11_discovery_upstream-loss.md). 2.89 CPU-s, .58 scoped, 1.14 GiB RSS and .59 GiB peak anonymous.

| Formula policy | Members /607 | Masked /238 | Total /845 | timsTOF /496 | All comparisons | timsTOF comparisons |
|---|---:|---:|---:|---:|---:|---:|
| Declared 20 ppm | 585 | 238 | 823 | 496 | 10,231,329 | 7,483,566 |
| Declared 5 ppm | 546 | 236 | 782 | 492 | 4,045,400 | 3,160,793 |
| Selective widening | 569 | 237 | 806 | 495 | 5,464,054 | 3,784,203 |
| Include alternates | 589 | 238 | 827 | 496 | 40,608,625 | 29,551,637 |
| Closest one | 163 | 38 | 201 | 79 |  |  |
| Closest five | 367 | 130 | 497 | 273 |  |  |
| Size five | 522 | 228 | 750 | 476 |  |  |

All 41 lost visible formulas had historical candidate witnesses. 37 come from the 349 public-library cases. Selective widening recovers 24 of 41 including three of four timsTOF. The one missed timsTOF case has multiple scans in one cluster. These opportunities apply only to a hard formula route constrained to that catalogue. A different drawing or open formula writer may bypass it.

### 2026-12-12 · Before isolating neutral-mass quantization at retrieval

Records search for neutral bin found no count of the cost of discarding raw neutral centers. [38428](2026-12-12_discovery_challenge-live.md) perturbed precision inside a frozen model and does not bound a hard gate. On the same historical masked apparatus, trace the exact mass feature at [refit_spectra_features](../../scripts/discovery/refit_spectra_features.py). For each declared scan take all exact measured neutral masses, decode each through only its 0.1 Da or 0.5 Da mass token, or include the entire preimage of each token. Report the distinct owner-formula representative counts in a 20 ppm/4 mDa window at raw center, decoded center, and any plausible preimage center. Keep full per-scan admission even where the deployed 16-token budget may drop a token. Use independent group membership with existing numeric exclusions. Assert every raw group survives the preimage union. Predict <25% of raw formula hits at decoded centers and >5× raw comparisons at lossless preimage. Other features may encode additional mass clues. This hypothetical tests a retrieval based on the neutral channel alone. No scoring. CPU via cpujob 2 CPUs 4 GiB 38s, estimated 3–11 CPU-s (.0031 CPU-h), 1.6 GiB RSS, .75 GiB anonymous vs 2.4s/.5 GiB for previous signed imports and index lookup.

### 2026-12-12 · 38481 neutral token alone

[Script](../../scripts/discovery/raw_gate_center.py) and [quantized.json](../../data/tmp/discovery_raw_gate_20261212/quantized.json), SHA-256 2c03b5fc65c4c084901e22875a29cffb89425c6936c41fc850a5ee01dd47ebda. Exact per-scan windows retained 823 visible reference formulas for 10,430,781 representative comparisons. Decoded mass-bin centers retained 114 of these 823 and picked up two others by coincidence for 9,697,680 comparisons. Admitting the whole mass interval for each token plus the measurement tolerance retained every original group and six additional reference formulas for 77,398,781 comparisons (7.42×). timsTOF exact 496, decoded 64, whole 496. Masked exact 238, decoded 29, whole 238. The per-scan union is larger than the clustered window in 38480. This measures a retrieval design relying on a single channel. Neither the other model channels nor current retrieval were switched to a rounded precursor. 3.24 process CPU-s, .84 scoped, 1.18 GiB peak RSS and .62 GiB sampled anonymous.

Add boundary fixtures for crossing the switch from 0.1 to 0.5 Da, clipping the last token and preserving the union on a synthetic precursor. Same budget as 38461. See [interpretation and raw protocol](../reports/opt-reach-2026-12-12.md).

### 2026-12-12 · 38487 fixtures

Six checks passed in 2.74s, .53 GiB sampled anonymous including the mixed-width quantization boundary, saturated bin and overlapping windows.
