---
date: 2026-12-12
line: discovery
arm: rival-gradient-grade
status: completed
result: "40584 supplied-formula RR@25 on 18,038 exposed TRAIN owners. Centered .564246 and query .565044 vs uniform .572922 and leaders .565577. Query −.007878 [−.013380,−.002377] vs uniform. Group choice explained .11941 of .12179 nats recovered vs leaders on 1,163 extra contacts."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/rival_gradient_grade.py, tests/test_discovery_rival_gradient_grade.py
scratch: data/tmp/discovery_rival_gradient_20261212/grade/
---

## 2026-12-12 · Can the model distinguish opponents without discouraging their identities?

Searches for 39870, 39872, 39846, centered gradient and rival-identity-invariance found [39872](2026-12-12_discovery_crossfit-mass-grade.md) with leaders .565577 vs fresh uniform .572922 and original Structure .576972, plus [39870](2026-12-12_discovery_crossfit-mass-pressure.md) with .07670 nats worse catalogue loss for leaders. The [candidate transport experiment](2026-12-12_discovery_crossfit-mass-centering.md) damaged ranking in both directions. [The current treatment](../ideas/rival-identity-invariance.md) suppresses the candidate-wide component of the additional gradient during fitting. The centered model updates both towers. Query passes the centered additional gradient only to the spectrum side. Both retain the ordinary training objective.

Use only the [new signed issue](2026-12-12_discovery_rival-gradient-issue.md), the 39846 uniform and leaders controls and 38360 Structure. Verify all three native top-25 orders and counts against the 39872 grade. All 18,038 exposed TRAIN owners remain included with supplied formula and 446 catalogue misses at zero. Compare all ten paired RR@25 contrasts with simultaneous family-bootstrap intervals over 4,096 draws. Also report first and recall, all reciprocal pairs, independent verification on 169 matched close pairs and the previous width bands. Check the 1,846 leading-eight negative contacts, 1,163 additional contacts outside fresh uniform and remaining indexed answers. Each subset's band is simultaneous over its ten effects per metric. No new panel, holdout, promotion or public score prediction.

Use the same complete inventory partition as 39870 to split log loss into exposure-group choice and within-group ranking. Conditional denominator 17,592 indexed answers, with all 446 absent cases excluded explicitly. Compare the new arms against leaders and uniform on mean exposure-group, within-group and total loss. Report probability assigned to the leading-eight answers and direct FIT positives. Keep the absolute calibration fixed. The category overlaps and non-random rival selection limit causality.

Predict centered .574 and query .576 RR@25 with weaker effects than the trainer forecasts of .578 and .582. Expect partial recovery over leaders concentrated on additional contacts (+.020 to +.035). The lack of a coherent global effect in 39957 makes improvement beyond fresh uniform uncertain. Predict .097–.103 mass on leading-eight members and 2.35–2.40 nats overall for each new arm. Predict 52–61 matched pairs correct in both directions and 23–30 both sole first.

### Cost

Fixtures via cpujob with 1 CPU, 3 GiB and 24s limit, forecast 2–5 CPU-s, .9 GiB RSS, .5 GiB anonymous vs 1.5s and .43 GiB for imports. Full grade 1 CPU 4 GiB 34s via cpujob. Forecast 12–19 CPU-s (.0053 CPU-h), 1.45 GiB RSS, .8 GiB anonymous vs ~9 CPU-s and .55 GiB floor from 39872 and 39870. Authenticate all three tapes once. Retain only one mapped score row at a time for ranking and conditional loss, with fixed counts, compact top-25 orders and aggregate diagnostics.

### 2026-12-12 · Fixtures

40430 passed all ten issuer and grader fixtures in 2.80 pytest seconds at .48 GB peak sampled anonymous. Grading fixtures cover noncontiguous control ordinals, per-source page release, changed archived ranks and tie counts, contrast orientation, family clustering and the exact conditional loss decomposition. Check all three native mean log losses against 39870 to 1e−10 absolute tolerance on the full run.

### 2026-12-12 · Availability of within-composition training contrasts

Before issuance, add the same composition support comparison used in [38420](2026-12-12_discovery_join-grade.md) and [38693](2026-12-12_discovery_trajectory.md). Count 2,931 owners from inventories absent in FIT, separate inventories with one FIT owner and those with multiple FIT owners. Split additional head contacts between the latter two. One FIT owner guarantees that the additional centered gradient is zero on every visit to that inventory. Larger groups have potential peers, though a batch boundary can still split them. An effect in unseen inventories must transfer from other groups. Predict a larger recovery over leaders in singleton extra contacts (+.030) than in multiple-owner contacts (+.020), and magnitude below .008 vs fresh uniform on unseen inventories. No additional issue or stored rows. Repeat fixtures on the same CPU grant. Allow another 1–2 CPU-s for the extra clustered summaries within the 34s grade limit.

40461 passed all 11 final fixtures in 2.07 pytest seconds at .51 GB peak sampled anonymous. Test cases permute the FIT composition order and include singletons, multiple owners and unseen compositions. A claimed additional contact on a composition absent in FIT fails closed.

### 2026-12-12 · All owners

40584 signed [grade.json](../../data/tmp/discovery_rival_gradient_20261212/grade/grade.json) `f53344372f07d0b01ead979dfad110fcf749d0e2d0091f2f3babb958cb9dfc1d`. The three archived controls reproduced the complete top-25 orders, tie counts, mean conditional log losses and matched-pair decisions. All 18,038 exposed TRAIN owners in 10,668 families count, with 446 absent truths receiving zero. The formula is supplied throughout.

| Model | RR@25 | First | Recall@25 | Both directions of 438 close pairs | Both directions of 169 matched pairs | Both sole first of 169 |
|---|---:|---:|---:|---:|---:|---:|
| Structure | .576972 | .456204 | .868001 | 131 | 57 | 27 |
| Uniform | .572922 | .450438 | .867169 | 131 | 58 | 29 |
| Leaders | .565577 | .441180 | .863399 | 130 | 54 | 20 |
| Centered | .564246 | .439960 | .860406 | 132 | 53 | 25 |
| Query | .565044 | .442233 | .861459 | 148 | 56 | 25 |

| RR@25 change | Estimate | Simultaneous 95% |
|---|---:|---:|
| Uniform − Structure | −.004050 | [−.009421, +.001320] |
| Leaders − Structure | −.011396 | [−.017110, −.005682] |
| Leaders − uniform | −.007345 | [−.012853, −.001838] |
| Centered − Structure | −.012726 | [−.018419, −.007034] |
| Centered − uniform | −.008676 | [−.014146, −.003206] |
| Centered − leaders | −.001331 | [−.005940, +.003279] |
| Query − Structure | −.011929 | [−.017533, −.006324] |
| Query − uniform | −.007878 | [−.013380, −.002377] |
| Query − leaders | −.000533 | [−.005327, +.004261] |
| Query − centered | +.000798 | [−.003786, +.005381] |

Both estimates fell below the grade and trainer forecasts. All ten RR contrasts use the same 4,096 family draws. The larger count of correctly oriented close pairs for query in the broad set shrank to two extra pairs over leaders under acquisition matching. Of the latter 56 correctly oriented pairs, 31 had a strictly stronger third candidate on at least one observation. Centered had 28 such blocks among 53. The full inventory determines first place.

### 2026-12-12 · Which observations changed?

| Spectrum group | Owners | Uniform | Leaders | Centered | Query |
|---|---:|---:|---:|---:|---:|
| Leading eight answer | 1,846 | .692122 | .660779 | .667047 | .673717 |
| Leading eight outside uniform draw | 1,163 | .710515 | .668819 | .675665 | .683364 |
| Other indexed answers | 15,746 | .575175 | .570435 | .568176 | .568308 |
| No FIT owner for composition | 2,931 | .535823 | .527255 | .527212 | .523965 |
| One FIT owner | 1,500 | .575015 | .563400 | .567666 | .570610 |
| Multiple FIT owners | 13,607 | .580682 | .574071 | .571846 | .573278 |
| Inventory under 128 | 848 | .633815 | .628194 | .628160 | .624946 |
| Inventory 128–2,047 | 6,583 | .591299 | .582867 | .581022 | .583177 |
| Inventory 2,048–9,999 | 7,726 | .563107 | .554727 | .555176 | .555320 |
| Inventory 10,000 or more | 2,881 | .539330 | .536733 | .531422 | .532054 |

Exposure, composition support and width are overlapping views. Bands treat each subset separately. On the 1,163 additional leading contacts, centered gained .006845 [−.009601, +.023291] over leaders, query .014545 [−.004836, +.033925]. Query remained .027151 [−.048103, −.006199 for query − uniform] below uniform. Of these 1,163 owners, 1,154 had multiple FIT owners for that composition. Their query gain over leaders was .013764 [−.005974, +.033502]. The remaining nine provide little evidence about singleton transfer. For unseen compositions query lost .011858 vs uniform [−.025179, +.001464]. With multiple FIT owners the loss was .007404 [−.013735, −.001073]. The weakness spans compositions with opportunities to use the extra gradient.

Relative to leaders, query's change on all 1,846 leading contacts contributed +.001324 to overall RR. The other 15,746 indexed answers contributed −.001857. For centered the corresponding contributions were +.000641 and −.001972. The absent answers are identical zeros.

### 2026-12-12 · Probability and ordering

The conditional log losses below use 17,592 indexed answers. Group loss scores probability assigned to the answer's exposure category. Within loss scores the conditional probability of the answer inside that category. Probabilities in the last two columns are averaged across all indexed observations.

| Model | Total nats | Group | Within | Leading-eight mass | FIT-positive mass |
|---|---:|---:|---:|---:|---:|
| Structure | 2.337611 | .488772 | 1.848839 | .102893 | .032910 |
| Uniform | 2.346337 | .491689 | 1.854649 | .103083 | .032457 |
| Leaders | 2.423035 | .520350 | 1.902685 | .094259 | .040114 |
| Centered | 2.437189 | .516112 | 1.921077 | .096147 | .037832 |
| Query | 2.417055 | .506994 | 1.910061 | .098724 | .034887 |

Query vs leaders reduced group loss by .01336 [−.01961, −.00710 for the signed change] and increased within loss by .00738 [−.00853, +.02328]. Centered increased within loss by .01839 [+.00439, +.03240]. Query still exceeded uniform in both components, +.01531 [+.00773, +.02288] group and +.05541 [+.03512, +.07571] within. These bands cover the four prespecified pressure contrasts per metric.

On the 1,163 extra contacts, query vs leaders changed total loss by −.12179 [−.18228, −.06130]. The group change was −.11941 [−.15695, −.08187] and the within change −.00238 [−.04570, +.04095]. Across all 1,846 leading contacts, query assigned .573154 probability to that group vs .544579 leaders and .605836 uniform. Restricting extra gradients to the spectrum tower partly restored probability to repeatedly sampled answers. Evidence for improved discrimination within the group remains weak. Both projected treatments lost to uniform on full ranking. No advancement or public score inference follows.

Measured 11.598 process CPU-s, 1.334 GiB RSS, .613 GiB sampled anonymous and 3.802 GiB peak including mapped files. Retain the 243,065-byte grade, 9,019,000-byte order.i32 and 1,443,040-byte counts.i32. The issue and grade total 716,080,786 bytes.
