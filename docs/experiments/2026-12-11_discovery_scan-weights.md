---
date: 2026-12-11
line: discovery
arm: scan-weights
status: completed
result: "38148 TRAIN, 441 measured pairs ≥.65. Within-checkpoint replacement of measured cross-products changed 16 of 882 decisions (9 gains, 7 losses), Δ+.00227 [−.00595,+.01093]. Branch removal changed 69."
topics: inverse, neural-ranker, checkpoints-ema, eval-protocol
code: scripts/discovery/weight_pairs.py, scripts/discovery/scan_weights.py
scratch: data/tmp/discovery_scan_weights_20261211/
---

## 2026-12-11 · Did the relation survive the learned projection?

[Legacy weight-first](2026-11-07_legacy_weight-first-checkpoint-reading.md) inspected 665 tensors. [Follow-up](2026-11-08_legacy_weight-space-reading-of-inverse-forward-readouts-and-poe.md) found an instrument shortcut only after interventions. [38072](2026-12-11_discovery_isomer-mechanism.md) measured learned channel shares. [38138](2026-12-11_discovery_scan-grade.md) compared different training runs and could not establish an improvement from adding the measured pair statistic. Here read the frozen 38135 weights directly first and then replace specific activations in the *same* checkpoint. Do not fit weights, select a policy, change a threshold using outcome labels or touch any protected panels.

**Prediction before reading weights.** The learned scalar on the scan branch began at .025. I predict it ends below .022 on both fits. Predict >20 effective channels by participation ratio out of the 48 input directions, under 15% of the absolute squared input-table change above nominal mass 600, and no greater than 2× median norm difference between loss and fragment projections. Expect little specialization in auxiliary mixing (effective rank ≥80 of 256). Compare each arm only against its own deterministic initialization and against the matching shape. Report exact state and projection hashes. Weight magnitude alone is not effect.

**Separate intervention.** On the TRAIN fold-0 diagnostic bank from [37947](2026-12-11_discovery_refit-model.md), load the recorded drawings of the 18,038 measured owners and study all unordered same-formula pairs. No catalogue candidates or misses represented on this conditional bank. Expect 823 owners involved in ≥.65 pairs. This differs from [38122](2026-12-11_discovery_isomer-exchange.md) in coverage and drawing. Share the exact R2 roster with the catalogue weight study. Apply the original measured table, the diagonal-imputed table, the mean product alone and the base spectrum alone with all learned parameters fixed, preserving the other input branch. Include the diagonal-trained reader as a direction control. Measure movement relative to the base projected signal, representation change, directions flipped, correct assignments and both direct choices on ≥.65. Only compare to single-scan controls at identical weights. Predict median branch norm under .20 of base, median paired-minus-imputed change under .05, and <5% of close directional wins changed by removing only off-diagonal terms. Predict at least twice as many decisions changed by dropping the full branch. A branch causing movement without a net improvement indicates a discrimination or supervision problem. No extrapolation from this deliberately closed support.

**Budget.** One cpujob 2 CPUs 4 GiB 32s computes signed measured-pair roster and verifies raw parameters against initial state. Forecast 2–9 CPU-s (.0025 CPU-h) / 1.9 GiB RSS, .9 GiB anonymous vs 1.5s/.7 GiB for role and state reads. Synthetic intervention tests 1 CPU 3 GiB 30s, 2–5 CPU-s .7 GiB RSS vs 1.5s .4 GiB imports. GPU via mlq and gpuscope for real physical projection and sparse pair scores. Estimate 8–18 GPU-s, 9–19 CPU-s, 2.7 GiB RSS, 5.5 GiB reserved against 4s and 1.8 GiB RSS authentication and activation floor from 38136. Use 2 CPUs, 4 GiB host, 8 GiB device, 29s limit. Profile the full sparse path on these formulas once. No 23.95 GB catalogue expansion, no repeats except a failed validation. Preserve compact roster and aggregate results only.

## 2026-12-11 · Frozen geometry and support, 38146

Shared pair roster SHA-256 75c64b8cff258f817280d000e157cab4006b021da86266bc83bb4261308f8323. The 42,765 same-formula measured pairs include 441 at ≥.65 and 47 at ≥.80. The 823 distinct endpoints match 37947. 2.59 CPU-s, 1.55 GiB process RSS, 1.02 GiB anonymous sampled in scope. Roster projection and weight reading are separate from the following functional probe in scripts/discovery/scan_intervene.py.

The gains decreased .025 → .01817 paired and .01743 diagonal as predicted. Pair-table participation rank 46.87 → 42.36 and 41.72 of 48, mixing 177.40 → 122.58 and 122.71 of 256. Rank = sum(eigenvalues)² / sum(squared eigenvalues) of WWᵀ. Paired median fragment and loss column norms .2007 and .2032. Above 600 retained 26.86% of squared parameter movement vs predicted <15%. Top changed loss positions were 32, 17, 18, 31 in both treatments. Large weight movement can reflect exposure or cancellation. Paired and diagonal updates from deterministic initialization had cosine .6833 on the new input and .7983 on mixing but .9944 on bit readout, .9899 on learned query and .9898 on the first structure projection. This suggests different local fits feeding similar decoders. It cannot measure actual sensitivity. Test activation interventions as declared, primary comparison all 441 pairs, agency of change determined at fixed weights. Include the symmetric replacement in the diagonal-trained model.

## 2026-12-11 · What reached an individual decision, 38147–38148

[Intervention code](../../scripts/discovery/scan_intervene.py) reproduced the native forward on the first batch of **each** signed checkpoint exactly. Single-scan paired vs imputed max error 4.47e−8 in the paired fit. On multi-scan owners, median projected norm ratios were .30751 for the entire new branch relative to the base and .07910 for just the joint measurement relative to the base (.25991 relative to the branch). Both were larger than predicted. Across 823 close endpoints the median cosine of native and intervened scoring vectors was .99743 for the diagonal substitution and .96109 with the branch off.

Fixed paired checkpoint, fixed candidate bits, 441 pairs across 330 connected components, 882 directional choices. Assignment compares the two possible one-to-one matches. Both requires getting each row right without being told to use each candidate once.

| Input to the scan branch | Assigned | Both | Directions correct | Fixed / broken vs native | Mean absolute margin shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Measured | 321 | 125 | 544 | – | 0 |
| Independence with measured diagonal | 319 | 126 | 546 | 9 / 7 | .13993 |
| Mean products only | 320 | 125 | 546 | 11 / 9 | .15883 |
| Branch off | 320 | 115 | 533 | 29 / 40 | .52201 |

The native mean absolute margin was 1.79483. Changing only off-diagonal products prior to projection changed 16/882 (1.81%) with directional difference +.00227, component bootstrap 95% interval [−.00595,+.01093]. Removing the entire branch changed 69/882, difference −.01247 [−.03061,+.00476]. The ratio of flip counts exceeds four. In the reverse intervention, feeding measured products to the diagonal-trained model changed 23 choices, seven improved and 16 worsened. These substitutions move inputs off the training distribution. They identify what these particular weights use. The [separate retraining comparison](2026-12-11_discovery_scan-grade.md) tests whether the different statistic helps from scratch with catalogue rivals and misses included.

A scalar that shrank in training still carries sizable signal. Most perturbations in this branch leave the sign of a close decision unchanged. The feature replaces one statistic by another before a 24 × 24 compression. A graph-conditioned comparison could use localization discarded by both. The [catalogue read](2026-12-11_discovery_isomer-weights.md) tests whether a common preference can instead be removed globally.

38147 passed all three unit checks with .45 GiB anonymous. 38148 measured 4.152s worker elapsed including 3.255s of loading, 5.093 process CPU-s, 2.116 GiB peak RSS, 1.355 GiB peak sampled anonymous and 2.092 GiB reserved on device. Reusing the projection and scoring only the close endpoints kept the read near the loading cost. The receipt is `data/tmp/discovery_scan_weights_20261211/interventions.json`.

## 2026-12-11 · Integration check budget

38145 passed 422 affected tests before the weight reads, 21.37s and 1.45 GiB anonymous. Retest all affected files together with the new interventions. Allow 2 CPUs, 5 GiB, 80s in cpujob. Estimate 23–60 CPU-s (≤.017 CPU-h), 2.2 GiB RSS, no GPU, versus roughly 20 CPU-s and 1.45 GiB anonymous for prior tests, imports and fixtures. Check record, idea and reference consistency separately.

## 2026-12-11 · First integration result

38156 passed 434 affected tests in 54 files, 23.14 pytest seconds, 1.55 GiB anonymous and 1.56 GiB resident. The submission fanout and isolated energy-worker integration checks exceeded the per-test reporting threshold (.3 GiB) at 1,072 and 427 MB. Both were within the job allocation. Include the additional [scale and observation checks](2026-12-11_discovery_stem-scale.md) once under the same budget after integration.

## 2026-12-11 · Final integration result

38166 passed all 441 affected tests across 56 files in 22.44 pytest seconds with 1.48 GiB peak anonymous memory, 1.50 GiB resident and 1.94 GiB counting page cache. The input intervention changes distinct **encoded bins**, including relationships between a fragment bin and a neutral-loss bin arising from the same peak. The result cannot isolate co-occurrence of separate physical peaks.
