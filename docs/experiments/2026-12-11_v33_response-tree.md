---
date: 2026-12-11
line: v33
arm: response-tree
status: completed
result: "Frozen pooled trees on 3,204 local pairs .92962 single vs .94164 local_query (−.01202, 95% CI [−.01709,−.00697]). On 261 near .65038 vs .67146 (−.02107 [−.05768,+.01484]), exchange .72797 vs .72414."
topics: neural-ranker, forward-model, eval-protocol, training-recipe
code: scripts/v33/response_tree.py
scratch: data/tmp/v34_response_tree_20261211/
---

## 2026-12-11 · One-scan tree comparison

[Ion direction](2026-12-11_v33_ion-direction.md) gave .94164 single accuracy on 3,204 pairs and .67146 on 261 near pairs with local_query. Its linked evidence helped peak log loss more than ranking. [Transfer](2026-12-11_discovery_ion-transfer.md) found substantial mistakes on high-confidence primary choices. This is a comparison on the same local component split, conditional on its repeated use. No official or reserved competition population. [Response inputs](2026-12-11_v33_response-inputs.md) fix 16,850 training-only pairs with 1,475,125 peaks. Use their x, q, off tables for feature construction, never the presence labels or prior. The two selected drawings are legitimate inputs to a one-scan decision. The companion measurement stays inaccessible to each feature function. No molecule, pair, acquisition or domain identification, index, similarity or scan orientation as a feature.

Construct candidate advantages by folding over each observed list. Distinguish opportunities by cut depth (first block includes no-cut losses) and by evidence for no loss, hydrogen shift, parity, water, other losses and carrier. Keep within-depth support found in one candidate separate from observations with matched support in both, and test total absence across all depths. Normalize orientation and channel abundances by local multiplicity. Include agreement at linked boundaries and descriptors of the closest supporting depth. Summarize strength by counts, normalized packed weight, relative intensity (renormalized squared packed weights), tilt of the intensity distribution and dominant evidence. These are differences of candidate opportunities for the observed peak. Exact fragment identity and co-detection in the companion scan are unavailable. Include symmetric scan and ambiguity controls. No claims about an individual feature contribution.

Fit one CPU LightGBM binary classifier, 260 rounds, learning rate .05, 23 leaves, depth 7, minimum leaf 100, L2 4, 63 bins and feature fraction .75. All nonempty independent scans from the 13,646 training pairs on folds 1–4, each presented in both orientations. Swap negates all directional columns. Compute margin as half the raw logit difference between the two orientations, so identical candidate evidence always ties. Freeze fitted parameters, feature names, code and input hashes before issuing fold 0. Predict all 3,204 held pairs in original order with X-minus-Y scores for s and t. Freeze the portable margins before the first accuracy read. No fit, stopping rule or cut chosen from held performance.

Primary read on 261 near pairs (Morgan similarity ≥.5), also all 3,204. Use mean one-scan accuracy (half ties), strict both, exchange, ties and average one-scan logistic loss, with paired component 95% intervals for candidate-minus-local_query. Only the grader reads frozen prior scores. Predict .91–.95 single on all, .61–.68 on near and no clear advantage over local_query. A large exchange gain alone would have limited deployment value. Keep weights, margins.npy float32 [3204,2], signed manifests and aggregate results under data/tmp/v34_response_tree_20261211/. This is an exploratory baseline against the signed neural design.

CPU only via cpujob. Bound x/q are read-only mapped, gather requested scans in chunks. One pass through 1.2M training observations, about 27k scan reductions, 54.6k augmented designs, 260 histogram trees and input hashes. Analytical floor ~8 CPU-s, ~.6 GiB live features, import and histogram storage, plus mapped pages. Expect 22–120 CPU-s (<.034 CPU-h), 1.4–2.8 GiB peak RSS, 4 CPUs 4G cap and 102s timeout. Issuance reads physical evidence for 6,408 independent scans and traverses the frozen trees, expected 4–13 CPU-s, 1.5 GiB peak RSS, floor 2 CPU-s plus mapped inputs and ~.2 GiB anonymous. Grading and 2,048 paired bootstrap repetitions ~.4–3 CPU-s, floor .2 CPU-s and .15 GiB. Fixtures <.003 CPU-h, 2 CPUs 2G cap. No GPU.

## 2026-12-11 · Frozen scores and paired read

[Training](../../scripts/v33/response_tree.py) consumed 27,287 scans and 708 [aggregates](../../scripts/v33/response_tree_features.py). Five empty measurements were removed before augmentation, leaving 54,574 rows. The scan selector verifies disjoint component and formula identifiers. No grouped sensor readings, counterpart measurements, presence labels or fitted control scores enter the reductions. Swapping the two candidate arrays exactly reverses the signed columns in the synthetic fixture. Swapping twice restores every original column.

36709 froze [fit.json](../../data/tmp/v34_response_tree_20261211/fit.json) fcedf777e465263d6f0dd79fb9007e0c78be4d8bba0f221119b8e98b2e38e405. 36711 checked the fit, hashes of code and projection, and the held order before issuing [margins.npy](../../data/tmp/v34_response_tree_20261211/margins.npy) 3dafcdccc331cf906d7ae3c5d9760a0928db37b9b359618ecaf2f02172b89071. Its [receipt](../../data/tmp/v34_response_tree_20261211/receipt.json) 066c04fc212de80d75cab86bcecb04070ecc710eb3cdd8bbae3a9e416874354c binds rows to the same little-endian int64 s, t, row_x, row_y tuples as the independent response judge. 36719 [graded](../../scripts/v33/response_tree_grade.py) the signed receipt once. The [report](../../data/tmp/v34_response_tree_20261211/report.json) reproduces every checked control score. Component resampling uses 1,190 groups on all and 214 on near. Intervals below resample groups within each slice and count each selected pair once per draw of its group.

| Pairs | Measure | Tree | local_query | Paired difference | 95% interval |
|---|---|---:|---:|---:|---:|
| 261 near | Single | .65038 | .67146 | −.02107 | [−.05768, +.01484] |
| 261 near | Both | .36398 | .39464 | −.03065 | [−.08622, +.02409] |
| 261 near | Exchange | .72797 | .72414 | +.00383 | [−.05725, +.06712] |
| 261 near | Tied directions | .01341 | .00958 | +.00383 | [0, +.00973] |
| 261 near | Log loss | .56002 | .63968 | −.07966 | [−.10116, −.05886] |
| 3,204 | Single | .92962 | .94164 | −.01202 | [−.01709, −.00697] |
| 3,204 | Both | .86767 | .89014 | −.02247 | [−.03189, −.01387] |
| 3,204 | Exchange | .96286 | .96660 | −.00375 | [−.01022, +.00245] |
| 3,204 | Tied directions | .00218 | .00187 | +.00031 | [0, +.00081] |
| 3,204 | Log loss | .14090 | .33966 | −.19876 | [−.20681, −.19101] |

Single-query gains occurred on 31 near pairs, losses on 42, net −11 correct directions. Across all pairs the counts were 83 and 160, net −77. On near, the tree recovered 190 correct paired exchanges with 95 correct on both directions. Local_query had 189 and 103. Thus half the successful tree exchanges failed to choose both drawings independently. The per-scan decision boundary matters for deployment. Raw log loss improved, but local_query averages peak logits trained for an ion-level target. The two score scales have no common calibration and this comparison provides no basis to replace the control. Failure locus is the one-scan classification with these pooled candidate statistics. These readouts cannot attribute the weakness to intensities, opportunity normalization or tree learning separately. The reused component split measures a local diagnostic and carries no leaderboard claim.

CPU use was 26.85 s fit (1.12 GiB process peak, .77 GiB anonymous), 1.96 s issue (.67 GiB peak), .38 s grade (.23 GiB peak) and zero GPU. The fit used less resident memory than estimated because chunking and mapped inputs separate observation and histogram peaks. Seven [tests](../../tests/test_v33_response_tree.py) passed in 36717, including swapping, companion exclusion, shuffled peaks, scale, zero-support ties, split overlap, receipt tampering and unequal component sizes. The five retained files total 814,807 bytes.
