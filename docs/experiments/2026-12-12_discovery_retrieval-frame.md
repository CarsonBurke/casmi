---
date: 2026-12-12
line: discovery
arm: retrieval-frame
status: completed
result: "41121 TRAIN 18,038 RR@25 Duplex .60215, spread .58825, agree .60408. Agree sparse 1721 +.02019 [.00185,.03852] native."
topics: inverse, training-recipe, architecture
code: scripts/discovery/retrieval_frame_moments.py
scratch: data/tmp/discovery_retrieval_frame_20261212/
---

## 2026-12-12: Are both learned towers spending their directional capacity?

Records find frame potential identified [inverse-direction-coverage](../ideas/inverse-direction-coverage.md), no completed objective test. [38359](2026-12-12_discovery_capacity.md) measured .60% linearized learned comparison energy above rank 256 despite a 1,024-wide head. [38151](2026-12-11_discovery_isomer-weights.md) measured large shared preferences, poor evidence of benefit from subtracting the FIT mean. Test first whether learned directions are concentrated in the actual nonlinear [Duplex](2026-12-12_discovery_retrieval-amplitude.md) hidden vectors. No additional fits or label accesses in this stage.

Compute the uncentered and centered second moments on all 70,902 FIT owners for the two normalized 1,024-dimensional halves of the learned comparison. Report squared norm of mean, participation rank tr(C)^2/tr(C²), RMS learned score in the Cartesian product, and matched mean cosine. Accumulate in streamed blocks, no all-pairs expansion. Predict both effective ranks below 150, both centered below 220, mean power higher in molecule side, unrelated uncentered RMS over 2 on the 24-point scale. If appreciable concentration remains after excluding mean directions, test regularization vs same-capacity Duplex. No claim that a higher rank alone improves molecular identification.

From 41018 authentication + direct projection. gpuscope 2 CPUs 4 GiB host 5 GiB VRAM 29s. Estimate 8–15 GPU-s .004 CPU-h, 2.8 GiB RSS and 1.3 anonymous vs 1.62 GB authentication, 1.62 GB state map, .4 GiB sparse projection, ~22 TFLOP forward and ~300 GFLOP streamed moments, 5s imports and load. Profile the same real job's first four batches. Weights or broader experiments require separate costs.

### 2026-12-12: 41061 moments and objective predictions

[Actual nonlinear vectors](../../data/tmp/discovery_retrieval_frame_20261212/control.json) d66118d4d58976974016d96e939ebed48fd9a1d6c1ccfb3cc40de93e22427429. 70,902 FIT inputs. Mean power .01130/.00273 query/molecule, opposite predicted order. Participation 128.79/109.49, centered 130.96/109.53. Cartesian-product RMS 2.156, centered 2.128. True mean cosine .61542. Little change after centering. 1.04s first four blocks, 1.92s full measured tensors including allocation and lazy kernels, 5.34 CPU-s, 2.64 GiB RSS/1.56 anonymous, 3.68 GiB device reserved. Implementation keeps only two final matrices of normalized heads (.54 GiB), accumulating moments via one GEMM per head, rather than adding 140 small blocks.

Measure three objective changes at fixed [Duplex](2026-12-12_discovery_retrieval-amplitude.md) initialization, score, controller and role. Let A and B be centered query and molecular Gram matrices on the normalized learned 1,024-dimensional coordinates, divided by their respective mean centered power. Preserve measured formula mates by excluding their positions from the penalty, and exclude padded tails. Spread adds 16 times mean(A² + B²) over cross-formula pairs per owner, agree adds 32 times mean((A − B)²), both adds their sum. Use the original native loss, prefix supervision and measured pairs everywhere else. The RMS penalty under 41061 is ~.26 nat per owner for spread. Agreement alone may collapse distinctions and spreading alone may penalize chemically valid correlations. Predict centered ranks >200 under spread and both. Predict catalogue RR@25 .604/.607/.612 vs .60215 Duplex and direct fixed joint .791/.792/.794 vs .79070. A global gain is insufficient if it does not extend to sparse proxies. Test on ≤320 retained tokens and n_eff ≤32, with explicit check of the 13,035 no-rotation-contact subset and 5,003 contacts. Use the exact 41039 comparisons including all 446 catalogue misses, all-pairs family max-|t| intervals per endpoint, independent locked supply. No evaluation on reserved data or hidden queries.

From 41001/07. Tests and plan cpujob 2 CPUs 3 GiB 26s each, .002 CPU-h, 1 GiB RSS vs .45 GiB imports. Real profile 2 CPUs 5 GiB host 26 GiB VRAM 48s, .01 CPU-h 19–31 GPU-s and 2.9 GiB RSS vs 4s upload 10s replay and two 1,024-square kernels per update plus gradients. Use profile to refine 130–160 GPU-s .042 CPU-h 4.3 GiB RSS forecast. Separate grade and issue before run.

### 2026-12-12: 41073 plan, 41074 numerical fixtures, 41075 measured training

3babc9d8b160be402d04c6f043f6116653230a093b01ea0af95177267a734edc, c3461e184faba669f18687f18d4b5862d1fe16ce6906981fef0ceeff5747df0f. [Tests](../../tests/test_discovery_retrieval_frame.py) passed including dense all-pair arithmetic, masked gradients and empty support. 41075 17.94 CPU-s, 2.78 GiB RSS, 1.97 GiB sampled anonymous, 15.63/21.54 GiB allocated/reserved. Steady 1.541/1.542/1.545s per 70 updates, 111.1s replay. Full 2 CPUs 7 GiB host 24 GiB VRAM 181s cap, .041 CPU-h, 131–154 GPU-s, 4.25 GiB RSS/4.1 anonymous given 41049.

### 2026-12-12: 41086 frame fit and evaluation costs

[Fit](../../data/tmp/discovery_retrieval_frame_20261212/fit/fit.json) 608c53b2dfb332346ab13cb7a9f89799753669c04b2405aaab7a0a1e77e75a90. 38.01/37.01/37.17s training, 120.93s worker, mlq resident 4.2 GiB, anonymous 4.1 GiB. Final two penalty coordinates .072/.100, .112/.074 and .054/.068 respectively. Use 41061 moment evaluator on three networks, gpuscope 2 CPUs 4 GiB host 7 GiB device 29s, .004 CPU-h 9–17 GPU-s and 3.5 GiB mapped RSS vs 7s measured baseline and 2x extra ~1s network passes. Same issuer as 41058/65. Profile 2 CPUs 4 GiB host 10 GiB device 31s .003 CPU-h, 10–16 GPU-s and 3.5 GiB mapped RSS vs 6s load/1.7s sweep. Full cost from profile. Combined grade via retrieval_support_grade 2 CPUs 4 GiB host 36s .004 CPU-h 1.9 GiB RSS vs 41084 ~9.5 CPU-s/1.78 GiB.

### 2026-12-12: 41109 issue profile

Three windows .619/.595/.546s per 262,144 rows, 7.81 CPU-s 3.34 GiB mapped RSS and 7.41 GiB reserved. Full mlq 2 CPUs 4 GiB host 9 GiB device 117s, ~55–95 GPU-s .024 CPU-h and 3.5 GiB RSS vs 46.5s isolated sweep and ~7s fixed.

### 2026-12-12: 41110 directions, 41116 issue and 41121 grade

[Directions](../../data/tmp/discovery_retrieval_frame_20261212/directions.json) 1faa3d95f12786acf338cff3fca3802c72d40fc0ab0c23270d12a011842d0d18. 7.40 CPU-s, 3.40 GiB mapped RSS/1.57 anonymous. [Tape](../../data/tmp/discovery_retrieval_frame_20261212/issue/scores.json) 9e43dda11844a4ec0b4fd8004c308986234c82c3b30bab0037cd7abc44bfeaaf. 47.78 CPU-s 3.40 GiB RSS/1.24 anonymous. [Grade](../../data/tmp/discovery_retrieval_frame_20261212/grade.json) 3ef46c32b974ee8e500adb0cee8c1ed0e1743efdbbaa34cda5be88d671d82154. 9.95 CPU-s 1.76 GiB RSS/1.16 anonymous. Supplied TRAIN 18,038.

| Arm | Centered query/molecule effective ranks | Native | Native change vs Duplex, simultaneous 95% | Fixed joint |
|---|---:|---:|---:|---:|
| Duplex | 131/110 | .60215 | — | .79070 |
| Spread | 454/426 | .58825 | −.01390 [−.01937,−.00843] | .78711 |
| Agree | 265/277 | .60408 | +.00193 [−.00353,.00740] | .79142 |
| Both | 587/584 | .59587 | −.00627 [−.01206,−.00048] | .78721 |

Agree sparse 1,721 +.02019 [.00185,.03852] native and +.01386 [.00115,.02656] joint, subset 1,265 without negative contact +.02541 [.00426,.04655] and +.01740 [.00207,.03272]. Simultaneous by endpoint and slice, with no adjustment across slices. Spreading increases rank without improving native ordering. Independent [production transfer](2026-12-12_discovery_retrieval-agree.md) did not reproduce the sparse advantage on fixed v13 slates.
