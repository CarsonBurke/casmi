---
date: 2026-12-11
line: discovery
arm: scan-fit
status: completed
result: "38138. 18,038 TRAIN with formula. Learned scan products .52568 vs diagonal .52418, catalogue .52845. Difference from catalogue −.00278 [−.00604,+.00045]."
topics: inverse, neural-ranker, training-recipe, eval-protocol
code: src/casmi/inverse/scan_pair.py, scripts/discovery/scan_inputs.py, scripts/discovery/scan_fit.py
scratch: data/tmp/discovery_scan_fit_20261211/
---

## 2026-12-11 · Can we tell which ions appear in the same acquisition?

Searching co-occurrence and Protenix found the [spectral alignment idea](../ideas/spectral-alignment-stack.md), [multi-view test](2026-11-30_specuni_incontext-v1.md) and [candidate and ion relations](2026-12-11_v35_relation-mechanism.md). The last varied candidate relations. This experiment varies ion relations within an owner. [38118](2026-12-11_discovery_energy-grade.md) found a .00128 [−.00314,.00573] effect for the signed first moment. [38122](2026-12-11_discovery_isomer-exchange.md) found that the best catalogue learner recovered 313/438 two-way assignments but only 118/438 direct pairs.

Freeze [38043](2026-12-11_board_isomer-support.md) alternatives, [38057](2026-12-11_discovery_isomer-fit.md) catalogue training, architecture up to the additional projection, fitted priors and the exact 70,902-owner complement. Both arms receive the base observations and a learned bilinear projection of [2,048 scan channels](2026-12-11_discovery_scan-rows.md). For a random scan x, with mean m and covariance C, paired estimates Aᵀ E[xxᵀ] B. Diagonal estimates Aᵀ (mmᵀ + diag(C)) B. They see identical ion marginals through second order and share every parameter shape. Only the first has cross-ion covariance beyond that implied by the means. Compute on projected scans, never materialize the ion square. Use every scan and no labels as features. Both include a fragment and its mass loss from the same physical event. Cross-terms can encode adduct or instrument effects. This probes resolution lost in pooling, without trying to assign a unique fragmentation history.

**Predictions before training.** I predict .5335 paired and .5305 diagonal RR@25 vs .52845 catalogue on 18,038 TRAIN owners with supplied formula. I expect paired over diagonal +.004 on multi-scan owners, absolute nearest ≥.80 win .599 vs .589, both-correct rate .29 vs .27 on the 438 measured pairs. The main comparison is paired over catalogue, mechanism paired over diagonal on owners with multiple scans. Require both family intervals positive before claiming a usable directional gain. The single-scan representation is identical for identical weights. Fits can still disagree. This is repeated development within TRAIN. No held promotion claim.

**Cost.** CPUjob fixtures 1 CPU 3 GiB 30s, predict 2–6 CPU-s and .75 GiB RSS against ~1.5 CPU-s and .40 GiB imports. Plan via cpujob 1 CPU 3 GiB 28s, 2–6 CPU-s and .65 GiB vs 1s/.35 GiB to validate role and sign inputs. GPU profile on the real first two epochs of each arm through mlq and gpuscope, 1 CPU 5 GiB host 20 GiB device. Expect 13–25 GPU-s (.007 CPU-h), 39s cap. 38108 saw 5s including a single set of captures. Budget two sets plus sparse upload. Estimated floor 8s, 2 GiB host anonymous and 3.7 GiB device plus the 3.24 GiB FP32 physical grid and 1.08 GiB marginal grids. Expect 3.5 GiB anonymous, 15–18 GiB device reserve. Fit forecast 37–56 GPU-s vs 26.4s baseline plus projection, .018 CPU-h, 3.6 GiB anonymous. Re-estimate before fitting. Preserve all support and source bindings through the independent grade.

## 2026-12-11 · Remove the high-multiplicity pad

38126 passed all five cases, including equality with dense value and derivative computations. 38128 signed the role. 38129 measured 7.81s including 3.54s upload, 1.81 GiB anonymous and 2.90 GiB process RSS. Peak allocation 7.53 GiB, reserve 15.52 GiB. The warm epochs were .641 and .559 s. Capacity for the smallest candidate bucket was 46,768 scans against 6,982 or fewer for all others, padding 66.7%. The tail step repeats the first owner for every inactive position. On this scan branch only, use the shortest owner for all inactive positions, leaving all eligible IDs, loss masks and random draws unmodified. Rebind the unchanged role file with the corrected implementation. Check padding equivalence in CPU fixtures. Repeat 38126 and 38128 cap and allowance. Predict 7–13s and 2.1 GiB anonymous, 14 GiB device reservation for both profiles together vs 7s floor. Use 1 CPU 4 GiB host 17 GiB device 23s limit with contention allowance.

## 2026-12-11 · 38131–33 profile and fit declaration

38131 rebound the validated identical fitting role. 38132 passed seven tests, including identical losses and gradients across the two dummy assignments in each arm. 38133 measured scan capacity 6,724–6,982, 11.74% padding and .568 s per warm paired epoch vs .641 before, with .559 s on the diagonal treatment. 7.18s total for four epochs, 1.83 GiB anonymous, 2.88 GiB process RSS, 14.98 GiB device reserved. At these rates 24 × (.568 + .559) = 27.05 GPU-s at steady state. Add 3.11s upload, 1.18s graph capture overhead and 1–5s controller, fit publication and verification. Predict 32–40s, .012 CPU-h, 2.6 GiB anonymous, 3.8 GiB peak controller RSS including mappings, device peak 15–17 GiB, minimum 1.83 GiB anonymous plus the idle controller, 7.33 GiB allocated. Limit 57s for measured concurrent variation, 4 GiB host, 19 GiB device, 1 CPU.

## 2026-12-11 · 38135 training and 38138 independent read

Fit receipt ad2f78fdd5c951f128f6aff9a187bcbded918095f9bdf93842ff4d4e9ba937e8. The arms finished 1,680 steps each at 8.82 and 7.99 ms per step including captures. The worker measured 32.18s with 3.27s upload and 3.00 GiB peak RSS. Combined 35.41 CPU-s, 2.37 GiB sampled peak anonymous (3.73 GiB peak process RSS on controller due to mapped input pages), 7.33 GiB allocated and 14.98 GiB peak reserved on device. Fitting BCE ended at .05815 and .05823. We froze both arms before requesting a separate issue.

[38138](2026-12-11_discovery_scan-grade.md) scored paired .52568, diagonal .52418 and original catalogue .52845. My paired forecast missed high by .00782. Paired over catalogue −.00278 [−.00604,+.00045]. Among 17,532 multi-scan owners paired over diagonal +.00185 [−.00076,+.00454]. On 438 measured close pairs, both correct 126 paired, 123 diagonal and 118 original catalogue. On 169 acquisition-matched cases those counts were 46, 42 and 46. The nearer-rival forecast .599 fell to .58285, original catalogue .58866. No promotion. The intervention replaces estimated cross-products by measured ones before a learned rank-24 projection per side and normalization. The two compressed results need not preserve identical marginal information. This is neither a nested addition to a fixed representation nor a test of a graph-conditioned read of all ion assignments.

## 2026-12-11 · Integration check budget

Recheck the changed fixture files for this release together, including the independent grade and new position bounds. CPUjob 2 CPUs, 5 GiB host, 96s limit. 38065 passed the earlier 293 cases with 1.49 GiB peak anonymous in 26s. Expect 22–60 CPU-s (.017 CPU-h) and 2.2 GiB anonymous, floor ~20 CPU-s and 1.45 GiB including runtime imports and existing profiling fixtures. No GPU, no production inputs.

## 2026-12-11 · 38145 integration check

422 tests passed in 21.37s across 51 changed files. Peak anonymous 1.45 GiB. Two tests exceeded the per-case memory report threshold of 300 MB. The previous launcher fanout test used 1,088 MB and the fresh process publication fixture 311 MB. Ruff lint passed on 150 Python files. The formatter requests changes in scripts/kaggle/refit_v13_ko.py, retained byte-for-byte because the submitted refit receipt binds its 4096e2d2 hash.
