---
date: 2026-12-11
line: discovery
arm: local-model
status: completed
result: "TRAIN fold 0 on 18,038. Cross-channel .48794 vs catalogue .52845, Δ−.04052 [−.04673,−.03430] simultaneous. Both-correct 111/438 vs 118, matched 40/169 vs 46."
topics: inverse, architecture, neural-ranker, eval-protocol
code: src/casmi/inverse/local_model.py, tests/test_inverse_local_model.py
---

## 2026-12-11 · What if different feature families can condition each other before their first sum?

[38073](2026-12-11_discovery_refit-model-history.md) gave .50233 joint against .42077 Stage A with radius-two bits. [38057](2026-12-11_discovery_isomer-fit.md) with catalogue competitors reached .52845 on the same 18,038 TRAIN receivers with supplied formula. [38151](2026-12-11_discovery_isomer-weights.md) found the first affine structure path supplied .7869 of shared preference projection on 441 close pairs. [38161](2026-12-11_discovery_stem-scale.md) found that equalizing scales reduced both-correct from 115 to 106. Manipulating scales alone is a weak hypothesis. [38138](2026-12-11_discovery_scan-fit.md) projected observed products across measurements without changing the structure path and gave .52568. Records searches for bilinear and cross-channel found score fusion and transfer work but no paired test of pre-sum interactions in the catalogue towers.

**Mechanism.** Four spectral projections represent fine fragments, fine losses, nominal fragments and losses, then the remaining precursor, isotope, polarity and acquisition coordinates. Four structure projections represent Morgan radius two, Morgan radius three, atom pairs and torsions. Partition the original first-layer matrices. Keep their normalized sum and add a learned projection of the within-group products (first × second, third × fourth) and between-group product ((first + second) × (third + fourth)). Each product is elementwise in the learned hidden space, standardized independently. This makes the derivative of a fragment direction depend on the loss direction, and that of a local environment depend on longer-range context. Two inputs with the same additive sum can yield different products. The candidate-independent inner product, fixed bit coordinates and auxiliary prediction continue to use the same dimensions and objective.

**Limit.** This sees the pooled input and the same fingerprint collisions as 38057. It can recover information lost by summing channel projections, but nothing lost earlier in spectrum preparation or fingerprinting. Both towers change together. Their independent value would need separate ablations. Counts from TRAIN pairs with both recorded drawings present are a mechanism check. For grade use catalogue representatives, fixed formula, all 18,038 owner outcomes including 446 misses, paired family uncertainty with adjustment across jointly tested models. No board forecast.

**Prediction.** Keep all 24 epochs, fit roles, schedule, BCE and ranking terms, catalogue sample and BF16 paths of 38057. Predict .5340 RR@25 for local, +.00555 vs catalogue. Predict 127/438 both-correct among close recorded spectra with available catalogue representative, vs 118/438 in [38122](2026-12-11_discovery_isomer-exchange.md), and median query cosine under .925 for the acquisition-matched learned branch if measured. A larger assignment count with unchanged direct choices would implicate remaining preference calibration. A drop in catalogue RR would motivate separating the two towers before attributing a mechanism.

**Compute.** One synthetic CPU suite via cpujob, 1 CPU, 3 GiB, 29 s. Forecast 2–6 CPU-s (.0017 CPU-h), .8 GiB RSS, .48 GiB anonymous vs 1.6 CPU-s and .4 GiB anonymous largely for imports. No data products or GPU jobs here. The joint trainer owns measured GPU profiles, fit and grade. Four slices of a projection require the same input contraction as the original. Each tower adds one 768 × 256 projection (393,216 weights across both towers), three normalized products and reductions. At 1,024 queries and about 9,700 candidates per step this adds about 4.2 GFLOP per forward and 21 TFLOP per 1,680-update fit including backward. Expect activation bandwidth and split GEMMs to dominate the increment, about 1–3 ms per step, with .35–.85 GiB additional peak GPU allocations. Forward performance and memory require the real profile.

## 2026-12-11 · 38174 precision check

Six of seven synthetic tests passed, at .37 GiB peak anonymous. The full and optimized backward paths agreed exactly in BF16 on this fixture. Their FP32 scores also agreed exactly, but an exact comparison of an upstream parameter gradient detected 3.81e−6 absolute difference. The incumbent optimization contracts the learned suffix directly and the full reference contracts all coordinates then slices. Compare each learned-coordinate gradient against its mathematical matrix product in FP64 with the inner-product roundoff bound nε/(1−nε). Require exact upstream derivatives against the explicitly contracted suffix. Keep the dense native reference and exact BF16 check. No model changes. Repeat the fixture suite under the same budget.

## 2026-12-11 · 38182 verified both derivatives

Seven tests passed, 1.38 pytest seconds, .42 GiB peak anonymous, .42 GiB resident and .44 GiB with page cache. FP32 full and suffix derivatives were both inside the reduction bound relative to FP64. Both upstream parameter gradients reproduced their respective analytic derivatives exactly. BF16 passed exact native and optimized score and parameter-gradient comparison. The zero-gain paths recovered both catalogue towers within accumulation tolerances. The synthetic collision had equal projected sums and different product responses. Dense and bag kernels agreed on signals and gradients with missing channels and repeated padding. The [joint fitting record](2026-12-11_discovery_round-fit.md) owns the actual training profile and weights, and the [joint grade](2026-12-11_discovery_round-grade.md) owns receiver estimates for the [idea](../ideas/cross-channel-inverse.md). No clean standalone estimate from these synthetic checks.

## 2026-12-11 · Joint read on the signed 18,038 TRAIN receivers

[Round fit](2026-12-11_discovery_round-fit.md) f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109. [Round grade](2026-12-11_discovery_round-grade.md) 9405efa699d54fcb74957fc16f79668eea98468e4f4fed76fe0bdbee19a5f95f. Final sampled training catalogue conditional loss .006925 vs about .0118 on catalogue. Against the supplied-formula full catalogue on TRAIN receivers, .4879375 vs .5284536, Δ−.0405161 [−.04673,−.03430] family simultaneous across six comparisons. This misses my prediction by −.04606. Of the 18,038 owner grades, 3,666 improved and 5,597 worsened. First −.03692, recall@25 −.03127. Loss grows with catalogue size from −.02711 (below 128) to −.05357 (10,000 and above). Of 438 measured catalogue pairs, 306 assigned and 111 solved independently vs 313 and 118. On 169 matched pairs, assignment is unchanged at 126 and independent successes fall 46 → 40. In the 6,343-owner close subset, the near-only score falls .00645 and the far-only score falls .04526. The dominant deficit concerns displacement by distant structures.

## 2026-12-11 · Post-grade intervention plan on the trained checkpoint

Hypotheses include implementation mismatch, oversensitivity to a normalized weak channel and dependence on specific fit rows. [38151](2026-12-11_discovery_isomer-weights.md) defines the 823 endpoints of 441 measured TRAIN pairs at radius-two similarity ≥.65 with 175 acquisition-matched pairs. Hold this exact roster. Intervene on the two trained product gains independently, jointly and at half-strength. Compare native TRAIN choices against the model with the ordinary catalogue architecture and its own weights. Quantify native BF16 vs FP32 inference sensitivity, zero-evidence behavior, projected norm ratios and pair cosines. Compare the 823 receivers against their fixed catalogue and local winners and true indexed answer only when covered. Verify the original winners dominate this union. This is a selected small comparison with hindsight, unsuitable as a catalogue ranking measure.

Compare FIT and receiving queries of the same formula where available, each versus an identical uniformly indexed member of the signed fitting alternative pool. Use the loaded fitting target and receiving target fingerprints and the same gain interventions, with no updates. Expect the cross model to improve FIT margins more than receiving margins by >1 point vs plain catalogue. Expect at least one path to have median contribution >25% of its additive norm. Expect at most 5% of matched directions to differ under BF16, and removing both paths to lower FIT margins more than receiving margins. Direction and magnitude of candidate-only vs spectrum-only interventions are uncertain. A conditional gain cannot distinguish a shortcut learned in a base weight from generalization of the product itself.

Budget. One synthetic CPU check in cpujob, 1 CPU, 3 GiB, 25s, 2–6 CPU-s, .75 GiB RSS vs 1.5s/.4 GiB import floor. Sparse read 2 CPUs, 3 GiB, 59s. Expect 8–24 CPU-s, .0067 CPU-h and 2.0 GiB RSS with 1.55 GiB anonymous vs ~4.5 CPU-s and 1.15 GiB loading floor from 38161 plus checkpoint validation. Keep only the selected inputs and score contributions in memory, stream in blocks. No GPU, no full catalogue sweep, no protected panels, no new data products. A separate read may measure exposure of receiving labels to sampling as fitting alternatives.

## 2026-12-11 · Sparse post-grade read 38236 and 38238

[Intervention](../../scripts/discovery/local_cross_read.py) used immutable trained 38057 and local model states. All local modules in evaluation, exact campaign contract, BF16 input staging and FP32 query and candidate expressions. Signed winner IDs reproduced within 1e−4 on the restricted catalogue pool. Three fixture checks passed 38236 (.45 GiB peak anonymous). 38238 CPU 12.765 process seconds, 1.982 GiB peak RSS, 1.112 GiB sampled anonymous, 2.858 GiB including mapped pages. No GPU.

Median learned gains across the 256 coordinates were .31873 on spectra and .34745 on structures (initial .25). Median norm of product contribution relative to additive signal on the 823 receiving endpoints was .40407 and .40473, on the matched fitting draws .41324 and .40461 respectively. Matched latent spectral similarity .9255 narrowly missed the <.925 prediction. The CPU BF16 arithmetic control changed 2 of 350 individual matched directions vs FP32. This is a small sensitivity check, insufficient to certify GPU equivalence. On the 441 measured pairs, 313 (129 matched) assigned, 112 (40 matched) both right. Disabling both paths gave 313 (136 matched) assigned and 113 (46 matched) both. Disabling just the spectrum products gave 320 assigned and 113 both, disabling just structure products gave 312 and 101.

712 of the 823 receiving endpoints supported a parallel fitting draw in the same formula and a sampled fitting catalogue rival distinct from that receiving target. 626 different fitting owners and 328 formulas, with replacement. Use the target drawing from each measured role. Below are average score differences. Allocate the observed interaction by averaging both gain-enabling orders.

| Source | FIT vs sampled rival | Receiving vs same rival | FIT vs receiving molecule | Receiving vs FIT molecule |
| --- | ---: | ---: | ---: | ---: |
| Products on vs off together | +2.96946 | +.31885 | +3.02697 | −.00426 |
| Spectrum contribution | +1.89473 | +.24799 | +2.15098 | +.48636 |
| Structure contribution | +1.07473 | +.07086 | +.87599 | −.49062 |
| Entire local vs separately trained catalogue | +1.41569 | +.44711 | +1.06157 | −.21120 |

The predicted relative whole-model advantage exceeded its >1 target against the opposite measured molecule (+1.273). Against the identical sampled alternative it reached +.969. Both products strongly reward training targets. The structure contribution against the competing measured molecule goes in opposite directions by role. These 712 examples are selected and do not control for intrinsic difficulty. Crossing adds much more training margin, while there is no general improvement in receiving discrimination vs another measured candidate. This is consistent with fitting-specific dependence. Lower training loss and larger activations do not by themselves identify a memorized label.

### Follow-up before execution

Original winner-versus-truth accuracy on a retrospective union of winners is biased against each selection model, and duplicate addresses can affect exact ≥ comparisons. Discard those counts. Use instead the first incorrect nominee from each of the separately trained pair and views arms among their top two. Retain original local and catalogue winners only to validate parity. At most five physical addresses per receiving target (807 × 5), deduplicate before encoding, use the standard evaluator relative tie tolerance. Compare full, half and disabled products separately and jointly, catalogue comparator and a BF16 control. Pair and views use the simpler architecture, so their selected rivals are still correlated with the catalogue baseline. Expect a smaller improvement from disabling both paths than the retrospective union suggested, and at most two BF16 changes in 100. Keep the same sparse read and fixture budgets. No rank estimate.

## 2026-12-12 · Fixed third-party rivals, 38246–38247

Four fixture tests passed, 1.79 pytest seconds, .45 GiB peak anonymous. [Sparse read](../../scripts/discovery/local_cross_read.py) on the same 823 endpoints, 807 covered, at most five requested slots each and 1,783 distinct indexed rows after deduplication. 38247 consumed 12.65 process CPU-s, 2.009 GiB peak RSS, 1.092 GiB sampled anonymous, 2.854 GiB including mapped pages. No new artifact. Matched-role effects reproduced exactly at displayed precision. Inference disabled dropout on every submodule. Catalogue and local top answers dominated the validation subset within 1e−4. This sparse replay cannot establish parity against other candidates.

The two challengers are the first incorrect proposal among the top two from the pair arm and the first incorrect proposal among the top two from the views arm. Deduplicate repeated physical addresses and split ties under the evaluator. Include the correct structure explicitly. Exclude original catalogue and local nominees from the challenge. Changes count directions relative to the local fit, with even a partial tie change counted once.

| Fixed model | First credit of 807 | Improved | Worsened | Mean target minus best challenger |
| --- | ---: | ---: | ---: | ---: |
| Local, FP32 | 312 | — | — | −.9183 |
| Local, CPU BF16 | 311 | 0 | 1 | −.9183 |
| Both interactions off | 277 | 76 | 111 | −1.1133 |
| Both half | 291 | 35 | 56 | −1.0129 |
| Spectrum off | 298 | 53 | 67 | −1.0462 |
| Spectrum half | 307 | 22 | 27 | −.9793 |
| Structure off | 290 | 56 | 78 | −.9677 |
| Structure half | 306.5 | 31 | 37 | −.9482 |
| Original catalogue | 269 | 82 | 125 | −1.1728 |

The direction reversed relative to the discarded retrospective union. A winner produced by model X is already a hard negative for X whenever X is wrong. Here both nominating models share the simpler catalogue architecture. Their hardest mistakes can favor a more distinct model on this restricted challenge. The two model rankings on these selected rivals tell us that local does distinguish some of the rivals the simpler family finds confusing. The much larger whole-catalogue loss still determines model selection. The result argues against disabling the interactions after training as a general fix. The next useful comparison is to vary negative exposure during training while retaining the two towers, including independently cross-fitted leaders that one model family over-ranks. Compare all policies on all targets against their own nominated rivals, retaining misses. The current hardware precision and sampling checks leave no strong evidence that inference arithmetic caused the aggregate deficit.

Repeat with `scripts/host/cpujob --mem 3G --threads 2 --name local-cross-rival-read --time-limit 59s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=2 .venv/bin/python -u -m scripts.discovery.local_cross_read` while the signed full catalogue storage is present. The script retains no dense outputs.
