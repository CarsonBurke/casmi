---
date: 2026-12-11
line: discovery
arm: anchored-writer
status: completed
topics: writer, metric-key, generation, eval-protocol, shortcut-leakage
result: "839 after exposure removal, leave-library Δ−.00138 [−.00399,+.00055] vs global. Ordinary folds +.00168. Holding out Enveda-180 leaves 3 discovery positives."
---

## 2026-12-11: anchored-writer (discovery)

Does [preserving search order](../ideas/source-preserving-insertion.md) retain the benefit of direct spectrum scoring for discoveries? [Choice 36169 and 36183](2026-12-11_discovery_choice.md) measured leave-library member loss −.00686 vs global, with −.00704 from shared answers and +.00015 from writer-only rivals. [Incumbent transfer](2026-12-11_discovery_incumbent-transfer.md) traced .05858 of the masked difference to the sequence of database and generated answers. The colleague studying that partition suggested a no-insertion control and a separate calibration read. Records search found no prior conditional insertion on this roster. The following partition is different. It separates Writer V5 offers absent from the search slate from all existing search answers, including edits.

Freeze one two-stage model. Keep the published global logits for every search and shared key and outside event under the corresponding held fold. Conditional on a writer-only answer, add a monotone regularized residual to the global writer logit using relative direct inverse score, predicted Tanimoto and bit log odds from the signed 36154 observations. Fit this conditional softmax only where a new key is the truth. Separately fit binary discovery odds over all training queries with new offers. Offset by best new native logit minus the log-sum-exp of all competing search and outside logits. Include an intercept, best inverse advantage penalized by log relative writer rank, best predicted Tanimoto advantage and log search margin. Constrain both advantages nonnegative and the margin nonpositive. Use unit L2 on slopes. All features are available at issuance. The binary target is whether the correct answer is in this writer-only set. An empty set receives probability zero. Weights depend only on the matching training subset. Directly inserting the learned mass times the within-writer distribution preserves every relative search logit and keeps the source probability unchanged under adding weaker alternatives.

Use `scripts/discovery/anchor*.py`. Primary is transfer against the corresponding global under whole-library exclusion plus removal of the three historical exposure families before fitting or grading. Also report the full 845, ordinary family-purged five folds and all six supporting views. Require all prior scores to reproduce. Two diagnostic controls keep the global new-source mass and only redistribute it using the conditional fit, or send all new keys to the tail. Include the full menu of previously trained same-policy arms, v32, both v13 references, V5-only and equal. Simultaneous intervals on all exact pair differences under the 8,192-draw centered family bootstrap separately for each population. Conditional on the archived models and earlier adaptation. No selection across the two populations. Historical oracle interventions which read v13 scores to alter this policy cannot be issued on these lists alone.

For the primary comparison report novel-key gains and costs to existing answers separately, plus disclosure of hit counts, binary AUROC, average precision, Brier and log loss. Estimate a split-specific uncertainty interval for the score change on each side. Predict positive leave-library gain over global (.001–.004 exact), a member cost <.001 and more masked gain from calibrated insertion than from conditional ordering alone. Only 32 new-key answers were present on 845, so uncertainty remains high. No tuning, held data or competition scores. One projected read, 26 two-stage fits over ≤845 owners and 8,192 family reductions. Floor 1.5 CPU-s and .6 GiB resident based on choice attribution. Expect 3–10 CPU-s, .8–1.6 GiB RSS with a 3G cap and two CPUs, 0 GPU-s. Save aggregate data/tmp/discovery_20261211/anchor.json.

### 2026-12-11 · Registered result

Job 36227 [scores, source calibration, rank gains and costs](../../data/tmp/discovery_20261211/anchor.json) used 4.19 CPU-s, .830 GiB peak RSS and .63 GB peak anon. 36226 passed four tests including adding a weaker key below both source maxima, no novel offers, held relatives' labels and tied calibration. Original global, gate, controls and previous model grades reproduced for all views. Below “redistribute” uses the conditional physical fit with unchanged global source mass. “Tail” keeps the existing search order with all writer-only keys after the 25.

| Population and split | Anchored | Redistribute | Tail | Global | Anchored − global, pointwise | Simultaneous over 300 pairs |
|---|---:|---:|---:|---:|---:|---:|
| 839 leave-library, primary | .78242 | .78413 | .78381 | .78380 | −.00138 [−.00399,+.00055] | [−.00550,+.00274] |
| 839 ordinary | .78845 | .78732 | .78504 | .78677 | +.00168 [−.00070,+.00414] | [−.00268,+.00603] |
| 845 leave-library | .77981 | .78083 | .78050 | .78043 | −.00062 [−.00260,+.00093] | [−.00382,+.00259] |
| 845 ordinary | .78541 | .78436 | .78209 | .78374 | +.00168 [−.00074,+.00413] | [−.00270,+.00606] |

Primary anchor vs v32 +.00944 [−.00392,+.02307], v13 raw-window replay −.00035 [−.02393,+.02028], original v13 −.02477 [−.04811,−.00381]. All three simultaneous intervals include zero. The transfer prediction failed. On 604 members −.00202 [−.00505,+.00016] vs global, on 235 masked +.00225 [−.00097,+.00596]. Compared to sending discoveries to the tail, anchor recovered 3.058 total RR from 31 new answers while displacing 2.679 total RR from existing answers. All new answers are in the masked portion, which receives less per-query weight. The primary weighted contribution of new answers vs global was −.00003 [−.00032,+.00023] and of all others −.00135 [−.00397,+.00056]. Redistributing within the original mass gave +.00033 [−.00016,+.00103] vs global, simultaneous [−.00073,+.00140].

The exposure-purged ordinary folds looked different. C3 +.01890 [+.00810,+.03336], members −.00136 [−.00351,−.00003]. New answers alone improved from .15207 to .28583, contribution +.00265 [+.00107,+.00475]. Under leave-library this changed to .10003 vs .09864. Pooled source calibration on the 837 owners with new offers follows. Observed positives 31.

| Split and model | Sum predicted | AUROC | Average precision | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Ordinary global | 33.51 | .6335 | .0481 | .03782 | .16873 |
| Ordinary anchor | 30.96 | .7851 | .2383 | .03286 | .14013 |
| Leave-library global | 36.20 | .4558 | .0320 | .04104 | .21656 |
| Leave-library anchor | 27.92 | .5297 | .0371 | .04082 | .21738 |

The [native audit](../../data/tmp/discovery_20261211/raw-v5-grade.json) found 28 of 32 new-key answers among 141 Enveda-180 masked owners. Removing this library and relatives before fitting leaves four positives on the full panel or three on the exposure-purged panel. Ordinary folds after exposure purge see 20–27. This raises a concern that pooled calibration may combine within-library evidence with fold-dependent prevalence. No held confirmation or promotion.

### 2026-12-11 · Post-read calibration decomposition

Using only the existing coefficients, reconstruct each held discovery probability. Split the rank-based AUROC numerator into comparisons within one receiving library and comparisons between libraries. Compare predicted and observed positives within Enveda-180 and elsewhere. Predict higher AUROC within a library than across libraries under the exposure-purged leave-library fit. No further fits, changes to scores or tuning. No claim that a library-specific correction is identifiable for test. CPU job 3G, two CPUs, zero GPU. Floor one read of projected slates and features plus 31 positive ranks, ~1.4 CPU-s and .6 GiB. Expect <5 CPU-s and <1.1 GiB RSS. Save data/tmp/discovery_20261211/anchor_diagnose.json.

### 2026-12-11 · Within-library signal and between-library shift

[36245](../../data/tmp/discovery_20261211/anchor_diagnose.json) reproduced all calibration metrics exactly from fixed coefficients, CPU 1.83s, .801 GiB RSS and .58 GB peak anon. Five tests passed in 36244, including tied rank pairs. Pooled AUROC over 24,986 positive-negative pairs is the count-weighted mean of the two rank columns. They share many owners and are descriptive only.

| Split and method | Within library, 8,186 pairs | Between libraries, 16,800 pairs | Enveda-180 predicted vs 28 | Elsewhere predicted vs 3 |
|---|---:|---:|---:|---:|
| Ordinary global | .79086 | .55679 | 6.03 | 27.48 |
| Ordinary anchor | .88480 | .73655 | 8.99 | 21.97 |
| Leave-library global | .79062 | .29268 | 1.63 | 34.57 |
| Leave-library anchor | .85353 | .37190 | .94 | 26.98 |

With Enveda-180 withheld, anchor AUROC on those 300 queries was .85320 and average precision .39445. Across the remaining 537, three positives give little support for precise estimates. The poor pooled AUROC is consistent with competent within-library discrimination and strongly misaligned odds between fits. Even the apparently calibrated ordinary total 30.96 vs 31 conceals large opposite errors. The anchor's hard preservation rule succeeded. Existing search key scores were invariant. The empirical source probabilities still inherit the training distribution. Inferring a future discovery rate from a library label or the development proportions has no support from this study.
