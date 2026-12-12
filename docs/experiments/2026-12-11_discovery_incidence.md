---
date: 2026-12-11
line: discovery
arm: incidence
status: completed
topics: writer, prior-shift, eval-protocol, shortcut-leakage, generation
result: "839 leave-library, excess vs global +.00187 [−.00131,+.00369] recalibrating per draw. Training-cohort control +.00237. Estimated 2.41 of 28 concentrated discoveries."
---

## 2026-12-11: incidence (discovery)

Can [unlabeled proposal corroboration](../ideas/discovery-incidence.md) repair the leave-library discovery failure? [36227 and 36245](2026-12-11_discovery_anchored-writer.md) found −.00138 vs global on exposure-purged transfer. Anchored odds ranked well within library but failed across libraries (.85353 vs .37190 AUROC). Search found [absence EM confounded by score degradation](2026-11-29_ideate-chem_common-null-absence-recovery.md), [prior adaptation losing .015](2026-11-09_legacy_test-time-prior-adaptation-on-stage-2-do-not-serve.md) and [acquisition weighting increasing transfer error](2026-12-11_board_acquisition-shift.md). No evidence found for this particular spectral witness.

Freeze the previous conditional writer ordering and anchored log odds from each corresponding training fold. The only change is a common shift of every writer-only logit in the unlabeled receiving batch, leaving all relative orders within each route unchanged. Solve for a mean predicted discovery probability equal to the estimated rate among eligible owners offering a new structure. Never change the prediction for a query without new keys. A witness requires the same new key to beat every retained search key strictly on both inverse retrieval and predicted Tanimoto. These heads share an encoder. No independence assumption between them. Test five estimators without tuning.

1. Primary **excess** compares the fraction of queries with any witness among the first four of sixteen native ranks to the fraction with any among the last four. Queries witnessing both are neutral. Use the posterior mean of the positive part of this difference under a Jeffreys Dirichlet on the three outcomes. This is an incidence proxy. It assumes comparable accidental hits across ranks and adequate sensitivity.
2. **Calibrated** fits the first-quartile witness sensitivity and false-positive rate using only the corresponding family-purged training labels. Under a label shift model, marginalize both Beta posteriors and an unknown Jeffreys prevalence using exact beta-binomial convolutions. Use expected fraction of discoveries in this target batch. Report latent count intervals to show under-identification.
3. **Mixture** fits standard label-shift maximum likelihood on anchored target odds assuming stable class-conditional distributions. Infer training prevalence from the mean anchored score on training queries. Use the same common shift constraint. Numerical probability bounds 1e−9 and 1−1e−9.
4. **Reversed** swaps the two native quartiles only in the primary estimator.
5. **Source** substitutes the training cohort's unlabeled witnesses for the receiving cohort's.

The estimator receives anonymous arrays of native ranks, physical scores and anchored logits. Only calibrated uses additional labels, restricted to training. No supplied origin, family, spectrum metadata, public result or historical availability. No label or class partitions in an inference batch. The external judge groups a whole held library as the receiving batch in transfer, a mixed held family fold in ordinary evaluation. Thus the former can benefit from acquisition-homogeneous batches and cannot support a claim for a mixed deployment in isolation.

Use scripts/discovery/incidence*.py to replay all 25 prior grades with pinned data, controls, weights, truth and rosters. Compare 35 arms including all five treatments under both splits, with the 8,192-draw paired family bootstrap and centered simultaneous exact bounds for all pairs separately on each population. Conditional on batches and frozen upstream fits. Primary exposure-purged 839 leave-library excess minus matched global. Also score against direct and anchor. Report exact, masked, members, pooled event discrimination, calibration, predicted counts, and the 845 sensitivity. Previous non-nesting risk and eight historical scan exposures remain. No held confirmation or promotion. Predict excess improves over anchor and reverses the leave-library gap by up to .002 vs global. Expect the reversed and source controls to trail it and standard mixture to underpredict on the concentrated library.

One projected read, 26 batch calibrations, scalar likelihoods and 8,192 family reductions. Floor ~1.5 CPU-s for the read and .6 GiB resident from 36245 plus ~2 CPU-s for simultaneous inference. Expect 4–15 CPU-s and .8–1.6 GiB RSS with two CPUs, 3G cap and zero GPU-s. Save aggregate data/tmp/discovery_20261211/incidence.json.

### 2026-12-11 · Registered result

[Job 36294](../../data/tmp/discovery_20261211/incidence.json) reproduced every grade of the previous 25 arms on both populations. Six tests passed, including the exact one-query predictive distribution, quartile interchange, label independence, target permutation and held-only score changes. CPU 6.67s, peak RSS .855 GiB, anon .67 GB. Exact intervals below use the existing .85 member and .15 masked weighting. Simultaneous column covers 595 contrasts conditional on these 35 methods, evaluated batches and historical fits. Neither bootstrap reflects uncertainty in the upstream training or selection of this study after previous development reads.

| Population and split | Excess | Global | Direct | Anchor | Excess − global, pointwise 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|---:|
| 839 leave-library, primary | .78567 | .78380 | .78118 | .78242 | +.00187 [+.00055,+.00311] | [−.00052,+.00426] |
| 839 mixed folds | .78791 | .78677 | .78786 | .78845 | +.00114 [−.00069,+.00327] | [−.00260,+.00488] |
| 845 leave-library | .78213 | .78043 | .77812 | .77981 | +.00170 [+.00046,+.00282] | [−.00051,+.00391] |
| 845 mixed folds | .78488 | .78374 | .78721 | .78541 | +.00114 [−.00084,+.00330] | [−.00270,+.00498] |

Primary excess − global on members +.00123 [+.00038,+.00209], masked +.00551 [−.00153,+.01231], PUB +.00280, E180 +.00365 and np250 +.00011. 45 owners gained, six lost. Exact vs matched anchor +.00325 [+.00119,+.00588], direct +.00449 [−.00378,+.01235], v32 +.01269 [−.00019,+.02617], v13 raw-window +.00290 [−.02051,+.02364], v13 original −.02153 [−.04522,−.00067]. All five simultaneous intervals cross zero.

| 839 transfer arm | Δ vs global | Simultaneous 95% | Predicted in E180 vs 28 | Predicted elsewhere vs 3 | AUROC | Log loss | New RR sum | Existing RR loss vs tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Excess | +.00187 | [−.00052,+.00426] | 2.41 | 8.13 | .73985 | .17927 | 3.278 | .172 |
| Calibrated | −.03906 | [−.06415,−.01397] | 89.77 | 61.53 | .86016 | .26140 | 16.377 | 39.873 |
| Mixture | −.03854 | [−.05792,−.01916] | <.01 | 87.79 | .54178 | .90478 | 0 | 27.399 |
| Reversed | +.00078 | [−.00118,+.00274] | .42 | 6.19 | .68022 | .21794 | 1.816 | .537 |
| Source | +.00237 | [+.00008,+.00465] | 3.22 | 5.89 | .83275 | .15214 | 4.353 | .553 |
| Anchor | −.00138 | | .94 | 26.98 | .52970 | .21738 | 3.058 | 2.679 |
| Global | 0 | | 1.63 | 34.57 | .45582 | .21656 | 3.101 | 2.031 |

The primary ranking prediction held, but the mechanism did poorly. Conservative insertion recovered most of its gain through fewer displacements of existing answers. The training-batch placebo beat excess by .00050 [−.00009,+.00122] pointwise on transfer and lost by .00079 on mixed folds. Its favorable simultaneous bound against global is conditional on this menu. It was a control. For excess the 8,186 within-library pair AUROC stayed .85353 by construction, while the 16,800 between-library pair AUROC rose from .37190 to .68446.

The concentrated library had 12 early and 10 late witnesses, seven in both groups. That small surplus failed to recover 28 genuine positives. The corresponding training set witnessed zero of three positives and 18 of 406 negatives. Marginalizing these uncertain sensitivity rates with a Jeffreys prevalence prior gave an Enveda-180 posterior count interval [0,297] of 300. Its high pooled AUROC concealed costly over-insertion. Shifts in unlabeled witness counts do not establish discovery rates under such weak class-conditional support. No score here establishes transfer of the proposed prevalence correction to a new acquisition mix.

### 2026-12-11 · Post-read registration for uncertainty in the receiving batch

The simultaneous lower bound of the training witness control against global is only .00008. The paired bootstrap in 36294 held every probability shift constant. Records search found no prior resampling of these shifts. Use scripts/discovery/incidence_resample.py to rerun the two witness calculations of interest, excess and source, on each of the same 8,192 family draws of the 839 leave-library population. Recompute both the inferred rate and the shift matching it within each resampled batch. Preserve upstream coefficients, family exclusions, score tolerance, denominators and the 85/15 exact definition. No additional model. Compare to the fixed-shift CIs, observed negative-draw fractions and a sensitivity width using the previous 595-pair critical value with the new SE. This last calculation is descriptive, since we do not refit every other arm in each draw. Predict wider intervals and loss of the favorable sensitivity bound on source.

Floor one projected read and ~14M weighted query probabilities per root step, with vectorized calibration and ranking only on the relevant comparisons. Floor 2.5 CPU-s, .65 GiB. Expect 5–18 CPU-s and .9–1.7 GiB RSS, two CPUs under 3G cap, zero GPU. Aggregate data/tmp/discovery_20261211/incidence_resample.json.

### 2026-12-11 · Prefer the intervals that propagate batch uncertainty

[Job 36328](../../data/tmp/discovery_20261211/incidence_resample.json) reproduced the original fixed-shift point estimates, SEs and percentile bounds within 1e−11. Weighted Newton solves and explicit repetition agreed on fixtures. Rank tests included moves of the answer, relative ties, rank 25 and misses. Two tests passed. CPU 3.92s, peak RSS .817 GiB and anon .46 GB. These comparisons hold training coefficients and the set of libraries fixed while recomputing both cohorts' anonymous witness counts and the receiving batch shifts inside each family draw.

| Transfer comparison on 839 | Δ exact | Fixed → recalibrated SE | Recalibrated pointwise 95% | Nonpositive draws | Old critical value × new SE sensitivity |
|---|---:|---:|---:|---:|---:|
| Excess − global | +.00187 | .00065 → .00126 | [−.00131,+.00369] | 12.5% | [−.00279,+.00653] |
| Source − global | +.00237 | .00062 → .00098 | [+.00024,+.00417] | 1.49% | [−.00125,+.00598] |
| Excess − source | −.00050 | .00033 → .00153 | [−.00427,+.00204] | 73.8% | [−.00616,+.00517] |

The primary paired interval now crosses zero. For source the earlier positive simultaneous lower endpoint vanishes in the sensitivity calculation. This last column uses the earlier critical value and does not claim joint coverage after recalibration. Fixed-prediction bootstrap precision can be misleading for methods estimating even a single scalar on an unlabeled evaluation batch. The effect is particularly large for the contrast between the two cohort statistics.
