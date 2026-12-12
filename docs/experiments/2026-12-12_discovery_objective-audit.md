---
date: 2026-12-12
line: discovery
arm: objective-audit
status: completed
result: "38467 Structure on 18,038 TRAIN owners, formula supplied. Correcting all measured rivals adds .01468 RR vs .31544 for unlabeled rivals. Paired gradient 10.20× full CE on measured peers. 38488 passed 17 objective fixtures."
topics: training-recipe, inverse, eval-protocol, dev-panels
code: scripts/discovery/objective_audit.py, tests/test_discovery_objective_audit.py
---

## 2026-12-12 · Which competitors does the objective actually need to correct?

[38245](2026-12-11_discovery_rotation-exposure.md) measured exposure of held targets, [38122](2026-12-11_discovery_isomer-exchange.md) counted reciprocal errors and [38420](2026-12-12_discovery_join-grade.md) split losses by distance. Searches for pair gradients, measured blockers, posterior consistency and fitting identities found no current comparison of paired-loss gradients with physical training status across the entire held denominator. A small analytic example suggests that the worse-direction auxiliary can drive weak but real evidence to a tie. Check that against the actual code and quantify where gradients and achievable corrections lie in the [38364 Structure](2026-12-12_discovery_adaptive-grade.md) model. This is diagnostic, with no new training, selection, receiver query definition or reserve access.

Before reading scores by exposure, split every non-target slot into (a) a true FIT positive, (b) the answer of another receiver, (c) no labeled owner and drawn by 24-pass rotation, (d) neither labeled nor drawn. Trace ordinal identities from the authenticated FIT exclusions and rotation tape, never through a fingerprint match. On all 18,038 owner lists including 446 zero-credit misses, report exact RR@25 gain from removing individual classes of blockers, the simultaneous correction of all measured competitors, and their shares of exhaustive softmax non-target gradient mass. In the 40,395 same-formula receiver pairs simulate the paired objective on every observed peer together, computing the auxiliary score gradient and the exact supervised softmax gradient on those same receiver edges, as a frozen counterfactual. This uses receiver examples in place of FIT examples without updating weights, ignores train-time dropout, negative sampling and group chunking, and does not estimate parameter-gradient norms. Report what fraction of the paired error pressure is directed at an edge whose removal changes current RR, or at a query where fixing every other measured receiver would still leave zero credit. Also reconstruct the 24 physical training chunks to count missed measured contests and the actual loss trajectory from the sealed fit.

**Prediction.** Over 70% of full softmax non-target mass lies outside FIT and receiver positives. Fixing only measured competitors adds under .06 RR. Pair gradients summed on measured receiver edges exceed their full-softmax equivalents by over 2×. Less than half of the pair gradient mass is incident on a competitor whose removal alone would improve RR. A gradient can legitimately protect a decision that is already correct. These are measurements of local incentives, not causal effects on held performance. No generalization interval for descriptive census counts.

**Compute.** Synthetic tests via cpujob 2 CPUs, 3 GiB, 36s. Estimated 3–10 CPU-s (.0028 CPU-h), .9 GiB RSS vs 1.6s/.45 GiB imports. Physical read via cpujob 2 CPUs, 5 GiB cap, 59s. Expect 11–27 CPU-s (.0075 CPU-h), 4.4 GiB mapped process RSS, 1.4 GiB anonymous vs 8.2 CPU-s and 3.62 GiB mapped RSS by 38245 plus a minimum one sequential pass over the 352.7 MB row, signed-tape authentication, and 24 group intersections. No new persistent arrays. Witness and grade numbers remain in this record.

### 2026-12-12 · 38462 and 38467

38462 passed all three controlled examples including the paired slope counterexample, exact tied-subgradient parity and role-aware rank checks. Pytest 3.72s and .49 GiB sampled anonymous. [38467](../../scripts/discovery/objective_audit.py) loaded 38360 Structure at slot 3, rebuilt the exact 38214 selection, identified all 5,003 negative contacts and verified every target's counts against 38364. Baseline .57697218125. 13.17 CPU-s, 3.995 GiB process RSS, .608 GiB sampled anonymous. Aggregate gradient refers to derivatives with respect to off-diagonal logits at the same frozen scores under the stated counterfactual. The presence of a measured owner is defined by the two TRAIN roles only.

| Other candidates on lists containing the answer | Positions | Above | Tied | Exhaustive wrong logit mass | Owners improved by removal | Δ RR on 18,038 |
|---|---:|---:|---:|---:|---:|---:|
| Never drawn and unlabeled | 74,756,000 | 657,701 | 20 | .69147 | 7,065 | +.181592 |
| Drawn and unlabeled | 10,734,296 | 109,425 | 7 | .23880 | 3,386 | +.050868 |
| FIT positive | 325,579 | 5,301 | 1 | .05041 | 1,092 | +.009692 |
| Another receiver | 80,790 | 1,444 | 0 | .01932 | 494 | +.004819 |
| All measured | 406,369 | 6,745 | 1 | .06973 | 1,526 | +.014682 |
| All unlabeled | 85,490,296 | 767,126 | 27 | .93027 | 8,950 | +.315442 |

Removal of all measured competitors adjusts scores less than forecast. Effects overlap. A measured rival has higher average error probability than a random competitor. There are many more unmeasured rivals. Neither repair is deployable. Even a perfect fix for measured logit mistakes only recovers .01468 if the other positions do not change. The 446 misses stay at zero.

Across the 24 real schedules, 719,719 of 720,057 unordered FIT isomer pairs met at least once. There were 10,619,837 encounters, 193,111 in all 24 passes and 10,562 singleton owners. Final per-owner training 64×BCE 2.83387, retrieval .00765, expanded .02699 and residual paired .00645. At epoch 1 those were 5.80431, 3.06027, 4.33333 and 1.53367. At epoch 8, 4.10423, .05077, .15337 and .08748. Absolute losses do not give parameter-gradient magnitudes.

Counterfactual paired penalty summed over receiver observations has 2,262.970 wrong-logit gradient mass vs 221.877 from full catalogue CE on the same 80,790 edges, a 10.199× ratio. On edges where a single correction gains RR, 538 edges, 29.07% vs 62.59%. Where correcting all other receiver answers still leaves no credit, 8,233 edges, 57.16% vs 2.41%. On already-first queries 3.77% vs 27.14%. This confirms the gradient forecasts. It does not prove the auxiliary harms generalization.

### 2026-12-12 · Posterior objective and compute forecast before fixtures

Searches for Bregman, capped simplex and smoothed rank found no implementation. [Winner-rank regret](../ideas/winner-rank-regret.md) optimizes source interleaving. [Posterior award](../ideas/posterior-award.md) instead smooths the Bayes value over the entire menu, one term for each top-k boundary. Implement the exact finite-menu loss as a stand-alone function in [posterior_award.py](../../src/casmi/inverse/posterior_award.py). Include an explicit miss class where requested. Compare against direct capped-simplex projections, autodiff, tied and extreme confident errors, spacing at 25–26, censored menus and sampling. Expect the pure award term to go flat for confidently wrong two-label support. Adding ordinary cross entropy should restore a correct-class logit derivative below −.99 on a wrong gap of 100. Predict excess expected loss at the weak symmetric tie will be positive for a truth bias of .506 instead of .5 with τ=.02. CPU-only fixtures via cpujob 2 CPUs 3 GiB and 43s, estimate 3–13 CPU-s (.0036 CPU-h), .85 GiB RSS vs 1.6s/.4 GiB import floor. Count the exhaustive FIT workload analytically using only the authenticated population vector. No GPU, new grades or allocations under data.

### 2026-12-12 · Fixture correction

38482 passed 11 checks and rejected an incorrect lower bound in the sampled-posterior fixture. The target's full score includes rank-two credit .5. Replace the bound by the exact expected value log(10) + .5 + the smoothed penalty for two deterministic leaders and 99 equal residual slots. No change to the objective. Repeat with the declared fixture budget.

### 2026-12-12 · First numerical checks and exhaustive cost

38483 passed 12 tests in 1.86s, .49 GiB sampled anonymous. Dense bisection of the allocation problem agreed with the sorted-event solver on variable and masked lists. At τ=.02 and truth probability .506 the award loss gives .0009 excess expected loss for a tie. The confident wrong example has zero pure award gradient and negative log likelihood restores logit derivative −1. One 9× stronger rival among 100 equally sampled alternatives gives full loss 2.8211 versus sampled loss below .1 with the standard draw correction.

The authenticated 051f5810 layout gives 31,766,682 distinct non-FIT competitors and 361,032,314 total owner interactions after including every same-formula FIT positive exactly once. Full 1,152-byte competitor projection 36,595,217,664 bytes, largest menu 43,744. 5,184,597 of those interactions are on menus with up to 768 non-FIT alternatives. Check this maximal width numerically alongside BF16 shift/permutation and saturated top-1 with equal residual probabilities. Same fixture budget. No model fit.

### 2026-12-12 · Review of masks and conditioning

38486 passed 15/15 tests in 2.01s, .48 GiB anonymous. Lead noted that a valid zero probability and a padding slot could be interleaved in the second sort, giving correct values but a wrong partial derivative on valid zeros. Partition sorted entry/exit events to reuse their marked ordering and remove the second sort. Compare an independent active-face Jacobian on scattered masks including valid zero probabilities and a null-only row. Stress equal leading probabilities with τ=.02 and .002. Same fixture envelope.

### 2026-12-12 · 38488 and design read

[Full audit](../reports/opt-objective-2026-12-12.md) gives the proof, limitations, candidate-block cost and proposed matched experiment. [38488 fixtures](../../tests/test_inverse_posterior_award.py) and the [paired checks](../../tests/test_discovery_objective_audit.py) passed 17/17 in 1.94s with .47 GiB anonymous. On a scattered mask the independent FP64 bisection and centered Jacobian agree including exact-zero real positions and a null-only row. Near ties at τ=.02 gave maximum FP32 errors 4.55e−7 loss and 2.99e−6 probability derivative, growing to 4.16e−6 and 5.76e−5 at τ=.002. The implementation uses the masked sorted order and a single event sort. The proper-score claim applies to a complete fixed menu observed without the answer. No GPU or full model training was performed for this loss.
