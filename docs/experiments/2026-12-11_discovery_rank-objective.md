---
date: 2026-12-11
line: discovery
arm: rank-objective
status: completed
result: "37994. Full .786137 vs .786987 on 839 held libraries. Dropping inherited order costs .19204 members and gains .10687 masked. RR loss vs retained likelihood +.002414 full, negative on ordinary folds."
topics: neural-ranker, decision-layer-2q, writer, forward-model
code: scripts/discovery/rank_objective.py
---

## 2026-12-11 · Separate loss, source reliability and lost observations

[37958](2026-12-11_discovery_common-choice-grade.md) placed 2/31 writer-only answers first with the full ranker versus 15/31 without search, old physical terms and source indicators. Removing those observations hurt the overall score .78699 → .60210. [37677](2026-12-11_discovery_c3-margins.md) found a −2.62 source cost. [Earlier ranker iteration](2026-11-23_ranker_iterations-after-xgb-parity.md) found negative effects in a different tree implementation of MRR weighting. Records search found no equivalent gradient experiment on the current joint observation bank.

[Conditional ranking](../ideas/conditional-ranking.md) attempt. Preserve the 37958 29-dimensional observations, role exclusions, candidates, comparators and fits. At each receiving library train on other libraries and exclude every related family. Secondary ordinary panel folds. Keep only the 839 roster with V5 contacts excluded. The judge binds all controls before evaluation. The reused data support diagnosis. Do not promote, inspect protected data or estimate a leaderboard delta.

**Objective.** The historical joint likelihood splits exactly into a conditional choice loss on represented answers, plus a binary loss for any answer being present. Both update the same coefficients. Fit conditional log loss alone, removing the update from the outside task. Then initialize at that fit and optimize smooth expected RR@25 under independent logistic rival comparisons. Use the exact distribution of the number of victories against the answer, with tail probability past 24 worth zero. These comparisons need not describe one coherent random permutation. It is a surrogate. Scale reward by four to match log loss gradient at a two-way tie, retain the same ridge and rank bounds. The infinite-capacity optimum sorts by conditional probability. A restricted learner need not reach that order with either loss.

**Representation.** Context allows the weight of search evidence to depend on agreement with all-candidate measurements, including competition against the best alternative. Ions augments the scalar measurements with per-scan evidence from the [37918 export](2026-12-11_v35_common-forward.md). Full combines both extensions. Without_origin removes nomination and historical search-only information, including gates, while retaining the new physical measurements. Neutral_e repeats full with [37962](2026-12-11_discovery_common-e-channel.md) suppressing retrieval inside the learned E correction. Common measured peak features stay fixed. Full_rr applies the same conditional reward objective to full.

**Predictions before fitting.** Primary full .7905 vs .786987 conditional on held libraries, 4/31 exclusive firsts, −2 member firsts, .647 masked. Forecast retained .7875, RR .7835, context .7880, ions .7890, full_rr .7860, without_origin .611 and neutral_e .7900. Overlap with earlier grades limits extrapolation. I would call a loss bottleneck only if the objective comparison at fixed observations moved .01 or more and the effect repeated on both feature sets. Similarly compare richer measurements to the matched context arm. Contrasts are two-sided. Report simultaneous intervals for the preregistered family, credit by role and number of member answers displaced.

**Budget.** CPUjob synthetic 2G 1 CPU 39s, estimate 2–9 CPU-s / .55 GiB RSS, minimum ~1.2 CPU-s/.28 GiB to import scipy and compile a single ragged dynamic program. Combined integration after receipt via cpujob 5G two CPUs 96s estimated 12–55 CPU-s / 2.0 GiB RSS, floor ~6 CPU-s/.9 GiB imports of the signed readers. Real scoring and paired draws costed separately by the independent judge. No GPU in the ranking fit.

### 2026-12-11 · Before grade, separate two confounds

Register three additional policies. Full_retained is the conditional likelihood fit with full observations, so both RR contrasts isolate the objective with no outside penalty. Unpriced removes just the two unconditional source intercepts. Unranked removes the four inherited nomination order and score terms plus every context interaction based on their rankings. It preserves the two source intercepts and the other measurements, including the outside task. The old search-only physical columns still betray availability. Predict .790, .752 and .735 respectively. Compare all three to conditional and full_rr to full_retained, full to unpriced and unranked. The judge counts 20 pairs over two splits.

### 2026-12-11 · 37994 outcome

37979 passed the exact gradient and invariance fixtures, including a 41-slot numerical derivative and hard rank 25/26 examples. [Judge and cost](2026-12-11_discovery_rank-objective-grade.md). Frozen full .786137 versus .7905 predicted. Masked .625015 vs .647, two exclusive firsts vs four and zero net member firsts vs −2. The loss change on represented outcomes gave +.000952 and +.002414 on libraries, negative on ordinary folds. The evidence extension over context alone gave −.001912. Neither meets the planned .01 criterion.

The larger trade-off comes from existing nomination ranks. Unranked .638932, unpriced .783761. The full model still leaves .141591 within-composition error of .153757 order loss. [Interpretation](../reports/rank-bottleneck-2026-12-11.md).
