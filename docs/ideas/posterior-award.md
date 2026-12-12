---
idea: posterior-award
title: Make reciprocal-rank credit a proper posterior loss
status: open
since: 2026-12-12
pitch: Train on a smooth Bayes value of the exact award so the gradient prioritizes the score boundaries that matter while preserving honest posterior odds.
topics: inverse, training-recipe
---

# Make reciprocal-rank credit a proper posterior loss

## Claim

The best expected reciprocal rank is a convex sum of the probabilities in each optimal top-k set. Smooth each top-k value by charging a quadratic cost for allocating inclusion mass and derive the corresponding proper scoring rule. Train the molecular posterior directly on this rule together with likelihood for confident errors, uncovered answers and poorly recovered tails. The same posterior supports discovery, ranking and the decision to promote a novel molecular graph. It should condition on the actual menu selected without the label, including the event that no returned graph is correct. Optimize search on improvements in attainable Bayes value, so exposing a new winner has value exactly when its evidence changes the optimal action.

## Attempts

### 2026-12-12: Exact finite-support objective and a local counterexample

The [objective audit](../experiments/2026-12-12_discovery_objective-audit.md) distinguishes a calibrated posterior from the worse-direction paired auxiliary and tests a tensor implementation of the smooth score. This is an analytic and numerical test on fixed supports.

Failure locus: pending

### 2026-12-12: Numerical checks

[38488](../experiments/2026-12-12_discovery_objective-audit.md) passed 17 fixtures, including an independent dense oracle, an exactly saturated wrong answer, absent and censored choices, and scattered zero-probability slots. [The audit](../reports/opt-objective-2026-12-12.md) distinguishes exact posterior risk from a biased sampled menu and estimates exhaustive costs. Trained improvement remains unmeasured.

Failure locus: none

### 2026-12-12: Real top-128 menus with a missing-answer outcome

[The conditional reader](../experiments/2026-12-12_discovery_rel-reader.md) compares likelihood with and without the award on the same out-of-fold search results. A correct molecule outside the menu contributes a miss.

Failure locus: pending

### 2026-12-12: Partial recovery of a failing conditional model

[38570](../experiments/2026-12-12_discovery_rel-reader-grade.md) gave +.03454 [.02657,.04251] vs pure likelihood, which overfit to .09825 FIT NLL and 7.689 on held owners. Both lost to original retrieval. A relative gain under overfitting has yet to transfer to a competitive model.

Failure locus: unexplained

### 2026-12-12: Train on a physical posterior

[Withheld ion](../experiments/2026-12-12_discovery_withheld-ion.md) trains on distinct reached decisions with real support and measured alternatives. Two smoothing scales test saturation and gradient noise.

Failure locus: pending

### 2026-12-12: Measured 39425 and 39484

[Attribution and raw grades](../experiments/2026-12-12_discovery_withheld-ion.md). Sharp posterior reward had a sparse, heavy-tailed gradient. Despite weighting a relevant decision, −.002987 [−.004905,−.001069] supplied vs topology. Smooth was closer. Neither compared new formula offers during training.

Failure locus: objective
