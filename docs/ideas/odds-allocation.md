---
idea: odds-allocation
title: Target reciprocal rank by allocating each prize with smooth posterior odds
status: open
since: 2026-12-12
pitch: Learn honest winning probabilities while directing updates to close, decision-changing rivalries at all 25 ranks, regardless of the absolute scale of the posterior.
---

# Target reciprocal rank by allocating each prize with smooth posterior odds

## Claim

Treat each cutoff k in a ranking award as an allocation of exactly k places. Allocate them to maximize expected concave utility under the reported posterior. Train on the utility actually realized by the true structure. The best possible report is the true posterior because it selects the best allocation. Choose utility whose marginal return is a power of the odds of exclusion, so one logistic threshold per cutoff solves the complete decision. Giving two equal-prior candidates the same amount of evidence should have the same physical interpretation if the rest of the population is weak or strong. Anchor the smooth decision utility with likelihood to correct confident mistakes, account for unreachable answers and reward experiments and candidate generation by the decision value of the information they deliver.

## Attempts

### 2026-12-12: All 25 capacities on the calibrated response

[Odds allocation](../experiments/2026-12-12_discovery_odds-allocation.md) uses two exact smooth odds utilities and a winner-only counterpart on every signed raw FIT competition. Compare the full trained posterior to the otherwise identical 40469 scalar.

Failure locus: pending

### 2026-12-12: Ranked exposure vs measured chemistry

[40645/61/62](../experiments/2026-12-12_discovery_odds-allocation.md) rank − scalar +.00011/−.00118 prospective/history. The two sharper objectives had small prospective gains with the opposite historical sign. The price Jacobian can change the gradient direction after calibration and matched binary scaling does not guarantee matched updates at every menu width. No useful net move in the predeclared primary comparison.

Failure locus: objective
