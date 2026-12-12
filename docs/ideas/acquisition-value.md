---
idea: acquisition-value
title: Price each additional physical score by expected reciprocal rank gained
status: open
since: 2026-12-12
pitch: Spend physical computation where an unpriced candidate could displace an incumbent at a paid rank, adjusting as more alternatives are examined.
topics: metric-key, shortlist, retrieval-recall, inverse
---

# Price each additional physical score by expected reciprocal rank gained

## Claim

A measurement with a chemically unsupported, confident database leader can be a better use of additional scoring than one whose diffuse candidates are spectrally indistinguishable. The value of acquiring another graph response is the change in expected decision utility, conditional on the measurement, known candidates, costs, posterior uncertainty and alternative routes to future proposals. Integrate over possible outcomes before paying that cost. This applies to unexamined database entries, hypotheses about a new composition and novel structures. A single reader first covers the paid ranks, then acquires additional evidence across all owners in order of expected value per unit of remaining computation. The ideal mechanism learns response uncertainty from previous acquisitions made under known preferences. An answer currently competitive under the prior need not be the best use of the next score.

## First test

Use the empirical dispersion of physical evidence in the initial 25 candidates to infer the possible gain when a later candidate enters the top 25. Additional alternatives reduce the expected payoff of a further offer. Under an exchangeable likelihood approximation marginal gains decrease along the prior ordering, so one global priority queue suffices.

## Attempts

### 2026-12-12: Ragged physical budgets

[Adaptive depth](../experiments/2026-12-12_discovery_selection-depth.md) measures actual physical ranking and answer reversals after changing depth among queries at fixed work.

Failure locus: pending

### 2026-12-12: 40376 exposed result

[Adaptive depth](../experiments/2026-12-12_discovery_selection-depth.md) tested 201,984 additional physical positions using the complete 39963 reader. Strict work-matched dynamic RR changed by −.001453/−.000593 on historical/prospective. Perfect prefix choice with the same pilot in this issued union could gain at most +.01452/+.00961, and +.00512/+.00432 among timsTOF. All observed new firsts came from ranks 129–256. The dynamic method reaches each of the six exposed prospective new firsts but loses six earlier firsts by reducing depth elsewhere.

Failure locus: inputs. The assumed unseen evidence distribution, estimated from only the highest-prior 25 alternatives, concentrates acquisition excessively while the reader rarely overturns the old leader at great depth. Static utility and the rank-pressure correction both exhibit this trade. The opportunity for a learned acquisition model remains open, particularly when the alternative is buying new proposals or different evidence rather than one more member of the same ordered list.
