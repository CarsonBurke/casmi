---
idea: prefix-coverage
title: Choose structures by posterior coverage of competing prefixes
status: open
since: 2026-12-12
pitch: Predict whether a support-constrained prefix already contains a correct metric key, then solve its full reciprocal-rank decision exactly, including route collisions and unoffered answers.
---

# Choose structures by posterior coverage of competing prefixes

## Claim

A spectrum model can learn the probability that each attainable set of guesses covers the correct molecular identity. For a fixed depth, that event accounts for correlated proposals, uncertain equivalent drawings, and a missing key. Decompose expected reciprocal rank into a weighted sum of prefix success probabilities with the actual utility cliff after position 25. A path through competing prefixes can be optimized exactly when each source supplies an ordered sequence. More generally, a calibrated distribution over distinct answer keys induces the same events. Keep the complete event structure during search, use value of new coverage to allocate proposal work and train on actual discoveries including those that never return a payable guess.

## Attempts

### 2026-12-12: Exact two-route decisions conditional on leading scores

[Decision audit](../experiments/2026-12-12_discovery_prefix-coverage.md) holds within-route ordering fixed on each Structure menu and solves the 25-position interleaving directly.

Failure locus: pending

### 2026-12-12: Evidence ceiling for two head contrasts

[38465 and 38479](../experiments/2026-12-12_discovery_prefix-coverage.md) found .004481 available RR under the observed supplied-inventory prevalence by knowing every answer position while preserving each list. Even on the same sample, monotone fresh-prefix decisions on both the head difference and the ratio of conditional head concentrations could recover at most .001328. A held-family empirical policy achieved −.000294 vs catalogue, +.002183 at illustrative 15% missing. Position-specific confidence improves over the one-path solution at .15 but shows no resolved gain over the previous conditional rule.

Failure locus: inputs
