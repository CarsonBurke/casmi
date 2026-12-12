---
idea: conditional-rival-sampling
title: Train against informative molecular rivals with exact conditional odds
status: building
since: 2026-12-12
pitch: Correct the loss for the probability of drawing each possible rival set so that even adaptively chosen hard alternatives train the full molecular odds.
---

# Train against informative molecular rivals with exact conditional odds

## Claim

A reader that repeatedly sees a plausible molecule as a forced negative can learn to penalize the very chemistry it ought to prefer. Use a conditional likelihood in which every proposed answer explains both the measurement and which rivals were sampled. Sampling is then an experimental design choice. Concentrate computation on the molecules that expose uncertain site assignments while retaining support for every possible answer. Train on rival subsets from independent exponential races and condition on the first excluded arrival time to obtain exact odds in a small batch. The inference score needs neither the sampler nor the other molecules.

## Attempts

### 2026-12-12: Exponential race on cross-fitted leaders

[Race](../experiments/2026-12-12_discovery_atom-race.md) pairs corrected and uncorrected training on identical subsets.

Failure locus: pending.
