---
idea: forward-checkpoint-ensembles
title: Average complementary Forward checkpoint likelihoods
status: open
since: 2026-11-28
pitch: Pool the likelihoods of independently trained Forward checkpoints to cancel estimation error at exact-key decisions.
---

# Average complementary Forward checkpoint likelihoods

## Claim

On one spectrum and one physical candidate list, checkpoints make different errors even under a common molecular fragmentation law. Pool their candidate likelihoods before comparing keys. The pool can yield a better estimate than the strongest individual model. Test whether the improvement survives the incumbent's Forward-dependent decisions and preserves the value of the emitted score across acquisition regimes.

## Attempts

### 2026-11-28: Four overlapping V4 complements plus stock

A fixed arithmetic mean of five log-likelihood vectors gains +.02485 [.01194,.03794] on 1,181 locked W1 same-formula owners. The held-family subset gains +.01629 [.00341,.02882]. T4 inference is five model passes. External checkpoint scores and issued composition effects remain unmeasured. [Exact W1 read](../experiments/2026-11-28_ideate-system_forward-checkpoint-ensemble.md)

Failure locus: none
