---
idea: paired-writer-evidence
title: Use agreement between a molecular writer and its no-analog intervention as evidence
status: open
since: 2026-12-11
pitch: Infer whether a structure is supported by a spectrum using both the support it retains without analogs and the support supplied by measured examples.
topics: generation, writer, neural-ranker, eval-protocol
---

# Use agreement between a molecular writer and its no-analog intervention as evidence

## Claim

Measure the evidence for each proposed graph across deliberate changes to the writer's access to examples. A retrieved sample may supply a decisive motif. It can also induce copying of an irrelevant structure or attachment. Ask the same molecular model to explain the measurement with and without the retrieved examples. Preserve the probability and concentration of the alternatives under each condition. Model correlated draws, alternative traversals, structural aliases, different chemical constraints, and censoring by finite search. Estimate how this evidence changes the relative probability of each structure against all others. A molecule that the model can construct independently may deserve to outrank established alternatives even when its apparent database support is absent. Ultimately marginalize over plausible chemical explanations and learn how exemplars should influence each part of an answer, while keeping a route to discovery when all neighbors are misleading.

## Attempts

### 2026-12-11: Paired K16 likelihoods on the fixed Direct roster

[37708 and 37722](../experiments/2026-12-11_discovery_free-pricing.md) preserve sequence likelihoods, route budgets, relative gaps and agreement from two additional 256-draw emissions. On 839 owners, writer-only RR improved .07778 across family folds and fell .08310 holding out whole libraries. The primary weighted effect was +.00006 [−.00388,+.00370]. In the Enveda-held fit only three writer-only positives remained in 410 training owners. On 28 held positives the new score terms helped once and harmed 27 times against the strongest Direct rival. Ordinary folds reversed those counts. Chemistry and positive prevalence change with library. This test leaves graph-level marginal likelihood and cross-source learning open.

Failure locus: training-signal. Sparse support for the decision on generated keys coincides with the reversal. Additional writer draws alone did not close the held-library gap.
