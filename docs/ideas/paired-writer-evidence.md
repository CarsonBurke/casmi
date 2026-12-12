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
