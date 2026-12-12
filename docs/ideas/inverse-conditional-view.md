---
idea: inverse-conditional-view
title: Subtract the inverse read reproducible from physical observations
status: open
since: 2026-12-12
pitch: Condition a single inverse on which measurement evidence the ion likelihood can use, and teach it to supply the remaining likelihood ratio without double charging the same observations.
topics: inverse, forward-model, training-recipe
---

# Subtract the inverse read reproducible from physical observations

## Claim

Most structures can be dismissed using a cheap learned reading of a measurement. Some deserve a detailed calculation of fragmentation and observation likelihood. Once that calculation is made, the same ion should not get full weight again from the fast reader. Treat the detailed physical observation as an explicit subexperiment. Let the inverse estimate both absolute decisions on the complete acquisition and which of those decisions are recoverable from the subexperiment. The log ratio of these predictions contains exactly the conditional evidence still available in the rest of the measurement when both are calibrated. Preserve evidence for structures that the detailed calculation cannot distinguish, even if a model of independent fragments assigns them the same physical likelihood.

Use one inverse and its real observation law on the same candidate support throughout. Resolve the overlap at the scale of individual acquisition, product or loss, with uncertainty in path and charge assignment. Split shared features by their physical origin before amplification by learned nonlinear functions. Learn the conditional ratio by marginalizing over plausible completions of each subexperiment and testing what is predictable with and without the missing observations. Keep the unconditional decision on the full acquisition for retrieval. Recover the remaining distinguishing evidence before comparing the admitted structures, accounting separately for the information used to select each composition.

## Attempts
