---
idea: conditional-site-residual
title: Infer transferable corrections from what the model gets wrong in other chemical families
status: open
since: 2026-12-12
pitch: Learn how evidence transfers using errors on new families and their actual search rivals, then infer which chemical and ion observations justify changing the rank of a molecule.
topics: inverse, training-recipe
---

# Infer transferable corrections from what the model gets wrong in other chemical families

## Claim

Use the molecules and spectra of independent families as a conditional error memory. For every live menu the model already implies a distribution of graph features. Compare what the correct graph actually contains to the expectations of this distribution. Estimate which disagreements recur on other families in the presence of the same measured ion, bond context or template relation. Use the variation between the real competitors to measure how informative the corresponding observations were. Large sets of undistinguishable rivals should count as one uncertain decision.

Train how strongly to transfer each kind of evidence from cases that did not contribute to the corresponding error estimate. Contrast evidence from the mass of the observed fragment with evidence from its complement, modeled alternatives, and acquisition. Let sparse contexts borrow from their supported parents. Estimate selection propensity, reliability, and query-specific likelihood separately. Give the model a posterior over the value of changing each assignment, retrieving another molecule or making another chemical edit. Use the measured corrections to improve the retrieval projection itself and its unfinished proposals. A branch without evidence may ask for a new observation or proposal without moving a correct leader.

## Attempts

### 2026-12-12: Honest conditional moments at four bond radii

[First transfer experiment](../experiments/2026-12-12_discovery_transfer-residual.md) tests separate posterior corrections from chemical support, measured fragments and losses, and licensed catalogue attributes.

Failure locus: pending

### 2026-12-12: First transferred conditional probabilities

[38684](../experiments/2026-12-12_discovery_transfer-grade.md) improves supplied-composition RR by .01414 without public evidence and .06451 with it. Holding both graph and public effects fixed, the direction of the added evidence is correct in 84.86% of 449 matched two-key exchanges with no family repeated. Posterior confidence on missing catalogue entries and the historical masked population remains poor. The model only learns from indexed rivals. The next attempt should condition on the physical cut itself and learn what it means for a graph to have been generated.

Failure locus: inputs
