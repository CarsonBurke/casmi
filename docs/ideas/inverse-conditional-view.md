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

### 2026-12-12: Partition the existing sparse support

[40615–53](../experiments/2026-12-12_discovery_inverse-conditional-view.md) assigned each inverse token to contributing observations, keeping the original bins and acquisition context. On the production 40125 balanced products with 40205 like, subtracting half of the retained-anchor energy instead of half of all inverse energy changed exposed RR@25 by +.00159 history and −.00058 prospective. Fully subtracting the retained view lost .02571 and .02828. On the 1,438 prospective owners the anchor treatment reduced conditional loss by .01117 nats in the linear term and returned .01058 in finite-step cost.

Failure locus: inputs. A masked full-input inverse need not represent the marginal probability of an actual subexperiment. Physical summaries include omitted measurements and the fixed sparse support already depends on them. These facts limit the interpretation of subtracting its output.

## Revision 2026-12-12

Two likelihoods can be trained on a nested acquisition. Condition both on the same admissible candidate inventory independent of omitted evidence. Learn the posterior under the reduced measurement as a conditional expectation of the fuller posterior. Teach conditional changes where additional measurements separate actual confusions. Avoid arbitrary removal of a global scale by matching posterior moments under every intervention. In each acquisition choose the adjustment β that minimizes the formula-probability-weighted conditional KL from the reference to the new log energies plus β times the original inverse energy. Its derivative vanishes where the old and new expected inverse energies agree, and its curvature is the expected conditional variance. This controls the exact cost of a finite change, extending the local Fisher projection that allowed a 28.84-nat displacement on one of the exposed acquisitions.
