---
idea: forward-ensemble-distillation
title: Distil a calibrated consensus spectrum reader into one Forward model
status: open
since: 2026-11-28
pitch: Learn the stable native likelihood consensus from independent Forward fits at the cost of one reader at inference.
topics: forward-model, training-recipe, eval-protocol
---

# Distil a calibrated consensus spectrum reader into one Forward model

## Claim

Independent fits see identical physical evidence and can place learned spectral likelihood in different regions of fragment and noise space. Their mean log likelihood can suppress errors that vary across fits. A single student can learn that consensus under the real monoisotopic observation law and retain the discrimination benefit while using one stock-size forward pass. Distil the repeated stable structure/acquisition signal as a conditional density, anchored to measured peaks so the student need not inherit every correlated teacher error. This approach can extend to ensembles that span sources and physically complementary readers once they score the same admitted observations.

## Attempts

The [registered ensemble and student experiment](../experiments/2026-11-28_ideate-prior_forward-stock-ensemble.md) uses four full-data stock fits, two CE views, an observed-centroid geometric target and the exact V4 vetoes.

### 2026-11-29: Full-data teacher and student implementation

Five deterministic CPU fixtures checked native per-centroid reconstruction, normalized geometric targets, gradients and the signed positive-layout alignment. The three independent full-data fits were cancelled before their first attempt, so the teacher and student were never run on the GPU.

Failure locus: comparison. No fitted student or full-data ensemble was available to read. [Experiment](../experiments/2026-11-28_ideate-prior_forward-stock-ensemble.md)
