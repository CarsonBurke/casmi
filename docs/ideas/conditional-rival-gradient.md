---
idea: conditional-rival-gradient
title: Correct the probability mass of a rival conditional on observing it
status: open
since: 2026-12-12
pitch: Estimate each rival's gradient conditional on its own inclusion so an occasional near tie has the same influence as in exhaustive structure retrieval.
topics: inverse, neural-ranker, training-recipe
---

# Correct the probability mass of a rival conditional on observing it

## Claim

Train a single reader to minimize retrieval risk against all physically possible structures at the measured precursor. Use every observation of a rare confusable rival to estimate its full-population gradient. An observed rival is one known structure. Charge its weight once inside its own normalization, estimate the remaining denominator from other evidence, and correct its gradient for how rarely it was visible. Learn or integrate the unobserved tail independently of the tested candidate, including the risk that another, stronger competitor would have changed the ranking credit. This would let inexpensive training match the decisions learned by exhaustive retrieval, including the rare comparisons that determine the first few ranks on very large catalogues.

## Attempts

### 2026-12-12: Uniform rotating draws

[Risk](../experiments/2026-12-12_discovery_risk.md) tests finite-population conditioning on each sampled alternative. The estimator shrinks the resulting gradient geometrically toward ordinary sampled softmax to control its second moment. Inference uses a single unchanged catalogue network.

Failure locus: pending. Sampling 32 alternatives cannot identify every omitted tail. The tested correction concerns stochastic optimization with an approximate denominator.

### 2026-12-12: Evidence on rare gradients

[38318 and 38328](../experiments/2026-12-12_discovery_risk.md) found a large increase in the expected strongest-rival gradient, with at least 110-fold larger second moment on 2,377 paid wide catalogues. The fitted estimator lost .01387 RR@25 over 18,038 supplied inventories.

Failure locus: objective. One large correction when a rival occasionally appears leaves high variance and still represents only a fraction of the desired retrieval gradient. [Online replay](rival-replay.md) attempts to spread the comparisons.
