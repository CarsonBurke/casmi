---
idea: discovery-incidence
title: Infer discovery prevalence from blind spectral witnesses
status: open
since: 2026-12-11
pitch: Recover discovery odds on unseen chemistry by counting independently corroborated proposals in the unlabeled batch.
---

# Infer discovery prevalence from blind spectral witnesses

## Claim

A writer reading a new collection may be far more likely to supply missing answers than it was on training chemistry. A large surplus of highly ranked new proposals that also beat all incumbents under an inverse model is a measurable witness of this event. Weakly ranked proposals from the same writer can estimate how often it happens by chance. Use this excess and its sampling uncertainty to infer the collection's discovery rate, then distribute that probability among queries by their own competing evidence. The search ranking, candidate set and conditional order of discoveries all remain intact. The model can respond to chemistry outside the training distribution without learning the collection's identity.

## Attempts

### 2026-12-11: Top-minus-tail witness calibration

[36294](../experiments/2026-12-11_discovery_incidence.md) gave +.00187 vs global on 839 leave-library and +.00114 on mixed family folds. Feeding the training cohort's witnesses instead produced +.00237 on transfer. The model predicted 2.41 of 28 discoveries among 300 eligible Enveda-180 queries. The training witness hit zero of three positives in this fold. Separately accounting for class-conditional uncertainty gave a posterior count interval [0,297]. Survival of the training placebo and errors in the incidence estimates make fewer displacements a stronger explanation of the ranking gain.

Failure locus: inputs

### 2026-12-11: Sampling the calibration step

[36328](../experiments/2026-12-11_discovery_incidence.md) recomputed blind incidence and intercepts inside each family draw. This raised the primary SE from .00065 to .00126. The paired 95% interval now spans −.00131 to +.00369. The earlier interval was conditional on a particular realization of the receiving cohort's statistics.

Failure locus: comparison
