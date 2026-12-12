---
idea: proposal-specificity
title: Test what each discovery path implies about a specific candidate
status: open
since: 2026-12-11
pitch: Learn the odds added by each proposal path among alternatives with matched formula and spectral fit.
topics: neural-ranker, generation, likelihood-q, shortcut-leakage
---

# Test what each discovery path implies about a specific candidate

## Claim

Model generation as an observation process. Distinguish the evidence that a source has an answer from the evidence that one of its candidates is the answer. A proposal record is informative about a specific structure if it discriminates that structure from alternatives at equal formula and spectral fit. Learn a conditional likelihood ratio against competing assignments of the same paths to the same alternatives. Calibrate source probability separately against database coverage and missing answers. This preserves a useful preference between isomers under changes in the fraction of questions the catalogue can answer.

## Attempts

### 2026-12-11: Separate source and within-source effects of generated evidence

The [frozen intervention](../experiments/2026-12-11_posterior_proposal-intervention.md) reassigns complete discovery records among generated candidates. On 238 masked development questions, same-formula permutations cost .07801 [.05485,.10182] expected RR@25. Restricting additionally to groups of eight spectrally adjacent alternatives leaves a .06304 conditional loss and .00648 source loss. Freezing all five discovery flags instead leaves no measurable joint loss at −.00065 [−.00247,+.00088]. All-zero support identifies the decoder route exactly. This establishes sensitivity on the observed support, while route reproducibility and owner exclusion throughout generation remain unverified.

Failure locus: inputs
