---
idea: spectrum-rival-update
title: Compare the same drawing against the alternatives that can actually displace it
status: open
since: 2026-12-11
pitch: Learn how much probability should move between proposed structures by comparing evidence over the entire set of plausible rivals.
topics: neural-ranker, prior-shift, training-recipe
---

# Compare the same drawing against the alternatives that can actually displace it

## Claim

A molecule's score should measure its evidence relative to competing explanations of these measurements. Compute the antisymmetric evidence for exchanging each pair of molecules over the same acquisition. Let a full distribution of plausible rivals determine which comparisons matter. Use these exchanges to refine probability across competing structures, and separately learn when to revise the support of whole formulas and generate new structures. Preserve every observation until each comparison that could depend on it. Train on the decisions a held search actually produces and recover the right graph even when its spelling or the origin of its proposal was unusual.

## Attempts

### 2026-12-11: Compare six writer channels against the Direct posterior

[37838](../experiments/2026-12-11_discovery_rival-field.md) preserved every supported formula's mass to 2.22e−15 log units. On 839 held by library, Δ+.00073 vs Direct and +.00070 vs uniform rival weights. On ordinary folds Δ+.00554. Fifteen of 31 exclusive answers gained rank but all stayed below first. Posterior weighting is unidentifiable after centering for any channel taking only two values.

Failure locus: inputs and objective. This conditional estimator had only the final decoder likelihoods and frozen competitor probabilities. It could not revisit original ion or atom evidence or adjust a whole formula's support. The held masked negative log loss improved a tenth as much as in ordinary folds.
