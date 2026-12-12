---
idea: physical-decoy-agreement
title: Identify formula evidence from agreement against exchangeable alternatives
status: open
since: 2026-12-12
pitch: Turn within-formula log evidence into a formula likelihood ratio by measuring its agreement with the retrieval probabilities relative to random allocation.
topics: architecture, inverse, formula-adduct
---

# Identify formula evidence from agreement against exchangeable alternatives

## Claim

A reader trained on alternatives under a supplied formula can learn log odds between structures. A common shift of every structure in the formula leaves those odds unchanged. When the formula is uncertain, direct use of those scores turns the arbitrary shift into evidence. Instead estimate the likelihood of the observed agreement between the retrieval and fragmentation terms under correct and incorrect chemical assignments.

On a retained formula let p be the normalized retrieval weight of each structure and d its additional fragment evidence. The model predicts log(sum p exp(d)). Under a uniform random permutation of which drawing receives each fragment score the expected likelihood equals mean exp(d). Subtract that log expectation to keep evidence of agreement. This cancels any common shift of the physical field and leaves every within-formula comparison intact. More generally use a null assignment constrained by opportunity, common chemistry and selection, integrating rather than sampling its expected support. Learn that law on independent menus that include failures. Calibrate the resulting likelihood as evidence about the composition while retaining the full posterior over structures, missing structures and unretained groups.

## Attempts

### 2026-12-12: Exchangeable retained structure support

[Path formula mass](../experiments/2026-12-12_discovery_observed-path-mass.md) compares the uniform permutation expectation to original evidence, direct physical scores and conserved retained mass.

Failure locus: pending

### 2026-12-12: Uniform assignment over the retained formula

[39283/84](../experiments/2026-12-12_discovery_observed-path-mass.md) gained .00513 [−.00032,.01058] over fixed mass on raw prospective decisions but lost .01322 [.00529,.02115] to freely updating with physical terms. Historical retained formula loss fell .6555→.4271, while RR fell .01028 [−.00973,.03028].

Failure locus: objective and comparison. Uniform assignment cancels all physical formula evidence on singleton and flat-weight groups. The selected decoys are also far from exchangeable across chemistry, exposure and source. A better treatment needs a branch-specific physical null with negatives drawn across admissible competing compositions.
