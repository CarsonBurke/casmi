---
idea: deployment-chemistry
title: Learn an acquisition likelihood that survives a shift in molecular composition
status: open
since: 2026-12-12
pitch: Give scarce chemistries sufficient gradient mass and train likelihoods that can still identify spectra if search priors fail.
topics: inverse, training-recipe, architecture, forward-model
---

# Learn an acquisition likelihood that survives a shift in molecular composition

## Claim

The spectrum of a nitrogen-free glycoside or polyoxygenated natural product can carry diagnostic chemistry unfamiliar to a reader trained almost entirely on nitrogen compounds. Train ion production, assignment and repeated measurement quality on the full selection of permitted standards. Retain the observation process that produced each measurement. Compare molecules in the actual ambiguous inventories where the physics must decide. Derive chemical strata from formula and features of measured support and avoid making the gradient budget for an entire dissociation family proportional to how often a reference laboratory happens to study it.

The physical likelihood has two jobs. It should identify a molecule from measured evidence in isolation and update the probabilities of a prior search process. An effective correction on heavily selected reference data need not transfer when the identity distribution or confidence of that search changes. Integrate the likelihood risk over possible levels of confidence in the search system, including complete prior failure. A trained network should use the same physical representation across all of them. Measure between-formula calibration independently from conditional structure discrimination.

## Attempts

### 2026-12-12: Detached supplement and oxygen support

[Deployment repeat](../experiments/2026-12-12_discovery_deployment-repeat.md) compares a single repeat reader on the supplement alone, uniform mixed data, square-root balancing and a dual objective of transferred and neutral physical likelihood.

Failure locus: pending
