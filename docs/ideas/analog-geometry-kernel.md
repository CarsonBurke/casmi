---
idea: analog-geometry-kernel
title: Conditional geometry of measured analogs
status: building
since: 2026-12-12
pitch: infer how similarity in spectrum space moves with chemical changes by comparing donors to one another and asking which proposed structure predicts the measured contrasts
topics: analogs, inverse, library-matching
---

# Conditional geometry of measured analogs

## Claim

Each spectrum defines a local response surface around its structural neighbors. Predict the spectrum's distances from measured neighbors from a candidate's distances from their structures. Two close chemical donors with unequal spectral agreement identify a direction of change. A frequently sampled neighborhood can count as a single witness when every spectrum agrees, yet resolve a substitution when responses diverge. Estimate that local mapping with a covariance model over the donor drawings, conditioning separately on product ions and losses, instrument and collision regime. At full strength the inference can learn both a metric and which peaks it should preserve, generating and pricing the missing graph whose response best interpolates these observations.

## Attempts

### 2026-12-12: Fixed drawings and learned conditional evidence

[Analog geometry kernel](../experiments/2026-12-12_discovery_analog-geometry-kernel.md) uses the exact similarity geometry of eight measured donors and the real scalar 128-way orders. Compare a physical residual built from direct and shifted spectral agreements with and without conditioning on the structural Gram matrix.

Failure locus: pending
