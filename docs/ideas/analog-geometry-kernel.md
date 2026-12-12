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

### 2026-12-12: Conditional geometry with fixed kernel

[40943](../experiments/2026-12-12_discovery_analog-geometry-kernel.md) on 1,438 prospective orders measured +.003518 over the physical scalar, −.000232 vs no covariance conditioning and +.000694 vs reversing the spectra. Simultaneous intervals contain zero. Retained NLL moved down .017, including .008 relative to reversing the matches. Weighted historical 845 lost .003888.

Failure locus: inputs and comparison. Query selection already carries association. A global linear projection may be estimating the density of known chemical witnesses or learning the specific role exclusions. It leaves molecular location and relative changes in individual ions unobserved.

### 2026-12-12: Conditional geometry of a centered response

[Directional contrasts](../experiments/2026-12-12_discovery_analog-direction.md) separate what the model learns from matching the donor set from what the model learns about the correspondence. The symmetric projection is the exact average score correction over all response permutations. A disjoint screening treatment removes every donor at or above .60 Tanimoto to any offered structure.

Failure locus: pending

### 2026-12-12: Directional transfer under donor screening

[40980](../experiments/2026-12-12_discovery_analog-direction.md) found the exact assignment contributed −.00118 RR over the permutation-symmetric projection while modestly improving log loss. About 84% of the symmetric gain occurs among 181/1,438 with any near contact. After screening, the simple vote gained .00303 prospective and .00064 historical, both uncertain.

Failure locus: comparison, inputs. The explicit geometric decomposition identifies the part sensitive to match permutation, yet chemically informative query selection still acts through the whole donor set. The available training data omit the correct family. Structural resemblance alone may be enough to recognize a deliberately impossible training label. Screened inference still requires a library of similarly prepared observations.
