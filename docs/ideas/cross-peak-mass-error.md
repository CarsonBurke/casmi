---
idea: cross-peak-mass-error
title: Use independently anchored mass error to resolve fragment assignments
status: open
since: 2026-11-28
pitch: condition all product-ion assignments on one scan calibration constrained by independent ions, then use held products to compare physical paths
topics: forward-model, np-chemistry, eval-protocol
---

# Use independently anchored mass error to resolve fragment assignments

## Claim

A measured spectrum contains a common calibration state that couples all product-ion masses. Infer that state from independent shared ions or lock masses, then ask whether each candidate can jointly explain the held ions without moving the calibration to suit itself. This transfers across scaffolds, separates nearly isobaric product hypotheses, and prevents a permissive fragment vocabulary from winning by independent loose matches. Couple continuous mass residuals to charge and reaction paths in a spectrum likelihood.

## Attempts

### 2026-11-28: split-anchor monoisotopic comparison

Common-ion anchors show coherent offsets on 464/1,178 W1
physical pairs. Correcting the shared shift produces zero
truth-directed sign changes on the signed native loss rosters.
NP500 right-versus-signed-wrong gain is .000 [−.261,+.273]
over the 22 jointly calibrated physical owners, and reversing
the correction performs at least as well. The result bounds
this specific narrow-kernel margin. [Assay](../experiments/2026-11-28_ideate-chem_mass-error-coherence.md)

Failure locus: objective
