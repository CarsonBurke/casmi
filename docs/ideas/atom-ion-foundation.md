---
idea: atom-ion-foundation
title: Recover molecular identity by explaining scans from local atom environments
status: building
since: 2026-12-12
pitch: Train one representation of physical atom sites and measured ions through molecular, spectral, and joint completion tasks before conditioning on actual search rivals.
topics: architecture, inverse, forward-model
---

# Recover molecular identity by explaining scans from local atom environments

## Claim

Treat each measured ion as a partial observation of the molecule. Learn a distribution over the atom environments that could have produced it. Conversely learn which parts of a graph would be observable through each acquisition. A shared molecule encoder should recover unobserved structure from the rest of the drawing even when no measured spectra exist. A spectrum encoder should infer ion families across related scans even when no structure is reported. Joint training identifies the correspondence between them. The score of an isomer comes from whether its actual atom environments can jointly explain the entire observation, including the peaks that distinguish it from its closest competitors. The same correspondence guides which part of a proposed structure to replace when every retrieved structure fails.

## Attempts

### 2026-12-12: Train on the diagrams and ion measurements behind the catalogue comparison

[Atom and ion training](../experiments/2026-12-12_discovery_atom-ion.md) starts from the measured FIT queries with their hard alternatives.

Failure locus: pending.
