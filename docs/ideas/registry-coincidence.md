---
idea: registry-coincidence
title: Use missed natural-product registrations to price a written answer
status: open
since: 2026-12-12
pitch: Infer the local probability of undocumented chemistry from how often independent registries miss structures found by each other.
topics: catalogue-prior, generation, np-chemistry
---

# Use missed natural-product registrations to price a written answer

## Claim

Model the size of the unseen population that competes with measured structures. Every cross-registry omission is an observable case of a chemically real molecule that a public retrieval policy could have missed. Estimate the unseen probability by composition, family and sampling domain, combining agreements and disagreements between independent collections with the rates of reporting close analogues. Spend that probability on proposals in proportion to their structural and spectral evidence, reserving the share that is unavailable even after writing.

## Attempts

### 2026-12-12: Coincidence of two natural-product lists

[Selection capture](../experiments/2026-12-12_discovery_selection-capture.md) uses public overlap and source-specific controls on the acquired compositions of two frozen releases.

Failure locus: pending

### 2026-12-12: Nearly nested captures

[39643](../experiments/2026-12-12_discovery_selection-capture.md) finds 1,142 shared and 52 LOTUS-only observations where COCONUT has 11,117 exclusives. No composition with a LOTUS-only record supports an offered written key. The overlap-based correction mainly suppresses writer mass, costing .00085 historical and moving +.00033 prospective.

Failure locus: inputs
