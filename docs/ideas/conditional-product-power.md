---
idea: conditional-product-power
title: Allocate observed product power across competing cleavage sites
status: open
since: 2026-12-12
pitch: Predict the relative power of co-measured ions from directed fragmentation chemistry, then use their joint allocation to identify attachments even at identical masses.
topics: architecture, inverse, forward-model
---

# Allocate observed product power across competing cleavage sites

## Claim

Two structures can predict precisely the same high-resolution daughter masses. The neutral loss associated with each mass may be more favorable at one attachment than another. Collision settings, carrier, local electron transfer, surviving charge site and steric accessibility all modulate how the precursor's power is distributed among those products. A spectrum can distinguish the structures through these relative abundances even if every peak is compatible with both. Within a scan the abundance ratios remove nuisance concentration and detector scale. Neighboring collision energies identify the order in which different products emerge or disappear.

Learn a distribution of observed product power from directed candidate chemistry and acquisition conditions only. Sum competing routes to each physical peak, condition on the measurable products, and normalize over the entire acquisition. Include residual pathways for unknown products, coincidences, isotopes and interference. Model uncertainty over composition, calibration and energy. Use the likelihood of the simultaneously observed allocation, conditional on which products were observed, once per scan. Learn from the full assignments and counterfactual chemical alternatives jointly. Share the same physical mechanism with generation so attachment choices receive explicit instructions from the evidence that separates them.

## Attempts

### 2026-12-12: Locate equal-mass decisions under the operating physical model

[Opportunity assay](../experiments/2026-12-12_discovery_product-power-opportunity.md) measures available power at exact product matches, missed mass and how often competing structures explain multiple common products in one scan.

Failure locus: pending
