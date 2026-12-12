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

### 2026-12-12: Co-supported products are abundant, much of their power needs two boundaries

[40288/89/95](../experiments/2026-12-12_discovery_product-power-opportunity.md) show 1,105 of 1,710 clean supplied within-composition errors have identical K1 product sets with at least two in one scan. Shared products in scans with at least three of them carry 38.6% of selected subprecursor power on these errors, 75.3% with K2. Existing hazard already captures most support-count advantages.

Failure locus: comparison. Opportunity and oracle concentration alone do not establish that relative power is predictable from the available chemical states.

### 2026-12-12: Give each acquisition one normalized allocation likelihood

[Matched 39845 ablation](../experiments/2026-12-12_discovery_conditional-product-power.md) predicts bounded yields for one- and two-boundary routes, assigns incomplete support to background, and compares direct plus auxiliary power objectives with all explicit prior physical power channels removed.

Failure locus: pending

### 2026-12-12: Assistance learns substantial power while the original reader keeps the stronger raw rank

[40422–24](../experiments/2026-12-12_discovery_conditional-product-power.md) assisted−rotated supplied joint +.00156 [.00023,.00289] and raw structure NLL −.00898/−.02370. Raw ranking versus original cross −.00235/−.00512, unresolved. Allocation-only versus explicit erasure gains +.00194 [.00037,.00351] supplied, little raw.

Failure locus: inputs. This reader intentionally trades away precursor and absolute power as well as abundance differences across acquisitions. It identifies some usable within-scan signal but does not test whether conditioning on the full spectrum and attachment chemistry can improve the complete ranking.

### 2026-12-12: Equal measured locations have nearly identical power predictions

[40470/71/72](../experiments/2026-12-12_discovery_conditional-product-power.md) measure 1.077 vs 1.073 units on 928 matched clean supplied rivals under the assisted allocation, despite a .388 mean gap overall. Within-scan rotation changes the assignment of 94.9% of the common power weight. There is genuine measurement transfer but little calibrated distinction when the route types cover the same product positions.

Failure locus: training-signal. A competitive objective dominated by offers with different mass support and an auxiliary objective scored only on the correct structure give little explicit pressure to predict structure-specific residuals.
