---
idea: recurrent-loss-calibration
title: Infer precursor mass jointly from recurrent exact products and complementary losses
status: open
since: 2026-12-12
pitch: Reconstruct a precursor from every product as a calibrated ion plus an exact complementary loss, sharing one uncertainty distribution across all observations.
topics: formula-adduct, retrieval-recall, forward-model
---

# Infer precursor mass jointly from recurrent exact products and complementary losses

## Claim

A spectrum contains many estimates of its own precursor. A measured ion belonging to a recurring elemental composition anchors the calibration curve independently of any candidate. A neutral loss recurring across unrelated families plus the calibrated product constrains a second estimate of precursor mass. Integrate these estimates under one uncertain calibration per scan, and retain conflicts for diagnosis. Require true elemental conservation between the ion and the loss. Infer the molecular inventory, calibration and fragment assignments together, using learned event likelihoods across families and an explicit accidental-match process. Pass constrained assignments and root uncertainty to the structure reader and writer. This exploits repeated chemical transformations even for an unlisted molecule whose precursor mass and exact product pattern have never appeared together.

## Attempts

### 2026-12-12: Joint product and complementary mass calibration

[Charge calibration](../experiments/2026-12-12_discovery_charge-calibration.md) measures inferred precursor mass using recurrent exact products and complementary losses over disjoint training families, against the complete physical early and retained structure orders.

Failure locus: pending

### 2026-12-12: Product and loss adjustments on raw inventories

[39760 and 39765](../experiments/2026-12-12_discovery_charge-calibration.md) increased prospective formula first by 15/1,438 but lost 2/845 historical and worsened historical conditional NLL .992→1.147. Late independent-reader effects +.00194 and +.00078 had simultaneous family intervals spanning zero. Training used only declared root risk sets and treated observed precursor metadata as another physical measurement across acquisition origins. Exact metadata and sign controls conflict with that assumption.

Failure locus: inputs, objective
