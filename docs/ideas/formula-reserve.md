---
idea: formula-reserve
title: Carry formula probability to structures absent from a public catalogue
status: open
since: 2026-12-12
pitch: Infer acquisition evidence for each composition even when none of its public structures is the analyte, then share the posterior between the observed and unseen structures that explain it.
topics: formula-adduct, generation, catalogue-prior
---

# Carry formula probability to structures absent from a public catalogue

## Claim

A molecular composition can be obvious in a spectrum when every catalogued drawing of that composition is wrong. A probability for the spectrum under that composition should integrate the plausible structures outside the catalogue. Represent a shared molecule population, observed through selective recording in catalogues and instruments. Infer the acquisition under both public structures and the unseen distribution conditioned on observation itself. The two possibilities compete for the same composition mass. A new valid proposal realizes some of the missing mass in proportion to its evidence and sampling probability. Redrawing an existing molecule cannot create extra mass. A model that integrates unknown structures accurately can rank the formula even on a complete catalogue miss and assign a high-probability new drawing once it finds one.

## First test

Measure the easiest opportunity for a writer that inherits formula support from an existing physical reader. Give every represented formula one perfect proposal, remove a common fraction of its public mass, and spend that fraction on its proposal. Formula rank determines whether a perfect proposal can come first among competing proposals. The minimum fraction to beat public structures identifies support that is technically present but uncompetitive. Contrast masked and genuinely absent answers separately.

## Attempts

### 2026-12-12: Visibility after chemistry and public selection

[Cross-formula replay](../experiments/2026-12-12_discovery_selection-cross.md) studies how an occupancy prior changes the latent opportunity on two missingness regimes.

Failure locus: pending

### 2026-12-12: Composition unavailable versus concentrated visible mass

[39991](../experiments/2026-12-12_discovery_selection-cross.md) sees 22/22 naturally unindexed Enveda-180 compositions first with .99929 mean physical posterior. A perfect single writer per composition needs median .441 fraction of that formula's mass to beat visible competitors. Across 89 total natural holes, 40 have no represented composition under the original vocabulary. The opportunity changes drastically by source.

Failure locus: inputs
