---
idea: acquisition-origin
title: Infer how the measured precursor value was generated
status: open
since: 2026-12-12
pitch: Infer the source of every precursor mass and the joint uncertainty of its chemistry and acquisition instead of imposing a common tolerance.
topics: formula-adduct, forward-model, inverse
---

# Infer how the measured precursor value was generated

## Claim

A precursor field can be a theoretical ion rounded for distribution, a measured monoisotopic peak, the center of an isolation window or an isotope shifted by the choice of adduct and charge. The measurement process determines which precision is legitimate. Learn the probability of each acquisition process from the observable decimal precision, repeated acquisitions, precursor envelope, coherent product errors, charge offsets and chemistry. Preserve the full carrier and isotope posterior across alternative formulas. Supervise the true molecular composition with every offered alternative, and condition separate losses on trustworthy carrier and isotope witnesses only. Apply a common likelihood to both retrieved and newly composed molecules. Marginalize acquisition identity and mass uncertainty when assigning products and losses. A competition instrument whose acquisition process differs from public curation then receives a physically appropriate interpretation without inferring truth from a dataset name.

## Attempts

### 2026-12-12: Measured acquisition regimes

[Acquisition regime](../experiments/2026-12-12_discovery_acquisition-regime.md) separates exact metadata prevalence and carrier uncertainty before fitting over complete blinded inventories.

Failure locus: pending
