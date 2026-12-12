---
idea: mass-within-cell
title: Preserve ion support while recovering continuous variation inside each selected cell
status: open
since: 2026-12-12
pitch: Condition each ion on the local distribution of unrounded masses after allocating representation capacity, so measuring an ion more accurately never costs another observation its position.
---

# Preserve ion support while recovering continuous variation inside each selected cell

## Claim

Let an ion position represent the measured distribution of its contributors. Preserve their unrounded m/z, complementary losses, acquisition identity and relative abundance within each position. Integrate over local mass uncertainty and let competing molecular explanations query these distributions at the precision their distinguishing fragments require. Separate the budget for distinct ion regions from resolution inside a region. A strong response near a grid boundary can then expose both its average position and its unresolved internal structure without taking capacity from weak, distant evidence.

One controlled realization starts with exactly the original 128 retained fragment positions and their original coefficients. For each, compute the root-intensity-weighted mean signed displacement from the center in local grid units. Use the same attenuation and scan weights that selected the position. Aggregate that scalar times the position's existing coefficient and embedding, and apply a zero-initialized shared linear map to the aggregate as an addition to the current spectrum projection. Share the dropout mask and position embeddings across both terms. At initialization this recovers the original projection exactly. The learned addition can depend on position through its embedding, with no need to train a sparsely observed fine lookup. An aligned control replaces each signed mean by zero while retaining the same operations and initialization. Dispersion, multiple local modes, and acquisition-conditional losses generalize the first moment when information about several contributors is needed.

[38187](../experiments/2026-12-11_discovery_continuous-spectra.md) varied placement before support selection. [38470](../experiments/2026-12-12_discovery_mass-displacement.md) measured large changes in which weak physical occurrences were retained at fixed capacity. [38138](../experiments/2026-12-11_discovery_scan-fit.md) tested projected scan products. None holds the original positions and scalar coefficients fixed while conditioning their embeddings directly on local sub-bin evidence.

## Attempts
