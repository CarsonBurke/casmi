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

### 2026-12-12: Separate physical input and comparison authorities

[41192 and 41222](../experiments/2026-12-12_discovery_atom-menu.md) verified the four menu axes, donor routing and internal family split, with measured spectra shared between the two historical menus. Grade raw logits independently before considering score additions that preserve formula and source evidence.

Failure locus: pending. The historical archive includes decision-layer exposure. The internal split only protects against direct reader fitting on held families.

### 2026-12-12: Local scoring and exposure to real competitors

[41285](../experiments/2026-12-12_discovery_atom-menu.md) measured +.01372 and +.00572 standalone joint over global ion on two exposed catalogue releases. Both simultaneous intervals span zero. Retained log loss increased across all three menus. Restricting W1 competition to members on 571 reached member answers raised joint RR .03858→.28313, still below the matched archive .86855.

Failure locus: inputs and objective remain confounded. The reader learned from real indexed negatives. The generated competitors on W1 introduce another distribution of graph features. Within-source competition alone does not recover the missing evidence.

### 2026-12-12: Context transfer across menus

[41275/85](../experiments/2026-12-12_discovery_atom-ion.md) local compatibility gained .01372 historical and .00572 prospective over the global score with both intervals crossing zero. It worsened calibration on all three panels.

Failure locus: negatives. The head sees three mandatory price leaders as negatives, so even a well fitted classifier can downweight chemistry characteristic of leading candidates. The size of that effect remains unresolved.

### 2026-12-12: Exchangeable rival selection

[Uniform](../experiments/2026-12-12_discovery_atom-uniform.md) samples a subset with equal inclusion likelihood for every possible answer.

Failure locus: pending.

### 2026-12-12: Conditional pairing across disconnected molecular components

[Masked partners](../experiments/2026-12-12_discovery_masked-partners.md) masks two actual bridges, removes all cross-component paths and forces the model to distinguish two equal-field anchors. Opposite-end retrieval gives a second signal even when a graph lacks a resolvable switch.

Failure locus: pending.

### 2026-12-12: Local terms under exchangeable training

[41290](../experiments/2026-12-12_discovery_atom-uniform.md) restored positive local contributions at inference. Historical .18129→.21261 and prospective .39891→.44566. Both simultaneous intervals clear zero. W1 still .05287, .32176 among members conditional on a member answer.

Failure locus: inputs. W1 contains many generated competitors absent from the FIT menus. The within-member deficit also persists.
