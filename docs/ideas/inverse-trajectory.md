---
idea: inverse-trajectory
title: Learn rare ion directions without sacrificing transfer across acquisitions
status: open
since: 2026-12-12
pitch: Make learning sensitive to rare structural contrasts and let the training support determine how much of a mass token's embedding transfers to a new acquisition.
topics: training-recipe, inverse
---

# Learn rare ion directions without sacrificing transfer across acquisitions

## Claim

Optimize the full identifiable spectrum-to-molecule map in directions of biochemical discrimination. Learn a low-variance response shared across neighboring ion contexts and innovations only where repeated independent observations support them. Adapt an embedding's update to its acquisition exposure. Rotate dense learned maps toward the useful but underrepresented singular directions of the gradient. Repeated formulas, acquisition channels and the abundant bit patterns of the catalogue then cannot determine the whole training trajectory. Preserve the indexable single-network energy while making genuinely local spectral differences discriminate between close structures.

## Attempts

### 2026-12-12: Separate the geometry of hidden updates from unsupported mass cells

[The trajectory experiment](../experiments/2026-12-12_discovery_trajectory.md) starts by reading the fitted linear maps and the empirical mass projection exposure. Hold data, candidate visits and the network shape fixed when applying the resulting intervention.

Failure locus: pending

### 2026-12-12: Weight participation under the actual acquisition powers

[38693](../experiments/2026-12-12_discovery_trajectory.md) found negligible whole-catalogue effect from support alone, +.00056 [−.00355,+.00467]. Polar plus two velocity windows lost .03338 while improving training loss. The explicit surrogate gained directions on equally weighted inputs, but its participation dropped 269.58→50.36 on the measured powers. On 169 closely matched isomer pairs, the joint arm assigned the two observations correctly 142 times vs 133, but both independent decisions won only 47 times vs 57. A useful next test measures actual nonlinear contrast directions and score offsets separately.

Failure locus: unexplained
