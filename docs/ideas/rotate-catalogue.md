---
idea: rotate-catalogue
title: Cover more catalogue alternatives at fixed scoring cost
status: open
since: 2026-12-11
pitch: Train against an unseen slice of the entire eligible chemistry catalogue on each pass until every fitting query has faced every alternative at its formula.
topics: inverse, training-recipe, retrieval-recall
---

# Cover more catalogue alternatives at fixed scoring cost

## Claim

Draw consecutive windows of a uniformly ordered catalogue independently for each composition. Defer every repeat until all rivals have appeared. Consecutive passes expose the model to different structures and the chance of learning a shortcut from one small draw falls. Protect the true fitting identities against being sampled as negatives. Retain the distinct fitting structures in a separate exact channel. Preserve the same population correction, model capacity, scoring budget and update cadence as a fixed uniform sample. Cache each needed physical structure at most once.

In a model that reliably rejects known alternatives, the gap between performance on the repeated sample and on a new catalogue is itself evidence. By broadening coverage while training, the reader learns how molecular evidence transfers to unseen graphs.

## Attempts

### 2026-12-11: Twenty-four uniform catalogue passes

[Support issuer](../experiments/2026-12-11_discovery_rotation-support.md) conditions the first pass on the existing uniform sample, permutes the tail and traverses it before repeating any candidate. This isolates breadth from a change of negative difficulty or training schedule.

Failure locus: pending. The comparison requires independent regrading of actual fitted models.

### 2026-12-12: Effect on unseen exact rivals

[Matched grade](../experiments/2026-12-11_discovery_rotation-grade.md) measured +.00981 RR@25 for catalogue and +.00979 for the paired objective over 18,038 repeated TRAIN receivers with formula supplied. [Negative exposure](../experiments/2026-12-11_discovery_rotation-exposure.md) attributes 68.8% and 81.5% of these net gains to 9,723 eligible targets never observed in any negative draw. The comparison changes the breadth of exposure and how often particular alternatives repeat.

Failure locus: none. The two measured gains transfer beyond directly sampled negatives on this diagnostic. The extent of further improvement with broader coverage, the mechanism across unseen chemistry and the public score remain open.
