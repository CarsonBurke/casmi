---
idea: family-selection-replay
title: Measure how often a hillclimb survives unseen chemistry
status: open
since: 2026-12-11
pitch: Replay selection across disjoint families and measure apparent gains under equal model quality.
---

# Measure how often a hillclimb survives unseen chemistry

## Claim

Every candidate model produces ranks on the same molecule roster. Resample whole chemistry families once for every candidate together, preserving the correlations that make most nominally different variants move together. Replay the choice of best variant using other families and measure it on families excluded from that choice. Quantify the attainable gain from search alone by imposing equal performance on all variants while preserving their observed paired variation. Report a joint envelope on every available comparison, so selecting a comparator or variant from the completed search has a visible cost. Use this read to judge the decision to keep a change before spending fresh molecules on an independent confirmation.

## Attempts

### 2026-12-11: Two overlapping posterior searches

[Replay](../experiments/2026-12-11_posterior_selection.md) on 16 choices gave +.00345 exact over source_open when selected on the complete roster, −.00107 with whole folds excluded from selection. The best complete-panel arm persisted in every leave-one-family-out choice and won only 53.72% of bootstrap draws. The design was already adapted to this panel. Replaying the last choice can expose instability while leaving earlier adaptation unmeasured.

Failure locus: comparison

### 2026-12-11: All five sealed posterior studies

The [cumulative leaderboard](../experiments/2026-12-11_posterior_leaderboard.md) measured 40 distinct outputs among 41 fits. The best scored .76100, +.00624 [−.00409,+.01657] over original source_open after joint selection adjustment and −.00931 [−.03640,+.01778] against v32. The masked gains from proposal evidence depended on the comparison and were small relative to the simultaneous uncertainty. Retaining each observed release prevents dropping an earlier trial from future comparisons. Intervals on a frozen menu still condition on choices informed by previous grades.

Failure locus: comparison
