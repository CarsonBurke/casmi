---
idea: source-confidence-transfer
title: Transfer isomer order while preserving source confidence
status: open
since: 2026-12-11
pitch: Transfer physical rankings without importing their concentrations, and move mass between sources only on robust evidence at their competing leaders.
---

# Transfer isomer order while preserving source confidence

## Claim

The credibility of proposing a particular isomer and the credibility of a discovery source can have different transport laws. A physical model may identify the better isomer while assigning an unreliable probability to the winning key. Use the incumbent conditional score distribution as a constraint. Transfer only supported pairwise order changes among keys of the same formula and source, preserving every conditional score quantile, including the peak. Treat a change in discovery odds as a separate observable decision about the best competing explanations. Require physical corroboration at both endpoints and bound the new confidence by the weakest supported reversal. This makes physical improvements interpretable even when a training corpus has a different fraction of novel compounds.

## Attempts

### 2026-12-11: Convex agreement and an exact score permutation

[Source gate](../experiments/2026-12-11_v35_source-gate.md) used three measured-domain physical readings on the Direct development proposals. Preserving the score distribution and requiring every pooled physical score to prefer an inversion gave strict Δ+.000430 [−.004440,+.005299] over 845 questions. Fourteen opposing leaders met the bounded source change criterion. Eight winning-source changes survived exposure-restricted placement. Source change alone gained .004345 on masked owners and cost .002471 on members. Joint Δ−.000993 [−.007625,+.005638]. The readings share evidence, so agreement can reinforce a common error. The score bound does not guarantee a gain in reciprocal rank.

Failure locus: inputs
