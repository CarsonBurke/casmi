---
idea: single-ion-origin
title: Learn the probability of a molecular source from one observed ion
status: open
since: 2026-12-12
pitch: Attribute every measured ion to its molecular source among equally sampled alternatives, then accumulate the calibrated local density ratios across the acquisition.
---

# Learn the probability of a molecular source from one observed ion

## Claim

Give each measured molecule the same prior and ask about only one point of its spectral distribution at a time. Predict which structure produced that exact charged mass with that intensity and acquisition context. Log posterior differences then identify the log ratio of the two conditional ion densities. This is a forward spectral model learned by classification without summing over unmeasured masses. Even a molecule identified by one easy peak must still price every weak observation, and a systematic preference unsupported by the ion distribution is penalized. Combine the resulting likelihoods with an explicit redundancy model, searching for molecules that can jointly account for unexpected products.

## Attempts

### 2026-12-12: Isolated observations

[Atom origin](../experiments/2026-12-12_discovery_atom-origin.md) compares isolated peaks in balanced measured isomer blocks. Two-cut physical and learned events, direct and learned aggregation.

Failure locus: pending.

### 2026-12-12: Local score net of candidate prior

[Atom contrast](../experiments/2026-12-12_discovery_atom-contrast.md) estimates additional information given a graph and donor prior for each peak in turn on hard retrieved alternatives. Learn dependence separately.

Failure locus: pending.

### 2026-12-12: Independent evidence under matched training

[41608](../experiments/2026-12-12_discovery_atom-origin.md) aggregate vs mean +.01120 W1 and +.01297 NP500, yet .25 additions lose .00742 and .01243 respectively.

Failure locus: comparison. The per-ion model can outperform a fixed average while its aggregation still hurts the incumbent. Erasing the learned competitor differences narrows this gap on v13 but hurts both database competitions.

### 2026-12-12: Conditional source losses

[41619](../experiments/2026-12-12_discovery_atom-contrast.md) .81823 held, .25 update on prospective +.00121, W1 −.00386 and NP500 −.00361. All intervals include zero.

Failure locus: objective. The retrieval prior and point targets share the observation. The model can learn to undo the retrieval score without learning the distribution of each ion given each structure.
