---
idea: v13-weight-paths
title: Trace source probabilities through each learned decision weight
status: open
since: 2026-12-11
pitch: Account for every change of source with the model's actual weights and independent tests of the selected leaders.
---

# Trace source probabilities through each learned decision weight

## Claim

Make every learned interleaving decision explainable from the probabilities it assigns the catalogue and generated structures. Trace how each coefficient changes the top candidate and reciprocal rank on the same query, including all interactions among the terms that assign total mass. Separately trace how concentration within each channel changes its leader’s probability. This can expose a feature that measures an upstream ordering accident and allow a stable detector of missing catalogue structures to replace it.

## Attempts

### 2026-12-11: Account for all seven deployed source logit terms

[Weight replay](../experiments/2026-12-11_discovery_v13-weights.md) matched every archived v13 raw-window offer and all 845 grades. Arm2 adds .04994 mixed RR over equal channel mass. Leader release log-rank advantage and hypothesis level receive +.03115 and +.02273 in the exact allocation, with a negative release-by-level interaction on members and a positive one on masked. The default slot flag reads leader origin. A counterfactual reading just the previous source layout gains .01223 masked and loses .00555 on members.

Failure locus: comparison. The stock post-slot toggle changes both release features and inverse missing-value handling. Changing only the two release columns isolates one decision. Attributing changes to these weights still leaves inherited writer, scorer and supervised proposal exposures unresolved.

### 2026-12-12: Independent likelihood on every archived drawing

[Duplex on v13](../experiments/2026-12-12_discovery_retrieval-v13.md) preserves the v13 score and asks whether a new structural likelihood reorders both channels beneficially.

Failure locus: pending
