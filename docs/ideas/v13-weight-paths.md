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

### 2026-12-12: Within-channel native evidence and held source odds

[41156](../experiments/2026-12-12_discovery_v13-source-impact.md) decomposed the raw .25 Duplex update on all 421,417 archived scores. Holding channel mass preserved most of the measured drop (−.006273 vs −.006426 mixed). Holding the full order of source slots, member permutation cost .003977 while hypothesis permutation gained .000544 with simultaneous interval [−.000553,.001642]. The [portable interface](../experiments/2026-12-12_discovery_v13-portable.md) exercised three independent additive variants using the same loaded frozen v13 slate and native projection.

Failure locus: comparison. The 41156 contrast changes the within-channel ordering on exposed examples.

Failure locus: decision rule and comparison. Additive native evidence perturbs the stronger within-member rankings even at fixed source mass. The archive shares supervised exposure, so it cannot identify held-channel calibration.

### 2026-12-12: 41123 all-offer Duplex and 41138 exact provider

[Full W1 exposure](../experiments/2026-12-12_discovery_retrieval-v13.md) .25 raw −.00643 simultaneous [−.01313,.00028] mixed. All 421,417 archived native prices reproduced through the generated standalone provider.

Failure locus: objective. Global raw updates displaced stronger ranks. A portable score is available for testing conditional changes.
