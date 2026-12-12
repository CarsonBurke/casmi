---
idea: winner-rank-regret
title: Train source decisions on realizable reciprocal-rank exchanges
status: open
since: 2026-12-12
pitch: Learn when to interleave a new structure using the exact expected utility of crossing each incumbent, including the rank-25 boundary.
---

# Train source decisions on realizable reciprocal-rank exchanges

## Claim

Whether a structure was outside a catalogue and whether an offered replacement deserves to win are distinct supervised events. Learn which proposals to promote from actual counterfactual changes of reciprocal rank. With fixed orders within two routes, their merge is a path through a grid of pairwise decisions. Each cell has an exact reward for choosing either item next. Learn a shared conditional energy over complete decisions using regret-weighted exchanges, preserving the true mix of owners, cost of displacing correct answers and exposure of generated offers. Extend the same objective to candidate-level reranking, joint representation learning and the search decisions that create each attainable exchange.

## Attempts

### 2026-12-12: Frozen inverse proposals with a common source-odds residual

[38378](../experiments/2026-12-12_discovery_unified-opportunity.md) graded 22,758 decisive exchanges. Under illustrative 15% absent, the learned utility head gained .005666 RR@25 over DB with family holdout and .003533 with additional library exclusion. It also improved over constant prior mass. The simpler missing-status objective gained .005334 and .004337 respectively. At the TRAIN missing incidence 2.47%, neither learned head proved a net gain over DB alone.

Failure locus: training-signal

The utility objective did not resolve a gain over status and the single residual cannot fix poor within-route ranking. In the largest library exclusion only 275 training owners remained. Regret protected indexed placements while overlooking some realizable wins. The next design should preserve a source success target even when decisive swaps are scarce and learn the actual conditional order as well.
