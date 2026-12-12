---
idea: rival-replay
title: Revisit strong alternatives and sample the unseen remainder
status: open
since: 2026-12-12
pitch: Train the model against its own recurring mistakes while accounting for all unseen candidates, without keeping obsolete model scores.
topics: inverse, training-recipe, neural-ranker
---

# Revisit strong alternatives and sample the unseen remainder

## Claim

An efficient molecular reader can discover its own failure modes as it learns. Preserve the identities of the most competitive structures for each acquisition and price them with the current model after every relevant update. Treat these structures as individually observed alternatives and estimate the residual mass only from the disjoint remainder. Growing coverage of the whole catalogue, frequent comparisons at the decision boundary and correct treatment of the long tail should let a single reader learn retrieval as if it had compared against the complete inventory at every update.

## Attempts

### 2026-12-12: One recurring competitor and one sampled historical residual

[Online replay](../experiments/2026-12-12_discovery_rival-replay.md) keeps the winning rival in an online tournament and one uniformly sampled old rival at each update. A separate population correction accounts for old and previously unseen identities.

Failure locus: pending. This test concerns two additional graph projections per owner. The historical residual may have high variance, and a prior loser may become a winner before it is visited again.

### 2026-12-12: One historical winner per owner on 24 rotations

[38364](../experiments/2026-12-12_discovery_rival-replay.md) found −.000933 RR@25 [−.005828,+.003962] versus Tower on 18,038 TRAIN controls. Pairwise double wins rose 45→57 on 169 measured contests but full-ranking double firsts remained at 20.

Failure locus: negatives. The 38355 stationary proxy recovers at most 6.56% of exhaustive strongest-rival pressure on 2,377 paid wide lists through this exposure budget. This upper bound assumes unchanging scores. It suggests a concrete gap in discovery, without isolating the cause of the fitted outcome. Full-catalogue mining and multi-rival retention remain distinct tests.
