---
idea: isomer-energy
title: Rank catalogue isomers by evidence on the structure they do not share
status: open
since: 2026-12-11
pitch: Turn spectrum-specific evidence about different parts of a molecule into coherent odds against all proposed structures, trained directly against the real distribution of isomers.
topics: inverse, neural-ranker, forward-model, retrieval-recall
---

# Rank catalogue isomers by evidence on the structure they do not share

## Claim

Train a posterior over molecular identities. The score difference between two alternatives should depend on the observations that distinguish them. Comparisons must preserve the same pair across scans and fragment witnesses. Exact cancellation of shared observations and shared latent assumptions can make weak discriminating signals visible. Retain a structured residual for evidence that depends on chemical context. Make reliability a function of what was actually measured. Learn the competition on catalogue alternatives and unseen graph completions in the same coordinates. A source that found a good candidate can teach the model where to look without imposing permanent rank penalties on structures from another source.

## Attempts

### 2026-12-11: Competition on actual isomers and spectrum-weighted channels

[38066](../experiments/2026-12-11_discovery_isomer-energy.md) tested two trained models from scratch. Adding real catalogue negatives to the original joint inverse increased RR@25 .50233→.52845. Refactoring the explicit bits and residual channels gave .51133. Both use the supplied formula. The nearest-rival gain among 1,032 cases with similarity ≥.80 remained uncertain.

Failure locus: negatives. Sampling 32 alternatives per formula covers only 1.85% of eligible nonfit identities. The fixed sample need not include the discriminating structures. The architectural treatment also changed density normalization and the division of the residual budget. Its loss against the simpler catalogue fit cannot identify which of those changes was responsible.
