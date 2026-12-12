---
idea: reaction-transport
title: Transport evidence along measured ion relationships while resolving competing molecular explanations
status: open
since: 2026-12-12
pitch: Predict a measured reaction network from mass differences, and use it to compare which connected groups of observations each molecule can explain.
topics: architecture, neural-ranker, forward-model, inverse
---

# Transport evidence along measured ion relationships while resolving competing molecular explanations

## Claim

Multiple ions from a single experiment can witness the same broken bond, different stages of a reaction cascade, or evidence on opposite sides of a charge transfer. Let the spectrum predict a directed transport graph on its ion observations, using relative mass, complementary neutral loss, abundance and acquisition. Each candidate molecule deposits its explanation of each ion locally, with explicit structural event evidence. Transport that candidate-specific state through the spectrum graph, then compare the candidates at the receiving ion. This permits a faint feature to become decisive if its chemically expected partners also occur, or lose credibility when separated from its companions. A single measured relationship graph suffices for all molecular hypotheses and can identify promising regions of incomplete answers as well as score completed catalogue and generated structures.

## Attempts

### 2026-12-12: [Atom transport](../experiments/2026-12-12_discovery_atom-transport.md)

41908/97/98/42001 held DB128 .79150 vs .80959, joint intact .62853, recovered .60723. E180 649 .92231 vs Council .92727 Δ−.00496 [−.01381,.00360].

Failure locus: comparison. Learned propagation improves the unassisted score over disabling propagation. Allocation to callable edits costs .11206 for DB-retained queries and the model on identical DB slates also trails 41502. Extra uncalibrated votes from correlated reaction paths are a possible cause, untested.
