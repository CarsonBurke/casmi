---
idea: contest-conditional-odds
title: Train the spectral decision where a strong retrieval policy is still uncertain
status: open
since: 2026-12-12
pitch: Estimate which molecules have more spectral support than a strong search model could already predict, by using its posterior to weight the competing explanations of each peak.
---

# Train the spectral decision where a strong retrieval policy is still uncertain

## Claim

A measured peak only changes the decision through what it establishes relative to the plausible alternative structures and the information already present in retrieval. Build candidate sets with a held-family retriever, using precisely the alternatives its posterior considers plausible. Retrieve each peak's chemical interpretation under each graph, then compare it with the expectation over all the other molecules, weighted by their current posterior. Learn conditional odds increments on top of the same frozen retrieval logits. Revisit competitors as their posterior changes. For exact source-agnostic transfer, learn to discount evidence that is already represented by the current policy, and predict whether any represented hypothesis explains the spectrum.

## Attempts

### 2026-12-12: Prefix-restricted likelihood

[Atom contest](../experiments/2026-12-12_discovery_atom-contest.md) conditions on 15 alternatives from a held-out search. The match field sees their chemistry and their relative probabilities. The objective scores the update against the incumbent odds.

Failure locus: pending.

### 2026-12-12: Conditional transfer across retrieval policies

[41550](../experiments/2026-12-12_discovery_atom-contest.md) −.00115 W1 with six rescued and six lost heads, −.01186 NP500, despite .84987 internal.

Failure locus: comparison. The internal baseline is the search model used to train the offset. Neither deployment policy has the same evidence, and exposing rival weights to the prior had little effect on decisions.
