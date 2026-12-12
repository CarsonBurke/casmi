---
idea: counterjoin
title: Learn evidence for how two spectral motifs are joined using exact reciprocal counterfactuals
status: open
since: 2026-12-12
pitch: Teach the spectrum model to distinguish true bonds and their surroundings by exchanging compatible subgraphs between two real molecules while preserving every side and formula.
---

# Learn evidence for how two spectral motifs are joined using exact reciprocal counterfactuals

## Claim

Two real molecules A–X and B–Y produce spectra that determine their molecular contexts, including plausible cleavage sites, gas-phase rearrangements and products that span a connection. A model that recognizes familiar parts can overrate a wrong structure whose component signals each seem plausible. Generate A–Y and B–X from the same four real parts using identical elemental and charge inventories on the exchanged sides, matching the attachment chemistry. Each complete product competes with its own real spectrum. Every local piece now occurs equally often in correct and wrong answers. Couple the decisions to expose the information that explains which pairs of parts occur together. At full scale, propose interchangeable neighborhoods at several resolutions and train the model against the hardest viable swaps until the measured ions decide the placement and context of each motif.

## Attempts

### 2026-12-12: [Paired constrained construction](../experiments/2026-12-12_discovery_counterjoin.md)

Failure locus: none

This attempt measures construction and training-signal availability only. 38391 produced 105,255 reciprocal pairs covering 68,174/70,902 fitting owners. Median positive-to-decoy Morgan-2 similarity .590. No fitted score comparisons were used. Neither the learning objective nor the amount of genuine distinguishing spectral evidence is measured by this construction. The v1 input still depends on atom order for some ring closures. The signed pair table allows direct tests of coupled learning and one-owner hard negatives on identical products.
