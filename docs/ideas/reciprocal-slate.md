---
idea: reciprocal-slate
title: Learn an ion likelihood from complete blocks of measured isomers
status: open
since: 2026-12-12
pitch: Estimate structure-specific spectral evidence under exactly balanced alternative identity frequencies and reuse that evidence with any search policy.
---

# Learn an ion likelihood from complete blocks of measured isomers

## Claim

For every measured molecule collect its measured isomers. Show each one as the answer as often as each other rival in the same competition. Randomize acquisition subsets and match conditions between alternatives. Predict each identification independently under log loss. Every candidate must win its own queries and lose the others. An unconditional molecular preference buys nothing in expectation, so the optimal decision is a spectral density ratio under a known uniform prior. This ratio can value an entirely new graph as long as its local reactions and context generalize. Expand to conditional generation by scoring the measured products associated with local edits. No search-policy logit or membership bias is needed for this component.

## Attempts

### 2026-12-12: Measured blocks

[41571](../experiments/2026-12-12_discovery_atom-reciprocal.md) 52,061 training molecules with measured alternatives, randomized balanced blocks up to eight. Independent choices, unchanged Events architecture.

Failure locus: pending.

### 2026-12-12: Transfer to actual decisions

[41581](../experiments/2026-12-12_discovery_atom-reciprocal.md) .97256 on 1,804 held owners with random measured alternatives vs .62055 chance. NP500 .25 −.01414 [−.02273,−.00684].

Failure locus: negatives. The graph-only score is exactly at chance, and easy measured isomers still give almost no training on the ambiguous pairs left by search. Hard alternative exposure and balanced identity frequencies remain separate requirements.
