---
idea: route-conditional-ranking
title: Separate spectral evidence of discovery from choice within each source
status: open
since: 2026-12-11
pitch: Let spectral evidence decide how much probability to assign to unseen chemistry independently of database popularity.
---

# Separate spectral evidence of discovery from choice within each source

## Claim

A perfect catalogue prior among known structures can still erase correct discoveries when it also influences how likely a molecule is to be missing from the catalogue. Infer source probability from the distribution of competitive explanations of a spectrum, including its direct reference matches. Learn which molecule wins conditional on source using all relevant context for that source. Train probability for structures still outside the union and use its magnitude to allocate search. More catalogue metadata for a popular rival can then change the preferred isomer without suppressing the entire probability of new chemistry.

## Attempts

### 2026-12-11: Spectral route head on cached union evidence

[Factorial](../experiments/2026-12-11_posterior_rival-attention.md). Separate source odds gained .01455 exact over attention without the outside objective and .01842 with it. Both simultaneous intervals span zero. A monotone reference likelihood improved C1 at C2's expense, and a residual variant plus omitting auxiliary mass inputs failed to improve exact mix. This attempt inherits fixed historical reach.

Failure locus: inputs

### 2026-12-11: Late reference likelihood and channel agreement

[Signed reference factorial](../experiments/2026-12-11_posterior_signed-reference.md). All three treatments together gained .05778 on C1 and lost .01376 on C2 for a net −.00578 exact vs the recompiled control. A more informative reference comparison must account for what retrieval and the base scorer have already used.

Failure locus: inputs

### 2026-12-11: Separate v33 source probability and within-source context

[Opt-in v33 head](../experiments/2026-12-11_v33_source-odds.md). Preserve the physical leader of each source and use a learned expectation under its spectral posterior to update source odds. All ten source fixtures passed, including replication, prior invariance, isolation of physical gradients and parity of live and OOF contextual scoring. A matched comparison on trained systems is outstanding. This extends the [proposal evidence probe](../experiments/2026-12-11_posterior_owner-quarantine.md) to the 24-channel live context with a different observation set.

Failure locus: comparison
