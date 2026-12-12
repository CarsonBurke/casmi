---
idea: stable-choice
title: Keep a spectral decision independent of defeated rivals
status: open
since: 2026-12-11
pitch: Require spectral pairwise preferences to survive removal of alternatives strictly defeated by all remaining contenders, with the strongest competition confined to unresolved cycles.
topics: shortlist, likelihood-q, eval-protocol
---

# Keep a spectral decision independent of defeated rivals

## Claim

Learn which structure better explains a query by putting both candidates through the same measurement model. In a perfect discriminator every preferred structure beats all worse rivals and the order depends only on those pairwise decisions. Preserve that property whenever a group of contenders beats every other proposal, regardless of the number of similar poor drawings or how strongly they lose. Fit coherent probabilities only within groups whose direct evidence leaves cycles unresolved. Certify exactly when candidate generation can alter an established preference without offering a competitive explanation of the scan.

## Attempts

### 2026-12-11: Protect the strict dominance cuts of signed physical comparisons

[Choice stability](../experiments/2026-12-11_v34_choice-stability.md) found 222 of 843 unique least-squares decisions can be reversed by removing a subset of strictly defeated outsiders. Bradley–Terry admits 57 such changes. The exact decomposition followed by probability pooling inside each cycle prevents all such reversals and preserves the winner on every late top-eight restriction in this archive. This property does not determine which signed preferences agree with the structure labels.

Failure locus: none. Defeated tails cannot move contenders under this rule. Cycles and the physical evidence itself remain sources of uncertainty.

### 2026-12-11: Test whether the resulting order identifies more structures

The [separate judge](../experiments/2026-12-11_v34_slate-judge.md) compared every one of 34,615 slots on the same reused 845-owner roster. Strict blocks gave .41465 mixed RR25 versus .41583 for the least-squares control, paired Δ−.00119 [−.00628,+.00374].

Failure locus: objective. The decomposition enforces an ordering property without adding any evidence that distinguishes the true structure. The observed improvement in consistency did not yield a measured increase in accuracy.
