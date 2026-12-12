---
idea: motif-frequencies
title: Learn structural evidence relative to alternatives the same formula permits
status: open
since: 2026-12-12
pitch: Infer the local structural evidence contributed by the spectrum after accounting for how the entire candidate population varies.
topics: inverse, training-recipe, retrieval-recall
---

# Learn structural evidence relative to alternatives the same formula permits

## Claim

Teach a single molecular reader the likelihood change for every structural distinction an acquisition could decide. A complete empirical distribution of structures consistent with the precursor supplies both prior motif odds and an uncertainty measure for every coordinate. Train the reader to predict how each observed fragment, its complement, or their joint failure changes these odds. Give rare structural changes the opportunity to contribute despite an abundance of easily predicted atom pairs. Distinguish uncertainty due to little evidence about the candidate population from an actual absence of variation. Extend the same principle to joint motif states, fragment-graph topology and de novo structures. Scoring requires only a candidate's compact state and the evidence read once from the acquisition.

## Attempts

### 2026-12-12: Fixed composition populations

[Motif](../experiments/2026-12-12_discovery_motif.md) tests empirical bit priors for all FIT compositions and a second model balancing four structural channels while retaining a global objective. Test the entire catalogue before reading a raw transfer.

Failure locus: pending. Both trials estimate bit marginals of an existing fingerprint family, without explicit ion alignment or a generator. The acquisition reader does not observe the formula counts at inference.

### 2026-12-12: Complete categorical and bit outcomes

[39238, 39279, 39324 and 39361](../experiments/2026-12-12_discovery_motif.md) measured a conditional bit gain of +79.39 nats over the original on 1,310 offered raw structures. Raw RR@25 on 1,438 moved .37719→.37426 and balanced .37853, neither resolved. Among admitted no-N structures, more than half the squared residual remains on coordinates constant within the actual formula.

Failure locus: objective. The conditional marginal objective responds, especially through less extreme atom-pair predictions. Its unnormalized mean zero-scale slope falls 308→301. True group loss rises .0677 nats while the small apparent conditional structure loss improvement is unresolved. A projection relative to empirical bit marginals cannot by itself establish the offset between formulas, the joint distribution of correlated local states, or which measured peaks imply their differences. A stronger test needs a physically aligned, uncertainty-aware model with explicit competition both inside and between inventory branches.

Failure locus: objective
