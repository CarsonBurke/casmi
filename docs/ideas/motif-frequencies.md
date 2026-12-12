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
