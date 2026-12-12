---
idea: concerted-fragmentation
title: Infer a shared fragmentation state from complementary observed and absent products
status: open
since: 2026-12-12
pitch: Score whether all the ions are jointly plausible under one fragmentation state of the candidate, with the same one-ion marginal for each individual measurement.
---

# Infer a shared fragmentation state from complementary observed and absent products

## Claim

Recover which groups of bonds tend to break together when the same molecule is measured. Some isomers agree on every possible product and disagree on which sets of those products should be strong together. Learn latent chemical states for the whole acquisition that control site activity, neutral losses, charge transfer and product abundance. Integrate each consistent state once for the whole measurement. Use the posterior over that state to guide search, including which unexplained assignments could be resolved by a single edit. Distinguish the evidence in co-occurrence from the evidence for each individual peak by holding all one-measurement marginals exactly fixed.

## Attempts

### 2026-12-12: Shared site and product state on raw FIT

[Concerted fragmentation](../experiments/2026-12-12_discovery_concerted-fragmentation.md). Mark every primary and two-boundary route, observed or absent. Compare a state acting on the sites alone with one that also reallocates marked signal according to fragment chemistry, intensity, acquisition and mass agreement.

Failure locus: pending

### 2026-12-12: Matched state erasure

[40736](../experiments/2026-12-12_discovery_concerted-fragmentation.md) conditional product allocations recovered about .018 AUC on physical evidence when typed support was equal. Adding the actual search priors reversed the sign. Prospective RR −.00258, history −.00057 vs scalar. Excess strength at fixed chemistry by log probability derivative, even at exact one-observation marginal parity.

Failure locus: objective
