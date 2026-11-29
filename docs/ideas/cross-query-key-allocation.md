---
idea: cross-query-key-allocation
title: Allocate repeated structure hypotheses jointly across independent queries
status: open
since: 2026-11-28
pitch: Resolve repeated structure hypotheses using joint evidence about which query owners can share a molecule
---

# Allocate repeated structure hypotheses jointly across independent queries

## Claim

Treat each query as a latent molecule instance rather than an isolated rank. Use independently measured spectra to infer whether queries can share a structure, and allocate confusing keys jointly across their candidate sets. Share identity when the evidence supports replicates. When two chemically distinct owners compete for one key, let the query with stronger key-specific evidence claim it and let the competing query reopen its alternatives.

## Attempts

### 2026-11-28: fixed native winner collisions

The archived W1 populations leave +.00732–.00751 adjusted all-rank
headroom on shared winner keys, with +.00119 at rank two. The static
cross-owner margin rule never improves the owner lists. The support
ends before +.01. [Record](../experiments/2026-11-28_ideate-order_cross-query-key-collisions.md)

Failure locus: data
