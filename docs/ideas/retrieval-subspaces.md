---
idea: retrieval-subspaces
title: Learn spectral compatibility that survives losing structural coordinates
status: open
since: 2026-12-12
pitch: Separate transferable spectral evidence from catalogue membership by making every drawing compete through changing, shared partial structural descriptions.
---

# Learn spectral compatibility that survives losing structural coordinates

## Claim

A network exposed repeatedly to measured and unmeasured molecules can learn to recognize the drawing instead of its compatibility with the spectrum. Require the same decision under many shared projections of chemical structure. A small set of distinctive bits can no longer reliably identify a positive example, while genuinely redundant evidence can recover the relation. Applying one projection to the whole catalogue preserves equality of identical subgraphs across candidates. A full description at inference can pool the learned evidence without branching the search.

## Attempts

### 2026-12-12: Drop fingerprint coordinates together or independently

[Retrieval subspaces](../experiments/2026-12-12_discovery_retrieval-subspaces.md) keeps the full fixed score and fingerprint prediction targets. Remove 30% of the coordinates entering the learned molecule tower. Shared draws preserve common structural contributions. Independent draws test the cost of corrupting the same bit differently across alternatives.

Failure locus: pending

### 2026-12-12: Full same-formula competitive result

[40817](../experiments/2026-12-12_discovery_retrieval-subspaces.md) shared and independent .56618/.56493 vs .57697, changes −.01079 [−.01566,−.00591] and −.01204 [−.01679,−.00728]. Recall at 128 was within .00073. A filter designed to suppress memorized negatives gave no relative relief on 5,003 exposed queries. Actual causal dependence on individual coordinates remains unresolved.

Failure locus: unexplained
