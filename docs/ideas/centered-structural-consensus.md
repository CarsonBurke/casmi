---
idea: centered-structural-consensus
title: Centred structural consensus across engines and candidates
status: building
since: 2026-11-27
pitch: score a candidate by how much posterior mass every engine puts on its structural neighbourhood, centred so it is exactly zero under an uninformative posterior
topics: neural-ranker, ranker-gbdt, shortcut-leakage
---

# Centred structural consensus across engines and candidates

## Claim

A pointwise ranker cannot see that four engines put mass on regioisomers of one scaffold while one engine spikes on
an isolated wrong scaffold. For candidate i and engine e with within-query posterior p_e, the centred consensus
sum_{j != i} (p_e(j) - 1/(K-1)) x Tanimoto(i, j), with p_e renormalised over the K-1 other candidates, reads that
agreement, and the centring makes the cluster-density
prior exactly zero in expectation under a uniform posterior, so dense PubChem clusters gain nothing from their size.
Leave-one-engine-out versions measure agreement between engines rather than with themselves.

## Attempts

### 2026-11-27: Stage2-v6 consensus features (codex worker 3c2ff9b2)

[Record](../experiments/2026-11-27_stage2-v6_consensus-tcv8b.md). B (TreeCross-v8b scores plus Morgan r3
neighbourhood consensus on the issued native bags) against A (the scores alone): W1 disjoint swap-clean K128 .4519,
+.0093 [+.0021, +.0165]. But both v8b arms fail NP500 SwapGuard (perm A .102, B .108), and the best NP500 hybrid
.6698 also fails perm (.105). The gain on W1 is real; the permutation leak comes with TreeCross-v8b's scores in A as
well, so it is not yet attributable to the consensus. It was read through a GBDT on top, not as an engine.

Failure locus: unexplained
