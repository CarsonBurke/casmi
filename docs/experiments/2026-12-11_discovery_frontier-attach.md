---
date: 2026-12-11
line: discovery
arm: frontier-attach
status: completed
result: Blind one-end moves produce 5/13 absent and 45/73 reachable errors on masked W1. Parent support plus local chemistry retains expected 1/13 and 29.53/73 in 24 slots. Exact drawn products only.
topics: generation, writer, c3-absent-truth, architecture
---

## 2026-12-11: frontier-attach (discovery)


### Before measurement

Can [blind graph repair](../ideas/proposal-conditioned-graph-repair.md) propose complete missing graphs within a small reranking budget? Records search for site pairs found [the preceding diagnostic](2026-12-11_discovery_frontier-repair.md). [GC v5](2026-12-05_specworld_gc-v5-guided-search-verifier.md) used short pendant migrations among several operations with a local verifier, and [SpecMaster](2026-12-05_specworld_specmaster-v1-guided-replay.md) addressed residual-guided search. Here the isolated mechanism is one exact single-bond reconnection over all sizes, allowing one or both endpoints to change.

Before labels, for all 238 masked development queries, fix v32 and V5 primary unique top four per arm exactly as in the preceding diagnostic. For every acyclic single bond, add one H to each freed site and link any pair across the split, consuming one H per endpoint. Canonicalize complete graph arrays once, excluding supplied start graphs and deduplicating exact products. No formula, cut, attachment site, candidate or stopping decision uses reference information. Check the two K4 arms separately and pooled on their absent cells, and both K1 pooled on reachable both-wrong firsts. Keep immutable original slates. Grade exact drawn graph equality (elements, H, charge, aromatic flags, bonds), distinct from sanitized metric-key issuance. Report unbounded support, one-end-only and one-end with fixed fragment ≤6 heavy atoms. Compare expected coverage at 24 and 128 slots with exact uniform ties for these fixed scores.

1. Uniform among distinct novel products.
2. Sum of reciprocal native ranks over distinct parent keys reaching a product, best rank per key.
3. Same support as primary criterion, then favor one-end changes, unchanged endpoint element and aromaticity at moved sites, and smaller fixed pieces.

I expect unrestricted exact reach of 5/13 pooled K4 and 45/73 pooled K1 if the decomposition certificates are sound. At least 4/5 absent witnesses need a single endpoint move only. The last order should improve on uniform but yield at most two expected absent recoveries within 24 slots. If plausibility and support localize positions poorly on the much larger 73-error control, prioritize explicit spectral comparisons at fixed candidate context. This is a small, reused development set with known support. No model trained or promoted.

Run `python -m scripts.discovery.frontier_attach` under cpujob with two CPUs and 4 GiB cap, 0 GPU-s. At ~0.5M endpoint actions of ~30 atoms, minimum ~3 CPU-s for graph canonicalization and ~.3 GiB for imports and streamed arrays. Predict ~15–50 CPU-s (.004–.014 CPU-h) including JIT and sparse shared graph reads, ~1 GiB RSS. Use array fixtures via cpujob (~5 CPU-s, ~.5 GiB; import and JIT floor ~3 CPU-s and .3 GiB). Emit only counts.

### 2026-12-11 · Exact product enumeration

[CPU job 36233](../../scripts/discovery/frontier_attach.py) expanded 1,707 distinct parents through 691,780 endpoint actions. Exact drawn graph matches agree with the independent saturated-component test in all four cells. Slot counts below give expected targets retained under uniform tie breaking, with one possible hit per query.

| Event | N | Median novel products | All moves | One end | Fixed ≤6 | Uniform 24 / 128 | Support 24 / 128 | Support + local 24 / 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled K4 absent | 13 | 1,382 | 5 | 5 | 4 | .11 / .58 | 1.00 / 1.03 | 1.00 / 1.00 |
| Pooled K1 reachable both wrong | 73 | 277 | 45 | 45 | 36 | 7.23 / 25.10 | 15.74 / 31.53 | 29.53 / 41.60 |
| v32 K4 absent | 45 | 634 | 16 | 15 | 12 | .56 / 2.97 | 1.31 / 3.50 | 2.00 / 4.00 |
| V5 K4 absent | 34 | 782 | 10 | 10 | 9 | .50 / 2.67 | 3.17 / 5.99 | 4.75 / 7.00 |

The 50 matched products across disjoint pooled events each need only one new endpoint. This sharply narrows the required action space on this panel. Four of five missing products still lose all 128 slots to competitors under the local order. The large apparent benefit on reachable rank errors is insufficient evidence of successful discovery. The two cells differ in start count and event selection, so their rates cannot establish the cause. The next discriminating test is whether the actual measurement separates an attachment from the start and competing attachments at fixed parent rank. Include absent-key starts explicitly in training and evaluation.

Seven [array tests](../../tests/test_discovery_frontier_repair.py) passed under 36232. Job 36233 measured 8.04 CPU-s and .66 GiB RSS, .23 GB anonymous and 3.80 GB with page cache. No data products persisted and no external evaluation or release is implied.
