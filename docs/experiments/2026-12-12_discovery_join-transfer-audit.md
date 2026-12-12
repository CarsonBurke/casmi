---
date: 2026-12-12
line: discovery
arm: join-transfer-audit
status: completed
result: "38408. 525/105,255 reciprocal FIT pairs share formula. A spectrum-free formula lookup wins .71002 of transfer signs over all endpoints, .51416 on 62,113 distinct-formula pairs with neither parent in the lookup."
topics: training-recipe, inverse
code: scripts/discovery/join_transfer_audit.py
---

## 2026-12-12 · Does a reciprocal margin require a spectral explanation?

[38391](2026-12-12_discovery_counterjoin.md) preserved each product's parent inventory. The two parents of a pair can nevertheless differ in composition. A records search for formula, transfer and counterjoin found [the proposed interaction](2026-12-12_discovery_join-fit.md) and subsequent evaluation plans but no measurement of this channel. The transfer margin removes a fixed molecule preference exactly. A query-dependent prior survives whenever its two inputs differ.

Use only the signed physical FIT role. Count edges with identical whole parent formulas and both formulas unique. Build a deterministic query for each formula from the first fitting owner with that formula, using only the normalized explicit bit vector on 9,216 coordinates at the network's multiplier of 40. No measured peaks, learned vector, new fit, evaluation owner or DB proposal. Against the four actual products, measure both diagonal and half-difference penalties on every oriented endpoint, keeping both directions and counting ties as half. A constant query gives transfer margin 0 and mean loss log(2). The full-set figure includes direct lookup of training examples. Restrict to pairs where neither parent is the lookup representative and the two formulas differ to test an honest prior for these endpoints. This remains a diagnostic on chosen fitting alternatives. The deployed network receives measurements and would have to infer composition.

Expect <5% of pairs have identical parent formula. Predict all-endpoint transfer win rate ≥.70 from sparse formula lookup, and .55–.65 for distinct-formula non-representative pairs. The latter is more probative. Also inspect loss since a weak preference might win on sign yet lose at scale. CPU via cpujob, 1 CPU, 3 GiB and 28s cap. Budget 3–9 CPU-s (.0025 CPU-h), 1.4 GiB process RSS, .95 GiB sampled anonymous vs 38394 authentication floor of 1.53 CPU-s and .96 GiB anonymous plus eight packed intersections per pair. No GPU and no persistent arrays.

## 2026-12-12 · 38408 observed shortcut

The [packed-bit read](../../scripts/discovery/join_transfer_audit.py) agreed with dense normalized dot products on a fixture. The 70,902 FIT owners have 18,957 formulas, 10,562 of them singletons. Of 105,255 reciprocal edges, 3,516 connect two singleton formulas and just 525 have the same formula at both endpoints. Every same-formula interaction was zero as required by construction.

| Pairs | Endpoints | Direct win | Mean direct loss | Transfer win | Mean transfer loss |
|---|---:|---:|---:|---:|---:|
| All | 210,510 | .63176 | .69200 | .71002 | .48042 |
| Neither lookup owner, formulas differ | 124,226 | .51115 | .90907 | .51416 | .78268 |

Each endpoint counts once here. Training revisits owners at rates depending on their exchange count. The proxy beats the .69315 constant transfer loss when it can look up some target structures directly. On the cleaner subset the sign rate falls below prediction and the loss is worse than constant. This demonstrates one way a low training loss can coexist with poor transfer. It supplies no evidence that the learned network actually relies on this shortcut, and a richer formula prior could behave differently. Cost 2.051 CPU-s, 1.326 GiB peak RSS and .947 GiB sampled anonymous. All counts are exhaustive on the signed support.

## 2026-12-12 · Fixture cross-check budget

Verify the reported normalization, representative exclusion and transfer sign against the dense four-way matrix without the packed implementation. Expect exact counts in full and restricted subsets including equal-formula and shared-positive cases. CPU fixtures via cpujob, 1 CPU and 2 GiB cap, 23s ceiling. Budget 2–5 CPU-s, .78 GiB RSS and .45 GiB sampled anonymous versus 1.5 CPU-s and .4 GiB for test imports.

### 2026-12-12 · 38415 analytical parity

The [explicit matrix test](../../tests/test_discovery_join_transfer_audit.py) passed in 2.73s with .43 GiB sampled anonymous. Both sets of counts, ties, rates and penalties agreed with the dense four-way comparison. The fixture exercises a final partial chunk and a pair with two equal queries.
