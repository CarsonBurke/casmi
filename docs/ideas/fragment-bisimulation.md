---
idea: fragment-bisimulation
title: Share fragment computation only when future observations agree
status: open
since: 2026-12-11
pitch: Compare fragment states by their predicted ions and all possible later products, then cache equivalent computation without losing the alternatives that separate isomers.
topics: architecture, forward-model, neural-ranker
---

# Share fragment computation only when future observations agree

## Claim

Two fragments can explain one observed mass yet allow different subsequent losses. Compute probabilities on a graph of fragmentation events. Retain the parent atom mapping, boundary bonds, charge, acquisition conditions and remaining depth wherever they affect future scores. Learn local emissions and event probabilities on this state. Combine mutually exclusive explanations only after accounting for each event's probability. Related fragments from the same event share its probability.

For a bounded process, start at the terminal states and work backwards. Share two states when their emission law is identical and every joint outcome over successor classes has the same probability, for each supported condition. Include any state that a later comparison can read, such as a surviving attachment site. For trainable weights, certify equality from the tied computations and inputs. Equality at one fitted parameter value alone cannot guarantee equal derivatives. Keep incoming path probabilities and parent links, even when the continuation computation is shared. The same calculation then supplies a likelihood for a known structure and evidence about which attachment to change in a graph completion.

The [ICEBERG source audit](../reports/iceberg-mechanics-2026-12-11.md) gives a concrete collision between two fragments of a single parent. This extends [spectral graph contrast](spectral-graph-contrast.md) with a condition for eliminating redundant work while retaining the information needed for later discrimination.

## Attempts

### 2026-12-12: exact path coordinates for two-boundary assignments

[Directed K2 incidence](../experiments/2026-12-12_discovery_ion-two-cut.md) keeps a linear number of directed boundary states per structure. Every consecutive loss and ring split recovers its product inventory by addition and subtraction. The representation preserves its two incoming links, even on symmetric cuts that emit coincident ions.

Failure locus: pending

### 2026-12-12: exact incidence and serving replay

[38993/39027/39038 and 39065](../experiments/2026-12-12_discovery_ion-two-cut.md) issued 891,569,028 two-boundary assignments and matched 3,873,922 assignments byte for byte on the portable graph path. On 388 receiver menus, among 210,826 within-menu pairs with identical K1 peak support, 19,588 still agreed after further conditioning on separate sequential-loss and ring-opening support. This verifies that path type distinguishes many competing structures. Comparing all candidate pairs this way does not establish whether the observed distinctions favor the correct candidate. The next measurement is conditional discrimination on answer pairs with identical first-order assignments.

Failure locus: none
