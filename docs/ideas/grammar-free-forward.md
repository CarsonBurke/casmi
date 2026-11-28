---
idea: grammar-free-forward
title: Forward model without a fragment enumerator
status: open
since: 2026-11-27
pitch: predict spectra from the graph through learned continuous subgraph slots, so heavy molecules, sodium adducts, rearrangements and ramped energies stop falling outside the grammar
topics: forward-model, architecture, speed
code: src/casmi/neuralms (merged 6d04b603)
---

# Forward model without a fragment enumerator

## Claim

Every forward model here reads a hard-coded 3-cut enumerator, which overflows on 20-30% of heavy natural products,
leaves 41-55% of [M+Na]+ and 41% of [M+Cl]- intensity outside its same-adduct paths, and makes scoring a generated
molecule slow (RDKit enumeration per candidate). A model that proposes fragments as learned soft subgraph slots
over the atom graph, whose subformula counts and hydrogen shifts are differentiable, with ramped and multi-energy
scans modelled as breakdown curves, has none of those walls and scores a new molecule in a forward pass.

## Attempts

### 2026-11-27: NeuralMS-Direct v1 (codex worker, mlq 27872/27898)

616 s from-scratch fit (45,078 updates, 96 slots, six 256-wide graph layers). Expected MRR@25: W1 .013 vs
Forward-v4.0 .310; NP500 table .135 vs .597; H1 .020 vs .216; table_perm .110 (fails .100). Near-random on W1 means
a broken or starved implementation; no explanation was recorded before it was filed as a falsification.

Failure locus: unexplained
