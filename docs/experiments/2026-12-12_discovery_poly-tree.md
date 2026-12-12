---
date: 2026-12-12
line: discovery
arm: poly-tree
status: completed
result: "42022,42026 all 121,879 retained positions × four variants verified on CPU. Peak RPN stack 5, max 5 children. 118,415 cyclic diagrams have four distinct trees and 55 have exactly three possible. All native edges covered across variants."
topics: architecture, forward-model, neural-ranker
code: scripts/discovery/poly_tree.py, scripts/discovery/poly_tree_native.py, scripts/discovery/poly_tree_build.py, tests/test_poly_tree.py
scratch: data/tmp/discovery_poly_tree_20261212/
---

## 2026-12-12: Stack-optimal spanning-tree projections for the fragmentation polynomial

Records search for 41207, 41212, 41223, spanning tree, postorder, fragmentation polynomial and poly-tree found [native atom store](2026-12-12_discovery_atom-context-store.md), [40659 charge localization](2026-12-12_discovery_charge-localization.md) and [fragmentation polynomial](../ideas/fragmentation-polynomial.md). The charge archive projects one tree to integrate a conserved additive field. The polynomial needs complete contiguous postorder for repeated nonlinear combination. Use the authenticated native unsigned endpoint bytes even when a ring flag disagrees with connectivity. Preserve all five bits of raw edge type. Never parse a structure or regenerate atomic descriptors.

Project retained FIT positives only, 61,952 training and 4,008 validation. For history, prospective and W1 use the exact atom_contest_data menus and for H1 and NP500 the 41372 literal indices and signed incumbent prefixes. Require parity to every position, prior and live count hash in the 86f4fb19 nested issue. Exclude all evaluation answers. Predict 12,675, 21,180, 12,254, 2,310 and 7,500 live positions, no unprojectable graph and peak RPN stack below 12. Use one schedule on acyclic inputs and four diversified edge-priority Kruskal passes on cyclic inputs. Favor edges used least so far. Check realized structural diversity, preserving bridges by construction. Select the root over all vertices minimizing the maximum number of complete subtree messages simultaneously held. On ties minimize depth and then local vertex. Child order is by decreasing minimum register requirement. At each postorder step pop all immediate children, combine and push one message, so a leaf increases the stack by one. Measure actual simultaneous stack and depth per variant. Validate all permutations, typed edges, parent indices, exact subtree intervals by stack reconstruction, and original source support including repeated positions and padding. No ranking or GPU read.

Projection CPUjob 3 CPUs 5 GiB 96 s including imports, first JIT, menu load and readback. Estimate .007–.020 CPU-h, 2.8 GiB RSS (1.6 anonymous) vs .003 CPU-h minimum for signed axes, linear native projection of ~10M atom-visits and writing 40–55 MB. A single role resident, mmap sparse native bonds and offsets after verification, deduplicate dictionary rows, retain first 1,024 FIT drawing profile within build. Minimum .6 GiB imports plus FIT menu and labels and ~40 MB packed projection. Fixtures and independent CPU gather replay one CPU 3 GiB 44 s each, .002–.006 CPU-h, 1.2 GiB RSS vs ~.6 GiB imports and first Numba JIT. GPU launches forbidden in this build.

### 2026-12-12 · Projection and independent replay

42021 three CPU fixture tests pass in 7.23 s, .63 GiB anon. Includes exhaustive root and child permutations on two branching examples, singletons and 128-atom chains, inaccurate ring flags, invalid graph inputs, repeated addresses and padding. 42022 [projection](../../data/tmp/discovery_poly_tree_20261212/receipt.json) dff2e7411be4202db26a42df8f67e8ce243eeeb6f4bbffe2e4b30772342f8849. 9.10 CPU-s 1.70 GiB RSS/.98 anonymous. First 1,024 FIT projection .075 s with cached compile, all FIT schedules .321 s. All original position and price hashes match signed issuance across five panels. All edges covered across variants on these drawings. The 121,879 live positions refer to 121,662 unique graph rows within role, 3,228,684 native atoms and 3,497,682 bonds. Each acyclic graph stored once, each cyclic graph four times. 55 cyclic rows yielded only three distinct edge sets. No restriction based on ring status in generation. Use postorder labels only after mapping through atom. Zero padding can refer to the first real atom, so consumers must apply length masks to charge and other reductions.

42024 CPU replay 7.56 CPU-s 1.74 GiB RSS/.94 anonymous. All 487,516 physical position-variant pairs agree with source edges, counts, lengths, complete subtree reconstruction and grouped variant gathers. Maximum child count four on training and every panel except W1 (five).

Follow-up on diversity and alternate roots. Determine whether the 55 rows represent a triangle with connected trees attached, in which case four distinct spanning trees are impossible. Predict every three-tree cyclic row has an independent cycle of length three. Count actual distinct packed schedules and peel leaves on their native edges. Include updated replay of all supported gathers with the independent operational test. CPUjob 1 CPU 3 GiB 44s .002–.004 CPU-h 1.8 GiB RSS/1 GiB anonymous vs 42024 7.56 CPU-s; additional 12.6M native word comparisons and a linear scan of at most 55 short graphs expected under 1 CPU-s warm. Retain the subsequent richer audit in place of 42024.

### 2026-12-12 · Final schedule read

42026 [independent verification](../../data/tmp/discovery_poly_tree_20261212/verification.json) d7cf3d341f5a59f1a90957482023f63cc9283c4c392edc69e748254fee278f79, [checker](../../scripts/discovery/poly_tree_check.py), 8.37 CPU-s 1.76 GiB RSS/.96 anonymous. Scalar and vector variants agree on every supported slot. Direct checks against the signed native words and per-subtree intervals agree across the full replay. All 55 three-schedule cases have one cycle of length three by iterative leaf deletion. The fourth draw repeats one available edge set. Thus uniform four-draw averaging gives twice the weight to one tree for these 55 menu drawings. Every other cyclic drawing gave four distinct edge sets, including all cyclic FIT positives. No GPU or scoring read here. Async assertions inside the gather path assume a statically chosen bucket and projected positions. Construct and load outside capture.

| Role | Live slots | Graphs | Cyclic | Three choices | Largest atom count | RPN stack per variant | Max depth per variant |
|---|---:|---:|---:|---:|---:|---|---|
| FIT | 65,960 | 65,960 | 65,780 | 0 | 87 | 5 5 5 5 | 43 39 44 45 |
| History | 12,675 | 12,599 | 11,633 | 18 | 96 | 5 5 4 5 | 56 56 56 56 |
| Prospective | 21,180 | 21,127 | 20,274 | 28 | 95 | 5 5 5 5 | 63 63 63 63 |
| W1 | 12,254 | 12,214 | 11,344 | 1 | 101 | 5 5 5 5 | 40 38 43 41 |
| H1 | 2,310 | 2,262 | 2,003 | 6 | 96 | 5 5 4 4 | 41 38 38 37 |
| NP500 | 7,500 | 7,500 | 7,436 | 2 | 97 | 4 4 4 4 | 37 41 41 40 |

[Loader](../../scripts/discovery/poly_tree.py). A packed word has original local atom in bits 0–6, one plus postorder parent in 7–14, native bond type in 15–19, and child count from bit 20. Row zero is padding. A signed size selects one schedule for negative sizes or four consecutive schedules for positive sizes. Graph address sharing is local to each native dictionary. Deterministic priorities depend on local endpoint IDs, so differently numbered equivalent drawings may yield different choices. The tree mixture approximates a cyclic law even when all edges are covered. No single tree preserves alternate paths around a ring.
