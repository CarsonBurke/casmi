---
date: 2026-12-12
line: discovery
arm: poly-tree
status: running
result: unknown
topics: architecture, forward-model, neural-ranker
code: scripts/discovery/poly_tree.py, scripts/discovery/poly_tree_native.py, scripts/discovery/poly_tree_build.py, tests/test_poly_tree.py
scratch: data/tmp/discovery_poly_tree_20261212/
---

## 2026-12-12: Stack-optimal spanning-tree projections for the fragmentation polynomial

Records search for 41207, 41212, 41223, spanning tree, postorder, fragmentation polynomial and poly-tree found [native atom store](2026-12-12_discovery_atom-context-store.md), [40659 charge localization](2026-12-12_discovery_charge-localization.md) and [fragmentation polynomial](../ideas/fragmentation-polynomial.md). The charge archive projects one tree to integrate a conserved additive field. The polynomial needs complete contiguous postorder for repeated nonlinear combination. Use the authenticated native unsigned endpoint bytes even when a ring flag disagrees with connectivity. Preserve all five bits of raw edge type. Never parse a structure or regenerate atomic descriptors.

Project retained FIT positives only, 61,952 training and 4,008 validation. For history, prospective and W1 use the exact atom_contest_data menus and for H1 and NP500 the 41372 literal indices and signed incumbent prefixes. Require parity to every position, prior and live count hash in the 86f4fb19 nested issue. Exclude all evaluation answers. Predict 12,675, 21,180, 12,254, 2,310 and 7,500 live positions, no unprojectable graph and peak RPN stack below 12. Use one schedule on acyclic inputs and four diversified edge-priority Kruskal passes on cyclic inputs. Favor edges used least so far. Check realized structural diversity, preserving bridges by construction. Select the root over all vertices minimizing the maximum number of complete subtree messages simultaneously held. On ties minimize depth and then local vertex. Child order is by decreasing minimum register requirement. At each postorder step pop all immediate children, combine and push one message, so a leaf increases the stack by one. Measure actual simultaneous stack and depth per variant. Validate all permutations, typed edges, parent indices, exact subtree intervals by stack reconstruction, and original source support including repeated positions and padding. No ranking or GPU read.

Projection CPUjob 3 CPUs 5 GiB 96 s including imports, first JIT, menu load and readback. Estimate .007–.020 CPU-h, 2.8 GiB RSS (1.6 anonymous) vs .003 CPU-h minimum for signed axes, linear native projection of ~10M atom-visits and writing 40–55 MB. A single role resident, mmap sparse native bonds and offsets after verification, deduplicate dictionary rows, retain first 1,024 FIT drawing profile within build. Minimum .6 GiB imports plus FIT menu and labels and ~40 MB packed projection. Fixtures and independent CPU gather replay one CPU 3 GiB 44 s each, .002–.006 CPU-h, 1.2 GiB RSS vs ~.6 GiB imports and first Numba JIT. GPU launches forbidden in this build.
