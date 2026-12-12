---
date: 2026-12-12
line: discovery
arm: cluster-order
status: running
result: unknown
topics: architecture, forward-model, neural-ranker
code: scripts/discovery/cluster_order.py, scripts/discovery/cluster_order_native.py, scripts/discovery/cluster_order_build.py, tests/test_cluster_order.py
scratch: data/tmp/discovery_cluster_order_20261212/
---

## 2026-12-12: Preserve every cycle while limiting the live connectivity state

Searches for 42047, 42062, treewidth, elimination order, cluster-circuit and junction tree found [hydrogen transfer](2026-12-12_discovery_fragment-transfer.md), [fragment posterior](2026-12-12_discovery_fragment-posterior.md), the new [cluster circuit](2026-12-12_discovery_cluster-circuit.md) and no prior full treewidth measurement. [42022](2026-12-12_discovery_poly-tree.md) preserves all edges across variants but omits alternate routes within each one. Here the [connectivity law](../ideas/cluster-circuit.md) uses all native edges jointly. Restrict to the 65,960 retained FIT positives and 55,919 live five-panel positions at the signed 42022 addresses. No other menus or outcome access.

Minimize induced width then accumulated separator costs, total separator sizes and peak saved output costs. Width counts remaining neighbors when a vertex is eliminated. The bag contains this vertex and those neighbors. Fill all missing edges among these neighbors. Count one possible state per subset and partition of that subset of surviving neighbors, Bell(k+1) for width k. This proxy excludes scratch costs of actual operations. Compare minimum-degree elimination with stable ties against fill/degree choices that defer articulation points while independent components remain. Reorder independent branches in contiguous postorder to reduce live messages. Preserve separator membership and width. Minor-based lower bounds separate certified treewidth from heuristic upper bounds. If any unresolved small tail remains, evaluate bounded exact certification. Predict >90% width ≤2, >99% width ≤3, maximum ≤6, >99% certified. Predict over 15% reduction in mean peak saved output proxy over stable minimum degree. Preserve full native edge ordering and directions, atom-local IDs and exact original flat slot addressing for the CPU compiler. No GPU or efficacy reads.

CPUjob three CPUs 4 GiB 95s .006–.018 CPU-h 2.2 GiB RSS/1.25 anonymous vs 42022 imports and signed axes ~6 CPU-s, ~3.2M molecule vertices and 3.5M edges accessed in short local blocks, bounded candidate tie comparisons and one verification replay. Integrated profile first 1,024 unique drawings. Share work across duplicate physical indices. CPU fixtures and independent all-role replay 1 CPU 3 GiB 55s per, .002–.007 CPU-h 1.6 GiB RSS vs .6 GiB imports, Numba JIT and one linear signed metadata pass, ~12 MiB compact compiler inputs.
