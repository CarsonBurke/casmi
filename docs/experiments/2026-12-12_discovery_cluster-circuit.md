---
date: 2026-12-12
line: discovery
arm: cluster-circuit
status: planned
result: unknown
topics: architecture, forward-model, neural-ranker
code: src/casmi/inverse/cluster_oracle.py
---

## 2026-12-12: cluster-circuit (discovery)

[42047](2026-12-12_discovery_fragment-transfer.md) learns directed hydrogen shifts and improves detector likelihood, but severing an edge in an arbitrary spanning tree is particularly implausible if the original alternate path survives. [42062](2026-12-12_discovery_fragment-posterior.md) raw generator .84986 on supplied 15-way internal menus. Records search treewidth and ring closure percolation found no exact cyclic law. Test [cluster circuit](../ideas/cluster-circuit.md).

Sum over all possible marked connected charged components. Each edge with two unmarked vertices is irrelevant. With one marked vertex multiply the probability of closure by the directed hydrogen transfer characteristic into that marked endpoint. Both marked can either be joined with probability p or unjoined with weight 1−p. In either case there is no net transfer inside one component. Combine these factors in a small separator elimination order retaining the partition of marked vertices by connectivity. Reject a component vanishing from the separator unless it is the sole marked component. In that case collect the closed charge derivative once, with everyone else outside. Empty assignment has weight one. Marked atom weight is its phase times (1+t*q), where t²=0. Product differentiation selects a single charge site.

CPU independent oracle tiny cycles plus tree and gradient tests 3G 2 CPUs 38s .003 CPU-h .9 GiB RSS vs framework .55, GPU none. CPU graph mapping separate [order](2026-12-12_discovery_cluster-order.md). Predict >95% induced width ≤3, cyclic normalizer exact at zero, FP32 transform close to 1e−4 on fixtures, synthetic VJPs within .0005. Benchmark instruction counts and memory before choosing evaluation strategy. Forecast full law on same data will reduce mean detector NLL by .02 and add .003 within natural isomers over 42041. Require controls for changed train and test paths. All panels exposed, no protected roles.

### 2026-12-12 · Circuit compilation

Emit a sequence of dual complex operations. Atom, oriented cut, retained edge, closed edge, multiply, sum. A flag adds a finalized charge term. Eliminate all terms that cannot reach an output. Compare C++ schedule on CPU via differentiable replay versus exhaustive edge configurations, including gradients, internal ring cuts, alternate orders and overlapping cycles. Compile cached library into data/tmp/discovery_cluster_circuit_20261212, cpujob 3G 2 CPUs 43s .004 CPU-h prediction .9 GiB RSS vs ~1 CPU-s C++ build, .55 GiB CPU framework. Profile on ≤4096 actual schedules preserving results for production. Predict <400 instructions per 30 atoms for width two, >90% products and sums have dual operands or directly read a bond probability. Include peak live message count and extreme sizes before choosing GPU layout. CPUjob 3G 2 CPUs 46s .004 CPU-h 1 GiB RSS vs ~2s imports, O(100k atoms × 5² state pairs).
