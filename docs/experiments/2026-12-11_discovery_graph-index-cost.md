---
date: 2026-12-11
line: discovery
arm: graph-index-cost
status: running
topics: speed, eval-protocol
result: unknown
scratch: data/tmp/discovery_graph_index_cost_20261211
---

## 2026-12-11 · Exact owner and certificate lookup cost

Records find located [37485](2026-12-11_discovery_system-grade.md), [the 60,183 drawing positions](2026-12-11_discovery_system-assembly.md), and [assembly-search](2026-12-11_discovery_assembly-search.md). The score table already contains the 64-character hex digest of each drawing certificate. Benchmark exact digest comparison using only synthetic owner IDs and hashes, no spectra, structures, metric keys, production artifacts or target outcomes. Certifying SHA equality differs from asserting metric identity. Inputs are 845 signed target positions, nullable target digests and 60,183 unique owner and digest pairs distributed over 843 nonempty owners.

Compare the direct left-ordered Polars join provided by the downstream worker with three exactly checked alternatives. Build and price every index afresh on every call. First try reversing the join into a narrow integer output. For candidate elimination use a fresh 65,536-bit-addressable presence table keyed either by the low bits of the Polars hash or by the existing first four digest bytes in Arrow string-view data. Only reject guaranteed misses. Compare the complete owner and digest for survivors with the same left join. No reused probe table or allocation. Measure the very first use separately, including any lazy Arrow import, then ten ABBA blocks per method, comparing process CPU and elapsed time and checking the entire target-aligned Int32 result against construction and reference. Include sparse and dense positives, many chunks, wrong-owner digest copies, nulls and deliberate shared-prefix collisions. Expect all exact. Expect prefix lookup to exceed 2.5× warm CPU on a sparse contiguous input but to lose that advantage for adversarial shared prefixes and cold adapters. No end-to-end speed claim from a comparison in isolation.

Fixtures plus benchmark on two CPUs, 2G cap, no GPU. Estimated 5–14 CPU-s for tests and 2–11 CPU-s for the synthetic measurement, 34s and 24s limits respectively. Import floor ~3 s and ~.45 GiB for fixtures, benchmark ~.5 s plus 480 comparisons of a ~5 MB dataset, memory floor ~.14 GiB loaded interpreter and several projected string arrays. Expected .8 GiB and .35 GiB process RSS. Combined CPU budget .01 CPU-h.
