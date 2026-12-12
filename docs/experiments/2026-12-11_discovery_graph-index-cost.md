---
date: 2026-12-11
line: discovery
arm: graph-index-cost
status: completed
topics: speed, eval-protocol
result: One-shot exact digest probe on 845 synthetic targets and 60,183 rows. Sparse ABBA 3.185 to .763 ms CPU (4.15×), 1.752 to .588 ms wall (2.97×), 480 exact checks. No end-to-end claim.
scratch: data/tmp/discovery_graph_index_cost_20261211
---

## 2026-12-11 · Exact owner and certificate lookup cost

Records find located [37485](2026-12-11_discovery_system-grade.md), [the 60,183 drawing positions](2026-12-11_discovery_system-assembly.md), and [assembly-search](2026-12-11_discovery_assembly-search.md). The score table already contains the 64-character hex digest of each drawing certificate. Benchmark exact digest comparison using only synthetic owner IDs and hashes, no spectra, structures, metric keys, production artifacts or target outcomes. Certifying SHA equality differs from asserting metric identity. Inputs are 845 signed target positions, nullable target digests and 60,183 unique owner and digest pairs distributed over 843 nonempty owners.

Compare the direct left-ordered Polars join provided by the downstream worker with three exactly checked alternatives. Build and price every index afresh on every call. First try reversing the join into a narrow integer output. For candidate elimination use a fresh 65,536-bit-addressable presence table keyed either by the low bits of the Polars hash or by the existing first four digest bytes in Arrow string-view data. Only reject guaranteed misses. Compare the complete owner and digest for survivors with the same left join. No reused probe table or allocation. Measure the very first use separately, including any lazy Arrow import, then ten ABBA blocks per method, comparing process CPU and elapsed time and checking the entire target-aligned Int32 result against construction and reference. Include sparse and dense positives, many chunks, wrong-owner digest copies, nulls and deliberate shared-prefix collisions. Expect all exact. Expect prefix lookup to exceed 2.5× warm CPU on a sparse contiguous input but to lose that advantage for adversarial shared prefixes and cold adapters. No end-to-end speed claim from a comparison in isolation.

Fixtures plus benchmark on two CPUs, 2G cap, no GPU. Estimated 5–14 CPU-s for tests and 2–11 CPU-s for the synthetic measurement, 34s and 24s limits respectively. Import floor ~3 s and ~.45 GiB for fixtures, benchmark ~.5 s plus 480 comparisons of a ~5 MB dataset, memory floor ~.14 GiB loaded interpreter and several projected string arrays. Expected .8 GiB and .35 GiB process RSS. Combined CPU budget .01 CPU-h.

### 2026-12-11 · One-call comparison

37508 passed 5/5 [fixtures](../../tests/test_discovery_graph_index_cost.py) including nulls, a shared hash prefix, sliced chunks, wrong-owner digests, repeated target requests, empty input and a duplicated candidate rejection. 37510 matched all 480 timed ABBA calls against independently constructed Int32 rank arrays. Use [first_ranks](../../scripts/discovery/graph_index_cost.py) on the narrow three-column ranking and two-column targets. The 65,536-entry Boolean table occupies 64 KiB. Equal nonnull certificate digest strings in one Polars runtime give the same 16-bit address. Every possible match therefore survives the filter. Only the full owner and 64-character digest join can accept it. As in the signed response, valid candidate owner/digest pairs must be unique. Nulls and absent owners return zero. This proof applies to digest equality. Tautomer normalization or stereochemical equivalence can differ.

| Synthetic case | CPU ms direct → filter | Paired CPU ratio | Wall ms direct → filter | Paired wall ratio |
|---|---:|---:|---:|---:|
| Sparse | 3.1851 → .7632 | 4.15× | 1.7515 → .5879 | 2.97× |
| Dense | 3.3961 → .8603 | 3.94× | 1.9723 → .6585 | 2.92× |
| Fragmented | 3.8634 → .8654 | 4.44× | 2.1518 → .6552 | 3.30× |
| Same four hex digits | 3.2864 → .7862 | 4.22× | 1.8466 → .6212 | 3.06× |

Ratios are medians of paired block ratios. All hash-table block ratios exceeded 2.64× wall and 3.05× CPU. First use in one shared process took 1.211 ms CPU and .989 ms wall on the filter. The direct call came first and included more startup costs. No cold-speed ratio inferred. The Arrow prefix variant spent 12.99 ms on first use and fell below parity on shared prefixes (.84× CPU). Reversing the join gave 2.21–2.27× CPU. Use the hash filter. Synthetic comparison time saved per 845-target operation is about one millisecond. No estimate of other costs or of application throughput.

Benchmark 1.42 process CPU-s, 1.25 scope CPU-s, .174 GiB RSS, .096 GiB anonymous. Raw [benchmark.json](../../data/tmp/discovery_graph_index_cost_20261211/benchmark.json) f8fb9521798e7357cca5cf6892f605c7eecee2d52848c058c9827ee29b26bf54 holds 33,240 bytes of synthetic timings and provenance. No datasets, metric-key calls, fitted models or external resources.
