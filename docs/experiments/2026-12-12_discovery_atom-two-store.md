---
date: 2026-12-12
line: discovery
arm: atom-two-store
status: completed
result: 41424–25 built 199,845,368 unordered cyclic pairs from 342,250 shared addresses in 727 MB FIT. 41429 verified GPU references. 41435 direct deletion matched 63,596 directed products on 135 sampled drawings with max mass error .000198 Da.
topics: architecture, inverse, forward-model
code: scripts/discovery/atom_two_build.py, scripts/discovery/atom_two_store.py
scratch: data/tmp/discovery_atom_two_20261212/
---

## 2026-12-12 · Recover all connected two-boundary products without storing every pair

Search two-cut identified [39205–08](2026-12-12_discovery_path-alias.md), [38993/39027/38](2026-12-12_discovery_ion-two-cut.md), and the exact [two-boundary format](../../scripts/discovery/ion_two_cut.py). [41382/90](2026-12-12_discovery_atom-bridge-store.md) supplied endpoint and mass for each topological bridge in native order. Expose [an implicit product table](../ideas/atom-ion-foundation.md) for arbitrary measured peaks, including substituted views. No materialized product-by-peak events. No target, owner measurement or score enters geometry.

A pair of bridges yields one connected middle product. Record an inclusive DFS discovery interval for the child side of each, plus one orientation bit. At cut i retain its child if j lies inside that interval and its parent otherwise. Mass is whole minus the two excluded sides. The other two pieces are already K1 and their disconnected union is excluded. A cyclic pair yields two products if the two edges belong to the same nontrivial series class, i.e. identical fundamental-cycle incidence. Reuse signed ring inventories for [FIT](2026-12-12_discovery_fit-routes-two.md) and the production-only B4 [deployment axis](2026-12-12_discovery_deployment-menu.md). Assemble missing prefix rows from the authenticated graph, respecting lowlink overrides. In each class, cumulative mass increases from zero. For local rows i>j the product prefix[i]−prefix[j] keeps i.u and j.v and loses i.v and j.u, and the complementary product reverses endpoints. Share a single list of pair indices for graphs with equal sorted class sizes. Distinct disconnected alternatives never included. Include all connected products including single-atom segments.

Predict 91,287,382 prefix rows and <700 MB compact FIT additional data, >99% fewer physical pair-index cells by interning repeated layouts. Require exact counts against all available signed exposure rows. Verify endpoint and mass reconstruction by independent two-edge deletion on a graph sample with nested, disjoint, fused and macrocyclic cuts. Before launch measure true capacities. CPU census 6 CPU-s .8 GiB RSS and .5 anonymous vs imports and 180MB coordinates. 2 GiB cap 23s guard. Synthetic fixtures 12 CPU-s dominated by JIT .9 GiB RSS with 2 GiB cap 41s guard. Real CPU profile 131,072 FIT, 16,384 W1 4 CPUs 5 GiB 58s ~16 CPU-s and ~2.5 GiB RSS, .9 anonymous vs fixed 3.5GB hashed inputs plus compiler and bounded slices. Full CPU production amounts set after profile. GPU readback budget 10 GPU-s incl torch and signed copies vs .1s transfer + 1s hash floor, 11 CPU-s and 1.8 GiB RSS (.9 anon), 3 GiB host 5 GiB device 32s guard.

### Capacity census and JIT correction

41403 found FIT maxima 92 ring edges, 606 unordered pairs, 199,845,368 unordered ring plus 268,505,188 bridge pairs. Complete inventory before B4 de-duplication has maxima 64 and 1,770. 4.01 CPU-s, 1.11 GiB RSS (.52 anonymous + file mappings). 41421 stopped in Numba type checking after 8s (.56 GiB anon). The legacy quotient routine requires an int64 edge array even though raw IDs fit in bytes. Corrected, repeat same profile budget. The exact FIT byte count is at least 726.7 MB from census, primarily 547.7 MB edge coordinates and 110.35 MB bridge spans.

### Full projection budget

41422 profile loaded 3.5+ GB signed inputs in 1.30s, cold compiled and projected first 131,073 FIT drawings in 5.68s. Warm W1 16,385 in .0562s on 4 threads. 10.61 CPU-s, 1.15 GiB RSS (.616 GiB anonymous). FIT sample used 5,988 addresses to encode 2,722,475 ring pairs and W1 sample 15,006 for 529,421. Full base predict 27 CPU-s vs ~3 CPU-s hash and 6 CPU-s for a single pass over 130M edges plus ~7 CPU-s W1 legacy fallback and linear template pass. 4.6 GiB RSS (signed arrays mapped, .72 GB output and ~.62 GiB interpreter), 1.36 GiB anonymous, 6 GiB cap 48s guard. Production-only B4 supplement predict 22 CPU-s vs same hash and ~5 CPU-s edge floor plus deployment mapping, 4.1 GiB RSS (1.32 GiB anonymous), 6 GiB cap 46s. Both use 4 CPU workers.

### Validation budget

41424/25 constructed every role. For direct deletion on real data, take 24 evenly spaced IDs per role, max cyclic pair, max K1 count and max cyclic row IDs, and the W1 topology exception. No score reads. Use signed read-only inputs throughout, including the B4 suffix by itself. BFS enumeration covers every two-edge deletion on these graphs. Budget 17 CPU-s total incl fixture JIT vs 4GB SHA and several million edge visits in independent Python, 2.0 GiB RSS (.85 GiB anonymous) 4 GiB cap, 49s guard, 3 threads for reads. This combines the original fixture budget with real sample checks.

### 2026-12-12 · Authenticated coordinates, readback and edge-deletion checks

[Builder](../../scripts/discovery/atom_two_build.py) and [loader with pins](../../scripts/discovery/atom_two_store.py) produced 1,292,993,084 bytes of columns. 41424 base cost 16.20 CPU-s, 4.57 GiB RSS, 1.22 GiB anonymous. 41425 supplement 11.13 CPU-s, 4.01 GiB RSS, 1.02 GiB anonymous. Both beat forecast via shared JIT and warm files. Every FIT graph and 4,086,538 B4 suffix graphs used existing inventories. 5,753 B4 and all three assessment axes used native topology. Bridge spans preserve [41382/90](2026-12-12_discovery_atom-bridge-store.md) orientation and order. No component addresses are conditioned on spectral observations.

| Drawing axis | Drawings | Ring rows | Max rows | Max classes | Max unordered pairs | Templates | Addresses | Unordered pairs | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FIT](../../data/tmp/discovery_atom_two_20261212/fit/receipt.json) | 5,719,428 | 91,287,382 | 92 | 32 | 606 | 4,174 | 342,250 | 199,845,368 | 727,391,980 |
| [History](../../data/tmp/discovery_atom_two_20261212/history/receipt.json) | 106,765 | 1,776,176 | 90 | 28 | 909 | 2,496 | 242,722 | 3,940,912 | 15,829,242 |
| [Prospective](../../data/tmp/discovery_atom_two_20261212/prospective/receipt.json) | 178,796 | 2,928,107 | 72 | 21 | 2,016 | 1,779 | 137,438 | 6,386,279 | 23,750,308 |
| [W1](../../data/tmp/discovery_atom_two_20261212/w1/receipt.json) | 413,000 | 6,758,974 | 81 | 22 | 1,176 | 2,889 | 255,792 | 15,256,541 | 58,976,472 |
| [B4 suffix only](../../data/tmp/discovery_atom_two_20261212/deployment/receipt.json) | 4,092,291 | 53,470,290 | 64 | 24 | 1,770 | 3,209 | 274,333 | 119,946,899 | 467,045,082 |

FIT exceeded the 700 MB forecast. Its shared template pool saves 99.83% of explicit cyclic pair addresses. Adding 268,505,188 central bridge products to both directions of the 199,845,368 ring pairs gives 668,195,924 K2 products. One FP32 prefix per row is the largest column. Production concatenation rebases both ring offsets and template starts and has no second sentinel.

41429 [GPU checks](../../scripts/discovery/atom_two_verify.py) verified every span range, ring endpoint and pair address including 319,792,267 unordered pairs on merged production. Paired K1+K2 staging .804s FIT and 1.112s combined. 8.62 CPU-s, 1.79 GiB RSS, 1.13 GiB anonymous, 2.76 GiB device reserve. High-water page reclaim at 3 GiB cap, no per-job GPU power sample within the short run.

41435 [direct deletion](../../scripts/discovery/atom_two_oracle.py) found zero missing, duplicate or misoriented products. Four synthetic graphs include a nested branch, fused rings, a 67-atom macrocycle and repeated layout. Native sample totals 27 FIT, 27 history, 26 prospective, 28 W1 including 56,005 and 27 B4. Verified 41,050 bridge and 22,546 directed ring products. Largest absolute error .00019783 Da vs FP64 atom sums. This measures sample rounding with sequential subtractions for bridge losses. A single subtraction of summed losses can round differently. 8.23 CPU-s, 1.13 GiB RSS, .55 GiB anonymous. No ranking claim. [Segment model](2026-12-12_discovery_atom-segment.md) assesses learned use of these coordinates.
