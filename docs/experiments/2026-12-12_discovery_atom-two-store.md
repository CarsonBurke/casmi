---
date: 2026-12-12
line: discovery
arm: atom-two-store
status: running
result: unknown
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
