---
date: 2026-12-12
line: discovery
arm: atom-links
status: completed
result: 41252 deterministic adjacency and backward 2048×4×48 12.171→.0487 ms (250×), L=32 5.313→.0335 ms (159×), exact forward and FP32 gradient relative error ≤1.84e−7.
topics: architecture, inverse, neural-ranker
code: src/casmi/inverse/atom_links.py
scratch: data/tmp/discovery_atom_links_20261212/
---

## 2026-12-12 · Deterministic bond gradient from native endpoints

Search embedding backward empty. Adjacency found [open frontier](2026-12-11_discovery_open-frontier.md) and [live relation](2026-12-12_discovery_rel-live.md) outside this mechanism. [Atom-ion](2026-12-12_discovery_atom-ion.md) uses a dense adjacency per head. Nearly all encoded bonds are zero. [Atom-context](2026-12-12_discovery_atom-context-store.md) gives native, unique non-self undirected edges, both endpoints for every candidate, all connected and every degree verified. Scatter into zeros once, gather gradient of both directions, sum per head and code deterministically in FP32 over each drawing and then the batch. Require analogous fixture values, exact zeros on padding, non-contiguous incoming gradients and deterministic repeats. Predict max error below .001 on unit random derivatives vs FP32 oracle with an additional relative allowance 1e−5 for large sums, exact forward on valid simple graphs. Assumes a zero embedding row for padding. No outcome data.

Fixtures on CPU .0015 CPU-h 0.6 GiB RSS vs .35 imports, cap 2 GiB, 26s. GPU fixture and controlled captured comparison including forward and backward, world size one, 2048 drawings 32/48 atoms four heads. ~9 GPU-s, 10 CPU-s including JIT, 1.2 GiB RSS, .8 anonymous vs .6 imports. 2 GiB host and 4 GiB VRAM, 33s guard. For L=48 dense BF16 output 37.75MB minimum write and about 3.15MB read at full edge capacity, .023ms bandwidth lower bound without allocation or sparse transaction overhead. Predict >2x improvement vs sort backward on repeated dense indices. Profile first on representative synthetic graphs with several bond orders and opposite orientation gradients.

### 2026-12-12 · 41252 and 41253

41253 scalar gradient fixture passed, .44 GiB anonymous. [41252 controlled profile](../../scripts/discovery/atom_links_profile.py), source 973b3be0, 5.13s elapsed, 5.97 CPU-s, 1.65 GiB RSS and 1.01 anonymous, .467 GiB allocator reserve. One shared 63 W board sample during 41242+41251+41252 is too sparse to characterize this run. Across FP32 and BF16 fixtures on 17/48/104 slots and three or four heads all matrix entries exact, repeated gradients identical. Max gradient differences 1.91e−5 FP32 (relative norm 1.83e−7) and 1.91e−6 BF16. Inputs were chains of uniform random length including empty graphs, opposite orientations had different upstream derivatives. Benchmarked torch scatter + dense embedding and [sparse reconstruction](../../src/casmi/inverse/atom_links.py) over 80 interleaved forward + backward captured replays per variant, including transposed gradients but excluding all message GEMMs. L=48 12.171→.04866 ms (250.1×), L=32 5.313→.03348 ms (158.7×) for 2,048 graphs and four heads. Adjacent candidate density, layout, concurrent workloads and the surrounding training loop can all change the gain. The torch path differentiates a dense table with a very frequent padding index. The sparse path reads only actual edge gradients in both directions. The fast path assumes a simple graph with no duplicate unordered edge or self-bond.
