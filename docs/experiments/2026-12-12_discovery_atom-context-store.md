---
date: 2026-12-12
line: discovery
arm: atom-context-store
status: completed
result: 41207, 41212 and 41223. All live FIT, history, prospective and W1 slots connected. 1.144 GiB FIT for 137,511,643 atoms and 149,139,576 bonds. CUDA replay and slot checks passed.
topics: architecture, neural-ranker, inverse
code: scripts/discovery/atom_context_store.py, scripts/discovery/atom_context_build.py
scratch: data/tmp/discovery_atom_context_20261212/
---

## 2026-12-12 · Preserve every atom and bond in the physical menu

[40101](2026-12-12_discovery_trajectory-site-transfer.md) encoded 149,139,576 bonds over 5,719,427 FIT drawings. The two directional endpoint words alone cost 2.386 GB. [40905](2026-12-12_discovery_peak-graph-competition.md) pooled site codes before relating chemistry to measurements. This adapter exposes native undirected edges and every atom in order, including any isolated or disconnected components. No outcome, physical score or held exposure enters the encoding. [39199](2026-12-12_discovery_event-grade.md) motivates retaining both incident neighborhoods. Check every native field fits exact code bounds and every endpoint is live. Verify bidirectional degree counts and report disconnected drawings. Digest bind physical slots and owner order to prevent address drift.

Predict 1.2 GiB FIT total for i32 atom, edge, offsets, index. Scan signed 90.8M native catalogue in selected order once for FIT and products. W1 use drawn cache with authenticated names from retrieval_v13, no new parsing. Profile real first 128K unique FIT rows, W1 key coverage, and fixture replay. Predicted 13 CPU-s, 1.5 GiB RSS, 0.8 GiB anonymous vs minimum 4 CPU-s with interpreter and exact keys, scratch tiles and request map .4 GiB. 4 GiB cap and 52s guard including cold JIT. Full CPU path 50 CPU-s / .014 CPU-h versus 16 CPU-s sequential verification, native decode and writes, 2.3 GiB RSS and .9 GiB anonymous minimum .45 GiB staging. 4 GiB cap 105s guard. Tests 6 CPU-s / .002 CPU-h and .8 GiB RSS dominated by imports. GPU profile one pass over arbitrary positions sampled by size from FIT and every other archive, checking against native CSR; 7 GPU-s including launch and staged copies vs .4 s transfer floor. 2.5 GiB RSS peak (.95 GiB anonymous) vs .7 GiB interpreter and chunks, 3 GiB host 4 GiB device 35s guard. No efficacy read.

### 2026-12-12 · 41195 lookup and packing profile

10.12 CPU-s. 3.69 GiB RSS included 2.87 GiB file mapping at .91 GiB anonymous peak, driven by sparse key lookups across drawn store. First 131,072 FIT drawings 1.901s including JIT. W1 had 6,512/412,999 literal names missing from drawn index. Check the inverse graph cache for the missing rows before considering chemistry. 15 CPU-s, .9 GiB anonymous, 4 GiB RSS, 5 GiB cap, 60s guard, minimum one additional sparse index pass. Split W1 staging from catalogue to avoid competition for page cache.

### 2026-12-12 · 41204 fallback and 41207 catalogue

41204 3.93 CPU-s 3.53 GiB RSS .60 anonymous, 6,504/6,512 in molgraph. Preserve exact H and charge via structure.graph._molgraph_record and append only absent or clipped rows to the persistent drawn cache. W1 stage from signed native prefix and exact cache tails. 40 CPU-s vs 11s native scan, sparse lookup and I/O. Predict 4.1 GiB mapped and 1.4 GiB anonymous vs .8 GiB interpreter and reordered W1. 5 GiB cap and 122s guard. 41207 22.92 CPU-s 1.54 GiB RSS 1.01 anonymous, 5,908,746 unique native catalogue requests jointly. FIT 137,511,643 atoms, 149,139,576 bonds, all connected. Both product graph tables connected too.

### 2026-12-12 · Authenticated graph release

41212 W1 14.66 CPU-s, 3.68 GiB RSS and .97 anonymous. Exact 406,487 drawn cache, 6,504 molgraph and 8 cache fills. All 412,999 drawings connected. 41220 CPU fixture passed, 0.47 GiB anonymous. 41223 tested all physical indices against the signed [menu](2026-12-12_discovery_atom-menu.md), gathered every 997th position and checked every field by round trip, including degree reconstruction and a CUDA graph replay. 9.44 CPU-s, 2.00 GiB RSS and 1.36 anonymous including simultaneous label and score staging by the menu caller. 43 W board mean sampled with 41215 during loading. 1.45 GiB allocator reserve. Authenticated FIT graph load .651s, other loads .019/.025/.049s. At L=96 9,103 positions took 325 μs per CUDA graph replay, with the card sharing another lease. Timing on short archives (109/185/467 positions) had correspondingly larger fixed costs (132/146/157 μs). [GraphTable and pins](../../scripts/discovery/atom_context_store.py). [FIT](../../data/tmp/discovery_atom_context_20261212/fit/receipt.json), [history](../../data/tmp/discovery_atom_context_20261212/history/receipt.json), [prospective](../../data/tmp/discovery_atom_context_20261212/prospective/receipt.json), [W1](../../data/tmp/discovery_atom_context_20261212/w1/receipt.json). Receipt builder ef70b987 preceded import movement and unused loop binding cleanup (73c114f3). Address restoration tests use the released files, independent of the current builder.

Exhaustive bucket search minimizing sum of padded molecule lengths over occupied positions at 8-aligned caps. FIT four buckets (24,32,48,96) cost +14.73% capacity, five (24,32,40,48,96) +14.14%. History five (24,32,48,64,96) +18.11%, prospective (24,32,40,56,96) +18.10%, W1 (24,32,48,72,104) +18.93%. This is before per-owner batching, graph padding inside a fixed packet and quadratic adjacency. All elements and bond types allow exact reconstruction of the drawn features. Stereo, radicals and isotope labels are outside those features. An atom mask must clear the descriptor and all derived chemical channels, and account for what neighbors and global formulas imply.

### 2026-12-12 · Rebuild qualification

Independent review found no indexing defect. W1 receipt pins the actual released graph bytes, W1 literals, sparse native graph and drawn cache generation. It omits the source inverse cache generation and helper digest for the 6,504 molgraph fallbacks. After the eight legitimate persistent fills a rebuild uses eight more drawn rows and eight fewer new fills. Re-read the actual pinned CSR to reproduce this run.
