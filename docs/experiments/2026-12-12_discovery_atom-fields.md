---
date: 2026-12-12
line: discovery
arm: atom-fields
status: completed
result: 41265 deterministic embedding and gradient, 1024 drawings BF16 L24 .232→.0186ms (12.46×), L32 .293→.0226ms (12.95×). Exact forward, relative gradient error ≤1.94e−7.
topics: architecture, inverse, neural-ranker
code: src/casmi/inverse/atom_fields.py
scratch: data/tmp/discovery_atom_fields_20261212/
---

## 2026-12-12 · Atom field embedding gradients

[Atom-ion](2026-12-12_discovery_atom-ion.md) has nine disjoint 32×16 categorical embeddings per token. [41252](2026-12-12_discovery_atom-links.md) bypasses the dense padding gradient. Here all indices are active with high collision rates. Search atom embedding found [SpecUni V35](2026-12-07_specuni_v35-unfrozen-xattn.md), no matching sparse adjoint. Treat each 128 consecutive atoms as an implicit per-field one-hot matrix and multiply by the corresponding gradient tile. Deterministic FP32 reduction of partials, no sorting. Compare against the actual embedding, flattened before projection and cast to BF16 in autocast. Require exact forward and ≤1e−5 gradient relative norm error, bitwise repeat on GPU. No outcome data. Accelerate only if the isolated gain exceeds .05ms on a standard batch.

CPU fixture 5 CPU-s 0.6 GiB RSS, 2 GiB cap 26s vs 2 CPU-s imports. GPU JIT and interleaved captured comparison on 1,024 drawings × 24 and 32 tokens, 7 GPU-s / 8 CPU-s, 1.6 GiB RSS / 1.0 GiB anonymous vs .6 GiB interpreter, 2 GiB host 3 GiB device 29s guard. L=32 includes at least 18.9 MB BF16 output and gradient traffic and 2.36 MB IDs (~12μs at peak bandwidth), partials add 9.4 MB traffic at 128-row tiles. Expect >3x on dense gradient despite rearrangement cost.

### 2026-12-12 · 41262 and 41265

41262 CPU fixture passed, .37 GiB anonymous. [41265 profile](../../scripts/discovery/atom_fields_profile.py) 2.48s elapsed, 3.42 CPU-s, 1.42 GiB RSS / .78 anonymous and .137 GiB allocator reserve. One 29 W sample without co-tenants is too sparse to infer steady power. [Source](../../src/casmi/inverse/atom_fields.py) 971635a2. All FP32 and BF16 cases gave exact embeddings and identical repeated gradients, max gradient discrepancies 6.10e−5 absolute and 1.94e−7 relative norm. Timing interleaves 200 captured training replays per arm with fixed synthetic categories and half the atom positions padded. Baseline used torch embedding + field offsets + flatten + cast in BF16 autocast. New path writes embeddings directly to BF16, then applies a per-field one-hot matrix to 128 rows of incoming gradient with FP32 accumulation and deterministic partial reduction. L24 .23160→.01859 ms, L32 .29302→.02263 ms. Both save more than the preregistered .05ms. The immediate consumer is a dense autocast linear layer which would cast to BF16 anyway. Inputs are authenticated categories 0–31 per field. Model-level savings depend on the remaining dense operations.

### 2026-12-12 · Integrated production boundary check

[41242→41258](2026-12-12_discovery_atom-ion.md) yielded ~1ms/update at L24 with two fast paths vs larger synthetic shapes in 41239/41252. To disambiguate shapes, gradient layout and contention, directly compare combined categorical embedding, bidirectional bond matrix and ion reduction with incoming gradients of the actual production shape and explicit current-stream capture. Sample occupied positions on the authenticated FIT menu in the 24 and 32 buckets, use no targets or grades. Check bitwise repeat for all captured gradients, gradient norm discrepancy ≤.001 vs FP32 reduction oracle with BF16 inputs, and exact embeddings/adjacencies. Timed comparator uses original lower precision logsumexp for production correspondence. Expected isolated ~1ms saving/B128, uncertain with contention. 10 GPU-s / 12 CPU-s incl 1.23GB graph validation, minimum ~1s staging plus JIT, 2 GiB RSS, 1.35 anonymous vs .8 import and staged chunks. 3 GiB host, 4 GiB VRAM, 35s guard.

### 2026-12-12 · 41273 real operator shapes

[41273](../../scripts/discovery/atom_context_operators.py) passed explicit current-stream capture and double-replay equality on the three combined boundaries. 4.55s elapsed, 5.86 CPU-s, 1.88 GiB RSS, 1.22 anonymous and 2.05 GiB GPU reserve. One pre-kernel 13 W sample is uninformative. Positions sampled from the actual authenticated FIT graph menu, 1,024 drawings per width, with simulated dense derivatives, atom-ion products and influences. Max relative gradient error vs FP32 reduction oracle 2.12e−5, vs 2.82e−3 for the original mixed path. Both gave exact atom embedding and bond matrices. Original and fused interleaved 64 times each. L24 2.1983→.09476 ms (23.2×), L32 3.6552→.10881 ms (33.6×). This excludes dense model computations, actual batch draw, optimizer, loading, loss and graph stage. End-to-end gains must be measured directly.
