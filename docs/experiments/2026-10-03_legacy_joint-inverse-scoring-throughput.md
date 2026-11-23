---
date: 2026-10-03
line: legacy
arm: joint-inverse-scoring-throughput
status: completed
result: eval-pool scoring (37.7M rows) 55-75 min -> ~27 min est. (1.43 blocks/s) via cache-order packing, one-shot annotation, XOR-label fragment enumeration (k=2 1.62 s -> 0.11 s); MRR@25 .3568 vs .3579; training not faster
topics: speed, inverse
moved_from: ABLATIONS.md line 2435 at b2b89c7b
---
### Joint inverse scoring throughput (engineering, 2026-10-03)

Scoring the eval pool (37.7M rows, 28.4M distinct SMILES, 2749 queries) with a `v3_frag`-class model
took 55–75 min with sparse GPU use. Each 16384-candidate block spent 6–15 s on CPU against under 1 s
of GPU work. There were three causes:

* **Molecule packing paged through a 38 GB memmap cache.** Blocks were in pool order, so one block's
  molecules were spread over the whole 30M-row graph cache, which does not fit in RAM. `JointBlocks`
  now visits candidates in cache order (`argsort(graph_row)`) and scatters scores back through
  `item["cand"]`. Packing went from seconds to 0.16–0.4 s per block.
* **Peak annotation ran per block.** Annotations depend only on (spectrum, formula), and the pool has
  312,265 distinct keys. `annotate_keys` (numba, parallel) fills them all once in 5.5 s as a 1.46 GB
  int16 table. Blocks look keys up with `searchsorted`, and the table moves to the GPU once.
* **Fragment enumeration ran a union-find per bond subset**, which is O(m^k) union-finds per
  molecule. `casmi.fragments.enumerate_fragments` now skips non-cuts with cut-space labels: random
  64-bit labels on non-tree bonds, each tree bond labelled with the XOR over its subtree. A bond set
  is an edge cut iff its labels XOR to 0 (with high probability), so only zero-XOR sets get a flood
  fill. Bridge-only sets use a closed form, and a first pass sizes the output exactly. The output
  sets are identical to the old enumerator (brute-force tests against the definition, and 6000 pool
  molecules), but the order is now by cut size. On those molecules, k=2 takes 1.62 s -> 0.11 s and
  k=3 takes 22.9 s -> 1.0 s. Per block, enumeration is now 0.36–0.5 s, down from 3.5–4.5 s.

Verified on 120 queries (1.52M rows) against the old `inv_v3_frag` scores:
* MRR@25 is 0.3568 (old) vs 0.3579 (new), and top-25 sets are identical for 96.7 % of queries.
* Max score differences are 0.07 on `inv` (scale 9.3), 0.06–0.07 on `xe` and 0.10 on `joint`.
* `inv` uses no fragment or annotation code and moves as much as `xe`, so the differences are bf16
  numerics from a different packing.

Throughput is 1.43 blocks/s, so the full pool takes an estimated 27 min. Training did not speed up.
`v3_e180w03` (11348) ran entirely on the new enumerator at 3.1–5.2 steps/s, about the same as
`v3_frag`'s 3.9. During it the machine carried a load average of 60–78 on 24 cores from unrelated
processes, and GPU use was around 11 %. The 12 loader workers are CPU-starved, so the
fragment-free/fragment gap cannot be attributed until the loader is profiled on an idle machine.

Lesson: numba `cache=True` does not invalidate a caller's cache when a callee in another module
changes. `casmi.inverse.fragments` kept the old enumerator compiled in until its cache files were
deleted. After editing `casmi.fragments`, delete those caches (noted in its docstring).

