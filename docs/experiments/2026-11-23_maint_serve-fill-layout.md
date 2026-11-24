---
date: 2026-11-23
line: maint
arm: serve-fill-layout
status: completed
result: "np500 call 0 cold fill: 0.68 s from the pool's own packed store (2 runs, 4.3 GB/s, at the analytic minimum) vs 41.9 s from the shared store (molstore_window; 24293, 60x); call 3 2.2-3.2 s; pools (np500, W1) are rescored whole, calls share no molecule; recommend serve read existing pool packed stores (no new layout), whole-store mass-ordered copy (~830 GB apparent) not now"
topics: omni, speed, compute-infra
---

## 2026-11-23: serve-fill-layout (maint)

**Question (lead).** On the full molecule store, serve's cold fill is the floor of omni's held calls: 18-45 s
for each 200k-row np500 call, plus GPU time (docs/experiments/2026-11-23_omnirow_omni-serve-held-process.md). There
are two candidate layout levers:
1. A persisted per-pool table, written once and read sequentially.
2. A mass-ordered copy of the rows serve touches.

Price both against the analytic minimum, recommend one, and build nothing yet.

**Counted first** (data/tmp/maint_20261123/servefill/overlap.py, overlap.json; cpujob 24287, 11 s):
- **np500:** 815,084 rows, all distinct molecules.
  - The bench's 4 calls (`serve_bench.calls_of`) share no molecule, and np500 shares no molecule (by ik14) with the
    W1 pool (768,605).
  - So within and across calls, nothing is reused. The reuse is whole pools rescored: np500 by every serve bench
    and A/A (11 mlq jobs on 24155's table alone), and W1 by every evaluation. 15 of the 17 experiment tables under
    data/tmp/omni*_2026112* link one packed store, data/e2s/omni/w1/packed.
- **The persisted per-pool table already exists:** evaluate.pack's `packed/`, a `kpack.PackedStore` in table order.
  - np500's is data/tmp/verifier_20261122/np500/table/packed: 21 GB apparent, built in 312 s.
  - Each np500 call's rows are 2 contiguous runs of it.
  - In the shared store, the same call is 115k-153k runs spread across 25.7M of its 26.75M rows, 2.8-9.3 GB of
    records.
  - `evaluate.score` already reads the packed store (`PackedStore`). serve does not: by design it reads the shared
    store through `graphtable.molstore_window` and writes no copy.

**Analytic minimum of a call's fill.** The bytes are 2.76 GB for call 0 and 9.27 GB for call 3.
- Warm (page cache): about 0.3 s and 1 s at about 10 GB/s of memcpy on 4 threads.
- Cold: the filesystem is zstd:3, with about a 6x ratio on these columns (molstore plan.md). So call 0 is about
  0.45 GB physical from NVMe, plus about 2.8 GB of decompression on 4 threads at about 1 GB/s each: about 0.7-1 s.
  Call 3 is about 2.5-3.5 s.
- If the batches read a mapped pool table directly, there is no separate fill at all: the count pass's reads are
  sequential and overlap the GPU.

**Prediction for fill.py** (paired in one process, A B A B, each cold; data/tmp/maint_20261123/servefill/fill.py):
- A, call 0's packed runs read sequentially (32 MiB preads, 4 in flight): cold 1.5-5 s (0.5-2 GB/s), warm 0.3-1 s.
- B, `molstore_window` of call 0 from the shared store, cold: 15-50 s, the same as omni's 18-45 s.
- A/B: 8-30x faster.
- Call 3, A only: cold 5-15 s.
- Cost: under 5 min wall on 4 CPUs. Anon about 3 GB (B's 2.8 GB window) and page cache up to about 3 GB, so the
  cap is 8 GB.

**Prediction for option 2** (arithmetic, not run):
- The rows serve touches across its pools are the union of the pool tables: np500 815k (21 GB) plus W1 769k (30 GB)
  plus kmine2 and cutlap, about 55 GB apparent.
- Ordered by mass, a call over whole queries becomes a few runs. The pool tables already give that, since each holds
  a query's candidates contiguously.
- So option 2 adds nothing for repeated pools. For novel candidates (gen's beam rounds, a new pool) it helps only if
  it covers every molecule a call could draw: a mass-ordered copy of the whole 26.75M-row store. That means about
  830 GB apparent (about 130 GB physical) rewritten in a new row order, plus a row map, because manifests pin the
  store's row numbers.

**Measured: fill.py, mlq 24293** (137 s; anon 5.51 GB, page cache 7.60 GB of an 8 GB cap; data/tmp/maint_20261123/servefill/fill.json).
Paired, each rep cold (eviction checked with fincore: 0 pages resident after the drop). The packed files are
btrfs-compressed ("encoded" extents).

| call | rows | A: pool's packed store, sequential | B: `molstore_window`, shared store | A warm |
|---|---|---|---|---|
| 0 | 203,572 | 2.84 GB in 0.69, 0.66 s (4.3 GB/s) | 2.77 GB in 44.2, 39.6 s | 0.64 s |
| 3 | 204,401 | 9.85 GB in 2.24, 3.24 s (3.0 GB/s) | not run (9.3 GB window) | 3.0 s |

- A is 60x faster than B on call 0: 0.68 s against 41.9 s, median of 2. The prediction was 8-30x, so the size was
  wrong and the direction right. A's prediction (1.5-5 s cold) was pessimistic: cold equals warm. NVMe plus zstd
  decompression on 4 threads keeps up with the 4-thread copy, so A sits at the analytic minimum I estimated
  (0.7-1 s; 2.5-3.5 s for call 3).
- B's 40-44 s is at the top of omni's 18-45 s. It ran on a loaded host and dropped each row's 128 KiB neighbourhood,
  so its cold is harder than a fill whose neighbours happen to be cached.
- This measures the I/O alone; it does not include a pool-table read's gather into batches. evaluate.score's
  PackedStore path already does that gather, with no table stage.

### Recommendation (2026-11-23)

**Option 1: serve reads a pool's existing packed store.** Build no new layout.
- **What:** when a serve call's rows belong to a built pool (evaluate.pack's `packed/`, rows in table order), serve
  takes the pool's `PackedStore`. It takes its records from there, not from a `molstore_window` of the shared store.
- **The table stage goes:** 40 s, as measured here, falls to 0 if batches gather straight from the map, or to 0.7 s
  (call 0) and 2-3 s (call 3) if it is copied in first.
- **The held call's floor becomes its GPU count and read,** about 15-35 s per omni's record. Per call: 18-45 s off a
  55-80 s floor.
- **Cost:**
  - Nothing new on disk: np500's 21 GB and W1's 30 GB packed stores exist.
  - A pool not yet packed costs one evaluate.pack (np500: 312 s for 815k rows, about 0.38 ms a row). That pays back
    by its second scoring (4 calls x ~40 s of fill each), and np500 has been scored at least 11 times.
- **Interface, for omni** (it owns serve, so this is its call):
  - `OmniServer.score(..., pool=Path)`: the pool's packed dir.
  - Map each call row to its packed row by (qid, ik14) through the pool's table.parquet `row`.
  - Accept the pool only if `rows_id(pool)` equals its build.json's, and every call row is found. Otherwise fall
    back to `molstore_window`.
  - `kpack.GatheredStore(PackedStore(pool), rows)` replaces `GatheredStore(window, at)`. Either batches read the map
    in place, or a `csr_window` over the PackedStore's columns at the call's rows reads 2 runs sequentially (the
    same reader, now with sequential input).
  - Parity: the packed records are `pack_store` of the same store rows that `GatheredStore` gathers, so the
    channels must be equal to the window path's. Check this with a paired A/A, as in 24155.
- **What it does not cover:** novel candidate sets (gen's beam rounds, a pool never packed) have no table to read.
  - Their floor stays the shared store's fill.
  - Computing on read loses there (molstore record, 24227).
  - The only layout lever is option 2's whole-store mass-ordered copy.

**Option 2: not recommended now.**
- For the pools serve rescores, the pool tables already are its "copy of the rows serve touches", in query order,
  which is as local as mass order for calls split by query.
- For novel candidates it must cover the whole store. That is a mass-ordered copy of 26.75M rows: about 830 GB
  apparent, about 130 GB physical, plus a row map, because manifests pin today's row numbers. Rewriting it means
  reading the store once in row order (about 800 GB decompressed: tens of minutes of CPU) and writing in mass order
  through `kpack.permute_store`-style scatter.
- What it buys: a query's candidates become one run of the store, and serve's fill becomes sequential. That is about
  the A column above for any candidate set drawn by mass window, but only if the candidate set is drawn by mass.
  gen's edits are not.
- Worth pricing again only if held calls on novel sets become the bottleneck. The read is the per-round fill time
  of gen's beam.
