---
date: 2026-11-23
line: maint
arm: serve-fill-layout
status: running
result: unknown
topics: [omni, speed, compute-infra]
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
