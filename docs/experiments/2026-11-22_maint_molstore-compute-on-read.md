---
date: 2026-11-22
line: maint
arm: molstore-compute-on-read
status: completed
result: "not swapped: computed reads lose 2.4-3.8x on the W1 mix (24131) and np500's large molecules cost 0.43-2.9 CPU-ms computed vs ~0.1-0.2 ms stored row-order fill; computing wins only at <=25-35 atoms (24227, noisy); a <=35-atom hybrid would free ~590 GB apparent (~90 GB physical) for no serve gain, deferred; append 8x faster computed; hydrogens.bin.partial removed"
---

## 2026-11-22: molstore-compute-on-read (maint)

**Question.** Can the shared store molstore_k3_f8192_b370d7adc364 (26.75M rows, 797G apparent) keep only its graph
columns, with the fragment and formula columns computed on read by `record_from_graph`, bitwise equal and faster on
the hot paths? Approved by the lead 2026-11-22, with these conditions: end-to-end before and after benchmarks, a
bitwise verify of every row, a coordinated swap, and the old files dropped only after a day of rollback.

**Measured before this record** (data/tmp/maint_20261122/molstore/plan.md):
- On 5,000 random rows, the whole record from the row's graph columns is bitwise equal.
- It costs 0.28 ms per record to compute, against 12-27 ms to read sparsely from today's columns.

**Predictions** (registered before the build):
- Size:
  - The compact store's columns are 13.0-13.5G apparent: atom_feat 6.25, hydrogens 0.7, bonds 3.0, bond_feat 2.2,
    offsets 0.86, status 0.03; index and keys 0.9G more.
  - 2.5-4G physical with btrfs compression.
  - Freed once the rollback clone goes: about 780G apparent, and 90-170G physical (df delta).
- Verify: one pass over all rows, 25-40 min on 8 workers. Exceptions (rows that a computed record does not equal)
  number at most 1,000, most likely 0; a candidate source is an atom with more than 4 H, where atom_feat clips.
- Hot paths, on 64,000 W1-shortlist records (data/tmp/maint_20261122/molstore/bench.py; byte-identical outputs
  before and after):
  - Collator-shaped read: today 10-30 ms per molecule wall. After: 0.3-0.6 ms per molecule, CPU-bound with no IO
    (at least 20x faster).
  - kpack pack_store, as omni evaluate.pack uses it: CPU time rises by at most 64k x 0.3 ms ~ 20 CPU-s.
    Wall at most today's, and likely 2-5x lower (the IO goes away).
  - kpack append_store, as omni mine.store uses it: today minutes (`featurise` docstring: about 35 ms per record
    gathered). After: under 30 s.

**Treatment and control.** Control is main at 9c4fa6a1 on the full store; treatment is the branch molstore on the
compacted store; the script and rows are the same.

**Measured: verify and the before benchmarks** (the swap and the after benchmarks are to come):
- Verify (mlq 23456; data/tmp/maint_20261122/molstore/compact/verify.json): all 26,753,574 rows, holding 19.83B
  fragments, are bitwise equal in every column and every row length. 0 exceptions. 1,430 s on 8 workers, against a
  predicted 25-40 min. The hydrogens column is 694,541,350 bytes, one per atom. atom_feat clips the H count at 4, and that
  clip changed no record.
- Before, on main at 9c4fa6a1 with the full store (mlq 23439 and 23468; data/tmp/maint_20261122/molstore/bench/):

  | Step | Wall | CPU | Output digest |
  |---|---|---|---|
  | pack_store, 64k records | 28.3 s | 30.8 s | 8e019627bef9bbb0 |
  | append_store, 64k records | 81.1 s | 26.3 s | 8e019627bef9bbb0 |
  | Collator-shaped read, 20k warm rows | 5.8 s (0.29 ms/molecule) | 4.0 s | f974d3dac45989f5 |
  | Collator-shaped read, 20k cold rows | 16.0 s (0.80 ms/molecule) | 6.2 s | a845a8f2acb7cbd3 |

- The read prediction (10-30 ms per molecule today) was wrong by more than 10x. It came from sparse single-record reads
  in the plan's probe; the W1-shortlist rows are clustered, and readahead serves neighbours. So the read gain to
  expect is far smaller than the 20x predicted. The after-benchmark settles it, and computing at about 0.3 ms per
  molecule may even lose on warm rows.

**Measured: compute-on-read, before the swap** (2026-11-23). The unswapped store, read through a symlinked view
with no computed columns (data/tmp/maint_20261122/molstore/shadow), on the same script and rows. Predictions were
registered before each run (/var/tmp/maint-probe/molstore/pred_computed.txt). All four digests equal the
before-run's in both runs.

| Step | Before | ca10fc38 (mlq 23521) | 9ee3496d (mlq 23533) | Predicted |
|---|---|---|---|---|
| pack_store, 64k | 28.3 s | 16.3 s (29.4 CPU-s) | 18.6 s (27.2 CPU-s) | 10-20 s |
| append_store, 64k | 81.1 s | 26.5 s (23.9 CPU-s) | 40.0 s (28.6 CPU-s) | 15-30 s |
| read, 20k warm | 0.29 ms/molecule | 0.25 | 0.27 | 0.15-0.35 |
| read, 20k cold | 0.80 ms/molecule | 0.28 | 0.31 | 0.2-0.4 |

- **Peak RSS:** 1.3G, then 1.5G.
- **Both runs lost time to contention:** each waited for a CPU for 11% of its run, and 23533 was also reclaimed at
  MemoryHigh 45k times under its 4G cap.
- **Both are within the lead's bar** of 1.5x today on pack and reads.
- **What 9ee3496d changed:**
  - It fixed the red-team's findings on ca10fc38: short output buffers, held records that were views keeping whole
    batches alive, a failed batch failing all its rows, a fork during the first numba compile, and thread
    oversubscription.
- **Append got slower in 9ee3496d, and the cause is not yet isolated:**
  - 26.5 to 40.0 s wall, and 23.9 to 28.6 CPU-s.
  - The suspect is the grant split in append_store: one compute thread per block when 16 blocks run at once on 4 CPUs.
  - Memory reclaim is the other candidate.
  - Next: rerun both commits back to back at 6G.

**Measured: repeated, both paths on one commit** (2026-11-23, mlq 24131, molstore 80864ab9; bench_reps.py, 5 reps a
cell after one discarded warm rep, 4 CPUs, 10G cap). The rows and digests are the same as above; all 60 reps' digests
equal across paths. Stored is the unswapped full store, and computed is the shadow view, pinned to the 450 parts that
hydrogens.bin.partial covers. The first try (mlq 23742) failed because the view held 3 rows past that file. The
prediction was registered first: /var/tmp/maint-probe/molstore/pred_reps.txt. Log:
data/tmp/maint_20261122/molstore/bench_reps_rerun.txt.

Medians in seconds, with each cell's spread ((max - min) / median) in brackets:

| Step | Computed, warm | Stored, warm | Ratio, warm | Computed, cold | Stored, cold | Ratio, cold | Predicted ratio |
|---|---|---|---|---|---|---|---|
| pack_store, 64k | 22.46 (0.91) | 15.06 (0.27) | 1.49 | 17.1 (1.83) | 14.47 (0.07) | 1.18 | ~0.6 |
| append_store, 64k | 8.58 (0.44) | 68.46 (0.10) | 0.13 | 10.2 (1.52) | 83.3 (1.00) | 0.12 | ~0.4 |
| read, 20k (ms/molecule) | 0.175 (0.15) | 0.047 (0.11) | 3.8 | 0.48 (0.53) | 0.20 (0.45) | 2.4 | 0.9 warm, 0.35 cold |

Ratio is computed over stored.

- Append is the only clear win: 8x, both warm and cold. The stored append is bound by the store's IO; its wall is
  3x its CPU.
- Reads and pack lose against the same commit's stored path:
  - Reads: computed costs 0.175 ms a molecule warm, which is the compute cost. A stored read of these clustered
    rows is 0.047 ms warm and 0.20 ms cold.
  - Pack: 1.2-1.5x slower, with noisy computed cells.
  - The earlier before-run (9c4fa6a1, 0.29 ms warm, 0.80 ms cold) is not a like-for-like control for this commit.
- My predictions were wrong on direction for pack and reads. I took the stored costs from the 9c4fa6a1 single runs.
- Against the lead's bar (within 1.5x of stored on pack and reads):
  - Pack passes narrowly warm (1.49).
  - Reads fail: 3.8x warm and 2.4x cold.
  - So the swap's case rests on disk (about 780G apparent) and append, not on read speed.
- The per-size bench (omni's request, next) tests whether a hybrid that keeps large molecules stored recovers the reads.

### 2026-11-23: stored against computed by molecule size (omni's request): prediction

Script: data/tmp/maint_20261123/molsizes/bench_sizes.py. Sample: the 204,401 distinct molecules of omni's np500
bench call 3, in atom classes 1-30, 31-45, 46-60, 61-80 and 81-128; 2,000 seeded rows a class, sorted. Per class and
path, `kpack.gather_into` into preallocated room, in ms a record: cold on 1 thread, then warm on 1 and on 4 threads.
Outputs must be equal byte for byte. Then the computed columns' bytes over the whole store, above each atom count.
- Stored is the full store. Computed is the shadow view (graph columns plus hydrogens.bin.partial).
- Cold evicts only the sampled rows' byte ranges (widened to 1 MiB), not the shared store's files. The first
  attempt evicted whole files; it is not rerun that way.
- History: the registered prediction (data/tmp/maint_20261123/molsizes/pred_1639.txt, 16:39) is copied below. mlq 24172
  failed on a room-dtype bug. mlq 24173 measured classes 31-45 and 46-60, then the agent restart cancelled it. So
  those two classes were seen before this rerun; 1-30 holds no row of call 3 (np500's molecules are large).

Registered at 16:39:
- Stored warm t1: 0.05-0.3 in every class, rising with record bytes. Stored cold t1: 0.5-3 (random page reads).
- Computed warm t1: 0.3-1 (1-30), 0.8-2 (31-45), 1.5-4 (46-60), 3-8 (61-80), 6-25 (81-128): superlinear in atoms.
- Computed t4 / t1: 0.3-0.5.
- Cold: computed beats stored cold below ~45 atoms; stored cold wins above ~60 (crossover 45-60).
- Stored KB a record: 2-6 (1-30), rising to 30-100 (81-128).
- Hybrid disk: rows above 60 atoms are 5-15% of the store but 30-50% of the computed columns' bytes.

Seen in 24173 (whole-file eviction), ms a record:

| atoms | share of call 3 | stored KB | stored cold t1 | stored warm t1 / t4 | computed cold t1 | computed warm t1 / t4 |
|---|---|---|---|---|---|---|
| 31-45 | 0.42 | 26.4 | 0.37 | 0.225 / 0.192 | 0.606 | 0.484 / 0.216 |
| 46-60 | 0.37 | 42.1 | 0.58 | 0.152 / 0.301 | 1.374 | 1.408 / 0.397 |

This already falsifies the crossover: stored wins cold in both classes. Revised for the two classes left, before
the rerun:
- 61-80: computed warm t1 2.5-5, t4 0.8-1.6. Stored cold t1 0.7-1.5, warm 0.15-0.4.
- 81-128: computed warm t1 5-15, t4 1.5-5. Stored cold t1 1-3.
- Stored wins every class, cold and warm. Then the fully computed layout loses serve's reads, and a hybrid (stored
  above a threshold) saves only the small molecules' bytes.
- Disk: of about 780 GB apparent (about 130 GB physical, zstd), rows above 45 atoms hold 40-60% of the bytes.
- Cost: about 10 min wall, 4 CPUs, under 2 GB anon. The page cache of the warm reps (2,000 rows x 15 files x
  128 KiB extents, about 4 GB) is inside a 6 GB cap, so warm stays warm.

**Measured: mlq 24204** (209 s, anon 1.16 GB, page cache 2.49 GB of a 6 GB cap; per-row eviction; 3 reps a cell; paths
run one after the other; log and json: data/tmp/maint_20261123/molsizes/run_24204.log, bench_sizes_24204.json).
Digests are equal in every class. ms a record:

| atoms (np500 call 3) | share | stored KB | stored cold t1 | stored warm t1 / t4 | computed cold t1 | computed warm t1 / t4 |
|---|---|---|---|---|---|---|
| 31-45 | 0.42 | 26.4 | 0.744 | 0.151 / 0.436 | 0.973 | 1.535 / 0.160 |
| 46-60 | 0.37 | 42.1 | 0.403 | 0.256 / 0.166 | 0.732 | 0.834 / 0.300 |
| 61-80 | 0.17 | 73.7 | 0.680 | 0.339 / 0.540 | 1.305 | 1.312 / 0.640 |
| 81-128 | 0.05 | 118.6 | 0.313 | 0.294 / 0.277 | 3.207 | 2.719 / 1.111 |

- The computed columns hold 828 GB apparent (1e9 B) over the store's 26,753,577 rows. The bytes above an atom count:
  30: 4.30M rows, 313.8 GB. 45: 1.35M, 158.3 GB. 60: 0.48M, 47.5 GB. 80: 64k, 4.6 GB.
- So my disk prediction was wrong in direction. Small molecules hold most of the bytes (62% at 30 atoms or fewer),
  because there are many of them. A hybrid computing below 30-45 atoms would free 514-670 GB apparent, not just the
  small molecules' share.
- The cells are noisy. Warm t1 is above cold t1 for computed 31-45, and stored t4 is above stored t1 in two classes.
  Host contention is the cause: the paths ran minutes apart, so each saw a different load. Stored is still at or below
  computed in 11 of 12 cells.
- No store-wide sample was taken, so the class a hybrid would compute (1-30) is unpriced. Hence the rerun below.

**Prediction for the rerun** (interleaved: within each rep the two paths alternate, the order flipping every rep; 5
reps; wall and process CPU time; np500 classes as above, plus the store's rows sampled uniformly in classes 1-15,
16-25, 26-35 and 36-45; byte totals above 15/20/25/30/35/40/45/60/80 atoms):
- Store sample, computed warm t1: 0.05-0.15 (1-15), 0.1-0.3 (16-25), 0.2-0.6 (26-35), 0.4-1.0 (36-45). Stored warm
  t1: 0.03-0.15 in each. Stored cold t1: 0.2-0.7.
- Cold: computed beats stored at 25 atoms or fewer, and loses above 35. Warm: stored wins every class.
- np500: the same ordering as 24204, with spreads under 0.3.
- Cost: 6-10 min wall on 4 CPUs, anon under 1.5 GB, page cache under 3 GB.

**Measured: the interleaved rerun, mlq 24227** (570 s, anon 1.04 GB, page cache 3.07 GB of a 5 GB cap; json and log:
data/tmp/maint_20261123/molsizes/bench_sizes_24227.json, run_24227.log). Digests are equal in all 8 classes.
Per record, in ms: wall, then process CPU time in brackets.

| sample, atoms | share | stored KB | cold t1, stored / computed | warm t1, stored / computed | warm t4 wall, stored / computed |
|---|---|---|---|---|---|
| store 1-15 | 0.04 | 7.7 | 0.355 / 0.136 | 0.101 (0.069) / 0.056 (0.054) | 0.073 / 0.023 |
| store 16-25 | 0.58 | 21.0 | 0.281 / 0.217 | 0.261 (0.177) / 0.156 (0.154) | 0.280 / 0.205 |
| store 26-35 | 0.28 | 34.2 | 3.87 / 0.713 | 5.09 (0.728) / 0.568 (0.429) | 0.411 / 0.272 |
| store 36-45 | 0.04 | 67.9 | 0.998 / 0.931 | 0.457 (0.199) / 0.839 (0.598) | 0.134 / 0.197 |
| np500 31-45 | 0.42 | 27.1 | 0.406 / 0.415 | 0.380 (0.204) / 0.625 (0.433) | 0.073 / 0.149 |
| np500 46-60 | 0.37 | 43.0 | 0.474 / 0.781 | 0.522 (0.336) / 1.195 (0.876) | 0.183 / 0.341 |
| np500 61-80 | 0.17 | 72.4 | 0.977 / 1.643 | 1.223 (0.884) / 2.24 (1.619) | 0.524 / 0.691 |
| np500 81-128 | 0.05 | 115.6 | 0.354 / 1.759 | 1.635 (0.859) / 3.452 (2.918) | 0.704 / 0.975 |

Bytes of the computed columns above each atom count (of 828 GB apparent): 15: 819. 20: 741. 25: 495. 30: 314.
35: 237. 40: 193. 45: 158. 60: 47.5. 80: 4.6.

- **The measurement is weak.** Interleaving did not tame the spreads: (max - min) / median was 0.06-8.8, with stored
  cells worst (store 26-35 has 3.9-5.1 ms outliers). Stored warm CPU of 0.2-0.9 ms for a 27-116 KB copy means pages
  were not warm: page cache is charged to the cgroup, and the host was loaded (io some 4-9%). The computed CPU column
  is the most robust number: 0.054, 0.154, 0.43, 0.60 ms by store class; 0.43-2.9 ms on np500. It is superlinear in
  atoms, as predicted.
- **Against the prediction:**
  - Computed beats or ties stored at 25 atoms or fewer, cold and warm: right for cold, wrong for warm, where I
    predicted stored wins every class.
  - Stored wins above about 35-45 atoms on CPU and in most wall cells: right.
  - np500 spreads under 0.3: wrong.
  - Wall: 570 s against 6-10 min: right.
- **Where the crossover sits:** at about 35 atoms; computing is cheaper below it, storing above. The 26-35 class
  leans computed, but its stored cells are the noisiest.

### 2026-11-23: decision: drop the swap, defer the hybrid; the partial file removed

Who started the compaction, and why it stops at hydrogens.bin.partial: it did not fail.
- This line started it (maint, approved by the lead 2026-11-22 with a coordinated swap).
- verify writes `hydrogens.bin.partial` as its first step. The verifies were mlq 23456 (22:08-22:31, 8 workers) and
  23668 (11:00-11:49, 4 workers, compiled kernel). Both passed with 0 exceptions on 26,753,574 rows. The file's
  11:00 mtime is 23668 starting.
- 23534 and 23620 were cancelled: one at the lead's end-of-day hold ("no molstore swap tonight: unattended is the
  wrong time"), and one resubmitted at 4 workers.
- The `swap` step was never run, for three reasons:
  1. The lead ordered verify, then merge, then a swap coordinated with omni-scale and ranker.
  2. At about 12:10 maint was reassigned to the Kaggle catalogue.
  3. The bench behind the merge (23669: "computed beat stored in all 6 cells") ran at a 4 GB cap that counts page
     cache, which starved the stored path. Its rerun at 10 GB (24131) reversed the read verdict: computed reads are
     2.4-3.8x slower.

Decision:
- **Do not finish the swap.** A computed layout makes serve's reads slower:
  - np500's molecules are large: call 3's 10th-percentile molecule has 37 atoms.
  - Computing them costs 0.43-2.9 CPU-ms a record on 1 thread, against omni's measured cold fill of the stored store
    in row order, 0.09-0.22 ms a record.
  - At 4 threads, computing a 200k call costs about 70-140 s wall, against a 18-45 s fill.
  - The W1-shortlist mix loses 2.4-3.8x on reads (24131).
  - Only append wins (8x). It is rare: 3 rows were added since 11:00.
- **Do not build the hybrid now.** A store computed at 35 atoms or fewer and stored above would hold 237 GB
  apparent of 828, freeing about 590 GB apparent. At the sampled zstd ratios (plan.md, about 6x) that is about
  90 GB physical, against 1.2 TB free on /home.
  - Serve gains nothing from it: 90% of its rows are stored either way.
  - Small-molecule reads gain at most 1-2x, at the noise level of this bench.
  - It needs a new layout: stored-only fragment offsets for the large rows, plus gather_into, verify and rollback
    support. It also needs about 240 GB of record rewrite I/O on a loaded host.
  - Revisit it if disk gets tight, or if a hot path is dominated by cold small-molecule reads. The thresholds and
    byte totals above price it.
- **Removed:** hydrogens.bin.partial (694,541,350 B) and the shadow view (data/tmp/maint_20261122/molstore/shadow,
  links only). `casmi.disk gc` kept both: they were cited, named in code, and changed within 12 h. They were
  removed by hand, as this decision is the owner's.
  - Nothing had them open (/proc fd and maps scan).
  - `MolStore(mol_cache())` opens as before: 26,753,577 rows, full layout.
  - A later swap regenerates the column with `compact_molstore.py verify`. The compute-on-read code on main stays;
    it serves any store built compact.
- **Serve's lever is elsewhere.** omni reports about 13x read amplification on the full store, from 128 KiB
  compressed extents and one record in about 130 rows. The layout lever is to lay the records out in serve's own
  order, by mass, or to make a per-call record table persistent, not compute-on-read. That is omni's call.
