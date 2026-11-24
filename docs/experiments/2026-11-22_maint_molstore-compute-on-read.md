---
date: 2026-11-22
line: maint
arm: molstore-compute-on-read
status: running
result: unknown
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
- History: the registered prediction (/var/tmp/maint-probe/molsizes/pred.txt, 16:39) is copied below. mlq 24172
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
