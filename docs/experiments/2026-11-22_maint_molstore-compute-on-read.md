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
