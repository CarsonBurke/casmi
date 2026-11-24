---
date: 2026-11-21
line: omni-scale
arm: r0-s-timeout-was-kmine-s-row-order-diagnosis-fix
status: legacy
result: r0 timeout traced to kmine row order (401 runs per batch, 134.6 MiB read); reordering store cut to 13.8 MiB and collation 391 -> 102 ms; r0 read took 255 s wall (about 50k cells/s)
topics: compute-infra, speed, omni
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22820 at b2b89c7b
---
### 2026-11-21 · omni-scale: r0's timeout was kmine's row order · diagnosis, fix, measured (CPU)

**What failed.** r0 (job 22513, omni-kin2 `ema_2822` scoring t128's 7.77M
cells) hit its 900 s slice 820 s into the read, against a predicted
6.4 min. The prediction priced the GPU and took the loader from W1, whose
table pack is in query order.

**Cause (measured on CPU, `data/tmp/omniscale_20261120/loader_prof.py`,
`perm_sim.py`).** kmine's 2.77M sampled rows were appended in the
molecule cache's order (`append_store` reads its source in a sweep), so a
6-query batch's ~1,265 molecules sat in about 401 separate runs of the
106 GB store (median 145 runs per query). On zstd btrfs every run is a
cold 128 KiB extent: one batch read 134.6 MiB from disk for about 33 MB
of records, ~530 GB over the table, and collated in 391 ms serially
(median, p90 755 ms, with read-ahead). The store itself reads at full
speed: a sequential scan of all 106 GB took under 2 min.

**Fix (a048850, e88fd46, ea0ee42).**
- `kpack.permute_store` reorders a store's rows past a fixed prefix as
  an external sort: a sequential sweep into per-window bucket files, then
  each window placed whole. It is byte for byte `pack_store` over the
  permuted records (test). Its output carries a rows id.
- `mine.group_order` puts the sampled rows in their first appearance by
  (group, cand). Simulated: 401 → 13 runs per batch.
- `mine store` now writes that order. `mine reorder` applied it to the
  existing kmine, re-rowing the pool, the universe and t128 (rows and
  edge keys).
- `evaluate score` refuses a table whose recorded rows id differs from
  its store's.

**Run.** The first reorder failed after 17 min with EIO on a placing
`pwrite`. Its scope was at its 6 GiB cap (4.3 GiB anonymous at 4/2 GiB
windows/steps). Afterwards every byte of the source, the partial copy and
the buckets read back clean, and btrfs's corruption counter stayed at
5,675. So it was not on-disk damage. Probable cause, not confirmed (the
kernel log is unreadable here): memory-cgroup pressure in the write path.
The rerun used 1 GiB steps and windows, synced each placed piece before
dropping its pages, and wrote buckets uncompressed. It took 840 s (sweep
289 s), with 70.2 GiB swept and placed, anonymous peak 2.4 GiB, cgroup
peak 5.0 GiB, CPU 759 s.

**Checks.** 0 of 3,000 sampled records past kgroups' rows differ in heavy atoms
from their pool SMILES. All 7,730,592 t128 candidate rows agree with the
re-rowed pool.

**Result.** The same 40 cold batches read 13.8 MiB each (from 134.6),
and collation fell to 102 ms median, p90 165 ms (from 391 ms and 755 ms):
about 70 s for the table on 6 ring workers. r0 is repriced from measured
rates: setup 30 s + prewarm 50 s + read about 390 s (omni2's ~40 s per
808k cells) ≈ 8 min, 1.9x inside its slice (job 22553). m1's training
reads the same store, so it gains the same.

**Measured (job 22553).** r0 took 255 s wall: setup 35 s, prewarm 36 s,
read 157 s, loader wait 25 s. VRAM 7.4 GiB, host anonymous peak
4.0 GiB, cgroup peak 8.0 GiB (page cache included). The 8 min estimate
was 2x pessimistic: the read ran at about 50k cells/s, against the
~20k/s taken from omni2.

