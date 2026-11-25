---
date: 2026-11-24
line: hwopt
arm: npneg-compact-lease
status: completed
result: "npneg control lease 162.1 to 75.2 s, SM busy 19.9% to 38.5%, MemoryHigh 410348 to 3156, 6.93 GiB VRAM; 10,046,886 scores bit-exact across np500 DB and W1; 178.4 s CPU pack reused across checkpoints"
topics: inverse, speed, compute-infra
code: scripts/inverse2/npneg/evaluate.py, src/casmi/e2s/graphtable.py
scratch: data/tmp/hwopt_npneg_20261124
---

## 2026-11-24 · Predictions

The frozen npneg read (control, mlq 24743) has 303,162 np500 DB candidates and 1,371,319
W1 shortlist candidates, and the exact acquisition order in its two query files. Compare all six score
columns as float bits against the recorded control using the same checkpoint, row maps, 8,192-row
GPU blocks, ordered spectrum lists and serving precision. No regeneration or ranker fit needed.
[Reference protocol](2026-11-24_npneg_served-rivals.md)

The row maps already move featurisation and index lookup out of the lease. The remaining map reads
carry poor locality. 24743 and 24744 were 19.9% and 21.0% SM busy by gpulog on 160 sampled lease-s
each. The first scored in 162.1 s with 257.9 CPU-s, 3.39 GiB peak anon and 6.93 GiB peak VRAM.
[The prior window-table gate](2026-11-23_inverse2_score-window-table.md) found the shared cache's
0.22 GB of selected records lay across 5.5 GB of pages in a 220k-candidate slice. Packing the same
records from a compact table takes 7.5–9.5 CPU-s and the score loop had no measured loader wait.
The observed end-to-end limit was the sparse cache fill. Move that fill to CPU and persist only
the distinct input records, in original cache order for exact batch shapes, plus identity and
query projections. The prior packed bench materializes tower and pair batches, which is useful
for frozen pair donors but would cost about an order of magnitude more staging bytes here.

Predictions before submitting:
- CPU pack, 4 CPUs, 10 GiB cap, 10 min limit. Minimum copy and persist approximately 1.6 GB plus
  the sparse input page reads. Plan for 90–260 s wall, 65–170 CPU-s, peak anon 1.6 GiB, peak
  resident 4.5 GiB (including clean mmap pages), 0 GiB VRAM and 0% GPU. First read depends on the
  cache's sparse btrfs extents. The file-backed destinations remove a second copy of the result.
- GPU comparison, 4 CPUs, 7 GiB host cap, 8.5 GiB declared VRAM and 4 min limit. The prior control
  occupied approximately 32 GPU-s by gpulog. Exact native torch shape and arithmetic make this
  the analytic work floor before GPU contention. Predict 47–68 s lease, 55–95 CPU-s,
  3.2 GiB peak anon, 5.2 GiB peak resident, 6.93 GiB peak VRAM and 55–73% lease SM busy
  as measured by gpulog. Peak anon and the on-disk compact inputs should leave headroom at
  MemoryHigh. Predict fewer than 1,000 high events and zero changed score bits. CPU-only
  comparison of the score tables is under 10 s, 10 CPU-s and 0.6 GiB peak RSS.

## 2026-11-24 · Historical evaluation audit

SM share is per job from `gpulog busy`. Page-reclaim events, host anon and device peaks
come from the jobs' `.snap/rss.jsonl` or mlq attempt resources. Shares for concurrent
jobs use the same card time.

| Job | Read | Lease SM share | Peak anon / VRAM (GiB) | MemoryHigh |
|---|---|---:|---:|---:|
| 24743 | npneg control, mapped sparse stores | 19.9% | 3.39 / 6.93 | 410,348 |
| 24744 | npneg matched control, mapped sparse stores | 21.0% | 3.31 / 6.93 | 446,362 |
| 24749 | npneg treatment, same stores | 21.1% | 3.44 / 6.93 | 433,836 |
| 24504 | omni-scale top-k diagnostic | 2.8% | 1.67 / 15.43 | 0 |
| 24861 | IsoFormer full-context W1-rest | 43.9% | 2.89 / 9.95 | 8,747 |
| 24747 / 24748 | writer control pair | 37.5% / 40.9% | 2.4–2.6 / 2.9 each | 0 |
| 24772 | writer lossless panel read | 56.5% | 2.60 / 3.19 | 0 |

- The writer's two control scorers overlap for the 654 sampled seconds. Their total busy
  share is 78.4%. The 11 GiB per-read declarations on 24747 and 24748 paid for 2.9 GiB
  per process. The lossless reader job 24772 measured 3.19 GiB. A rerun of those
  specific panel commands can use 4 GiB VRAM and a 4 GiB host cap. Distinguish these
  runs from the 23 GiB writer training jobs. Archived logs show 29 s until the first
  W1 batch and 18 s until the first clean-z batch, each including model compile when
  a reader precision or bucket is first seen. `ListReader.read` still prepares each
  host batch and copies its result synchronously.
- Omni 24504 runs the separate experimental top-k script. It exceeded its 10 GiB VRAM
  declaration while almost entirely host-side, so that run cannot set a cap for the
  production server. The production `OmniServer` has a verified packed-store path for
  archived tables (`--pool`), and `omni.evaluate` accepts CPU-built packed tables
  and checks their edges under cpujob before queueing. Dynamic tables still run
  `ev.prepare` (molecule lookup, spectral packing) before launching the GPU count.
  [Packed-store measurement](2026-11-23_maint_serve-pool.md)
- IsoFormer 24861 used an already packed Omni table, then 1,041 CPU-s filtering, constructing
  cells, packing batches, extracting the backbone and reading in 941 s. The source is
  still on gemini-lead. Its later `cf7d04c7` separates peak-bag annotation into worker
  prefetch. A host preparation profile should distinguish selection/cell layout from
  recurring collation before adding a duplicate tape.

CPU prep 24888 and dependent GPU score 24902 use the frozen control checkpoint. Focused
fixture job 24891 passed 17 CPU tests, incl. exact score, pair-state and ordering comparisons
between sparse and compact input, and stale pack refusal. It used 24 wall-s and peaked
at 0.52 GiB anon and 0.53 GiB resident.

## 2026-11-24 · CPU preparation result

Job 24888 copied 1.76 GiB of compact records and projected row and query tables
in 178.4 wall-s and 47.63 CPU-s, with 0.65 GiB peak anon and 0.75 GiB peak
resident. It performed no featurisation. The 10 GiB cap reclaimed cache
pages 145,692 times (peak cgroup memory 9.00 GiB). No gpulog sample attributed
a full stall to this job. Its sparse input is still I/O-bound. The one-time
reader pack amortises that cost across checkpoint reads, which now use
sequential compact stores. Host residency was below the 4.5 GiB forecast.

Writer correction. The 3.19 GiB figure for 24772 is its total cgroup memory
peak including file pages. Its `rss.py` receipt reports 3.4 GiB peak VRAM.

## 2026-11-24 · Source binding review

The compact row remap preserves both the cache's strict order on distinct graph IDs and
equality on repeats. The native batch planner still selects the same fingerprint for
each repeated graph. Two pack builders serialize under the same lock, with complete
directories published by rename.

The review found that a metadata check using only size and mtime could accept a
replacement with a preserved timestamp. The pack now checks device, inode and ctime
as well. The regression fixture rewrites a file with the same size and mtime. The
queued job 24902 was cancelled before starting. Before re-signing the scratch pack,
verify all original source SHA-256 bindings and the staged file stamps. The replacement
lease keeps the same predictions and input bytes as 24902. The revised test and
re-signing use 0 GiB VRAM, 0% GPU and under 30 wall-s, 15 CPU-s and 0.65 GiB resident
combined. The minimum for re-signing is one sequential hash read of each original source.

The revised fixture passed both cases in job 24915. It used 8 wall-s
and 0.47 GiB peak resident. GPU read 24916 is the replacement lease.

## 2026-11-24 · Concurrent writer scope check

By 19:38 MST, writer-analog decode jobs 24896 and 24897 had averaged
46.5% and 45.6% per-job SM busy over the same 480 sampled seconds.
A live `nvidia-smi` sample showed 12,506 MiB on each process, mapped
back to the jobs by cgroup, against 8 GiB declarations. The card was
at 29,068 MiB, 549 W and 100% sampled utilization while the inverse job
waited on VRAM. These are 512-wide draw loops with two queries a batch.
The 4 GiB declaration for the writer score panels applies to teacher-forced
scoring, a different entry point.

## 2026-11-24 · GPU read and parity

The compact read (24916) and exact parity comparison (24989) succeeded. The checkpoint,
roster, map and acquisition hashes matched the archived 24743 control. All six FP32
columns matched bit for bit in identical candidate order across all 303,162 np500
and 1,371,319 W1 rows (10,046,886 values). Ranks therefore match for the same tie policy.

| Measure | Sparse 24743 | Compact 24916 |
|---|---:|---:|
| Lease wall | 162.1 s | 75.2 s |
| np500 panel wall | 87.28 s | 19.26 s |
| W1 panel wall | 67.00 s | 48.26 s |
| Job CPU | 257.9 s | 170.1 s |
| Peak resident by mlq | 3.82 GiB | 3.67 GiB |
| Peak anon | 3.39 GiB | 3.42 GiB |
| Peak device VRAM | 6.93 GiB | 6.93 GiB |
| MemoryHigh events | 410,348 | 3,156 |
| Seconds in memory-full pressure | 12.7 | 2.8 |
| Per-job SM busy by gpulog | 19.9% | 38.5% |
| GPULog estimated busy device time | 31.8 s | 30.8 s |

The packed lease was 54% shorter and MemoryHigh events fell 130-fold while the
estimated useful GPU time stayed near 31 s. This compares two historical leases with
the same input and kernel shapes. The one-time 178.4 s CPU fill breaks even on total
serial wall at three checkpoint reads at the measured rates. A single read benefits
when the relevant resource is the GPU lease. The 7 GiB host and 8.5 GiB VRAM declarations
fit these peaks and leave room for a second job.

The forecast missed high on speed, CPU savings and SM share. The loop logs show
300 np500 parts in 16.5 s and 867 W1 parts in 38.2 s. Setup, first-window planning,
spectral encoding and file output account for the remaining 20.5 s of lease wall
in aggregate. The 170 CPU-s require at least 42.5 s on a four-CPU grant. The existing
read uses the compact maps but still plans, annotates and collates native parts on the
host. GPU capture overhead is also in the loop timings and was not profiled here.

GPULog sampled 80 s under the same two-job set (24916 and the Kaggle control, 24911).
Mean board draw was 329 W and the card's device-wide utilization was 60%, with peaks
of 482 W and 100%. Per-process SM shares averaged 38.5% for 24916 and 0.2% for 24911.
The simultaneous lease therefore added little SM competition in this read. The
38.5% share misses the 80% utilization target. The CPU/GPU boundaries, not another
increase in the VRAM declaration, are the remaining lever.

The next profile should separate W1 first-window setup, spectrum collation/encoding,
ring loader wait and kernel spans. Prepacking the query-side spectrum tensors and
annotation plan can remove repeat setup while preserving sequence and shapes. Measure
the loop first before staging every padded pair tensor. The existing native bench
reader streamed 9.77 GB for 2.70M pairs and measured 16.8% steady device activity on
its cold part. [Prior packed-reader limit](2026-11-21_bench_guarded-np-replay-inverse-throughput-and-lease-consolidation.md)

[Bit parity](../../data/tmp/hwopt_npneg_20261124/parity.json) ·
[Score receipt](../../data/tmp/hwopt_npneg_20261124/control/scores.json) ·
[Lease resource receipt](../../data/tmp/hwopt_npneg_20261124/score-rss.jsonl)

### Timing correction

This run used the native `score_joint` default `capture=False`. The loop's wall
includes launch, compile and execution time. CUDA graph capture contributed zero.
