---
date: 2026-12-11
line: v33
arm: frozen-prefetch
status: completed
result: "Three real K128 training grids, identical CPU decode. Warm host through decode 9.90→6.82 ms/bag, 45.22→37.40 ms including a 32 ms simulated consumer. No GPU measurement."
topics: speed, forward-model, training-recipe
---

## 2026-12-11: frozen-prefetch (v33)

### 2026-12-11 · Registered host diagnostic

[Frozen replay](2026-12-11_v33_frozen-reuse.md) 36197 used K4 on CPU. 36216 finished one GPU K128 question before the second exceeded its allocator. Replay took 64.5 and 32.1 ms on that first question, excluding host packing. [Panel packing](2026-12-11_v33_panel-host-packing.md) found earlier mmap faults on large slates. Here the target is the frozen training path under 5661be443. Test whether molecule reads and packing remain material after warming, on actual repeated training inputs before changing replay.

Use the first 32 K128 positions with 1–4 scans on fold-1 shard 0, one bag per batch, 2 workers and depth 2, heavy row overlay. Warm once then compare full packing A against preparing only the judge inputs B in A B B A order. Follow with B A A B where a fixed 32 ms consumer models overlap. Report CPU per bag, wall and wait, process read volume, largest buffer and ordered physical key checksum. Exclude training, learned tensors and cache I/O here. Predict ≥2× less CPU and ≥3 ms/bag wall saved before overlap. Exposed wait may be small when pages are hot. If ≥1 ms CPU saved per bag or ≥1 ms residual wait, test an actual hit path and require identical CPU numerical results. Include cache transfer separately, where disk vs SHA-256 is unresolved. No holdout inputs or GPU.

A first read costs one training shard, library imports and the real payload pages. CPU minimum ~4 s plus gather and templates. Predict 9–22 CPU-s, 1.5–3 GiB peak RSS including mappings vs ~.8 GiB floor for PyTorch, NumPy, one shard and three simultaneous packs. Admission 4G, 2 CPUs, 60s. No persistent output. Use mlq logs for evidence.

### 2026-12-11 · Host diagnosis and staged replay prediction

36253 measured real training positions 0–31. The first pass spent 64.83 ms/bag, read 371.87 MB and had 22,531 major faults. Warm A/B CPU averaged 4.79/2.03 ms and wall 3.34/1.69 ms. With 32 ms simulated consumption, CPU 3.92/1.62 ms and wait .69/.13 ms. Same ordered key SHA-256 12e3de70…69b6d8. Peak host pack 14.96 MB. Process CPU 4.07s, peak RSS 1.89 GiB, .58 GiB anon. The unoverlapped wall prediction missed by 1.35 ms. The CPU reduction exceeds the 1 ms criterion. Hot page packing explains little waiting under the simulated load. Large production slates may cycle many more pages than these 32.

Test moving the synchronous cache read and SHA-256 into the existing worker pool, replacing full packing on confirmed hits. Keep identity and version checks at consumption. Bound additional in-flight data by 64 MiB, synchronously read larger hits and fully pack all misses. No caching of judge inputs. Require exact synthetic all-output, RNG and gradient parity after bridge/context changes, unchanged ordering and batch membership, early failures on slate, cache or precision mismatch, and no store access on hits. CPU fixtures minimum 3 s for imports and toy passes, ~.5 GiB peak. Predict 7–16 CPU-s, .9 GiB RSS, cap 3G / two CPUs / 47s.

Real replay test on the first three positions satisfying K128, one or two scans, ≤65,536 padded fragment slots and pairs per 36216. Fill using foldA stage 1, training-mode frozen Forward on CPU, no fit, no score-based selection. Compare A full host pack and ordinary replay vs B staged replay on each real input four times in order, two workers depth two, ABBA and BAAB with 32 ms simulated consumer. Measure host preparation through decoded CPU grid, count bytes and verify independent tensor digests outside timing. Expect ≥1 ms/bag less CPU or ≥1 ms/bag lower residual wall under overlap. Disk pages may be hot. No claims about GPU speed. CPU minimum one checkpoint load and three actual Forward calls, ~8 CPU-s and 1.5 GiB RSS for runtime, inputs and largest active chunk. Forecast 16–50 CPU-s, 2.5–3.5 GiB peak RSS. Cap 5G / two CPUs / 95s.

### 2026-12-11 · Real readback and limits

36263 used positions 0, 11, 16 of training shard 0 (2fd4528a…34d02d), foldA stage 1 (be0e1c8a…103bee), one, one and two scans, padded pairs 32768, 65536, 49152. 35,668,984 bytes stored vs 45,012,992 dense. Initial untimed control combined identical physical keys, all decoded tensor bytes and absent-info representation (93f6756f…51b219). Keys contain process-local store identity. Compare digests within a process. CPU 42.73s, peak RSS 2.64 GiB, 1.68 GiB anon. No validation or optimization.

| mean per bag, ms | full pack and replay | staged read |
|---|---:|---:|
| Host through decoded grid | 9.90 | 6.82 |
| Process CPU | 12.11 | 12.02 |
| Including 32 ms simulated consumer | 45.22 | 37.40 |
| Process CPU with consumer | 13.48 | 11.75 |

This meets the residual wall criterion. Hot packing alone explained only a small part of the wait in 36253. Staging reads in advance lets the main thread skip synchronous SHA-256 too. The first synchronous check also encountered 2,473 major faults, and even during warmed overlap the full-pack path recorded 843 and 434. Staged passes had no major faults or process-level disk reads. These tiny repeated slates fit in file cache. The 7.82 ms difference includes that storage asymmetry. The largest prefetched payload was 12.58 MB vs the 3.19 MB largest baseline molecule pack among these three. No evidence yet for the steady-state speed on a GPU or on full epochs of cold data.

Reproduce with `python scripts/v33/profile_frozen_prefetch.py` (36253) and `python scripts/v33/profile_frozen_prefetch.py --replay` (36263) under the CPU grants above. Arm A and B use the same model, roster, packing settings and disk-backed lossless codec. Only B asks for verified bytes through the existing worker queue. Oversized entries skip the molecule pack but keep the normal checked synchronous cache read. Depth two stages at most 16 MiB per item. This includes a reserve for the consumed batch and writable CPU copy in the 64 MiB bound.

36269 passed 65 CPU tests in 20.62s (.71 GiB anon) including the full joint, host and panel suites, exceeding the initial fixture prediction. After moving the same payload checksum to construction of the immutable hit and guarding acquisition field replacements on truncated inputs, repeat focused tests including trainer settings. Minimum ~3 CPU-s and .5 GiB for import plus fixtures, estimate 7–14 CPU-s and 1 GiB RSS, 3G / 2 CPUs / 42s.

### 2026-12-11 · Verification

36272 passed all 31 focused tests (.64 GiB anon, 9.54s). The synthetic CPU BF16 control compared scored outputs, loss, every active gradient and RNG exactly after changing the bridge, target, templates and context. Mixed hit/miss batches used the original truncation seeds and order. Changed acquisition metadata on the original bag after truncation, changed censoring bytes, stale model state, a new precision, a mismatched store, payload replacement and file truncation were rejected. The CPU BF16 tests warn about an unfused RMSNorm with FP32 weights.

Activation requires the existing process-local frozen replay and async workers. The first epoch fills through the normal whole-slate scorer. A later hit still reads all fresh templates and judge features. The model revalidates the physical digest, model state, store and dtype on the consumer thread, then consumes exactly the entry selected by the worker. No changes to validation, GPU dispatch, optimizer or running attribution jobs.
