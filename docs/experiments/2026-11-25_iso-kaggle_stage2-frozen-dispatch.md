---
date: 2026-11-25
line: iso-kaggle
arm: stage2-frozen-dispatch
status: completed
topics: training-recipe, speed, compute-infra
code: src/casmi/isoformer/train.py
result: "Frozen Stage 2 trace: 83.7% own-kernel occupancy in three warm updates, 1.83 ms before enqueue. Whole-lease gpulog busy 8.8%; previous profile's initial scores and batch order matched."
---

## 2026-11-25: stage2-frozen-dispatch (iso-kaggle)

The [frozen Stage 2 profile](2026-11-25_iso-kaggle_stage2-phase-attribution.md) put warm updates at 216.94 ms with 2.92 ms of loader wait. The [top-GNN trace](2026-11-24_iso-unfreeze_dispatch-trace.md) measured most gaps after the next launch API began. The frozen path has different backward kernels and reaches a different memory footprint. Repeat 25604's exact cached donor plan, order, architecture and gauge weight for 24 updates. Measure the regular interval on updates 6–21. Trace updates 22–24 with the existing profiler to identify the kernels and operations behind forward and backward cost, and count kernel gaps separately from time occupied by this process. Compare initial score and batch order against the prior profile where reported.

Forecast 35–110 wall s, 40–145 CPU-s, 4.1–6.6 GiB RSS, 8.9–12.2 GiB peak VRAM and 20–65% whole-lease busy. The floor is six GPU-s from the measured updates, plus at least 18 CPU-s and 2.5 GiB for reading and collating 48 real batches and collecting three updates. Use two extra CPU slots beyond the loader, four CPUs total, 8 GiB host, 12.75 GiB VRAM, priority 2 and 150 s. Run after the Stage 3 permutation job reaches a terminal state. The Chrome trace stays in project scratch.

Job 25776 uses frozen snapshot `b3678bcc24ac`. Its dependency on 25753 was satisfied at that attempt's terminal state.

Postprocess the trace under CPU admission after 25776 succeeds. Reuse `scripts.iso_unfreeze.trace_read.summarize` and group same-name CUDA kernels by total elapsed time and dispatch count. The warm top-GNN parser previously used four lease seconds and .39 GiB peak anonymous. Forecast 2–12 wall s, 2–13 CPU-s, .35–.9 GiB peak RSS, zero device memory and 0% busy. The analytic floor is one JSON pass and an interval sort, approximately 1 CPU-s with .2 GiB of trace events. Use two CPUs, 2 GiB and a 35 s cap. [Trace reader](../../data/tmp/iso_kaggle_20261124/read-stage2-frozen-dispatch.py)

CPU 25792 waits on a successful trace. It requests zero VRAM and acquires its own CPU allocation after the GPU lease completes.

While the frozen trace waits on admission, run the same kernel ranking on archived top-GNN trace 25372. Its 147,432,247 bytes are already present. Preserve the distinction between elapsed device intervals and kernel durations summed by name across overlapping streams. Forecast 3–10 wall s, 3–9 CPU-s, .4–1.05 GiB RSS, zero VRAM and 0% GPU busy. One JSON parse and interval sort need at least 2 CPU-s and .25 GiB. Use two CPUs, 2 GiB and 30 s. This is a diagnostic of the existing top-GNN training path.

CPU 25796 parsed and ranked the existing trace in 2.03 wall s, 1.96 CPU-s and .38 GiB peak RSS. Zero VRAM, GPU busy and MemoryHigh. Its largest individual groups by summed CUDA duration were radix sort (35.64 ms, 1,211 launches), general tensor copies (33.80 ms, 2,244), concatenation copies (29.14 ms, 90) and `_pool_backward` (27.64 ms, 12). The four groups total 126.22 ms versus 675 ms occupied by CUDA kernels over the full trace. Training job 25322 accumulated 2,930,801 `MemoryHigh` events and 39.2 s of full memory pressure over 1,629 s, so the reclaim count alone cannot explain its idle share. [Kernel ranking](../../data/tmp/iso_kaggle_20261124/stage2-top-gnn-kernel-ranking.json)

Kineto records an `External id` on launch and CPU operation events. Join those IDs and rank the owning CPU operations by summed device duration. Break out the owners of the largest named sort, copy, concatenation and pooling kernels. Forecast 2.5–9 wall s, 2–9 CPU-s, .38–.9 GiB peak RSS, zero device memory and 0% busy. The earlier trace pass sets a floor of about 1.9 CPU-s and .35 GiB. Use two CPUs, 2 GiB and 30 s. This expands the archived trace read without a new GPU lease.

CPU 25802 completed in 2.03 wall s, 1.93 CPU-s and .51 GiB peak RSS, with zero VRAM, GPU busy and MemoryHigh. Grouped by CPU operation, device duration put `aten::copy_` first (77.86 ms, 7,661 launches), then `aten::mm` (56.38 ms), `aten::addmm` (47.63 ms), `aten::sort` (42.58 ms), and `aten::cat` (37.33 ms). `aten::sort` owned 35.29 of 35.64 ms of the largest radix-sort kernel, and `casmi::fragment_pool_backward` owned all 27.64 ms from `_pool_backward`. These totals identify operations to investigate on the frozen trainer. They include tape movement, casts and tensor concatenation and can double-count time across overlapping streams. [Operator attribution](../../data/tmp/iso_kaggle_20261124/stage2-top-gnn-op-ranking.json)

## 2026-11-25 · Frozen result

GPU 25776 matched the 25604 initial score and ordered-batch hashes. Sixteen uninstrumented warm updates took 441.86 ms/update under different co-tenants, with .66 ms/update waiting for prefetch. Stream intervals per microbatch were 70.26 ms frozen backbone, 7.14 ms PeakBag, 58.90 ms axial forward and 81.49 ms loss and backward. The optimizer averaged 6.11 ms/update. The three traced updates occupied 83.70% of the 1,454.03 ms kernel envelope. The gaps split into 1.83 ms before the next launch call and 235.16 ms after it began. Largest operations by summed duration were multiplication (118.18 ms), copies (116.36 ms), matrix multiplication (95.49 ms) and fused FlexAttention backward (72.78 ms). This trace identifies an already occupied GPU window. It gives no evidence for a 3× gain from host launch changes.

The attempt used 47.40 wall s, 54.65 CPU-s, 4.85 GiB peak RSS and 10.1 GiB peak process VRAM. It saw 23,284 MemoryHigh events and 1.3 s of memory-full pressure. Whole-lease gpulog busy was 8.8% over 50 sampled seconds versus 10.7% from the wrapper. CPU reader 25792 used 1.01 wall s, 1.04 CPU-s and .31 GiB peak RSS, with zero GPU, VRAM or MemoryHigh. [Profile log](../../.snap/logs/stage2-frozen-dispatch.log) · [Trace read](../../data/tmp/iso_kaggle_20261124/stage2-frozen-dispatch-read.json)
