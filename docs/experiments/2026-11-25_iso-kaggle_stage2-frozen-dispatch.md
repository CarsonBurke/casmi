---
date: 2026-11-25
line: iso-kaggle
arm: stage2-frozen-dispatch
status: running
topics: training-recipe, speed, compute-infra
code: src/casmi/isoformer/train.py
result: unknown
---

## 2026-11-25: stage2-frozen-dispatch (iso-kaggle)

The [frozen Stage 2 profile](2026-11-25_iso-kaggle_stage2-phase-attribution.md) put warm updates at 216.94 ms with 2.92 ms of loader wait. The [top-GNN trace](2026-11-24_iso-unfreeze_dispatch-trace.md) measured most gaps after the next launch API began. The frozen path has different backward kernels and reaches a different memory footprint. Repeat 25604's exact cached donor plan, order, architecture and gauge weight for 24 updates. Measure the regular interval on updates 6–21. Trace updates 22–24 with the existing profiler to identify the kernels and operations behind forward and backward cost, and count kernel gaps separately from time occupied by this process. Compare initial score and batch order against the prior profile where reported.

Forecast 35–110 wall s, 40–145 CPU-s, 4.1–6.6 GiB RSS, 8.9–12.2 GiB peak VRAM and 20–65% whole-lease busy. The floor is six GPU-s from the measured updates, plus at least 18 CPU-s and 2.5 GiB for reading and collating 48 real batches and collecting three updates. Use two extra CPU slots beyond the loader, four CPUs total, 8 GiB host, 12.75 GiB VRAM, priority 2 and 150 s. Run after the Stage 3 permutation job reaches a terminal state. The Chrome trace stays in project scratch.

Job 25776 uses frozen snapshot `b3678bcc24ac`. Its dependency on 25753 was satisfied at that attempt's terminal state.

Postprocess the trace under CPU admission after 25776 succeeds. Reuse `scripts.iso_unfreeze.trace_read.summarize` and group same-name CUDA kernels by total elapsed time and dispatch count. The warm top-GNN parser previously used four lease seconds and .39 GiB peak anonymous. Forecast 2–12 wall s, 2–13 CPU-s, .35–.9 GiB peak RSS, zero device memory and 0% busy. The analytic floor is one JSON pass and an interval sort, approximately 1 CPU-s with .2 GiB of trace events. Use two CPUs, 2 GiB and a 35 s cap. [Trace reader](../../data/tmp/iso_kaggle_20261124/read-stage2-frozen-dispatch.py)

CPU 25792 waits on a successful trace. It requests zero VRAM and acquires its own CPU allocation after the GPU lease completes.
