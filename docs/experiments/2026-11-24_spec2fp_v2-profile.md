---
date: 2026-11-24
line: spec2fp
arm: v2-profile
status: completed
topics: inverse, training-recipe, speed
code: scripts/spec2fp/train.py
result: Fifty v2 updates in 1.287 CUDA-s (25.75 ms per update), 4.5 GiB process VRAM and 11% whole-profile GPU busy.
---

## 2026-11-24: v2-profile (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Fifty real shared-objective steps

The [first fit profile](2026-11-24_spec2fp_cuda-profile.md) measured 6.84 ms per update at 256×96 peaks and width 256/depth four. Use [the fixed v2 objective and architecture](2026-11-24_spec2fp_v2-shared-reader.md), 128 bags with 96 peak slots, including 64 same-formula lists of at most 16 candidates, after three warm compile steps. Measure 50 optimizer updates with CUDA events and separately record cold start and whole-attempt activity. Estimate 1.17 TFLOP required for six 512-wide transformer layers per replay before attention, shared singleton, bit and contrast operations. Predict 0.8–2.3 replay GPU-s, 3.8–5.0 GiB allocated device state with a 1.4 GiB resident input and about 0.6 GiB model, gradient and optimizer floor, and 1.6–3.1 GiB host anon. Declare 4 GiB host and 6.5 GiB VRAM at priority 2 with three CPUs and a 245 s cold compile and replay attempt. Full fit uses the measured peak plus 25% and actual warm replay time.

## 2026-11-24 · Measured profile

GPU job 25145 completed 50 training replays in 1.28745 CUDA-event seconds, with 1.28750 s host wall over that window. Input staging was .69 s and cold compile/priming 26.83 s. The job used 3.46 GiB allocated tensors, 3.81 GiB caching allocator peak and 4.5 GiB process VRAM, with 1.71 GiB peak anon. The 34 s cold lease was 11% GPU-busy by the attempt sampler. The host logger measured 3.8% across its coarser 30 s sample. The optimizer count confirmed 53 total updates including the three priming calls. The full fit reuses the exact compiled graph and measured memory bounds.

The host trace recorded 357 W board power and 85.9% whole-device activity over the concurrent 30 s sample. Its power and device activity include other workloads.
