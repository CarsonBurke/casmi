---
date: 2026-11-27
line: specworld
arm: fast-v1
status: running
result: unknown
---

## 2026-11-27 · SpecWorld training throughput

The target is at least 240,400 signed V4 owner visits per 720 s (334 owners/s) and
70% GPU busy for each trainer, measured independently from fixed-batch loss parity.
No held-panel or quality reads. Existing references are the
[joint fit](2026-11-27_specworld_e2e-v1.md),
[physics v3](2026-11-27_specworld_physics-v3.md),
[judge component](2026-11-27_specworld_judge-v1.md),
[whole-structure generator](2026-11-27_specworld_gen-v1.md),
[Stage 1](2026-11-27_specworld_core-v1.md), and
[substructure](2026-11-27_specworld_substructure-v1.md) records.
Job 28170 was a physics-v4 profile. Joint baseline 28063 used an earlier objective.

### Predictions and protocol

Profile signed baseline trainers at their existing recipe with torch.profiler,
after their warm steps. Profile the real optimizer path with three consecutive
updates and record shape and operator evidence. Compare future warm samples
at matched workload and distinguish lease utilization from steady-step timing.
Count real owners rather than padded slots. If signed eligibility or calibration
excludes V4 owners, distinguish actual roster coverage from the 240,400-visits
throughput target. Keep batch size and model parameters fixed for FP32/current
dtype versus BF16 loss and gradient comparisons. Disable stochastic layers for
numeric comparison and bind the same sampled decisions for stochastic terms.

Predict the joint and physics baseline hotspot is the fragment-by-scan work and
per-batch geometry collation. Predict CPU collation dominates idle time for
Stage 1 and substructure. The generator already uses atom/peak buckets and its
prior B32 profile projects 1,683 owners/s without startup, so preserving its
existing path is the starting control. For each update the analytic GPU work
minimum is live-domain forward plus its two adjoints, one optimizer update, and
the recipe's EMA where enabled. Previous joint profile put live forward
encoder plus physics at roughly 77 GFLOPs/batch. At 419 BF16 TFLOP/s nominal,
460 GFLOPs of forward/adjoint work would take at least 1.1 ms per B8 step even
before bandwidth, reductions, and optimizer state. The target B8 budget is
23.96 ms end to end. Each baseline needs model and signed row-map startup
plus 5–12 warm updates and three instrumented updates. Budget roughly
0.02–0.20 CPU-h and 2–5 GPU-active seconds each, with compile and mmap startup
varying independently of CUDA work. Budget 5.5/6/5/5/4/3.5 GiB peak host caps
and 10/6/5/5/3/3 GiB VRAM reservations for joint/physics/judge/generator/Stage
1/substructure respectively. Use prior profile peaks to revise caps if needed.

### Baseline profiles

The six profiles use the then-merged trainers at `b3595f8d`. Baseline rows
share the card with other admitted jobs. The CUDA column measures the union
of kernel intervals in three profiled updates. Stream spans include gaps
between launches and do not measure busy time.

| Trainer | mlq | CUDA kernel ms/update | Observations |
|---|---:|---:|---|
| Joint B8/K16 | 28194 | 37.64 | 127.31 ms median warm stream span, 0.25 ms mean loader wait, 2.65 GiB reserved. Roughly 5,800 launches and 16 stream synchronizations per traced update. |
| Physics v3 B8/K4 | 28195 | 80.18 | 63.63 ms median wall across 20 separate timing samples, 51.20 ms stream span. Encoder 77.71 padded vs 26.66 live GFLOP. Two Dynamo graphs. |
| Judge B4/K16 | 28196 | — | Fullgraph compilation rejects Python branching on the active wrong-spectrum mask. Retry 28210 uses the same reductions with static masks. |
| Generator B32 | 28197 | 15.88 | Warm trace added zero Dynamo graphs. |
| Stage 1 v1 B12 | 28198 | 16.98 | Warm trace added zero Dynamo graphs. |
| Substructure v1 B64 | 28199 | 13.23 | Warm trace added zero Dynamo graphs. |

The alternating-shape CUDA graph parity fixture needs two small linear forward
and backward compilations and ten updates on each path. Live device work
is under 1 GPU-s with warm cache and under 10 GPU-s including autotuning.
Use 3 GiB host and 2 GiB device caps. The first run (28211) reached the
pytest CUDA guard before initializing the device. The retry uses the
repository's GPU test marker.

Judge retry 28210 passed the data-dependent loss branch, then stopped on the
old component backend's strict dynamic annotation when all four wrong bags
were live. The judge baseline remains incomplete. The obsolete annotation
can be weakened at the judge entry point without changing its tensors.
The initial traces may include compiled CUDA annotations in the kernel union
for compiled trainers. Use stream and wall timings for those baseline rows
until a corrected trace is available.

The alternating-bucket BF16 test passed on 5090 (28215). It compared ten
updates, including three replays per bucket, to eager with the same
learning-rate sequence and fused optimizer. The SpecWorld CPU suite passed
119 tests (28216). No production trainer uses a captured step yet.
