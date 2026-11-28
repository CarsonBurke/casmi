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

### Joint compiled-path prediction

Keep B8, K16, learning rate and the signed sampler for the before/after
comparison. Move truth-deletion decisions outside the compiled objective
while retaining its dedicated generator. Reuse right and wrong candidate
fragment features only when their formula arrays are shared. Prediction:
fusing the dense objective and removing that duplicate fragment encoder
substantially reduces kernel launches. The isotope matching kernels and
geometry padding remain. Fixed-batch GPU work has the same live forward and
adjoint bound as the baseline, minus the duplicate fragment encoder. Expect
under 2 GPU-s for the 17 updates once compiled and up to 20 GPU-s for tuning,
with up to 0.6 CPU-h for compile and setup. Reserve 8.5 GiB host and 10 GiB GPU.

A judge baseline retry uses the shared static-mask reduction plus the
[profile-only patch](../../data/tmp/specworld_fast_20261127/judge-baseline-shape-hints.patch)
to allow dimension specialization when the compact wrong rows and the real batch
happen to have the same size. Workload and input tensors are unchanged.
The second retry has the same analytic work as 28210. Its measured 2.7 GiB
host peak and 1.7 GiB device before the initial backward support a 4 GiB
host cap and a 4 GiB device reservation for the full profile.

Joint compile 28225 failed before its first update. Triton gave the WL
membership binary search incompatible loop-carried tile shapes. Replace
per-rival search by a Boolean occupancy table indexed by the same exact
lexicographically compressed WL tuple IDs. Retry with ATen-only GEMM
selection to isolate compile and fusion from Triton GEMM autotune. Same live
work and reservations, under 2 GPU-s for updates plus compile probes.

To choose a geometry layout, count live and padded candidate–fragment slots
in 32 signed windows through the existing batch-size and exact fragment
limits. Offset differences recover the exact 0–3 cut lengths without
reading fragment records. Compare current padding, a capped active
candidate prefix, and independent per-candidate fragment widths rounded to
64. This audit needs one signed manifest open and about 4,096 candidate
slate lookups, roughly 0.01 CPU-h, zero GPU-s, and a 4 GiB host cap.

### Baseline corrections and signed shape audit

Judge 28236 completed 25 B4/K16 steps with frozen physics v3 after the two
compile-only repairs. It measured 120.21 ms median pipeline wall, 12.60 ms
median judge update stream span, and 76.26 ms per update of active CUDA
kernels across the three-step window, including frozen physics. The trace
added zero Dynamo graphs. The result applies to the v1 catalogue component
path before the merged judge-v2 trainer.

Audit 28242 found 169,998 signed owners eligible for the joint sampled rank
objective before its optional validation split. Its first 4,096 owner
visits produced 1,224 updates, for 3.35 actual owners/update at a nominal
B8. The 65,099 valid candidate slots out of 65,536 mean candidate-prefix
compaction alone would save at most 1.4% of fragment slots. Existing
padding used 48.62M fragment slots for 33.88M live. Independent per-candidate
64-aligned lanes would use 36.05M. Fragment–atom cells were 1.708B padded
against .872B live within molecule extents. At the measured 3.35 owners/update,
an all-V4 epoch needs wall below 10.02 ms/update even with zero startup.

The signed joint parity check uses the first emitted batch with at least two
owners, BF16 on both paths, dropout off, and one shared draw from the signed
truth-deletion generator. Compare all reported loss components and parameter
gradients with shared versus independently computed wrong fragments. Predict
loss agreement within rtol .01 plus atol .002 and elementwise gradient
agreement within rtol .025 plus atol .005. Analytic work is two forward and
backward passes on the fixed batch. Expect under 1 GPU-s for the passes and
compile-probe work, up to 0.4 CPU-h for the cold compile, and 6 GiB host and
6 GiB device reservation based on the compile retry's observed envelope.

Job 28240 compiled and ran its first signed update after 353.86 s, then
continued compiling the next shape without reaching warm steps. Stop the
varying-shape run and its dependent parity check. The next diagnostic repeats
the same real B1/K16 signed shape to reuse its compiled code and measure
steady execution. This removes selection/collation variance from the result.
Its 16 candidate-slot workload, widths and model match the first update of
28240. Expect under 2 GPU-s for the updates, with cold startup remaining
possible on a cache miss. Reserve 5.5 GiB host and 5 GiB device, based on
28240's approximately 4 GiB anon peak and baseline reserve.

Fixed signed B1/K16 shape job 28254 completed 17 updates with no new Dynamo
graph in its warm trace. Across the five warm timings it measured 33.22 ms
wall and 30.25 ms CUDA span, while the three-step trace isolated 7.35 ms
active kernels and about 197 CUDA launches per update. Encoder work was
21.14 padded vs 16.40 live GFLOP per update. Ion-head matmuls were 1.024
padded vs .976 live GFLOP. Other physics and judge work are outside those
FLOP estimates. Cold/setup still took 64.1 s for the profile. It reserved
.56 GiB in PyTorch, with a 1.2 GiB process VRAM peak and 3.4 GiB host anon.
The shared-card lease recorded 3.76% process GPU busy. This single repeated
shape cannot be extrapolated to the V4 epoch or used for a matched speedup
ratio against the varying-shape baseline.

The fixed signed shape runs successfully, so queue parity independently of
the cancelled varying-shape job using the previously registered protocol.

The fixed-shape result has substantial device headroom. Test the original
model and K16 slate at nominal B16 with a 262,144 fragment-cell cap
(previously B8 and 65,536). The profile scales the 4e-4 LR by sqrt(16/8)
to 5.657e-4 and keeps the signed sampler. This is a recipe change for the
diagnostic only. Expect potential loader splits, so measure actual B and
owners/s. Predict under 6 GPU-s for 17 warm/trace updates following
compilation and up to 0.6 CPU-h for setup/compile. Reserve 6.5 GiB host and
12 GiB device for the larger activations. The analytic GPU work is the
same live per-owner objective, with only the batch size and padding changed.

The production joint entry point retains its eager execution by default.
Compiled comparisons explicitly pass `--compile` (parity mode always compiles)
because 28240 did not establish a stable multi-shape fit. Both paths report the
actual execution mode and owner throughput. No batch-size or LR default changed.

### Physics fit reporting

Physics v3 now samples CUDA at its existing update log points and reports
lease throughput with the shared collector. The V4 owner's trainer is
still under development, so the equivalent V4 change was prepared
[against 021e339d](../../data/tmp/specworld_fast_20261127/physics-v4-throughput.patch)
and passed 19 focused CPU tests in 28264. These reporting edits preserve
model, batch size, optimizer and schedule. Check v3's standard profile
receipt with the same exact 25-update signed path as 28195. Its analytic
work is unchanged. The 28195 cap was 6 GiB host and device, and the
warm-cache retry needs under 5 GPU-s plus graph setup.
