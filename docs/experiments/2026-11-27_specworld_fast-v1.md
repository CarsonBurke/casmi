---
date: 2026-11-27
line: specworld
arm: fast-v1
status: completed
result: "Exact joint formula grouping matched signed B16 BF16 loss (absolute delta 1.43e-6), cut matcher lanes 42.0%, and reduced the profiled isotope kernel 23.07 to 10.62 ms/update. Exact-width planning cut padded fragment cells 16.5%; the six-trainer epoch/utilization target remains unmet."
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

### Joint capacity and parity limits

The nominal B16 profile (28262) split to actual B2 in the selected signed
shape. It measured 47.15 ms warm wall, 25.75 ms CUDA span, 18.97 ms active
kernels, and 10.37% lease GPU busy. The .92 GiB allocator reserve and 1.6 GiB
process VRAM peak show that this case was constrained by the shape planner,
rather than by the card's capacity. Encoder work was 42.28 padded versus
32.54 live GFLOP. The ion head was 2.34 padded versus 1.89 live GFLOP.
Neither fixed shape reached 334 owners/s even using only kernel time.

Signed compiled parity 28258 expired after 480 s with 4.8 GiB peak host
anon and 3.2 GiB process VRAM. Run signed BF16 parity for the production eager
path against independently computed right/wrong fragments. Parity uses the
CLI's explicit `--compile` selector, so eager parity does not imply evidence
for Inductor. Two passes on the fixed batch should use under 1 GPU-s,
about .01 CPU-h, with 4 GiB host and 5 GiB device reservations.

### Shared CUDA replay in the resident substructure trainer

The concurrent substructure-v2/v3 trainer already has a signed resident
bank and static B192 visit plan. Replace its local capture with the shared
BucketStep without changing the bank, batch size, LR or loss. Two warm
updates precede capture and replay of the third update on its original
visit row. Predict signed 48-update steady timing similar to the prior
resident profile, under 3 GPU-s for updates and up to .15 CPU-h to compile.
Reserve 4 GiB host and 5 GiB device from the resident profile and full-fit
receipts. This profile reruns neither calibration nor a quality read.

The judge, generator, Stage 1, and v1 substructure instrumentation changes
add timing and owner counts to their existing profiles and fit reports.
Their after-profiles use the original recipes and work counts. No optimizer
or data change is predicted. Budget under 5 GPU-s each plus compile,
and 4/4/4/3.5 GiB host and 4/4/3/3 GiB device respectively based on the
baseline peaks. Run the SpecWorld GPU unit checks under a 3.5 GiB host
cap and 3 GiB device reservation. The alternating-bucket fixture plus
isotope reference tests need under 15 GPU-s including compile probes.

Predicted resident fixed-batch parity uses B192 signed visits, both losses
evaluated at the same weights with dropout disabled and native BF16. The
analytic work is two forward passes, under 1 GPU-s plus compile probes
and .15 CPU-h. Declare 4 GiB host and 4 GiB device. Loss tolerance is
rtol .01 plus atol .002.

### Fixed loss and telemetry measurements

Signed joint eager parity (28266) matched on 8 owners. Total loss was
5.22538662 with independent fragments and 5.22538471 with shared fragments.
The maximum absolute gradient delta was .00079346. This verifies eager
BF16 only.

The instrumentation profiles produced the expected receipt and log fields
for physics (28265), v2 catalogue judge (28269), generator (28270),
Stage 1 (28271) and v1 substructure (28272). Their measured common scope
was a short signed profile, with compilation, startup and shared-card
contention. Wall and CUDA below are warm step observations, and the GPU
busy column includes startup over the short lease.

| Trainer | Actual B | Warm wall ms | CUDA span ms | Lease GPU busy | Peak CUDA reserve GiB |
|---|---:|---:|---:|---:|---:|
| Physics v3 | 8 | 53.05 | 44.34 | 0.42% | 3.87 |
| Judge v2 catalogue | 4 | 155.44 | 154.74 incl frozen physics | 3.65% | 3.97 |
| Generator | 32 | 28.49 | 19.71 | 0.00% sampled | .42 |
| Stage 1 | 12 | 17.97 | 11.77 | 1.33% | .67 |
| Substructure v1 | 64 | 19.31 | 12.96 | 0.35% | .74 |

The resident v2/v3 substructure now uses the shared BucketStep. Job 28267
ran 9,216 visits and 45 timed B192 replays. The full synchronized replay
interval was .8340 s wall and .8317 s CUDA span, averaging 18.53 and
18.48 ms/update. Cold startup was 96.52 s on the shared card and lease
GPU busy was 10.56%, with 2.74 GiB reserved. This checks replay throughput
on signed rows without a full-fit measurement. The previously merged
four-epoch v2 fit took 174.7 s at 36.9% job GPU busy (28222).

When reducing the rate from asynchronously queued steps, use wall between
completed-update observations divided by the number of updates, rather
than attributing all pending device work to the last update. The replay
interval exposed the latter measurement error (138 ms for a sampled final
synchronization). Fix the shared meter and keep CUDA spans separate. The
warm wall column above is the earlier sampled read and can include backlog.

The signed fit rosters were 169,998 joint before validation, 236,660
generator, and 79,054 for the isolated matched-control judge. A literal
240,400-owner pass for these exact recipes would require changing which
owners are eligible. Existing fits keep their signed policy.

Resident signed B192 parity passed (28281) with maximum absolute loss
delta 4.77e-7. The reference and compiled posterior BCE were .64229536
and .64229584. All profiles stayed on fit roles with H2 sealed.

The final reporter denotes whether its visits count owners or queries.
Only plans with one registered query per owner use native judge query
visits as owner visits. Warm wall uses inter-completion measurements and
can include in-loop fit bookkeeping. CUDA spans and allocator reserve
remain separate from sampled process utilization and mlq process VRAM.

Repeat the same signed 48-step resident profile with the corrected
inter-completion meter. It has the same input/state work as 28267 with a
warm compiler cache, under 3 GPU-s and .05 CPU-h expected. Use the same
4 GiB host and 5 GiB device caps. Repeat the SpecWorld GPU fixtures after
the final reporting changes with the same resource budget as 28273.

Final resident profile 28287 confirmed the corrected report on a warmed
compiler cache. It measured 16.81 ms per B192 replay on both completed-wall
and CUDA timelines, 2.74 GiB allocator reserve, and 6.07% sampled process
busy over a 4.34 s fit-process window. The short utilization sample does
not establish the full-fit gate. Final SpecWorld checks passed 134 CPU
tests (28286) and three GPU tests (28288).

The measurement series is complete. The six-trainer throughput target
remains open. Joint and physics need materially less candidate–fragment
work per signed visit, and judge needs a faster frozen-physics path.
Dense Inductor joint compilation is opt-in because its signed fixed-batch
compile parity timed out and the variable-shape warm profile did not
complete. Production joint keeps eager BF16 with verified fragment reuse.
Some unchanged fit rosters cannot produce 240,400 distinct measured
owners. The target flag remains false for such fits even with repeats.

[Profile and parity artifacts](../../data/tmp/specworld_fast_20261127/) ·
[Joint shape audit](../../data/tmp/specworld_fast_20261127/joint-slate-cost.py) ·
[Resident parity command](../../data/tmp/specworld_fast_20261127/substructure-resident-parity.py)

### Exact fragment-width scheduler follow-up

The nominal B16 diagnostic selected only two owners despite a 1.6 GiB
process VRAM peak. Compare the original planner with greedy prefix packing
after sorting by each slate's exact padded fragment width. The candidate
slate, owner roster, atom arrays and loss stay fixed. Changing minibatches
can change fallback null donors and radius-dropout draws, so the scheduler
is opt-in and its use is logged as a recipe change. Predict fewer updates
and fewer padded fragment cells at the same cap. Count 32 B16 windows
from signed offsets without loading fragment records: about .01 CPU-h,
zero GPU-s, and a 3 GiB host cap.

CPU audit 28292 compared the same 8,192 signed owners at B16/K16 and a
262,144-cell cap. The exact planner used 577 updates versus 717, with
93.54M padded fragment cells versus 112.03M. Mean effective B rose from
11.43 to 14.20. A matched batch-recipe comparison would scale 4e-4 by
sqrt(14.20/11.43) to 4.46e-4. The diagnostics below use that rate.
[Audit source](../../data/tmp/specworld_fast_20261127/tight-joint-audit.py)

Profile 17 updates on the first exact planned slate shape, with eager
and Inductor BF16 as separately declared modes. Expect at most 8 GPU-s
of updates per arm plus compile probes. The analytic GPU lower bound
moves with the actual signed owners and live fragment/scan count.
Reserve 6 GiB host and 12 GiB process VRAM, allowing for the larger B.
Inductor can use up to .6 CPU-h for the new specialization. The experiment
does not assume that one warmed shape represents a full epoch.

The eager exact B16 profile (28295) held all 16 signed owners and took
120.77 ms warm wall, 118.19 ms CUDA stream span and 88.72 ms active
kernels per update. The isotope-matcher family dominates the active
trace. Before proposing a duplicate-geometry redesign, count candidate
fragment occurrences and neutral-formula table capacities for the same
8,192 owners, using signed offsets and weighting each distinct drawing
by its slate occurrences. Predict a meaningful reduction in repeated
mass searches after summing probabilities for fragments with the same
formula. The audit uses .01 CPU-h, zero GPU-s and a 3 GiB host cap.

Ion geometry audit 28298 counted 69.29M fragment occurrences and 31.12M
neutral formula slots over 130,304 candidate visits. The formula count
is 44.92% of the fragment count and includes any unused formula slots.
That bounds the mass-search work after grouping in the same molecules.
Normalize fragment probabilities at the original resolution, then sum
them by formula and variant for peak probability and density. Preserve
fragment-level missing mass and atom credit by multiplying each
fragment's own probability by the match or credit factor of its formula
item. This is an arithmetic opportunity, with no measured speedup yet.
[Ion audit source](../../data/tmp/specworld_fast_20261127/joint-ion-geometry-audit.py)

The matched B16 Inductor profile (28296) finished on the same first planned
batch. Median warm wall fell from 120.77 to 54.42 ms, and the active kernel
union fell from 88.72 to 54.64 ms/update. The trace added zero Dynamo graphs.
`cudaLaunchKernel` fell from 15,645 to 657 calls over three updates, with
another 393 `cudaLaunchKernelExC` calls in the compiled trace. The warmed
path implies 294 owners/s on that shape. It misses the 334 owners/s target
before setup or varying-shape costs. Cold fit-process wall was 450.60 s,
including 17 updates, and sampled process GPU busy was 11.28%. PyTorch
reserve was 3.52 GiB and mlq measured 4.2 GiB process VRAM. Both arms
performed 338.23 padded versus 205.91 live encoder GFLOP per update.
The profile supports fast warm fixed shapes and continued compiler work.
It does not establish compiled loss parity or a full-epoch fit.

After rebasing onto `70065ae6`, 137 SpecWorld CPU tests (28305), three
SpecWorld GPU tests (28308), and the record check passed.
[Matched B16 profiles and traces](../../data/tmp/specworld_fast_20261127/)

### Exact formula-item matching follow-up

After the original fragment softmax, sum positive fragment probabilities by
neutral formula and variant. Match the summed probability once per formula
item. Reuse its fixed isotope match and detached credit factors at the
original fragment slots, with each fragment's own probability and atom
membership. Calibration density and its gradients add linearly over the same
geometry. Both matcher calls reuse the same peak index. The emitter still
computes dense fragment logits, validity and softmax.

Predict agreement for peak probability, fragment matches, density, atom
credit and the fixed-batch objective and gradients, up to FP32 summation
order. The offset audit predicts at most 44.92% of the old live neutral item
rows before accounting for batch width padding. Actual speed depends on the
compact width and scatter/gather overhead. Compare eager tight B16/K16 on one
signed shape in A-B-B-A order under one gaugeable shared-card lease.
Each arm performs 17 updates. Estimate under 9 GPU-s across four arms,
.03 CPU-h, 6 GiB host and 12 GiB process VRAM. Signed eager parity requires
two passes with dropout off and common truth deletion, under 1 GPU-s,
.01 CPU-h, 4 GiB host and 5 GiB VRAM. Use the same resource bounds as 28308
for the CUDA fixture suite, allowing under 20 GPU-s including the new grouped
matcher compile probes.

The signed B8 eager parity check (28311) matched dense independent
fragment physics at total loss 5.22538614 vs 5.22540092, with maximum
parameter-gradient absolute delta .00091553. The CUDA fixture also passed
under fullgraph compilation (28312), including calibrated-density
gradients, fragment-level matches, detached credit, unused groups, and
zero-probability member variants. Full joint compiled loss parity is
outside this read.

The initial B16 A-B-B-A eager profile (28314) used 13.69M padded matcher
item slots with grouping versus 23.59M dense (42.0% fewer). Warm wall
was 156.24 and 109.54 ms for the two dense arms and 116.79 and 104.58 ms
for the grouped arms. Active kernels were 119.50 and 90.57 ms dense and
86.04 and 94.84 ms grouped. The isolated matcher shrank, but neighboring
GPU work varied enough to limit a whole-step speedup claim. No arm
established a V4-epoch throughput pass.

The final loader copies formula representatives from the existing graph
record's unique-ID compaction, instead of scanning the padded fragment
axis during collation. Recheck signed B16 eager loss and gradients with
the exact same prepared shape as the profile. Two passes need under
2 GPU-s and .02 CPU-h, with a 5 GiB host cap and 8 GiB device reservation.
Re-run the focused CUDA suite at the same limits as 28312.

Final signed B16 parity (28318) matched loss 5.39987373 dense versus
5.39987516 grouped (absolute delta 1.43e-6), with maximum parameter
gradient absolute delta .00048828. In the B16 paired traces, the reported
`_sparse_match` kernel time averaged 23.07 ms/update dense and 10.62 ms
grouped across the two three-update windows, a 2.17x kernel speedup.
This isolates one kernel family on a shared card. The eager whole-step
windows remain above the target. The final SpecWorld checks passed
155 CPU tests (28320) and four GPU tests (28319).

[Signed parity and formula matching profiles](../../data/tmp/specworld_fast_20261127/)

### Physics v4 merge verification

Keep the v4 model, partition, and update recipe. Port the shared fit counters,
including visits completed on the current lease when resuming. Expect the
focused CPU and CUDA suite to pass against v4. CUDA verification requires
fixture forwards, backwards, and the grouped matcher compile probe, under
20 GPU-s and .03 CPU-h, with a 3.5 GiB host cap and 3 GiB VRAM reservation.

On main base `2656c085`, 162 SpecWorld CPU tests (28347) and four CUDA
fixtures (28348) passed. Peak host anon was .99 and 1.7 GiB respectively.
The physics v4 fit and profile reports now use the shared counters. Physics
v4 retains its existing matcher. The grouped matcher and B16 planner results
above were measured on the signed joint path.
