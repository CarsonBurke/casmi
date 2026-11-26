---
date: 2026-11-26
line: codex-perf
arm: e2e-step
status: completed
result: "Interleaved v7 replay 409.82 to 271.12 ms per resident step, with identical-state step-0/5 parity passing and independent rollout parity and the 200 ms target unmet. Unchanged A/A also exceeds the rollout tolerances."
topics: speed, training-recipe, eval-protocol, architecture
code: src/casmi/isoformer/train_s3.py
scratch: data/tmp/codex_e2e_perf_20261126
---

## 2026-11-26

The lead's 26691 profile records 496.47 ms per joint S2/S3
step with phase synchronization. Trace one real batch after
its original 20 updates with CPU stacks, shapes and CUDA
correlation. Attribute device work to backward nodes and
their corresponding forward sites. Distinguish the profiler's
phase fences from synchronizations inside the trainer.

Use the sealed E2E v7 initializer, optimizer and collated
microbatches to replay the same six updates in interleaved
baseline and candidate windows. Compare loss, named gradients
and parameters at step 0 and step 5, with common RNG states,
full auxiliary losses, the same schedule and unchanged inputs.
Report medians with syncs outside timed sections, profile kernel
and runtime counts separately, and capture GPU power and peaks.
Predict that contention-free gathers and correcting the slow
attention backward recover the largest CUDA times. CPU-staged
integer geometry and batched elementwise update states should
remove launches and host fences. The speed target is 200 ms,
with finite values, unchanged ranks on the parity sample and
a separate qualification of any numerically approximate change.

The attribution run reuses 26691's work, adds one correlated
trace and avoids additional dataset generation. The analytic
minimum is one on-device S2/S3 replay for attribution plus
warmup draws needed by the traced shape (several useful GPU-s).
Predict 10–25 GPU-s, 0.028–0.05 CPU-h and 5.2–6.0 GiB peak
anonymous memory. Use 7.5G host, 20.5 GiB device, four CPU slots
and a six-minute limit. Peak reserve derives from the lead's
16.1 GiB measured process peak with margin. For matched timing,
minimum cost is two six-update trajectories plus untimed
compiles, predicted 10–40 GPU-s and 0.03–0.08 CPU-h with the
same working set from sequential staging of the two arms.

### Parity criteria before the matched replay

Require loss maximum absolute difference at most 1e-4, total
gradient relative L2 at most 1e-3, total post-update parameter
relative L2 at most 1e-5, score maximum absolute difference
at most 5e-4, and zero top-1 changes in both signed S2/S3
batches at steps 0 and 5. Record exact equality and the number
of changed orderings as well as the largest absolute and relative
named-tensor differences. Sample whole-device power and assign
samples by the timestamped windows in the interleaved replay.
The window uses resident batch tensors and includes training
forward, the production objectives, backward and the update.
Full-panel eval and epoch throughput are separate measurements.

CPU input 26713 preserved the first eight signed draws in their
production order. Two carry live topology. It used 7.55 CPU-s
and 1.63 GiB anonymous peak to write the 220 MiB measured cohort.
The first attempt 26710 exited before collation because the fresh
worktree lacked the shared data link. The replay resolves those
store paths explicitly.

### Frozen Omni readout compaction arm

The same eight pairs contain 45–88% padded native instance
peaks in S2 and 31–93% in S3. Derive peak prefixes from the
collation's physical instance roster and join sealed edge
totals in the same order. Let the inference-only Omni R_cell
read the exact live prefixes and retain the full output
shape. Test it as a separate cumulative arm on the same
replay and parity thresholds. The V4 backbone has no R_list
head, so removing discarded list inputs cannot account for a
speedup in this experiment. The compact arm removes 64–71%
of E/P positions from the readout projection and pooling
work. Remaining row and distinct-peak geometry stays
shared. Predict a positive time delta from the first
candidate, with at most small BF16 reduction-order changes.
Use the same bounded replay envelope and data artifact.

### Correlated baseline and the remaining Stream A gathers

Job 26700 repeated the phase anchor at 474.74 ms median and
collected an unsynchronized profiler step with full source
correlation. At baseline 949651c9, the 40 indexing-backward
kernels took 75.054 ms, with 43.946 ms from the five
normalizer reads per S2/S3 in `intensity.py:209–219`,
11.736 ms from the retained per-peak channels at `:345–347`,
and 8.623 ms from `:134`. Stream A adds another 9.932 ms
from the matched log-mass and edge-count grid reads at
`model.py:1814–1816`. In the cumulative compact arm,
replace the log-mass backward with a segmented gather on
counted geometry. Detach the count channel, whose derivative
is identically zero. Keep the original dynamic comparator.
This additional change targets at most 9.932 ms of observed CUDA
kernel work and does not change the measured support.

The two large attention backward kernels took 66.118 ms
and correlate to `model.py:674–695` and its caller at `:1041`.
Each attention cell adds derivatives to two scalars per head.
The new score modification shards those destinations over
candidates, heads and peaks, with an FP32 reduction afterward.

`optim.py:207–227` groups and stacks matrices and gradients
and copies back every shape group. The device total under Muon
was 41.300 ms. `isoformer/train.py:652–660` adds clipping,
scheduler writes and EMA. The update graph replays those
operations with unchanged arithmetic and active-mask semantics.
The batched anchor adjoint removes a per-parameter norm
backward chain from `isoformer/train_s3.py:1271`.

`model.py:1771` downloads the edge count, `:2005–2006`
tests live queries and compacts them from device data, and
`data.py:882` performs three dynamic masked reads. Their CPU
replacements use the exact signed counts and finalized
candidate/scan layout. The earlier 14 device-wide syncs
include 13 explicit timing fences in the lead's phase
profiler and the profiler shutdown. Production has
data-dependent stream waits, which the paired profile counts.

[Baseline trace](../../data/tmp/codex_e2e_perf_20261126/baseline-attribution.json.gz) ·
[Forward attribution](../../data/tmp/codex_e2e_perf_20261126/index-attribution.json)

### Bounded expanded-axis compaction arm

Try tightening the four expanded-only shape capacities
`item_rows`, `pairs`, `peaks`, and `edges` before the same
native backbone forward. Their native prefix counts come
from the finalized packed instance roster and signed edge
counts. Keep dummy rows where the kernel requires them and
reuse the exact same packed-buffer layout. Lattice layouts
retain their original capacities. Run it as a cumulative arm
with compact R_cell and the trace-driven Stream A gather
repair. Predict a lower measured memory footprint and less
device work in matching, emission, native geometry and
both backward passes. Require the same step-0/5 parity
bounds. Use eight alternating pairs and the same six-minute
lease, memory cap, data digest, and signed initializer.

### Rolled-out parity and scheduling control

The first cumulative run (26723) measured 443.963 → 306.167
ms per resident step with 16 alternating pairs. Baseline/optimized
device power averaged 281.4/269.3 W. Peak process VRAM was
12.7 GiB and peak host anonymous memory was 4.4 GiB.
CPU runtime kernel submissions fell from 21,651 to 20,567
and stream synchronizations from 38 to 27. The 2 large
Flex backward kernels fell from 61.67 to 2.48 ms. Time
under index-put fell from 66.46 to 8.89 ms on the profiled
pair. One device-wide sync appears in each profiling arm.

Step 0 loss matched bitwise. Both checkpoints retained top-1
across S2 and S3. Step 5 changed order for 8/4 score rows,
with 0.001524 maximum loss difference, 0.003225 gradient
relative L2, 6.78e-6 parameter relative L2 and .02666/.04284
maximum S2/S3 score difference. The candidate failed the
registered near-exact gate.

The next control restores all baseline reductions and
removes only scheduling overhead via CPU geometry and the
original optimizer arithmetic inside a CUDA graph. Run
a second baseline trajectory in the same process to measure
the baseline's own numerical variation over the first six
updates. Use the original parity limits, one alternating
eight-pair window, the same signed data digest, 6G host and
16 GiB device reservations (measured 4.4 and 12.7 GiB peaks
plus margin), and the six-minute limit.

### Admission correction

Jobs 26734 and 26737 failed in baseline warmup after an
incorrect unit on the VRAM resource edit reduced both
admission charges to 1 MiB. They were admitted beside each
other and a 17.3 GiB trainer. No candidate timings came from
either failed attempt. Resubmit the same compact and tight
arms with 6G host and a 16 GiB reservation through the
snapshot wrapper, derived from the completed paired replay.

### Identical checkpoint-state comparison

In 26739, two unmodified baseline trajectories already show
0.000329 loss error, 0.003421 gradient relative L2, and
.02806/.04677 maximum S2/S3 score difference at step 5.
With scheduling changes alone, the respective values were
0.000502, 0.004889, and .02542/.03877. Top-1 stayed the
same in both comparisons. Scheduling alone gave 539.80 →
539.27 ms per step and did not pass the rollout gate.

Run step 5 a second way, copying the reference's current
trainable and frozen weights, optimizer moments, EMA and
CUDA RNG state into the candidate's existing buffers
before comparison. This checks the numerical behavior of
the step itself at a non-initial state. Keep the identical
original tolerances. It cannot qualify independent rollout
parity or final held evaluation. Use the same measured
replay and eight-pair, six-minute envelope.

### Compaction reads

The correctly reserved compact R_cell run (26740) measured
557.46 → 410.99 ms per resident step and 219.2 → 216.3 W.
Step 0 had exact loss and maximum score difference 9.54e-7.
Step 5 had 0.000360 loss error, 0.005126 gradient relative
L2, and .02219/.04403 maximum S2/S3 score difference. The
tight native expansion run (26741) measured 470.56 → 313.95
ms and 246.9 → 236.0 W. Step 0 again matched loss exactly,
and step 5 had 0.000854 loss error, .003456 gradient relative
L2, and .03296/.04436 maximum S2/S3 score difference. All
observed top-1s agreed. Neither passed the rollout gate.

The tight run reduced measured Command Buffer Full events
from 87 to 3, with 38 → 27 stream synchronizations and
21,651 → 20,541 host kernel submissions. Its paired process
peak was 12.6 GiB VRAM and 4.3 GiB anonymous host memory.
The schedules see different co-resident loads. Compare
each reported pair rather than treating absolute times
from different runs as a marginal ablation. Scheduling
alone gave no measurable wall gain and the profiled step
still entered Muon. The isolated graph optimizer GPU test
matched parameter, moment, EMA and clip outputs bitwise.

[Signed replay receipt](../../data/tmp/codex_e2e_perf_20261126/replay.json) ·
[First paired replay](../../data/tmp/codex_e2e_perf_20261126/paired.json) ·
[Baseline-repeat and scheduling control](../../data/tmp/codex_e2e_perf_20261126/paired-schedule.json) ·
[Compact R_cell replay](../../data/tmp/codex_e2e_perf_20261126/paired-compact.json) ·
[Tight native expansion replay](../../data/tmp/codex_e2e_perf_20261126/paired-tight.json)


### Identical-state verdict

Job 26742 completed the eight alternating pairs with compact
R_cell, the Stream A gather fix and the L2/optimizer candidate.
It measured 409.815 → 271.115 ms per resident step (33.8%).
Device-wide power samples averaged 279.4/269.1 W. Peak process
VRAM was 12.7 GiB and host anonymous memory was 4.2 GiB.
The profiler counted 21,651 → 20,543 host kernel submissions,
38 → 27 stream synchronizations and one device sync in both
arms. CPU time under command-buffer backpressure fell from
142.29 to 34.63 ms. Device time under index-put fell from
66.15 to 1.20 ms, and the two large Flex backward kernels
fell from 66.72 to 2.46 ms. The profiled update still
entered Muon. This replay demonstrated no standalone
optimizer speedup from scheduling changes.

Against identical inputs and state, both losses matched
bitwise at steps 0 and 5. Maximum score differences were
9.54e-7 and 1.19e-7. Gradient relative L2 was 7.62e-5 and
1.68e-4. Post-update weight relative L2 was 3.49e-8 and
2.61e-7. Neither score ordering changed. This passes the
pre-registered per-step numeric thresholds. The independent
six-update trajectories exceed the rollout tolerances,
including the unmodified A/A reference. Held-panel transfer
after a full optimized fit was outside this short replay.
The 200 ms and 400 W targets remain unmet.

CPU 26738 passed 209 tests with the 24 GPU-marked tests
deselected. The targeted attention parity 26703 and
optimizer parity 26720 passed on CUDA. Ruff and records
checks passed. Two failing warmups from the admission unit
error were replaced by completed 16 GiB trials.

[Identical-state paired replay](../../data/tmp/codex_e2e_perf_20261126/paired-common.json)
