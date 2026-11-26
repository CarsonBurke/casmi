---
date: 2026-11-26
line: codex-perf
arm: e2e-step
status: planned
result: unknown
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
