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
