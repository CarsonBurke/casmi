---
date: 2026-11-24
line: iso-unfreeze
arm: dispatch-trace
status: planned
result: unknown
topics: architecture, omni, training-recipe, speed
code: scripts/iso_unfreeze/trace_read.py
---

## 2026-11-24: dispatch-trace (iso-unfreeze)

Diagnose warm dispatch if the [matched 50-update profile](2026-11-24_iso-unfreeze_matched-bf16-profile.md)
cannot establish device use. Frozen job 25317 recorded 298.8 ms/update and 1.63 ms/update iterator wait.
Its 7% lease-attributed GPU busy includes cold setup and jobs sharing the GPU. The hottest recorded
window had 100% card utilization and competing jobs supplied most attributed activity. The older
[frozen-F profile](2026-11-20_legacy_one-native-frozen-f-execution-path.md) also separated cold
compilation, collation, H2D and device dispatch before drawing a throughput conclusion.

Keep the signed input and compiled plan and carry out the same 50 optimizer updates on the
checkpointed top-GNN arm. Collect a short CPU/CUDA Kineto trace only at the end, after warming
the real fitted buckets. Report uninstrumented time separately. Measure CUDA kernel interval
union, transfers, gaps before enqueue, and annotated extraction, peak bag, axial, backward and
optimizer phases. CUDA events span dispatch gaps. Separate exact CUDA activity from the event
envelope and avoid treating the concurrent whole-card activity as this arm's utilization.

Predict explicit synchronization from `build_peak_bag` boolean indexing, the active-query branch,
and the kinetic edge count needed for compact Stream A. If warm gaps instead follow already
queued GPU calls, prefer a contention or stream dependency explanation. The short profiler should
preserve the original score and batch digests and the output of its existing finite-gradient checks.

Before admission, use the actual top-GNN memory and launch timing from the matched profile. The
analytic minimum is one pass over 50 updates, with the same two native microbatches each, and one
collection and serialization of three traced updates. Expect 25–65 useful GPU-s, with floor 22 s
from the native update budget, 3–5 GiB peak anonymous (floor 1.7 GiB for packed inputs, loader and
trace events), and fewer than 120 CPU-s (floor 40 for collation, compiled setup and export). Allow
4 CPU slots, priority 2, below 20 GiB VRAM and no exclusive lease. CPU post-read is under 10 CPU-s,
floor 2 for decoding and interval union, with 1 GiB peak anonymous and zero GPU. Exact caps wait for
the measured top-GNN profile. No causal speed claim without a warmed, matched change.

Twelve focused CPU tests passed across the profile CLI and trace parser. The parser fixture
checks that overlapping kernels are counted once, that interval gaps split at enqueue time,
and that a trace with no CUDA events produces no utilization estimate. CUDA tracing awaits
the treatment's first measured memory declaration.

The matched treatment completed at 7.9 GiB device and 3.90 GiB anonymous. Declare 10 GiB device
and 6 GiB host for the same fitted updates plus brief tracing. Use a four-minute attempt, based
on the measured 75-second lease plus profiler export and recompilation margin. Preserve the
same signed input and scoring model. Parallel workloads can change the device share during
collection. The trace reports own intervals and distinguishes delays before and after enqueue.
