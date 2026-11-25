---
date: 2026-11-24
line: iso-unfreeze
arm: dispatch-trace
status: completed
result: "Warm top-GNN trace measured 675 ms own-kernel time over a 1,880 ms envelope (35.9%). Of 1,205 ms between kernels, 1,142 ms elapsed after the next launch API began and 63 ms before it. Host submission gaps account for 3.3% of the envelope under this shared run."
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

Job 25372 uses the same device shapes, parameter buffers and optimizer state as the measured
7.9 GiB treatment. Its extra event collection and Chrome export live on the host. Reserve
9 GiB device and keep the 6 GiB host cap while its attempt is queued. The code and work are unchanged.

### 2026-11-24 · Measured warm dispatch

Job 25372 replayed the same initial score and batch digests. It consumed 83 lease-seconds,
94 CPU-s, 4.81 GiB peak anonymous memory and 7.7 GiB peak device memory. Its 42 uninstrumented
warm updates averaged 500.8 ms/update under a different set of co-tenants. CUDA tracing covered
updates 48–50. The CPU read 25425 used four lease-seconds and .39 GiB peak anonymous memory.

The 1,880 ms kernel envelope includes 675 ms occupied by this process's CUDA kernels (35.9%)
and 680 ms by either kernels or transfers. Before- and after-enqueue gaps total 63 and 1,142 ms.
Enqueue time is the start of the matching CPU launch API, so this measures the part of the gap
before the launch call, without assigning after-enqueue time to an individual kernel or neighbor.
The trace exported roughly 48k kernels, including many unscoped autograd kernels. Its envelope
excludes the outer host tail. The eventual steady utilization threshold remains unresolved under
shared scheduling. The measured before-enqueue gap is too small to make the proposed host
synchronization changes the first lever. The matched fit can test accuracy and long-window
device use at the measured feasible memory footprint.
[Parsed trace](../../data/tmp/iso_unfreeze_20261124/dispatch-top-gnn-read.json).
