---
date: 2026-11-26
line: codex-perf
arm: e2e-launches
status: completed
result: "Correlated optimized v7 trace: IsoFormer model and intensity account for 8,722 of 21,337 launches (40.9%). Structure encoding dominates backbone device time, and 22/29 stream waits originate from constant geometry and column reads."
topics: speed, training-recipe, eval-protocol
code: scripts/iso_unfreeze/joint_step_perf.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

The Round 1 common-state replay (26742) measured 271.115 ms
and 20,543 host kernel launches per paired S2/S3 step. Profile
the same warmed draw 5 with the Round 1 fast arithmetic, compact
R_cell and optimizer configuration. Assign CUDA runtime/driver
launches to the initiating forward call site or the forward
operation that created the backward node. Count unassigned work
and attribute device duration separately. Predict the native
structure, query and emission backbone accounts for the largest
combined launch count, with optimizer and IsoFormer head
fractions measured separately.

Use the sealed eight-draw replay and no extra collation. The
analytic minimum is one S2/S3 forward, backward and update in a
correlated profile, plus a shape-matched compile warmup.
Predict 4–18 GPU-s, 0.015–0.06 CPU-h, 4–5.6 GiB host anon and
at most 12.7 GiB VRAM. Declare 7G host, 16 GiB device, 4 CPUs,
and six minutes to accommodate warmup and trace export.

[Round 1 benchmark](2026-11-26_codex-perf_e2e-step.md)

### Measured attribution

GPU job 26743 profiled the original warmed physical draw 5
with Python and autograd source correlation. Including
extended launch APIs, the profiler saw 21,337 calls. The
20,543 headline in 26742 counted `cudaLaunchKernel` and
`cuLaunchKernel` only. The other 794 calls are 238
`cuLaunchKernelEx` and 556 `cudaLaunchKernelExC`.
Device durations are sums under the trace,
which perturbs scheduling and can include overlapping work.

| Source | Host launches | Device-ms |
| --- | ---: | ---: |
| IsoFormer model | 5,942 | 114.79 |
| IsoFormer intensity | 2,780 | 6.31 |
| IsoFormer library | 619 | 1.32 |
| Backbone structure | 2,258 | 79.69 |
| Backbone query | 1,918 | 3.97 |
| Backbone emission | 1,764 | 22.80 |
| Backbone matching, layout and readout | 1,761 | 9.22 |
| Losses | 2,198 | 2.86 |
| Optimizer and EMA | 1,612 | 5.05 |
| Unassigned autograd and other | 485 | 0.67 |

The largest named model entry is
`isoformer/model.py:2105` (`_forward_active`, 1,363 launches,
10.02 device-ms). `isoformer/intensity.py:177`
(`compute_scan_distribution_stats`) emits 1,164 launches for
1.98 device-ms. The `AxialLayer.forward` entry at
`isoformer/model.py:929` emits 478 launches for 29.16 device-ms,
excluding calls attributed to nested attention blocks. The
largest narrow host sites are `isoformer/train_s3.py:833`
(S2 objective, 1,537 launches, 1.77 device-ms) and
`optim.py:67` (Normuon update, 1,463 launches, 4.15 device-ms).
The native fragment encoder's `omni/structure.py:56`
accounts for 1,894 launches and 58.15 device-ms.

Of 29 stream synchronizations, 10 come from Python-list
indexing of isotope columns in `forward/kinetics.py:704`'s
fused row path, and two from the constant stats tensor at
`kernels/kinetic_rows.py:734`. Six come from the three
distribution column groups at `isoformer/intensity.py:519`'s
caller, and four from the two absent-summary column groups at
`isoformer/model.py:1994`'s caller. Seven come from real
presence predicates in the S3 losses at
`isoformer/train_s3.py:865,873,880,892`. The trace sees one
device synchronization at shutdown.

Trace job 26743 used 31 CPU-s, 3.7 GiB anonymous peak and
12.7 GiB process VRAM. CPU attribution 26751 parsed the
existing trace rather than taking a second GPU lease.

[Correlated trace](../../data/tmp/codex_e2e_perf2_20261126/launches.json.gz) ·
[Launch and fence attribution](../../data/tmp/codex_e2e_perf2_20261126/attribution.json)


The deeper CPU attribution in 26770 assigns 15.32 device-ms
to `kernels/frag_mlp.py:296`, 7.85 to
`kernels/frag_pool.py:263` across the two microbatches, and
18.95 to `omni/structure.py:89` excluding nested helper
frames. The original axial and query rotation site at
`isoformer/model.py:619` uses 11.53 device-ms across 216
launches in that trace. These totals identify GPU work as
well as launch-heavy host overhead.

[Deeper structure attribution](../../data/tmp/codex_e2e_perf2_20261126/structure-attribution.json)

CPU geometry audit 26788 used the same eight physical
draws. Seven S3 draws have a maximum live candidate extent
of 42–44 out of 64 and one has 18. Active S2 bags span
4–147 retained peak slots out of 160. A single maximum
extent per batch removes much less peak work than those
per-bag counts suggest. These are input counts before
any head truncation experiment.

[Head geometry reader](../../data/tmp/codex_e2e_perf2_20261126/head-geometry.py)
