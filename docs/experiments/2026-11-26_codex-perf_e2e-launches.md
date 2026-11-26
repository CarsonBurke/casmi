---
date: 2026-11-26
line: codex-perf
arm: e2e-launches
status: planned
result: unknown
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
