---
date: 2026-11-26
line: codex-perf
arm: e2e-fragment-formula-trim
status: planned
result: unknown
topics: speed, training-recipe, eval-protocol
code: scripts/iso_unfreeze/joint_step_perf.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

In native diagnosis 26779, token-row shrinkage changes live
atom states by up to .0685 and likelihood by .0498. Compact
input tapes also change S2 row values. Fragment chunks and
formula rows each preserve live atom and row states, and
their maximum likelihood difference is 1.43e-6. Combine
only those two extents and retain every token row and
compact input tape. Measure whether their training adjoints
and the cumulative candidate pass the original acceptance
gate across the eight sealed pairs. Guard against additional
errors from combining two individually near-exact changes.

Require exact direct-eval channels at shared weights and the
registered score, rank, loss, VJP and post-update thresholds.
Expected computation is 8–28 useful GPU-s with the same
stage pairs and 0.02–0.09 CPU-h including cold compilation.
Predicted peak host anonymous below 5 GiB and device at most
12.9 GiB. Use 6G host, 16 GiB device, four CPU slots and six
minutes. Predict 15–35 ms saved by the two restricted extents.
