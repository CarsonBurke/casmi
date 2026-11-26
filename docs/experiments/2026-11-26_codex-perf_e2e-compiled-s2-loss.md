---
date: 2026-11-26
line: codex-perf
arm: e2e-compiled-s2-loss
status: planned
result: unknown
topics: speed, training-recipe, eval-protocol
code: scripts/iso_unfreeze/joint_step_perf.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

Trace 26743 attributes 1,537 host launches and only 1.77 ms of
device work to the S2 objective and adjoint. Compile that one
FP32 region with a full-graph requirement. Keep acquisition and
all BF16 model arithmetic out of compilation. Both arms use
the same counted native extents so their comparison isolates
the loss transformation. Confirm score, residual, likelihood,
ABSENT, objective values, gradients, and parameter updates at
common steps 0 and 5. Use the existing Round 1 tolerances and
require identical sampled rank order.

The minimum GPU work is one warmup plus eight alternating
updates and the two parity observations. Predict 10–25 GPU-s,
0.03–0.12 CPU-h, 4–5.5 GiB anonymous host and 10–13 GiB device.
Declare 7G host, 16 GiB device, 4 CPUs and six minutes.
Expect launch count and host time to decrease, with no direct
device math improvement beyond fusing the small loss tensors.
