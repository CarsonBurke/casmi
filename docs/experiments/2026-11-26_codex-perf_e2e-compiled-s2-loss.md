---
date: 2026-11-26
line: codex-perf
arm: e2e-compiled-s2-loss
status: completed
result: "Compiling only the FP32 S2 objective drops 1,497 ordinary launches and improves the matched Round 2 median from 249.17 to 240.65 ms. Step-0/5 common-state rank and channel checks pass."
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

### Measured replay

In 26758, elapsed medians were 249.166 and 240.649 ms.
Ordinary launches fell from 20,399 to 18,902 and the five
stream waits persisted. Whole-device power averaged 312.4
and 298.6 W. The process used 12.3 GiB peak VRAM and 4.5 GiB
peak host anonymous. Warm compilation dominated the short
lease, which lasted 72 s.

Both shared-state losses matched exactly. Gradient
relative L2 was 2.53e-4 at step 0 and 6.20e-4 at step 5.
Post-update parameter relative L2 was 6.75e-8 and 3.93e-7.
The largest differences in scores and scored channels were
9.54e-7, with zero changed rank orders. The result measures
the local FP32 loss change against the compact Round 2 arm.

[S2 loss replay receipt](../../data/tmp/codex_e2e_perf2_20261126/round2-s2-loss.json)
