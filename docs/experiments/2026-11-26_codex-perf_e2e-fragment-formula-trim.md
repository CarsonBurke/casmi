---
date: 2026-11-26
line: codex-perf
arm: e2e-fragment-formula-trim
status: completed
result: "Fragment and formula extent trim plus the other Round 2 changes move 266.09 to 203.12 ms with common-state training parity and identical sampled score orders. Eval is within the unchanged-repeat floor. Targets 180 ms and 400 W are unmet."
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


### Measured replay

GPU 26780 measured 266.088 → 203.124 ms over 16 interleaved
pairs, a 23.7% decrease. Whole-device power averaged
305.6 → 298.7 W. Ordinary launch calls fell 20,543 → 18,898,
or 21,337 → 19,716 including extended APIs. Stream waits
fell 27 → 5. Process peaks were 12.9 GiB device and 4.6 GiB
anonymous host memory.

The common-state loss errors were zero and 4.77e-7,
gradient relative L2 2.56e-4 and 8.38e-4, and parameter
relative L2 7.27e-8 and 1.40e-6 at steps 0 and 5. Maximum
score differences were 4.77e-7 and 2.09e-6, with all sampled
ranks unchanged. Direct eval differed by 4.77e-7 at step 0
and matched bitwise at step 5. The extra bitwise condition
missed on step 0, while the unchanged-reference eval repeat
reached 9.54e-7 with identical ranks. Full-fit held scores
are unmeasured.

The signed `--fast-counted-fit` path trims only chunks and
formulas on the native drawing side. Its physical buffer
prefixes and shapes match the benchmark on the sealed
microbatches. Eval uses untrimmed geometry.

[Paired training replay](../../data/tmp/codex_e2e_perf2_20261126/round2-fragment-formula.json) ·
[Physical binding check](../../data/tmp/codex_e2e_perf2_20261126/bind-native-extents.py)

CPU 26790 verified the production helper matches the measured
shape, stride and storage pointer of every packed field on
all 16 signed microbatches. It passed 117 targeted tests with
six GPU-marked cases deselected. The two rotary CUDA tests
from 26754 and the fixed-weight repeat from 26789 provide the
separate device checks.
