---
date: 2026-11-26
line: codex-perf
arm: e2e-fast-counted-fit
status: planned
result: unknown
topics: speed, training-recipe, eval-protocol
code: src/casmi/isoformer/train_s3.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

Expose the measured compact expanded axes, R_cell prefix and
FP32 S2 objective via the signed trainer's opt-in fast fit.
Keep native drawing capacities at baseline because 26763
missed numerical parity. Run all accepted changes together
against the original Round 1 fast reference. Add direct eval
reads of the same weights, acquisitions and candidate
orders at steps 0 and 5 with training compaction disabled.
Require bitwise identical eval channels and the existing
near-exact training loss, gradient, weight, channel and
complete score order checks.

Analytic minimum is the sixteen interleaved resident steps,
six observed-state trajectory steps per arm and four eval
reads per arm, plus the necessary shape-matched warmups.
Predict 10–28 useful GPU-s, 0.02–0.08 CPU-h, 4–5 GiB peak
host anonymous and 11–13 GiB device. Declare 6G host,
16 GiB device, four CPUs and a six-minute limit. Predict
roughly 230–250 ms and under 350 W in this measured
workload. This flags whether the stable arm clears both
goals and binds its scope for subsequent full-fit work.

### Implementation and queued qualification

The flag binds the fast recipe to signed optimizer receipts.
It enables R_cell and expanded instance compaction, compiled
S2 loss, the batched anchor adjoint and guarded update graph.
Eval uses its original counted input extents. The unstarted
26773 was replaced by 26776 against the exact same snapshot
after the native diagnosis moved to its smaller reservation.

Targeted CPU job 26775 passed 116 tests with six GPU cases
deselected. It included the signed fast-fit receipt test and
existing optimization and Stage 3 tests. The two exact
rotation GPU tests passed in 26754. The cumulative replay
remains queued under controlled admission.
