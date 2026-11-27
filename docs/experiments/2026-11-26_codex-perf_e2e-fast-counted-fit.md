---
date: 2026-11-26
line: codex-perf
arm: e2e-fast-counted-fit
status: completed
result: "Cumulative expanded-only fast fit reduces the co-resident median from 314.69 to 277.60 ms. Training parity passes. The direct eval difference of 9.54e-7 also occurs in the unchanged reference."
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
rotation GPU tests passed in 26754. The cumulative replay used a co-resident W1 evaluation.


### Cumulative verdict

Job 26776 measured 314.688 → 277.604 ms. Ordinary launch
calls fell 20,543 → 18,902 and stream waits 27 → 5. Whole-device
draw averaged 289.8 → 267.6 W. The queue observed peaks of
12.9 GiB device and 4.7 GiB host anonymous.

The common-state losses matched exactly at both steps.
Gradient relative errors were 2.50e-4 and 5.91e-4.
Parameter relative errors were 6.63e-8 and 5.14e-7.
The maximum scored channel difference was 4.77e-7.
All sampled score orderings matched. The direct eval
S3 likelihood and score differed by 9.54e-7 at step 0,
with other channels exact and all eval channels exact at
step 5. Exact bitwise eval missed the registered requirement.
The unchanged-repeat arm measured the same variation with
identical weights and source.

[Cumulative replay receipt](../../data/tmp/codex_e2e_perf2_20261126/round2-qualified.json) ·
[Fixed-weight repeat](2026-11-26_codex-perf_e2e-fixed-eval-repeat.md)
