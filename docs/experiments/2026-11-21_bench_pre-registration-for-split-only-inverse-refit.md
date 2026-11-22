---
date: 2026-11-21
line: bench
arm: pre-registration-for-split-only-inverse-refit
status: unknown
result: unknown
parent: 2026-11-21 · Clean NP replay admission and channel retention
---
### 2026-11-21 — Pre-registration for split-only inverse refit

Predict catalogue joint-mean MRR@25 **+0.04 to +0.06 on matched NP C2**
versus guarded f844f216 EMA 4805, and **within ±0.02 on matched
Enveda-180 C2**. Compare fixed physical candidate rows, identical
ordered scans, best scored spelling per competition metric key and
expected ties. Freeze the guarded NP MRR at .25918551907907483.
At the single mid-run NP checkpoint, cull if the same metric is
strictly below **.27918551907907483**. The end-point treatment
removes the series-v2 and whole-source exclusions and keeps the
legacy split, model recipe and optimizer update budget. Retain the
guarded checkpoint for development. Report exact training exposure
in both diagnostic cohorts. The midpoint is a kill-only comparison
and does not select the recipe or a release checkpoint.

The existing invfast native-S0 trainer profile is a planning anchor,
pending a bench-owned profile and the midpoint implementation.
No split-only quality read was inspected for this registration.

The frozen catalogue cull scope contains 271,600 candidate drawings
across the matched 113 NP bags. Reading the archived score rows
reproduced .25918551907907483 exactly. The scope prep took 14.96
CPU-s at .693 GiB peak anon. The diagnostic at the halfway point
uses the contemporaneous EMA, with no substitute validation metric.
[Midpoint binding](data/tmp/bench_20261120/refit/s0-bench/midpoint-binding.json)

I submitted an exclusive price-only profile, 22712, at default
priority on the pinned invfast device-collation code. The queue
cancelled it before start, so there is no bench-owned S0 trainer
timing or GPU utilization measurement. The existing owner profile
projects 22.86 GPU-min and 994 host CPU-s for the 6,727 optimizer
updates, compared with 20.60 GPU-min of static replay. Both
exclude launches, validation, and matched score reads. This is a
projection from another profile and does not meet the admission
condition. The older 16.8% GPU busy number is from staged-reader
inference and does not characterize this trainer. No split-only
fit or full-stack replay was submitted.
