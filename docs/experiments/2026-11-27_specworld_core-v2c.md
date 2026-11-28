---
date: 2026-11-27
line: specworld
arm: core-v2c
status: planned
result: unknown
topics: architecture, training-recipe, shortcut-leakage, neural-ranker
code: src/casmi/specworld/retrieve.py, scripts/specworld/core_v2.py, scripts/specworld/train_stage1.py
scratch: data/tmp/specworld_core_v2c_20261127/
---

## 2026-11-27 · Standalone covariance-only learning gate

[Core v2b](2026-11-27_specworld_core-v2b.md) used unit query and slot vectors, trainable temperature, and a .25 real-variance floor. The largest logged batch right-score SD was .20020, so its aggregate statistic stayed below the .50 floor scale. Final-window rank CE was 2.81125 and both score spreads were below .08. Raw vector norms grew and tau stayed near 16.

Keep v2b's K17 signed role sequence, copy-disjoint null assignment, guarded analogs, unit score transform and .50 auxiliary weight. Replace its variance-ratio term with squared centered Pearson correlation of right and wrong scores on the same safe columns. Detach the right view and differentiate the null norm so simple null amplitude shrinkage leaves the objective unchanged outside the epsilon regime. The penalty can still be satisfied by directional degeneracy or by orthogonal irrelevant null scores. Check right-view learnability directly.

Probe exactly the first 500 signed B12 updates under the full 20,034-step schedule with 50 warmup updates, logging step 50 and every ten updates. Predeclare the gate as final-100 median ranking CE < 1.80 and median right-score SD ≥ .50. Withheld if either threshold fails. H2 stays sealed and no EMA is saved by the probe.

The same v2b probe measured 54.9 s wall, 2.38 GiB anon and 1.78 GiB VRAM. It required about 75 TFLOP for 500 updates, around .75 GPU-s at 100 effective BF16 TFLOP/s before padding. The new loss adds one rank-one covariance over 17 columns per owner. Use 4G and 2.5 GiB device, with a 5 min attempt allowance including cold compilation.
