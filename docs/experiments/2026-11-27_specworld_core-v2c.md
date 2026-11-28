---
date: 2026-11-27
line: specworld
arm: core-v2c
status: stopped
result: Signed K17 covariance-only probe ended at median CE 2.76448 and right-score SD .21239 over updates 401–500, missing both gates.
topics: architecture, training-recipe, shortcut-leakage, neural-ranker
code: src/casmi/specworld/retrieve.py, scripts/specworld/core_v2.py, scripts/specworld/train_stage1.py
scratch: data/tmp/specworld_core_v2c_20261127/
---

## 2026-11-27 · Standalone covariance-only learning gate

[Core v2b](2026-11-27_specworld_core-v2b.md) used unit query and slot vectors, trainable temperature, and a .25 real-variance floor. The largest logged batch right-score SD was .20020, so its aggregate statistic stayed below the .50 floor scale. Final-window rank CE was 2.81125 and both score spreads were below .08. Raw vector norms grew and tau stayed near 16.

Keep v2b's K17 signed role sequence, copy-disjoint null assignment, guarded analogs, unit score transform and .50 auxiliary weight. Replace its variance-ratio term with squared centered Pearson correlation of right and wrong scores on the same safe columns. Detach the right view and differentiate the null norm so simple null amplitude shrinkage leaves the objective unchanged outside the epsilon regime. The penalty can still be satisfied by directional degeneracy or by orthogonal irrelevant null scores. Check right-view learnability directly.

Probe exactly the first 500 signed B12 updates under the full 20,034-step schedule with 50 warmup updates, logging step 50 and every ten updates. Predeclare the gate as final-100 median ranking CE < 1.80 and median right-score SD ≥ .50. Withheld if either threshold fails. H2 stays sealed and no EMA is saved by the probe.

The same v2b probe measured 54.9 s wall, 2.38 GiB anon and 1.78 GiB VRAM. It required about 75 TFLOP for 500 updates, around .75 GPU-s at 100 effective BF16 TFLOP/s before padding. The new loss adds one rank-one covariance over 17 columns per owner. Use 4G and 2.5 GiB device, with a 5 min attempt allowance including cold compilation.

## 2026-11-27 · Signed probe read

Job 28111 completed 500 actual updates. The unit check showed that rescaling the null scores leaves the covariance penalty unchanged and has zero radial derivative away from the denominator epsilon.

| Logged batch medians | Rank CE | Right SD | Null SD | Squared correlation |
|---|---:|---:|---:|---:|
| Updates 1–100 | 2.81825 | .25397 | .19755 | .69217 |
| Updates 401–500 | 2.76448 | .21239 | .20091 | .53876 |

The final median CE improved from v2b's 2.81125 and retained more spread, but missed both preregistered gates of CE < 1.80 and right SD ≥ .50. Tau stayed near 16. A null objective with zero radial incentive was insufficient to learn strong standalone ranking over the signed prefix. This arm isolates the covariance penalty from the v2b ratio, but does not identify how much of the remaining gap is due to its .50 weight or the signed ranking task. The one-pass fit and held evaluation were withheld. No EMA was written.

The probe took 59.1 s wall and 74.2 CPU-s, with 2.29 GiB peak anon, 1.78 GiB peak VRAM and 6% GPU busy. Cache reclaim at the declared cap stalled 1% of the run.
