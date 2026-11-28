---
date: 2026-11-27
line: specworld
arm: core-v2b
status: stopped
result: Cosine fit probe failed the learning gate (final-100 median rank CE 2.81125 vs required <1.80 and uniform 2.83321). Raw vector norms grew and tau stayed near 16 while real and null score spreads stayed small. Full fit and held evaluation were withheld.
topics: architecture, training-recipe, shortcut-leakage, neural-ranker, analogs, retrieval-recall
code: src/casmi/specworld/retrieve.py, scripts/specworld/core_v2.py, scripts/specworld/train_stage1.py, scripts/specworld/evaluate_stage1.py
scratch: data/tmp/specworld_core_v2b_20261127/
---

## 2026-11-27 · Cosine slot scoring and a relative null objective

[Core v2](2026-11-27_specworld_core-v2.md) finished a signed K17 one-pass fit with near-uniform ranking CE (2.83012 vs log(17) = 2.83321). Null loss fell to .00295. The lead stopped its evaluation. That read bounds learned ranking on the fit lists. Slot norms were unmeasured. The relative-variance form already appears in `casmi.specworld.physics.physics_loss`. [TreeCross-v7](2026-11-27_gemini_treecross-v7-ssmax.md) uses detached wrong-score normalization in a different objective, with mixed standalone and fusion gate results.

Pin the unified-module base at `87997a51`. Preserve v2's signed K17 lists, guarded analog contexts, and key/formula/copy-disjoint wrong-spectrum assignment. Normalize each retrieval slot and query peak vector in FP32 before dot products. A shared learned tau starts at 16 and stays at or above 2. Apply it inside each per-peak slot log-sum-exp and apply identical scoring to cached evaluation slots, including permuted and no-analog lanes. Legacy Stage 1 and joint-model callers retain their original score. Replace v2's composite null loss with .50 times the mean of `log1p(var(null) / clamp_min(detach(var(real)), .25))` on the same safe columns. Real-spectrum CE uses unstandardized cosine-slot logits. Vector norm shrinkage above the normalization epsilon cannot change those logits. Directional concentration, scale changes, and the variance floor can still flatten rankings. Track tau, raw slot/query norms and both score spreads alongside rank CE.

### Gated diagnostic

Fit the first 500 real signed B12 updates under the proposed full 20,034-step learning-rate horizon. Use 50 warmup updates for both the diagnostic and a conditional full fit, against v2's 801. Record the step-50 checkpoint of the learning curve and every ten updates through step 500. The last 100 updates must have median ranking CE below 1.80 and finite score spreads to launch the full fit and held read. A drop in the null term alongside uniform right preferences fails. This is a measured learning test on the actual sequence, with no holdout access or serving EMA. H2 stays sealed.

The v2 physical profile measured 143.18 GFLOP/update, 8.29 ms device-span and 13.37 ms wall. The norm reductions touch about B12 × (17 × 8 + 384) × 64 scalars per update, under 0.5M; matched variance touches 17 scores per owner. The 500-update dense arithmetic minimum is about 72 TFLOP or .72 GPU-s at 100 effective BF16 TFLOP/s. Expect around 4–7 GPU-s of warm step spans plus startup and new compilation. Declare 4G host / 2.5 GiB VRAM, based on v2's 2.65/1.88 GiB full-fit peaks. A 5 min attempt cap allows compilation variation. Price any full fit and evaluation only after the learning gate.

## 2026-11-27 · Diagnostic result

Job 28072 finished 500 signed updates on clean snapshot `f1010c5c5681` at `c21a000a`. Both retrieved-vector types had nonzero raw norms at every logged update. The final 100 updates missed the preregistered rank criterion, and the null penalty did not decline between the first and last 100-update medians. The full fit and held Suite W1/NP500/H1 evaluation were withheld. H2 remained sealed. [Training and binding receipt](../../data/tmp/specworld_core_v2b_20261127/probe/train.json) · [Resources](../../data/tmp/specworld_core_v2b_20261127/usage.jsonl)

| Logged slice | Rank CE | Relative null loss | Tau | Right / null score SD | Raw query / slot norm |
|---|---:|---:|---:|---:|---:|
| Step 1 | 2.88905 | .12041 | 16.0000 | .17590 / .18018 | 3.9627 / 5.1582 |
| Step 50 | 2.82515 | .00610 | 15.9960 | .03994 / .03915 | 7.2451 / 14.8645 |
| Step 500 | 2.81069 | .01380 | 15.9842 | .06026 / .05901 | 9.5824 / 21.2670 |
| First 100, median | 2.82515 | .01413 | 15.9960 | .07666 / .06036 | 7.2451 / 14.8645 |
| Final 100, median | 2.81125 | .02228 | 15.9850 | .07880 / .07540 | 9.2951 / 20.7958 |

The reported SD is the square root of the mean per-query variance on the same active columns. Uniform K17 CE is 2.83321. Final-window gain over uniform was .02196 nats. Tau moved by less than .1%, and the raw norms grew rather than shrinking. Learned score spread still shrank relative to update 1. The largest logged batch right SD was .20020, well below the .5 standard deviation corresponding to the .25 variance floor. Per-query floor-hit rates and the source of low directional or aggregated score variation were unmeasured. The combined cosine and relative-null objective did not fix ranking learnability within the requested gate.

The probe used 54.9 wall s, 78.9 CPU-s, 2.38 GiB peak anonymous memory and 1.78 GiB peak device memory. Median post-100 device span was 9.94 ms/update with 149.16 estimated dense GFLOP/update. GPU busy share was 10.1% including cold compilation and physical-role setup. The power log had no exclusive sampled SM window. Fifteen focused tests, Ruff, and record validation passed. The isolated Stage 1 scorer remains available for analysis. The joint-model default retains its original retrieval scorer.
