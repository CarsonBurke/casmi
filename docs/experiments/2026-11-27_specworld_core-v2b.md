---
date: 2026-11-27
line: specworld
arm: core-v2b
status: planned
result: unknown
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
