---
date: 2026-11-24
line: spec2fp
arm: v2-shared-reader
status: completed
topics: inverse, architecture, training-recipe, shortcut-leakage, eval-protocol
code: src/casmi/spec2fp/model.py
result: Shared v2 stays experimental. H1 fusion +.0479 [.0091, .0903], standalone H1 .0194 and np500 .2141, np500 permutation rho .471 and association loss .0124.
---

## 2026-11-24: v2-shared-reader (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Shared prior and direct candidate training

[V1](2026-11-24_spec2fp_held-ranking-gates.md) scored .0240 H1 and .2341 np500. Its permutation rho .481 and association-shuffle rho .979 leave a shortcut problem. The original LLR already had equal-weighted fingerprint families, but correlated dimensions can inflate the independent-bit model's cross-formula score. The association intervention keeps raw m/z and spectral marginals. Audit the changed pairings explicitly before interpreting its ranking read.

Use a 512-wide six-layer signed-subformula transformer and a 512-d contrastive projection. The same transformer and bit projection produce the prior with peaks masked and the posterior with observed peaks. With a single formula token the attention weight is exactly one, so the null branch computes the value projection alone. Zero valid peaks give exactly zero bit log-ratio and spectral contrast. This algebraic property does not imply zero score for real foreign spectra. Measure that with the held permutation.

Half the bags use the v1 fixed acquisition strata. The other half use equal native and newly measured same-formula lists, with 65% NP among the measured lists. Apply two weighted BCEs and train the calibrated bit projection directly by listwise cross-entropy, plus the 512-d cosine mixture. Shared and padded bits contribute zero gradient to the direct rank term. Use a common weighted varying-bit scale within each training list. Evaluate exact weighted LLR as primary and the fixed null-standardized projection as a cross-formula diagnostic, alongside contrast and blend. Keep the original H1, np500, W1 and clean-z pools, held keys, acquisition embargo, control recipes and gates. Add mass scrambling within 25 Da mass bins followed by independent formula annotation as a destructive control with fixed formula and coarse mass/intensity marginals.

**Prediction.** Expect H1 .06–.18 full, np500 .30–.52, permutation rho .15–.40 and association-shuffle loss .01–.06. Predict an additional .06–.15 loss under mass scrambling relative to right, and smaller cross-formula negative null magnitudes from the shared model. The original promotion thresholds remain H1 ≥.25, np500 ≥.5977, fixed np500 fusion ≥+.02 with near-isomer lift, permuted rho <.25 and association-shuffle loss ≥.05. Freeze architecture, targets, comparison and stopping budget before ranking. Choose logit temperatures only on the signed internal identities.

## 2026-11-24 · Registered read complete

The [paired v2 result](2026-11-24_spec2fp_v2-held-gates.md) gives H1 .0194 standalone and .2124 fused, with +.0479 over frozen Omni. np500 remains .2141 standalone with +.0016 fusion. The shared null branch is algebraically exact for missing spectra. Real foreign spectra retain rho .471, and the verified fixed-formula association shuffle costs .0124 MRR. The separate 25 Da mass scramble costs .0537. W1 gains +.0103 in fixed fusion overall and loses eight truths in equal-cap nomination. The fixed v2 reader remains experimental.
