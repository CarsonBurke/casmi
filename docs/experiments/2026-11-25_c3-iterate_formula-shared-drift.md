---
date: 2026-11-25
line: c3-iterate
arm: formula-shared-drift
status: completed
result: "Shared precursor-axis features give 174/204 z_np and 447/534 z_other at five vs 173/456 unchanged fit. Reserve gives 176/446. Gate missed."
topics: formula-adduct, spectrum-density, instrument-shift, eval-protocol
code: scripts/editsearch/c3_formula_fit_features.py, scripts/editsearch/c3_formula_fit_read.py
scratch: data/tmp/c3_formula_fit_20261125/drift
---

## 2026-11-25 · Test a shared mass-axis shift from the precursor

The [first fitted formula read](2026-11-25_c3-iterate_formula-posterior.md) hits 173/204 and 456/534 at five. Most in-menu misses have ≥3 ppm precursor error. The [error weighting probe](2026-11-25_c3-iterate_formula-error-balance.md) loses top-five recall. A large true precursor residual can occur with an instrument shift shared by all fragment masses. Test that hypothesis directly instead of adjusting sample weights.

Preserve the full 20 ppm candidate tape, fit and selection, fixed carrier hypotheses, foreign pairing, and all unshifted features. For each candidate compute the mass difference from the measured neutral median. Divide it by the median-derived observed precursor ion m/z under the relevant carrier and apply the resulting multiplicative correction to all fragment m/z values in that carrier group. Apply the same candidate-conditioned correction to the matched right and foreign peaks. Score the same nominal densities, atom balances, root losses and bounded inter-peak loss edges. Edge nominations are frozen from physical observed mass gaps. Append graph likelihood, linear pooling, base peak evidence, intense peak veto, root loss evidence, residual spread, matched intensity and relative graph gain from the shifted view. Use no truth-dependent mass adjustment. Score distributions and slopes can adapt only on independent fit and selection. This is a conditional common-drift hypothesis and its utility needs measurement.

Refit only the full model using the original unweighted objective and early stopping. Reuse both fitted controls with identical unchanged input rows and declared columns. The no-fine-residual arm also excludes all drift-derived features. Use the same conditional temperature and late reads as before. Predict 0–8 z_np and 0–20 z_other added hits at five, with a positive matched spectral gap. Target ≥180 and ≥470 at five. This is a follow-up using the previously viewed panels.

The minimum is 546.6m existing heavy partitions rescored once on the corrected masses, one streamed merge with the signed base features and one fit pass. Estimate 65 CPU-s floor for feature work and 15 CPU-s for fitting, plus cold unit fixture compilation. Forecast 90–200 CPU-s for the experiment, 1.0–1.8 GiB anonymous, four CPUs, 3.5 GiB and zero VRAM.

### 2026-11-25 · Result

CPU 26213 preserved all 588,369 recorded-spectrum rows and 61,766 paired rows per arm. The refitted full arm added one z_np hit and lost nine z_other hits at five relative to the original fit, reaching 174/204 and 447/534. With the incumbent reserve it reaches 176/204 and 446/534. Its matched right-minus-foreign top-five gaps are +4.03 points z_np [0.68, 7.53] and +0.60 z_other [−1.25, 2.27]. The shared mass-axis feature does not improve both panels. The correction uses a median-derived ion reference, and this test does not measure an instrument-specific correction.

Feature work used 74.17 scoped CPU-s with .87 GiB sampled anonymous peak. The full model refit took 22.00 scoped CPU-s and 1.17 GiB sampled anonymous peak. The wrapper including cold test compilation took 145.86 CPU-s and 88.85 wall s. The unchanged controls were reused. [Augmented features](../../data/tmp/c3_formula_fit_20261125/drift/features/manifest.json) · [Fitted drift ranks](../../data/tmp/c3_formula_fit_20261125/drift/fit/manifest.json) · [Held read](../../data/tmp/c3_formula_fit_20261125/drift/read/read.json)
