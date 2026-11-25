---
date: 2026-11-25
line: c3-iterate
arm: formula-precursor-peak
status: completed
result: "Retained MS2 precursor peaks provide zero new <=2 ppm anchors among fitted in-menu misses in either clean-z panel; root-only top five recovers zero z_np and four z_other misses."
topics: formula-adduct, spectrum-density, eval-protocol
scratch: data/tmp/c3_formula_fit_20261125/precursor-peak
---

## 2026-11-25 · Measure usable precursor peaks retained in MS2

The [fitted rank](2026-11-25_c3-iterate_formula-posterior.md) remains short by seven and 14 truths at five, with large precursor errors on most in-menu misses. The [common-drift probe](2026-11-25_c3-iterate_formula-shared-drift.md) yields no joint gain. Test whether a retained precursor peak provides a second mass measurement. On every signed clean-z scan select the strongest centroid within ±30 ppm of its recorded precursor m/z, requiring ≥2% of the scan base intensity. Convert it to neutral mass using the recorded adduct. Freeze the scan tape and take the median across available scans. Zero held labels influence these choices.

Late join the fitted query ranks and exact formula masses. Measure query coverage, right nearest formula under the same candidate menu, median mass errors, and how many fitted in-menu misses would obtain ≤2 ppm root-plane mass error among those with ≥3 ppm recorded precursor residual. Predict the count of usable additional anchors lies below the seven and 14 hits needed for the gate after correcting for competing formulas. This is an information census and provides no MRR or classifier claim.

The floor is one projected peak-store slice for 2,282 scans and one fixed label join. Forecast under 5 CPU-s and .4 GiB anon with one CPU, 1 GiB and zero VRAM through cpujob.

### 2026-11-25 · Results

CPU 26215 finds retained precursor peaks for 116 z_np and 371 z_other bags with the truth in the 20 ppm menu. Among the fitted in-menu misses, 12/26 and 33/67 have a selected peak. None converts a ≥3 ppm recorded residual into a ≤2 ppm independent precursor anchor. Ranking the whole menu solely by the peak mass puts zero z_np and four z_other previous misses into the top five. The observed peak has a larger median error than the recorded value on both supported subsets. This branch cannot supply the seven and 14 missing top-five truths even if each of those four rescues retained all original hits.

Whole-job CPU was .54 s and wall 1.01 s, with .06 GiB anonymous peak and .88 GiB charged. [Census](../../data/tmp/c3_formula_fit_20261125/precursor-peak/read.json) · [Projected peak tape](../../data/tmp/c3_formula_fit_20261125/precursor-peak/root.parquet) · [Reader](../../data/tmp/c3_formula_fit_20261125/precursor-peak/read.py)
