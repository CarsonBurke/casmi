---
date: 2026-11-25
line: c3-iterate
arm: formula-posterior
status: completed
result: "Native 20 ppm covers 199/204 z_np and 523/534 z_other. Fitted physics reaches 173 and 456 at five vs analytic reserve 159 and 406. Misses 88% gate."
topics: formula-adduct, spectrum-density, training-recipe, c3-absent-truth, eval-protocol
code: scripts/editsearch/c3_formula_fit_features.py, scripts/editsearch/c3_formula_fit_read.py
scratch: data/tmp/c3_formula_fit_20261125
---

## 2026-11-25 · Fit listwise formula odds on physical evidence

The [Engine D audit](../history/redteam-clean-sheet-2026-11-25.md) sets the next gate at ≥88% Recall@5 separately on z_np and z_other. The [previous graph](2026-11-25_c3-iterate_formula-loss-graph.md) attained 159/204 and 406/534 at five. Its native 10 ppm menus had only 189/204 and 495/534 reachable formulas. The [earlier formula audit](2026-11-25_c3-iterate_formula-failures.md) put every usable recorded median within 20 ppm of truth. Widen the full native formula menu to 20 ppm, scoring each distinct composition without inserting known truth. Retain every held bag, including one without usable precursor data.

Take existing recorded precursor residuals and elementary counts. Keep the normalized fragment likelihood, charge-consistent complement and conditional loss graph from the previous run. Add uniform, square-root and linear intensity pooling, explicit strongest unexplained peaks, between-scan graph extremes, signed fragment mass residual coherence, and neutral losses directly from a balanced precursor ion. The graph may suppress or strengthen a proposed formula. Aggregate against every composition in the measured menu. Existing formula inference literature motivates supervised learning over composition candidates. This implementation uses the locally authored physics features and clean measured labels. [MIST-CF study](https://arxiv.org/abs/2307.08240)

Fit separate otherwise identical listwise models for mass plus chemistry, all features, and physics plus chemistry with fine precursor residuals removed. Source, parent keys and exact source counts are absent from feature input. Optimize Recall@5 on the independently guarded selection cohort within 300 rounds and with 30-round patience. Set temperature on covered selection bags. The chosen fitted rank and optional reserved-incumbent policy are compared with fixed predecessors. Report conditional calibration separately from full-denominator recall. Freeze the scores before opening held truth. For the foreign-spectrum falsifier use paired right and donor spectra with identical recipient precursor context, feature policy and 20 ppm formula geometry. Restrict that contrast to matched bags. This is a follow-up on already-inspected clean-z panels and still needs independent confirmation for deployment.

Predict widened menu coverage ≥94% in both panels and at least a five-point selected-model Recall@5 gain over the prior analytic reserve on z_other, with a positive matched right-minus-foreign gap on both. The promotion gate stays 88% on both. Report Recall@1/3/5/10, coverage and scaffold-family uncertainty.

Minimum work is two mmap native formula projections, approximately 0.5m owner/formula pairs with up to three fit scans each, one joint peak projection per batch, and distinct heavy-composition partitions. The previous run used 11.55 CPU-s for 35,755 candidate pairs and 81.8m heavy combinations. Forecast 250–950 CPU-s for streamed detailed features including compilation, with a floor of 130 CPU-s and .55 GiB, and 1.1–2.0 GiB anon at peak. Use four CPUs, 3 GiB cap and zero VRAM. Fit and read need one group index and feature scan plus three compact learners. Forecast 50–150 CPU-s and 1.3–2.2 GiB anon, floor 18 CPU-s and .60 GiB. Use four CPUs, 3.5 GiB cap and zero VRAM independently.

### 2026-11-25 · Replay lineage and reservation projection

CPU 26202 sealed 588,369 recorded-spectrum hypothesis rows and two paired tapes of 61,766 rows each. It scored 546.6 million heavy partitions in 71.45 scoped CPU-s and 31.29 whole-job wall s, with .79 GiB sampled anonymous peak and 2.85 GiB charged peak. CPU 26204 fitted all three registered arms on selection, then stopped before issuing any fixed held tape. Its reserve join kept the temporary incumbent string when appending to the other ranked rows. Project that join to the common signed score schema and add an exact concat fixture. Keep the fit, selection, posterior, and held read frozen. Expect the same selection results and zero extra inference. Use the remaining original four-CPU budget with a 3 GiB cap based on the first measured 1.1 GiB anonymous peak.

The 26205 retry sealed its fixed held ranks. The subsequent read referenced an incorrect diagnosis directory and did not open held labels. Read the unchanged rank tape against the already-bound diagnosis path. One signed rank and truth projection plus the family intervals is the floor. Forecast 2–8 CPU-s and .6–.9 GiB anon, one CPU and 1.5 GiB.

### 2026-11-25 · Results

CPU 26205 selected the full model at 157 rounds on the 1,500 independent selection bags. Selection Recall@5 was 99.33% for the full model, 99.07% for mass/chemistry and 96.33% without fine precursor residuals. At late join, the widened menu covers 199/204 z_np and 523/534 z_other. The all-query denominator includes the missing mass and unavailable formulas.

| Arm | z_np @1 / @5 / @10 (204) | z_other @1 / @5 / @10 (534) |
| --- | ---: | ---: |
| Guarded incumbent | 105 / 105 / 105 | 234 / 234 / 234 |
| Prior 10 ppm graph + reserve | 110 / 159 / 166 | 240 / 406 / 449 |
| 20 ppm mass and chemistry | 119 / 168 / 176 | 321 / 451 / 469 |
| 20 ppm fitted MS2 | 144 / 173 / 177 | 356 / 456 / 474 |
| 20 ppm fitted MS2 with reserve | 119 / 173 / 179 | 242 / 453 / 474 |

The fitted top-five result is 84.8% and 85.4%, short of the 88% gate by seven and 14 queries. The matched foreign contrast at top five is +3.36 and +2.18 points. Spectral evidence improves first rank more substantially, by +13.42 and +10.32 points over the matched foreign spectrum. The fitted model has 26 and 67 in-menu failures at five. Of these, 25 and 49 have ≥3 ppm absolute residual at the recorded median, and the missed-formula medians are 7.16 and 8.59 ppm. This motivates independent fit error-band balancing rather than more formula candidates.

Fitting used 52.98 scoped CPU-s and 1.15 GiB sampled anonymous peak. Late reading used one CPU and zero GPU. [Sealed features](../../data/tmp/c3_formula_fit_20261125/features/manifest.json) · [Calibrated fit](../../data/tmp/c3_formula_fit_20261125/fit/manifest.json) · [Held read](../../data/tmp/c3_formula_fit_20261125/read/read.json)
