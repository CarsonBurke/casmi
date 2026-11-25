---
date: 2026-11-25
line: c3-iterate
arm: formula-full-window-competition
status: completed
result: "Window-relative linear-intensity MS2 reaches 176/204 z_np and 450/534 z_other at five. Reserving the incumbent gives 178/204 and 446/534. Both miss 88%."
topics: formula-adduct, spectrum-density, shortlist, eval-protocol
code: src/casmi/generate/formula_competition.py, scripts/editsearch/c3_formula_fit_features.py
scratch: data/tmp/c3_formula_fit_20261125/competition
---

## 2026-11-25 · Identify peaks that distinguish formula hypotheses

The [fitted 20 ppm ranker](2026-11-25_c3-iterate_formula-posterior.md) reaches 173/204 and 456/534 at five. Its native menu covers 199/204 and 523/534. In the 26 and 67 in-menu misses, 25 and 49 truth formulas have at least 3 ppm recorded residual. [Error balancing](2026-11-25_c3-iterate_formula-error-balance.md), [shared mass-axis shifts](2026-11-25_c3-iterate_formula-shared-drift.md), [posterior mixtures](2026-11-25_c3-iterate_formula-posterior-mixture.md) and [retained precursor centroids](2026-11-25_c3-iterate_formula-precursor-peak.md) have not supplied the remaining signal. Test whether observed strong peaks discriminate a candidate against its whole formula window.

Use exactly the same 20 ppm candidate tape and key-, series- and copy-disjoint fit and selection roles. Preserve all base features and physical peak assignments. At each peak compute the strongest rival likelihood and the number of formulas with signal above the local uniform background. Accumulate unique intensity wins, positive and negative log-likelihood gaps, rare support, total veto and maximum veto. Veto evidence combines strong support from a rival with no candidate match. All six summaries use linear observed intensity and average across readable scans. The same ion likelihood is read once from the candidate's neutral-loss graph. Compute the full window before aggregating. The source and magnitude of the precursor residual are untouched. Repeat per matched foreign view with the same candidates and weighting.

Reuse the unchanged mass/chemistry control. Refit the full and no-direct-precursor-residual models against the same independent selection metric. Seal before joining clean-z truth. Predict 3–10 net z_np and 6–20 net z_other hits over the first fitted spectral model at five and a positive matched right-minus-foreign gap. The gate remains ≥88% at five on both panels (180 and 470 truths). Read matched controls and all denominators.

The minimum is one spectrum likelihood pass over 546.6 million heavy-element partitions plus a contiguous per-window reduction, and two supervised objective evaluations from the sealed tape. Predict 85–160 CPU-s feature work (floor 75), 35–95 CPU-s fit and read (floor 25) and <1.9 GiB peak anonymous. Four CPUs, 3.5 GiB and zero VRAM. Use a four-minute through-cpujob cap and measure cold fixture compilation separately.

## 2026-11-25 · Full clean-z read

CPU job 26218 sealed the producer, model and late read. It used 173.95 CPU-s and 133.03 wall-s, with a 1.23 GiB anonymous peak and zero VRAM. MemoryHigh reclaimed file pages while the anonymous peak stayed under forecast. The feature stage scored 588,369 right-spectrum hypotheses and 61,766 in each matched view. The unchanged precursor/chemistry control was reused. Fit selection picked the full model at 208 rounds, with Recall@5 .996 on 1,500 independently held selection owners.

| Issuance policy | z_np Recall@1 | z_np Recall@5 | z_np Recall@10 | z_other Recall@1 | z_other Recall@5 | z_other Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fitted precursor and chemistry | 119 | 168 | 176 | 321 | 451 | 469 |
| First fitted MS2 | 144 | 173 | 177 | 356 | 456 | 474 |
| Window-relative linear intensity | 145 | 176 | 180 | 374 | 450 | 477 |
| Window-relative, incumbent reserved | 119 | 178 | 181 | 241 | 446 | 477 |

At five, the new fitted model gains five and loses two z_np truths for +1.47 percentage points relative to the first fitted MS2 model (95% family CI −1.41 to +5.51). It gains four and loses ten z_other truths for −1.12 points (−2.62 to +0.18). The registered window-wide fit misses the threshold on both. The matched right-minus-foreign contrast is 127/149 vs 119/149 z_np at five (+5.37 points, CI +2.07 to +9.45) and 431/504 vs 425/504 z_other (+1.19 points, CI −0.37 to +2.63). At rank one the same gaps are +12.75 and +11.51 points. Stronger contrast and better rank-one or rank-ten results can coincide with lower fixed-budget recall.

The previous guarded 30 ppm bounded decomposition and the native 20 ppm index have complementary coverage. Their union contains 202/204 z_np and 532/534 z_other truths. It adds three and nine exact formula hypotheses to 20 ppm. The open 30 ppm nearest-mass rank already places zero and one of those additions within five. Recovering every added formula, while preserving every existing success, would yield 176/204 and 465/534 over the first fitted top-five result. Wider enumeration alone cannot reach the registered gate.

Receipts are in `data/tmp/c3_formula_fit_20261125/competition/{features,fit}/manifest.json` and `competition/read/{read.json,per-query.parquet}`. The open-menu overlap joins the first fit's `read/per-query.parquet` to `data/tmp/c3_formula_20261125/decomposition/read-bounded/per-query.parquet` by qid. This repeated held panel is a diagnosis. No cross-panel deployment policy was selected from it.

## 2026-11-25 · Ignore singleton windows in competition

The reducer now emits zeros when a formula has no competitor. The recorded run treated a singleton as competing against the zero signal background. Singleton groups are excluded from fitting and have a fixed held rank and posterior. The correction changes their feature values without changing the read's rank or recall interpretation.
