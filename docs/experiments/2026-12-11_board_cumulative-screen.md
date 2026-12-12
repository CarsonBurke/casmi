---
date: 2026-12-11
line: board
arm: cumulative-screen
status: completed
result: "118 paired contrasts of 40 posterior fits. Threshold 3.44 SE. Six nominal improvements and 43 losses become zero improvements and 12 losses after simultaneous adjustment."
topics: eval-protocol, dev-panels
---

## 2026-12-11 · Prespecified test

[Selection replay](2026-12-11_posterior_selection.md) found a .01 apparent improvement in 45% of resampled menus of 16 equalized fits. The [41-fit leaderboard](2026-12-11_posterior_leaderboard.md) handles one fixed menu. A new call to an isolated paired screen could lose all this history. Test the [cumulative alternative](../ideas/cumulative-family-screen.md). Initialize with all 40 distinct posterior fits vs v32 in the standard condition plus every full and cleared comparison to the matched source_open control. Count identical trials once. Retain 845 owners, 607/238 at .85/.15, using the 581-family closure linking W1 and the development panel. Scores are fixed per owner. Center and studentize the paired family-bootstrap errors and take the .95 quantile of their maximum absolute value across all included contrasts. Expect the widest search to have a critical value above 2.4 and at least one apparent two-sided pointwise signal to include zero after adjustment. Measure covariance-sensitive corrections against a Bonferroni normal approximation. Test invariance of the joint result to order, repeated grading, correlated and reversed contrasts, monotonicity under added contenders, ties at zero variance, and refusal on changed releases or roster.

Apply the same draws to verified v33 panel comparisons and masked end-to-end comparisons, including alternate valid controls. Retain the per-group paired readouts. This estimates fluctuations for the reported menu of fixed predictions only. It cannot measure unregistered trials, adaptively engineered features, label leakage, domain shift or external score precision. No reserved or new model scores.

Analytic minimum one read of already generated fit outputs (~.11 GiB compressed plus slot metadata), about 1.1 billion multiply-adds to grade 118 correlated contrasts in two class strata with 8,192 common draws. Floor ~3 CPU-s and .6 GiB working set for imports and one streamed study. Estimate 8–30 CPU-s (.009 CPU-h), 1.8 GiB RSS with mappings, 4G cap/2 CPUs and 72s under cpujob. Tiny fixtures including temporary isolated journals ~4–10 CPU-s with pytest import, 3G/2 CPUs, 38s. 0 GPU-s. Only combined membership, per-contrast summaries and resampled maxima are persistent.

### 2026-12-11 · Paired screen integration

36300 loaded 41 sealed fits, 40 distinct. Six positive and 43 negative contrasts met an ordinary two-sided 1.96 SE threshold. At 3.439987 SE for the full menu no positive and 12 negative contrasts remained. Bonferroni-normal gives 3.524846. Initialization digest a53bf294…79e69, 131,356 bytes. 4.202 CPU-s and .917 GiB RSS. The co-movement of the registered score changes reduces the threshold only slightly in this archive. The 118 tests include 40 comparisons to v32 and 39 comparable contrasts under each prior treatment vs source_open. Conditional estimates do not adjust for training and feature choice.

36316 caught test indentation at collection, 36317 passed 71 corrected tests. 36329 passed 18 independent checks including draw-for-draw agreement across 1,025 resamples, simultaneous writers, deletion, stale seed and altered membership. Include direct historical anchor contrasts in the panel ledger after that review. Record full, cleared, physical and all three historical references in ranker comparisons, and RR changes in raw replay. Keep raw reach, prior interactions and slices diagnostic. Re-read with python -m casmi.eval.cumulative for updated intervals. A rollback of all files to a mutually consistent snapshot cannot be identified without an independent receipt.
