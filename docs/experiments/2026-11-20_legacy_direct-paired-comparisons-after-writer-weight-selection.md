---
date: 2026-11-20
line: legacy
arm: direct-paired-comparisons-after-writer-weight-selection
status: legacy
result: 1,750 queries: listwise minus MLE -.01335 [-.02862,-.00047] (C2 +.00622, C3 -.03661); vs retuned FP32/64 arm MLE +.00334, listwise -.01002 (CIs span zero); all trail BF16/118 .510
topics: neural-ranker, training-recipe
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20852 at b2b89c7b
---
### 2026-11-20 · Direct paired comparisons after writer-weight selection

With frozen five-fold calibration choices on 1,750 positive-weight queries, listwise minus MLE was −.01335 [−.02862,−.00047] overall, +.00622 [−.00500,+.01888] on C2 and −.03661 [−.06988,−.01334] on C3. At fixed weight 2 the C3 difference was −.00711. Against the equally retuned untouched FP32/64 arm, aggregate MLE and listwise differences were +.00334 and −.01002, both intervals spanning zero. All three trail the BF16/118 .510 policy. Intervals resample formulas holding the estimated weight choices fixed. All arms place existing candidates. [Paired intervals and inputs](data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/retuned/receipt.json)

