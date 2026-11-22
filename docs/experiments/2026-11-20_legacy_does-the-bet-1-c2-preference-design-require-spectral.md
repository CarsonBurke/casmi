---
date: 2026-11-20
line: legacy
arm: does-the-bet-1-c2-preference-design-require-spectral
status: completed
result: TRAIN positives never appear among 30,833 rival rows so one key lookup ranks all perfectly; on 75 historical C2 pairs joint accuracy .957 full-peak, .944 64-peak, .889 for both MLE and listwise; full .510 listwise -.00604
topics: shortcut-leakage, training-recipe, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18414 at b2b89c7b
---
### 2026-11-20 · Does the bet-1 C2 preference design require spectral evidence? · completed

The actual 1,024 TRAIN queries had 1,024 distinct formulas and no positive identity appeared among any of the 30,833 rival rows. One binary TRAIN-key lookup perfectly ranks every positive. The guarded registry supports 1,694 same-formula pairs on 596 fit formulas and 255 pairs on 116 control formulas under strict acquisition matching. An existing-score read on 75 historical C2 pairs with both literal structures present on both queries gave formula-weighted joint assignment accuracy .95679 for the original full-peak checkpoint, .94444 for the 64-peak original, and .88889 for both the matched MLE and listwise fits. MLE and listwise differed by zero [−.05556,+.05556] here. The comparison describes selected two-structure contests. The full .510 listwise placement remained −.00604 versus the released ranking. [Training design proof](data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/order.json) · [Matched acquisition supply](data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/supply.json) · [Four-score experiment](data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/crossed.json)

