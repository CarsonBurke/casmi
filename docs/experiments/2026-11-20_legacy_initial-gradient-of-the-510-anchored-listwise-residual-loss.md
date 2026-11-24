---
date: 2026-11-20
line: legacy
arm: initial-gradient-of-the-510-anchored-listwise-residual-loss
status: legacy
result: CPU derivative at zero correction: the 24 C2 truths below rank 25 get 81.5% of the listwise gradient but hold 10.6% uniform / 24.9% native-weighted oracle gain; 137 repairable rank-two truths get 1.78%
topics: training-recipe, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18378 at b2b89c7b
---
### Initial gradient of the .510-anchored listwise residual loss (2026-11-20, CPU)

At zero correction to the released .510 orders, the pair-score gradient toward promoting a truth is proportional to its normalized swap utility times the truth rank divided by the sum of the two candidate ranks. Across 332 movable C2 truths with room to improve, the 24 initially below rank 25 receive 81.5% of this gradient and hold 10.6% of the uniform or 24.9% of the native-weighted oracle gain. The 137 repairable rank-two truths receive 1.78% against 30.4% uniform or 17.1% weighted opportunity. These are score-space derivatives of the initial model, not fitted outcomes. The suggested prospective diagnostic is .510-relative placement by initial truth rank, including regressions at rank one. [Input bindings and measured gradient shares](data/tmp/toys_20261119/astra/challenge_c2_510/placement/residual/result.json)

