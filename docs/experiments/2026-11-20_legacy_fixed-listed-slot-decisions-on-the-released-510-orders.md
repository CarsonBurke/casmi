---
date: 2026-11-20
line: legacy
arm: fixed-listed-slot-decisions-on-the-released-510-orders
status: legacy
result: fixed listed-slot exchange on 892 positive-weight C2 queries (base RR .70899): raw c2 -.35558, PMI -.58955, W1 alone -.000003 [-.02026,+.02201]; full-judge -.19461, -.48291, -.02959
topics: decision-layer-2q, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18366 at b2b89c7b
---
### Fixed listed-slot decisions on the released .510 orders (2026-11-20)

All 2,750 issued orders reproduced the incumbent and both listed-slot oracle bounds. Only finite-scored listed keys in the blind W1 formula may exchange their existing .510 slots. On 892 positive-weight C2 queries, raw c2 and PMI changed historical C2 RR from .70899 by −.35558 and −.58955. W1 alone changed C2 by −.000003 [−.02026,+.02201]. In the full judge the three changes were −.19461, −.48291 and −.02959. Preserving the first slot reduced losses considerably. The separate insertion-only policy in the previous judge read preserves catalogue order. The five-fold learned arms use this fixed-slot reader for their deployment test. [Predictions and exact action](data/tmp/toys_20261119/astra/challenge_c2_510/placement/PREDICTIONS.md) · [Paired results by source and cell](data/tmp/toys_20261119/astra/challenge_c2_510/placement/base/summary.tsv)

