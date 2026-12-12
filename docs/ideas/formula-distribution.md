---
idea: formula-distribution
title: Formula as a distribution
status: open
since: 2026-11-09
pitch: carry the top formulas with probabilities through generation and ranking instead of committing to one
topics: formula-adduct
---

# Formula as a distribution

## Claim

**Formula as a distribution.** A wrong formula loses the query outright. Carry the top formulas with
probabilities through generation and ranking instead of one.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: Raw H1 formula posterior and held width

The [formula-picker read](../experiments/2026-11-28_ranker-union_formula-picker.md) covers all
154 H1 truths in the native 20 ppm menu. The fitted MS2 posterior moves from .6948 at one
to .9221 at three and .9805 at five. The archived legacy first formula reaches .9740.
Top five changes formula reach by +.00649 [−.01935,+.03378] and has yet to be tested
within a fixed total structure budget.

Failure locus: objective. Within-menu rank, rather than chemical formula coverage,
limits the measured top-three branch.

### 2026-11-28: Five-formula V7 at equal per-query cap

[Joint H1 proposal](../experiments/2026-11-28_ranker-union_joint-formula-slate.md)
gains one true formula across 154 queries. At K128, posterior-aware allocation
recovers .63636 structures against .69481 for the legacy-first formula
(−.05844 [−.10494,−.01351]). At K512 the paired delta is −.01299 [−.04516,+.01370].
The round-robin alternative uses more slots on competing formulas and loses more
truths. Both policies use an ordinal allocation across the formula lanes.

Failure locus: implementation. These allocation rules trade within-formula list
depth for formula coverage and fail to convert the added hypotheses to proposal gains.

### 2026-11-28: Prefix-normalized score merge

The [separate score read](../experiments/2026-11-28_ranker-union_joint-formula-slate.md#score-merge-result)
uses the same H1 formula offers and V7 scores. Combining log formula probability with
within-formula log softmax reaches .64286 at K128 and .80519 at K512. The paired differences
from legacy-first V7 are −.05195 [−.09617,−.01282] and −.02597 [−.06369,+.00676].

Failure locus: implementation. Score averaging with a borrowed temperature and
prefix normalization still spends candidate budget on less useful formulas.

### 2026-11-28: Strict wrong-formula rival oracle

Perfect removal of strictly higher wrong-formula keys adds .00493 on the archived class-weighted W1 slate and .00440 on H1 K128. The truth formula adds .00149 of potential W1 rank-one rescue beyond four supported lanes at K128 per formula after the C3 catalogue mask. This localizes the low ceiling of late formula filtering and of a fifth oracle lane on these tapes. [Oracle reduction](../experiments/2026-11-28_ideate-system_tape-headroom.md)

Failure locus: inputs

### 2026-12-11: Share blind V5 memory across additional compositions

[37728](../experiments/2026-12-11_discovery_open-formula-score.md) scored 6,057 synthetic compositions using conditional log probabilities and an optional carbon and hydrogen prefix bound. Both methods selected the same seven extras. A deliberately concentrated head required 1,644 full tails and a diffuse head required all 6,057. This tests score computation and pruning. No trained probabilities, draw allocation or final ranks were evaluated.

Failure locus: implementation
