---
date: 2026-11-28
line: specworld
arm: lattice-hard-rivals
status: completed
result: "Among 1,089 W1 v7 same-formula losses, 8.36% [6.71, 10.00] reuse the v6 top decoy; 26.08% [23.40, 28.81] were among the v6 top five. Forward-v4.0 rejects the v7 top in 83.10% [80.90, 85.33] and strictly wins the complete bag in 31.86% [29.22, 34.64]."
---

## 2026-11-28: lattice-hard-rivals (specworld)


Test why additional average same-formula separation in the [v7 fit](2026-11-28_specworld_physics-v7-reachable-listwise.md) seldom beats the
top rival. Use the signed W1 disjoint scores for the same 1,181 bags
with a true formula, truth drawing and at least one same-formula rival.
Predict that many top v7 decoys also topped v6 and that Forward-v4.0
rejects a majority of these individual v7 outrankers. Compare signed
truth-minus-rival margins, canonical tie policy, and 5,000 paired
formula bootstrap resamples. This tests score order on one fixed roster.
It cannot establish which fragments explain the remaining differences.
No model or GPU run. Floor is two projected row-table reads plus the
grouped comparison. Budget under 10 CPU-s and 1 GiB anon.

### Sealed result

V7 is strictly outranked on 1,089 of the 1,181 competitive bags under
the canonical score tolerance. These losses span 1,037 truth formulas.

| Conditional on a v7 loss | Fraction | 95% formula interval |
|---|---:|---:|
| Same highest-scoring rival in v6 | 8.36% | [6.71%, 10.00%] |
| V7's highest rival was among v6's top five rivals | 26.08% | [23.40%, 28.81%] |
| Forward-v4.0 ranks the truth above v7's highest rival | 83.10% | [80.90%, 85.33%] |
| Forward-v4.0 strictly wins the complete same-formula bag | 31.86% | [29.22%, 34.64%] |

V4's average truth margin against v7's highest rival is +.39398
log-likelihood units per acquisition [.35030, .43862]. V4 also loses
to at least one candidate in 67.86% of these bags. A frozen v6 top-rival
cache would miss most v7 top rivals. A follow-up with same-formula
hard negatives should refresh within the fit embargo against the
current model, then test whether the loss tracks the new highest-scoring
rivals. This score read leaves motif-specific causes and the effect of
refreshing unresolved. H2 stayed sealed.

[Signed audit](../../data/tmp/specworld_physics_v7_20261128/strongest-rivals/detail.json).
