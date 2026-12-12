# Public score frontier · 2026-12-11

**At 15% absent weight, .700 requires member improvement even with perfect absent answers.**
At 25%, absent answers alone could suffice only if their starting mean was at most .316.
With absent improvement capped at +.30, both targets require member gains at all three weights.

Use the [displayed v13 score](../release-audit-2026-12-11.md) as an illustrative exact
B = .529. Stress posterior uncertainty with three hypothetical absent weights w from the
[prior target arithmetic](../experiments/2026-12-11_board_target-score.md).
Each row allows its own unknown baseline split. No posterior probabilities or transfer fit.

| w | T | ΔA alone | Eligible A₀ | ΔM if ΔA ≤ .30 | ΔM if A₁ = 1 | M₁ if A₁ = .30 |
|---:|---:|---:|---:|---:|---:|---:|
| 15% | 0.65 | 0.8067 | 0.0000–0.1933 | 0.0894–0.1424 | 0.0000–0.1424 | 0.7118 |
| 15% | 0.70 | 1.1400 | impossible | 0.1482–0.2012 | 0.0247–0.2012 | 0.7706 |
| 25% | 0.65 | 0.4840 | 0.0000–0.5160 | 0.0613–0.1613 | 0.0000–0.1613 | 0.7667 |
| 25% | 0.70 | 0.6840 | 0.0000–0.3160 | 0.1280–0.2280 | 0.0000–0.2280 | 0.8333 |
| 39% | 0.65 | 0.3103 | 0.0000–0.6897 | 0.0066–0.1984 | 0.0000–0.1984 | 0.8738 |
| 39% | 0.70 | 0.4385 | 0.0000–0.5615 | 0.0885–0.2803 | 0.0000–0.2803 | 0.9557 |

M and A are catalogue member and absent mean [expected RR@25](../validation.md), including
misses, on fixed truth groups regardless of proposal route. Subscripts 0 and 1 denote baseline
and final. Intervals span possible **minimum** nonnegative member gains across baseline splits.
The last column fixes a final score instead of a gain. Values rounded to four decimals.
Regenerate with `python -m scripts.discovery.score_frontier`.

## Why the bounds are sharp

- Score S = (1−w)M + wA. At target T, M₁ ≥ (T−wA₁)/(1−w). Any member regression increases
  the absent gain needed by (1−w)/w times that regression.
- B and unit bounds give max(0,(B+w−1)/w) ≤ A₀ ≤ min(1,B/w), here [0,1].
  With M fixed, ΔA ≥ (T−B)/w, feasible exactly when A₀ ≤ 1−(T−B)/w.
- For absent gain cap c, minimum ΔM = max(0,(T−B−w min(c,1−A₀))/(1−w)).
  This increases weakly with A₀. Both extremes occur by setting A₀ to its respective endpoint,
  solving for M₀ and using available absent gain first. Every such mean can mix rank-one
  hits and misses in a continuous population. Finite rosters and coupled model errors can
  narrow feasibility. The .30 cap is an illustrative constraint.

For either group, write score = rq with r the chance the scoring slate contains the truth key
and q mean RR@25 among those reached (zero credit below rank 25). Then
Δscore = q₀Δr + r₀Δq + ΔrΔq. Changing (.40,.30) to (.60,.50) gives +.18, including +.04
interaction. The final .30 yields the last column. At w = .25 and T = .70, even .90 member
reach requires member q ≥ .9259. Changing reach can change the difficulty of reached cases.

On 845 development owners at .85/.15, [Direct](../experiments/2026-12-11_board_loss-atlas.md)
attributed .13562 loss to same-formula ordering. [190 strict cross-channel duels](../experiments/2026-12-11_v33_response-transfer.md)
cost .02567 mixed RR, and the [corrected strict slate pool](../experiments/2026-12-11_v34_slate-judge.md)
lost .014456 against Direct. None identifies public reach, ordering or recoverable credit.
