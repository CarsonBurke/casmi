---
date: 2026-11-28
line: specworld
arm: physics-v6-structure-spread
status: completed
result: "W1 same-formula per-acquisition within/between score variance .0535 vs Forward-v4.0 .3275. Truth beats 69.77% vs 88.27% of decoys. Conditional MRR@25 .11497 vs .45740, random .04191. Nonzero structure signal with weak top-end discrimination."
---

## 2026-11-28: physics-v6-structure-spread (specworld)


Test whether the lattice's low ranking skill reflects weak same-formula
candidate spread or large score differences that point in the wrong
direction. Predict much lower within-bag to between-bag variance than
Forward-v4.0 and chance-like truth rank. Use the already sealed pass-11
replay on W1 disjoint, NP500 table and K128, and H1 K128. Use one
best-scoring drawing per metric key and only the true formula in bags
with a truth and a rival. Each bag gets equal weight. Report variance
of raw bag sums and acquisition-normalized scores. Compare the truth
to mean and best decoy, pairwise ordering, and exact expected-tie
MRR@25 against the all-tied random rank at each observed slate width.
Use 5,000 paired formula resamples for means. No retraining or GPU
replay. Floor is a few projected parquet column reads and the
per-formula reduction, with 1–10 CPU-s and under 1 GiB anon expected.

### Sealed checkpoint read

| Competitive scope | Bags | Within / between variance, v6 / v4 | Truth − mean decoy, v6 / v4 | Truth − best decoy, v6 / v4 | Decoys beaten, v6 / v4 |
|---|---:|---:|---:|---:|---:|
| W1 disjoint | 1,181 | .05348 / .32753 | +.19716 / +1.11986 | −.19053 / −.09111 | 69.84% / 88.29% |
| NP500 table | 470 | .03384 / .21552 | +.27631 / +1.37168 | −.12954 / +.17164 | 74.75% / 88.10% |
| NP500 K128 | 475 | .04116 / .24401 | +.32222 / +1.51070 | −.13868 / +.16243 | 76.21% / 89.16% |
| H1 K128 | 126 | .01552 / .06271 | +.07872 / +.56752 | −.20250 / −.07815 | 58.12% / 82.60% |

Variances and gaps above use per-acquisition likelihood. The W1
bag-sum ratios were .04434 and .26861. Its mean truth-minus-mean-decoy
intervals are [.18143, .21362] for v6 and [1.06109, 1.17895] for v4.
Conditional MRR@25 is .11493 v6 and .45737 v4, with .04191 random.
The v6 excess over random is +.07302 [.06085, .08553].
H1 conditional MRR@25 is .07141 v6 and .26429 v4, with .03976
random. Its v6 excess over random is +.03165 [.00107, .06746].
Every row conditions on a truth-formula rival and an available
truth. The registered all-query scores answer a different question.

Same-formula structure already enters the score. Its spread relative to
query-level shifts is much smaller in v6, and the truth frequently
loses to the strongest rival despite beating many of the others.
A graph-feasible emission route and same-formula listwise loss target
that observed weakness directly. This diagnostic does not identify
which part of the current network supplies the weak signal.

[Signed diagnostic](../../data/tmp/specworld_physics_v6_20261128/structure-spread/report.json).

### 2026-11-28: Canonical score tie correction

The first reduction treated only exactly equal floating-point scores
as ties. Recompute ranks and pairwise accuracy using the repository
tolerance on raw bag sums. The variance and signed score gaps are
unchanged. W1 conditional MRR becomes .11497 for v6 and .45740 for
Forward-v4.0. V6's excess over random is +.07306 [.06099, .08559] and
pairwise accuracy is 69.77% versus 88.27%.
[Corrected read](../../data/tmp/specworld_physics_v6_20261128/structure-spread/metric-ties.json).
