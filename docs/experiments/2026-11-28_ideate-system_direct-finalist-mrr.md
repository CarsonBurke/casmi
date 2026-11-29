---
date: 2026-11-28
line: ideate-system
arm: direct-finalist-mrr
status: completed
result: 'Exact PL training raises eligible held W1 expected RR .84509→.86886, but issued Δ vs class-weighted categorical is −.00157 [−.00346,+.00025]. Direct deterministic Δ vs v7-fix W1 +.00083, H1 +.00565, NP500 −.00067.'
topics: neural-ranker, decision-layer-2q, eval-protocol
---

## 2026-11-28 · Prediction before exact expected reciprocal-rank fitting

The [historical key-level LambdaRank experiment](2026-11-23_ranker_iterations-after-xgb-parity.md) lost .0116 with an MRR-weighted pairwise objective and .0047 on its control. An exact objective is inexpensive on K5. Use the same seven standardized evidence scores and incumbent position anchor as the [scalar finalist model](2026-11-28_ideate-system_joint-likelihood-reliability.md). Retain the original same-formula positions, including holes between them. Treat score order under independent unit Gumbel noise as a Plackett–Luce distribution. For each training list calculate exact expected reciprocal rank over all subsets of rival keys appearing before truth. Maximize the class-weighted expectation, starting from the class-weighted categorical fit, with the same ridge and nonnegative coefficients. The rank-determining keys and slots stay fixed. This tests a stochastic training surrogate for the exact issued MRR using a proper posterior fit as the comparator. Test by deterministic ranking of the fitted scores. To separate the metric from training-mix choice, compare unweighted and class-weighted categorical controls on the same folds. Fit only W1 training families and freeze H1/NP500 transfer. No final-panel tuning.

Predict that exact expected-RR optimization beats the class-weighted categorical W1 fit by less than .005 (P=.80), class weighting alone shifts the W1 point estimate by under .005 absolute (P=.75), and the direct arm fails a positive .010 in every panel (P=.85). Kill this objective-only change if its net W1 delta versus the categorical control has a nonpositive lower interval or if either external point delta is negative. Report expected-RR changes, first-place harm and deterministic MRR separately. The training expectation is exact for this fixed stochastic ranking model; it cannot turn a biased posterior into a physical likelihood.

Work floor is the three existing score projections, grouped calculations over <=16 blocker subsets and the small family-held optimizer. Estimate 5–40 CPU-s and .2–.6 GiB; one CPU under a 1.5 GiB priority-2 admission cap. No new scorers, GPU or H2.

## 2026-11-28 · Exact objective versus emitted rankings

| Fit objective | W1 weighted Δ [95%] | H1 issued Δ [95%] | NP500 issued Δ [95%] | W1 first gains / harms |
| --- | ---: | ---: | ---: | ---: |
| Unweighted categorical | +.00288 [+.00033,+.00547] | +.00241 [−.01251,+.01654] | −.00267 [−.00553,−.00050] | 14 / 6 |
| Class-weighted categorical | +.00240 [+.00003,+.00485] | +.00187 [−.01265,+.01516] | −.00267 [−.00553,−.00050] | 12 / 5 |
| Class-weighted exact stochastic RR | +.00083 [−.00049,+.00218] | +.00565 [−.00995,+.02144] | −.00067 [−.00168,0] | 4 / 2 |

All three forecasts held. The W1 direct minus weighted categorical effect is −.00157 [−.00346,+.00025]. The full W1 fit increases the rank-anchor coefficient from 2.058 to 2.793. Expected RR under the fitted score-noise model rises on eligible held W1 lists from .84509 to .86886. The stronger anchor reduces stochastic ordering errors, but largely protects the existing order rather than finding better deterministic comparisons. The deterministic policy therefore realizes a smaller W1 effect even though the training objective reaches a higher held value under its own randomization. The direct arm gives +.00027–.00041 after zero transfer on .20–.27 of absolute C3. The dispersion model and deterministic evaluation define the test; this does not test a model with new evidence or a calibrated exact-key posterior that could be trained with a proper loss and ordered optimally.

A four-key analytic test agrees with full permutation enumeration to 1e-12 and finite-difference gradient to 9.75e-9. MLQ 30008 used .84 scoped CPU-s and .159 GiB peak anon. [Code and analytic check](../../data/tmp/ideate_system_20261128/direct_finalist_mrr.py) · [Signed fold and effect receipt](../../data/tmp/ideate_system_20261128/direct-finalist-mrr.json)

Failure locus: objective. Maximizing reciprocal rank under an arbitrary score-noise distribution rewards sharpness that has no corresponding benefit when the learned scores are sorted deterministically. The evidence required to justify incumbent overrides is unchanged.
