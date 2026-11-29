---
date: 2026-11-28
line: ideate-system
arm: joint-likelihood-reliability
status: completed
result: 'Of 196 uncovered W1 misranks, 58 are outside 25, 76 outside formula K5, 62 missing reader support. Conditional PoE Δ W1 +.00227, H1 +.00473, NP500 −.00073; versus scalar W1 −.00061 [−.00214,.00092]. The 2:1 override gives +.00062, −.00015, +.00094.'
topics: neural-ranker, forward-model, eval-protocol, decision-layer-2q
---

## 2026-11-28 · Predictions before the overlap and held fit

The [seven-expert replay](2026-11-28_ideate-system_joint-likelihood-finalists.md) finds 115 exact K5 recoveries and 153 covered out of 349 W1 same-formula losses. Attribute the other 196 to an issued truth outside rank 25, a truth outside the first five of its formula, or missing reader support at fixed K5, in that order. Report what number could cross 40% by completing existing K5 support, without granting credit to candidates outside that decision. Forecast missing literal support is the largest single source (P=.70) and at least 40 rank-25 losses are outside the first 25 (P=.45). A label-aware support bound is a capacity diagnostic.

The fixed temperature product demoted 190 correct W1 firsts. Candidate-by-candidate reliability might combine complementary physics without taking every reader's claim at face value. Fit a small linear-in-features listwise model with query-dependent weights. Use the existing digested finalist tape and identical W1 family split. Fit exclusively on W1, score fixed H1/NP500 transfers with no recalibration. Keep source evidence on matched raw drawings, preserve each formula's native positions and leave unsupported groups alone. Compare (1) recalibrated incumbent anchor plus base seven scalar source scores and (2) a conditional model adding each reader score times whether that reader's highest key is the native leader, and whether its score gaps discriminate uniformly or only at the head. Include a candidate consensus count grouped by lineage: Forward/CasReadout, Physics v5/v6/v8, E2E, TreeCross. Account for group missingness by each source being all-present or all-absent. Use held-fold median group dispersion for scaling. Use one fixed quadratic penalty on coefficients. The anchor stays nonnegative. Prespecify a cautious override that takes the conditional ordering only if its top proposed key has at least 2:1 odds over the native first across the fixed group. It otherwise holds the entire group. Fit optimizes categorical log loss. Gate reads full paired MRR, first-place gains and harms, and the conditional-versus-scalar difference.

Predict the conditional model adds less than +.005 over the scalar model on W1 (P=.75), the fixed override loses less gross W1 first-place accuracy than full conditional deployment (P=.80), and neither treatment has a simultaneously positive .01 point delta on W1, H1 and NP500 (P=.90). Kill application of this learned reliability gate if there is no positive external transfer or the complete W1 weighted lower interval is nonpositive. A positive result still requires a signed wrong-acquisition control. The exact source group consensus overlaps physical mechanisms and may overcount evidence.

CPU minimum one projection of three narrow cached finalist tapes, five family-held plus all-W1 fits for two small listwise models, and one clustered read. Estimate 1–15 CPU-s and .15–.5 GiB, one thread. No GPU or H2.

## 2026-11-28 · Held replay

| Incumbent comparator | Total same-formula misranks | Truth outside 25 | Truth outside formula K5 | Missing reader support | Covered |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 held native Stage 2 | 349 | 58 | 76 | 62 | 153 |
| H1 exact issued | 51 | 0 | 19 | 14 | 18 |
| NP500 exact issued | 94 | 0 | 16 | 65 | 13 |

An additional 25 of the 62 W1 missing-reader lists would need a correct specialist to meet the 40% K5 gate. Even perfect extra scoring could only lift the exact K5 oracle to 177/349, .507. Widening could access some of the 76 lost by the formula cap, but adds rivals that can defeat a previously correct specialist. No bound here assumes random missingness. The forecast that missing scores dominate missed W1 coverage failed. The outside-25 forecast held.

| Fixed policy | W1 weighted Δ [95%] | H1 issued Δ [95%] | NP500 issued Δ [95%] | W1 first gains / harms |
| --- | ---: | ---: | ---: | ---: |
| Scalar anchor | +.00288 [+.00033,+.00547] | +.00241 [−.01251,+.01654] | −.00267 [−.00553,−.00050] | 14 / 6 |
| Conditional listwise combiner | +.00227 [+.00019,+.00449] | +.00473 [−.01504,+.02329] | −.00073 [−.00314,+.00204] | 9 / 4 |
| Conditional with 2:1 override odds | +.00062 [−.00031,+.00168] | −.00015 [−.01855,+.01678] | +.00094 [−.00018,+.00302] | 3 / 1 |

Direct W1 conditional minus scalar is −.00061 [−.00214,+.00092]. It also worsens log loss on every panel, W1 .514→.519, H1 1.039→1.105 and NP500 1.005→1.028. Conditional W1 effect is +.00164–.00180 after zeroing the .20–.27 genuine absence share. All three fit forecasts held. The cautious policy saves three wrong first moves relative to the full conditional fit but forgoes six first-place gains. It changes RR on just five W1 owners. The residual likelihood case remains below +.01. I put under 10% on this class of source-agreement features recovering that amount on the board. No fixed-finalist wrong-view replay or new scoring was run. [Code](../../data/tmp/ideate_system_20261128/joint_reliability.py) · [Bound metrics and fit coefficients](../../data/tmp/ideate_system_20261128/joint-reliability.json)

Failure locus: inputs. Internal confidence, agreement with the incumbent and score concentration help describe disagreement. They do not supply an independent observation of which candidate should win.
