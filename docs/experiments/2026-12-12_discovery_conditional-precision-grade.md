---
date: 2026-12-12
line: discovery
arm: conditional-precision-grade
status: completed
result: "40255/57 stability−quality −.000388 [−.001763,+.000988] on 18,038 and −.001753 [−.008200,+.004694] on 845. Stability−erased +.003719 supplied. Conditional scaling helps supplied NLL and hurts historical single-group NLL."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct
code: scripts/discovery/event_grade.py, scripts/discovery/conditional_precision_grade.py
scratch: data/tmp/discovery_event_grade_20261212/conditional_precision/
---

## 2026-12-12 · Does the learned power improve confidence in the correct direction?

Search for conditional-precision, scan-mean and cross-formula-grade located [training design](2026-12-12_discovery_conditional-precision.md), [40119/20 controls](2026-12-12_discovery_scan-mean-grade.md) and [39933 inventory counts](2026-12-12_discovery_cross-formula-grade.md). Reuse [event grade](../../scripts/discovery/event_grade.py) on supplied 18,038 and historical 845. Primary stability−quality. Compare shared and separate powers, stability with powers erased and with the formula power substituted. Fixed outside odds and identical additive chemical increments for both offset sets. The supplied path applies one conditional power to each complete menu. Receiver has one formula per query. Historical has 759 heterogeneous menus. Applying a single within-formula power there is a restricted diagnostic. The full two-level exposure policy has a separate evaluation.

Predict supplied joint .784 vs .782008 for 39963 quality. Aim to determine whether confidence explains changes relative to the frozen untempered branch or training changed the ordering. Subtract frozen transfer offsets and remove common per-owner shifts. Confirm stability and exchanged increments are positive multiples of erased on informative menus. Recover each power without labels by projection. Only after validating this relationship, test the signed conditional NLL derivative at the erased prediction along the observed change. Predict more than half of nonzero derivatives point toward stability, weaker agreement on historical mixed menus. Distinguish changes due to retraining vs power alone. No fitted post-hoc multipliers or new candidate scores, no protected data.

Per-role cpujob 2 CPUs 4 GiB 53s primary. Estimate 14–21 CPU-s, 3.1 GiB RSS, 1.25 anonymous vs 40014/16 15.29/14.13 CPU-s 2.92/2.41 GiB RSS 1.14/1.02 anonymous plus two arms. Supplement 2 CPUs 4 GiB cap 39s per role, 11–16 CPU-s 2.6 GiB RSS 1.1 anonymous vs 40148/49 11–12s and 1.69/2.46 RSS. Single-file fixtures 2 CPUs 3 GiB 25s, 5–7 CPU-s .6 GiB anonymous vs 40147. No GPU work or new persistent arrays.

### 2026-12-12 · 40197 numerical checks

[Three checks](../../tests/test_discovery_conditional_precision_grade.py) passed in 3.93s, .55 GiB anonymous. Projection recovers known positive powers within rounding uncertainty, rejects rotations and negative scaling, and directional derivatives bracket the measured loss change. The [supplied adapter](../../scripts/discovery/conditional_precision_issue.py) replaces the formula axis with a single active group. This forces the between-group spread features to zero. Exchange therefore measures the learned acquisition component of the formula power, excluding its between-formula contrast response.

[Endpoint audit](../../scripts/discovery/conditional_precision_grade.py). Use the two centered chemical vectors at fixed weights to bracket their common multiplier from FP32 rounding on the two final sums and multiplication. Exclude unresolved and wider-than-1% ratio intervals from power summaries. Directional NLL panels require an interval wholly above or below one, the answer and a rival. Dot the actual logit change with each endpoint's softmax minus the target indicator. Negative at erasure means this direction initially helps. Negative at the fitted output means further movement locally helps. Exact log loss differences must lie between these derivatives. Misses still count in the primary score. No estimate changes any issued decision.

### 2026-12-12 · 40255/57 ranking and confidence

40227 fit, 40241 issues. RR through 25. Historical RR uses .85 members and .15 masked C3. Joint uses catalogue offsets. Unweighted NLL. Paired family 95% simultaneous limits across fourteen contrasts in each role.

| Arm | Supplied | Joint | Historical | Joint | Supplied NLL | Historical NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quality | .744377 | .782008 | .277037 | .555703 | 1.09880 | 3.90058 |
| Shared | .744358 | .782311 | .278033 | .556841 | 1.09458 | 3.89873 |
| Separate | .744833 | .782636 | .276961 | .559794 | 1.09313 | 3.94769 |
| Stability | .743990 | .782251 | .275285 | .557770 | 1.09523 | 3.91434 |
| Erased | .740270 | .778705 | .271729 | .559958 | 1.10296 | 3.83327 |
| Exchange | .739020 | .777847 | .268725 | .562031 | 1.10750 | 3.79480 |

Stability−quality −.000388 [−.001763,+.000988] on supplied and −.001753 [−.008200,+.004694] historical, joint +.000243 [−.000991,+.001478] and +.002068 [−.004049,+.008184]. The joint forecast .784 is above the supplied upper limit relative to quality. Separate−quality +.000456 [−.000877,+.001790] supplied, +.000628 [−.000585,+.001840] joint. Stability−erased +.003719 [+.001953,+.005486] with 250 firsts rescued and 162 lost. Stability−exchange +.004970 [+.003019,+.006921]. Power helps at fixed weights, while the fitted power model and the simpler quality refit are close.

### 2026-12-12 · 40264/65 inverse scale check

All three signed comparisons used the same menu and frozen offsets. The replayed quality arm differed numerically from 39983 by at most .00988/.00252 supplied/historical, with zero answer, first or paid-prefix changes on either offset set. The common-power bracket identified 18,030/845 menus with maximum orthogonal residual .0000170/.0000134. Stability median power 1.444/1.215 and exchange .935/.899. Opposite directions in 88.2%/92.5%. Among menus with a truth, rival and unambiguous direction, 16,772 of 16,843 supplied and 744 of 792 historical increase chemistry weight under stability.

| Informative menus | Power | NLL derivative at erasure | NLL change | NLL derivative at issued | Fraction improving |
| --- | --- | ---: | ---: | ---: | ---: |
| Supplied | Stability | −.03174 | −.00828 | +.01002 | .7476 |
| Supplied | Exchange | +.00354 | +.00486 | +.00631 | .2842 |
| Historical | Stability | +.06436 | +.08650 | +.10515 | .4697 |
| Historical | Exchange | −.04695 | −.04104 | −.03455 | .5139 |

At erasure 76.71% of supplied and 49.12% historical stability directions pointed toward lower loss. The supplied average crosses a minimum along this path even though only 3.76% of individual paths cross one. Large errors can outweigh many correctly sharpened answers. Historical joint NLL changes +.05767 vs erasure under stability and −.01988 under exchange. The mixed historical experiment holds all options in a single conditional group. Transferring these magnitudes to the full two-level policy would require another comparison.

40255/57 receipts 42dcaf6e and 2280c7d9. CPU-s 13.74/12.82, RSS 2.99/2.47 GiB, anonymous 1.16/1.00. 40264/65 CPU-s 11.76/11.80, RSS 1.49/2.41 GiB, anonymous 1.05/1.02.
