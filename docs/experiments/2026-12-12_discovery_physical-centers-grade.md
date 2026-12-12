---
date: 2026-12-12
line: discovery
arm: physical-centers-grade
status: completed
result: "40419/20 physical−width −.000654 [−.001761,+.000454] supplied and +.001022 [−.004835,+.006879] historical. Historical conditional NLL −.02312, of which −.01826 from rank changes. Fitted width costs +.01171 historical, chiefly spacing."
topics: architecture, inverse, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/physical_centers_grade.py
scratch: data/tmp/discovery_event_grade_20261212/physical_centers/
---

## 2026-12-12 · Can a physical measurement objective improve the order of plausible structures?

Records searches physical-centers and residual-background located the [measurement objective](2026-12-12_discovery_physical-centers.md), [40266](2026-12-12_discovery_precision-mechanism.md) and [40269/70, 40328/29](2026-12-12_discovery_precision-path-grade.md). Prior scan conditioning improved RR, while moving locations and widths together cost .00303 nat historical vs zeroed, with opposite trends by drift. No direct sorted logit decomposition appeared in records searches.

Use [event grade](../../scripts/discovery/event_grade.py), both sealed [physical_centers_issue](../../scripts/discovery/physical_centers_issue.py) tapes. Primary physical−width. Repeat the previous five readers on exactly the same supplied 18,038 and historical 845, checking 40243 controls. Historical RR .85 members and .15 masked C3. Estimate |physical−calibrated| <.002 supplied and ≥.005 nat physical−width benefit in the high drift group. I expect most high drift benefit through improved score spacing. Test the same per-owner RMS displacement strata as 40328/29. Contrast stationary (no displacement), unit width, and removal of both at fixed physical weights.

For retained answers, exact conditional NLL is the loss read at the answer rank on a sorted logit curve. Split the observed change into movement of the rank on each fixed curve and change of the curve at each fixed rank. Average the two orders of evaluation. Use the average of occupied positions in ties. Reconcile to the signed log-loss difference after removing outside risk. Split fitted displacement and width responses by the same four-state averaging. Include actual RR and equal-coverage pair AUC to check whether better confidence corresponds to more reliable discrimination. No tuning or new ranking policy. No protected or raw roles.

Each primary 2 CPUs 4 GiB 56s, 14–22 CPU-s 3.2 GiB RSS 1.4 anonymous vs 40269/70 14.54/13.40 CPU-s 3.08/2.45 RSS 1.33/1.09 anonymous. Supplement 2 CPUs 4 GiB 50s, 12–20 CPU-s 2.8 GiB RSS 1.3 anonymous vs 40264/65 ~12s and 2.41 RSS, 1.05 anonymous plus five curve sorts over ≤2.25M offers. Per-file fixture 2 CPUs 3 GiB 25s ~5–8s .6 anonymous vs 40326. No GPU or new persistent arrays.

### 2026-12-12 · 40383 attribution checks

[Three fixtures](../../tests/test_discovery_physical_centers_grade.py) passed in 6.28s, .49 GiB anonymous. [The diagnostic](../../scripts/discovery/physical_centers_grade.py) sorts six score curves per retained answer, including the 40243 parent and both marginal interventions. Exact logit equality determines the tie used for decomposing likelihood. The RR and first-choice protocol remains unchanged. A pure permutation at fixed scores contributes only to order, an unchanged answer position only to spacing, and an additive shift contributes to neither. Sorting keeps every supported offer. No candidate scores are issued from the diagnostic. Spacing measures changes in the shape of the conditional distribution and can include better separation of rivals, so its interpretation extends beyond a common temperature correction.

### 2026-12-12 · 40419/20 primary grades

40372 reached its time limit during shutdown after publishing both states. [40402](2026-12-12_discovery_physical-centers.md) verified the sealed 2,216 updates per model and 40406 issued the two roles independently of labels. RR through 25. Joint uses catalogue-aware offsets. Historical RR weights members .85 and masked C3 .15. NLL unweighted. Paired 95% family intervals simultaneous over thirteen comparisons.

| Arm | Supplied | Joint | Historical | Joint | Supplied NLL | Historical NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chemistry | .744057 | .781185 | .273358 | .551072 | 1.10482 | 4.13663 |
| Conditioned | .746865 | .784314 | .272884 | .557288 | 1.08232 | 3.90189 |
| Calibrated | .747164 | .784366 | .272171 | .553225 | 1.08210 | 3.88741 |
| Width | .747149 | .784527 | .271189 | .555681 | 1.08212 | 3.90205 |
| Physical | .746495 | .784539 | .272211 | .556694 | 1.08216 | 3.88038 |
| Stationary | .746504 | | .272003 | | 1.08248 | 3.88742 |
| Unit width | .745819 | | .272425 | | 1.08333 | 3.87087 |
| Zeroed | .745675 | | .272324 | | 1.08357 | 3.87499 |

Physical−width −.000654 [−.001761,+.000454] supplied with 75 firsts rescued and 98 lost, +.001022 [−.004835,+.006879] historical with 4 rescued and 3 lost. Joint +.000013 [−.001081,+.001106] and +.001013 [−.005341,+.007366]. Full NLL +.000041 [−.001721,+.001804] and −.021671 [−.049795,+.006453]. Same K1 occupancy AUC −.000474 [−.002053,+.001105] and +.000177 [−.006284,+.006639].

Physical−calibrated RR −.000669 [−.001986,+.000649] supplied and +.000040 [−.006898,+.006977] historical. The supplied interval fits the .002 prediction. At frozen weights physical−stationary is −.000009 [−.000809,+.000792] supplied and +.000208 [−.002822,+.003238] historical. Neither the independent center refit nor its direct intervention isolates substantial RR improvements.

### 2026-12-12 · 40428/29 conditional ordering and confidence

Replay of the five parent models at two offsets against 40243 matched every first and unordered top 25. Largest absolute shifts .01246/.00450 supplied/historical. Supplied chemistry and cross_joint each changed one order within the top 25. One raw answer rank changed in chemistry. Aggregate paid credit remained identical. All historical answers had identical rank.

Conditional NLL per reached owner. Lower is better. The refit comparison includes any adjustment of other weights. The last two rows on each panel average an intervention on the fitted physical reader over both settings of the other response. Paired 95% bands cover nine contrasts per endpoint in each subset.

| Comparison | Answers | Total | Rank | Spacing |
| --- | ---: | ---: | ---: | ---: |
| Supplied physical−width | 16,850 | +.000044 | −.000108 | +.000152 |
| Supplied physical−calibrated | 16,850 | +.000065 | +.000311 | −.000246 |
| Supplied fitted centers | 16,850 | −.000301 | −.000148 | −.000153 |
| Supplied fitted widths | 16,850 | −.001209 | −.001474 | +.000264 |
| Historical physical−width | 792 | −.023121 | −.018264 | −.004857 |
| Historical physical−calibrated | 792 | −.007494 | −.020692 | +.013198 |
| Historical fitted centers | 792 | −.005949 | −.002978 | −.002970 |
| Historical fitted widths | 792 | +.011706 | +.000588 | +.011118 |

The historical rank component vs width is −.018264 [−.035719,−.000809] and vs calibrated −.020692 [−.037900,−.003483]. In contrast, switching centers on at frozen width costs or saves much less. Physical−stationary rank −.005508 [−.011769,+.000753]. The measured ordering signal therefore cannot be ascribed to the predicted centers alone. It is weighted by logit differences across ranks, so it need not match reciprocal rank. Fitted widths hurt historical NLL +.011706 [+.001614,+.021799], chiefly through spacing +.011118 [+.002006,+.020230].

Above the previous median positive displacement RMS, 8,191 reached supplied answers show physical−width +.000349 [−.002253,+.002952] NLL, excluding the predicted .005 improvement. The 248 historical high-drift answers show −.021347 [−.077808,+.035114], with −.018896 from rank and −.002451 from spacing. Direct fitted width on high-drift supplied answers yields −.002246 [−.004301,−.000191], mostly rank −.002106. On high-drift historical answers the fitted width spacing component is +.017482 [+.002882,+.032082]. A transferable conditional measurement scale remains unresolved.

40419/20 receipts 76d94182 and 9892e1fb. CPU-s 13.95/12.33, RSS 3.11/2.48 GiB, anonymous 1.35/1.07. 40428/29 CPU-s 10.73/9.74, RSS 1.62/2.48 GiB, anonymous 1.08/1.00. No new predictions, protected roles or GPU work.
