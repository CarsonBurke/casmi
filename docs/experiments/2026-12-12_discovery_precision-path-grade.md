---
date: 2026-12-12
line: discovery
arm: precision-path-grade
status: completed
result: "40269/70 calibrated−chemistry +.003107 [+.001112,+.005102] on 18,038 and −.001187 [−.012625,+.010251] on 845. Conditioned captures +.002807 supplied. Historical NLL −.24922 vs chemistry and +.00303 vs zeroed."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/precision_path_grade.py
scratch: data/tmp/discovery_event_grade_20261212/precision_path/
---

## 2026-12-12 · Does adaptive mass calibration help at high observed drift?

Records search precision-path found [40231](2026-12-12_discovery_precision-path.md), [39998/99](2026-12-12_discovery_scan-marks-grade.md), [40007 controls](2026-12-12_discovery_residual-background-grade.md) and the [40153 clipping audit](2026-12-12_discovery_observed-residual-clips.md). Before labels, verify 39996 chemistry and 39963 complete and quality values on both supplied roles against 40007 and 39983 including both offsets. Require identical geometry and first choices. Report numerical shifts and changed top-25 sets.

Grade both panels via [event grade](../../scripts/discovery/event_grade.py), 18,038 supplied and 845 historical at .85 members and .15 masked C3. Primary calibrated−chemistry +.002 supplied and ≥.05 nat historical improvement, [all comparisons](../../scripts/discovery/precision_path_issue.py). Expect larger reduction in NLL vs zeroed above median positive RMS of omitted-anchor predicted displacement among anchors with direct support. Measure same split vs conditioned, chemistry and complete. Report surviving-axis restoration on clipped and intact channels separately. No raw or protected labels.

Control check 2 CPUs 3 GiB 35s, 8–14 CPU-s 1.5 GiB RSS .95 anonymous vs ~11–12s 40148/49. Primary per role 2 CPUs 4 GiB 56s expect 15–24 CPU-s 3.3 GiB RSS 1.4 anonymous vs 40099/40100 ~15 CPU-s 3.14/2.45 RSS 1.31/1.05 anonymous on same family, score and physical reads. Supplement 2 CPUs 5 GiB 58s expect 15–24 CPU-s 3.2 GiB RSS 1.4 anonymous vs 40131/32 ~16/13s, 3.17/2.41 RSS and 1.01/.99 anonymous. Fixtures 2 CPUs 3 GiB 25s ~5–7s .6 anonymous vs 40123. No GPU.

### 2026-12-12 · 40263 before label access

[Control check](../../scripts/discovery/precision_path_controls.py) passed before 40269/70. Replayed chemistry, complete and quality against 40007 and 39983 at both offsets in 40243. Both roles had identical support, first choices and paid sets. On supplied, complete and complete_joint had one changed order within the paid set each. All other top-25 orders matched. Max logit shifts .01266/.00252 supplied/historical, RMS at most .0000237/.0000153. Repeated issue can change reductions. CPU 9.08s, 1.48 GiB RSS .93 anonymous.

### 2026-12-12 · 40269/70 primary contrasts

Exact RR through 25. Joint uses catalogue offsets. Historical primary .85 members plus .15 masked C3. Loss is unweighted NLL. Confidence bands are paired family 95% simultaneous over the sixteen declared comparisons.

| Arm | Supplied | Joint | Historical | Joint | Supplied loss | Historical loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chemistry | .744057 | .781185 | .273358 | .551072 | 1.10482 | 4.13663 |
| Complete | .744636 | .781539 | .275852 | .559872 | 1.09660 | 3.91962 |
| Quality | .744377 | .782008 | .277037 | .555703 | 1.09880 | 3.90058 |
| Conditioned | .746865 | .784314 | .272884 | .557288 | 1.08232 | 3.90189 |
| Calibrated | .747164 | .784366 | .272171 | .553225 | 1.08210 | 3.88741 |
| Zeroed | .746352 | | .273055 | | 1.08290 | 3.88438 |
| Erased | .739514 | | .263620 | | 1.13806 | 4.44837 |
| Surviving | .747164 | | .272252 | | 1.08210 | 3.87120 |
| Without | .747256 | | .275770 | | 1.08321 | 3.92499 |

Calibrated−chemistry +.003107 [+.001112,+.005102] supplied and −.001187 [−.012625,+.010251] historical, joint +.003181 [+.001335,+.005027] and +.002153 [−.011515,+.015821]. Both the .002 supplied forecast and .05 nat historical loss forecast were exceeded. Conditioned−chemistry already delivers +.002807 [+.000867,+.004748] supplied. Beyond that, calibrated−conditioned +.000299 [−.000924,+.001523] supplied and −.000713 [−.006988,+.005562] historical. Calibrated−complete +.002528 [+.000540,+.004516] and −.003681 [−.015198,+.007837].

On fitted weights, calibrated−zeroed +.000812 [+.000009,+.001615] supplied and −.000884 [−.004198,+.002430] historical. Removing all scan context costs .007651 [.005293,.010008] on supplied, while forcing uniform clutter changes RR by +.000092 [−.000981,+.001165]. The broader scan response contributes more than fitted displacement and width corrections. This comparison leaves reliability weighting and density mixture changes entangled.

### 2026-12-12 · 40328/29 drift and censored assignments

[Drift audit](../../scripts/discovery/precision_path_grade.py) reads signed bfloat16 leave-one-anchor-out displacement in widths. Its value includes support shrinkage. Compute RMS over positive corrected direct support, assigning zero when absent. Median positive RMS .027479/.026977 supplied/historical. Unweighted diagnostic NLL, lower better. Each column subtracts the named model from calibrated.

| Role and drift | Owners | Mean reliability | Zeroed | Conditioned | Chemistry | Complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Supplied zero | 594 | .038 | +.00066 | −.00395 | −.07903 | +.02216 |
| Supplied low | 8,722 | .595 | −.00025 | −.00036 | −.02065 | −.01608 |
| Supplied high | 8,722 | .594 | −.00144 | +.00018 | −.02095 | −.01540 |
| Historical zero | 331 | .001 | +.02063 | −.00737 | −.37032 | −.04722 |
| Historical low | 257 | .483 | −.00307 | −.01335 | −.15594 | −.00068 |
| Historical high | 257 | .417 | −.01356 | −.02477 | −.18653 | −.04442 |

High drift has a larger point gain vs zeroed in both roles, but the within-group bands include zero. Historical high vs conditioned −.02477 [−.04932,−.00023] NLL and −.00233 [−.01056,+.00590] RR. Bands cover four comparisons and both metrics within each group. The zero group contains 39.2% of history and 3.3% of supplied. A missing shift estimate can mean no useful repeats. Its higher prevalence and opposite loss trend matter when interpreting the aggregate.

All 29,515,391 K1 and 177,621,918 K2 supplied assignments have both residuals. Surviving-axis restoration therefore has no physical effect. Numerical drift up to .003399 in individual logits changed zero firsts or RR. Historical K1 has 793 direct and 1,208 complementary censored events. K2 has 6,311 and 15,492 respectively. Zero doubly censored. The 23,804 events occupy 173 candidate slots on 29 owners. Every affected slot changed, up to 10.47 logit units, vs ≤.000008 elsewhere. Three winners and four owner credits changed on the 29, with mean +.00199 unweighted RR and −.47208 NLL, largest absolute loss change 8.25. Zero first or RR changes elsewhere. Full historical primary calibrated−surviving −.000081 [−.000708,+.000546]. Loss sensitivity is concentrated on few assignments.

40269/70 receipts 303315ff and 761f1c4c. CPU-s 14.54/13.40, RSS 3.08/2.45 GiB, anonymous 1.33/1.09. 40326 [three fixtures](../../tests/test_discovery_precision_path_grade.py) passed 7.15s .54 GiB. 40328/29 9.80/8.89 CPU-s, 2.95/2.45 GiB RSS, .98/1.02 anonymous. Censoring scanned in blocks of 1,048,576 records with sparse slot lookup only on the censored subset.
