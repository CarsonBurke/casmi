---
date: 2026-12-12
line: discovery
arm: fragment-lineage-grade
status: completed
result: "40517/18 lineage−geometry +.000380 [−.001336,+.002095] supplied and +.001644 [−.006434,+.009721] historical. Identical K1/K2 support 40 firsts rescued, 59 lost. 728/14,424 supported isomer pairs differ in binary edges."
topics: architecture, inverse, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/fragment_lineage_grade.py
scratch: data/tmp/discovery_event_grade_20261212/fragment_lineage/
---

## 2026-12-12 · Can charged ancestry order isomers with identical product support?

Records searches for fragment-lineage and 40464 located [40305 census and reader](2026-12-12_discovery_fragment-lineage.md). On sampled FIT menus 7.44% of supported isomer pairs with identical K1, K2 chain and K2 ring membership differ in binary measured edges. In [40311/12](2026-12-12_discovery_cooperative-cleavage-grade.md) the supplied 14,524 equal-coverage pairs showed +.01006 AUC geometry vs factor, with a further −.00028 from complementary roles. [40428/29](2026-12-12_discovery_physical-centers-grade.md) found that historically even small differences in reciprocal rank can accompany opposite changes in ordering and spacing terms of the log loss.

Grade [the issued trial](../../scripts/discovery/fragment_lineage_issue.py) via [event grade](../../scripts/discovery/event_grade.py), supplied 18,038 and historical 845. Primary lineage−geometry. Registered +.0028 supplied and +.0020 joint, 10–20 net first rescues on equal support. Erasure expected cost >.003, one round and exchangeable <.001. I expect the refit effect to be smaller, concentrated on rivals with differing observed directed edges. Check same-support cases at fixed molecular formula and charge. Compare exact directed measured edges, including primary vs chain type, then multiplicities at equal edges. Repeat the order vs spacing decomposition and check all earlier frozen controls. No raw menus, protected roles, template changes, training or tuned weights.

Per role 2 CPUs 4 GiB 56s, 13–20 CPU-s 3.1 GiB RSS 1.3 anonymous vs 40248/49 14.02/13.08 CPU-s 3.06/2.41 RSS 1.22/1.09 anonymous. Sparse support grade 2 CPUs 5 GiB 59s, expect 15–24 CPU-s 3.6 GiB RSS 1.4 anonymous vs 40311/12 10.60/9.10 CPU-s 3.25/2.48 RSS .90/1.12 anonymous plus 476/61 MiB authenticated ancestry, 40428/29 marginal curve sort and projection. Read sparse addresses directly at slot boundaries. Fixture 2 CPUs 3 GiB 27s about 6–9s .7 anonymous vs 40383 6.28s .49 anonymous. No new persistent arrays.

### 2026-12-12 · 40517/18 exposed primary results

40487 fit, 40506 signed issues. RR through rank 25. Joint uses catalogue offsets. Historical primary RR .85 members and .15 masked C3. NLL unweighted. Simultaneous 95% paired family bands over nine declared contrasts per endpoint.

| Arm | Supplied | Joint | Historical | Joint | Supplied NLL | Historical NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Factor | .747265 | .784298 | .276877 | .556529 | 1.08038 | 3.84409 |
| Geometry | .755145 | .790366 | .285444 | .564699 | 1.04535 | 3.80601 |
| Like | .756305 | .792121 | .289582 | .567539 | 1.03977 | 3.78863 |
| Lineage | .755525 | .791353 | .287088 | .566403 | 1.04335 | 3.83070 |
| One step | .755418 | | .287648 | | 1.04344 | 3.83126 |
| Exchangeable | .753026 | | .283704 | | 1.05462 | 3.83509 |
| Erased | .751699 | | .282972 | | 1.05968 | 3.79771 |

Lineage−geometry +.000380 [−.001336,+.002095] supplied, joint +.000987 [−.000626,+.002600]. Historical +.001644 [−.006434,+.009721] and +.001704 [−.006040,+.009447]. The +.0028 supplied forecast exceeded the upper limit. On supplied, lineage−like −.000779 [−.002814,+.001255]. Lineage−factor +.008260 [+.005592,+.010928] includes the improvement already present in geometry.

At fixed weights lineage−erased +.003826 [+.002169,+.005484]. Lineage−exchangeable +.002499 [+.001009,+.003990] exceeds prediction. This intervention jointly averages assignment states and redistributes foreground across paths within each peak. Lineage−one step +.000107 [−.000058,+.000272]. The refit absorbed much of the benefit of the first update. Remaining assignment specificity at fixed weights alone is insufficient to establish a gain over the simpler refit.

### 2026-12-12 · 40528/29 isomer discrimination

[Sparse audit](../../scripts/discovery/fragment_lineage_grade.py). The parent address identifies the measured link's physical slot within either the K1 or K2 stream. Locate its contiguous range by binary search and verify both endpoints belong to that same slot. Each exact word records parent and child peak numbers and one of four ordered K1/chain combinations. Compare word sets and multisets. Distinct physical paths can share a word. For isomers require equal elemental inventory and formal charge, nonempty support, and identical absolute peak sets separately for K1, K2 chain and K2 ring. Ring support counts in the matching rule. The reader's ancestry projection omits ring links.

Pair AUC uses half credit for ties, averaging within owner then across owners. First exchanges compare only the actual displaced or rescuing top alternative on the original full menu.

| Panel and matched alternatives | Pairs | Owners | Geometry AUC | Lineage AUC | Firsts gained/lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supplied same K1 | 70,096 | 10,649 | .820465 | .821831 | 118/116 |
| Same K1 and both K2 types | 14,524 | 5,584 | .696313 | .692002 | 40/59 |
| Also supported isomers | 14,424 | 5,580 | .696273 | .691951 | 40/59 |
| Neither has a link | 1,091 | 167 | .666753 | .661368 | 2/2 |
| Identical nonempty link multisets | 12,235 | 5,127 | .689990 | .685695 | 34/55 |
| Only link multiplicity differs | 370 | 189 | .759759 | .757113 | 1/1 |
| Binary link sets differ | 728 | 377 | .820829 | .825471 | 3/1 |
| Historical supported isomers | 2,934 | 599 | .628871 | .636292 | 2/1 |
| Historical identical nonempty link multisets | 1,819 | 480 | .635828 | .646379 | 1/0 |
| Historical binary link sets differ | 457 | 140 | .606285 | .598777 | 0/1 |

The prediction of +10–20 net firsts failed on equal coverage. Overall 211 firsts gained to 196 lost, including 57 gains to 47 losses at equal K1 with different extra K2 peaks. Among the supplied supported isomers only 5.05% present different binary links, compared to 15.58% historical. Only eight and four comparisons respectively had links on just one side. On the differing binary sets the AUC changes are +.00464 [−.01220,+.02148] and −.00751 [−.02438,+.00936]. On all supported isomers −.00432 [−.00910,+.00046] and +.00742 [−.00263,+.01747]. These are outcome-conditioned diagnostics. The TRAIN census used all pairs on sampled owners whereas this read compares the answer against each eligible rival.

### 2026-12-12 · 40528/29 rank movement and score gaps

Use [40428/29](2026-12-12_discovery_physical-centers-grade.md) to split the conditional loss of the 16,850/792 reached answers. Average each rank change over both fixed sorted score curves. The remaining change is attributable to score spacing at fixed answer positions. Six simultaneous comparisons per endpoint and subset.

| Lineage minus | Supplied NLL | Rank | Spacing | Historical NLL | Rank | Spacing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometry | −.002141 | −.001069 | −.001071 | +.026351 | −.007248 | +.033599 |
| Like | +.003833 | +.002024 | +.001809 | +.044894 | −.016239 | +.061134 |
| One step | −.000093 | −.0000003 | −.000093 | −.000597 | −.000016 | −.000581 |
| Exchangeable | −.012059 | −.006240 | −.005818 | −.004682 | −.012320 | +.007638 |
| Erased | −.017480 | −.009908 | −.007572 | +.035200 | −.009501 | +.044701 |

Historical spacing worsens +.03360 [+.00397,+.06322] vs geometry and +.04470 [+.00995,+.07946] vs erased. The rank terms remain uncertain. Within supplied supported isomers, restricting each conditional distribution to the truth and all matching rivals, lineage−geometry −.000749 comprises +.000681 rank and −.001430 spacing. Lineage−erased −.00484 [−.00803,−.00165] comprises −.00114 rank and −.00369 spacing. On differing binary link sets lineage−erased −.01579 [−.02964,−.00193] with −.00571 rank and −.01008 spacing. Specific edges can affect fitted decisions, while identical measured link sets dominate the missed gains. A new experiment would need to separate multiple assignments sharing the very same peak pair, or recover evidence missing from that projection.

All six replayed controls agree with 40220 in first choices, paid sets and answer positions. Maximum score difference .00861/.00680 supplied/historical. 40517/18 grade receipts b9120c6f and 970c3004, 14.17/12.82 CPU-s, RSS 2.94/2.45 GiB, anonymous 1.17/1.00. 40526 [two fixtures](../../tests/test_discovery_fragment_lineage_grade.py) passed in 6.46s, .63 GiB anonymous. 40528/29 16.48/15.32 CPU-s, RSS 3.49/2.41 GiB, anonymous .91/.98, peak including mapped data 4.75/1.39.
