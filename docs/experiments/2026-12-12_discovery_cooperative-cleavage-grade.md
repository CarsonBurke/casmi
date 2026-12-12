---
date: 2026-12-12
line: discovery
arm: cooperative-cleavage-grade
status: completed
result: "40248/49 supplied affinity−geometry +.001798 [+.000020,+.003576], historical −.000266 [−.010627,+.010096]. Geometry−factor +.007880 supplied and +.01006 pair AUC on identical K1/K2 coverage, where affinity adds −.00028."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/cooperative_cleavage_grade.py
scratch: data/tmp/discovery_event_grade_20261212/cooperative_cleavage/
---

## 2026-12-12 · Can compatibility discriminate at equal K1 occupancy?

Records search for cooperative-cleavage found [40205 design](2026-12-12_discovery_cooperative-cleavage.md) and [40099/40100](2026-12-12_discovery_conditional-cleavage-grade.md). Factor reached .747265 and .784298 with catalogue offsets. Posterior added .002479 vs quality overall, yet on rivals covering identical K1, K2 chain and K2 ring peak sets the first-place exchange was 45 rescued to 44 lost. Geometry could distinguish equal coverage at different central connections. The compatibility marginal could instead be reproduced in the observed pathway alone.

Grade 40220 via [event grade](../../scripts/discovery/event_grade.py) over 18,038 supplied owners and 845 historical, historical RR mix .85 members and .15 masked C3. [Thirteen comparisons](../../scripts/discovery/cooperative_cleavage_issue.py), primary affinity−geometry. Expected joint .793 vs .789. My prediction is a smaller <.002 affinity gain, with geometry−factor larger. Check affinity vs independent, local and no_span on fixed weights. At identical binary K1 support compare rivals with and without an additional K2 support disagreement. Report owner-balanced pair agreement, first-place exchanges and single/double-cut overlap. Exposed development only, no raw or protected menus.

Per role 2 CPUs, 4 GiB and 56s. Expect 15–24 CPU-s 3.3 GiB RSS 1.4 anonymous vs 40099/40100 15.84/14.42 CPU-s 3.14/2.45 RSS 1.31/1.05 anonymous on same mandatory score, family and physical reads. Support supplement 2 CPUs 5 GiB 58s, 15–25 CPU-s 3.2 GiB RSS 1.4 anonymous vs 40131/32 16.55/12.63 CPU-s 3.17/2.41 RSS 1.01/.99 anonymous. Fixture 2 CPUs 3 GiB 25s ~5–7s .6 anonymous vs 40123. No GPU.

### 2026-12-12 · 40248/49 measured turnover

Exact RR through 25 on frozen options. Joint uses catalogue-aware offsets. Loss is unweighted NLL. The last three interventions use the fitted affinity weights. Independent removes complementary role coupling. Local removes learned geometry and central spans. No span removes just the central segment.

| Arm | Supplied | Joint | Historical | Joint | Supplied loss | Historical loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross | .741055 | .778709 | .276930 | .548190 | 1.11787 | 4.10537 |
| Factor | .747265 | .784298 | .276877 | .556529 | 1.08038 | 3.84409 |
| Geometry | .755145 | .790366 | .285444 | .564699 | 1.04535 | 3.80601 |
| Affinity | .756943 | .792443 | .285178 | .563398 | 1.04074 | 3.79570 |
| Like | .756305 | .792121 | .289582 | .567539 | 1.03977 | 3.78863 |
| Mark | .755298 | .792038 | .284506 | .562150 | 1.04368 | 3.81226 |
| Independent | .747697 | | .280527 | | 1.09518 | 3.81405 |
| Local | .729837 | | .259254 | | 1.17436 | 3.88700 |
| No span | .754109 | | .284084 | | 1.05354 | 3.85529 |

Paired family 95% simultaneous bands across thirteen comparisons. Affinity−geometry +.001798 [+.000020,+.003576] with 236 firsts gained and 189 lost on supplied, joint +.002077 [+.000457,+.003696]. Historical −.000266 [−.010627,+.010096] and joint −.001301 [−.011877,+.009275]. Geometry−factor +.007880 [+.005212,+.010548] supplied and +.008567 [−.005466,+.022600] historical. Affinity−factor +.009678 [+.006880,+.012476] supplied.

Fixed-weight removal of coupling costs .009247 [.006811,.011683] on supplied, materially larger than retraining without it. Removing all geometry costs .027107 [.023118,.031095] and removing just spans costs .002835 [.001238,.004432]. Affinity−like +.000639 [−.000787,+.002065], affinity−mark +.001645 [−.000056,+.003347]. Like has slightly lower NLL. Evidence for learning geometric context is stronger than evidence for using asymmetric roles or charging the integral in precisely this way.

### 2026-12-12 · 40311/12 equal coverage and central spans

[Overlap audit](../../scripts/discovery/cooperative_cleavage_grade.py) decodes the signed lower-triangular segment address as the issuer does. First restrict to exactly the same observed peaks assigned by one bridge cut (K1). Compare extra support from two cuts (K2) and require exact sets separately for chains and rings in the typed subset. For each chain pair attached to a peak, read the observed central segment’s 16-bit code. Compare code multisets within each peak. Repeated assignments count separately. Ring events have no central code. Pair AUC averages comparisons within owner then averages owners. First exchanges only count if this rival itself became or ceased to be the top choice.

| Supplied comparison | Pairs | Owners | Factor | Geometry | Affinity | Like | Firsts gained/lost by affinity vs geometry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same K1 | 70,096 | 10,649 | .81594 | .82046 | .82293 | .82286 | 128/119 |
| K2 differs on peaks beyond K1 | 48,615 | 7,744 | .88397 | .88869 | .89106 | .89067 | 59/40 |
| Same added peaks, different type | 4,704 | 1,829 | .81613 | .82215 | .82646 | .82420 | 13/5 |
| Differences confined to K1 peaks | 2,253 | 988 | .79951 | .81299 | .81687 | .82166 | 7/5 |
| Same K1 and typed K2 | 14,524 | 5,584 | .68625 | .69631 | .69603 | .69836 | 49/69 |
| Also same chain multiplicity per peak, different central records | 8,744 | 3,852 | .69006 | .69803 | .69522 | .69966 | 29/47 |
| Also identical nonempty central records | 3,444 | 2,061 | .66784 | .67840 | .67960 | .68094 | 16/20 |

At identical typed coverage geometry−factor +.01006 [+.00323,+.01690], 117 firsts gained and 88 lost. Affinity−geometry −.00028 [−.00513,+.00457]. Among the 8,744 central disagreements affinity−geometry −.00281 [−.00842,+.00280] and affinity−no span −.00094 with 24 firsts gained and 28 lost. Eight simultaneous contrasts per subset. Thus the predicted advantage on central disagreements did not appear. Most net gains from adding role coupling appeared where support already differed. The equal-coverage subset filters on a property of the true candidate and is diagnostic only. Historical 3,131 equal-coverage pairs from 606 owners gave +.00892 [−.00471,+.02256] affinity−geometry and 5 gains to 2 losses. Its interval includes the supplied effect.

40248/49 receipts c19ba916 and 506588ca. CPU-s 14.02/13.08, RSS 3.06/2.41 GiB, anonymous 1.22/1.09. 40307 [span fixture](../../tests/test_discovery_cooperative_cleavage_grade.py) passed, 4.24s and .55 GiB. 40311/12 used 10.60/9.10 CPU-s, RSS 3.25/2.48 GiB, anonymous .90/1.12. Only signed segment and index columns needed for the comparison. All primary K1 first-place exchanges reproduced.
