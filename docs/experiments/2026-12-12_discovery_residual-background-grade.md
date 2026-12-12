---
date: 2026-12-12
line: discovery
arm: residual-background-grade
status: completed
result: "40014/16 chemistry−cross +.003002 [+.001162,+.004842] supplied, −.003571 [−.014059,+.006916] historical. Chemistry−without −.000305/+.000199. Erasure costs .03718/.02250."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct
code: scripts/discovery/event_grade.py
scratch: data/tmp/discovery_event_grade_20261212/residual_background/
---

## 2026-12-12 · Does the alternative mass density matter?

Search for residual-background and cross-formula-grade found the [density objective](2026-12-12_discovery_residual-background.md), [39873/74 controls](2026-12-12_discovery_cross-formula-grade.md) and [earlier relative path evidence](2026-12-12_discovery_path-orbit-grade.md). Primary chemistry−cross on unchanged supplied receiver 18,038 and historical 845. Compare flat against chemistry, remove ion-dependent clutter from fitted chemistry and erase all mass ratios. Forecast +.003 chemistry, −.005 without and −.06 erased supplied. Higher benefit expected at equal binary support when the alternative assignments differ and at high competing assignment burden. First use [event grade](../../scripts/discovery/event_grade.py) for all declared contrasts after both issues signed. No protected data, raw search grades or score adjustment.

Each primary via cpujob 2 CPUs 4 GiB cap 48s, 12–20 CPU-s 3.0 GiB RSS 1.2 anonymous vs 39873/74 15.77/13.52s 3.01/2.44 RSS and 1.21/.98 anonymous with more arms. Supplement on signed supplied menus if needed 2 CPUs 4 GiB 42s per role ~12–17 CPU-s 2.8 GiB RSS 1.2 anonymous vs 39903/04 10–11s plus physical arrays. Fixture 3 GiB 24s ~5s .6 anonymous vs 39928. No new persistent tables or GPU work.

### 2026-12-12 · 39996 fit, 40007 issue, 40014/16 locked reads

Supplied receiver 18,038 and exposed historical 845. Historical primary reciprocal rank through position 25 weights .85 members and .15 masked C3. Log loss and subgroup diagnostics unweighted. Catalogue-aware joint and transfer offsets price the same measured correction for each fit. Without and erased intervene on the fitted chemistry model by changing the background to uniform or removing all fine residual likelihood ratios respectively.

| Fit | Receiver | Joint | Historical | Joint | Receiver NLL | Historical NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross | .741055 | .778709 | .276930 | .548190 | 1.11787 | 4.10536 |
| Flat | .743078 | .780587 | .272112 | .555766 | 1.10831 | 4.11716 |
| Chemistry | .744057 | .781185 | .273358 | .551072 | 1.10482 | 4.13663 |
| Without | .744363 | | .273159 | | 1.10641 | 4.23407 |
| Erased | .706878 | | .250863 | | 1.28971 | 4.02912 |

Paired family 95% simultaneous intervals across eleven contrasts per population. Chemistry−cross +.003002 [+.001162,+.004842] and −.003571 [−.014059,+.006916]. Joint +.002476 [+.000811,+.004141] and +.002882 [−.012268,+.018031]. Chemistry−flat +.000979 [−.000647,+.002605] and +.001246 [−.006931,+.009422]. The corresponding joint differences +.000598 and −.004694 remain unresolved too. Chemistry−without −.000305 [−.001197,+.000586] and +.000199 [−.006461,+.006860]. Chemistry−erased +.037179 [+.033396,+.040962] and +.022495 [+.006184,+.038807]. Erasure improves historical log loss despite its worse ranking.

269/186 firsts rescued/lost on supplied, of which 123/83 at equal K1 peak coverage and 49/32 on exact K1 aliases. Historical 7/16 with 3/7 and 3/4 respectively. On at least 32 K1 assignments chemistry−cross +.00356/+.00409, chemistry−without −.00034/−.00113. Joint NLL .95916→.94671 and 3.18018→3.15891 with RR changes −.01961 on 79 historical heavy non-twins, +.01053 masked C3, +.00434 C2 and −.03112 C1. Sparse historical strata have large sampling uncertainty. The precision channel is useful to this fitted model. Evidence for a specific additional benefit of the fitted clutter component is weak.

[Shared diagnostic](2026-12-12_discovery_scan-marks-grade.md) takes the frozen issues from both trials and the earlier cross replay. Compare score scale, chemical preferences on switched leaders, and overlapping rescues. Combined 2 CPU 4 GiB 45s per role under the shared prediction there, no duplicate jobs.

### 2026-12-12 · 40065/66 repeated controls and score geometry

[Shared audit](../../scripts/discovery/scan_marks_grade.py). Erasing the fitted mass ratios shrinks owner-centered chemical correction RMS from 5.25→2.40 supplied and 6.63→3.55 historical. Its pure chemical pair accuracy, averaged over reached owners with at least one rival and counting near ties at half, drops .98109→.96983 and .76844→.73330. Removing learned clutter alone gives .98104/.77057. On the latter comparison only 2/51 supplied rescues and 2/61 losses of firsts involved a reversal in the chemical preference. Most preserved the same direction and altered its strength against fixed offsets.

Chemistry−cross on supplied equal K1 coverage pair AUC +.001805 [−.000610,+.004219], on exact K1 aliases +.000729 [−.003627,+.005085]. Against frozen erasure +.013717 [+.009767,+.017667] and +.007207 [+.001857,+.012558]. Historical equal support vs cross −.001697 [−.009576,+.006182], vs erasure +.011887 [−.003369,+.027143]. Fine residual measurements are especially informative within this model. Part of their information is already captured in cross.

Nonnegative rescaling of cross within each owner accounts for .291/.433 of squared change in the centered chemistry, compared with .651/.795 for [scan context](2026-12-12_discovery_scan-marks-grade.md). The two trials share 105 rescued receiver firsts from cross out of 306 and 269, with centered change cosine .299. Historical 3 out of 9 and 7, cosine .185. This is consistent with partially distinct information about the same underlying events, leaving their interaction open.

Grade receipts `012be4c6580a9037b9a1decaf33f459f589e585be6f2986878b4a521e473e11f` and `3ae87e0b761155840ac2512af0094a36eafe623aafea6104bf24fc25ad3ab7c1`. 1,429,435 bytes. Maximum reissue change .01039/.00544 vs 39873/74 on either cross or repeat controls. One changed receiver top-25 set on cross, zero first or truth rank changes on all four controls. Grade measurements 15.29/14.13 CPU-s, 2.92/2.41 GiB RSS 1.14/1.02 anonymous. Shared [four fixtures](../../tests/test_discovery_scan_marks_grade.py) 40061 passed, diagnostic costs reported once in scan-marks-grade.
