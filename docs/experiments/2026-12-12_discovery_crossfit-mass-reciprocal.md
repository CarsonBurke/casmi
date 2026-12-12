---
date: 2026-12-12
line: discovery
arm: crossfit-mass-reciprocal
status: completed
result: "39912 exposed TRAIN 7,807 reciprocal pairs outside uniform. Leaders common shift −.216 and discrimination −1.265 from 13.423. Third-query shift −.106. Both correct .97712→.97590. Effective clusters only 1.34."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/crossfit_mass_reciprocal.py, tests/test_discovery_crossfit_mass_reciprocal.py
---

## 2026-12-12 · Are repeated unlabelled rivals suppressed across spectra?

After the [39872 grade](2026-12-12_discovery_crossfit-mass-grade.md), investigate the .03214 adverse RR differential in 603 mixed formulas outside fresh uniform contact. Searches for same composition, two-query, offset gradient, off-diagonal and matched assignments located the [exposure partition](2026-12-12_discovery_crossfit-mass-pressure.md), [assignment audit](2026-12-11_discovery_isomer-exchange.md) and [scan intervention](2026-12-11_discovery_scan-weights.md). Assignment is unchanged under addition of a score per drawing. A reciprocal pair reveals whether a score shift follows the drawing across spectra or reduces correct preference on both spectra.

Use only the signed [39846 tape](2026-12-12_discovery_crossfit-mass-issue.md) and already exposed 18,038 supplied-formula TRAIN roster. For every pair of distinct indexed answers from one composition, let i have a leading-eight negative contact and j have none. Primary population excludes fresh uniform contact for both. Take a = price(i) − price(j) on i's query and b = price(i) − price(j) on j's. Their midpoint measures common preference, their half-difference measures discrimination for the pair. Leaders minus fresh uniform is primary. Also report uncertainty and stratification against uniform. Preserve both directions, frequency of preferring i on each, assignment, and where available the same i−j score on every third query of that composition. Third-query preference is a separate check on a score change shared across the two endpoints.

Weight every exposed i equally and all its eligible j equally conditional on i. Compare the 1,033 exposed owners among 4,364 eligible in the 603 mixed compositions outside uniform contact. Also measure all mixed compositions regardless of uniform exposure, within uniform contact, and exposed at ranks 9–31 outside both higher contact and fresh uniform. Include all third queries when the formula has at least three observations, even when their own answer is absent. Report simultaneous 95% intervals over three treatment changes per metric from 4,096 draws of connected components joining any common composition or family. Report effective component count and largest share. Treat these as exploratory post-grade diagnostics. Raw prices can change scale. Sign and assignment contrasts do not vary under positive rescaling.

Predict the leaders common preference for i falls by .15–.45 and the third-query preference falls by at least .10, while the discrimination change is under .10 in magnitude. Expect both spectra individually to prefer i less often, shifting the burden toward the exposed answer. Opposite signs or comparable loss of discrimination would implicate reduced specificity. Include every eligible pair without filtering by observed prices, chemistry or confidence. No new fitting, external panel, calibration or model selection.

### Cost

One CPU via cpujob. Fixtures 3 GiB, 24s limit, forecast 2–4 CPU-s and .85 GiB peak RSS vs 1.5s imports and .43 GiB. Full 3 GiB, 25s limit, forecast 5–10 CPU-s, 1.25 GiB peak RSS, .7 GiB sampled anonymous, under .003 CPU-h. Minimum authentication of 1.411 GB of prices and the signed axes, one paired gather per arm, linear same-formula sums for third queries, 4,096 clustered draws, approximately 3 CPU-s and .55 GiB anonymous. Read one mapped price row at once and release after use. Retain only aggregate output in this record.

### 2026-12-12 · Large raw shifts on easy pairs

39907 passed three fixtures in 2.64 pytest seconds and .45 GB peak sampled anonymous. They check literal formula pairing, equal weight per contacted owner, fixed offsets, pure discrimination shifts, tie credit, a missing-answer third context and a family bridging compositions. 39912 used 3.001 process CPU-s, 1.184 GiB RSS, .527 GiB sampled anonymous and 1.994 GiB peak with page cache. No materialized scores.

All 603 primary compositions with both roles matched 39872, comprising 1,033 exposed and 3,331 control answers. Use all 7,807 reciprocal comparisons. The two uniform margin means were +14.72818 on the exposed endpoint and −12.11779 on its peer, giving a midpoint of 1.30519 and a discrimination margin of 13.42299. On these pairs the raw-price changes were as follows.

| Treatment vs uniform | On exposed i | On peer j | Common with nominal 95% band | Discrimination with nominal 95% band | Third-query preference |
|---|---:|---:|---:|---:|---:|
| Leaders | −1.48070 | +1.04902 | −.21584 [−.44703, +.01535] | −1.26486 [−1.93483, −.59489] | −.10639 [−.36698, +.15420] |
| Uncertainty | −1.49000 | +1.08269 | −.20366 [−.40988, +.00257] | −1.28635 [−1.85740, −.71529] | −.11411 [−.37987, +.15165] |
| Stratified | −1.63019 | +1.28423 | −.17298 [−.40312, +.05715] | −1.45721 [−2.06092, −.85351] | −.12785 [−.41653, +.16083] |

For third-query results, 7,755 comparisons across 551 compositions with 981 exposed owners had an additional observation. On those pairs leaders' midpoint shift was −.20723 and its shift after subtracting mean third-query preference was −.10085. The predicted midpoint and third-context changes were close, but the discrimination change was over ten times the predicted magnitude. The two directional changes had opposite signs.

| Exposure population | Pairs | Formulas | Exposed | Other | Leaders common | Leaders discrimination | Effective clusters | Largest share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Leading eight outside fresh draw | 7,807 | 603 | 1,033 | 3,331 | −.21584 | −1.26486 | 1.34 | 86.35% |
| All leading eight | 10,086 | 921 | 1,483 | 4,467 | −.19287 | −1.16826 | 1.41 | 84.22% |
| Leading eight within fresh draw | 535 | 274 | 317 | 451 | −.09979 | −.99378 | 8.16 | 34.07% |
| Ranks 9–31 outside leading eight and fresh draw | 8,011 | 739 | 1,417 | 2,963 | −.14165 | −1.14520 | 1.29 | 88.14% |

Composition and family links joined most observations into one connected component. Although there were 108 components in the primary comparison, the effective count was 1.34. The nominal bands have insufficient independent support for inference. The complete finite-roster contrasts remain informative.

The easy comparisons are nearly saturated. Primary uniform preferred i on i .99502 and on j .01797. Leaders changed these by −.00129 and +.00041. Correct assignment changed .99910→.99935 and both directions correct .97712→.97590. The 9.4% drop in mean raw discrimination can reflect a broad score-scale change. A proportional contraction of both endpoints also reduces their positive midpoint. The contrast provides little evidence of a pervasive candidate penalty on these pairs. Real rank losses in 39872 can involve much closer catalogue rivals. Distinguishing a scale change from displaced winners requires pricing those rivals on the same queries and on independent observations.
