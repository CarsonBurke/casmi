---
date: 2026-12-12
line: discovery
arm: rel-source-utility
status: completed
result: "39692 exposed history, held-family RR crossings restored 12 masked firsts at net cost 6 indexed, .484399→.486925 (+.00253 simultaneous [−.00470,.00976]). Lower TRAIN prevalence .488428. No persistent fit."
topics: generation, writer, c3-absent-truth, inverse, dev-panels
code: scripts/discovery/rel_completion_utility*.py, src/casmi/inverse/completion_utility.py
scratch: data/tmp/discovery_rel_omission_20261212/utility/
---

## 2026-12-12: rel-source-utility (discovery)

Exposed historical diagnostic only. Do not issue on test, reserve or prospective, persist per-owner predictions, export any fitted parameters or use for production. Search for rank crossing found [legacy controls](2026-11-20_legacy_measured-unrelated-bag-controls-and-sparse-served-library.md), [39654](2026-12-12_discovery_rel-omission.md) and [39503](2026-12-12_discovery_rel-raw-shift.md). Predicting real omitted answers from hypothetical index deletion alone did not select firsts. Can the available representation do so when trained directly on observed historical outcomes?

Restrict to 845 already exposed historical development owners. Freeze internal order of both lists and their actual live aliases. For each answered query the opposing list introduces crossing thresholds. Weight each threshold by exactly the amount of paid reciprocal rank lost to one extra rival there, including 25→26. A blocked or unretained truth provides no target and remains in the final denominator. Fit a regularized source shift by weighted binary logistic loss at those crossings, measuring the same data under first-only utility, no observations beyond the global intercept, physical alignment and full reciprocal utility. Use the same historical five-fold family and all-candidate-formula exclusion as 39637. No held labels in model learning. Measure historical 85/15 and the lower TRAIN prevalence. Report a source oracle only as a ceiling at fixed internal ordering.

Forecast 5 recovered H firsts, 2 indexed first losses and +.004 historical 85/15 vs unshifted H for the core RR feature set. The experiment is exposed and finite-sample, and scores proxy information available in a diagnostic. Fixtures CPUjob 1 CPU 3G 32s expected .002 CPU-h .7 GiB RSS vs .001 CPU-h .35 GiB. Full CPUjob 2 CPUs 4G 65s .006 CPU-h 1.8 GiB RSS 1.0 GiB anonymous vs .002 CPU-h .72 GiB for confirmed historical-only inputs and paired intervals.

### 2026-12-12: Exposed historical information diagnostic

39681 passed three fixtures. 39692 used 5.51 CPU-s, 1.09 GiB RSS and .61 GiB anonymous peak. The training signal comprised 13,088 crossings with nonzero paid weight including 2,043 positive H crossings. Each held family fold left 604–692 training rows after all candidate formula exclusions. The only retained output is `data/tmp/discovery_rel_omission_20261212/utility/historical.json`, SHA256 `5ef4aa34f49036250c96d880a94c1c4b2e65516deaee1f0cfea47702329e71ba`. No fitted parameters, per-owner scores or predictions are retained. No other role was scored. This comparison uses exposed historical labels for training in other folds and is ineligible for promotion.

| Source comparison | Historical 85/15 | Strict outside | Simultaneous 95% difference from contact |
| --- | ---: | ---: | ---: |
| Contact 39503 | .484399 | .515907 | — |
| Intercept only | .482945 | .513616 | [−.00410,.00119] |
| First only | .483098 | .513753 | [−.00744,.00484] |
| RR | .486925 | .518574 | [−.00470,.00976] |
| RR with ten physical alignment contrasts | .486636 | .518144 | [−.00494,.00941] |
| RR training weighted by 446/18,038 prevalence | .488428 | .518894 | [−.00020,.00825] |
| Oracle source at fixed internal order | .515781 | .544280 | — |

RR gained .002526 (nominal [−.00324,.00828], 8,192 paired family draws). It recovered 12 of 41 H firsts, 7 NP and 5 E180, at the cost of 7 indexed first losses and 1 recovery. Masked RR sum rose 14.11→27.56 and paid count 72→80. Visible RR sum fell 339.46→335.22 and paid count 480→474. With physical alignment 11 H firsts were recovered. First-only training recovered 7. At the lower training prevalence the aggregate gain came primarily from defending visible ranks (342.10 RR sum, no net indexed first change), with only one H first.

The number of firsts at risk was larger on both sides than forecast. Real outcomes support occasional selective H overrides in these folds where 39654's synthetic omissions produced none. Neither nominal transfer to unseen chemistry nor a reliable aggregate gain follows from these data. Real off-catalogue training cases and omission before retrieval remain untested by this diagnostic.
