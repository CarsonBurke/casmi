---
date: 2026-12-12
line: discovery
arm: unified-conditional
status: completed
result: "38331 single checkpoint 1,470 TRAIN supplied formulas. Conditional −.000277 [−.000975,+.000422] at 2.47% absent and +.001644 [−.000530,+.003819] at 15% vs DB. Firsts unchanged. Recovered .36849 and .30629 vs raw."
topics: generation, writer, inverse, eval-protocol, dev-panels
code: scripts/discovery/unified_conditional.py, tests/test_discovery_unified_conditional.py
scratch: data/tmp/discovery_unified_writer_20261212/
---

## 2026-12-12 · Can one conditional distribution retain the benefit of writing?

[38298](2026-12-12_discovery_unified-grade.md) reports a −.381426 loss on 1,024 hashed TRAIN catalogue members when using 38224 rot_pair for both proposing and grading, versus .13047 on 446 absent owners, supplied formula. [Earlier context evidence](2026-12-11_v33_context-evidence.md) found normalized source scores helpful on another roster using multiple predictors. Here use one posterior from **only** the existing 38295 single checkpoint offers and the same network's 38231 catalogue. No fits. No mixture of predictors.

[Conditional search mass](../ideas/conditional-search-mass.md) tests whether search changes source odds spuriously. Merge exact drawing repeats into catalogue first. Under the fixed miss frequency p, minimize KL(q || softmax(s)) subject to q summing to p over novel drawings and 1−p over catalogue. Hence log q = s − logsumexp(s within source) + log source mass. One fixed transformation cancels independent source-specific offsets exactly. No temperatures, thresholds or learned calibration. Empty novel sets retain the catalogue order. Only conditional identification within each source can be read from an energy invariant to search shifts. A calibrated query-specific source posterior is not identifiable without more assumptions. Here each p uses the known mix only. For nonempty novel sets allocating the entire missing probability assumes no search miss, an intentionally optimistic exposure bound. Report the resulting calibration gap against offered coverage. No true status in the transformation.

Use p = 446/18,038 as the TRAIN scenario and p = .15 as an illustrative exposure, no claim of competition prevalence. For each, compare to the frozen catalogue alone and the neutral raw union. Measure net RR@25, first and top-25 changes, and break-even missing frequency holding that decision policy fixed. Pair jointly across the same 4,096 family bootstrap draws. Use simultaneous 95% intervals over the two primary RR improvements against catalogue. Include every failed recovery and every lost catalogue answer. The signed DB-only and raw-union per-query counts must reproduce exactly. No new chemistry, protected data, public or submission inference. This study adapts to observed harms on the same repeated panel.

**Prediction.** At population p, −.0008 on members and .009 on missing, overall −.00056. At .15, −.005 on members and .045 on missing, overall +.0025. I expect both simultaneous intervals to include zero. The expected changes condition on a non-random generator and offer list, so extrapolation beyond this measurement is unsafe.

**Resources.** CPU fixtures via cpujob 1 CPU 3 GiB 30s, forecast 2–7 CPU-s ≤.002 CPU-h, 1.1 GiB RSS vs 1.5s/.4 GiB imports. Grade 2 CPUs 5 GiB 52s, 6–18 CPU-s ≤.005 CPU-h, 2.6 GiB RSS, 1.3 GiB anonymous vs 3s/.8 GiB authenticated receipts and compressed credits based on 38298. Recover the exact repeat mask through the verified 38307 digest correspondence. Load existing physical addresses read-only, retain compact aggregates only.

### 2026-12-12 · 38330–31

38330 passed four fixtures (.45 GiB sampled anonymous), including relative ties spanning 25, independent source shifts, empty novel lists, invalid roles, posterior conservation and break-even boundaries. [38331](../../data/tmp/discovery_unified_writer_20261212/conditional.json) SHA-256 `b93e7b22ac38ec5f245b6f7f9d7b2e5896e9431bade8c8d02557aa385c551f80`, 3.13 CPU-s, 1.905 GiB RSS, .496 GiB sampled anonymous. Every catalogue, proposal and merged credit reproduced exactly, including all 13,548 preverified matching slots. Neither projected policy had a relevant truth tie.

| Assumed absent share | Indexed RR change | Missing RR | Weighted change vs catalogue, simultaneous 95% | Versus raw | Fixed decision break-even, 95% |
|---|---:|---:|---:|---:|---:|
| 446/18,038 | −.000859 | .022682 | −.000277 [−.000975,+.000422] | +.368492 | 3.65% [1.47%,7.16%] |
| 15% | −.005338 | .041209 | +.001644 [−.000530,+.003819] | +.306285 | 11.47% [8.04%,15.76%] |

The population estimate uses known catalogue RR@25 .541350 plus the change to give .541073. At the illustrative mix the reweighted catalogue is .471813 and projection gives .473457. The intervals refer to changes. Break-even varies the assumed population composition without changing any rankings. The model protected all 440 indexed firsts but recovered no missing firsts under either source prior. At the TRAIN incidence, six indexed top-25 answers were lost and 66 missing answers became paid. At 15%, 24 lost and 114 gained. Raw pooling had lost 334 indexed firsts and 418 indexed top-25 answers on these same lists. No independent evidence of a positive net effect yet.

Observed frequency of **missing and offered** is .01286 and .07803, versus prior-allocated mass .02463 and .14950 and raw energy mass .89141 and .89991 respectively. The Brier score for this event decreases from .81442 to .01283 and from .76866 to .07704, still missing a search-success term. The formula supplied to every arm and eligibility under the fixed inventory envelope make these conditional comparisons. No one may select a miss rate from this panel for deployment.

### 2026-12-12 · Supplemental analysis before measuring source evidence

[Earlier source evidence](2026-12-11_v33_context-separation.md) motivated looking for query-specific information beyond a constant class probability. Compute the exact winner switch condition. If c and g are the largest conditional probabilities over the DB and fresh writer menus, respectively, a generated head needs posterior source odds > c/g. Measure quantiles of c/g, odds multipliers relative to the declared priors, and AUROC of g/c versus raw score difference in identifying the correct source. Focus on positive opportunities where a fresh head could win a missing first against the counterfactual cost of giving up an indexed first. Also report every missing versus every indexed owner. Empty proposal menus carry no generated confidence. Compute a true-source oracle steering the decision onto its own conditional list, with no oracle rank or insertion and no tuning of any policy. This is a bound for changing source preference at fixed within-list order, preserving the indexed order whenever the truth is in the DB. Alternate correct spellings and duplicate paths outside this restriction do not count toward that bound.

Predict ≥34 missing firsts offered, .15 population oracle gain .022, and median source odds lift >6 at 15% among opportunities. I expect relative head concentration AUROC ~.68 for opportunities versus firsts at risk and <.6 for missing vs indexed. No changes to the scored decisions. CPU fixtures via cpujob 1 CPU 3 GiB 30s, 2–6 CPU-s ≤.0017 CPU-h, 1.15 GiB RSS forecast vs 1.5s/.45 GiB imports. Aggregate supplemental read 2 CPUs 5 GiB 43s, forecast 4–10 CPU-s ≤.0028 CPU-h and 2 GiB RSS, .7 GiB anonymous vs 3s/1.5 GiB and .48 GiB anonymous for signed input replay on 38331.

### 2026-12-12 · Why no new firsts

38336 passed all five fixtures, .46 GiB sampled anonymous. [38337](../../data/tmp/discovery_unified_writer_20261212/conditional_ceiling.json) SHA-256 `2de46c314b71a42f5e3fac1cc7c746aed11f2504a92f10f655655bace1e81245` via [conditional ceiling](../../scripts/discovery/unified_conditional_ceiling.py), 3.57 CPU-s, 1.716 GiB RSS and .476 GiB sampled anonymous. Family-cluster draws use the same strata definition for net gain as the primary analysis. AUROC is computed separately on the subset in each row with family resampling.

| What the source decision must recognize | Relative conditional probability of the two leaders, AUROC [95%] | Raw energy difference, AUROC [95%] |
|---|---:|---:|
| 446 absent vs 1,024 indexed | .5641 [.5309,.5971] | .6979 [.6693,.7263] |
| 37 correct generated heads on misses vs 440 correct DB heads on indexed | .7737 [.6889,.8472] | .7424 [.6494,.8296] |

The conditional rule proposes no novel firsts on any of the 1,470 under either external prior. Of 37 recoverable firsts, the easiest requires more than .2360 posterior generated-source probability, the median .7139 and the hardest .9359. The median corresponds to lifting the source odds by 14.14× at .15 and 98.42× at the TRAIN rate. AUROC on the 477 possible decisive wins and losses is descriptive. It leaves out the many cases where neither leader is right and therefore cannot certify which useful decisions can be executed out of sample.

A true-source oracle fixes every catalogue answer on its DB order and otherwise credits only fresh answers in their conditional order. It earns 37 first and 158 top-25 missing answers, RR .13762. Even its gain is limited to .003403 [.002760,.004086] at the observed TRAIN frequency and .020644 [.016744,.024788] at .15. Beyond that, structure generation or rankings within sources must improve, or a previously missed alternative drawing would have to supply additional credit on indexed cases. The distinction between missing labels and recoverable head gains suggests separate training targets for evidence of an offered answer and for whether its leader deserves first place.
