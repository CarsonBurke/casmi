---
date: 2026-12-12
line: discovery
arm: crossfit-mass-grade
status: completed
result: "39872 exposed TRAIN 18,038 supplied-formula RR@25. Structure .576972, uniform .572922, leaders .565577, uncertainty .567240, stratified .563319. Leaders −.007345 [−.012889,−.001801] vs uniform, −.041696 on 1,163 additional head answers."
topics: inverse, eval-protocol, training-recipe
code: scripts/discovery/crossfit_mass_grade.py, tests/test_discovery_crossfit_mass_grade.py
scratch: data/tmp/discovery_crossfit_mass_20261212/grade/
---

## 2026-12-12 · Do held-family rivals improve full-list placement?

Records search for 38350, 38360, 38364 and 39573 located the [original inverse](2026-12-12_discovery_adaptive-fit.md), [control tape](2026-12-12_discovery_adaptive-issue.md), [development result](2026-12-12_discovery_adaptive-grade.md) and [direct-only proposals](2026-12-12_discovery_fit-structure.md). [38318](2026-12-12_discovery_risk.md) found ordinary draws supply less than 1% of the strongest-rival gradient on paid wide lists. [38350](2026-12-12_discovery_adaptive-fit.md) replayed prices discovered among existing draws. [Crossfit catalogue mass](../ideas/crossfit-catalogue-mass.md) supplies competitors from the complete physical inventory, drawn by a different family-excluded model.

Predict RR@25 .577 uniform, .584 leaders, .585 uncertainty against the archived .576972 Structure. Expect the largest leaders minus uniform gains above 10,000 candidates (+.014). Expect uncertainty minus leaders below .003 in magnitude, because keeping eight high-mass competitors in view should already lower residual variance. Risk of sign reversal comes from teaching the network to suppress unmeasured candidates that strongly resemble future answers or to recognize quirks of one search policy. Predict 52–64 matched pairs with both correct directions and 26–33 with both sole first, against 57 and 27 of 169 for Structure.

Use the [signed issue](2026-12-12_discovery_crossfit-mass-issue.md) and archived 38360 Structure row, on all 18,038 TRAIN development owners with supplied formula. Include 446 inventory misses at zero. Validate the Structure top 25 physical IDs and corresponding tie counts against 38364. Primary contrasts are all six pairwise differences with two-sided simultaneous 95% intervals over the six RR@25 effects using the same 4,096 family-cluster draws. Report first and paid credit with corresponding bands. Uniform vs Structure measures a draw change. Leaders vs uniform tests persistent high-priced alternatives. Uncertainty vs leaders isolates the residual variance correction. No board estimate, promotion, new panel, model selection or reserve access.

Report contact with archived negatives, new uniform negatives, exact head entries, and the ancestor proposals. Include ranking changes on exposed answers and on complete non-contact subsets without omitting any owners from the main result. These are descriptive, conditional on exposure, with per-subset simultaneous contrasts. Additional diagnostics include width bands, exact matches, close alternatives, 438 reciprocal pairs and 169 acquisition-matched pairs checked against the independent raw-score verifier. Pairwise improvement alone does not establish an ordering gain.

### Cost forecast

CPU only via cpujob, one CPU, 3 GiB, 24s fixtures. Predict .0015 CPU-h and 1 GiB RSS against .43 GiB and 1.5s for imports. Full grade via cpujob one CPU, 5 GiB, 37s at 38420's 6.7s and 38693's 9.5s plus ancestry and exposure accounting. Predict 10–19 CPU-s (.0053 CPU-h), 1.8 GiB RSS and 1.0 GiB anonymous. Minimum one authentication per tape, four complete ranking reads and local cluster calculations, ~6 CPU-s and .65 GiB anonymous for bounded arrays. Retain only top-25 positions, count matrices and receipts.

### 2026-12-12 · Exposure and transfer diagnosis before issue

For each indexed answer with a competitor, inspect its raw score margin over the highest-priced wrong candidate. Reuse the retained order to locate the winner or second candidate exactly. Report leader minus uniform RR and margin shifts among answers that were unlabelled head negatives vs those that were not. Also compare within compositions containing both exposure states by weighting each formula's difference by its exposed count. Repeat after excluding overlap with fresh uniform draws. Predict an adverse margin shift on exposed answers compared with others, and a larger RR gain on wide compositions than on small ones. These exposure contrasts are descriptive. Training can change the scale of every logit, and chemically selected head matches differ from other answers before training.

### 2026-12-12 · Fourth contrast before issue

Include a fourth trained model, stratified. Allocate eight projected slots across the leading 31 candidate identities. Predict .582 against .584 for fixed leaders, with some attenuation on the strongest rival and possible improvement when a model's omitted alternatives matter. Compare all ten pairwise differences of the five models, using 4,096 shared family bootstrap draws with simultaneous coverage across the ten per metric. Include the leading 31 any-pass exposure mask. Preserve the other diagnostics including leader vs uniform within composition. Additional 353 MB price row, unchanged CPU grants and time limits. Forecast 12–21 CPU-s (.006 CPU-h), 1.8 GiB RSS, .9 GiB anonymous vs 6–8 CPU-s and .65 GiB minimum.

### 2026-12-12 · Grading conventions and initial fixtures

39730 passed all 12 four-arm issuer and grader fixtures in 2.78 pytest seconds at .48 GB sampled anonymous. In light of [39757](2026-12-12_discovery_crossfit-mass-audit.md), count additional head or prefix exposure only for active groups with more than 32 eligible alternatives. All smaller inventories already receive the exact denominator from the shared draw. Bind the exact proposal receipt to both scripts. Repeat the CPU fixtures on the same grants.

### 2026-12-12 · Complete exposed development ranking

39770 passed all 15 final fixtures in 2.61 pytest seconds at .54 GB sampled anonymous. 39872 graded the [39846 issue](2026-12-12_discovery_crossfit-mass-issue.md) from [39805](2026-12-12_discovery_crossfit-mass.md), with [38360](2026-12-12_discovery_adaptive-issue.md) as a frozen reference. Every archived physical top-25 order, tie count, owner and pair control matched. [Grade](../../data/tmp/discovery_crossfit_mass_20261212/grade/grade.json) `4ea6ed2427c8ec10537b4f00a8f774d12e52d9571320cee40b00fcddab2d5ea0` is 218,976 bytes plus 9,019,000 order bytes and 1,443,040 count bytes. Full population 18,038 TRAIN development owners in 10,668 families with supplied formula, retaining 446 absent representatives at zero. No new panel, submission or leaderboard estimate.

| Model | RR@25 | First | Recall@25 | Both directions of 169 | Both sole first of 169 |
|---|---:|---:|---:|---:|---:|
| Structure | .576972 | .456204 | .868001 | 57 | 27 |
| Uniform | .572922 | .450438 | .867169 | 58 | 29 |
| Leaders | .565577 | .441180 | .863399 | 54 | 20 |
| Uncertainty | .567240 | .443702 | .865007 | 53 | 23 |
| Stratified | .563319 | .437770 | .860461 | 53 | 27 |

The primary simultaneous 95% bands use the same 4,096 family draws for all ten contrasts. The receipt also reports ordinary pointwise intervals and simultaneous first and recall results.

| RR@25 change | Estimate | Simultaneous 95% |
|---|---:|---:|
| Uniform − Structure | −.004050 | [−.009456, +.001356] |
| Leaders − Structure | −.011396 | [−.017148, −.005643] |
| Uncertainty − Structure | −.009733 | [−.015368, −.004097] |
| Stratified − Structure | −.013653 | [−.019572, −.007735] |
| Leaders − uniform | −.007345 | [−.012889, −.001801] |
| Uncertainty − uniform | −.005682 | [−.011246, −.000118] |
| Stratified − uniform | −.009603 | [−.015414, −.003792] |
| Uncertainty − leaders | +.001663 | [−.002199, +.005525] |
| Stratified − leaders | −.002258 | [−.006986, +.002470] |
| Stratified − uncertainty | −.003921 | [−.008558, +.000717] |

All three treatment predictions missed on the high side. The difference between the two uniform draws was smaller than the primary band despite only 61.29% agreement in physical first picks. Against fresh uniform, leaders changed first by −.009258 [−.017240, −.001276] and recall by −.003770 [−.008506, +.000966]. Even on the 2,881 widest inventories the anticipated +.014 RR gain became −.002596 [−.016905, +.011713]. The 169 close acquisition-matched pairs gave leaders 139 correct total-score assignments vs 137 for fresh uniform. Only 20 achieved two sole firsts vs 29. All 34 remaining correctly oriented leader pairs had a strictly better third alternative on at least one query. Direct verification reproduced the individual decisions and all control transitions.

### 2026-12-12 · Which answers lost ground?

Membership below means the exact physical representative appeared in that training role. Width and exposure subsets overlap. Intervals are simultaneous within each subset's ten RR contrasts. Margins compare the indexed answer's raw price to the highest distinct alternative and omit missing or singleton cases.

| Exposure | Owners | Uniform | Leaders | Leaders − uniform with 95% band | Mean margin change |
|---|---:|---:|---:|---:|---:|
| Archived draw | 5,003 | .634341 | .622837 | −.011504 [−.021945, −.001063] | −.06848 |
| Either search ancestor | 6,011 | .621466 | .613352 | −.008115 [−.017337, +.001109] | −.06487 |
| Fresh uniform draw | 5,070 | .623679 | .617871 | −.005807 [−.015758, +.004143] | −.06171 |
| Leading eight | 1,846 | .692122 | .660779 | −.031343 [−.048154, −.014532] | −.26492 |
| Leading eight outside fresh draw | 1,163 | .710515 | .668819 | −.041696 [−.063263, −.020129] | −.36520 |
| Leading 31 | 4,437 | .660889 | .643154 | −.017735 [−.028806, −.006665] | −.15930 |
| Indexed outside leading eight | 15,746 | .575175 | .570435 | −.004740 [−.010884, +.001404] | −.03175 |
| Indexed outside all five roles | 7,642 | .540982 | .535952 | −.005030 [−.013893, +.003833] | −.02235 |

The leading-eight subset accounts for −.003208 of the overall −.007345 change, 43.7% of the net loss on 10.2% of owners. The 1,163 additional head contacts alone account for −.002688. Within the 921 compositions containing both exposure states, 1,483 head contacts among 5,950 comparable owners lost an additional .02896 RR and .26354 raw margin compared to unexposed answers, weighting by exposed counts. Outside the fresh draw, 1,033 head contacts among 4,364 owners in 603 compositions lost an additional .03214 RR and .32435 margin. These descriptive differences can reflect both selection by molecular similarity and training pressure. No receiver family was a labelled FIT positive.

These results weaken the inference that a lower-variance estimate of the frozen catalogue mass will improve full ranking. A model paid to suppress the same unmeasured structures on every visit can assign low compatibility to those structures across queries. The estimate also failed to improve RR away from exact head contact. Separating a candidate-wide offset from a query-dependent distinction requires a direct comparison of changes for the same candidate across spectra. [The separate exposure partition](2026-12-12_discovery_crossfit-mass-pressure.md) tests where conditional probability moved.

Measured 11.251 process CPU-s, 1.279 GiB RSS, .678 GiB sampled anonymous and 2.284 GiB cgroup peak with page cache. Mapped prices were released one model at a time. The 5 GiB grant exceeded actual resident demand. Use 3 GiB on this same path.
