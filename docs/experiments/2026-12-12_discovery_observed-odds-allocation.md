---
date: 2026-12-12
line: discovery
arm: observed-odds-allocation
status: completed
result: "40661/62 products history/prospective rank .544109/.757853 vs scalar .545285/.757743. Winner .540862/.760369 loses on historical C2 NP and prospective timsTOF. Retrieval calibration transplants account for <.001 RR."
topics: inverse, architecture, training-recipe, dev-panels
code: scripts/discovery/observed_odds_*.py, scripts/discovery/observed_event_direct.py
scratch: data/tmp/discovery_observed_event_20261212/odds_allocation_issue/
---

## 2026-12-12 · Does the proper reciprocal-rank loss improve ordering at fixed chemistry and retrieval calibration?

Searches for odds-allocation, posterior-award, same support and native gradient found [allocation fit](2026-12-12_discovery_odds-allocation.md), [39425/84](2026-12-12_discovery_withheld-ion.md), [40515/16](2026-12-12_discovery_observed-conditional-innovation.md) and [40576](2026-12-12_discovery_observed-support-innovation.md). Sharp posterior award lost on raw history and previously concentrated gradients near very small probabilities. The bounded [odds allocation](../ideas/odds-allocation.md) should emphasize uncertain top positions. The signal could also be a global change in retrieval weight.

Unchanged observed_event_direct on five arms, two exposures each for history 845 and prospective 1,438. Read shared metadata like 40505, score only these roles. Authenticate 40469 scalar and angular physical increments against 40505 on every assignment by exact uint32, prior including weighted native as 40512 and complete post-restore scores against 40512 by SHA. Fit report calibration [a,b,0] for rank, sharp and winner, signed 40469 calibration for controls. Price independently at fixed physical increments and transplanted retrieval calibration in both directions between each new arm and 40469 scalar. Check the formula-mass target and independent within-formula price identity. Seal full and products offers, coefficients, support signatures and output arrays by hash across both roles before loading the pre-existing 40515/16 post-issue labels. No additional roles, protected or test data.

Primary rank vs scalar on products RR@25 with every missed owner counted, .85 members plus .15 C3 history and all prospective equal. Compare three new arms vs scalar and angular, rank vs sharp and winner, scalar vs angular, and each transplant vs the scalar and own model. Both policy comparisons and rank and scalar products vs full. Family simultaneous 95% over all registered RR differences in each roster, and separately the NLL within each formula, between formulas and total on retained answers per policy and role. Use 8,192 family draws as in 40515/16. Count losses and gains of top-one and paid slots, cell-specific effects and all-rival and symmetric hardest-rival contests on products. Keep actual incremental physical score distinct from the sum accounting for native removal.

Also audit the [40576](2026-12-12_discovery_observed-support-innovation.md) same-signature question at fixed scalar calibration on products. For an infinitesimal increase in weighted native coefficient inside each class, preserving all class masses, structural NLL derivative at scalar is E[U|answer class] − U_answer, second derivative Var(U|answer class). The identical formula holds on a fixed within-formula subset. Test the whole formula, identical-support class, exact FP32 physical tie, same support plus exact tie, same support excluding exact ties except the answer itself, and same support removing the answer's physically near ties (|ΔD|≤1e−5). Separately the strongest scalar rival from the answer's class. Restrict each subset to owners with a rival, bootstrap each conditional mean derivative simultaneously by family using ratio resampling. Verify sign using a differential fixture. This is a mechanism check, with no fitted coefficient or new decisions.

Prediction rank .549/.762 history/prospective, sharp .546/.758, winner .547/.760 vs scalar .545285/.757743. Expect rank physical under scalar calibration to keep over half the RR gain, structural NLL rank +.005…+.025 over scalar, winner more firsts at lower RR than rank. Uncertain if the direction within shared-support classes remains positive at scalar, as full restoration overshot. Expect derivatives +.01…+.10 in shared classes and negative in exact physical ties with an effective rival. No promotion inference or leaderboard conversion.

CPU fixtures two CPUs 3 GiB 37s .003 CPU-h .7 anonymous and 1.2 RSS vs .001 and .5 import minimum. Priority 2 direct issue with lead approval, two CPUs 4 GiB host 5 device, CUBLAS_WORKSPACE_CONFIG=:4096:8, 58s bound under contention, 16–27 GPU-s .006 CPU-h, 3.3 RSS 2.3 anonymous 2.7 device vs 40505 15.7 CPU-s 3.25 RSS 2.2 anonymous and 2.69 reserved. Minimum includes signed inputs, four projected 5-model passes and staging. Price issue two CPUs 4 GiB 41s .005 CPU-h 1.5 anonymous 2.5 RSS vs .002 CPU-h and .67/1.14 40568. CPU grades two CPUs 5 GiB 62s per role .008 CPU-h and 1.8 anonymous/3.3 RSS vs .005 and 1.34/2.93 40516 plus bounded grouped moment computations. Record casmi.usage and scope peaks.

### 2026-12-12 · Before raw issuance

40630 four tests passed, 4.63s test time, .63 GiB anonymous. Trained calibrations and reader assignments checked independently on unbalanced groups and arbitrary paddings. Local derivatives and curvature checked against numerical finite differences, separating equal measured support from exactly equal physical effect. Use simultaneous slope intervals for subsets with at least ten eligible molecular families. Discard draws with a zero denominator in any such subset and require at least 99% of all draws retained. First-place turnover counts stable order with separate tie-aware credit.

### 2026-12-12 · 40661/62 products and full

40645 fit 26356521. [40656 direct issue](../../data/tmp/discovery_observed_event_20261212/odds_allocation_issue/issue/receipt.json) 47ce6773 at 16.98 CPU-s, 3.17 RSS/2.19 anonymous and 2.69 reserved device GiB. [40660 restored prices](../../data/tmp/discovery_observed_event_20261212/odds_allocation_issue/prices.json) c76d8db2 at 5.74 CPU-s and 1.17 RSS/.71 anonymous. Both controls reproduced all four raw increments bitwise and every restored score exactly. [40661 history](../../data/tmp/discovery_observed_event_20261212/odds_allocation_issue/history_grade.json) 2926752d and [40662 prospective](../../data/tmp/discovery_observed_event_20261212/odds_allocation_issue/prospective_grade.json) 31cf602c, 14.58/13.62 CPU-s, 2.98/2.99 RSS, 1.27/1.41 anonymous. Matched prior rankings and NLL in both roles. Retain 12,606,712 bytes.

|Physical reader|Calibration|History products|Prospective products|History full|Prospective full|
|---|---|---:|---:|---:|---:|
|Angular|0,0|.526516|.744809|.527310|.741229|
|Scalar|.5563,.3875|.545285|.757743|.545421|.753892|
|Rank|.5634,.3407|.544109|.757853|.544599|.753999|
|Sharp|.5622,.3659|.538025|.760362|.537678|.756079|
|Winner|.5640,.3701|.540862|.760369|.539139|.756458|
|Rank|Scalar|.543990|.757830|.543885|.754625|
|Sharp|Scalar|.537398|.760147|.537191|.755779|
|Winner|Scalar|.540367|.759952|.539523|.756289|
|Scalar|Rank|.545456|.757454|.545580|.753551|
|Scalar|Sharp|.545285|.757460|.545423|.753574|
|Scalar|Winner|.545518|.757453|.545658|.753563|

Products history and prospective vs scalar with family simultaneous 95% intervals over 44 RR comparisons. Rank −.00118 [−.01046,+.00811] and +.00011 [−.00745,+.00767]. Sharp −.00726 [−.01636,+.00184] and +.00262 [−.00540,+.01064]. Winner −.00442 [−.01510,+.00625] and +.00263 [−.00543,+.01068]. Rank at fixed scalar calibration differs by −.00129/+.00009. Changing the calibration alone moved every decision <.001 on aggregate, so the changes in ordering follow the trained physical reader across these particular similar calibration pairs. Primary RR did not reach either forecast. Historical RR is the preregistered .85/.15 score. First place and conditional NLL below use raw counts.

|Products|Structure NLL H/P|Formula NLL H/P|First gains vs losses H/P|Paid gains vs losses H/P|
|---|---:|---:|---:|---:|
|Scalar|1.29508/.59943|.10485/.04712|—|—|
|Rank|1.29231/.59116|.11282/.04767|8 vs 9 / 19 vs 20|0 vs 3 / 1 vs 0|
|Sharp|1.30486/.58705|.11228/.04861|4 vs 11 / 24 vs 19|2 vs 4 / 1 vs 1|
|Winner|1.28031/.58727|.12372/.05173|6 vs 11 / 24 vs 17|2 vs 3 / 0 vs 0|

Within-formula rank NLL moved −.00277 [−.04010,+.03456] history and −.00828 [−.02621,+.00965] prospective. Formula +.00797 [−.00987,+.02580] and +.00055 [−.00374,+.00485]. Total +.00520 [−.03600,+.04639] and −.00772 [−.02607,+.01062]. Intervals simultaneous across 63 retained NLL contrasts separately per policy and role. Rank changed 38/44 historical RR up/down and 49/45 prospective, practically canceling. None of 17 historical first turns and three of 39 prospective involved a wrong top formula. Against 45,849/128,452 same-formula rivals the average per-owner preference rate changed −.00060/+.00002. Against the strongest rival under the larger of the two posterior probabilities it changed −.00391/+.00081.

Winner gained firsts on prospective as forecast. Its RR gains concentrate outside timsTOF (.67138 → .68100), while timsTOF falls .83966 → .83565. Sharp .67781/.83866 and rank .67272/.83860 on the same two cells. Prospective clear .75811 → .75857/.76097/.76117 for rank/sharp/winner. History C2 NP .57750 → .57441/.56760/.56740, non-NP .76527 → .76488/.75561/.76777 and low-lit .45945 → .46368/.46079/.45790. Descriptive only. This trial gives no consistent reason to change the incumbent loss.

### 2026-12-12 · Marginal value of restoring retrieval weight

The frozen scalar derivative of NLL in the direction of increasing weighted native. Each row conditions on at least one rival under its own restriction. Intervals are simultaneous 95% across conditional slopes per role.

|Subset|History owners|Slope [95%]|Curvature|Prospective owners|Slope [95%]|Curvature|
|---|---:|---:|---:|---:|---:|---:|
|Same formula|511|+.2433 [.1317,.3549]|.8939|1,227|+.0438 [−.0143,.1019]|.7083|
|Same signature|226|+.0527 [−.0412,.1466]|.3255|420|+.0836 [−.0024,.1696]|.3634|
|Strongest same signature|226|+.0758 [−.0199,.1715]|.1930|420|+.1049 [.0191,.1907]|.2935|

No retained answer tied its same-formula rival on the FP32 scalar physical response. Within same-signature comparisons, excluding near ties changed none of the estimates at shown precision. Exact ties cannot test the negative derivative prediction. A positive local derivative means further native restoration increases log loss. By convexity of the within-class conditional loss along this affine direction, the measured positive derivatives explain why even a partial uniform return toward full native hurts the empirical mean at these weights. Uncertainty includes zero for the whole same-signature subset on both roles. The differing structures of the two panels make a single aggressive correction extrapolated from history unconvincing.
