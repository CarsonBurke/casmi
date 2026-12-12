---
date: 2026-12-12
line: discovery
arm: fit-rare-prior
status: completed
result: "70,902 FIT. 14 of 15 supplied LIPID MAPS answers leave top 128 on raw menus, seven recover under pooling. Raw fixed-menu RR gain +.000027 [−.000044,.000099]."
topics: inverse, architecture, training-recipe, formula-adduct, eval-protocol
code: scripts/discovery/fit_routes_support.py, scripts/discovery/fit_rare*.py
scratch: data/tmp/discovery_fit_rare_20261212/
---

## 2026-12-12 · Does a rare library need a different unit of regularization?

Records search for membership, fit-prior and selection-prior found [39613](2026-12-12_discovery_fit-prior-honest.md), [39398](2026-12-12_discovery_selection-prior.md), and [39565](2026-12-12_discovery_selection-chemistry.md). Two direct donors saw no reached LIPID MAPS answers and learned log odds below −10. The penalty on an effect of one raw logit is proportional to its feature's mean squared deviation from the native leader. That can approach zero on rare categories. A truly exchangeable-set prior is a different hypothesis from six independent effects or a binary indicator for presence in any source. These heterogeneous catalogues can overlap. Do not add their probability masses.

Collect total mass and six marginal masses over all admissible raw hypotheses in the [FIT gate](2026-12-12_discovery_fit-routes.md) before top 128. Include exact frame owner and address masking, each tile once even with overlapping prefixes. This is a read-only side output. Review profile before full use. Compare against direct logsumexp in double precision on real profile frames, plus stress fixtures on zero support, tiny masses and overlapping sources. The 10.1 billion price pass has a 15.3 billion rectangle, about 122GB extra reads and <.08s ideal memory bandwidth, ~11k launches. Predict .05–.2 ms per tile, <2% of total based on 39597. Additional retained payload <2.1 MB. Standalone compiled stress fixtures under mlq priority 2, 2 GiB each host and device, 2 CPUs 19s, expect .002 CPU-h 4–7s, ~1 GiB RSS .75 anonymous and .15 device vs 2s imports, compilation and 15MB synthetic inputs. No additional raw pass.

Separately audit the fixed prior under the supplied genuine FIT competition. Keep all 39613 non-membership weights fixed. Reconstruct direct inner calibration with the same family-separated halves. Compare learned slopes to unscaled unit-variance Gaussian shrinkage on raw effects, partial pooling with a shared Gaussian mean plus independent unit-variance deviations, one shared coefficient per membership, a single any-membership coefficient, and erased membership. Use the same donor pair and never tune across folds. Inspect mass allocated to overlapping sources, effective support from within-menu variation, posterior loss and RR at 25 on entirely separate scoring families. Count outside cases as zero, condition log loss on reach and account for the transported outside alternative separately. Predict a gain below .001 RR from any shrinkage despite apparent instability. On held answers the partially pooled fit should lower NLL by .001–.004, with LIPID MAPS itself responsible for <.001. Expect fully exchangeable source effects to hide systematic differences between natural-products collection, metabolic registries and large curation programmes.

CPU controls 2 CPUs 3 GiB 35s .002 CPU-h .65 anonymous vs 1.6s imports and .45 GiB. GPU replay priority 2 2 CPUs 4 GiB host 9 device 31s each, estimate 14–20 GPU-s, .005 CPU-h 3.6 GiB RSS 2.2 anonymous and 7.5 GiB device vs 39613 worker 10.35s 3.44 GiB RSS 6.76 device, plus four held passes. CPU held diagnostic 2 CPUs 4 GiB 40s forecast .004 CPU-h 2.5 GiB RSS 1.6 anonymous vs signed source checks, .7 GiB images and score table, 2.4s import. No model release, no effect on the scheduled training menus, no other roles.

### 2026-12-12 · Verification and fit controls

39670 streaming 171×8,192 case with stride changes, empty owners, overlapping bits and a source 800 log units below the maximum matched direct double precision logsumexp. .0432 ms per frame, .039 GiB device reserved, 3.41 CPU-s, 1.37 RSS, .85 anonymous. 39669 production profile on 96 real tiles with three independent probes increased combined stable selection and mass time .505→.544ms, about .24% of end-to-end. Keep this readout. All unpruned masses refer to the legal structure hypotheses at the gate before the separately fitted outside alternative.

39697 five gradient/aggregation checks plus a pooling test passed. The separation fixture failed because its hand count for deviations from the native leader missed one marked alternate on the second query. Correct that expected count from 3 to 4 of 12. Repeat same seven tests under the existing caps. For calibration add lipid-only erasure. Primary partial pooling vs original. Report family-clustered Bonferroni intervals over all six contrasts in RR and complete log loss. Keep the outside model fixed, recomputing its supplied entropy and gap under each intervention. Use only cross-fitted inner donor responses and direct labels when fitting alternative indicator terms, and a fresh process after score sealing for grading. No adaptation of the actual 39613 model.

### 2026-12-12 · Signed scope

39702 all seven analytic tests passed with .42 GiB anonymous, including four Hessians, pool-vs-any, exact collapsed log mass under overlaps and sparse separation. Reissue original log odds at 39613 on the supplied 39594 menus with an independent exact-memory check and a comparison to each original regularized objective. Alternatives retain all six count features and all graph and spectrum terms. Fit the six binary effects only, or their specified constraints. The regularization intervention is conditional on the remaining estimates. Read all-sweep prefilter masses separately when the unpruned receipts close. Priority 2 GPU replay and CPU opening approved under the existing caps.

### 2026-12-12 · Frozen alternatives

39712 [conditional tape](../../data/tmp/discovery_fit_rare_20261212/issue/receipt.json) 54d8418146663a7af01ac075ad744a36e1524be3085e48030d561c5d23c75040. Reproduced all fitted donor memories exactly. Reconstructed donor objective errors below 3.2e−8. 11.86s, 12.48 CPU-s, 4.24 GiB mapped RSS, 2.15 anonymous, 6.60 device allocated and 6.80 reserved. The LIPID MAPS raw-effect ridge precision is 3.42e−6 to 9.71e−5. Partial pooling moved the fitted −10.697, 2.336, −.253 and −10.846 to −.178, 1.868, .199 and −1.200. No scoring-family outcomes used for these shifts. Grade under the registered CPU budget.

### 2026-12-12 · Supplied competition

39736 [held FIT grade](../../data/tmp/discovery_fit_rare_20261212/grade.json) 5bf040e31213cf92e4bdb8ce65afcae18b9b89adef872df039cea17f648e7f85, 7.43 CPU-s, 1.35 GiB RSS, .88 anonymous. Partial pooling changed only 32 leaders. RR@25 moved .543911→.543983, +.000073 [−.000066,.000212]. Complete NLL moved 2.125831→2.123795, −.002036 [−.005059,.000987]. Independent unit-normal shrinkage gave +.000054 and −.002029. The 95% intervals cluster 42,677 families and correct for twelve contrasts. These are training diagnostics.

Sharing one coefficient per membership cost .000131 RR [−.000445,.000183]. Replacing the indicators by a single presence flag cost .000932 [−.001382,−.000481]. Erasing all cost .003845 [−.004627,−.003063]. Membership multiplicity carries evidence. The fitted data give little resolution on some source identities. Of 2,112 distinct retained answers with any membership, all 15 LIPID MAPS answers also belong to ChEBI, 13 to COCONUT and 11 each to LOTUS and HMDB. Every NPAtlas answer also belongs to COCONUT, 20/21 to LOTUS. Fisher information for a LIPID MAPS logit with all others fixed is only 1.47 across all reached queries.

All 15 LIPID MAPS answers fell in the two folds whose respective donors had zero such answers. Original conditional probability summed to 4.57 LIPID MAPS answers across reached queries, partial pooling to 12.84. Removing only this penalty rescued four first choices and lost none. It improved NLL by .002038, larger than predicted and nearly the whole effect of pooling. No production changes.

### 2026-12-12 · Pre-cut mass and support plan

Use the seven streaming log masses from [FIT routes](2026-12-12_discovery_fit-routes.md) and the signed 39712 interventions. On all legal physical scores before pruning, report exposure and allocated mass per source, how much survives 128 and how often no representative survives. Predict average retained probability above .80 and LIPID MAPS mass below .002 per query. Condition on a physical candidate being the answer. The fitted outside probability only applies to the retained competition.

Test partial pooling, LIPID MAPS erasure and full erasure. Evaluate fixed-128 outcomes and bound omitted-support changes to the full log normalizer, NLL for retained answers and possible new first choices. For a bit penalty, complement the indicator and factor out the negative change. Expand each resulting product of positive factors into intersections and use marginal Fréchet bounds per intersection. For winner bounds, a single omitted pattern cannot exceed the cutoff price or any matching marginal or complement. Allow one half ULP plus 1e−5 log units per stored marginal as a numerical sensitivity budget. Reject inconsistent inputs. Expect the largest absolute error on the sparsest groups, with population RR impact of partial pooling below .001. No further pass over the 10.1 billion prices or intermediate model tuning.

Fixture CPU job 2 CPUs 3 GiB 32s, .002 CPU-h, .55 GiB anonymous versus .45 imports. Raw opening 2 CPUs 5 GiB 53s, .005 CPU-h, 1.5 anonymous and 2.6 GiB RSS versus signed menus, 2s imports and about .7 GiB mapped. No other roles.

### 2026-12-12 · Support validation

39809 passed numerical sensitivity and malformed-input tests. Three synthetic intersection fixtures failed the mass-box guard because separate floating point reductions of identical positive values differed by an ULP when every omitted point had one bit. Use small integer weights in those exact-marginal fixtures. Keep the strict check and the separate mixed-precision test. Repeat under the same budget.

### 2026-12-12 · Competing hypotheses

39814 all five support fixtures passed with .48 GiB anonymous. [39815 raw FIT](../../data/tmp/discovery_fit_rare_20261212/raw.json) a67358bf626330e0b847277807654bd736d10b62e78941f937bf80ff9fbd335c. 6.32 CPU-s, 1.78 GiB RSS, .88 anonymous. Mean omitted mass .061154 across all 70,902 owners, median .022944. 15,583 lost more than a tenth. Total 10,112,993,738 prices, 65,960 reached. These probabilities condition on some offered physical compound. Membership overlaps.

|Source|Owners exposed pre-cut|At least one retained|Mass sum pre-cut|Mass kept before renormalizing|Expected given hit|Observed hit|
|---|---:|---:|---:|---:|---:|---:|
|COCONUT|70,891|29,965|1653.08|1621.46|1550.55|1432|
|LOTUS|70,826|4,607|181.82|178.58|154.79|145|
|ChEBI|70,869|24,390|1422.46|1413.56|1357.74|1336|
|HMDB|70,761|11,420|890.45|887.76|852.09|824|
|LIPID MAPS|66,157|244|26.00|25.87|21.08|11|
|NPAtlas|70,390|2,390|46.52|45.26|36.15|25|

Partial pooling changed 51 retained first choices and fixed-menu RR by +.000027 [−.000044,.000099] vs .537536. Under the stated log-mass error envelope at most 11 additional first choices could come from the unseen tail, and full-support mean NLL on retained answers changes between −.000119 and −.000047. Erasing only LIPID MAPS gave +.000008 RR [−.000029,.000046], full-support NLL shift −.000084 to −.000040. Erasing all six cost .004420 RR [.003690,.005149], NLL cost .02918 to .02962. RR intervals are simultaneous over the three contrasts. NLL ranges are numerical and partial-identification bounds under the declared tolerance, with no sampling uncertainty included.

The signed physical answers carrying LIPID MAPS changed from 15 supplied to 11 raw, with nearly opposite probability imbalance. All 11 also belong to the first four sources. Audit the exact overlap by physical drawing and owner across both menus, source equality on shared drawings, and entry vs exit mass by scoring fold. Hypothesis that the same rare source was censored on folds with large penalties and exposed on high-prior folds. No fitting. One CPU diagnostic 2 CPUs 4 GiB 42s, .004 CPU-h 2.2 GiB RSS / 1.3 anonymous vs 39736 and 39815, .7 GiB maps, .45 imports and two brief folds over 9M signed slots.

### 2026-12-12 · A prior can remove exactly the cases needed to audit it

39876 [physical crossing](../../data/tmp/discovery_fit_rare_20261212/crossing.json) 3c4ffdd8638707998b6cd5a83182c62e61fc341fa2815bd983aa56ed51596f43. 6.36 CPU-s, 1.70 GiB RSS, .70 anonymous. Across both policies, 6,133,978 common owner–drawing positions, 75 carrying LIPID MAPS. Zero source or formula mismatches. The largest native discrepancy was 2.48e−5. Reconstructing the raw score as supplied calibrated energy plus the exact raw branch effect gave a maximum discrepancy of 2.29e−5 overall and 6.39e−6 for LIPID MAPS.

Only **one** LIPID MAPS answer in common. Of the 381 answers displaced by the raw competition, 14 carry this bit, ten from receiving fold 1 and four from fold 4. Of the 1,980 newly visible answers, ten carry the bit, eight from fold 2 and two from fold 3. All folds had access to these source records before the cutoff. The sum of their pre-cut probabilities across queries by fold was .00042, 19.408, 6.595, .00038. Conditional calibration on reached answers reverses because the large negative coefficients have already censored their source in half the folds.

All fourteen displaced answers were offered pre-cut. Seven lost the entire formula and seven retained another structure with that formula. Under the 39815 sensitivity assumptions and ±.0005 log score reconstruction error, partial pooling would restore the latter seven inside 128, recover none of the first seven and keep all eleven raw positives. This is a counterfactual on the identified answers. We do not know from these aggregates how many unrelated answers would be displaced by moving the cutoff. Recommendation for a subsequent fit is a prior on the raw log effect and direct monitoring of pre-cut mass by donor. Keep 39613 unchanged. Separate small CPU fixtures verify physical joins and rank bounds within the remaining .0022 CPU-h budget, 2 CPUs 3 GiB 18s vs 3.3s and .48 GiB imports.

39882 three fixtures passed, including exact post-shift rank checks on 90 small inventories. 3.54s pytest, .47 GiB anonymous. Among owners reached by both policies and source positions they share, conditional expected LIPID MAPS counts are 4.3213 supplied and 3.4646 raw. The ten incoming answers enter with 656 new source positions. Those new positions carry an expected count of 15.2262 on raw hits. The aggregate discrepancy largely follows who survives the gate.

Total retained interventions and diagnostics 47,598,314 bytes, all FIT-only. The calibrated model and every signed consumer remain unchanged.
