---
date: 2026-12-12
line: discovery
arm: observed-cross-scale
status: completed
result: "39929–30. Against restricted, historical RR rises .47916→.48916 matching local scales, then .50067 changing direction. Formula evidence accounts for +.01811 [.00390,.03231] in the two-order attribution."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_cross_scale*.py
scratch: data/tmp/discovery_observed_cross_scale_20261212/
---

## 2026-12-12 · Does supervision change directions or merely magnitudes?

Search for path-mass, chemistry scale and formula temperature located [39283–84](2026-12-12_discovery_observed-path-mass.md), [39347/48](2026-12-12_discovery_path-opportunity.md), and [39867–68](2026-12-12_discovery_observed-cross.md). At fixed offers the historical products formula NLL fell .828→.293 after learning on actual competing compositions. Changing the common temperature of the chemistry could reduce overconfidence without supplying better evidence about relative preferences. Test that separately from changes in which compositions or isomers the model considers plausible.

Keep signed 39862 products across 1,438 prospective and 845 historical queries. Reconstruct both roles and freeze every diagnostic score and address by hash before opening any outcomes. Inputs are the candidate-local chemistry increments and original pre-reader log scores. Old is restricted for the matched training denominator contrast, or repeat to assess transfer to prior decisions. New is cross. No training or score selection. Diagnostic interventions are never model or release candidates.

1. Rescale all old chemical logit differences by one number per population, then separately one per acquisition. Use the ratio of new to old RMS after subtracting owner means, with equal weight per supported acquisition. Include fixed half and double scales without learning any calibration.
2. Factorize the posterior into normalized probabilities of each formula and probabilities of each structure conditional on that formula. Physical formula evidence equals the logsumexp within that formula after chemistry minus its original logsumexp. Center those log increments across formulas per acquisition. Center physical structure increments separately within each formula. Multiplication of a centered increment by a positive scalar preserves direction. Set magnitudes to the new RMS, either once over all supported groups of the population or locally per owner and per formula. If an old vector is constant, no scalar can give it directional information. Attribute all newly appearing variation to direction. If a new vector loses all variation, attribute that to scale. Recompose using the old owner partition to keep the tie tolerance stable. Verify that the corresponding shift of cross scores alone has no material effect on credit.
3. For each owner, calculate the contribution of scale and direction by averaging both orders of replacing them. Separately calculate formula and structure contributions by averaging both substitution orders. Check summed effects for every retained loss and every query RR. Charge missing owners zero for ranking. Estimate paired family intervals with 8,192 draws for both old arms. Primary contrasts cross minus local scaling and local scaling minus old. Use the 85/15 historical mixture for RR and unweighted retained hits for NLL, with family intervals conditioned on fixed interventions. Population scale estimates use only score geometry and are held fixed during bootstrap.

Predict local scale matching explains 40–70% of the observed formula NLL change on historical, under half of the RR change. Cross minus local scaling vs restricted +.012 historical and +.004 prospective. If residual directions matter, inspect where the old and new chemical increments reverse true–rival order and whether these cases carry the gain, including in historical heavy550. Heavy and NP cells are descriptive. These are adaptive diagnostics on exposed panels. No other roles.

Use CPU only. Fixtures plus score publication each via 2 CPUs 3 GiB 35s, .003 CPU-h, 1.5 GiB RSS .85 anonymous vs [39263](2026-12-12_discovery_observed-path-mass.md) 4.70 CPU-s 1.10 RSS .64 anonymous and ~130 MB score matrices. Each grade 2 CPUs 5 GiB 50s, .006 CPU-h, 3.2 GiB RSS 1.6 anonymous vs 39867/68 14.5–15.9 CPU-s, 2.99 RSS 1.40 anonymous. Store only receipt and reports.

### 2026-12-12 · Readout fixed

39906 four synthetic fixtures passed, .48 GiB anonymous. Independent owner and formula shifts, masks, vanished and emerging contrasts, exact scale recovery and a direction reversal. [39911 receipt](../../data/tmp/discovery_observed_cross_scale_20261212/receipt.json) 7b6aa3dc2a8045a1070fe55169656e3de5cb6638eb81ea058fbe22a0edd455ef. 4.16 CPU-s, 1.11 GiB RSS, .66 anonymous. For restricted→cross, whole-population scales .775 historical and .873 prospective. Between-formula scales .770/.852, within-formula .732/.831. Median cosine of centered formula evidence .947/.990. One previously constant within-formula contrast emerges on prospective.

Lock 54 simultaneous RR comparisons and 24 retained NLL comparisons. Use the highest total-probability incorrect formula under each original model as the fixed formula rival and its highest-priced incorrect same-formula isomer as the structure rival. A directional reversal requires physical evidence changes on opposite sides of zero by more than .00001 nats without counting priors as chemistry. Contrasts and candidate addresses fixed. CPU fixtures on decomposition and attribution again 2 CPUs 3 GiB 35s .002 CPU-h vs 3.8s .48 GiB imports. Role grades use the planned budget.

39924 passed the attribution and restricted-role fixtures. The synthetic rival example was missing the physical drawing identifiers used to detect padding. Supply unique live identifiers per position and rerun under the same fixture budget.

### 2026-12-12 · Scale helps calibration, changed direction helps the hard choices

39926 all three attribution and selection fixtures passed, .62 GiB anonymous. [39929 history](../../data/tmp/discovery_observed_cross_scale_20261212/history_grade.json) 8f82f54d and [39930 prospective](../../data/tmp/discovery_observed_cross_scale_20261212/prospective_grade.json) 3fbd9d04 reproduced the 39867/68 references. No change to any RR attributable to the arbitrary score anchor under either comparison. 15.49/13.79 CPU-s, 2.95/2.96 GiB RSS and 1.27/1.39 anonymous.

|Restricted vs cross|Historical RR|Prospective RR|Historical formula NLL|Historical structure NLL|
|---|---:|---:|---:|---:|
|Restricted|.47916|.71774|.8281|1.8310|
|Half chemistry|.48480|.71356|.3583|1.5895|
|Double chemistry|.45453|.70250|2.0095|2.9086|
|Population RMS|.48170|.71943|.5962|1.6753|
|Acquisition RMS|.48921|.72040|.4260|1.6710|
|Population RMS by level|.48237|.71902|.5768|1.6527|
|Local formula scale|.48445|.71772|.3744|1.8310|
|Local isomer scale|.48176|.71946|.8281|1.6792|
|Both local scales|.48916|.71929|.3744|1.6792|
|Direction change only|.49377|.72304|.5682|1.8996|
|Formula response only|.49571|.72152|.2931|1.8310|
|Isomer response only|.48101|.72017|.8281|1.7250|
|Cross|.50067|.72435|.2931|1.7250|

Historical matching local scales first gains .009995 [−.001533,.021523], with +.011518 [−.004395,.027431] still available from direction. On prospective the corresponding two effects are +.001544 [−.002535,.005624] and +.005063 [−.002142,.012269]. Matching local scales first on repeat gives historical .48724→.49317 and prospective .71921→.72143. Extreme cases respond strongly. On historical heavy550, restricted .4725→.5368 local→.5699 cross. Low-literature .3933→.3970→.4154.

Averaging both orders of intervention on restricted, historical scale contributes +.00845 RR [−.00105,.01795], direction +.01306 [−.00170,.02783]. Changing formula evidence contributes +.01811 [.00390,.03231], isomer evidence +.00341 [−.00555,.01237]. Against repeat the corresponding formula contribution is +.01640 [.00163,.03118] and isomer −.00297 [−.01434,.00840]. These are different paired decompositions of the same effect. No attribution supplies an independent estimate of generalization.

The historical formula NLL decrease vs restricted decomposes into scale −.36444 [−.57874,−.15014] and direction −.17065 [−.32722,−.01407]. Conditional structure NLL scale −.16321 [−.25444,−.07197], direction +.05719 [−.02320,.13759]. Prospective formula NLL scale −.04247 [−.08191,−.00302], direction −.05019 [−.10434,.00396]. The observed fraction of the historical formula loss reduction from scale depends on order, 85% applied first and 68% symmetrically. The latter was inside the forecast.

### 2026-12-12 · Selection check plan

Against the highest-mass wrong formula under restricted, chemistry reversals favoring vs opposing truth were 50 vs one historical, including 17 vs zero heavy550, and 16 vs six prospective. This selection favors measuring improvement. Records search for rival and selection found [far-rival exposure](2026-11-23_farrival_far-rival-loss-anatomy.md) and [39565](2026-12-12_discovery_selection-chemistry.md). Before interpreting the change as better attribution of chemistry, compare every alternative with equal weight per owner and compare against the strongest pre-chemistry rival. Separately select the strongest rival under cross to measure the opposite selection bias, and the rival with highest maximum normalized posterior across both arms, invariant to swapping them. For formula comparisons, check uniform within-group physical evidence to distinguish chemistry-prior agreement from a direct effect of new chemistry with equal starting weights. No adjustment of model, score or training data. Use the same exposures and raw receipt.

Primary estimate is the change in pairwise physical preference with half ties among all formula rivals, equal weight for each hit owner with at least one rival. Predict historical +.03, prospective +.007, near zero for isomer preference. Expect fewer positive reversals when choosing the new leader. Compute 8,192 simultaneous family contrasts across four rival selections and three definitions of evidence, conditional on each set of eligible owners. Fixture and both CPU grades under the same caps and expected costs as 39926 and 39929/30, no GPU or additional prediction data. This is an adaptive check.

### 2026-12-12 · Direction survives independent rival selection between formulas

39972 two passing tests for model-swap invariance, unequal numbers of rivals and tie handling. [39976 history](../../data/tmp/discovery_observed_cross_scale_20261212/history_rivals.json) 255928f0 and [39979 prospective](../../data/tmp/discovery_observed_cross_scale_20261212/prospective_rivals.json) aa782dfa used 15.23/13.76 CPU-s, 2.87 GiB RSS, 1.21/1.31 anonymous. Total retained 944,232 bytes. Every original rival count agreed.

Across all 5,485 competing formulas on 362 eligible historical queries, equal query weight, restricted→cross improved physical preference .88225→.93989, +.05764 simultaneous [.03000,.08527]. Against repeat +.04532 [.01839,.07225]. Using uniform prior weights among a formula's retained structures preserved +.0522 [.0277,.0767] vs restricted. Across 4,943 formulas on 720 prospective queries +.00780 [.00017,.01544], against repeat +.00984 [.00091,.01878]. Uniform within-formula +.0111 [.0022,.0200] vs restricted. Intervals simultaneous across twelve comparisons for each role and reference arm. The training change improves relative preferences even when the within-formula prior is flat.

|Historical rival selection|Changed toward truth|Changed away|Physical preference change|
|---|---:|---:|---:|
|Strongest under restricted|50|1|+.13536|
|Strongest before chemistry|27|4|+.06354 [.02111,.10596]|
|Strongest under cross|32|9|+.06354 [.01168,.11540]|
|Largest posterior under either model|47|5|+.11602 [.06023,.17181]|

Historical heavy formula preference +.0883 over all alternatives and 15 favorable vs zero unfavorable reversals against the symmetric hardest rival. Historical low-literature +.0617 over all alternatives. The effect is larger on single acquisitions (+.0973 historical and +.0226 prospective) than on multiple acquisitions (+.0389 and +.0055). These are descriptive cells.

Within one formula the story differs. Across 45,849 isomers on 511 historical queries, physical preference moves .9060→.9065, +.0005 [−.0074,.0085]. Across 128,452 on 1,227 prospective queries, .9546→.9548, +.0001 [−.0026,.0028]. For the historical symmetric hardest isomer it is .5147 both times, 21 gains and 21 losses. Along with the stronger posterior against those isomers this suggests that the new magnitude of evidence usefully balances the prior without resolving the main ambiguity in relative physical evidence. The strongest historical formula result exceeds the preregistered prediction, while the prospective result and the isomer null are near forecast. These experiments establish effects on the selected supports. They leave unanswered how to learn which close isomer explains an acquisition.
