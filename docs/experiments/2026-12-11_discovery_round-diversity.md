---
date: 2026-12-11
line: discovery
arm: round-diversity
status: completed
result: "38261 TRAIN supplied formula 18,038. Nine .58078 vs seven .57545 Δ+.00533 simultaneous [.00322,.00744], rotated pair .54135 Δ+.03943 [.03468,.04418], catalogue .52845 Δ+.05232 [.04791,.05674]. Near loss .16025 vs .16028."
topics: inverse, architecture, eval-protocol, metric-key
code: scripts/discovery/round_diversity.py
scratch: data/tmp/discovery_round_diversity_20261211/
---

## 2026-12-11 · Is there complementary evidence across the inverse treatments?

The records search for ensemble RR@25 found [a five-Forward gain of .02485 on historical W1](2026-11-28_ideate-system_forward-checkpoint-ensemble.md), with different data and different models. In [38204](2026-12-11_discovery_round-grade.md), catalogue .52845, pair .53156, views .53135, smooth .52984, regular .52534, local .48794 and combined .50115 all use the same score units. Those standalone outcomes are known and motivate this exploratory test. No parameter fitting, sweeps over subsets, owner selection or label-adapted scaling. No independent, leaderboard or deployment inference.

Use all seven signed [38199](2026-12-11_discovery_round-issue.md) score rows with prespecified arithmetic means over unrounded candidate scores (sum in float64, then round the mean once to float32). Core = catalogue, pair, smooth, views. Plain = core plus regular, i.e. all ordinary architectures. Without local = plain plus combined. All = without local plus local. Treat core as informed by the initial results. Compare each mean against catalogue, pair and views. Additionally compare all against plain and without local, and plain against core. Fifteen paired contrasts, one 95% simultaneous max standardized bootstrap interval across contrasts for overall RR@25, preserving 4,096 paired family draws, 18,038 TRAIN development owners on provided formulas with 446 unavailable targets and the original target-relative tie convention. Verify each standalone count against the 38204 physical order contract. All additional cells descriptive with per-metric simultaneous intervals. Replicate near .65 and .80, 438 reciprocal pairs and 169 exact condition matches. Scope limited to existing TRAIN grade. Do not grade sealed or raw evaluation cases.

Inspect owner RR correlations, per-owner best RR across the frozen readers as an oracle of *selection*, uniqueness of strict firsts and overlap of errors. A best-reader oracle uses outcomes and tells us how much structure diversity a selector would have to exploit. An average may rank a candidate first without any member of the average ranking it first. Quantify both directions of that effect. Do not infer conditional independence from diversity.

Before opening the tapes I expect core .548, plain .549 and all .546. I expect all seven to add at least .01 against pair, though local alone should contribute under .003 when added last. I predict pair vs catalogue owner RR correlation >.8, and >100 owners on which the two interaction models supply a strict first and none of the five regular models do. Expect at least 50/169 both correct for core. Increasing first coverage with no aggregate gain would point to difficult evidence arbitration. Little complementary coverage would point upstream of the changed training policy.

**Costs.** Reuse signed raw scores, controls, nearest and acquisition ledgers only. A single aggregated output, no new dense tape. CPU fixtures, 2 CPUs, 3 GiB cap 30s, expected 2–6 CPU-s vs 1.7s/.45 GiB import floor, 1.1 GiB RSS. Full calculation via cpujob 2 CPUs, 4 GiB cap 40s with native pools at 1. Predict 5–16 CPU-s (.0045 CPU-h), 1.7 GiB peak process RSS, .8 GiB anonymous. Lower bound ~3s, .55 GiB for authenticating 2.47 GB in one physical pass and reducing 88,171,434 scores per model, based on 38204. Stream bounded groups of owner rows. No GPU.

## 2026-12-11 · 38225 and 38226

[Code](../../scripts/discovery/round_diversity.py) at 87a75a799, SHA-256 94ddb119ab60959f4fc917a09fd0f57d31d96de8e9ec051c849d7bdc37315e90. [Tests](../../tests/test_discovery_round_diversity.py) passed 4/4 in 2.60s, .48 GiB anonymous. [Aggregate](../../data/tmp/discovery_round_diversity_20261211/report.json) SHA-256 59b2656209fa7c72a97d1f7ae58e62e887cc82254b808ae038ce7e6307c76e2a. Input score receipt 509a509e, fit f2e57ab3 and control grade 9405efa6 fully pinned. All seven standalone score counts match the archived answers and tie sizes exactly for every owner. Means also reproduced for every original nearest and reciprocal comparison.

| Reader | RR@25 | First | Recall@25 | vs catalogue simultaneous 95% | vs pair simultaneous 95% | vs views simultaneous 95% |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Catalogue | .528454 | .40204 | .84671 | | | |
| Pair | .531558 | .40564 | .85245 | | | |
| Views | .531349 | .40661 | .85034 | | | |
| Core | .556505 | .43115 | .86534 | +.02805 [.02431,.03180] | +.02495 [.02073,.02917] | +.02516 [.02106,.02925] |
| Plain | .566334 | .44076 | .87183 | +.03788 [.03373,.04203] | +.03478 [.03024,.03931] | +.03499 [.03073,.03924] |
| Without local | .575095 | .44927 | .87704 | +.04664 [.04199,.05129] | +.04354 [.03861,.04846] | +.04375 [.03922,.04828] |
| All | .575447 | .45019 | .87704 | +.04699 [.04228,.05171] | +.04389 [.03883,.04895] | +.04410 [.03946,.04873] |

The seven-model score improved 5,145 and harmed 2,067 owners compared with catalogue. Against pair these counts were 4,992 and 2,331. All RR intervals above use the same 15-contrast maximum. Adding regular to core gained .00983 [.00746,.01220]. Adding both interaction treatments to plain gained .00911 [.00625,.01197]. Adding local last gained .00035 [−.00177,.00247]. The combined recipe also changes binning, loss and channel omission. Those gains cannot be attributed to one architectural change. The all forecast was low by .02945.

### Why seven imperfect readers help

The catalogue RR correlation with pair was .854, with views .833, smooth .808, local .730, regular .735 and combined .651. On 3,217 queries all seven had an untied correct head. On 6,798 none did, including 446 misses. One or both interaction recipes had an untied correct head on 901 where every ordinary recipe failed that criterion. Local alone was uniquely right on 327 and combined alone on 469. Those predictions exceeded the >100 prior. The owner-wise best-of-seven oracle obtained .71405 by consulting the answers. Its best-of-core counterpart reached .64428. These are selection bounds on exposed targets.

The seven emitted 11,240 queries with at least one untied correct head. Averaging converted 8,088 of those, lost 3,152, and added 32 that no single model had first. Its main advantage is resolving disagreements. A reranker restricted to existing first choices still loses the last kind of win. Measuring whether a better selection model generalizes needs fresh multi-model tapes generated by fully excluded teachers.

| Rival subset | Catalogue RR | Seven mean RR | Δ near loss | Δ far loss | Δ nearest win |
| --- | ---: | ---: | --- | --- | --- |
| ≥.65, 6,343 | .44088 | .48355 | +.00010 [−.00487,.00507] | −.04277 [−.05090,−.03463] | +.00857 [−.00286,.01999] |
| ≥.80, 1,032 | .34541 | .38124 | +.00073 [−.01081,.01227] | −.03656 [−.05974,−.01338] | +.00145 [−.02972,.03263] |

Under the existing symmetric accounting almost all RR gain comes from reducing the far component. The model still has difficulty choosing the right close isomer. On 438 pairs assignment improved 313→327 and both independent decisions 118→119. With 169 fully matched acquisitions those counts were 126→134 [Δ−.01087,.10555] and 46→48 [Δ−.05872,.08238]. Core got 44/169 double wins, below my 50 prediction. Differences refer to the 38204 catalogue representatives rather than a standalone measured-drawing bank. Each interval covers the 15 contrasts in one diagnostic and stratum only. None accounts for previous model search.

### Memory and exact optimization protocol

38226 used 5.346 process CPU-s, 3.980 scoped CPU-s, 2.894 GiB peak RSS and .497 GiB sampled anonymous. RSS exceeded 1.7 GiB forecast. Although the primary reduction drops mapped pages after each block, sparse post-processing reopens scattered score locations across the 2.47 GB tape. Capture those known addresses during the original sequential reduction, then consult only the resulting sparse ledger. Verify all numerical results and comparison receipts bit for bit against 38226. Do not overwrite the original output. Estimate 4–8 CPU-s, 1.5 GiB process RSS, .65 GiB anonymous vs 3s and .5 GiB floor. CPUjob 2 CPUs, 4G and 28s. Additional tests under 2 CPUs, 3G and 27s, estimate 2–5 CPU-s and 1.1 GiB RSS vs 1.7s and .45 GiB imports.

## 2026-12-11 · 38234–38237 sparse parity

Six fixtures pass. 38235 did no numerical work because stdin was unavailable to the queued Python interpreter. 38237 used the identical steps in a command argument. The new reduction, SHA 90ac7ea5a1cc93a1e115417b2435b00fa4e02809334bc35806f4926eae150765, matched the entire 38226 result object exactly apart from code and resource metadata. Process RSS fell from 2.894 to 1.118 GiB, process CPU 5.346 to 4.481s. Sampled anonymous .526 GiB, scope memory peak .534 GiB. This is a before/after read with uncontrolled cache state. The earlier end-to-end outcome receipt remains immutable. All score tapes are retained.

## 2026-12-12 · Opportunity after catalogue rotation, before any new consensus score

Search for [rotating training rivals](2026-12-11_discovery_rotation-grade.md) found the same controls and a paired change of about +.0098 in each rotated reader. Both standalone scores and the original seven-model results have been seen. Use the two new frozen score rows with no new fit or weighting. As above, sum in float64 in the fixed order catalogue, pair, smooth, views, regular, combined, local, rot_catalogue, rot_pair. Round each mean just once to float32. Issue the equal means of all nine, both rotations and their four corresponding readers including the two fixed controls. Compare each against the seven mean, rotated pair and fixed catalogue. Also compare nine to both rotations and to the four. Eleven primary comparisons with the same simultaneous family statistic and same 446 misses. Diagnostic nearest and reciprocal comparisons retain their prior rules.

For a model-count opportunity curve, average the result over **all** subsets at each size without choosing members by outcome. No per-subset selection. Compute the expected performance of picking one member, averaging the scores and selecting the most accurate member using truth, all on the same random subset. Report results for k=1..9, first coverage, the effect of catalogue size (same 128/2048/10000 thresholds as 38204), and the number of correct firsts across members. The original seven cost no additional training. The two new inputs use the three validated rotation receipts. I predict .582 for all nine, .553 for two, .568 for four and diminishing average gains after k=5. I expect the nine-reader gain to come mainly from non-nearest rivals as before. This explicitly explores the TRAIN development grades.

Use monotonicity to discard score rows that cannot tie or outrank the target under any subset, and stop when all subsets have at least 25 certain better alternatives. For the ambiguous residue, compute all sub-averages by subset recurrence in bounded working memory. Compare against direct brute force on small adversarial fixtures and against the exact earlier grades. No per-candidate output, CPU only. Test budget via cpujob 2 CPUs 3G 32s, expected 3–9 CPU-s and 1.25 GiB RSS vs 2s import/specialization and .5 GiB anonymous. Full read via cpujob 2 CPUs 4G 48s. Expected 6–22 CPU-s (.0062 CPU-h) and 1.45 GiB RSS, .78 GiB anonymous vs ~4 CPU-s and .55 GiB anonymous to authenticate and reduce the 3.17 GB tapes. No per-owner-by-slate dense matrices.

## 2026-12-12 · 38256–38258 exact reference requirement

38256 passed all three fixtures including all 511 direct subsets. 38258 failed comparison to the original reader metrics after reproducing actual paid credit. No report was issued. The early exit at 25 universally better scores gives exactly zero credit for the full menu but does not preserve the count needed for decomposing near and far rivals. A target with 27 better candidates including two nearby ones can remain unpaid when all near rivals are removed. Treating the full rank as 26 rather than 28 gives spurious partial credit for that reduced menu. Restore exact counts for every declared standalone and fixed consensus via the original streaming count calculation. Keep certified short-circuiting only for the separate k-averaged paid scores. Verify all retained fixed subset outcomes match the exact realigned credit and replicate the full original checks unchanged. Repeat with same 4G 2-CPU budget, predicted 8–18 CPU-s and 1.6 GiB RSS vs ~4s and .55 GiB anonymous. Extra synthetic check 3G 2 CPUs, 32s, same estimate as before.

## 2026-12-12 · 38260–38261 rotating rivals and averaging

[Code](../../scripts/discovery/round_diversity_more.py) SHA-256 1445d2624b9706fc6b02aa7ed0957a2c0231171d97408cc5201cf2bc7636cdf9. [Aggregate](../../data/tmp/discovery_round_diversity_20261211/rotation.json) SHA-256 91c7791a05ebbc1984574644f9a13d966adc6f8d5c63f9e1fba8dc0f8d93a314. [Fixtures](../../tests/test_discovery_round_diversity_more.py) passed 4/4 including the saturated-count regression. All archived checks passed. The data remain TRAIN development, 18,038 queries and 10,668 families with the formula supplied. No predictions for hidden labels.

| Mean of scores | RR@25 | First | Recall@25 | vs rotated pair, simultaneous 95% | vs seven, simultaneous 95% |
| --- | ---: | ---: | ---: | --- | --- |
| Two rotations | .551862 | .42605 | .86013 | +.01051 [.00732,.01371] | −.02359 [−.02898,−.01819] |
| Four controls and rotations | .558192 | .43367 | .86503 | +.01684 [.01319,.02050] | −.01726 [−.02189,−.01262] |
| Nine | .580777 | .45598 | .87859 | +.03943 [.03468,.04418] | +.00533 [.00322,.00744] |

Nine improved 2,185 and harmed 1,666 vs seven. Its forecast missed by .00122 and four fell .00981 short. Nine beat four by .02259 [.01860,.02657] and fixed catalogue by .05232 [.04791,.05674]. Intervals cover 11 fixed contrasts per metric. The remaining 511-subset analysis averages all subsets of each size, with no search for a best subset.

| Number averaged | RR@25 | First | Best member chosen with truth, RR@25 |
| ---: | ---: | ---: | ---: |
| 1 | .52392 | .39871 | .52392 |
| 2 | .55412 | .42882 | .60544 |
| 3 | .56500 | .43987 | .64518 |
| 4 | .57074 | .44578 | .67055 |
| 5 | .57437 | .44959 | .68880 |
| 6 | .57678 | .45204 | .70281 |
| 7 | .57855 | .45387 | .71405 |
| 8 | .57990 | .45518 | .72333 |
| 9 | .58078 | .45598 | .73118 |

Five random members capture 89% of the mean gain over a random single. The last extra member on average added .00088 [−.000003,.001764], simultaneous across eight increments. The specific seven in 38226 have a different composition from the random seven above. The truth-selected member has the greatest advantage in large menus. At 10,000 or more candidates (2,881) random one, mean nine and truth-selected RR are .4732, .5323 and .6984. Under 128 candidates (848) the values are .6058, .6510 and .7898. For the intermediate 128–2,047 (6,583) and 2,048–9,999 (7,726) ranges the triples are .5528/.6070/.7551 and .5092/.5688/.7166.

Only 3,021 queries have nine untied correct firsts. For 6,420 queries no individual has one and averaging gives .0028 first credit. In the 1,599 cases with one untied correct reader the mean gets .0432 first credit, increasing to .1703, .4131, .6769 and .8962 at two through five correct readers. These strata use outcomes. A future selection test would need independently excluded teachers and a new evaluation population.

At nearest similarity ≥.65, nine reaches .48781 RR. Against catalogue near loss changes by −.00003 [−.00476,.00470] and far loss by −.04689 [−.05401,−.03977]. At ≥.80 nine reaches .38264, with corresponding changes +.00015 [−.01089,.01119] and −.03738 [−.05588,−.01888]. On all 438 reciprocal pairs nine gets 330 assignments and 125 double wins. On the 169 fully matched pairs it gets 134 and 53 vs catalogue 126 and 46. The double win difference here is +.04142 [−.03177,.11461]. More averaging has shown little ability to distinguish the closest rivals.

Only 1,061,254 ambiguous candidate positions needed subset recurrence and 508 queries qualified for early termination. 38261 used 5.756 process CPU-s and 1.117 GiB peak RSS. Scope totals were 4.712 CPU-s, .556 GiB sampled anonymous and 2.260 GiB peak including file cache. No accelerator, dense outputs, changes to input tapes or releases.
