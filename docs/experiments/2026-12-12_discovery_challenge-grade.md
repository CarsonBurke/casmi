---
date: 2026-12-12
line: discovery
arm: challenge-grade
status: completed
result: "38328 TRAIN 18,038 supplied formula. Tower .561678 vs .541350, Δ+.020328 [.014131,.026525] simultaneous, first .438879. Joint +.005405 [−.000835,.011645], risk −.013872, exchange and acquisition unresolved."
topics: inverse, eval-protocol, training-recipe, metric-key, dev-panels
code: scripts/discovery/challenge_grade.py, tests/test_discovery_challenge_grade.py
scratch: data/tmp/discovery_challenge_grade_20261212/grade/
---

## 2026-12-12 · Independent decisions, close rivals and the cost of other candidates

Search for rotating pair and challenge-grade found [38232](2026-12-11_discovery_rotation-grade.md), [38204](2026-12-11_discovery_round-grade.md) and the [exchange census](2026-12-11_discovery_isomer-exchange.md). With rotating training negatives the paired objective reached .541350 RR@25, .416232 first and .854058 recall. Among 169 matched-acquisition pairs it assigned both structures to their proper spectra 132 times given a one-to-one constraint. Only 49 times did two independent decisions each beat the competing isomer. The gap could reflect an additive preference for the same structure across spectra. Even a genuine improvement on those pairs may leave other candidates ahead on the full lists.

Compare each new checkpoint separately with 38232 rot_pair on its exact 88,171,434 ordered candidate comparisons. The five rows in [the score issue](2026-12-12_discovery_challenge-issue.md) are risk, exchange, acquisition, tower and joint. The latter is independently trained with several interventions. All are single networks. No score mixture, no post-grade checkpoint choice or reordering. My independent RR forecasts in order are .536, .542, .548, .550 and .548, with a stronger increase in assignment or double wins than in full-list scores on exchange. Predict fewer than 15 of the 169 baseline pairs are strict double winners on the complete lists. A local gain need not lift first credit in the presence of other competitors.

**Primary comparison.** Preserve every TRAIN fold-0 owner under a supplied true formula on the signed [physical replay](2026-12-11_discovery_catalogue-replay.md). All 18,038 owners get equal weight including 446 absent answers worth zero. Authenticate the new score tape and signed 38231 control before attaching the independent answer ledger. Recompute and require identical stable top-25 order and all tie counts, including placebo, on the rotating paired control. Also require agreement with every archived mean for that arm on every owner and reciprocal cell. The only primary endpoint is the RR@25 difference against that control on all 18,038, with 4,096 paired draws over 10,668 family clusters. Use maximum absolute standardized changes for simultaneous 95% bands across all five comparisons. Retain pointwise intervals too. The split has seen repeated adaptive experiments, so these bands cover the current comparison conditional on the fitted models. No prospective or public inference. Do not use the 992-owner reserve.

**Secondary endpoints.** Preserve relative-tie expected first, reciprocal rank and paid credit. Quantify rescues and regressions between first, lower paid and unpaid states, including shared ties, and retain the additive RR contribution of each transition. Break down by coverage, formula width, displaced queries, nearest Morgan-2 ≥.65 and ≥.80. Reuse the same equal split of near/far interactions, and the mean binary win versus the closest rivals including all equal similarities. For 438 measured pairs and the 169 acquisition matches, cluster pairs by connected families, checking assignment (half at an exact tie), strict independent wins, same winner, correct assignment despite same winner, and survival against the entire formula catalogue. Count transitions into and out of correct assignment, independent double wins and full-list double wins on a fixed denominator. Uncertainty families are separate by metric and population. Additional slices are explanatory only.

**Resources.** On 38232 four rows took 4.49 CPU-s, 1.282 GiB process RSS and .527 GiB sampled anonymous. Stream one control plus five score rows with no copy of the catalogue and immediate release of consumed score pages. The only outputs are compact top orders, counts and signed aggregate metadata. Fixtures via cpujob 2 CPUs, 3 GiB, 32s, forecast 2–7 CPU-s (.002 CPU-h) and 1 GiB RSS against an import floor of 1.5 CPU-s and .45 GiB anonymous. Actual grade via cpujob 2 CPUs, 5 GiB cap, 47s with one BLAS thread, forecast 6–17 CPU-s (.005 CPU-h), 1.6 GiB process RSS and .9 GiB sampled anonymous vs 4.6 CPU-s and .56 GiB anonymous for authentication, sparse comparisons, rank compression and paired resampling. No GPU.

## 2026-12-12 · Population opportunity before issue

38301 passed five fixtures in 1.65 pytest seconds, observed .47 GiB sampled anonymous with a .48 GiB whole scope peak. Tests cover parent tampering including altered lower ranks, mismatched new axes and arm order, two distinct price tapes, nearest attribution, ties at assignment and paid ranks and the full-list interruption of locally correct answers.

Records searches for near loss, far loss and deleting near rivals found conditional [38232](2026-12-11_discovery_rotation-grade.md) means. Before issuance, add an all-query upper bound on what correcting only close decisions could accomplish. At each of the fixed .65 and .80 cutoffs delete every rival above or tied with the target in the corresponding similarity class, preserving every prediction outside it. Also compute the converse intervention on all remaining rivals, even when a query has no close rivals. Retain every miss as zero. These interventions use the answer and describe a restricted error budget only. Quantify the population RR lost to absent answers, exclusively near, exclusively farther and mixed competitors. Use full-denominator paired family contrasts, conditional on the fitted checkpoints. Predict <.05 total RR recoverable by defeating every ≥.65 rival and <.01 by defeating every ≥.80 rival at fixed scores on all other choices.

No change to the primary analysis, signed inputs or launch budgets. Additional tests under the same fixture allocation. This extends the explanatory output and catches any inconsistent support in the sparse nearest tables.

## 2026-12-12 · Reference-derived limits

38308 passed all six fixtures after adding the full-population calculation. 1.91 pytest seconds, .45 GiB sampled anonymous and .45 GiB scope peak. A separate check using only the archived [38232 grade](../../data/tmp/discovery_rotation_grade_20261211/grade/grade.json), SHA-256 9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae, fixes the expected values. Multiply the corresponding cell fraction by its reciprocal rank after removing near competitors minus ordinary RR. Removing every ≥.65 rival lifts the control by .026750 to .568099. Removing every ≥.80 rival lifts it by .003270 to .544620. For the opposite intervention, take 17,592/18,038 and subtract the close-cell fraction times loss when only that cell's qualifying rivals compete. Removing every <.65 competitor reaches .891592. Removing every <.80 competitor reaches .962424. These interventions use oracle identities and leave the 446 misses intact. The cutoff is Morgan similarity and the condition is exact composition, so a farther rival can still be an isomer. A change improving only narrow local ordering has a much smaller opportunity than a change improving the representation across structural families.

## 2026-12-12 · Objective-specific slices before score issue

The [complementary acquisition treatment](2026-12-12_discovery_acquisition-loss.md) uses complementary scan supervision. The [exchange treatment](2026-12-12_discovery_exchange-loss.md) supervises varying bits within measured formulas. Search found no challenge-grade singleton comparison. Add two predeclared secondary partitions to help explain which model changes transfer. First separate one vs multiple acquired scans. Then split on the number of supervised fitting owners with that exact sixteen-element inventory (none, one, two or more), using the authenticated 70,902-owner fit layout. I expect stronger acquisition changes on multi-scan receivers and stronger exchange changes on inventories with two or more fit owners. These populations also differ in chemistry and measurement conditions. Separate intervals cannot certify an interaction. No new model queries. The signed metadata requires an additional 6.6 MB read. Keep the same grade budget and fixture allocation.

38321 passed all seven fixtures, 2.07 pytest seconds and .44 GiB sampled anonymous. Ruff checks passed. The [judge](../../scripts/discovery/challenge_grade.py) SHA-256 is `4e4607d2bd33a1c1380e265e449ef3c02d89a68bcbdecdee7359a07d4ca14a94` and the fixed 38224/38231/38232 control identities are embedded in it.

```sh
scripts/host/cpujob --name challenge-grade --mem 5G --threads 2 --time-limit 47s -- \
 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
 .venv/bin/python -u -m scripts.discovery.challenge_grade --issue "$ISSUE_SHA" --fit "$FIT_SHA"
```

## 2026-12-12 · 38328 complete held TRAIN comparison

[38315 fit](2026-12-12_discovery_challenge-fit.md) 1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a and [38327 issue](2026-12-12_discovery_challenge-issue.md) cf9d87eb2f8a6cc5aa8b97713b2b6331f2748d22aed6e317b2b2e5a661910d2c graded to [38328](../../data/tmp/discovery_challenge_grade_20261212/grade/grade.json) 138cfb968b4b0a8c81efad0b43373eab776f394aa2980e1fa96436f577a97f28. Every byte of the control order and counts matched 38232. All historical control means, tie and population checks passed. Runtime 5.52 CPU-s, 1.280 GiB RSS, .516 GiB sampled anonymous, 3.136 GiB scope including file cache. Retain 10,822,800 order bytes, 1,731,648 count bytes and 303,240 receipt bytes. The [adaptive grade](2026-12-12_discovery_adaptive-grade.md) needs the per-checkpoint 38327 score tape as well.

| Single network | RR@25 | First | Paid | RR change vs rot_pair, simultaneous 95% | Improved / harmed |
|---|---:|---:|---:|---:|---:|
| rot_pair | .541350 | .416232 | .854058 | reference | |
| risk | .527478 | .401874 | .847766 | −.013872 [−.018756,−.008987] | 3522 / 4318 |
| exchange | .541350 | .416454 | .853975 | +.0000004 [−.001842,+.001843] | 1934 / 1866 |
| acquisition | .539395 | .412269 | .855721 | −.001955 [−.006712,+.002802] | 3726 / 3785 |
| tower | .561678 | .438879 | .860849 | +.020328 [+.014131,+.026525] | 4804 / 4052 |
| joint | .546755 | .421527 | .855195 | +.005405 [−.000835,+.011645] | 4669 / 4507 |

For tower the first-credit change is +.02265 [+.01407,+.03122] and paid-credit change +.00679 [+.00182,+.01176]. Among owners with nonzero credit in both ranking systems, 1,919 moved up to sole first and 1,531 fell from sole first. Their net contribution is +.01494. A further +.00326 came from improvements while remaining below sole first. The 683 owners gaining paid positions versus the 561 losing paid positions contribute +.00213. The 446 catalogue misses remained zero.

### What changed?

For queries with a rival at ≥.65, the .02034 gain [+.01042,+.03025] breaks into .01842 [+.00874,+.02810] relief from farther competitors and .00192 [−.00395,+.00778] from near ones, splitting interactions equally. Win probability against the nearest tied set changed +.00510 [−.00971,+.01991]. At ≥.80 full-list RR changed +.02470 [+.00037,+.04904] but nearest win changed −.00581 [−.04886,+.03723]. The risk arm lost .00952 [−.01785,−.00119] at ≥.65, with increased far loss +.01080 [+.00288,+.01872].

Across the full 18,038, tower loses .02473 from missing answers, .02153 from exclusively near blockers at ≥.65, .29731 from exclusively farther blockers and .09475 where both classes interfere. The exclusive far loss decreased .01819 [.01187,.02450] even allowing the identity of blockers to change. Defeating all ≥.65 competitors alone reaches .58862 (gain .02694). Defeating all <.65 competitors alone reaches .89313 (gain .33145). Both control interventions reproduced the figures derived above. The potential gain of narrowly targeting positional rivals remains bounded at this representation and test distribution.

| Checkpoint | Assigned / 169 | Both strict / 169 | Both sole first in whole lists / 169 | Assigned / 438 | Both strict / 438 | Both sole first / 438 |
|---|---:|---:|---:|---:|---:|---:|
| rot_pair | 132 | 49 | 18 | 322 | 124 | 36 |
| risk | 135 | 53 | 26 | 324 | 123 | 43 |
| exchange | 132 | 51 | 19 | 320 | 124 | 37 |
| acquisition | 133 | 53 | 18 | 328 | 127 | 39 |
| tower | 132 | 45 | 20 | 327 | 124 | 43 |
| joint | 136 | 48 | 16 | 330 | 130 | 45 |

The 18 full double wins exceed the forecast of fewer than 15. Even so, 31/49 resolved pairs still fail on complete lists. The change in tower pair double wins is −.02367 [−.11240,+.06506] on matched acquisitions. Full double wins changed +.01183 [−.04072,+.06439]. The two decisions differ enough to complicate optimizing a surrogate on those pairs.

Tower gained .02577 [.01120,.04034] on the widest lists and .01526 [−.00035,.03086] on 2,931 queries whose formula was absent from the fit. On singleton scans (506) tower changed −.01094 [−.04542,.02354] and on multiple scans (17,532) +.02123 [.01503,.02743]. Acquisition changed −.00921 [−.03063,.01221] and −.00175 [−.00647,.00298] respectively. Exchange gained .00096 [−.00118,+.00309] on the 13,607 receivers with multiple same-formula training owners. Thus neither objective-specific forecast is resolved. See the signed grade for all slices, contrasts, exact transitions and intervals. Width increased together with parameter count. This comparison alone does not identify which representation is needed for the next gain.

## 2026-12-12 · Independent verification of measured double wins

The grade reports 18 full-list matched double wins from 49 local double wins on rot_pair, 20 from 45 on tower. Search for matched full double returned no independent full-list check on this issue. Reconstruct the 169 matched pairs and every competing price for their endpoints, without rank reductions or order tables. Check the exclusive maximum against each target under the official tolerance, and verify every cell and transition against the frozen decision accounting. I predict zero discrepancies and that strict additional rivals, beyond tolerance ties, explain at least 95% of blocked double wins on tower. CPU via cpujob 2 CPUs, 5 GiB cap 40s, forecast 3–12 CPU-s (.0034 CPU-h), 1.6 GiB RSS and .8 GiB anonymous vs ~2.8 CPU-s/.55 GiB for reading the physical rosters, validating and streaming the score tapes. No new retained products.

38338 [independent verification](../../scripts/discovery/verify_pair_decisions.py) reproduced all 169 assignments, strict choices, stage counts and transition matrices on the six models. Every blocked pair among the independent double wins had at least one strictly better third candidate after excluding the two measured alternatives. The counts in grade order are 31/49, 27/53, 32/51, 35/53, 25/45 and 32/48. Zero cases are attributable solely to tolerance ties. This read used 2.94 CPU-s, 1.102 GiB process peak RSS and .464 GiB sampled anonymous. Run `python -m scripts.discovery.verify_pair_decisions` under the CPU admission above.
