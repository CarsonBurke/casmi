---
date: 2026-12-12
line: discovery
arm: challenge-grade
status: running
result: unknown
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
