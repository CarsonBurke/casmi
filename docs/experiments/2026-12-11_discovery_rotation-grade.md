---
date: 2026-12-11
line: discovery
arm: rotation-grade
status: completed
result: "38232 TRAIN 18,038, supplied formula. Rotation gained +.009814 [.005512,.014117] on catalogue and +.009792 [.005881,.013703] on Pair (.541350 RR@25). Simultaneous 95%. Matched independent double wins remain 46 and 49 of 169."
topics: inverse, retrieval-recall, training-recipe, eval-protocol
code: scripts/discovery/rotation_grade.py
scratch: data/tmp/discovery_rotation_grade_20261211/grade/
---

## 2026-12-11 · Test wider training exposure on an identical candidate population

Search for rotation-grade, rotating and round-grade found the [negative support proposal](2026-12-11_discovery_rotation-support.md), the [parent seven-arm protocol](2026-12-11_discovery_round-grade.md), [38114 hard negatives](2026-12-11_discovery_isomer-hard-grade.md) and [38122 paired exchange](2026-12-11_discovery_isomer-exchange.md). Hard negatives changed both sampling and weighting. Here the [fit](2026-12-11_discovery_rotation-fit.md) changes which catalogue alternatives recur across epochs at fixed sample size. The earlier TRAIN results may select up to three architectures before a rotating fit is measured. Include every model in that fit and preserve every selected reference. The fixed architectures come from the prior catalogue, pair, local, smooth, views, regular and combined menu. Each treated name is rot_ followed by its original name.

**Forecast.** I predict +.007 RR@25 for rotating catalogue and +.004 on the strongest eligible selected variant. The repeated small negative pool should leave a larger residual gap on the widest candidate lists. I expect an absolute gain under .015 on nearest-rival probability at ≥.80 because expanding breadth can improve distant competition without supplying evidence about exact attachment sites. Expect assignment and both-correct to remain uncertain on the 169 matched pairs.

**Controls and decision.** Verify [both issued score tapes](2026-12-11_discovery_rotation-issue.md) before loading the evaluation keys and require the parent grade digest. That grade binds the original catalogue and each selected fixed arm to ordered top-25 slots and exact full-list tie counts. Require byte-level equality of the recomputed orders and counts for every included fixed arm, including rotation placebo counts. Also check all fixed-arm means against the prior owner, nearest and reciprocal measures, and the historical [38066](2026-12-11_discovery_isomer-grade.md) and [38122](2026-12-11_discovery_isomer-exchange.md) controls again. Use the same registered true-formula population. The 18,038 queries include 446 misses worth zero. No answer injection or new labels. No protected data. The adaptive model menu and repeated use of TRAIN fold 0 preclude an independent gain estimate.

Primary family is each rotating fit minus its **own fixed-draw parent** on owner-level RR@25, over all 10,668 held TRAIN families. Use 4,096 paired bootstrap draws with simultaneous 95% maximum absolute standardized deviations across these matched contrasts. Also show the original catalogue comparisons with simultaneous control across all other rows in this issue. Treat first and top-25 credit, nearest ≥.65 and ≥.80, widths, nulls and the 438 and 169 reciprocal diagnostics as secondary. Each metric and group has its own interval family. Cluster reciprocal pairs on connected families through either endpoint. One-to-one assignment gets half credit at an exact tie. Both strict choices must be correct for independent double wins. Preserve the old expected credit under relative ties for catalogue ranking.

**Cost.** No GPU. Unit tests via cpujob 2 CPUs, 4 GiB, 32s. Estimated 2–6 CPU-s and 1.0 GiB RSS vs 1.5 CPU-s and .45 GiB anonymous imports. Production grade after issuance via cpujob 2 CPUs 4 GiB 45s with one BLAS thread. Expected 6–18 CPU-s (.005 CPU-h), 1.9 GiB RSS and .9 GiB anonymous against ~4 CPU-s and .65 GiB anonymous minimum for authentication, streamed reductions and family draws. Reuse the signed sparse edges and reduce only the relevant memmapped score rows. No duplicate control tape. Retain only compact orders, counts and a receipt.

## 2026-12-11 · Reference fixed before rotating scores

The [fit record](2026-12-11_discovery_rotation-fit.md) selected catalogue and pair through exposed TRAIN comparisons. Use both. Primary contrasts are rot_catalogue minus catalogue and rot_pair minus pair. The [38204 parent](../../data/tmp/discovery_round_grade_20261211/grade/grade.json) SHA-256 is 9405efa699d54fcb74957fc16f79668eea98468e4f4fed76fe0bdbee19a5f95f. The [judge](../../scripts/discovery/rotation_grade.py) verifies it independently of the old score receipt. No change of arm identities, bindings or count order permitted. The [38199 controls](2026-12-11_discovery_round-issue.md) are reused in place and pages released immediately after each reduction. This leaves a single 705,371,472-byte new score file until grade.

38213 passed [8 tests](../../tests/test_discovery_rotation_grade.py) in 1.70 pytest seconds and .47 GiB sampled anonymous memory. Checks include sign and ownership on reciprocal alternatives, exact parent order and counts, paired uncertainty and the actual issuer's joined memory maps. Ruff passed.

```sh
scripts/host/cpujob --mem 4G --threads 2 --name rotation-grade --time-limit 45s -- \
 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
 .venv/bin/python -u -m scripts.discovery.rotation_grade --pin "$ISSUE_SHA" --fit "$FIT_SHA"
```

## 2026-12-11 · 38232 matched outcome

[Grade](../../data/tmp/discovery_rotation_grade_20261211/grade/grade.json) 9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae. [Issue](../../data/tmp/discovery_rotation_grade_20261211/issue/scores.json) 27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee. [Fit](../../data/tmp/discovery_rotation_fit_20261211/fit/fit.json) 00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc. Signed compact counts and orders on catalogue and Pair matched [38204](2026-12-11_discovery_round-grade.md) exactly, including the missing 446 and alternate assignments. All matched owner and pair controls reproduced the earlier grades. No change in candidate set or gradients from the receiver fold.

| Model | RR@25 | First | Recall@25 | Ties | RR improved / harmed vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Catalogue fixed | .528454 | .402040 | .846712 | 25 | — |
| Catalogue rotating | .538268 | .412213 | .849429 | 20 | 4253 / 3766 |
| Pair fixed | .531558 | .405644 | .852450 | 34 | — |
| Pair rotating | .541350 | .416232 | .854058 | 27 | 4048 / 3494 |

| Rotating minus its own fixed variant | Catalogue | Pair |
| --- | ---: | ---: |
| RR@25, simultaneous 95% | +.009814 [+.005512,+.014117] | +.009792 [+.005881,+.013703] |
| First, simultaneous 95% | +.010173 [+.003689,+.016657] | +.010589 [+.004589,+.016588] |
| Recall@25, simultaneous 95% | +.002716 [−.001481,+.006913] | +.001608 [−.001955,+.005170] |

The [21.42× increase in distinct training comparisons](2026-12-11_discovery_rotation-support.md) yielded similar changes for both models, above my +.007 and +.004 predictions. The point estimate of their difference in changes is −.000022. This agreement alone does not prove equal effects. Versus the original fixed catalogue, Pair rotating gained +.012896 [+.008393,+.017400] in the separate family of all three contrasts with catalogue. The first-choice effects are clearer than the changes in top-25 recall.

### Which slates improved?

| Candidate count | Owners | Catalogue RR change | Pair RR change |
| --- | ---: | ---: | ---: |
| Under 128 | 848 | +.011232 [−.003544,+.026008] | +.006600 [−.007337,+.020536] |
| 128–2047 | 6583 | +.003883 [−.002284,+.010051] | +.004558 [−.001044,+.010159] |
| 2048–9999 | 7726 | +.010827 [+.005098,+.016555] | +.011463 [+.006394,+.016532] |
| 10000 or more | 2881 | +.020235 [+.010682,+.029787] | +.018212 [+.009741,+.026682] |

Widths use pointwise family sandwich intervals. Multiplying each stratum change by its population share, the 58.8% of queries with at least 2,048 candidates account for 80.2% and 79.8% of the respective net gains. This supports the predicted larger effect on wide slates while leaving the ordering among narrow slates uncertain. Width can also proxy chemistry and measurement source. On the 12,750 owner queries with peers of the same formula, aligned RR changes were +.010612 and +.009454. Under a forced rotation of query identities, changes were −.000094 and −.000459. Under uniform reassignment they were +.002217 and +.001261. Aligned changes minus uniform changes remained positive at +.008394 [+.004879,+.011909] and +.008194 [+.004962,+.011425]. These pointwise diagnostics suggest the gain depends partly on the query.

### Local discrimination

| Change | Catalogue rotating − fixed | Pair rotating − fixed |
| --- | ---: | ---: |
| RR@25 with ≥.65 rival, 6343 | +.006934 [−.000446,+.014314] | +.004270 [−.002211,+.010750] |
| Nearest win on those 6343 | +.008487 [−.002769,+.019743] | +.003705 [−.006713,+.014122] |
| Change in loss to near / far rivals on those 6343 | −.003866 / −.003068 | −.002163 / −.002106 |
| RR@25 with ≥.80 rival, 1032 | +.005512 [−.011692,+.022715] | +.002262 [−.012695,+.017220] |
| Nearest win on those 1032 | +.002422 [−.030884,+.035729] | +.007752 [−.020863,+.036367] |

Intervals above are simultaneous within each row. Among pairs of query owners with present answers, restricting the choice to their two catalogue representatives gives the following transitions.

| Population and model | Correct assignment | Both strict wins | Same strict winner |
| --- | ---: | ---: | ---: |
| 438 close pairs, catalogue | 313 → 325 | 118 → 125 | 304 → 285 |
| 438 close pairs, Pair | 327 → 322 | 129 → 124 | 292 → 290 |
| 169 acquisition matched, catalogue | 126 → 131 | 46 → 46 | 121 → 118 |
| 169 acquisition matched, Pair | 133 → 132 | 49 → 49 | 119 → 118 |

On matched pairs, double-win deltas of zero have component-based simultaneous intervals [−.06436,+.06436] and [−.07143,+.07143]. The evidence is strongest for better ordering in large inventories. These probes leave the effect on local discrimination unresolved. They use the exposed development split with correct formula supplied, and the architecture choice used the preceding grade. They do not predict an end-to-end gain after formula inference, writing, reference matching or production ranking.

38232 measured 4.492 CPU-s, 1.282 GiB process RSS, .527 GiB sampled anonymous and 2.829 GiB total scope peak. Retained payloads are 7,215,200 bytes of orders, 1,154,432 bytes of counts and 123,707 bytes of grade metadata. The judge reuses historical rows rather than regenerating catalogue weights or prices.

## 2026-12-11 · Supplemental compact read, post-grade

Given the wide-list gains and the small recall effects, check how much RR moved on rows with positive credit in both arms. I predict >70% of the net gain there. The records search for fit formula and coverage did not locate this comparison on the current roster. Also check formulas entirely absent from the 70,902 training owners. I expect gains of +.004 to +.010 there if learned chemistry transfers across compositions. These are exploratory, after seeing the primary grade. Use only the signed count matrix, formula layouts and TRAIN family positions. No new fitting or model access. Simple in-memory reductions, predicted .2 CPU-s, .07 GiB RSS vs .1 CPU-s/.04 GiB NumPy import and 12 MB inputs, no GPU or persistent outputs.

## 2026-12-11 · Supplemental read of signed counts

Verified the active labels and held family order using the signed TRAIN family array c662d700 and the layout of 7ba25b15. Matched the non-receiver owner axis of 051f5810 to the complement. Membership compares the complete sixteen-element formula vector for each query to the 18,957 fitting formulas. Recomputed expected reciprocal credit on the aligned count axis of 18ea0120, matching all four published means within 1e−12. The read needed .500 process CPU-s and .052 GiB peak RSS. This exceeded the .2 CPU-s estimate while retaining only compact arrays.

| Change between positive-credit states | Catalogue owners | Contribution to overall RR gain | Pair owners | Contribution to overall RR gain |
| --- | ---: | ---: | ---: | ---: |
| Positive in both | 14845 | +.009241 | 14995 | +.009521 |
| Zero to positive | 477 | +.003074 | 411 | +.002164 |
| Positive to zero | 428 | −.002500 | 382 | −.001893 |

For each row, sum the paired RR change over its owners and divide by 18,038. Cases with positive expected RR under both policies accounted for 94.2% and 97.2% of the net gains. Counts use strictly positive expected RR. A tie partially passing rank 25 can change recall credit without changing this indicator.

| Formula availability in FIT | Owners | Catalogue rotation change | Pair rotation change |
| --- | ---: | ---: | ---: |
| Represented | 15107 | +.010569 [+.006400,+.014739] | +.011365 [+.007658,+.015072] |
| Unseen (2630 formulas) | 2931 | +.005923 [−.003018,+.014864] | +.001687 [−.006511,+.009885] |

Exploratory pointwise family sandwich intervals apply here. The 2,145 families in the second row need not be disjoint from the 9,173 in the first. Neither unseen-formula change resolves a gain. Catalogue's estimate agrees with the supplemental forecast while Pair falls short. These contrasting populations do not isolate training exposure as the cause. On the whole population rotating Pair exceeded rotating catalogue by .003082 [−.000480,+.006644]. The rotation-by-model difference in changes was −.000022 [−.004211,+.004166]. These latter two comparisons were added after the primary analysis.
