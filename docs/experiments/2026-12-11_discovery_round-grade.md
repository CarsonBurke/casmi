---
date: 2026-12-11
line: discovery
arm: round-grade
status: completed
result: "38204. TRAIN 18,038, formula supplied. Pair .531558 vs catalogue .528454, Δ+.003104 simultaneous 95% [−.001296,+.007504]. Views .531349. Local .487937. Pair both strict wins 129/438 vs 118, matched 49/169 vs 46."
topics: inverse, architecture, retrieval-recall, eval-protocol, metric-key
code: scripts/discovery/round_grade.py
scratch: data/tmp/discovery_round_grade_20261211/grade/
---

## 2026-12-11 · Can an improved inverse distinguish similar structures without sacrificing full-list retrieval?

**Pre-grade protocol.** Search for scan-grade and isomer-exchange found [38138](2026-12-11_discovery_scan-grade.md) and [38122](2026-12-11_discovery_isomer-exchange.md). The former scored .525677 paired against [38066](2026-12-11_discovery_isomer-grade.md) .528454 catalogue, but only 46/169 independent double wins under matched acquisition bundles in either arm. [The paired intervention](2026-12-11_discovery_scan-weights.md) changed just 16 of 882 decisions on related but different support. A [boundary test](2026-12-11_discovery_stem-scale.md) exposed sensitivity of one assignment to neighbouring bins. Such a response could be genuine or artifactual.

Freeze all arms in the [round issue](2026-12-11_discovery_round-issue.md) together before linking answers. Replay the [38057](2026-12-11_discovery_isomer-fit.md) catalogue arm on the [recovered catalogue](2026-12-11_discovery_catalogue-replay.md), using 20,785,817 representatives and 88,171,434 comparisons across 8,352 supplied formulas. Reuse the signed [control](../../data/tmp/discovery_isomer_grade_20261211/control/receipt.json) with its physical addresses and sparse nearest-rival geometry. Require exact control top-25 physical orders, historical means, ties, nearest metrics, rotation nulls, reciprocal pair endpoints, assignment and both-correct before returning any new outcomes. Retain compact orders and counts. No scoring of any other population. This is repeated exposed TRAIN development with the correct formula supplied. No external or deployment claim.

**Primary comparison.** Report each new arm minus catalogue RR@25 on all 18,038 queries, including 446 misses worth zero and all 10,668 held-out TRAIN families. Use expected credit under the existing score tolerance, including the cutoff. Report first and recall@25. Use identical family bootstrap draws for all arms in each stratum (4,096 draws as in 38066), reporting percentile intervals and a simultaneous interval from the maximum absolute centered bootstrap deviation standardized per contrast. The simultaneous family is the vector of all tested arms against catalogue **for a given metric and stratum**. Primary family is overall RR@25. Other strata and metrics are diagnostics. No adjustment for historical search is implied.

Secondary diagnostics include ≥.65 and ≥.80 nearest-rival win and symmetric near and far loss decomposition, candidate-count strata, forced lexical rotation and uniform permutation among queried owners of the same formula including misses. For measured reciprocal isomers use 38122's 438 pairs and fixed 169 with identical known acquisition multisets. Score assignment with half credit for exact ties, both strict decisions correct, same strict winner and average strict direction. Resample connected family components separately within each group. These probes cannot isolate calibration or predict the score of a deployable ranker by themselves.

**Forecast before scoring.** I expect the best new score between .529 and .537, nearest-rival win on ≥.80 between .57 and .61 and no arm with a simultaneous gain on strict both-correct on the matched 169. The upper bound assumes only modest movement from changing input coordinates or loss under the same dot product. Sustained gains on near credit and full RR without matching forced-rotation improvement would be more informative than better fit loss.

**Compute.** No GPU. Unit tests under cpujob 2 CPUs, 4G and 32s, estimated 3–7 CPU-s (.002 CPU-h), 1.2 GiB peak RSS versus 2 CPU-s and .55 GiB floor for imports and rank-kernel specialization. Grade after authorization via cpujob 2 CPUs, 4G and 45s with single-threaded BLAS. Forecast 7–19 CPU-s (.0053 CPU-h), 2.1 GiB RSS, .95 GiB anonymous for six to ten arms versus ~4 CPU-s and .65 GiB anonymous for taped score authentication, signed control joins and cluster draws. Process one model at a time with no dense rank array. Reuse score-independent neighborhoods, release mapped pages after reduction and return paired intervals in a single draw matrix per stratum. Include peak scope and process RSS.

## 2026-12-11 · Frozen comparisons and numerical preflight

The [registered fit](2026-12-11_discovery_round-fit.md) fixes the ordered family to catalogue, pair, local, smooth, views, regular, combined. Enforce this exact order. Each of the six changes is compared against the same reference in all cells. Retain array dimensions alongside the SHA for the aligned and displaced rank counts as well as the physical orders.

38180 passed the first five fixtures in 2.31 pytest seconds and .49 GiB peak sampled anonymous memory. These cover nonfinite and wrong owner addresses, stable order and expected near ties against the original 38015 ranker, family draw equivalence, zero-variance and duplicated contrasts, and orientation of reciprocal scores. Add a compact seven-arm fixture including the nearest geometry and a corruption test against a synthetic archived physical order. Same CPU budget, 2 CPUs 4G 32s, expected 3–7 CPU-s with 1.2 GiB RSS, minimum 1.5s and .45 GiB anonymous for imports.

### 2026-12-11 · Ready for issue

[38184](../../tests/test_discovery_round_grade.py) passed all six checks in 1.98 pytest seconds with .44 GiB sampled anonymous peak. The added seven-arm fixture checked physical orders, rank counts, nearest partitions, zero contrasts, paired simultaneous intervals and failure on changed archived controls. Ruff passed. Grade after the signed fit and dense issue are complete.

```sh
scripts/host/cpujob --mem 4G --threads 2 --name round-grade --time-limit 45s -- \
 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
 .venv/bin/python -u -m scripts.discovery.round_grade --pin "$ISSUE_SHA" --fit "$FIT_SHA"
```

`grade/grade.json` signs compact `order.i32` and `counts.i32`. The former has axes model, owner and paid rank. The latter has axes assignment (correct or rotated), owner, model and count type (strictly higher or score tie excluding the target). Slots for absent targets start at 25 strictly higher to give zero credit. All three files are post-issue products for comparative diagnosis only.

## 2026-12-11 · 38204 results

[38199 issue](../../data/tmp/discovery_round_grade_20261211/issue/scores.json) SHA-256 509a509e3d9fc0d97db248a2d4faee249cb2399baaee77e1e33d345151aaf8e7. [Grade](../../data/tmp/discovery_round_grade_20261211/grade/grade.json) SHA-256 9405efa699d54fcb74957fc16f79668eea98468e4f4fed76fe0bdbee19a5f95f. [Judge](../../scripts/discovery/round_grade.py) 1a1561cd reproduced all required [38066](2026-12-11_discovery_isomer-grade.md) controls and [38122](2026-12-11_discovery_isomer-exchange.md) reciprocal supports before returning scores. The historical model and six [38194 fits](2026-12-11_discovery_round-fit.md) each priced 88,171,434 comparisons. 17,592 keys found in 18,038 supplied-formula slates. Every miss retained.

| Model | RR@25 | Change vs catalogue | Simultaneous 95% | First | Recall@25 | Improved / harmed | Tied queries |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Catalogue | .528454 | — | — | .402040 | .846712 | — | 25 |
| Pair | .531558 | +.003104 | [−.001296,+.007504] | .405644 | .852450 | 3983 / 3650 | 34 |
| Local | .487937 | −.040516 | [−.046732,−.034300] | .365118 | .815445 | 3666 / 5597 | 37 |
| Smooth | .529838 | +.001384 | [−.003525,+.006293] | .405505 | .849041 | 4125 / 4024 | 22 |
| Views | .531349 | +.002895 | [−.001947,+.007738] | .406614 | .850344 | 4029 / 3801 | 39 |
| Regular | .525340 | −.003114 | [−.009155,+.002928] | .397439 | .847655 | 4505 / 4569 | 18 |
| Combined | .501147 | −.027307 | [−.034903,−.019710] | .377619 | .824038 | 4478 / 5540 | 32 |

Pair nominally leads by .000209 over Views. Neither improves on catalogue with confidence in this comparison. The unadjusted paired bootstrap interval for Pair is [−.000225,+.006455]. Its +.003104 is close to the training forecast, but the prediction of .5410 for Combined missed by .03985.

| Model | Nearest win ≥.65 (6343) | Nearest win ≥.80 (1032) | ≥.65 near / far change in loss | Rotated / uniform RR, 12,750 with peers |
| --- | ---: | ---: | ---: | ---: |
| Catalogue | .64854 | .58866 | — | .02116 / .14033 |
| Pair | .65390 | .57703 | −.00110 / −.00610 | .02105 / .14128 |
| Local | .64065 | .58769 | −.00182 / +.03698 | .02106 / .13111 |
| Smooth | .64856 | .57510 | −.00207 / +.00156 | .02084 / .14055 |
| Views | .64423 | .56395 | −.00035 / −.00067 | .02125 / .14068 |
| Regular | .63929 | .57122 | +.00107 / +.00633 | .02300 / .14056 |
| Combined | .64100 | .58866 | −.00218 / +.02649 | .02326 / .13564 |

In the ≥.65 group, Local lost primarily against distant candidates. The symmetric decomposition gives additional far loss +.03698 [+.02724,+.04672] and near change −.00182 [−.00783,+.00418]. Its full-population RR losses grow with slate width, −.02711 under 128, −.03452 at 128–2047, −.04223 at 2048–9999 and −.05357 at 10,000 or more. Combined's far loss rose +.02649 [+.01367,+.03931]. This localizes an implementation failure to discrimination at scale. It does not isolate an interaction term, optimization behavior or regularization as its cause. Pair's closest-rival advantage was unresolved at both thresholds, +.00536 [−.00579,+.01651] and −.01163 [−.04335,+.02009]. Its near and far loss changes at .65 also include zero, [−.00560,+.00340] and [−.01302,+.00083].

| Model | Assignment / both correct / same winner on 438 | Same on 169 acquisition-matched pairs |
| --- | ---: | ---: |
| Catalogue | 313 / 118 / 304 | 126 / 46 / 121 |
| Pair | 327 / 129 / 292 | 133 / 49 / 119 |
| Local | 306 / 111 / 310 | 126 / 40 / 126 |
| Smooth | 322 / 119 / 297 | 136 / 41 / 126 |
| Views | 316 / 114 / 300 | 126 / 40 / 126 |
| Regular | 319 / 105 / 316 | 131 / 37 / 131 |
| Combined | 324 / 106 / 317 | 128 / 38 / 131 |

For Pair, both correct rose +.02511 [−.01963,+.06986] on 438 and +.01775 [−.05410,+.08960] on 169. On 169, Smooth gained ten correct assignments while losing five independent double wins. Neither change establishes an improvement. These pairs use indexed representatives and include both queried owners only when present, distinct from the paired recorded drawings of [38151](2026-12-11_discovery_isomer-weights.md).

38204 used 4.749 process CPU-s, 1.299 GiB peak RSS, .507 GiB peak sampled anonymous memory and 3.139 GiB scope peak including file pages. Retained 12,626,600 bytes of orders, 2,020,256 bytes of counts and 152,162 bytes in the grade receipt. The [next comparison](2026-12-11_discovery_rotation-grade.md) can reuse the original score file for exact paired controls before retiring that temporary. No release or submission evidence.
