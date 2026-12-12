---
date: 2026-12-11
line: discovery
arm: rotation-grade
status: running
result: unknown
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
