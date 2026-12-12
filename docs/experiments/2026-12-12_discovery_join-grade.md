---
date: 2026-12-12
line: discovery
arm: join-grade
status: completed
result: "38420 TRAIN 18,038 supplied formula. Structure .576972, decoy .560260, transfer .555430, both .542635 (−.03434 [−.03935,−.02933] simultaneous). Removing <.65 blockers collapses all four scores to .89446–.89568."
topics: inverse, eval-protocol, training-recipe, metric-key, dev-panels
code: scripts/discovery/join_grade.py, tests/test_discovery_join_grade.py
scratch: data/tmp/discovery_join_grade_20261212/grade/
---

## 2026-12-12 · Can reciprocal graph supervision improve the fixed Structure model?

Records search found [counterjoin](2026-12-12_discovery_counterjoin.md), [the issuer](2026-12-12_discovery_join-issue.md) and no prior judgement of the three objectives. [38364](2026-12-12_discovery_adaptive-grade.md) measured Structure .576972, .456204 first and .868001 paid. Its 133/169 matched assignments yielded only 57 strict wins at both endpoints and 27 both sole first. On the entire panel .28558 of RR loss involved exclusively <.65 competitors, compared to .02186 involving exclusively ≥.65. If local attachment recognition improves and global learning is preserved I predict decoy .575, transfer .579 and both .578 (each ±.008 RR). I expect transfer to win 62/169 both directions and 29/169 both full lists. A gain in assigned count alone would leave the main bottleneck open. I expect no positive lower simultaneous bound on overall RR. These forecasts concern inventory ordering only.

Freeze the original observation path and 1,024-wide learned Structure comparison. Contrast each standalone treatment against only the Structure row of 38360, matching 38364's entire archived Structure order and tie-count payloads, full and displaced. Judge all 18,038 TRAIN development queries with supplied formula and the same 446 zero-credit misses. No reserve or leaderboard inference. Primary metric RR@25 with 4,096 shared family bootstrap draws and two-sided 95% maximum standardized intervals across all three differences. First and paid credit, net rank transitions, widths under 128, 128–2047, 2048–9999 and ≥10,000, formula support in fitting, closest competitor ≥.65 and ≥.80, full-population near/far opportunity partitions and 438 close plus 169 acquisition-matched reciprocal pairs are diagnostic. Within each such cell and metric, intervals again cover the three contrasts. Cluster paired examples by connected family components. Verify all 169 independently with the signed per-alternative verifier. No extra training targets enter the receiver catalogue. No reward for synthetic alternatives absent from the scoring universe.

**Cost before runs.** Predecessor 38364 measured 6.82 CPU-s and 1.27 GiB process RSS. Reuse its physical roster, stream four independent dense score rows and retain compact orders, tie counts and one receipt. CPU fixtures via cpujob 2 CPUs 3 GiB cap 32s, estimate 2–7 CPU-s (.002 CPU-h), 1 GiB RSS against import floor 1.5 CPU-s and .45 GiB anonymous. Full grade via cpujob 2 CPUs 5 GiB cap 47s, 5–14 CPU-s (.004 CPU-h), 1.5 GiB process RSS and .8 GiB anonymous versus 4.5 CPU-s and .55 GiB anonymous for hashing, score scans, ranks and draws. No GPU.

## 2026-12-12 · 38386 positional and integrity fixtures

All four tests passed in 1.64 pytest seconds, 3s wall and .45 GiB sampled anonymous. Ruff passed. [The judge](../../scripts/discovery/join_grade.py) has digest b18862665ded42672c8d7ac5c607506b84997312953ce7f72bde44e7c81deca4. The reference is [38364](../../data/tmp/discovery_adaptive_grade_20261212/grade/grade.json) 7c281b00b9a57b41fc7ced5066d4c9c1d3e2a8038f509707439d4dd49a660755. It checks score row 3 against archived column 4 since 38364 also graded an extra comparator. The frozen numerical functions take a fixed positional name at slot zero. Only their output labels are translated to Structure, with every Structure mean then checked against 38364. Fixtures reject a swapped row, changed tie counts, drifted means, changed fitting support and altered model widths. The old full-list verifier remains byte-identical, 74b9ddbdfc02638a7eff01d75616f19e85c836eb6fba56f56ecb8ab4f9267582.

```sh
scripts/host/cpujob --name join-grade --mem 5G --threads 2 --time-limit 47s -- \
 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
 .venv/bin/python -u -m scripts.discovery.join_grade --issue "$ISSUE_SHA" --fit "$FIT_SHA"
```

## 2026-12-12 · 38420 whole catalogue

[38403 fit](2026-12-12_discovery_join-fit.md) `2681d57b7c48750317bb0caf50e623b111eef60760c94417648795b7e5efb64e` and [38414 issue](2026-12-12_discovery_join-issue.md) `bb78500379f4c445c09b716124133569ff59264e0003de06b51e1da6f22724d7` produced [the grade](../../data/tmp/discovery_join_grade_20261212/grade/grade.json) `f8ac576d5ef630bbd60d275875b8b9a6c79bf880ac313d07d29fa14811798f8d`. All 38364 Structure control checks and independent verification of matched decisions passed. Measured 6.697 process CPU-s, 1.233 GiB peak RSS, .482 GiB sampled anonymous and 3.036 GiB peak scope including file pages. Retained 7,215,200 order bytes, 1,154,432 count bytes and 187,322 receipt bytes.

| One model | RR@25 | First | Paid | RR difference vs Structure, simultaneous 95% | Improved / harmed |
|---|---:|---:|---:|---:|---:|
| Structure | .576972 | .456204 | .868001 | reference | |
| Decoy | .560260 | .438269 | .857745 | −.01671 [−.02145,−.01198] | 3686 / 4362 |
| Transfer | .555430 | .435109 | .855139 | −.02154 [−.02636,−.01673] | 3529 / 4573 |
| Both | .542635 | .421388 | .845493 | −.03434 [−.03935,−.02933] | 3365 / 4979 |

All three outcomes fell below my forecast ranges. Both lost .03482 first credit and .02251 paid credit. Its net loss decomposes into .02293 from switching between sole first and other positive credit (1,247 improved, 1,843 harmed), .00645 from changing positive non-first credit and .00496 from crossing the paid boundary (396 improved, 802 harmed). Missing structures still scored zero.

| Receiver subset | Owners | Decoy change | Transfer change | Both change |
|---|---:|---:|---:|---:|
| Formula absent from fitting | 2931 | −.01304 | −.01775 | −.03082 |
| One fitting owner | 1500 | −.01865 | −.01668 | −.03793 |
| Several fitting owners | 13607 | −.01729 | −.02289 | −.03470 |
| Width under 128 | 848 | −.01750 | −.02327 | −.03466 |
| Width 128–2047 | 6583 | −.01832 | −.02082 | −.03430 |
| Width 2048–9999 | 7726 | −.01589 | −.02018 | −.03603 |
| Width ≥10,000 | 2881 | −.01503 | −.02634 | −.02979 |
| Any ≥.65 rival | 6343 | −.01075 | −.01237 | −.02519 |
| Any ≥.80 rival | 1032 | +.00127 | +.00294 | −.01099 |

Unseen formulas measured .538675/.525639/.520922/.507858. Their intervals for the three differences were [−.02396,−.00211], [−.02918,−.00633] and [−.04289,−.01874]. The six intervals for formulas present during fitting also lie below zero. The ≥.80 changes remain uncertain. Inherited scan strata show small positive estimates on 506 singletons with all intervals crossing zero, and losses on 17,532 multiple-scan queries. These are exploratory subsets.

### Where did the score go?

| Model | RR after removing ≥.65 blockers | RR after removing <.65 blockers | Loss only ≥.65 | Loss only <.65 | Loss mixed |
|---|---:|---:|---:|---:|---:|
| Structure | .60473 | .89446 | .02186 | .28558 | .09087 |
| Decoy | .58650 | .89546 | .02023 | .30225 | .09254 |
| Transfer | .58079 | .89568 | .01994 | .30658 | .09333 |
| Both | .56688 | .89466 | .01888 | .31661 | .09715 |

Each intervention corrects only competitors ranked above or tied with the answer in one similarity range. All other comparisons stay fixed. The four scores span .00122 after correcting more distant competitors. Even perfect near correction leaves Both below unchanged Structure. On the 6,343 queries with close rivals, splitting mixed interactions equally credits Both with .00528 [.00016,.01040] less loss against close competitors while its loss against distant ones rises .03047 [.02271,.03823]. These are interventions on existing ranks. They locate the observed loss and say little about its cause inside the network.

| Model | Assigned / 169 | Both strict / 169 | Strictly blocked by third | Both sole first / 169 | Assigned / 438 | Both strict / 438 | Both first / 438 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Structure | 133 | 57 | 30 | 27 | 331 | 131 | 50 |
| Decoy | 141 | 56 | 29 | 27 | 342 | 137 | 52 |
| Transfer | 138 | 56 | 36 | 20 | 331 | 139 | 47 |
| Both | 143 | 55 | 34 | 21 | 337 | 129 | 43 |

Of 169 matched pairs, the number correctly assigned despite both spectra preferring the same candidate rose from 76 to 88 for Both. Independent wins in both directions fell by two. That accounts for the entire ten-pair assignment increase, with zero net change in single-direction accuracy. Additional structures strictly beat at least one truth in every blocked pair. Both's assignment difference was +.05917 [−.01177,+.13011], full double-first difference −.03550 [−.10300,+.03199]. These paired estimates are uncertain.

The catalogue decision favors retaining Structure. The extra training terms can reward a query-dependent formula prior, as [38408](2026-12-12_discovery_join-transfer-audit.md) showed with a lookup. The measurements here cannot establish use of that shortcut. Additional partner passes advance stochastic masks relative to Structure. Intervals cover family sampling within the current comparison, leaving training variability and previous adaptive choices unmeasured. This judgement excludes generation, formula recovery and transfer to hidden queries.
