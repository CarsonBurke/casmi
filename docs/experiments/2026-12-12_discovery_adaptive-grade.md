---
date: 2026-12-12
line: discovery
arm: adaptive-grade
status: completed
result: "38364 TRAIN 18,038 supplied formula. Structure .576972 vs .561678 tower, +.015294 [.009834,.020755] simultaneous. Wide gave 64 vs 45 double wins on 169 pairs, 41 lost to additional rivals. Recurrence −.012970."
topics: inverse, eval-protocol, training-recipe, metric-key, dev-panels
code: scripts/discovery/adaptive_grade.py, tests/test_discovery_adaptive_grade.py
scratch: data/tmp/discovery_adaptive_grade_20261212/grade/
---

## 2026-12-12 · Controlled comparisons against the improved single spectrum encoder

Records search for adaptive-grade and challenge-grade found [38328](2026-12-12_discovery_challenge-grade.md). Tower improved TRAIN RR@25 from .541350 to .561678. Exclusive blockers below Morgan-2 .65 explained .01819 of this .02033 change. On the 169 matched pairs double decisions alone moved from 49 to 45, and both first against full lists moved from 18 to 20. Matched local exchange and improved catalogue scores can diverge.

Use [one frozen score row per new treatment](2026-12-12_discovery_adaptive-issue.md). The comparison includes recurrence, replay, wide, structure and adaptive in this order. Permit only the preregistered original or recurrent acquisition projections. Authenticate the predecessor controls and candidate, formula, physical comparison and owner axes, then attach the same answer ledger. Use only 38328 tower as the uncertainty control. Describe differences from 38232 rot_pair by subtracting its frozen observed means, keeping all five new models separate. No ensembles. The anchor is adaptive on this repeated panel. No reserve, promotion, online measurement or public claim.

**Forecast.** RR@25 .565 for recurrence, .570 for replay, .566 for wide, .568 for structure and .574 for adaptive. My expectation is fewer than 55/169 matched double decisions for the highest RR model. I expect replay to gain more on the widest inventories than on those with <128 entries. If the candidate representation constrains discrimination between isomers, structure should improve independent directional accuracy among measured close pairs. Check that in the same report regardless of overall score.

**Statistics.** Keep the original primary endpoint, identical tie treatment and all 18,038 TRAIN owners with true formula supplied. 446 absent targets get zero. On 10,668 merged families use 4,096 paired bootstrap draws and maximum absolute standardized changes across all five tower contrasts. Additional simultaneous families are exploratory, separately per metric and cell. Reproduce every archived tower mean, order and tie count before reporting. Carry over both measured reciprocal tests (438 close and 169 matched protocol), full-list interference verification, conditional shifts and accounting by widths, closest similarity ≥.65 and ≥.80, scan count and fitting formula multiplicity. Repeat the full-denominator threshold-based opportunity partitions. No subsampling, speculative completion of missing rows or omission of low-performing checkpoints.

**Cost.** The predecessor 38328 measured 5.52 CPU-s and 1.280 GiB RSS. Stream one parent and each fresh arm, release pages after reduction and use compact authenticated controls. Fixtures via cpujob 2 CPUs 3 GiB cap 32s, 2–7 CPU-s (.002 CPU-h) 1 GiB RSS, floor 1.5 CPU-s/.45 GiB anonymous on imports. Full grade via cpujob 2 CPUs 5 GiB 47s, forecast 6–17 CPU-s (.005 CPU-h), 1.7 GiB process RSS and .9 GiB anonymous vs ~5 CPU-s/.55 GiB anonymous for authenticated parent and arm scans, nearest and family draws. No GPU. Retain only compact outputs.

## 2026-12-12 · 38353 fixtures and control identity

Five checks passed in 2.17 pytest seconds and .42 GiB sampled anonymous. Tests cover changed inventory or projection declarations, the different tower row numbers in the 38327 prices and 38328 compact grade, signed payload drift, treatment transitions with shared families, and tolerance-sensitive independent pair verification. Ruff passed. The [adaptive judge](../../scripts/discovery/adaptive_grade.py) digest is 85fe68c60e52295da782570aad47754042d32888bd5dd89e1211b6f48d18b5e0. The predecessor grade digest is 138cfb968b4b0a8c81efad0b43373eab776f394aa2980e1fa96436f577a97f28. For every matched pair the new grade also runs the [38338 maximum-over-competitors check](../../scripts/discovery/verify_pair_decisions.py) separately from rank counting.

```sh
scripts/host/cpujob --name adaptive-grade --mem 5G --threads 2 --time-limit 47s -- \
 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
 .venv/bin/python -u -m scripts.discovery.adaptive_grade --issue "$ISSUE_SHA" --fit "$FIT_SHA"
```

## 2026-12-12 · 38364 ordered comparison

[38350 fit](2026-12-12_discovery_adaptive-fit.md) 6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9 and [38360 issue](2026-12-12_discovery_adaptive-issue.md) 56eed0a3dd367018b36f6cd1abf34e33af54471c61ac544373a79791e0211b51 graded to [38364](../../data/tmp/discovery_adaptive_grade_20261212/grade/grade.json) 7c281b00b9a57b41fc7ced5066d4c9c1d3e2a8038f509707439d4dd49a660755. All 38328 control orders, tie counts, owner and reciprocal means matched. The matched-pair verifier independently reproduced every exclusive maximum and transition against the dense lists. Runtime 6.82 CPU-s, 1.270 GiB process RSS, .529 GiB sampled anonymous and 3.667 GiB total scope including file cache. Compact products 10,822,800 order bytes, 1,731,648 count bytes and 334,104 receipt bytes.

| One checkpoint | RR@25 | First | Paid | RR change vs tower, simultaneous 95% | RR vs rot_pair | Improved / harmed vs tower |
|---|---:|---:|---:|---:|---:|---:|
| tower | .561678 | .438879 | .860849 | reference | +.020328 | |
| recurrence | .548708 | .426987 | .850870 | −.012970 [−.018995,−.006944] | +.007358 | 4170 / 4672 |
| replay | .560745 | .437105 | .859131 | −.000933 [−.005828,+.003962] | +.019395 | 3977 / 4013 |
| wide | .562840 | .440930 | .860184 | +.001162 [−.004550,+.006873] | +.021490 | 4256 / 4246 |
| structure | .576972 | .456204 | .868001 | +.015294 [+.009834,+.020755] | +.035622 | 4478 / 3733 |
| adaptive | .564441 | .443092 | .859352 | +.002763 [−.003020,+.008547] | +.023091 | 4356 / 4240 |

Structure raised sole-first or tie-shared first credit by .01732 [.00930,.02535] and paid credit by .00715 [.00226,.01204]. In full-list scoring, 1,684 owners moved from positive credit below sole first to sole first, versus 1,376 the other way, net +.01137 RR. Changes in positive non-first credit accounted for +.00293. The 621 crossings from unpaid to positive vs 492 in reverse accounted for +.00099. No miss was removed. Across all 2,931 receiver owners with inventories unknown to FIT, structure improved .01810 [.00450,.03170]. Replay changed −.00624 [−.01984,+.00735] on width ≥10,000 and +.00618 [−.01586,+.02821] at width <128. The point estimates oppose my replay forecast. The recurrence loss was −.01341 [−.01966,−.00715] on 17,532 multiple-scan queries and +.00216 [−.03112,+.03545] on the 506 singleton queries.

### Is improvement local?

| Model | Assigned / 169 | Both strict / 169 | Blocked by third | Both first in full lists / 169 | Assigned / 438 | Both strict / 438 | Both first / 438 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tower | 132 | 45 | 25 | 20 | 327 | 124 | 43 |
| recurrence | 136 | 55 | 30 | 25 | 337 | 141 | 43 |
| replay | 133 | 57 | 37 | 20 | 316 | 129 | 40 |
| wide | 136 | 64 | 41 | 23 | 329 | 155 | 48 |
| structure | 133 | 57 | 30 | 27 | 331 | 131 | 50 |
| adaptive | 136 | 51 | 29 | 22 | 328 | 136 | 49 |

Wide gained .11243 [.02441,.20044] in double-win fraction on the 169 matched measured pairs and .07078 [.00868,.13287] on all 438. Matched mean directional accuracy increased .05621 [.00900,.10343], while assignment changed .02367 [−.05312,+.10045]. Full-list double wins improved only .01775 [−.05134,+.08684]. Each of the 41 blocked cases had at least one additional structure strictly ahead of the answer. All counts use pairs, so some endpoints recur. Intervals cluster both families through connected components. The best RR model exceeded the forecast of fewer than 55 matched double wins. Its matched directional difference +.02959 [−.01566,+.07483] remains uncertain.

On 6,343 owners with any ≥.65 rival, structure improved RR by .01191 [.00246,.02135]. Splitting interaction losses equally gives .01118 [.00290,.01947] improvement against farther rivals and .00072 [−.00489,+.00634] against near ones. On the 1,032 ≥.80 cases the RR change was +.00268 [−.02061,+.02598]. Across all 18,038 the structure losses are .02473 missing, .02186 blocked exclusively by ≥.65 rivals, .28558 exclusively by <.65 rivals and .09087 by both. Correcting every above-target and tied ≥.65 competitor only would reach .60473. Correcting every farther competitor only reaches .89446. These are answers to two oracle interventions conditional on all other scores being fixed.

The model widening the structure comparison improves overall ordering, while increasing spectral width shows a more localized gain in paired decisions. The all-change treatment also alters the observations and training distribution, so it does not isolate the interaction between those widths. The comparison omits formula recovery and de novo search. It does not predict leaderboard score.
