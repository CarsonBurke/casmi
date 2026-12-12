---
date: 2026-12-12
line: discovery
arm: adaptive-grade
status: running
result: unknown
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
