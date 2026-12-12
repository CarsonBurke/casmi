---
date: 2026-12-11
line: discovery
arm: shortlist
status: completed
result: "845 owners, all search tails vs Direct +.000361 [−.000305,+.001582], two of 24 recovered. With actual scores, perfect subset selection gains at most .000567 panel and .000677 leave-library."
topics: writer, metric-key, retrieval-recall, eval-protocol, neural-ranker
---

## 2026-12-11 · Does pruning search after rank 25 cost the Direct reader actual score?

[Loss accounting](2026-12-11_board_loss-atlas.md) assigns .03053 to 20 members and four masked questions omitted by [Direct](2026-12-11_discovery_choice.md). This measures opportunity with the answer known. [Earlier single-stage recovery](2026-12-01_zero-lgbm_v10-audit.md) failed to put most recovered keys in the issued list. [Support-aware search](../ideas/open-support-key-posterior.md) motivates scoring a marginal opportunity at the stage where it would compete. Test the fixed Direct coefficients from the original fold and the independent leave-library partition, holding old logits and normalization constant. All 845 owners, including zero grades on misses. This retrospective study reuses fitted controls. The v13 archive is descriptive due to [fitted decisions](2026-12-11_discovery_historical-exposure.md).

### 2026-12-11 · Unlabeled cost prediction before grade

Read the pinned 429,665-key union. Keep all 34,615 original slots. Bind each omitted canonical search key to the same maximum-score drawing with canonical tie breaking, raw rank and score plus its archived S_ret, log_P_ppm, log_P_iso and log_L_E. Keep the original per-query reference maxima for all seven Direct observations, among original slots. Empty writer fallback preserves search. No fabricated logits. For unscored search-only keys the inverse embedding, bit compatibility and expected Tanimoto are unknown. Bound each using the encoder identity S_ret = tau × cosine + b × bit, maximum possible subset sum of the signed bit logits, and the maximum feasible soft Tanimoto over binary subsets given a fixed spectrum. For a fixed popcount the best subset comprises the top probabilities. Search for all new keys whose upper bound can reach at least the original rank 25, allowing canonical ties. Verify on already known rows. If avoidable, do not compute any extra fingerprints. Measure this surviving fraction and cache-absent counts before choosing the size of the value replay. Predict more than half of tail candidates can be excluded by this calculation.

Use scripts.discovery.shortlist under cpujob with 4G cap / two CPUs / 58s, no GPU. Floor one projection over 572,179 archived keys, two pinned score joins, and 845×2 small bound evaluations, ~3 CPU-s and .8 GiB RSS. Expect 5–16 CPU-s (.005 CPU-h), ~2 GiB RSS including mapped Morgan cache and projected v32 Stage-1 fingerprints. Synthetic fixtures through cpujob 3G/2 CPUs/38s, CPU floor 1.5s/.3 GiB imports, estimate 3–9 CPU-s/.55 GiB. No new model fit or external endpoints. The production chooser receives no answers. No read of the 992 or Kaggle.

### 2026-12-11 · Prespecified score test after the cost projection

36478 verified all 21,125 original search-only values under independent component bounds. 122,177/395,050 tails survived the first loose bound under fold-specific coefficients. Of 121,743 distinct survivors 99,111 existed in the stage-1 FP archive and 3,453 more in the shared cache. Cost 2.85 CPU-s, 1.37 GiB RSS and .65 GiB anonymous. This was a cost projection with no label or score outcome. It used the coarse component-only extrema and a single tie band. The final screen must widen twice to include the case of a retained key tied beneath rank 25 which a lower entrant also ties.

Primary treatment. Extend every surviving search-only row using the published Direct coefficients, leaving all existing scores exactly unchanged. Evaluate missing cosine as (archived S_ret − b × recomputed signed bit sum) / tau. This defines the extension and permits a tighter bound using the known score. Verify this projection against the original 21,125 retained search-only observations. Recompute the bit sum and expected Tanimoto from the archived query and exact drawing fingerprint. Resolve the screened keys once across the existing five-fold and held-library models. Read stage-1 fingerprints first, then extend the shared Morgan cache for distinct genuinely missing stage-2 structures only. Check computed scores lie within bounds. Report full extension vs frozen Direct under both split policies. Secondary comparisons admit at most the next 8, 32, or 128 extra search rows ranked either by the optimistic bound or by original search order, including cutoff ties. Empty-writer owners retain the exact search fallback. Measure added positions, gradeable answers, actual rank changes, gross wins and losses, family-bootstrap intervals across the registered cells, and relative contributions of masked and member answers. Retain all misses. Show the exact upper bound from inserting only the truthful tail key with its maximum score under the published feature ranges and dropping other entrants, with no credit for answers still outside rank 25. Report earlier v13 outcomes for this subgroup only as retrospective context. I predict <.002 exact gain despite .03053 potential, fewer than half the 24 reaching the top 25. Uncertain sign of the full extension.

CPU cap 5G and two CPUs for 108s under cpujob. Minimum one projected archive pass (~3 CPU-s, 1.4 GiB RSS), batched lookup and sparse addition of active bits for survivors plus ~.35ms per genuinely new drawing. Expect 7–33 CPU-s (.01 CPU-h), 1.7–3 GiB RSS, <=1.2 GiB anonymous. Scratch under data/tmp/shortlist_20261211/ retains only per-question aggregates and the full split diagnostics. No new fit or GPU. Focused tests reuse the initial fixture budget.

### 2026-12-11 · Full replay

Job 36503, `python -m scripts.discovery.shortlist`, [aggregate and intervals](../../data/tmp/shortlist_20261211/report.json) and [24 omitted answers](../../data/tmp/shortlist_20261211/omitted.parquet). CPU 8.50s, RSS 1.41 GiB, .81 GB anonymous. The union of both screens required 132,941/395,050 extra inverse observations. Stage-1 supplied 112,567 rows. The shared Morgan cache supplied 20,374 rows including 17,270 new distinct structures. The recovered cosine agreed with the original Direct archive to 5.48e−7 maximum on 21,125 original exclusive keys. Logistic coefficients reproduce both controls to 1e−10.

| Extra policy per owner | Offered rows | Panel observations | Answers offered | Panel top 25 | Panel wins / losses | Panel Δ | Leave-library Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Next 8 search | 6,761 | 6,209 | 7 | 2 | 2 / 1 | +.000539 | +.000576 |
| Next 32 search | 27,040 | 22,372 | 12 | 2 | 2 / 4 | +.000417 | +.000559 |
| Next 128 search | 108,165 | 59,029 | 17 | 2 | 2 / 4 | +.000361 | +.000500 |
| Top 8 bound | 6,760 | 6,307 | 5 | 2 | 2 / 4 | +.000361 | +.000558 |
| Top 32 bound | 27,040 | 22,894 | 11 | 2 | 2 / 4 | +.000361 | +.000500 |
| Top 128 bound | 108,161 | 60,520 | 18 | 2 | 2 / 4 | +.000361 | +.000500 |
| All | 395,050 | 92,422 | 24 | 2 | 2 / 4 | +.000361 | +.000500 |

All 845 owners. 8,192 paired resamples of 581 merged families conditional on fitted scores. Full extension .787209 → .787570 with pointwise 95% [−.000305,+.001582], simultaneous [−.000435,+.002326]. Gross gain +.000567 and regression .000205. Leave-library .778125 → .778624, three wins and eight losses, [−.000148,+.001685]. The next eight search positions matched all gains and reduced regressions in both split policies. Its paired intervals [−.000054,+.001707] and [−.000040,+.001758] both span zero. Ranking by optimistic bound was useful for skipping computation but weak for selecting high-value keys. The eight-row alternative still needs all original search keys and scores. This measures incremental inverse evaluations only.

Nineteen of 20 member omissions are PUB, all 20 catalogue, median 19.5 extra positions, fitted v13 raw-window RR .15479. The four masked NP omissions require 18, 87, 162 and 271 extra positions. Three come from analog mass differences and one from BRICS. Fitted v13 scored .50 on those four. Neither Direct extension recovered any of them. On the full panel, member Δ+.000457 and masked Δ−.000183. Members w1:267580 and w1:219827 entered at ranks 3 and 14. Leave-library adds w1:102682 at rank 24. Even inserting only the omitted answer with optimistic bit and cosine evidence bounds the gain at .002422 panel and .002315 leave-library, far below the .03053 opportunity from awarding every omitted answer first place. This bound assumes the old logits, learned coefficients and reference maxima stay fixed.

36532 passed ten tests, .39s pytest, .01 GB reported anonymous. These exhaust binary fingerprints on multiple eight-bit problems, verify tie credit across the 25 boundary and reject unsupported coefficient signs.

### 2026-12-11 · Post-read verification before interpreting the bottleneck

Records search for “tail score” and “fixed logits” found no matching experiment. Verify the original weighted decomposition on every retained search-exclusive score, then use the actual omitted scores to tighten the oracle. The best possible subset under these exact scores issues only the true tail key. Report how much this oracle improves on full extension and compare the contribution of the two original search features to the deficit against each retained leader. For skipped rows the optimistic bound supplies only a one-sided deficit. Expect fewer than five omitted answers can earn any credit on either split. No fit, policy changes, label-based candidate prefilter, additional artifact, GPU or new population. Cache reuse budget 5G / 2 CPUs / 35s, 4–10 CPU-s (.003 CPU-h), 1.5 GiB RSS, .9 GB anonymous. Floor one projected pass ~3 CPU-s and 1.4 GiB RSS.

### 2026-12-11 · Perfect subset selection with actual evidence

36539 `python -m scripts.discovery.shortlist_audit` reproduced the policy counts, wins, losses and RR changes exactly. CPU 5.11s, RSS 1.47 GiB and .62 GB anonymous. No new drawings. Inserting only the true omitted key with its actual score gains **.000567** panel, recovering two, and **.000677** leave-library, recovering four. This is the maximum gain for any choice of extra candidates while current scores are fixed. The original .03053 opportunity would require substantial reordering.

Against the retained rank-one candidate, Direct's original search rank and score-gap terms cost the omitted answer a median 4.848 logits (4.910 leave-library). The median total gap is at least 5.036 (5.140). Even granting parity on those two terms leaves at least 13 of 24 behind on panel, 11 leave-library. These are separate medians. The one-sided gaps use actual scores for 16 panel answers and 13 leave-library answers, allowing all others their optimistic scores. No empty-writer fallbacks among the 24. Wider scoring alone offers little room. The next order comparison needs to train on wider support and test how much to trust these search terms against independently measured evidence. Neither this adapted diagnostic nor v13's fitted outcomes authorize promotion.
