---
date: 2026-12-11
line: discovery
arm: rival-offset
status: planned
result: unknown
topics: writer, neural-ranker, decision-layer-2q, eval-protocol
code: scripts/discovery/rival_order_offset.py
scratch: data/tmp/discovery_rival_offset_20261211
---

## 2026-12-11 · Direct offsets for coherent pairwise likelihood correction

### Registration after 37842 and before measuring the new policies

[37842](2026-12-11_discovery_rival-order.md) lost .00897 on held libraries. Three observations motivate this intervention. Its Enveda fit had only 66 informative generated targets and disproportionately strong prior weights. Efficiency of ordering among generated alternatives was better with [37810](2026-12-11_discovery_generated-order.md), which inherited a base fit across all keys. [37838](2026-12-11_discovery_rival-field.md) recently used a posterior-weighted comparison of same-formula alternatives. Searching slots and nested offsets found no previous [coherent pairwise loss](../ideas/transitive-rivals.md) with Direct as a fixed offset, trained on all competitors with only generated identities mutable. This follow-up is motivated by observations on the same exposed population. It supplies a mechanism check and measures a candidate change on development, without protected data or promotion.

**One primary intervention O.** Direct D remains intact. Use canonical N (native spectrum and analogs) and F (spectrum without analogs), never formula-only P. Compare every retained pair in 37818 using the exact N and F transforms from 37842. Define m_ij = D_i−D_j + β·x_ij. Fit the four nonnegative residual coefficients to minimize −sum log p_truth + .5 times squared coefficient norm, using p_i = 1/sum_j exp(−m_ij) as in 37842. Every retained key including catalogue keys competes in training and scoring. For missing information set the corresponding correction to zero. Unavailable targets provide no conditional gradient. No updates for fallback owners. Score in the same scale as D by adding log p_i(updated)−log p_i(base). Unsupported candidates keep D exactly. A generated candidate can still pass them. Apply the resulting order to generated slots alone as in 37810. Positions and scores remain fixed for every catalogue candidate, including the tail. The alternative alone never assigns relative odds to the catalogue.

**Exposure control.** Use the exact archived outer Direct scores. Recompute inner Direct scores of training questions in five folds, after excluding every family of the outer held library or panel fold, then every family of the inner receiving fold. Use only authorized training rows for a residual fit, without the library code, route, outcome group, prior, spelling flag or Direct nomination metadata as new predictors. No training owner sees its own label through the offset. Verify nested counts against 37789 and historical outer assignments against 37842. Inference uses the held Direct scores. The frozen 37818 teacher, nominations and archive have their prior exposure limitations.

**Controls.** N-only, F-only with identical offset and full competitors. G same N+F offsets but competitor set in training and inference restricted to generated keys. R0 is exact 37842 R with its P columns forced zero before fitting. Reproduce the previous R from the signed coefficient receipt and require rank hashes. D and historical S via the same releases. Pair O−D primary, O−S, O−R0, O−G, O−N-only, O−F-only, R0−R, R0−D, N-only−D, F-only−D, G−D. Primary 839 held libraries .85 members / .15 masked expected RR@25, all misses zero, plus ordinary folds and full 845 both splits. Same 8,192 merged-family bootstrap, 22 simultaneous exact contrasts per roster, pointwise cell intervals for at least 20 families, literal firsts and gross losses for masked NP, Enveda, V5-only, both generated member answers. Report held supervised log loss on retained generated answers, ordinary RR versus actual rivals and all ranking changes. No new proposals, chemistry, code edits to signed inputs or 992.

**Forecast.** Lead Δ+.0010 exact on 839 held libraries, +.00667 masked, 1/31 V5-only first, no member firsts lost. My forecast Δ+.0016 exact, masked .616, 1/31, no member firsts lost, 65% positive exact. R0−R +.005 on this roster with most recovery on Enveda. The latter forecast is a diagnostic using a post hoc intervention, sensitive to the correlated spectrum and prior channels. No claim about the leaderboard.

**Compute.** CPUjob 2 CPUs 4G 58s, estimate 7–20 CPU-s / 1.35 GiB RSS, zero GPU. Minimum ~4 CPU-s / .75 GiB for signed inputs, nested offsets, held pair projections and paired draws. Cache Direct fits by exact inner training support and its targets, use upper triangles once for the additional four-column evidence matrix and reuse 37842 transformed generated rows for R0. One aggregate. Synthetic CPUjob, one CPU 2G 26s, .7–4 CPU-s / .4 GiB vs .55 CPU-s / .22 GiB for imports and indexing. Repeat only on correctness failure.
