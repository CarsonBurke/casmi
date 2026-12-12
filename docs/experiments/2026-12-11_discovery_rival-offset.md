---
date: 2026-12-11
line: discovery
arm: rival-offset
status: completed
result: "37863 nested N+F offsets, 839 held libraries, Δ+.000498 [−.000566,+.001683] vs Direct. Refitting 37842 without P recovers +.00794 [+.00398,+.01232] on libraries vs −.00033 on ordinary folds."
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

### 2026-12-11 · 37863 measurement

**Primary O preserved every member's rank. The observed exact gain was small and uncertain.** D .781177 to O .781674 after excluding three V5-contact families and holding out entire libraries. Masked RR moved .605206→.608523, Δ+.003317 [−.00378,+.01122]. Ten masked RR gains totaled 1.300 and three harms totaled .520. The model gained two masked firsts, lost one and gained one paid answer. Neither generated member lost a first. V5-exclusive answers gained four times, lost zero, with 20→21 paid and zero firsts. Both forecasters overestimated the movement of the primary arm.

| Population and split | O−D [paired 95%] | Simultaneous 95% | O masked | O NP | V5-only first | G−D |
|---|---:|---:|---:|---:|---:|---:|
| 839 libraries | +.000498 [−.000566,+.001683] | [−.001308,+.002303] | .60852 | .50845 | 0/31 | +.001110 |
| 839 ordinary | +.000951 [+.000137,+.002188] | [−.000761,+.002662] | .62989 | .53597 | 1/31 | +.001622 |
| 845 libraries | +.000758 [+.000072,+.001776] | [−.000661,+.002178] | .60204 | .49335 | 0/32 | +.001529 |
| 845 ordinary | +.001258 [+.000203,+.002652] | [−.000739,+.003255] | .62453 | .52062 | 1/32 | +.002320 |

**Controls with fixed generated positions, primary 839 libraries.** O fits all 691,871 pairs under their held assignments. G is the same correction fitted and applied within 255,075 generated pairs. N and F here each use the relevant pair of residual terms and compete against all keys. R0 refits 37842 after zeroing both P columns.

| Policy | Exact | Members | Masked | NP | Shared NP | Enveda | V5-only | V5-only first | Masked first saved / lost | Masked paid saved / lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D | .781177 | .81223 | .60521 | .50651 | .57473 | .67101 | .12887 | 0 | 0/0 | 0/0 |
| S [37810](2026-12-11_discovery_generated-order.md) | .782611 | .81223 | .61477 | .51273 | .59263 | .68279 | .16901 | 1 | 4/2 | 6/0 |
| R [37842](2026-12-11_discovery_rival-order.md) | .772207 | .80993 | .55844 | .46999 | .59110 | .61740 | .19720 | 2 | 6/20 | 9/4 |
| R0 | .780147 | .81081 | .60638 | .46937 | .59110 | .69772 | .37349 | 6 | 12/15 | 9/3 |
| G | .782287 | .81223 | .61261 | .50611 | .59356 | .68361 | .17830 | 1 | 4/2 | 7/0 |
| N | .781676 | .81223 | .60854 | .50845 | .57743 | .67526 | .13210 | 0 | 2/1 | 1/0 |
| F | .781355 | .81223 | .60640 | .50845 | .57743 | .67169 | .13200 | 0 | 1/1 | 1/0 |
| O | .781674 | .81223 | .60852 | .50845 | .57743 | .67524 | .13200 | 0 | 2/1 | 1/0 |

O−S −.000936 [−.002180,+.000213]. O−G −.000613 [−.002211,+.001137], O−N −.000002 [−.000010,+.000003], O−F +.000319 [.000000,+.001077]. G−D +.001110 [−.000947,+.003116]. G moved V5-only Δ+.04942 [+.02164,+.08821], 14 wins and no harms, and shared NP Δ+.01883 [+.00194,+.03771]. These subset intervals are pointwise. G and O each preserved both generated member firsts. O relabeled 4,854 paid slots, with one Direct score tie and no cross-source ties. Member and masked expected and literal RR agreed.

**What the prior ablation identifies.** R0−R +.007940 [+.003976,+.012318], simultaneous [+.001198,+.014681]. On Enveda masked the change was +.08032 [+.03994,+.12474], on NP −.00062 [−.00155,0] and on the 31 V5-only +.17629 [+.06454,+.30105]. Ordinary folds gave R0−R −.000330 [−.001812,+.001152]. This difference is large enough to change the interpretation of the original model. The held Enveda fit replaced P's sequence weight 1.616 and per-token weight .535 with increases in N sequence .158→.597 and F sequence 0→.743, alongside changes in the Direct terms. This measures the effect of removing P and retraining. It cannot identify the chemistry underlying the prior correlation. Against D, R0 improved 19 V5-only answers with zero harms and gained six V5-only firsts, but lost 15 other masked firsts and one of the two generated member firsts. R0−D −.001030 [−.006636,+.004146].

**Why all-competitor training changed little.** Under O on 839, every library fit set both whole-sequence slopes to zero. The held Enveda fit, with 366 informative contests, assigned N/F per-token .089/.102. G had 66 contests, assigned N/F sequence .719/.495 and zero per-token. The same search logit difference can survive O and move substantially under G. The [Direct source deficit](2026-12-11_discovery_rival-pressure.md) remains an input to both policies. Changing where supervision comes from and which rivals contribute to the denominator are bundled in O versus G.

| Held generated answers | n | All rivals D → O | Generated rivals D → G |
|---|---:|---:|---:|
| All | 220 | 1.92577 → 1.88383 | 1.09620 → .93374 |
| Masked NP | 85 | 2.31908 → 2.26976 | .79730 → .65131 |
| Masked Enveda | 133 | 1.69882 → 1.66112 | 1.29924 → 1.12403 |
| V5-only | 31 | 5.78386 → 5.65014 | 4.35153 → 3.75811 |

Each column is mean negative log strength before slot projection. Lower is better, and only paired values with the same competitors are comparable. No absent target supplies a conditional observation. The reciprocal rank results include all absent and unsupported targets. The gap between conditional loss movement and paid ranks illustrates how well an update can improve a poor candidate's odds yet seldom lift it over the leader.

**Reproducibility.** [37862](../../tests/test_discovery_rival_order_offset.py) passed all five synthetic checks including exact R0 refit parity, outer and inner poisoning, reduction to softmax and abstention. .738 CPU-s / .267 GiB process RSS. The [37863 judge](../../scripts/discovery/rival_order_offset_grade.py) used the [nested model](../../scripts/discovery/rival_order_offset.py) with all receiving counts authenticated to 37789. It checked scores and paid order hashes of D, S and R against 37842. No signed scripts changed. [Aggregate](../../data/tmp/discovery_rival_offset_20261211/receipt.json) SHA-256 `e35b428ee9b1238472d379355d86ff1153f5bf1f2ba3677ac27f8dc5b96f9b8b`, 820,333 bytes. 6.73 CPU-s / .836 GiB peak RSS, scope 6.07 CPU-s / .632 GiB peak anonymous. These measurements are conditional on fitted programs and the exposed panel. Simultaneous intervals cover the prespecified contrasts within this read, excluding selection of the hypothesis after 37842. No promotion.

### 2026-12-11 · Denominator clarification

The counts 691,871 all pairs and 255,075 generated pairs denote the prepared upper triangles across all 845 owners. Only active rows enter a receiving or training fold. The fitting loss sees only the training target's comparisons, one list loss per represented choice. All pair scores participate at inference on the corresponding receiving lists. The 839 results exclude the six flagged owners throughout both levels of training and evaluation.
