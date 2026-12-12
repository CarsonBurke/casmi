---
date: 2026-12-11
line: discovery
arm: writer-arbitration
status: completed
topics: writer, generation, eval-protocol, shortcut-leakage, metric-key
result: "845 exact, gate Δ+.01105 [−.00286,+.02513] vs v32, +.09607 vs equal, −.00237 vs global. C3 +.06589 [+.04667,+.08715]. Leaving libraries out Δ+.00586."
---

## 2026-12-11: writer-arbitration (discovery)

Can the [writer arbiter](../ideas/writer-arbitration.md) use the search score distribution to price new structures? The [historical vote](2026-12-11_discovery_writer-complement.md) gained .06012 masked and lost .05674 exact on an offer set with identity-dependent availability. Search found [older mixed W1 evidence](2026-11-25_bayes-posterior_w1-mixed-evidence.md) and [learned route odds](2026-12-11_posterior_rival-attention.md), including an uncertain +.01455 spectral routing gain. Following [one posterior](../one.md), learn correlated route weights. Do not train or evaluate here on historical Writer V5 offers.

Freeze scripts/discovery/arbitrate.py on the new uniform raw V5, job 36038, manifest 54727b31, K16 distinct validated structures on all 845 opaque IDs. Bind the released receipt and both tables before grading. Use v32's pinned primary candidates, highest score per issued metric key. Keep all 607 members and 238 masked C3. No scan, catalogue, history, popularity, coverage, availability count, class, truth, query ID, source library or acquisition features in ranking. Merge candidates by key and use only relative search scores, ranks and cross-list agreement. Empty writer responses retain v32. A shared key occupies one slot.

Compare v32, V5, equal reciprocal votes and two regularized conditional logits. Global uses a monotone combination of log search rank and log one plus gap to the best, a writer-only offset with log rank decay, and a shared-key adjustment with its own log writer rank decay. Primary gate adds query-dependent writer-only offsets for log one plus top-two search margin, log summed relative exponential mass of the search top 25, and sum of reciprocal rank products on shared keys. Both allocate a nuisance outside logit dependent on search confidence to every query. Learn against one key or outside with summed cross-entropy, unit L2 and monotone rank constraints, no tuning. Fit on the first 25 search-exclusive candidates including cutoff ties plus every V5 proposal. Lower exclusive ranks cannot enter the 25 with a monotone scoring rule. Grade full lists and retain outside misses at zero.

Use the five pinned panel folds, removing every training family touching each held set using the [transitive W1 and panel closure](2026-12-11_board_domain-replay.md). Also stress the same gate leaving out each acquisition library bucket and all its relatives. Learned weights are fit once per split. The split protects the arbiter only. Frozen upstream tapes are historical and adapted. In particular eight historical V5 fit scans meet the newer copy predicate. Development only, with no held confirmation, board labels or promotion.

Report paired 8,192-draw merged-family intervals conditional on the fitted predictions. Primary score .85 member plus .15 masked expected tied RR@25. Simultaneous exact contrasts gate vs v32, equal, global, v13 original and raw window, global vs v32, leave-library gate vs v32 and gate. Report top-one gains/losses, fold and library sensitivity and C1/C2/C3 costs. Predict gate >equal by .02 and >v32 by .002 with masked gain >.015. Less confident about gate vs global and library transfer.

Budget 0 GPU-s, <.03 CPU-h. Floor one projected read of v32, the signed release and family metadata, ~35k training rows per pass and ~38 MiB family bootstrap array. Expect 4–18 CPU-s and .45–.95 GiB RSS with Polars, NumPy and SciPy. CPUjob 3G / 2 CPUs, report data/tmp/discovery_20261211/arbiter.json. Synthetic unit tests <5 CPU-s beyond imports and <1 GiB.

### 2026-12-11 · Before release

For interpretation only, decompose gate minus v32 by which proposals contain the answer (search only, writer only, shared or neither). Use sums over each component's full denominator. Add pointwise top-one intervals from the same family draws. Neither calculation affects training or candidate choices.

### 2026-12-11 · Primary read

Job 36082 ran `python -m scripts.discovery.arbitrate` against the [uniform release](../../data/tmp/discovery_20261211/raw-v5-offers/receipt.json) bc7e722b. [Original report](../../data/tmp/discovery_20261211/arbiter.json) e5a72e78. Used 2.35 CPU-s, .624 GiB RSS and .39 GB peak anon. Eight tests passed in 36071, including replacing the held labels and the labels of their relatives. All 845 queries were attempted, 844 nonempty and 13,490 writer proposals. Fit support 34,615 choices, graded union 429,665 after primary and canonical drawing collapse. Reproduced every v32 RR within 1e−7. Across 581 merged families, removed 41, 27, 25, 115 and 24 additional relatives respectively in the five folds.

| Method | Members | Masked C3 | Exact |
|---|---:|---:|---:|
| v32 | .80948 | .54837 | .77032 |
| V5 only | .35053 | .62918 | .39232 |
| Equal vote | .69048 | .65592 | .68530 |
| Global | .81506 | .60626 | .78374 |
| Gate | .81086 | .61426 | .78137 |
| Leave-library gate | .81027 | .58300 | .77618 |
| v13 raw-window replay | .79792 | .68181 | .78051 |
| v13 original precursor | .82652 | .68181 | .80481 |

Gate vs v32 exact +.01105 [−.00286,+.02513], simultaneous across eight contrasts [−.00627,+.02987]. Gate vs equal +.09607 [+.08189,+.10858]. Global vs v32 +.01342 [−.00051,+.02776]. Gate vs global −.00237 [−.00490,+.00003], simultaneous [−.00616,+.00071]. Gate gained .00800 over global on C3 and lost .00420 on members. Neither gate nor global demonstrated an exact gain over v32. Gate vs v13 raw window +.00086 [−.02208,+.02153] and vs original −.02344 [−.04645,−.00284]. Intervals here and below are pointwise unless labelled simultaneous.

Gate vs v32 on C3 +.06589 [+.04667,+.08715]. Of 238 masked owners, 172 shared answers contributed +.04883 to that number, 32 writer-only +.02458 and 21 search-only −.00752. Both missed 13. Among 607 members there were zero writer-only answers. The 311 shared contributed +.01601 and 280 search-only −.01463. Members +.00138 [−.01486,+.01829], C1 −.00903 and C2 +.00227. Across five folds the first-ranked shared boost is +2.20 to +2.57 logits. The margin suppresses new writer offers in every fold, with coefficients −1.71 to −1.49. Independent agreement is a useful signal here even when the writer has little reach beyond search. Agreement can still reflect correlated upstream errors.

Gate top-one wins/losses 26/14, exact +.00987 [−.01170,+.03148], masked +.03782 [+.01282,+.06723]. RR wins/losses 101/75, four of five folds positive on plain RR. Withholding each acquisition library and its relatives leaves +.00586 [−.00832,+.02013] exact vs v32. Four of eight libraries lose on plain RR, including MoNA −.03102 and RIKEN −.02932, range to +.10158 on Spectraverse. These intervals condition on the fits. v32 upstream OOF may be non-nested with respect to arbiter training and the merged families. Repeated development plus eight historical scan matches limit the inference. No promotion.

### 2026-12-11 · Supplemental check registered after the primary read

The uniform evaluator localized eight old fit matches to three members. Keep the measured script and artifact unchanged. Use scripts/discovery/arbitrate_sensitivity.py to reproduce the registered arms and all original grades and add np250, np_lowlit, np_highlit, pub, e180 and heavy550_notwin inside the same 845. Then remove the three owners and every peer in the transitive merged family map before training or grading and refit every registered learned arm under the same folds and library splits. Bind discovery's signed external exclusion mask in opaque order. Expect unchanged gate vs global sign after exclusion. No tuning. This checks dependence of arbiter training and evaluation on affected families, with the historical upstream models still fixed. Budget 0 GPU-s and <.02 CPU-h. Floor one projected read and two applications of the measured logit and bootstrap (~3 CPU-s, ~.6 GiB RSS). Expect 4–10 CPU-s, .6–1 GiB with 3G / 2 CPU admission. Write data/tmp/discovery_20261211/arbiter_sensitivity.json.

### 2026-12-11 · Supplemental results

[36106](../../data/tmp/discovery_20261211/arbiter_sensitivity.json) reproduced every primary fit, grade and contrast including interval endpoints before loading the [external exclusion receipt](../../data/tmp/discovery_20261211/judge-only/receipt.json). CPU 2.91s, .635 GiB RSS, .46 GB peak anon. Job 36104 passed ten tests including input order permutation, family removal and rejecting any change to the original findings. The intervals in this table are pointwise. These six views overlap and were requested after the primary read.

| Within the 845 | n | Gate vs v32 | Global vs v32 | n after removal | Refit gate vs v32 |
|---|---:|---:|---:|---:|---:|
| np250 | 99 | −.00028 [−.00096,.00000] | −.00011 | 99 | −.00020 |
| np_lowlit | 79 | −.01137 [−.04976,+.01656] | +.00296 | 78 | −.01088 |
| np_highlit | 349 | +.00546 [−.01794,+.02685] | +.00930 | 347 | +.00773 |
| pub | 234 | −.02170 [−.03893,−.00607] | −.01425 | 231 | −.02083 |
| e180 | 300 | +.02436 [+.01105,+.03888] | +.02062 | 300 | +.02427 |
| heavy550_notwin | 79 | −.02321 [−.06442,+.01667] | −.00675 | 78 | −.01752 |

Removed three affected members and three masked relatives, three merged families in total. Refit all 18 models on the reduced roster using the same folds and library buckets. On 604 members and 235 masked owners, gate vs v32 +.01234 [−.00204,+.02689], global vs v32 +.01380 [−.00064,+.02902]. Gate vs global −.00145 [−.00428,+.00166]. The direction persisted. C3 gate gain vs v32 +.06629 [+.04606,+.08767]. Leaving libraries out +.00731 [−.00674,+.02184]. The PUB loss and e180 gain persisted after family removal. The results concern relative rankings on these offers. Agreement refers to proposals from distinct systems and does not imply statistical independence. The sensitivity refits only the arbiter. In particular hidden v32 training overlaps across upstream OOF splits remain possible.
