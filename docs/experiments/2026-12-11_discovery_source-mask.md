---
date: 2026-12-11
line: discovery
arm: source-mask
status: completed
result: "37868 on 839 held-library owners. Writer-only RR .14657→.30659, +3 firsts. Members lost 23 firsts and gained one. Mixed .785819→.769490, Δ−.016330 [−.024586,−.008948]. Rate correction .781305."
topics: writer, neural-ranker, shortcut-leakage, eval-protocol, metric-key
code: scripts/discovery/source_mask.py, scripts/discovery/source_mask_grade.py
scratch: data/tmp/discovery_source_mask_20261211
---

## 2026-12-11: source-mask (discovery)

### 2026-12-11 · Before fitting

The [37677 margins](2026-12-11_discovery_c3-margins.md) attributed −2.62 logits on writer-only losses to source intercepts, while a different set of 43 shared NP losses had −3.11 from inherited rank and gap. [37722](2026-12-11_discovery_free-pricing.md) and [sensitivity](2026-12-11_discovery_pricing-sensitivity.md) found 3/410 training positives versus 28/300 Enveda-held positives on writer-only keys. [37820](2026-12-11_discovery_canonical-grade.md) recovered 13 writer-only firsts with canonical N alone and none when fitting N alongside Direct, despite .785819 overall versus Direct .781177. [Anchoring](2026-12-11_discovery_anchored-writer.md) trained directly on the sparse observed event. [Incidence](2026-12-11_discovery_incidence.md) examined rate correction on held batches. Records search for source masking, shared nominations and dropout found no matching training intervention. Test [withholding a redundant nomination](../ideas/discovery-source-mask.md).

**Primary comparison.** Fit Direct + canonical N with and without training-only search masking. Use the 37820 triple, original ranking support of 34,615 canonical slots, and its exposed-family exclusion. Eight held acquisition libraries, purging all training owners related to any receiving owner, on 839 owners, 578 merged families. Keep misses at zero. The fixed .85 members and .15 masked mixture is the primary expected RR@25. No ordinary folds, reselection, reserve, competition data or submission. Use [signed Direct](2026-12-11_discovery_choice.md) and signed N-only prices as the clean controls. Reproduce both controls for the registered views.

**Omission.** Each fit owner with s shared nominations contributes half a unit of weight to the original menu and 1/(2s) to each of its s variants. Each variant removes one shared key from the complete primary search, retaining its writer offer and writer rank. No owner without shared keys changes weight. Use all shared keys irrespective of their rank, evidence or correctness. The existing first 25 search-exclusive keys including cutoff ties are untouched. Recompute search midranks against the complete surviving search, score gaps from the surviving leader and both outside cues, the transformed top-two margin and log mass of the top 25 relative to first. Remove the hidden key's search E, isotope and ppm, recenter those channels on available survivors, and recompute the role interactions. Preserve each key's separately issued inverse evidence, canonical N and support, holding the original winning drawing constant. The intervention withholds the nomination on that fixed drawing. It cannot simulate regenerating its structure, upstream rescoring of rivals or alternate drawings. Fit the same listwise logit with an outside response for misses, unit ridge and existing monotonicity constraints. Every graded menu is the original undisturbed factual one.

**Controls.** Also fit masked Direct without N. Separate the artificial incidence shift from the change in relative evidence with one scalar correction of masked N. On each fit partition only, choose the writer-exclusive intercept matching the total predicted writer-only answer count of clean N on the same undisturbed training menus, including the probability of the outside option. This preserves the incumbent prior in expectation on training queries. It assumes that prior is desirable and cannot estimate an unseen library's discovery rate. No test distribution, answer-conditioned sampling or price tuning. Use the five arms Direct, N, masked Direct, masked N and corrected masked N. Report all ten pairwise exact contrasts with simultaneous intervals, and paired pointwise intervals for cells with ≥20 families from 8,192 shared family bootstrap draws. Conditional on fixed predictions, upstream adaptation, possible non-nesting and these choices among many retrospective studies. Also report changes in member, masked NP, masked Enveda, writer-only and shared firsts, paid ranks and mean RR. Measure how much augmented positive mass entered each fit, predicted writer-only and outside rates, and margin contributions versus the clean N strongest wrong rival. No new missingness indicator or original-vs-canonical spelling feature.

**Prediction.** I expect masking to lift the writer-exclusive intercept by more than one logit with Enveda held out, at least 4/31 writer-only firsts, and more member firsts lost than gained. My point guess is .781 mixed, writer-only .30 and seven member firsts lost. The lead independently predicts .779, four writer-only firsts and eight member firsts lost. Predict rate correction halves the writer-only gain while restoring at least half the member degradation. These are development comparisons.

**Budget.** Synthetic CPUjob 2G, one CPU, 26s, zero GPU, floor .45 CPU-s and .18 GiB RSS for imports and ragged comparisons, expected 1–4 CPU-s (.0012 CPU-h) and .4 GiB. Real run once under CPUjob 4G, two CPUs, 56s with one BLAS thread. Floor ~3 CPU-s and .8 GiB RSS for one authenticated projection, ~3,100 exact removals, 16 augmented listwise fits and shared draws. Expect 5–17 CPU-s (<.005 CPU-h), 1.15 GiB RSS and .85 GiB anonymous. One aggregate report with fitted coefficients. No per-owner outcomes or scoring-time data saved.

### 2026-12-11 · Before real fits

37867 passed all four [fixture groups](../../tests/test_discovery_source_mask.py), .755 CPU-s and .284 GiB process RSS. The queue's one-second sample of .01 GB missed the peak. Every single omission matched a new construction from raw shortened search including ties, alias deduplication, deep shared nominations, a hidden leader, signed inverse inputs held fixed, recentering of physics, and both outside cues. The weighted objective matched literal group likelihoods and finite differences, and equal weights reproduced the original unaugmented optimizer. Altering held and excluded family outcomes left the relevant fit unchanged. [Trainer](../../scripts/discovery/source_mask.py) b46ea13a, [external judge](../../scripts/discovery/source_mask_grade.py) 21446a8c. Compare five arms and ten paired exact contrasts, with no post-measurement fitting.

### 2026-12-11 · 37868 result

**The augmented model paid eight additional writer-only answers and lost too many member firsts.** Mixed expected RR fell .785819 → .769490, Δ−.016330 [−.024586,−.008948]. The simultaneous interval across all ten registered pairwise mixed comparisons is [−.027069,−.005590]. The contrast to Direct alone was −.011687 [−.019956,−.004127], simultaneous [−.022547,−.000828]. Both comparisons keep every original candidate and grade 52 absent answers at zero. No held ranking used a shortened list.

| Held-library expected RR@25 | Mixed 839 | Members 604 | Masked 235 | Masked NP 94 | Masked Enveda 141 | Writer only 31 | Shared NP 69 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | .781177 | .81223 | .60521 | .50651 | .67101 | .12887 | .57473 |
| Direct + N | .785819 | .81649 | .61204 | .51288 | .67815 | .14657 | .57473 |
| Omission, Direct | .766165 | .79248 | .61706 | .48986 | .70187 | .27808 | .55087 |
| Omission, Direct + N | .769490 | .79473 | .62648 | .50428 | .70795 | .30659 | .56004 |
| Omission, Direct + N with rate correction | .781305 | .81126 | .61154 | .50626 | .68172 | .17955 | .56491 |

| Omission vs clean Direct + N | Mean RR change [paired 95%] | Improved / harmed | First gained / lost | Paid gained / lost |
| --- | --- | ---: | ---: | ---: |
| Members | −.02176 [−.03104,−.01350] | 13 / 57 | 1 / 23 | 0 / 0 |
| Masked | +.01444 [+.00120,+.02984] | 28 / 21 | 3 / 2 | 8 / 0 |
| Writer only | +.16002 [+.09388,+.23611] | 26 / 0 | 3 / 0 | 8 / 0 |
| Shared NP | −.01469 [−.03321,−.00387] | 1 / 15 | 0 / 1 | 0 / 0 |
| Masked Enveda | +.02980 [+.00947,+.05313] | 25 / 3 | 3 / 1 | 8 / 0 |

The nonexclusive masked cases lost 1.567 summed RR while the 31 exclusives gained 4.961. Weighted contributions were +.003166 from writer-only, −.001000 from other masked and −.018496 from members. **Even perfecting all 31 exclusives** with all other outcomes fixed gives .769490 + .15 × (31/235) × (1 − .306591) = **.783210**, still .002609 below the clean fit. That bound prices the observed collateral cost, without asserting that the cost must accompany another implementation. Sixteen of the 23 lost member firsts were in PUB. The overall GNPS change was −.04740 and Enveda-180 +.01179. Enveda-180 was the only one of eight receiving libraries with positive mean movement.

**Source prices.** With Enveda-180 held out, training used 410 owners after excluding 129 relatives. Writer-only positives increased from three to 30.542 effective examples. The writer-only intercept went −3.263 → −1.608 and the shared intercept +1.497 → +.857. The search gap slope went +2.484 → +2.300. The outside intercept went −2.376 → −2.709. Relative to each answer's fixed strongest clean N rival, mean writer-only margin rose −5.044 → −2.947. The +2.096 change breaks into +1.894 from the two source indicators, +.264 from writer rank, −.219 from inverse evidence, +.172 from N, −.020 from search physics and +.006 from search rank and gap. The three upward crossings were all real new firsts. On the 569 retained member answers the indicator change instead cost .388 logits, offset in part by +.100 from inverse evidence. On shared NP the indicators cost .186 and the inherited rank and gap cost .051 while N gave back .112. The sources explain most of this specific margin shift. Hiding a redundant nomination did little for shared NP.

| Writer-only expected counts on factual receiving menus | Observed | Clean N | Omission + N | Corrected |
| --- | ---: | ---: | ---: | ---: |
| All | 31 | 33.47 | 75.62 | 32.12 |
| Members | 0 | 29.21 | 63.30 | 27.60 |
| PUB | 0 | 20.29 | 41.66 | 18.82 |
| Enveda-180 library | 28 | 1.84 | 10.73 | 2.54 |
| NP library | 3 | 7.97 | 15.67 | 7.67 |

The rows overlap. The writer-only Brier score was .04167 → .05550 → .04117. The corresponding forecast of missing answers was 61.20 → 58.06 → 63.02 against 52 observed. Returning the training rate to the clean expectation changed the Enveda-held writer-only intercept from −1.608 to −3.214. It recovered .011815 [.005694,.019475] mixed versus omission, still −.004514 [−.008492,−.000414] versus clean N with simultaneous [−.010110,+.001082]. Six member firsts lost and one gained. Writer-only gained .03298 [.01362,.05555] versus clean N, with 15 improvements, no harms, five additional paid and zero firsts. Achieving a close total incidence still allocated most writer-only mass to owners with no exclusive answer. This diagnostic uses role only after scoring. Using the role or library to make promotion decisions would change the experiment.

**Forecast check and limitations.** Three new writer-only firsts versus four forecast, .30659 RR versus .30 expected. Both point forecasts underestimated the 23 member losses. Rate correction restored 76% of the member RR degradation and retained 21% of the writer-only gain. Search failures generated by removing an agreed candidate can have a different evidence distribution from genuine failures. The fitted numbers suggest testing changes to the source model under omissions that better match plausible gaps in coverage. This single reuse of development labels cannot validate transfer, establish calibration on fresh acquisitions or select a submission. The simultaneous interval covers this registered menu only.

[Report and coefficients](../../data/tmp/discovery_source_mask_20261211/receipt.json) SHA256 `2531a7ad5b4cf99c87419854c742f91fb2b74ec255e5b4c96559544c96980291`, 274,969 bytes. 34,369 eligible slots and 3,049 redundant nominations yielded 3,888 views and 159,378 rows before fold selection. Each owner kept unit training weight. All published Direct and N-only control grades matched within 1e−12. Literal and expected RR agreed for every owner except one tie in the masked Direct control without N. Run `python -m scripts.discovery.source_mask_grade` in the CPU queue on a clean output path. Job 37868 took 2.973 process CPU-s (.000826 CPU-h), .909 GiB peak RSS and .729 GiB scoped anonymous. One pass through the signed inputs and compact score transforms kept the fit near the estimated minimum. No GPU or additional data product.
