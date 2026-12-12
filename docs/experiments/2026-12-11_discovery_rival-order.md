---
date: 2026-12-11
line: discovery
arm: rival-order
status: completed
result: "37842 on 839 held by library. Common-evidence pair ranking lost −.008970 [−.014892,−.003843] vs Direct, masked .60521→.55844. Fixed-slot N alone gained 7 writer-only firsts but lost 29 other masked firsts."
topics: writer, neural-ranker, decision-layer-2q, eval-protocol
code: scripts/discovery/rival_order.py
scratch: data/tmp/discovery_rival_order_20261211
---

## 2026-12-11 · Comparing generated alternatives before assigning fixed slots

### Registration before numerical access

[37810](2026-12-11_discovery_generated-order.md) moved generated identities under fixed positions using [37789](2026-12-11_discovery_origin-density.md) likelihood on original spellings. On 839 held by library, 17 of the 31 exclusive V5 answers could occupy a first slot, one did. [37820](2026-12-11_discovery_canonical-grade.md) found 13 firsts using standalone canonical N, zero from its fitted joint price. [37722](2026-12-11_discovery_free-pricing.md) found only three exclusive positives when training for held Enveda. The prior search for rival ordering also found [choice](2026-12-11_discovery_choice.md), which makes candidate features out of rival sets. Here [pair margins](../ideas/transitive-rivals.md) themselves define the conditional choice. No claims of a fresh panel or deployment eligibility.

**Question.** Is there a transferable ordering among actual generated competitors when the learner borrows strength from common evidence and cannot learn a penalty just for missing a nomination? Use the intact 34,615 canonical keys, unchanged search and V5 shortlist, 37818 signed fixed-canonical log likelihoods only for the new design, and 36301 any-primary-catalogue alias convention. No formula, spelling-change, class, library, winner or exposed-family indicators. Only pair edges of generated rivals on each owner. All modelling features built before receiving the ledger. Query-independent weights learned with no Direct logit as input. Reconstruct historical Direct logits solely to assign positions and reproduce [37810](../../data/tmp/discovery_generated_order_20261211/receipt.json) exactly.

**Primary learner R.** Compare i to j using differences of Direct's transformed inverse features (retrieval, embedding, bit score, agreement). Use search rank, gap, and three physical terms only if both are in search. Use one nomination rank if both were offered by V5. For canonical N (spectrum and analogs), F (spectrum), P (prior), use 0.5 asinh of the log likelihood difference, also 0.5 asinh of the per-token difference divided by .05. A term with missing support contributes exactly zero to that pair. Margins m_ij are linear in these antisymmetric features. Rank by log p_i = −log sum_j exp(−m_ij), including self. If m_ij=u_i−u_j, this recovers ordinary conditional logit. In general, with S=sum_i p_i, S−S²=sum_{i<j}(p_i exp(−m_ij/2)−p_j exp(m_ij/2))². Thus S≤1, with equality for consistent odds. The residual 1−S measures inconsistency, without estimating actual probability of an absent answer.

Fit convex loss −sum log p_truth on informative retained generated choices plus 0.5 times squared coefficient norm. There is exactly one contribution per training owner with a generated answer and at least two generated alternatives including truth. A missing or catalogue answer has no within-generated label. All remain in ranking and grade. Constrain rank effects, inverse terms, search gap and N/F nonnegative in R. Allow signed physics and P. No class-specific slopes, intercept, calibration search or panel-selected threshold. With zero conditional training cases retain Direct's order. New code in scripts/discovery/rival_order*.py. No production writes.

**Fixed comparators.** D unchanged Direct. S exact frozen 37810 using original spellings. N standalone summed canonical native likelihood on the full support with unavailable rows unscored as in 37820. Nslot sorts all supported generated rows by N with unavailable last, Direct's fixed generated positions. Raw uses the same conditional objective on ordinary full 16 Direct transformed features and the standard Direct rank constraints, without outside. RawPlus adds the same six canonical differences. Shared is R without likelihoods. All except standalone N reuse D's entire sequence of catalogue and generated slots including beyond 25, ascending key ties, explicit permutation with inherited logits. Check source assignments, catalogue keys, score multiset, Direct/S historical hashes and point parity and the oracle position ceiling. The oracle assigns a retained generated answer into the best available generated slot in the judge only.

**Grade.** Primary R−D, 839 after three known V5 contact families excluded, hold out each entire library and purge every training sibling of a receiving owner. Secondary ordinary five folds, full 845 under both partitions. Target .85 members + .15 masked canonical expected RR@25, absent stays zero. Contrast R against each of D, S, Nslot, Raw, RawPlus, Shared, N and each of S, Nslot, Raw, RawPlus, Shared against D. Report 8,192 paired merged-family draws conditional on fits. Simultaneous exact bands over these 24 tests per population and pointwise intervals where ≥20 families. Inspect paid ranks, literal firsts, wins and losses including the two generated member answers, V5-only, masked NP and shared NP. Measure within-generated rank conditional on represented generated targets, paid first positions available, mean inconsistency and coefficients per receiving fit. The ordinary and full controls test sensitivity only. No 992, reserve, additional draws, chemistry computations or tuning.

**Forecasts on primary.** Lead Δ+.0031 exact, 3/31 V5-only firsts, .626 masked. My forecast Δ+.0038 exact, 6/31 firsts and .631 masked, 65% positive on masked, 40% positive on shared NP. Risk is losing easy shared answers to disproportionately numerous incompletely measured writer-only decoys. Failure of R against RawPlus with high inconsistency would motivate measuring missing terms directly before further pairwise fitting.

**Budget.** Synthetic fixtures through CPUjob, 1 CPU 2G 26s, .7–4 CPU-s and .35 GiB peak vs ~.5 CPU-s / .18 GiB import minimum. Grade once, CPUjob 2 CPUs 4G 47s with one BLAS thread, estimate 5–17 CPU-s (.0014–.0048 CPU-h) and 1.4 GiB RSS. [37810](2026-12-11_discovery_generated-order.md) needed 2.89 CPU-s / .875 GiB. Floor ~3 CPU-s / .7 GiB for signed releases, unchanged positions and uncertainty. Prepare only upper-triangle distinct pairs, gather the training target rows for the convex solver, score all held edges once per receiving policy. Zero GPU. Persist one aggregate receipt with source hashes and resource usage.

### 2026-12-11 · Synthetic design checks

37836 passed six tests including exact integrable and cyclic outputs, masks, analytic gradient, sibling poisoning, absent training support and a nomination reversal. .412 CPU-s / .192 GiB peak process RSS at the final test. One additional test of abstention and paid order added with the judge, under the same CPUjob declaration (.8–4 CPU-s / .35 GiB vs .5 CPU-s and .18 GiB import floor). In the synthetic reversal the training winners are all nominated exclusively by a different source from the held winners. The common evidence selects the correct winners. Zero common support ties and raw ranking chooses the wrong nomination throughout. This fixture exercises the capability and is no claim about the actual frequency of a reversal.

### 2026-12-11 · 37842 held-library read

**The primary policy lost .008970 exact.** Direct .781177 to R .772207 with 95% paired family interval [−.014892,−.003843] and simultaneous [−.017467,−.000473]. Both point forecasts were optimistic. Masked .55844, two writer-only firsts, ten RR wins and four harms on shared NP. The 839 family-fold gap was smaller. All archived Direct and S orders, scores and matched N scores reproduced.

| Receiving roster | R−D [95%] | Simultaneous 95% | R masked | R NP | Writer-only first |
|---|---:|---:|---:|---:|---:|
| 839 libraries | −.008970 [−.014892,−.003843] | [−.017467,−.000473] | .55844 | .46999 | 2/31 |
| 839 ordinary | −.002085 [−.007354,+.002708] | [−.009668,+.005499] | .61818 | .49096 | 5/31 |
| 845 libraries | −.009230 [−.015247,−.003941] | [−.017849,−.000612] | .54842 | .45765 | 2/32 |
| 845 ordinary | −.001784 [−.006914,+.002990] | [−.009308,+.005740] | .61274 | .47896 | 5/32 |

**839 held by library.** N alone reorders the whole menu, every other intervention has fixed generated positions. Shared is the matched Direct-only comparison with pairwise availability. All methods include every owner, with absent outcomes contributing zero.

| Policy | Exact | Members | Masked | NP | Shared NP | Enveda masked | V5-only | V5-only first | Masked first saved/lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D | .781177 | .81223 | .60521 | .50651 | .57473 | .67101 | .12887 | 0 | 0/0 |
| S | .782611 | .81223 | .61477 | .51273 | .59263 | .68279 | .16901 | 1 | 4/2 |
| N | .408105 | .36929 | .62808 | .53181 | .67266 | .69226 | .57300 | 13 | 38/33 |
| Nslot | .771240 | .81064 | .54795 | .38943 | .50857 | .65363 | .37616 | 7 | 14/29 |
| Raw | .781124 | .81223 | .60485 | .48983 | .58405 | .68153 | .12943 | 0 | 5/3 |
| RawPlus | .780611 | .81140 | .60613 | .49085 | .58970 | .68298 | .15646 | 1 | 6/4 |
| Shared | .780860 | .81223 | .60310 | .46679 | .56651 | .69397 | .22524 | 2 | 6/7 |
| R | .772207 | .80993 | .55844 | .46999 | .59110 | .61740 | .19720 | 2 | 6/20 |
| Oracle positions | .801196 | .81223 | .73867 | .56695 | .62502 | .85315 | .66004 | 17 | 37/0 |

R−S −.010404 [−.016118,−.005542], R−RawPlus −.008405 [−.013153,−.004312], R−Shared −.008654 [−.013974,−.004280], R−Nslot +.000967 [−.004766,+.006728]. R lost .04677 [−.07937,−.01682] on masked, .03652 [−.08617,+.00302] on NP and gained .06833 [−.00569,+.15409] on 31 V5-only. Two member targets are generated. R moved both from first, reducing member RR by .00230. Catalogue placement held exactly. 17,525 generated positions changed across 835 owners, with one Direct tie and no tie splitting across sources. Expected RR matched literal RR on masked and members.

**What went wrong.** Nslot promoted a V5-only structure to first on 44 masked queries. Seven were right. On NP, all eleven first losses were to V5-only proposals, including six on shared targets. Direct's generated positions restrict which owners can benefit from N's separate ability to change the winning source. Across the 218 represented masked generated answers, removing catalogue rivals and measuring generated-only RR gave D .81309, S .82957, Nslot .74877, RawPlus .81123, Shared .80819 and R .77049. This ordering deficit matters before competition with the catalogue.

R rescued nine and lost four paid masked hits. Its 32 RR gains totaled 6.524 and 39 harms totaled 17.515. On Enveda, 14 of 16 first losses were on truths nominated by both search and V5. Only three of the 16 went to a V5-exclusive decoy. Adding N/F/P to Shared cost .07657 [−.11438,−.04269] on this domain and changed NP by +.00320 [−.02912,+.03268]. The 66 informative training contests outside held Enveda gave prior P weights 1.616 sum and .535 token against N .158 and zero, F both zero. The fit receiving NP from 126 contests gave P .189 and −.114, N .065 and 1.026, F .444 and 1.058. This shift is consistent with transferable priority for the wrong evidence on Enveda. The joint comparison alone cannot identify a causal cost of P. Residual mass averaging over all 839 choices was .0836 (R), .1208 (Shared), .0196 (RawPlus), zero within roundoff (Raw). Cycles were substantial but smaller in R than in its stronger Shared control.

37841 passed all seven [fixtures](../../tests/test_discovery_rival_order.py), .668 CPU-s / .268 GiB RSS. [37842 model](../../scripts/discovery/rival_order.py) and [judge](../../scripts/discovery/rival_order_grade.py) considered 255,075 distinct pairs on 19,686 generated rows, 34,452 supported canonical rows across the original 34,615, and wrote one [aggregate](../../data/tmp/discovery_rival_order_20261211/receipt.json), SHA-256 `69a9b0d0f85d679849ac2e470e0e7a1d56f50506e0ea6114b67855ecbdcd6889`, 1,078,377 bytes. 4.59 CPU-s / .879 GiB peak RSS, 3.94 scope CPU-s / .695 GiB peak anonymous, below forecast. All intervals are conditional on these trained folds, held inputs and the adaptively reused development sample. No promotion.
