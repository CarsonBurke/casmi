---
date: 2026-11-21
line: librival
arm: acquisition-matched-reference-lr-matched-ranker
status: completed
result: continuous reference LR in S2o-nbL (bench v3 dev, 2,750 queries): LR - LIB np C2 -.0121 [-.0370,+.0078], pub C2 -.0043 [-.0100,+.0017], e180 C2 +.0023; C1 gate passes; losses where best rival is a library key; keep matched LIB
topics: library-matching, ranker-gbdt, neural-ranker
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28304 at b2b89c7b
---
### 2026-11-21 · librival: acquisition-matched reference LR · matched ranker results

Bench v3 dev, 2,750 queries, the archived 1,371,319-row W1 stage-2 shortlist. Each arm fit the same
679,638 eligible shortlist rows before rank sampling, with 1,234 labelled fit queries. The five
truth-formula folds, CLEAN_SERIES held-negative filter and confirmation embargo were shared.
LIB is the S2o-nbL refit, masked removes LIB and LR replaces LIB. New learner and fit eligibility
are HELD_EXCLUDE. The shared W1 retrieval and archived spectral features remain exposed. Report
expected tie RR@25 by canonical metric key, with 2,000 paired query bootstrap draws.

| Pool/class | n | LIB +2q | Masked +2q | LR +2q | LR − LIB [95%] | LR − masked |
|---|---:|---:|---:|---:|---:|---:|
| np C1 | 40 | .9550 | .9583 | .9563 | +.0012 [.0000, +.0037] | −.0021 |
| pub C1 | 136 | .7577 | .7636 | .7691 | +.0114 [−.0059, +.0302] | +.0055 |
| np C2 | 113 | .9111 | .9125 | .8989 | −.0121 [−.0370, +.0078] | −.0136 |
| pub C2 | 779 | .7758 | .7702 | .7715 | −.0043 [−.0100, +.0017] | +.0012 |
| e180 C2 | 536 | .8861 | .8858 | .8884 | +.0023 [−.0024, +.0072] | +.0026 |
| np C3 | 97 | .5969 | .5856 | .5829 | −.0140 [−.0375, +.0053] | −.0026 |
| pub C3 | 585 | .4201 | .4194 | .4220 | +.0018 [−.0064, +.0099] | +.0026 |
| e180 C3 | 464 | .1947 | .1942 | .1919 | −.0028 [−.0077, +.0015] | −.0023 |

**C1 and scope.** Passes the registered fused C1 gate. NP's 32 supported truths already score 1 on
all three arms. Public's 92 supported C1 truths gain +.0226 [−.0006, +.0480], and the 44 unsupported
truths lose .0118 [−.0374, +.0037]. Raw LR − LIB is −.0271 [−.0648, −.0001] on NP C1 and +.0275
[+.0091, +.0492] on pub C1. The NP C1 preservation depends on the registered served fusion. Known-only
fused C1 shifts are .0000 and +.0078 on NP and pub. Known-only C2 shifts are −.0121, −.0045 and +.0018
on NP, pub and e180. No C3 truth is in the known-only rows. Raw C2 shifts are +.0042, −.0082 and −.0005
on NP, pub and e180. In particular the NP C2 point estimate changes sign with +2q.

**Obscurity.** On pub C2, the absolute literature bins ≤5 are close to zero. Zero/missing (143)
gets −.0028 [−.0199, +.0132], and 1–5 (177) gets −.0004 [−.0093, +.0084]. The 451 queries above five
lose .0064 [−.0151, +.0013]. Eight truths have no shortlist row. The three literature thirds gain
−.0017, −.0005 and −.0108, in ascending literature count. The lower-third point estimate exceeds
the upper-third estimate as predicted. Neither low-annotation point estimate is a measured lift.
Pub C3 nearest-library coverage-bin deltas from lowest to highest are +.0002, +.0021, −.0097,
+.0069 and +.0040, with intervals spanning zero. In the lowest band, nn_lib < .5, only 22/64 truths
are shortlisted and LR adds +.0002 [−.0074, +.0066]. Over the 435/585 pub C3 query truths reached by
the shortlist, LR adds +.0025 [−.0081, +.0132]. The board-matched NP panel was unavailable in this read.

**Failure mechanism.** LR loses .0205 [−.0401, −.0020] on the 190 public C2 queries whose incumbent best
non-truth is a library key, against +.0009 [−.0039, +.0061] on the other 589. Masked loses .0137 in
that same fixed-rival cell. Among 105 LR-supported fixed pub C2 library rivals, 60 have BF > 1 and
5 have BF > 10 (4.8%, a small miss of the >5% prediction). On NP C2 the corresponding counts are
17/19 above 1 and 10/19 above 10. NP C1 truths exceed 10 at a similar rate among those supported (18/32).
These are selected candidate-level values, while the 2.26% held-formula tail was a weighted single-pair
rate. The direct comparison that matters is that the measured NP winners and correct C1 references
both regularly receive large positive scores under this reader. The selected NP rival tail is poorly separated from NP C1 truths. The sampled isomer
alternative is an actionable explanation, alongside acquisition transport and candidate aggregation.
Whole-ranker adjustments and late c2 also affect RR, so the five-fold read cannot isolate their effects.

**Decision.** Keep matched LIB as the ranking reference. The continuous channel preserves fused C1,
but loses the NP/public C2 gains it was built for and does not establish an obscurity benefit. The
specific next contrast is to learn the denominator on measured isomers mined by a reference-blind
serving shortlist, with positive and negative acquisition support matched after selection. Retain
the current LR as the control and compare calibration on fixed incumbent hard rivals before another full
ranker fit. A score conditioned on shortlist competitiveness needs that same conditioning under both
hypotheses and should avoid treating the ranker's reference features as independent observations.

| Arm | CPU-s | Peak anon GiB | Peak process RSS GiB |
|---|---:|---:|---:|
| LIB | 983.09 | 3.635 | 3.863 |
| Masked | 1,009.56 | 3.433 | 3.666 |
| LR | 1,034.17 | 3.536 | 3.800 |
| Final paired reader including fixed rivals | 8.01 | .779 | 1.013 |

CPU only, separate agents.slice scopes. Fixture checks cover matched sampling, holdout disjointness,
spectral kernels, fit eligibility and key-level RR ties/misses. The actual fit receipts matched
training rows, formula folds and shared settings. [Paired result](data/tmp/librival_20261121/continuous/paired.json).
[Per-query scores](data/tmp/librival_20261121/continuous/paired_queries.parquet).
[Paired reader](scripts/librival/paired.py) and [fit recipe](scripts/librival/refit.py).

**Eligibility audit, registered before count.** Omni-full's upstream guard matches both packed metric keys
and standard InChIKey-14. Check whether that union would change any of the 679,638 eligible rows used
in the matched librival fits, and distinguish positive-containing training lists from unlabelled lists.
Expect fewer than 20 additional exclusions, all negatives, because both use the same canonical store
and librival already applies CLEAN_SERIES and the confirmation formula embargo. Read projected shortlist
metadata and guard masks only. About 5 CPU-s and .6 GiB peak anonymous, zero GPU.

**Eligibility audit result.** Adding standard ik14 to the held-key lookup excludes zero additional rows
from the 679,638 eligible librival fit rows. This includes zero rows in positive-containing lists and
zero additional positives. The completed fits already satisfy the union on this roster. Omni-full's
upstream fix remains relevant to its former query-only eligibility. Audit cost 2.50 CPU-s, .436 GiB
peak anonymous and .628 GiB process RSS. [Count and usage](data/tmp/librival_20261121/continuous/eligibility_audit.json).

**External guarded incumbent comparison, registered before read.** Omni-full 95d7a99 published its
own held-negative S2o-nbL under the same formula folds and shortlist. Compare frozen librival LR
and matched LIB against the new external score, carrying forward the archived paired query scopes.
Keep the original matched contrast as the channel ablation, since omni-full's fit mask differs.
Predict fused LR minus external guarded S2o-nbL within ±.015 on public/e180 C2 and between −.025
and +.010 on NP C2. Report C1 separately and preserve all/known and raw/fused scopes. One aligned
RR read of four vectors and paired intervals. Expect <15 CPU-s, .9 GiB peak anonymous, zero GPU.

**External guarded incumbent comparison, results.** Same complete shortlist and expected key RR@25,
late +2q, bench v3 dev. LR minus omni-full's guarded S2o-nbL is NP C2 +.0011 [−.0153, +.0177], pub C2
−.0044 [−.0114, +.0029], and e180 C2 +.0019 [−.0044, +.0082], within the registered ranges. C1 deltas
are NP −.0021 [−.0063, .0000] and pub +.0066 [−.0125, +.0253]. The strict nonnegative C1 point rule
would fail NP under this external fit. Known-only fused C2 deltas are +.0012, −.0049 and +.0047 on
NP, pub and e180. The NP C2 sign changes compared with librival's matched contrast because the matched
LIB control is +.0133 [−.0059, +.0339] over the external guarded score. Its NP C3 difference is
+.0227 [+.0020, +.0466]. The external comparison mixes different guard masks and fitting populations,
so keep the matched contrast to judge the channel. No ranking decision changes. 6.12 CPU-s,
.761 GiB peak anonymous, 1.070 GiB RSS and zero GPU. [External paired results](data/tmp/librival_20261121/continuous/external_guarded.json).

