---
date: 2026-11-26
line: codex-4eng-regime
arm: c3-absence-routing
status: completed
result: "Physics OOF reaches 51/188 strict absences at 20/50% vs Stage-2 margin 104/249 and Stage 3 V2 no-RAG ABSENT 172/274. Post-read intercept removal recovers 132/261."
topics: c3-absent-truth, eval-protocol, writer, shortcut-leakage, forward-model
code: scripts/four_engine_regime/route.py
scratch: data/tmp/codex_4eng_regime_20261126/route
---

## 2026-11-26 · Physics agreement for absence routing

The [wider C3 replay](2026-11-26_codex-c3-rerank_widened-w1.md)
has exact deployed verifier actions for its old route.
The [writer coverage audit](2026-11-26_writer-analog_w1-c3-rescue.md)
measures 399 hits in 531 full-parent absences with 512 blind
top-1 formula draws. That tape covers every absence,
all 111 K128 prunes and 250 present controls. It lacks
draws for the remaining parent-present queries.

Fit a ridge logistic readout in the five archived family
folds. The training label is no canonical truth key in
the full 1,371,319-row parent. Omit copy-excluded queries
from fit and outcomes. Score all 2,750 request identities
to preserve the historical budget and report the 2,736
guarded queries and their 1,713 donor-identity-disjoint
projection. Fit only per-engine normalized top-score
margins, TreeCross and v7 entropies, the proportion of
winner-disagreeing pairs across either four or three
neural scorers, and the Forward-v3.1 leader's weighted
unexplained mass and raw product TIC outside the signed
two-cut lattice. Raw TIC is a geometric feature. The
weighted value is one minus the native emission model's
mean peak-weighted explained posterior. The physics model
uses v7 with library inputs ablated. Quarantine writer
fit-eligible keys and TreeCross positive-role copy
matches. Mean-impute unavailable numeric scores within
each training fold and supply no missingness indicator.
Report a three-engine sensitivity without the writer.
No truth rows enter the covariates. Keep ridge .10.

Rank all requests by OOF absence probability, tie by
ascending qid. Compare the negative Stage-2 top distinct
key gap and the archived v7 ABSENT probability on the
same inclusive top 550 and 1,375 requests. Report exact
precision, recall, AUROC and average precision for
full-parent absence, and the selected 512-draw and
top-48 hits. A scorer cannot turn a K128 prune into a
parent absence. Use both unguarded reach counts and the
reach after the same measured-CE/instrument writer guard.

For the equal-512 projection, issue at most one novel
key at the intact slot-5 boundary, using the highest
finite analog writer score in the sealed top-48 candidate
archive. Require that it exceeds the best eligible writer
DB score and that the acquisition guard admits it.
Apply the same policy to every allocation. Evaluate
expected-tie RR on the full parent. Unarchived
parent-present requests stay at the parent RR in the
archive-supported projection. The lower bound applies
one false slot-5 insertion to each such guard-admitted
query. For the paired contrast keep shared routes and
unavailable actions coupled. Audit exact legacy K16
actions on their intersection with each new allocation.
This secondary overlap comparison isolates available
actions under the historical 80+512 draw recipe and does
not impute a verifier output outside the old route.

Predict higher parent-absence precision at 20% than a
Stage-2 ambiguity margin, but similar reachable-truth
capture to the v7 absence posterior. Physics confidence
may avoid loud wrong structure priors. It can also
disagree simply because the four learners see different
measurement evidence. Predict +.005–.015 archive-supported
strict MRR versus Stage-2 routing at 20%, and a smaller
increment at 50%. Require positive strict and disjoint
paired lower bounds to support replacing the route.

The work minimum is one pass over each sealed score
array, one 2,750-query family split, one product-peak
projection for the blind leaders and one exact parent
geometry pass. Expect .04 CPU-h, 2.8 GiB peak anonymous,
4 GiB inclusive, and zero GPU. Use cpujob at 6 GiB,
two CPUs and 240 wall-s. Correctness needs fixtures for
fold isolation, stable budgets, and unavailable-action
bounds.

### 2026-11-26 · Historical missing-probability binding

Read 27373 stopped before fitting. The frozen ABSENT
tape has a single null probability on strict W1 qid 910.
Keep that query in all denominators and put it after
finite scores for this baseline. This reproduces the
historical finite-only selection at both budgets. The
fit, score policy and compute budget are unchanged.

The blind reach archive uses rank zero for a miss. Map
it to null before counting reached keys, preserving the
399/531 registered hit count and every source qid.
Read 27376 had verified the full parent and native
scores before stopping at this check. No readouts
were published. Keep the same compute reservation.

### 2026-11-26 · Fold-offset diagnostic prediction

The primary strict pooled ROC AUC is .4254 for physics
against .6386 for Stage-2 margin. The 20% and 50%
physics routes reach 51 and 188 parent-absent truths
against 104 and 249. Five separately fitted intercepts
may invert the cross-fold order because a split with
concentrated held absences has fewer such cases during
training. Hold the primary result fixed. Re-rank the
same OOF probabilities after subtracting either the
fold training-prevalence log odds or the fitted
intercept. Report all within-fold AUCs and repeat the
zero-retune reach and exact matched fixed-slot
projections against unchanged baselines. Predict a
small AUC recovery without closing the Stage-2 gap.
This diagnostic reads one 2750-row tape and one signed
parent geometry pass. Expect 25 CPU-s, 1.5 GiB anon,
4 GiB inclusive and zero GPU, with the existing 6 GiB
cap, two CPUs and 90 wall-s.

### 2026-11-26 · Frozen routing read

Job 27378 verified all 1,371,319 incumbent rows,
351,632 physical K128 rows, 2,750 native requests,
2,736 strict outcomes and 1,713 disjoint outcomes.
All five folds keep each family and metric key intact.
The all-W1 audit masks TreeCross on 70 queries and
reproduces the 12 previously quarantined disjoint
queries. Writer fit eligibility masks 1,634 queries.
Four-way agreement is available on 1,080, three-way
on 2,661, and raw product TIC on 2,746. The three-head
arm checks whether sparse audited writer support
accounts for the result.

| Scope and policy | 20% precision / recall | 20% reached at 512 | 50% precision / recall | 50% reached at 512 |
|---|---:|---:|---:|---:|
| Strict Stage-2 margin | .2883 / .2976 | 104 | .2630 / .6761 | 249 |
| Strict v7 ABSENT | .3898 / .4030 | 172 | .2604 / .6723 | 274 |
| Strict physics | .1150 / .1186 | 51 | .1689 / .4350 | 188 |
| Strict physics, no writer | .0858 / .0885 | 33 | .1565 / .4030 | 168 |
| Disjoint Stage-2 margin | .3977 / .3098 | 89 | .3526 / .6811 | 209 |
| Disjoint v7 ABSENT | .4896 / .4282 | 153 | .3467 / .6879 | 235 |
| Disjoint physics | .1725 / .1116 | 39 | .2345 / .4305 | 152 |
| Disjoint physics, no writer | .1362 / .0866 | 26 | .2197 / .4009 | 136 |

Raw parent-absence capture on strict is 63/231
in the physics arm versus 158/359 with Stage-2
margin and 214/357 with v7 ABSENT. Only 439
of the 531 parent absences are disjoint. Applying
the same acquisition guard leaves 47/171, 95/227
and 163/257 strict reached keys respectively.
The unsigned budget approximations do not reproduce
these exact arm definitions. Strict pooled ROC AUC
is .4254 physics, .4272 no writer, .6386 Stage-2
margin and .6536 v7 ABSENT. Their average precision
is .1618, .1570, .2692 and .3829 respectively.

| Route on matched 512 tape | 20% strict | 50% strict | 20% disjoint | 50% disjoint |
|---|---:|---:|---:|---:|
| No issue, fixed parent | .65619 | .65619 | .61066 | .61066 |
| Stage-2 margin | .65918 | .66386 | .61440 | .62082 |
| v7 ABSENT | .66262 | .66627 | .61977 | .62421 |
| Physics | .65860 | .66291 | .61346 | .61942 |
| Physics, no writer | .65728 | .66247 | .61195 | .61895 |

The fixed writer issue blocks most potential rescue,
so allocation differences have a smaller net RR
effect than the raw reach counts. Physics vs Stage 2
on strict is −.000585 [−.00178,+.00059] at 20%
and −.000950 [−.00247,+.00080] at 50%, with
family-paired sampling intervals conditional on
the fitted and archived policies. Bounds for the
unavailable present-control actions are
[−.000620,−.000375] and [−.000972,−.000712].
On disjoint the paired effects are −.000934
and −.001401, with unavailable-action bounds
[−.000968,−.000792] and [−.001424,−.001249].
These bounds condition on a fixed novel slot-5
insertion so shared routes cancel exactly. The C3
tape is outcome-selected for evaluation availability.
It does not provide a whole-policy live verifier read.

The old-route K16 overlap reproduces strict
.69240/.71165 and disjoint .66206/.68614 for v7
ABSENT. Physics on the intersection only gives
.66137/.68098 strict and .61631/.64314 disjoint.
An omitted legacy action is a reversion to parent.
These figures do not extrapolate unavailable new
verifier actions or claim equal 80+512 costs.

CPU 27378 used 22.47 CPU-s, 1.34 GiB anonymous
peak and 5.70 GiB inclusive, including file cache.
The old score tapes and geometry mmap account
for the higher file cache. Job 27375 passed four
targeted tests. No GPU ran.

[Signed report](../../data/tmp/codex_4eng_regime_20261126/route/report.json)
· [OOF routes](../../data/tmp/codex_4eng_regime_20261126/route/routes.parquet)

### 2026-11-26 · Fold-offset diagnosis

Two folds contain 510 of 531 absences. They have
strict held prevalences .262/.275 and training
prevalences .158/.151. The other folds hold 5–9
absences each, with training prevalences .212–.214.
Pairwise order within a fold survives either logit
shift. Primary physics AUC by fold is
.449/.562/.484/.577/.424. Stage-2 margin scores
.575/.633/.760/.687/.743, with the tail folds'
low positive counts limiting precision. Pooling raw
out-of-fold probabilities ranks more affected
positive-heavy folds below negative-heavy folds.

Removing fitted intercepts raises strict pooled
AUC from .4254 to .5823. Removing the training
prevalence log odds raises it to .5809. Both
recover more than predicted. Disjoint AUC rises
from .4478 to .5703/.5691. This explains part of
the pooled failure alongside weaker discrimination
within the folds. These are post-read diagnostics.

| Intercept removed | 20% precision / recall | 20% reached | 50% precision / recall | 50% reached |
|---|---:|---:|---:|---:|
| Strict | .2920 / .3013 | 132 | .2330 / .6008 | 261 |
| Disjoint | .3411 / .2984 | 107 | .2891 / .6150 | 219 |

Centered physics reverses the fixed-slot loss vs
Stage-2 margin, with 28/12 more strict 512-draw
reaches and 31/19 more guard-admitted reaches.
Its strict matched slot-5 MRR is .66145/.66547
at the two budgets, with paired unavailable-action
bounds [+.00223,+.00251]/[+.00159,+.00188] vs
Stage 2. Disjoint MRR is .61743/.62292, bounded
[+.00301,+.00319]/[+.00206,+.00228] vs Stage 2.
Removing training prior instead gives 134/260
strict reached truths and near-identical gains.
Both centered alternatives trail the frozen v7
ABSENT route on 512-draw capture and matched
MRR at both budgets. Off-route actions still
lack full production verifier coverage.

The raw probability arm misses its advance gate.
A later transfer test of physics-based routing should
bind a shared across-fold calibration before reading
outcomes. The current 512-tape comparison supports
retaining v7 ABSENT. CPU 27380 used 2.87 CPU-s,
1.21 GiB anonymous peak and 2.05 GiB inclusive.
[Signed fold-offset diagnostic](../../data/tmp/codex_4eng_regime_20261126/route/fold-offset.json).

### 2026-11-27 · ABSENT checkpoint provenance correction

The figures labeled v7 ABSENT above belong to the
Stage 3 V2 no-RAG ABSENT head on its Omni V2 backbone.
The route reader takes `legacy_absence` directly from
the signed `gate_rows` loaded by `parent_scope`.
That file's producer checks both V2 checkpoints.
Active-v5 and active-v6 package the same V2 router.
This changes the head attribution, with no changes to
the measured reach, ranking, or fixed-slot replay.
[Gate producer](../../scripts/editsearch/c3_w1_gate_replay.py) ·
[Archived gate receipt](../../data/tmp/c3_w1_absent_replay_20261125/gate/gate.json) ·
[Live bundle builder](../../scripts/kaggle/c3_stage_bundle.py).
