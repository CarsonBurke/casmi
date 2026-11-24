---
date: 2026-11-22
line: inverse2
arm: inverse5-is-the-inverse-s-np-qtof-minus-own-gain-a-structure
status: completed
result: np qtof - timstof gain is a structure prior: one common shift u_other (no np input) recovers 1.00 [.93,1.08] of np's RR gain (22968); u is an Enveda-180 chemistry-likeness axis (truth AUC np .75, e180 .19); token-free board pricing +.15 RR@25 vs native timstof; per-query routing +.003 [-.005,+.010], dropped
topics: domain-token, shortcut-leakage, inverse, instrument-shift
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### 2026-11-22 · inverse5: is the inverse's np qtof-minus-own gain (+.138) a structure prior or spectrum calibration? (lead, shortcut audit red team) · registered before the read

Two stories fit the token read (`kaggle_20261122/token`, v3_frag's inv_mean on S2o-nbL's shortlist, RR@25: np own .065,
qtof .203). (S) Structure prior: the timstof row, trained only on Enveda-180 spectra, carries "prefer e180-like
structures", whatever the spectrum. (C) Calibration: np timsTOF spectra (median 141 peaks) are read badly under a row
calibrated on e180's (209), so any other token helps (orbitrap +.099, unknown +.078 on np).
- Delta: D(q, c) = inv_mean under qtof minus under timstof, for every query (all 2,749 were scored under both), demeaned
  within the query (only within-query differences move a rank). Under S, D is mostly a candidate effect a(c), the same
  for every query and pool; under C it depends on the query's spectrum.
- Reads (`scripts/inverse2/token_sides.py`, CPU):
  1. Candidate fixed effect: on rows whose ik14 is on two or more queries' lists, the share of demeaned D's variance
     predicted by that candidate's mean D over the other queries (leave-one-query-out R^2), overall and on np rows.
  2. e180-likeness: a structure-only LightGBM probe (Morgan bits) of "has Enveda-180 training spectra" against other
     training structures of v3_frag's split, cross-fitted on four formula folds and applied out of fold. Reported: the
     within-query correlation of demeaned D with it, by pool, and the slope of D on it.
  3. Calibration: per query, the gain (RR qtof minus RR timstof) and the within-query SD of D against the query's
     spectra's peak count, by pool. pub queries span 8 to 200+ peaks under one forced token, which is the natural
     experiment.
  4. The np gain (qtof minus own) by the truth's e180-likeness tercile.
  5. Counterfactual: own plus the structure-only part b * e180-likeness(c), with b fit on the other pools, recovers what
     share of np's +.138.
- Predictions:

  | read | prediction |
  |---|---|
  | 1. LOO candidate-effect R^2, all shared rows | .35 [.15, .60] |
  | 1. same, np rows | .25 [.05, .50] |
  | 2. within-query corr(D, e180-likeness), np / e180 / pub | -.20 / -.20 / -.15, each [-.40, -.05] |
  | 3. corr(per-query gain, peak count), pub | -.05 [-.20, +.10] |
  | 3. same, np | -.05 [-.25, +.15] |
  | 4. np gain, truth e180-likeness low / mid / high tercile | +.20 / +.14 / +.06 |
  | 5. share of +.138 recovered by the structure-only part | .40 [.15, .70] |

- Decision: S if read 1 is at .30 or more, or read 2 is at -.15 or below in all three pools, with the read 4 terciles
  falling. Then the token-free retrain (S1) is the fix, and matched-structure negatives under each domain are the
  follow-up. C if read 1 is under .10, read 2 is above -.05, and peak count tracks the per-query gain at |r| .20 or
  more. Then calibration is the fix: train timstof on more than e180's spectra, or condition on peak statistics.
  Anything between: both, sized by read 5.

#### Revision after its red team (before any run; the first job was stopped in the queue, unrun)

The red team, from the code (`model.py`: score = scale * <z_mol(c), unit spectrum embedding>):
- Read 1 cannot separate S from C as stated. A candidate effect shared across queries is a common component of the
  embedding shift d_q = e_qtof - e_timstof, which acts on every query as the same a(c) = <z_mol(c), u>: a
  query-independent structure preference, whatever its origin. So S is defined operationally as the common part of
  d_q, and C as the spectrum-dependent rest, and both are measured in embedding space.
- Peak count enters capped at 128 (52% of np spectra and 68% of e180's are at the cap), so 141 vs 209 mostly vanishes
  inside the model. Clipped peak count and intensity entropy replace it.
- Read 2 is confounded: under C a better reading lifts truth-like candidates, and np truths may be e180-like. It is
  now read net of Tanimoto to the truth, beside exact membership as an e180 training structure.
- Read 5's cross-pool effect defaulted to 0 on 84% of np rows. It is replaced by the exact counterfactual below.
- Shared candidates are 97% same-formula, so read 1 leaves out every query of the row's own family.
- Gain reads were zero-inflated by unlisted truths: now listed truths only, with log-rank change. Intervals resample
  families. A null truth e180-likeness no longer falls into "high".

Added (`token_shift.py`, CPU: every query spectrum embedded under timstof, qtof, orbitrap and unknown, as
`score_joint` encodes them; `token_counterfactual.py`, GPU about 3 min: np's shortlist rescored under timstof plus a
shift vector, with "full", each spectrum's own shift, required to reproduce qtof within the rescore's noise):

| read | prediction |
|---|---|
| cos(u_np, u_e180) / cos(u_np, u_pub) | .60 [.30, .85] / .55 [.25, .85] |
| share of np's sum ||d_q||^2 explained by u_other (e180 and pub's mean shift) | .30 [.10, .55] |
| statistics map (clipped peaks, entropy, m/z, adduct; fit on e180 and pub) beyond the constant, np spectra | +.05 [.00, .15] |
| cos(u_np, u_e180 reweighted to np's statistics) | .65 [.35, .90] |
| counterfactual share of np's qtof - timstof RR gain: u_other | .45 [.15, .80] |
| same: u_np (np's own common shift, the upper bound of any query-independent fix) | .65 [.35, .90] |
| same: statistics map | .50 [.20, .85] |
| read 2 net of Tanimoto to the truth, np / e180 / pub (standardised slope on e180-likeness) | -.05 / -.05 / -.03, each [-.15, +.03] |

Decision, replacing the one above: the counterfactual decides. S if u_other recovers .5 or more of the gain, or u_np
recovers .7 or more with the statistics map adding under .15 over u_other: the token-free retrain (S1) is the fix. C if
u_np recovers under .3 while the statistics map recovers .5 or more: calibration is the fix. Between: both, in those
proportions.

#### 2026-11-22 · token_shift.py result (CPU, 346 s, 4.3 GB anon; `data/tmp/inverse2_20261121/token_sides/shift.json`)

6,758 query spectra of 2,749 queries, W1's v3_frag under timstof, qtof, orbitrap and unknown.

| read | prediction | result |
|---|---|---|
| cos(u_np, u_e180) / cos(u_np, u_pub) | .60 [.30, .85] / .55 [.25, .85] | .993 / .995 (e180-pub .986): outside, above |
| share of np's sum \|\|d_q\|\|^2 explained by u_other | .30 [.10, .55] | .861 (.879 along its direction, best scale; mean cos(d_q, u_other) .938): outside, above |
| statistics map beyond the constant, np spectra | +.05 [.00, .15] | +.050 (.873 against .822 for the constant, per spectrum) |
| cos(u_np, u_e180 reweighted to np's statistics) | .65 [.35, .90] | .994 (unweighted .993; e180 covers every np cell): outside, above |

Each pool's common vector carries 85-89% of its own per-query shift energy. A domain token moving every spectrum's
embedding along nearly one direction was the outcome I gave least weight. Read through the score, it adds
scale * <z_mol(c), u> to candidate c in every query alike. The spectrum statistics explain a third of the shift's
norm and direction within each pool (R^2 .18-.49), but those parts are small next to the constant. Peak-count
calibration is not where the shift lives in embedding space. Whether the common part is what moves np's ranks is
the counterfactual's question, and the registered decision rests on it (GPU job 22968).

#### 2026-11-22 · token_sides.py result (CPU, 703 s, 2.3 GB anon; `data/tmp/inverse2_20261121/token_sides/read.json`)

1,371,319 rows, 2,749 queries. The e180-likeness probe's out-of-fold AUC is .946 (178,458 e180 structures against
80,000 others).

| read | prediction | result |
|---|---|---|
| 1. candidate effect R^2, all shared rows (other families) | .35 [.15, .60] | .41 (corr .71, ICC .72) |
| 1. same, np rows | .25 [.05, .50] | .16 on np's own (2.5% of its rows); .39 from other pools (16%) |
| 2. within-query corr(Dt, e180-likeness), np / e180 / pub | -.20 / -.20 / -.15 | -.49 / -.80 / -.48 (CI90 width about .07): outside, stronger |
| 2. standardised slope net of membership and Tanimoto to truth, np / e180 / pub | -.05 / -.05 / -.03 | -.59 / -.68 / -.57: outside, stronger |
| 3. Spearman(truth's log-rank change, clipped peaks), pub / np | -.05 / -.05 | -.07 / -.09; np sparse half 1.13 [.95, 1.33] against dense 0.93 [.75, 1.11] |
| 4. np RR gain by truth e180-likeness, low / mid / high | +.20 / +.14 / +.06 | +.14 / +.08 / +.19; log-rank +.89 / +.92 / +1.29: not falling |

Reading:
- Under qtof, within every pool, candidates the probe calls e180-like lose ground relative to their query's other
  candidates. Net of Tanimoto to the truth that is a structure effect, and it is as strong in pub (never timstof) as
  in np. It matches the embedding read: one common shift, so one structure preference.
- Read 4 fails the original rule's "terciles falling" clause. np truths that are themselves e180-like gain the most.
  The preference acts on a candidate relative to its rivals (Dt is demeaned within the query), and a high-e180 truth's
  shortlist is e180-like too. So the truth's own score does not predict who gains, and the read is no test of S.
  Not a contradiction, but not support either.
- Peak calibration shows only at the margin: sparse np queries gain about .2 log-rank more, inside overlapping
  intervals.
- In e180 itself, qtof costs .396 -> .213 RR. There Dt runs against Tanimoto to the truth (-.58): the timstof row's
  e180 preference is right on e180's own queries, which is the shortcut the audit suspected.
Decision waits on the counterfactual, as registered (job 22968).

#### 2026-11-22 · added (lead): the common shift as a candidate axis, registered before the read

A common shift u reorders candidates by their projection a(c) = scale * <z_mol(c), u>, so u is a candidate-side
axis. `token_axis.py` (GPU) rescores the whole roster (every pool, 1.37M rows) under timstof with a constant u added
to every spectrum embedding, minus without it. The score is linear in the embedding, so the difference is a(c),
asserted the same across queries per structure within the rescore's noise. u is each of u_other, u_np, u_e180 and
u_pub, from token_shift's embeddings. AUC of a(c), high = lifted by qtof, pooled and mean within query (families
resampled):

| read (u_other) | prediction |
|---|---|
| e180 training structure (exact member) against other candidates | .20 [.10, .35] pooled; .30 [.15, .45] within query |
| corpus origin (`in_library`) against catalogue (not in library, not generated) | .35 [.20, .50] pooled; .40 [.25, .55] within query |
| truth against decoys, np | .60 [.50, .70] within query |
| truth against decoys, pub | .55 [.47, .63] within query |
| truth against decoys, e180 | .30 [.20, .45] within query |
| reference: timstof score's own truth AUC, np | .85 [.75, .92] within query |
| cosine of a(c) across u_other / u_np / u_e180 / u_pub | each above .95 |

Decision (lead): if |AUC - .5| for e180 membership or origin is at least twice that for np's truth against decoys,
u is the shortcut's axis. The fix to test is then projecting u out of z_mol, or penalising it, before the token-free
retrain. If truth separates as well as membership or origin, u carries real evidence and projection would cost it.

#### 2026-11-22 · counterfactual result (mlq 22968; `token_sides/counterfactual/counterfactual.json`)

Parity holds: none against stored timstof 0.052 max abs, full against stored qtof 0.071 (limit 0.25), RR gaps
.0001 / .0006. np RR@25: none .065, full .202.

| share of np's qtof - timstof RR gain | prediction | result [CI90, families] |
|---|---|---|
| u_other (e180 and pub's mean shift, no np input) | .45 [.15, .80] | 1.00 [.93, 1.08] |
| u_np | .65 [.35, .90] | .96 [.89, 1.04] |
| u_e180 at np's statistics | - | 1.04 [.96, 1.12] |
| statistics map | .50 [.20, .85] | .99 [.92, 1.08] |

**Decision (as registered): S.** One constant vector, estimated without any np spectrum, recovers all of np's gain.
The statistics map recovers it too only because it is almost that constant (token_shift: +.05 beyond it). The gain
does not depend on the spectrum. So the token-free retrain (S1) is the fix, not calibration. My predictions were well
below the result: I gave the common part far too little weight.

#### 2026-11-22 · axis result (mlq 22971; `token_sides/axis/axis.json`)

a(c) = scale * <z_mol(c), u> (scale 55.0; SD 2.9 score units, against about 10 for the score). It is one axis
whichever u: pairwise correlations of the four are .994-.999. AUC, high = lifted by qtof, u_other (the others are
within .01):

| read | prediction | result: pooled / within query [CI90] |
|---|---|---|
| e180 training structure (member) | .20 / .30 | .08 / .14 [.13, .15]; within np .05, pub .05, e180 .18 |
| corpus against catalogue | .35 / .40 | .44 / .54 [.52, .56]; within np .63, pub .63, e180 .39 |
| truth against decoys, np | .60 | .67 / .75 [.73, .78] |
| truth against decoys, pub | .55 | .63 / .69 [.67, .72] |
| truth against decoys, e180 | .30 | .20 / .19 [.18, .20] |
| reference: the timstof score's own truth AUC, np | .85 [.75, .92] | .62 / .74 [.72, .76]: just below |

**Lead's rule: not met.** Membership's |AUC - .5| within query is .36 (np's own .45), against np truth's .25: a ratio
of 1.4 (1.8 within np), under 2. Origin barely separates (.04). So u is a membership axis, "is this an Enveda-180
training structure", and it also carries truth evidence: on np and pub, where truths are never e180 training
structures, it alone ranks the truth at .75 / .69, as well as the whole timstof score does on np (.74). On e180's
own queries, whose truths are training structures, it ranks them at .19. Projecting u out of z_mol would remove np's
gain along with the shortcut, so it is not the fix to test. The finding to carry forward: the qtof gain on np is
largely "demote structures the model trained on". That prior is valid exactly as far as test truths are novel, and
e180's own-pool score under timstof (truth AUC .976) leans on memorised membership.

#### 2026-11-22 · added (casmi-ce): is "not a trained-on structure" a valid prior on the board? Registered before the read

From existing outputs only: the token rescore's own and qtof columns, and 22971's per-row axis. np and pub queries,
split by whether the truth's key is one of v3_frag's training structures (data/splits, high-res, not excluded), as
(a) an e180 training structure, the axis's membership, and (b) any library's. By class, with a family-resampled
qtof - own RR@25 delta per stratum. Correction first: my report to the lead said np and pub truths are "never e180
training structures", which I had not checked. This read checks it.

| read | prediction |
|---|---|
| share of np / pub truths that are e180 training structures | .02 / .03, each [0, .10] |
| share that are any library's training structure, np / pub | .05 / .15 [0, .35] |
| RR delta (qtof - own), truth an e180 training structure | -.15 [-.35, +.02] (few queries: wide) |
| RR delta, truth trained on in another library only | -.02 [-.10, +.06] |
| RR delta, novel truth, np | +.15 [+.10, +.20] |
| truth's within-query axis AUC, e180-trained truths / novel truths | .15 / .75 |

Board pricing then uses the class mix and an estimate of the share of board C1 truths in training (from the dev C1
share as a proxy, unless a better source turns up), with the novel and trained strata's deltas applied.

#### 2026-11-22 · trained-on read result (`scripts/inverse2/token_trained.py`, CPU, 1 s; `token_sides/trained.json`)

Truth strata, by the truth's key against v3_frag's training structures:

| pool / class | e180-trained | other-library trained | novel |
|---|---|---|---|
| np C1 / C2 / C3 | 0 / 0 / 0 | 40 / 0 / 0 | 0 / 113 / 97 |
| pub C1 / C2 / C3 | 0 / 0 / 0 | 107 / 0 / 0 | 29 / 778 / 585 |
| e180 C2 / C3 | 0 / 0 | 0 / 0 | 536 / 464 |

No truth in any pool is an Enveda-180 training structure (predicted .02 / .03 for np / pub). np's 40 C1 truths are
all trained in other libraries (predicted share .05; it is .16 of np).

| qtof - own RR@25 delta [CI90, families] | prediction | result |
|---|---|---|
| truth trained in another library, np C1 (n 40) | -.02 [-.10, +.06] | **+.225 [+.13, +.32]**; truth axis AUC .85 |
| same, pub C1 (n 107) | - | .000 [-.03, +.03] |
| novel, np C2 / C3 | +.15 (np overall) | +.154 [+.11, +.20] / +.081 [+.04, +.12] |
| novel, pub | - | -.012 [-.02, -.01] |
| novel, e180 C2 / C3 | - | -.174 [-.20, -.15] / -.047 [-.06, -.03]; truth axis AUC .18 / .21 |

**Corrections to what I reported above and to the lead:**
- u is not a "trained on this structure" axis. No dev truth is an e180 training structure, yet e180's truths sit at
  .19 on the axis and np's trained-on truths at .85. It is an Enveda-180 chemistry-likeness axis, with exact members
  at its far end (pooled AUC .08). The "member" AUCs above stand; my reading of them overreached.
- So e180's own-pool truth AUC under timstof (.976) does not rest on memorised membership; e180 truths are held. It
  rests on a chemistry prior that matches e180's own queries: qtof costs e180 C2 -.17. That still bears on every e180
  dev number: they include a prior worth about .17 RR on e180 C2. On np (the board-like pool) the same prior costs
  .08-.23 by class. e180 dev gains do not carry to the board where they come through that prior.
- casmi-ce's C1 worry, at least on dev, runs the other way: trained-on np truths gain the most from dropping the
  timstof prior. They are not Enveda-180-like. A board C1 truth is only demoted if it is Enveda-180 chemistry.
  Dev np C1 has 0 of 40 such truths (one-sided 95% bound .07).
- pub shows nothing about the token: its own token is mostly its own non-timstof domain, so own and qtof nearly
  coincide (deltas within .015).

**Board pricing of the token-free retrain, before it runs.** Assumptions: it behaves like qtof against the native
timstof token, the board resembles np by class, and board C1 truths are e180-like at np's rate (0, at most about .07).
- Class mix C1 .22 / C2 .55 / C3 .19 (the fusion objective's): .22 x .225 + .55 x .154 + .19 x .081 = **+.15 RR@25**
  over native timstof.
- casmi-ce's C1 .16, the rest in proportion (C2 .62, C3 .22): also **+.15**.
- Ranges: about +.10 to +.20 from the class intervals. If a share s of board C1 truths were e180-like and lost as
  e180 C2 does (-.17 against +.225), C1's term falls by .4 s x .22: under .01 for s < .1.
- Against the inverse as served (already tokened as qtof), this mechanism adds about 0. The retrain's value is
  removing the token's prior from training rather than overriding it at serve time, and whatever it does to the
  scores beyond the token. S1 and S2-full measure that.

#### 2026-11-22 · added (casmi-ce): per-query token routing, priced before the read

Serve native timstof for queries detected as e180-like and qtof for the rest. There is no stored per-query
spectrum-only detector. `token_route.py` (CPU) builds one from token_shift's embeddings: per query, the mean of its
spectra's unit timstof embeddings plus clipped peaks, entropy and precursor m/z. A ridge logistic regression labels
e180 against np, both timsTOF, cross-fitted over family folds. The board is a .14 / .86 mixture of e180 and np
queries (casmi-ce's .14 [.08, .23]). Routing a query gains its own measured own - qtof RR@25 delta. The threshold
is chosen on the other folds; the best threshold in hindsight is reported beside it.

| read | prediction |
|---|---|
| detector AUC, e180 against np | .90 [.80, .97] |
| ceiling (perfect detector) at .14 | +.016 |
| expected board gain at the cross-fitted threshold, .14 | +.008 [+.003, +.014] |
| same at .08 / .23 | +.003 / +.015 |

Decision (casmi-ce): +.01 or more at .14 goes to kaggle as a next-version serve_domain change; otherwise recorded
and dropped.

#### 2026-11-22 · token routing result (`scripts/inverse2/token_route.py`, CPU, 5 s; `token_sides/route.json`)

1,000 e180 and 250 np queries. Mean own - qtof RR@25: e180 +.115, np -.137.

| read | prediction | result |
|---|---|---|
| detector AUC, e180 against np (cross-fitted, families) | .90 [.80, .97] | .963 |
| ceiling, perfect detector, at .14 | +.016 | +.016 |
| board gain at the cross-fitted threshold, .14 | +.008 [+.003, +.014] | **+.003 [-.005, +.010]** (hindsight threshold +.007) |
| same at .08 / .23 | +.003 / +.015 | -.000 / +.008 [-.002, +.016] |

The cost is asymmetric. An np query routed to timstof loses .137 at weight .86, against .115 gained at weight .14 for
an e180 query. So the best threshold routes only about 60% of e180 queries, to keep np's misroutes at 2%. The dev
AUC is also optimistic for the board: it separates a library (e180 standards against np extracts, with their
acquisition differences), while the board's e180-like queries are np extracts of e180-like chemistry. **Decision:
under +.01 at .14, so recorded and dropped; not handed to kaggle.** Even at the board share's upper end (.23) it
stays under +.01.
