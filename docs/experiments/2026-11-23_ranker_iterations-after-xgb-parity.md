---
date: 2026-11-23
line: ranker
arm: iterations-after-xgb-parity
status: completed
result: no change kept: tempering a.5 -.0022, a0 -.0070 (CPU; XGBoost +.0006, +.0024), anagate -.0087 (CPU), kndcg -.0177 and kmrr -.0116 with a control at -.0047, class posterior pc3 -.0035 (OOF AUC np .65, pub .64), cross-learner bag -.0010; 96% of the listed gap is within formula and 59% of it has the spectral evidence preferring the rival; the class oracle is worth +.050 raw but the class is not identifiable from the list
topics: ranker-gbdt, training-recipe, eval-protocol
---

## 2026-11-23: iterations-after-xgb-parity (ranker) · pre-registration

**Question (lead, after x:2026-11-23_ranker_x-m1-mk).** Now that a fit takes 81 s on the GPU, which untried changes
in the records have the highest expected value? What limits boardw now: features, candidates or the learner?

### Where boardw's gap sits (diag/bottleneck/gap.py, gap.json, cut.py)

x-m1:mk@300 +2q reads boardw .763, so the gap to 1 is .237. Each boardw cell's obscurity-weighted gap splits into
two parts. A truth that is not scored (no listed spelling) costs RR 1. A listed truth costs 1 - RR.

| cell (boardw weight) | RR | unlisted | listed gap | of it rank 2-5 | listed top-1 |
|---|---|---|---|---|---|
| np/C1 (.115) | .975 | 0 | .025 | .025 | .95 |
| pub/C1 (.115) | .765 | 0 | .235 | .125 | .68 |
| np/C2 (.286) | .959 | 0 | .041 | .017 | .94 |
| pub/C2 (.286) | .706 | .011 | .282 | .111 | .64 |
| np/C3 (.099) | .558 | .021 | .421 | .215 | .43 |
| pub/C3 (.099) | .322 | .464 | .213 | .105 | .46 |

Weighted into boardw:
- Unlisted truths cost .051, or 22% of the gap. Nearly all of that is pub/C3: 150 of its 585 queries, which carry
  .464 of the cell's obscurity weight.
  - 64 of those 150 truths are in the bench but outside the stage-1 shortlist that the ranker scores.
  - 86 were never generated or retrieved.
- Listed truths ranked below 1 cost .185, or 78% of the gap.
  - pub/C2 alone is .081 of it.
  - Ranks 2-5 cost .086 and rank 6 or lower .100.
- e-m1:mk@300 has the same split: .051 unlisted and .179 listed.

### The bottleneck call: the training signal per list, read through the features, not the learner

- **The learner is ruled out.** None of these beat e-m1, all within about one seed SD or worse:
  - the capacity grid, including linear;
  - lambda_l2;
  - the set ranker, with and without augmentation;
  - XGBoost (parity at -.0058);
  - seed bags: a 4-seed bag gives +.0032 and +.0019 against a single seed's +.0037 (read_bag4.json).
- **Spectral evidence is ruled out as a column-adding lever.** S1-P and S1-A through stage 2 are redundant with the
  spectral evidence stage 2 already has: boardw -.006 at @300. The single-column feature arms are mostly null.
- **The ranker is data-limited.**
  - Evidence-only np MRR is .742 out of fold against .982 in sample.
  - Dev np MRR still rises from 12.5% to 100% of the lists, at +.02-.04 per doubling.
  - The weights that train it are concentrated. e-m1's Kish ESS is 352 of 1,927 trained queries (18%). By cell
    (diag/bottleneck/ess.py):

| cell | ESS | trained queries |
|---|---|---|
| np/C2 | 16 | 73 |
| np/C3 | 19 | 73 |
| pub/C2 | 120 | 651 |
| pub/C3 | 107 | 369 |

    The obscurity importance factor does this. The C1 cells' factor is flat.
- **Candidates are 22% of the gap, and the ranker cannot reach them in an 81-s iteration.** The 64 pub/C3 truths
  cut by the shortlist would need the stage-2 feature tables rebuilt over a deeper shortlist. At pub/C3's listed RR
  (.60) that is worth roughly +.005 boardw at most. The other 86 are generation's.

So ranking within the list binds, and within ranking it is the amount of effective training signal. The levers that
fit that call are:
- the weighting (effective lists);
- the label's agreement with the scorer (the gradient each list gives);
- one encoding of existing evidence the trees provably miss (anagate).

### The iterations (all against x-m1:mk@300; +2q best-of, family bootstrap, boardw and per population)

The noise bar is 2σ = .0071 boardw: the CPU learner's single-seed σ, .0035 (x:2026-11-23_ranker_x-m1-mk, read 2).
XGBoost repeats bit for bit, so an x-* arm's delta carries only the bootstrap and the seed-like draw of the recipe.

1. **Weighting: tempered importance (`x-m1-a.5:mk`, `x-m1-a0:mk`).** query_weights' importance factor is raised to
   alpha, and each class keeps its class_mix total.

   | | e-m1 | alpha .5 | alpha 0 |
   |---|---|---|---|
   | Kish ESS | 352 | 858 | 820 |
   | pub/C2 ESS | 120 | 368 | 651 |
   | np/C2 ESS | 16 | 49 | 73 |

   The reads keep the obscurity weights, so tempering trades emphasis on obscure truths for 2.4x the effective
   lists.
   - Prediction for a.5: boardw +.004, 80% interval [-.008, +.014]; P(Δ > +.0071) = .3. The gain is in pub/C2 (+.006)
     and pub/C3 (+.003). C1 does not move (±.005), since its factor is flat. The obscure pub/C2 bin is the risk.
   - Prediction for a0: boardw -.001 [-.014, +.010]. P(a.5 ≥ a0) = .65.
2. **Label: key-level objectives (`e-m1-kmrr:mk`, control `e-m1-kndcg:mk`).** LightGBM's lambdarank labels every true
   drawing positive. Its gradient therefore promotes a truth's second spelling and counts a rival's two drawings as
   two items. The scorer counts each metric key once, at its best drawing. kndcg fixes only the key handling (the
   same NDCG@25 deltas). kmrr then uses the scorer's own |ΔRR@25|, which weights rank 2 to 1 (.086 of the gap) over
   deep misses. These are custom LightGBM objectives with no XGBoost twin, so they run on the CPU:
   - five folds on four threads, 300 rounds;
   - read against e-m1:mk@300 (paired, same learner), and also shown against x-m1:mk@300.

   Predictions against e-m1:mk@300:
   - kndcg: boardw +.001 [-.006, +.008].
   - kmrr: +.003 [-.007, +.012], with the rank 2-5 gap share down. P(kmrr > kndcg) = .6.
   - Neither clears 2σ: P = .2 for kmrr.
   - Wall: 900-1,500 s each (e-m1:mk took 982 s for 600 rounds on five threads; this is 300 rounds on four, plus the
     objective under the GIL).
3. **Features: membership-gated analogs (`x-m1-anagate:mk`).** Pre-registered on 2026-11-21
   (x:2026-11-21_ranker_analog-features-gated-by-membership-pre-registration) and never fitted. Each anb_* feature is
   split by the candidate's own NP-database membership. kaggle's stratified ablation shows that analogs help
   non-member truths and hurt member truths, an interaction the trees do not find from the flags.
   - Prediction: boardw +.001 [-.006, +.008]; pub/C1 +.010 [-.02, +.04] (pub/C1's gap is .235, and its losers are
     library-member truths beaten by analogue-similar generated rivals). P(Δ > +.0071) = .1.

**Guard.** Every x-* arm is guarded against `x-inc@600` (GUARD_REFS["xgb"], fitted here first, 193 s planned), and
every e-* arm against `e-inc@600`. e180 is shown under the guard's logged reason.

**Confirmation.** Any x-* arm with a positive Δboardw under .01 gets its CPU twin at 300 rounds. The twins are
e-m1-a.5:mk, e-m1-a0:mk and e-m1-anagate:mk, each read against e-m1:mk@300. A change is kept only if both learners
agree in sign and the CPU read is outside 2σ, or both are positive and their mean is.

**Compute.** Every job goes through `scripts/ranker/queue.sh` (mlq, priority 2):
- x-* fits declare 2 CPUs, 4G and 5G VRAM, at about 80-190 s each.
- CPU fits declare 4 CPUs and 5G. This record lowers them from 5: lab.py's fold pool is now
  min(FOLDS, CASMI_THREADS) threads, and the output is bit-identical at any count.
- Reads declare 2 CPUs and 6G through cpujob.
- Every fit stays under 30 minutes.

**Code.** lab.py `ARMS`:
- e-m1-{a.5, a0, kmrr, kndcg}, all at 300 rounds;
- x-* twins for the lambdarank arms only (fit_xgb refuses custom objectives).

## 2026-11-23 evening: the custom-objective control, pre-registration (new line agent, before its fit)

The first reads (logs/read_iter_x.log, read_iter_k.log; full write-up below once the CPU confirmations are read) put
e-m1-kndcg:mk@300 at boardw -.0177 [-.036, -.003] against e-m1:mk@300, outside 2σ, although kndcg changes only the
drawing/key handling and was registered at +.001. A loss that size from a control means either the key handling
costs that much or the custom-objective path itself differs from LightGBM's lambdarank in the fit (tests check one
tree from random scores; a fit starts from all-zero scores, uses bagging, and runs under the fold pool).
`e-m1-kndcg-rows:mk` (commit 3e427859) is key_ndcg with every row its own key, i.e. LightGBM's lambdarank computed by
objectives.py.

- Prediction: |Δboardw| against e-m1:mk@300 within the 2σ bar (.0071), P = .7. The two differ only in float order
  of the gradients (a seed-like perturbation, σ .0035).
- If it reads near kndcg's -.018 instead, the path is the cause, and kndcg's and kmrr's losses say nothing about
  key-level labels until the path is fixed.
- Compute: CPU, 4 threads, 5G cap; 230-300 s wall (kndcg took 229 s), about 0.25 CPU-h; peak RSS about 3 GB
  (CPU arms measured 2-3.5 GB). Analytic minimum is the boost itself; this is the same path as kndcg.

## 2026-11-23 evening: read (all fits, the CPU confirmations and the control)

All boardw +2q, obscurity-weighted, family bootstrap; 2σ bar .0071. Reads: `data/tmp/ranker_20261121/`
read_iter_x.json (x-* against x-m1:mk@300), read_iter_k.json, read_confirm.json and read_kctrl.json (e-* against
e-m1:mk@300); guard read_iter_guard_x.json (x-* against x-inc@600: all PASS).

| change | XGBoost (vs x-m1:mk@300) | CPU LightGBM (vs e-m1:mk@300) | registered |
|---|---|---|---|
| a.5 (tempered importance) | +.0006 [-.013, +.015] | -.0022 [-.009, +.005] | +.004 |
| a0 (no importance factor) | +.0024 [-.010, +.017] | -.0070 [-.015, +.001] | -.001 |
| anagate (membership-gated analogs) | +.0016 [-.009, +.011] | -.0087 [-.024, +.003] (e-m1-anagate-r300) | +.001 |
| kndcg (key-level lambdarank) | n/a | -.0177 [-.036, -.003] | +.001 |
| kmrr (key-level, ΔRR@25) | n/a | -.0116 [-.030, +.003] | +.003 |
| kndcg-rows (control: per-row keys) | n/a | -.0047 [-.017, +.006] | within ±.0071, P .7 |

- **None is kept.** Each x-* delta is positive but under .01, so each went to its CPU twin, and the CPU twins are all
  negative: the learners disagree in sign on all three. By the registered rule (same sign, CPU outside 2σ, or both
  positive with their mean outside) nothing passes.
- The x-versus-e disagreement is itself a measurement. On one recipe change the two learners differ by .003 to
  .010 boardw. That is the same size as the 2σ bar, so it is the real noise floor of a single-learner read on this
  panel, whatever the bootstrap says.
- **Tempering (a.5, a0).** On XGBoost, np/C2 and np/C3 gain (a0 np/C2 +.026 +2q) while C1 loses (-.015 to -.020).
  That fits the ESS story: C1's factor is flat, so tempering takes C1's share. The CPU learner does not reproduce
  the np gains. More effective lists by reweighting is not a lever at this list count.
- **anagate.** It moves pub·member +.005 and pub·non -.010 on XGBoost, which is the direction the kaggle ablation
  predicts, but it nets out. The CPU twin loses -.009. It is not adopted. The trees do not lack the interaction
  enough to matter.
- **Key-level objectives.** The control reads -.0047, within the bar as predicted, and its np/C3 is flat (-.002). So
  objectives.py reproduces LightGBM's lambdarank to within seed noise in a real fit. kndcg's loss is therefore the
  key handling itself, -.013 beyond the control, almost all on np/C3 (-.082) and np/C2 (-.030). A mechanism that
  fits, but is not tested: the reads take each key at its best drawing, and the native objective pushes down every
  drawing of a rival key, while the key-level one pushes only the current best, so the next drawing surfaces in its
  place. This is a fact about one implementation (gradient only to the active drawing). A key-level objective that
  spreads a rival's gradient over all its drawings stays open but is not prioritised.

### What this says about the bottleneck (diag/losers/, new diagnostics on x-m1:mk@300 raw OOF, no +2q)

- **The losses are within formula, and the spectral evidence agrees with the ranker** (losers.py →
  losers_x-m1_mk_300.json). Of the listed gap (.230 boardw raw), 96% goes to a top rival of the truth's own
  formula. Weighted by the gap:
  - in 59%, the majority of the eight spectral scores (fwd_ll, fwd_explained, fwd_readout, inv_max, xe_max,
    joint_max, omni_total, omni_ll) prefer the rival;
  - in 32%, the majority prefer the truth;
  - in only 11%, the evidence prefers the truth while the popularity prior prefers the rival.

  The biggest cell, pub/C2 (.081 of boardw), is 82% evidence-majority-rival. Its truth beats the top rival on
  omni_total in 15% of the gap and on fwd_ll in 22%. That is the evidence's limit, not the ranker's: no reweighting
  or objective moves a truth that every spectral score puts second. It agrees with gen's stage 0 and points at
  inverse2's line: the encoder.
- **The one large ranker-side ceiling: the class** (class_oracle.py → class_oracle_x-m1_mk_300.json). In this panel
  class means novelty. Every C3 truth is in no catalogue, and no C2 truth is outside one (pub/C1 1.5%, e180/C2 0.4%).
  - 56% of the listed gap goes to generated rivals.
  - In 58% of the pub/C2 gap, the rival is a generated structure. In a C2 query that structure cannot be the truth.
  - An oracle that knows the class demotes novel rivals in C1/C2 lists and catalogued rivals in C3 lists. It reads
    boardw .7186 → .7691 raw (+.050): np/C3 +.153, pub/C3 +.066, pub/C1 +.063, pub/C2 +.045.
  - The 2026-11-22 records cite a class-oracle ceiling of +.0125. That number is a different oracle (class-aware
    prior weights), not class knowledge.
  - Legacy (2026-10-08) measured a query novelty classifier at AUC ~.815, with a +.0078 nest mixture that was not
    adopted. That was on W1's features, before guided routes and omni.

**Bottleneck call (revised).** Ranking within the list binds (78% of the gap), and most of it (59% raw) is the
spectral evidence's: features, the encoder and forward, not the learner or the labels. The ranker-side lever that
is left is a list-level one the trees are not given: whether the truth is in a catalogue, worth up to +.05 raw.
The next iterations attack that (pre-registered below).

## 2026-11-23 evening: the class posterior, pre-registration (before any classifier or fit)

**Question.** The class oracle reads +.050 raw boardw. How much of that can a list-level estimate of the class buy,
given to the ranker as a feature?

**Design (`scripts/ranker/classpost.py`, then `variant mk-pc3`, arm `x-m1:mk-pc3`).**
- A binary LightGBM classifier per query: is the truth in no catalogue (C3), against C1/C2.
- Its inputs are list aggregates over the rows stage 2 scores, split into novel rows (in no catalogue) and
  catalogued rows:
  - each spectral score's maximum in each group (fwd_ll, fwd_explained, fwd_readout, inv_max, xe_max, joint_max,
    omni_total, omni_ll, anb_max), and the novel-minus-catalogued difference;
  - the library match (lib_sim_max, lib_frag_max);
  - the catalogued popularity maxima (log_pc_literature, log_pc_n_cids, log_coconut_organisms);
  - group sizes, n_cands, n_formulas, query_mass and spec_n.
  - No pool flag and no ranker score.
- It is trained out of fold on x-m1's own family folds (`arm_folds`, pool-stratified), on every trainable query of
  np, pub and e180. A query is predicted only by the fold model that did not train on it.
- It writes `pc3` (the OOF logit, query-level) and `pc3_nov` (+pc3 on a novel row, -pc3 on a catalogued one, so a
  single split separates the classes; it gets stage 2's six relativisations). They are joined as an additive
  variant on mk, and x-m1:mk-pc3 is fit on the GPU.
- Why this is new information: the 184 features relativise every score within the query and the formula, but none
  compares the best novel row with the best catalogued row, and none is a list-level class estimate. Legacy's
  novelty classifier (2026-10-08, AUC ~.815, +.0078 as a mixture, not adopted) is the nearest prior result. It
  predates guided routes, omni and the analog features.

**Predictions.**
- Classifier OOF AUC (C3 against the rest, all trainable np/pub/e180 queries): .85, 80% interval [.78, .92]. pub
  should be the hardest pool.
- x-m1:mk-pc3 against x-m1:mk@300: boardw +.006 [-.004, +.016], P(Δ > +.0071) = .4.
  - The gain should be in C3: np/C3 +.03, pub/C3 +.015.
  - pub/C2 should gain +.005, from the generated rivals of a confident C2 list.
  - C1 should be ±.01.
- Failure modes:
  - the trees already infer the class from the relativised features (then Δ ≈ 0);
  - the classifier's errors in the 80% C1/C2 mass cost more than C3 gains (then C3 up and C2 down).
- Read: paired against x-m1:mk@300 (same learner, same folds), guard against x-inc@600. A positive Δ under .01 goes
  to the CPU twin e-m1-r300:mk-pc3 against e-m1:mk@300 before it is called.

**Second iteration, conditional on the classifier's AUC ≥ .80: class experts gated by the posterior.**
- Two x-m1 fits: one trained only on catalogued-truth lists (C1/C2), one only on C3 lists.
- They are mixed per row through each expert's within-list softmax, at a temperature fitted out of fold:
  log(P3 · p_C3(row) + (1 - P3) · p_C12(row)), with P3 shifted to the board's C3 share (.198).
- Prediction: within ±.005 of x-m1:mk-pc3, P(it beats pc3 by > .0071) = .2. Each expert sees fewer lists, which
  the learning curve says costs. It is registered so that pc3's read can be told apart from "the single ranker
  cannot use the posterior".

**Compute.**
- Classifier: CPU under cpujob, 2 threads. Peak RSS about 1.5 GB: 20 mmapped columns of 1.37M rows plus a
  6k-row training table. Wall under 60 s. The analytic minimum is one pass over those columns.
- Variant prep: about 1 s and 1.3 GB (additive variants measured 0.9 s, 1.31 GB).
- x-m1:mk-pc3: 81 s on the GPU, 4G host and 5G VRAM declared (x-m1:mk measured 1.3 GB resident and 3.15 GiB).
- Read: 10 s, 0.6 GB.

### Classifier read, and the fit's prediction updated before the fit

Commit (next) `scripts/ranker/classpost.py`; outputs `data/tmp/ranker_20261121/classpost/pc3.{parquet,json}`. It took
3 s and peaked at 0.48 GB anon.

| OOF AUC | registered | measured |
|---|---|---|
| all trainable | .85 [.78, .92] | **.745** |
| e180 | | .856 |
| np | | .651 |
| pub | | .640 |

The class is barely identifiable from the list on np and pub (the boardw panels). Only e180 separates. The prediction
fails low. This agrees with the loser diagnostic: the spectral scores cannot tell the truth from its same-formula
rival, so the list's best novel and best catalogued rows look alike whichever one holds the truth.

- The experts iteration's condition (AUC ≥ .80) fails, so it is not run.
- x-m1:mk-pc3 is still fitted. It costs 81 s, and it tests whether the trees get more from the posterior than its
  AUC suggests.
- Updated prediction (amended after the classifier read, before the fit): boardw +.001 [-.006, +.008]; P(Δ > +.0071)
  = .1. Any gain should be on e180-like lists, which boardw does not read, and np/C3.

### x-m1:mk-pc3 read (read_pc3.json)

boardw -.0035 [-.013, +.004] against x-m1:mk@300. That is inside the amended interval and below the original one.
- Every cell is within ±.007: np/C3 -.004, pub/C3 +.000, np/C2 -.007.
- Not kept, and as a negative delta it needs no CPU twin.
- What failed is identifiability, not the trees: an AUC of .64-.65 on np and pub leaves almost nothing to use.
  The class lever stays open only through better evidence. A spectrum-level novelty signal, for example the encoder
  scoring the spectrum against the whole catalogue rather than the shortlist, would have to separate the classes
  where these aggregates cannot.

## 2026-11-23 evening: cross-learner bag, pre-registration (a read, no fit)

Per recipe change, XGBoost and CPU LightGBM disagree by .003-.010 boardw, while a 4-seed LightGBM bag bought nothing
(read_bag4.json). If the learners' errors are less correlated than seeds' are, their mean is a free ensemble (both
fits exist). `x-m1:mk&e-m1:mk@300` is the mean of raw OOF scores. lab.gate_of allows this one mix and gates it
against the CPU incumbent.
- Against e-m1:mk@300: +.002 [-.003, +.007], P(Δ > +.0071) = .1.
- Against x-m1:mk@300: +.008 [+.002, +.014].
- If it passes, it costs one 81-s GPU fit per release refit.

### Cross-learner bag read (read_xebag.json)

`x-m1:mk&e-m1:mk@300` reads boardw -.0010 [-.010, +.006] against e-m1:mk@300, and +.0048 against x-m1:mk@300. Both
are inside their registered intervals, at the low end. The mean of the two learners ties the better one, so their
errors are not decorrelated enough to buy anything. Not kept.

## Summary of the after-parity iterations (2026-11-23)

Seven reads against the release recipe. None clears the 2σ bar and none is kept:
- tempering (a.5, a0);
- membership-gated analogs;
- key-level objectives (kndcg, kmrr), which lose -.012 to -.018, and their control, which ties;
- the class posterior, at OOF AUC .64 on np/pub;
- the cross-learner bag.

The diagnostics make the bottleneck call: the listed gap (78% of the total) is 96% within formula, and in 59% of it
the spectral evidence itself prefers the rival (pub/C2: 82%). The other two levers each sit outside an 81-s
iteration:
- the evidence: inverse2's encoder, and the forward model;
- the list count: the learning curve still rises +.02-.04 np per doubling, and clean lists need cross-fit
  producers (supply/NOTES.md, the np-panel registry plan of 2026-11-22).
