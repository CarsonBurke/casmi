---
date: 2026-11-23
line: ranker
arm: iterations-after-xgb-parity
status: planned
result: pending (registered before any fit)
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
