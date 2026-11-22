---
date: 2026-11-21
line: ranker
arm: fit-to-fit-noise-diagnosis-and-pre-registration
status: legacy
result: diagnosis: the two "same" S2o-nbL fits differ because the guard dropped 2,557 training rows, not noise; fixed-recipe refit exact to 2.4e-7; seed-SD arms pre-registered (read in ...fit-to-fit-noise-of-the-incumbent...)
topics: ranker-gbdt, eval-protocol, shortcut-leakage
moved_from: ABLATIONS.md line 28833 at b2b89c7b
---
### 2026-11-21 · ranker: fit-to-fit noise (lead) · diagnosis and pre-registration

The lead brought kaggle's finding (c4c64ac). Two OOF fits of "the same" S2o-nbL correlate .996 per row, rank the
truth differently on 211 queries, and differ by +.013 on np.

**Those two fits are not the same recipe.**
- The shipped recipe's OOF (`ship/parity_nbl_dev.parquet`, written 11:20) asserted equality with `S2o-nbL.npy` at
  that time.
- omni-full then rewrote `S2o-nbL.npy` (13:06), under 95d7a99: held and confirmation-key negative rows dropped from
  readout training, i.e. the strict HELD_EXCLUDE guard, 2,557 rows.
- The features are identical: the lab's `anb_*` equal the parity file's on every row.
- So the .996 is a training-set difference. The guard's effect on np is real, not noise.
- With the recipe fixed, refitting is exact: `inc` reproduces the current `S2o-nbL.npy` to 2.4e-7 (deterministic=True,
  seed 0, same folds).

**The noise that remains** is LightGBM's seed, which draws bagging (.8) and feature_fraction (.8).

Arms: `inc-s1`, `inc-s2` (incumbent recipe) and `fam-m1-s1`, `fam-m1-s2` (mean 1, family folds), identical to `inc`
and `fam-m1` but for the seed. That gives three seeds per recipe, so 2 df per stratum. Reported: per population, the
SD across seeds of mean RR (+2q, best-of), and the share of queries whose truth rank changes.

Predictions:
- Per-population SD for the incumbent: np·member .004-.010, np·non .008-.020, pub·member .002-.006, pub·non
  .004-.010, e180 .002-.006. Truth rank changes on 5-12% of queries.
- `fam-m1`'s SD is within 0.7-1.5× the incumbent's. Larger leaves give each tree more say, but the trees are better
  determined.

Material means an SD of at least a third of the decision bar (.005), i.e. ≥ .0017 on the large populations, or
≥ .005 on np. If material, the fix comes before more arms. Candidates: no subsampling (bagging and feature_fraction
1.0, removing the seed's role), or a seed-bagged ensemble, which is also the variance-reducing form of the diagnosis
fork's fam ⊕ fam-m1 blend.

