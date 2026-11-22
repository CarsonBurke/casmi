---
date: 2026-11-21
line: ranker
arm: ref-lr-the-first-release-train-component-pre
status: legacy
result: pre-registration only: ref_lr variants (mk-lr, mk-lrnm, anagate) on e-m1:mk, predicting pub·non +.004 to +.012 and np·member within +-.008; read in 2026-11-21_omni-full_ref-lr-through-ranker-s-integration-harness-raw.md
topics: ranker-gbdt, library-matching, release
moved_from: ABLATIONS.md line 29169 at b2b89c7b
---
### 2026-11-21 · ranker: ref_lr, the first release-train component · pre-registration (omni-full b616ca30)

- Variants over omni-full's `anb_mk` neighbour table:
  - `mk`: the table alone.
  - `mk-lr`: plus `ref_lr`, scoring copy `score.parquet`, guarded training copy `fit.parquet`.
  - `mk-lrnm`: plus `ref_lr_nm`, the same LR on non-member rows only.
  - `variant --columns` adds one column of a component per variant, so each is a separate arm.
- Arms under the candidate recipe: `e-m1:mk`, the reference, then `e-m1:mk-lr`, `e-m1:mk-lrnm`, and beside them
  `e-m1-anagate:mk`, the membership-gated analogs in the same recipe and table.
- Read per population against `e-m1:mk` at the chosen rung, with the e180-in-training setup's seed SD.
- omni-full's provisional read at the incumbent recipe (f0da2a7) was pub C3 +.008 [.002, .014] and np C2 −.014
  [−.029, −.001] on best-of, shrinking on the one-representative bound.
- Prediction:
  - `mk-lr`: pub·non +.004 to +.012. np·member within ±1 delta-SD (.008) of 0: the np C2 loss there is the size of
    the fit chaos.
  - `mk-lrnm`: keeps the pub·non gain within .003, and the np·member change is closer to 0 than `mk-lr`'s.
    ref_lr covers few np rows (truths are members, so null under `_nm`).

The queue driver now waits until the host can spare a job's memory cap plus 6 GB and no other lab job is active. It
also runs variant preps in the same serial slot, under a 12 GB cap.

