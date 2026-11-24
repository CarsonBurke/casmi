---
date: 2026-10-02
line: legacy
arm: inverse-checkpoints-on-both-validation-sets
status: completed
result: v2 val is harder than v1 val, not v2 models worse: on v1 val MRR base .594, v2 .582, recipe .609, NorMuon .625, mlr005 .641; rising CE is mostly overconfidence; last ckpt 0.02-0.06 below best
topics: inverse, checkpoints-ema, dev-panels
moved_from: ABLATIONS.md line 2564 at b2b89c7b
---
### Inverse checkpoints on both validation sets (11154, 2026-10-02)

The v1 and v2 validation molecules are disjoint. v1-val molecules are absent from v2 train, so v1 val
is held out for every model. v2-val molecules are all in v1 train, so `base` (the v1 model) has seen
them. CE is reported at the learned logit scale and at the scale that minimises it on that set.

| checkpoint (best) | learned scale | v1 val MRR | v1 val CE (refit) | v2 val MRR | v2 val CE (refit) |
|---|---|---|---|---|---|
| base (v1 train) | 99.5 | 0.594 | 2.62 (1.88 at 40) | 0.850 (seen) | 0.69 |
| v2 (Muon 0.02) | 83.3 | 0.582 | 2.29 (1.90 at 40) | 0.521 | 2.70 (2.17) |
| v2_recipe | 76.6 | 0.609 | 1.95 (1.79 at 50) | 0.547 | 2.26 (2.04) |
| v2_normuon (0.02) | 70.5 | 0.625 | 1.72 (1.69 at 60) | 0.562 | 1.99 (1.95) |
| v2_mlr005 (Muon 0.005, epoch 8) | 71.4 | 0.641 | 1.66 (1.64 at 60) | 0.561 | 1.98 (1.94) |

* **The v2 models are not worse than v1; v2 val is harder.** On the common held-out set (v1 val) the
  plain v2 model trails `base` by 0.012, which matches its smaller, mirror-free training set. The
  recipe and the optimiser changes then put it 0.03–0.05 ahead. Every v2 model scores 0.04–0.08 lower
  on v2 val than on v1 val.
* **Rising validation CE is mostly overconfidence.** `base` sits at its scale cap of 100 and refitting
  the scale cuts its CE by 0.7. The recipe and NorMuon learn lower scales (70–77), where refitting
  gains only 0.02–0.2. Ranking ignores the scale, so MRR is unaffected.
* Last checkpoints are 0.02–0.06 below best on both sets. That confirms the overfitting holds out of
  distribution too, not just on v2 val.

