---
date: 2026-10-07
line: legacy
arm: v7-full-run
status: completed
result: v7 critic fused score adds over novel constant: pooled +.0225 (SE .0082; np +.019, pub +.026 MRR@25); posterior head fails (np .588 < .636); real episodes memorised (np gap .07 -> .44); not submitted
topics: omni, neural-ranker
moved_from: ABLATIONS.md line 1502 at b2b89c7b
---
### V7 full run (12001, 2026-10-07)

`runs/critic/v7_a`: the posterior/nest recipe of `omni/src/casmi/critic/seven.py`, 4,000 steps from
`v2_rf`, final EMA weights (nothing selected), evaluated on `val_v7` (102 np, 400 pub held-out top-150
lists). It ran at 1.3-2.2 steps/s and 27.3 GiB. The end-of-run Triton `CompiledKernel.__del__` errors are
ignored worker teardown messages. Production `casmi.critic.score` reproduces the run's fused numbers exactly
(np 0.6974, pub 0.6281 with pooled a 0.75, b 0.5). It leaves 87 of 74,902 list rows unscored.

Strict class-mix MRR@25 (paired SE):

| | np | pub |
|---|---|---|
| deployed stage 2 | 0.6418 | 0.5913 |
| + novel constant (cross-fit) | 0.6784 | 0.6021 |
| **fused, gain over constant (cross-fit, decision metric)** | **+0.019 (0.015)** | **+0.026 (0.006)** |
| pooled gain over constant | +0.0225 (0.0082) | |
| posterior output (`post`) | 0.5878 | 0.5808 |
| standalone score | 0.2752 | 0.3216 |
| standalone minus v6 | -0.068 (0.026) | -0.004 (0.013) |
| standalone minus readout2 | +0.004 (0.039) | -0.024 (0.018) |

- **The fusion adds evidence.** The pooled gain over the novel constant is about 2.7 SE. The np gain
  alone is not significant. By class, np C1 loses 0.049 and C3 gains 0.066. Over the evaluations at
  steps 500, 1000, 2000, 3000 and 4000, the pooled gain was 0.018, 0.019, 0.016, 0.008 and 0.0225.
- **The posterior objective fails.** `post` falls below the deployed score it is built on, from
  0.636 to 0.588 on np. The nest's novel/known AUC is 0.737, below the deployed gap's 0.831. Without
  the nest, `post` is 0.576. The value is only in `b * z(score)`.
- **Real episodes are memorised.** The np training-owner versus held-out MRR gap grows monotonically,
  from 0.07 to 0.44 (pub: 0.01 to 0.29).
- **Likelihood degrades.** The truth NLL ratio to the forward checkpoint is np 1.048, pub 1.020.
- **Controls.** Another query's spectra give 0.014 and permuted intensities 0.154. Removing context
  gives 0.264 (near the main 0.275), the blind towers 0.045, and `enveda-180` library tokens 0.276.
- This run does not test the retrieval-repair arm in [v7 plan](docs/history/v7-plan.md); recall was not measured.

Decision: v7's fused score is a stage-2 candidate on fused-constant evidence. Adoption still needs the
plan's OOF-ranker headline comparison with v6n and `v3frag_s2`, and the folds 2-4 confirmation. Its
`post`/nest head should not be deployed. No submission.

