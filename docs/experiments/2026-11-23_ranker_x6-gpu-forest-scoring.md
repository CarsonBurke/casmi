---
date: 2026-11-23
line: ranker
arm: x6-gpu-forest-scoring
status: completed
result: "GPU forest scoring (casmi.forest) reproduces e-m1:mk's stored OOF bit for bit (1.37M rows x 1,500 trees x 12 rungs, 0 rows differ); warm 0.96 s for all five folds against 5.9 s for fold 0 alone at 4 CPU threads (~30x); LightGBM CUDA training fails parity (non-deterministic, max |diff| 3.8), quantized CUDA refuses categoricals, XGBoost GPU is deterministic at .011 s/round"
topics: [ranker-gbdt, speed, compute-infra]
---

## 2026-11-23: x6-gpu-forest-scoring (ranker)

**Question (TARGETS.md X6 and the ranker's make-fast item).** Does the GPU tree walk (`casmi.forest`, commits
87734ef2 and 5f256ef3: `rank.score_oof`/`rank.predict` take `device="cuda"`, the lab's CUDA arms score their OOF
ladder with it, refit_rank takes `--score-device cuda`) give LightGBM's scores bit for bit on a real arm, and how fast?
And which GPU learner could replace the CPU boosting (80% of a fit) at quality parity?

**Predictions** (registered in data/tmp/ranker_20261121/diag/makefast/PREDICTIONS.md before the run): X1 bit-exact,
P .95; X2 1-4 s on the GPU for 1.37M rows x 1,500 trees; G1 LightGBM CUDA non-deterministic, P .9; G2 quantized
LightGBM CUDA deterministic, P .55; G3 XGBoost GPU hist deterministic, P .85, .005-.015 s/round.

**Code and data.** data/tmp/ranker_20261121/diag/makefast/gpu_price.py, mlq 23580 (RTX 5090), arm e-m1:mk's stored
fold models and oof.npy; fold 0's training set (1,111,916 rows incl. copies, 2,235 lists, 184 features), 300 rounds a
learner, two runs each. Out: gpu_price.json.

**Results.**
| item | predicted | measured |
|---|---|---|
| X1 ladder vs stored OOF | bit-exact | bit-exact: 0 of 1,371,319 rows differ, max |diff| 0; a repeat call equal; fold 0 equals the CPU ladder |
| X2 speed | 1-4 s | first call 3.65 s (kernel compile included), warm 0.96 s, forest upload 0.70 s; CPU 4 threads: 5.89 s for fold 0's 198,852 rows alone (~29 s for all five) |
| G1 LightGBM CUDA | non-deterministic | non-deterministic: max |pred diff| 3.84 between two runs; .023-.030 s/round |
| G2 quantized CUDA | deterministic P .55 | not runnable: "Quantized training on GPU with categorical features is not supported yet" |
| G3 XGBoost GPU hist | deterministic, .005-.015 s/round | deterministic (max diff 0), .0105-.0115 s/round; QuantileDMatrix build 14.2 s |

Earlier split (score_split.json, 4 threads): the tree walk is 87% of score_oof's CPU (54.6 of 62.7 CPU-s) and the
feature build 13%, so --score-device cuda leaves score_oof bound by its feature build (~2.4 s wall).

**Reading.**
- X6 is done on the code side: bit-exact, ~30x on the walk. A CPU arm's OOF ladder (~19 s at 8 threads) and refit's
  stage-1 scoring are the consumers; CPU-only jobs keep the CPU default (no GPU lease for a 20 s step).
- GPU training: LightGBM CUDA cannot meet the parity bar as is (its run-to-run spread exceeds the lab's deltas).
  XGBoost is the only deterministic GPU learner priced. At .011 s/round, 600 rounds x 5 folds is ~33 s of boosting
  plus ~70 s of matrix builds, against ~300 s wall / 990 CPU-s for the CPU fit: ~3x wall, ~10x fewer CPU-s, if a
  faithful XGBoost recipe reads at parity. That parity read is the next arm (an x-* learner in the lab).
