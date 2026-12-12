---
date: 2026-12-12
line: discovery
arm: tower
status: completed
result: "38328. TRAIN 18,038, supplied formula. Tower .561678 vs .541350, +.020328 simultaneous 95% [.014131,.026525]. Matched double wins 49→45 of 169. 24.70% of linear fingerprint energy past mode 256."
topics: inverse, architecture, neural-ranker, eval-protocol
code: src/casmi/inverse/tower.py, tests/test_inverse_tower.py
---

## 2026-12-12 · Can a higher-rank query reach the structural readout?

The [weight audit](2026-12-11_discovery_isomer-weights.md) showed a shared bottleneck. The first linear map compresses 65,536 spectral coordinates to 256. They are also the only source of all 9,216 predicted bit logits and all 256 learned comparison coordinates. On 38057 the first projection had participation rank 161.3, log-odds map 135.5, learned query map 135.0. These weight spectra do not measure how many directions are informative. The median cosine for matched close spectra goes from .933 at input to .941 immediately after projection and .964 on the fingerprint query. The median learned query cosine is .929. This allows a structure preference common to both spectra to swamp differences. [38161](2026-12-11_discovery_stem-scale.md) exposed a case where evidence of the correct ordering survives but the common preference wins both choices.

The [previous local model](2026-12-11_discovery_local-model.md) changed the regularization and interactions in both encoders. Its new paths added 3.027 score units on fit comparisons and −.004 on receiving rows. [Density removal](2026-12-11_discovery_refit-model-density.md) also made a different earlier model much worse. Record searches for query rank, hidden width and the 65,536 × 1,024 shape found no matching direct ablation of the shared spectral bottleneck.

**Treatment.** Test [preserving spectral detail](../ideas/inverse-query-rank.md) by expanding the mass projection, both residual layers and fingerprint readout input to 1,024. The 640 pooled token cap leaves a 256-wide linear map unable to preserve arbitrary changes even within a fixed support of more than 256 measurements. The wider map can be injective on a given support. This does not guarantee identification across supports, after normalization or at the learned output. The 256-coordinate learned comparison has its own final projection. Same 9,216 bit prefix, candidate extractor, 9,472 output coordinates, score normalization, auxiliary BCE, paired objective, rotating negative schedule, sparse observation encoding and training length as [38224](2026-12-11_discovery_rotation-fit.md). The intervention also changes parameter count, conditioning and gradients. It cannot fix upstream spectrum pooling, a fingerprint collision or a missing hypothesis.

**Prediction.** Against [38232](2026-12-11_discovery_rotation-grade.md) on all 18,038 TRAIN receivers with supplied formula, predict .555 RR@25 versus .54135, 54 independent double wins versus 49 on 169 acquisition-matched pairs. Larger gains against distant than near competitors are plausible given the high input cosine and limits of pooled observations. Use paired family intervals with joint testing adjustment as declared in the integrated run. These are repeated development labels. There is no leaderboard estimate. Separate unchanged or reduced performance into explicit rank use, closeness of measurements and generalization before interpreting it as a width limit.

**Resource forecast.** Synthetic fixtures via cpujob 1 CPU, 3 GiB cap and 30s, expect 3–6 CPU-s (.0017 CPU-h), 1.1 GiB RSS and .55 GiB anonymous vs a 1.7s import floor and .4 GiB. No new molecular data. Lead owns the joint experiment, its queue and timing projection. At 4× query width expect about 66M additional parameters, ~1 GiB for weights, gradients and Adam moments before capture workspaces. At 1,680 updates and 1,024 examples per step, the additional first matrix alone accounts for about 346 TFLOP of dense forward and weight-gradient work. The candidate side, which encodes most of the rows, stays fixed. Expect 20–30 GPU-s training and roughly .01 CPU-h per fit against .55s per epoch for 38224. Profile memory and throughput on the real graph before all updates.

### 2026-12-12 · Fixture and weight inspection protocol

38297 passed all six fixtures in 1.27 pytest seconds. Elapsed 2s and sampled anonymous .33 GiB. Covered exact molecular initialization, equal-width control, displacement of a synthetic projection collision, CPU BF16 and FP32 backward parity, sparse vs dense input and nonzero derivatives on the widened coordinates. Source SHA-256 `b136133552abef69e8ee0ddf4ca2e43526d607d8dcbed4c83ec2272b4e378849`.

The [38151 participation-rank audit](2026-12-11_discovery_isomer-weights.md) motivates measuring how much of the newly available space is active in the signed fits. Before reading results, compare rot_pair, tower and joint on the mass table M, odds matrix L, learned query Q and first molecular projection W. Estimate the rank of the linear maps M Lᵀ and M Qᵀ W using their small Gram matrices. Report the squared singular-value mass outside the best 256 directions, the leading-four share and participation ratio. These products deliberately omit all nonlinear transformations, biases, residuals and normalization. They are static diagnostics and do not measure the actual spectra's activation ranks. If training used the same deterministic initialization, also subtract M's least-squares projection on its initial table before composing M Lᵀ. This avoids attributing a spread of unrecruited random coordinates to learning. Checkpoint matrices are the only data for the analysis.

Prediction for tower vs rot_pair on the same schedule, effective rank of M at least 350 vs about 160, L at least 220 vs about 135, and M Lᵀ more than 5% of energy past mode 256. I expect M Qᵀ W to stay below 100 effective dimensions in both cases. Larger native rank with little composite change would localize a second compression at the learned readout. A rank increase without better retrieval points to the quality of the added variation or failure of this diagnostic to represent the nonlinear decision.

No training or model inference. Reuse [the 38224 archive](2026-12-11_discovery_rotation-fit.md) and signed [challenge weights](2026-12-12_discovery_challenge-fit.md), mmap each once. The largest dense work is a Gram of shape 1,024 × 1,024 from 65,536 rows, ~137 GFLOP. Check static diagnostics against direct SVD on synthetic matrices via cpujob 1 CPU 3 GiB 30s, forecast 3–6 CPU-s and .9 GiB RSS vs 1.7s/.4 GiB imports. Matrix diagnosis via cpujob 2 CPUs, 4 GiB 58s. Estimated 9–29 CPU-s (.0081 CPU-h), 2.4 GiB RSS against import and BLAS floor ~5 CPU-s and ~1.1 GiB including a 256 MiB mapped M. No persistent data outputs. Use the job log and this record.

### 2026-12-12 · Static results before receiving judgement

38305 passed three fixtures (.42 GiB sampled anonymous, 1.69 pytest seconds) for the [matrix diagnostic](../../scripts/discovery/tower_weights.py), including comparison with direct SVD. 38325 checked the fit roles and checkpoint hashes, using [38315](2026-12-12_discovery_challenge-fit.md) and [38224](2026-12-11_discovery_rotation-fit.md). Reproduce with `scripts/host/cpujob --mem 4G --threads 2 --name tower-weights --time-limit 58s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.tower_weights --fit 1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a`. Diagnostic SHA-256 `f96cd1ebdb262398b65b34cca4ac4465eb4eb8baededb4e5aceb735751a6e58b`. 11.75 CPU-s, 2.243 GiB process RSS, 1.031 GiB sampled anonymous, 1.508 GiB including page cache. No model inference, no receiver labels and no new data artifacts.

| Static weight statistic | Rotating pair | Tower | Joint |
|---|---:|---:|---:|
| Spectral width | 256 | 1,024 | 1,024 |
| M participation | 169.03 | 530.35 | 458.27 |
| L participation | 146.51 | 441.15 | 488.49 |
| Q participation | 139.65 | 174.95 | 172.62 |
| W participation | 99.87 | 102.08 | 100.99 |
| M residual after projecting out initial M, participation | 94.05 | 218.91 | 185.41 |
| M Lᵀ participation | 65.57 | 99.88 | 94.89 |
| M Lᵀ energy beyond 256 | 0 | 24.70% | 23.06% |
| Residual M Lᵀ participation | 43.21 | 55.49 | 53.37 |
| Residual M Lᵀ energy beyond 256 | 0 | 10.57% | 9.17% |
| M Qᵀ W participation | 57.87 | 50.93 | 52.01 |
| M Qᵀ W leading four share | 14.01% | 16.30% | 15.80% |

The wider paths clear the three rank forecasts for the explicit score. Even after removing the aligned part of the initial mass matrix, the linear surrogate cannot be represented by a fixed 256-dimensional basis without losing appreciable energy. The learned structure path behaves differently. The matrix for each individual map has higher or comparable participation, while their composition in the learned score becomes more concentrated. These statistics cannot assign gains or losses to a branch without intervention.

Tower added 65,481,216 trainable parameters (22,354,176 → 87,835,392). For the same 1,680 steps 38315 Tower spent 18.624s in epoch timers, versus 13.384s for the rotating pair. Average after the first two epochs .774s vs .554s. Peak allocated 14.347 GiB and reserved 19.480 GiB. Tower sampled catalogue training loss fell to .02959 vs .05061, retrieval loss .00812 vs .01476 and bit BCE .04576 vs .06344. Joint took 31.795s with .04416, .01553 and .05415, respectively, under its additional objective terms. No training statistic decides transfer.

### 2026-12-12 · Full grade

[38328](2026-12-12_discovery_challenge-grade.md), [signed output](../../data/tmp/discovery_challenge_grade_20261212/grade/grade.json) `138cfb968b4b0a8c81efad0b43373eab776f394aa2980e1fa96436f577a97f28`. On 18,038 TRAIN development owners, supplied formula and 446 misses, Tower RR@25 .561678 exceeded .541350 by .020328, simultaneous family bootstrap 95% [.014131,.026525]. It improved 4,804 and harmed 4,052 owners. First .41623 → .43888, paid .85406 → .86085. With 10,000 or more candidates the change was +.02577 [.01120,.04034]. Joint changed +.00541 [−.00083,+.01164] at .546755. No leaderboard interpretation.

On the ≥.65 cohort, .01842 of .02034 RR gained came from reducing loss against distant alternatives, .00192 against near ones. The acquisition-matched 169 retained 132 correct assignments. Independent double wins went from 49 to 45, below the forecast of 54. Full-list double firsts rose from 18 to 20. This is evidence for a higher-capacity retrieval model at fixed search width. It does not demonstrate improved discrimination of close rivals, or that width alone determines the result.
