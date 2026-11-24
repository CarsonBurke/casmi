---
date: 2026-11-21
line: legacy
arm: m3-realistic-joint-scoring-on-bench-v3-np-c2
status: completed
result: realistic joint scoring on np C2: +.049 [+.010,+.090] over inverse (placebo +.008) but -.010 [-.025,+.003] over inverse+catalogue-prior stack; oracle neighbour messages over stack +.003 [-.013,+.023]; joint scoring closed as board lever
topics: np-chemistry, catalogue-prior, popularity
parent: Joint line (2026-11-21): rank the hidden queries jointly
moved_from: ABLATIONS.md line 29509 at b2b89c7b
---
### M3: realistic joint scoring on bench v3 np C2 (label-free, cross-fitted)

**Scope:**
- bench v3 np C2: 113 queries, strict HELD_EXCLUDE, the whole-source-v2 clean refit, truth formula, eval_v2g pool. All rows and known-only rows.
- Neighbours are the other np-ex queries linked by modified cosine. C1 and C3 neighbours are scored with the same refit (`neighbour_scores.py`; job label joint-np-c1c3).
  - All C3 molecules are held out.
  - 28 of the 40 C1 molecules keep their library spectra in training, as a C1 test query's would. Their own query scans are excluded.
- `realistic.py`:
  - Each neighbour sends softmax(z / T) over its top 10 clean candidates.
  - A target candidate gets z + lam · E[edit] + mu · E[Tanimoto], aggregated (max or sum) over a link set.
  - Link set, T, aggregation, lam and mu are chosen on the other 4 folds (folds are truth families). An in-fold no-gain choice falls back to base.
  - Paired delta, resampled by family.
  - Rows outside each query's top 2000 targets keep their base score.
- Arms:
  - `inverse`: label-free.
  - `c1-library`: C1 neighbours send their truth, standing in for a library hit; an upper bracket.

**Prediction (registered before the read):**
- inverse arm, all rows: cross-fitted delta +.03 [.00, +.06] (oracle: +.118 at >= .6 delta, in-sample).
- Neighbour posteriors put the truth in their top 10 for about half the queries, and their wrong top candidates are often edit-consistent with the target's wrong candidates. Both thin the oracle's gain.
- known-only: about +.02.
- c1-library: above inverse, by about +.01.
- If the inverse arm's CI excludes 0, the joint term is worth a gated kernel version. The gate is the label-free delta share of >= .6 links: np-ex .186, visible test .045. If the CI includes 0, the oracle gain does not survive realistic messages at this scale, and the line reports that.

**M3 result, first read** (`data/tmp/joint_20261121/realistic/read`).
- The cross-fit uses 50 fold seeds; each query's out-of-fold delta is averaged over them. CIs are family-resampled, with the same draws for every arm.
- Fixes before the read, after a subagent red-team:
  - The neighbours' known-only messages had included their truths through `cat | is_true`. They now come from catalogued rows only.
  - Catalogued rows past the all-rows top 2000 got features. The targets are now flagged per scope.
  - `candrel.py` now computes the formula per candidate; the rewrite gives identical edits on 81,000 pairs.

| scope | arm | over | base | joint | delta [95%] | fold-seed range |
|---|---|---|---|---|---|---|
| all | inverse | inverse | .123 | .172 | **+.049 [+.010, +.090]** | +.031 to +.065 |
| all | inverse, placebo links | inverse | .123 | .131 | +.008 [-.003, +.022] | |
| all | c1-library | inverse | .123 | .207 | +.084 [+.035, +.134] | |
| known | inverse | inverse | .292 | .352 | **+.060 [+.010, +.111]** | +.048 to +.077 |
| known | inverse, placebo links | inverse | .292 | .291 | -.001 [-.016, +.014] | |
| known | c1-library | inverse | .292 | .395 | +.103 [+.047, +.164] | |
| all | inverse | stack | .907 | .897 | -.010 [-.025, +.003] | |
| known | inverse | stack | .905 | .903 | -.002 [-.013, +.009] | |

- The stack is the cross-fitted inverse z + w · z(catalogue prior: log1p literature + COCONUT + LOTUS). It reads .907 on all rows and .905 known-only; the prior alone reads .866.
- Prediction check:
  - Over the inverse, the gain beat the prediction: +.049 against +.03 on all rows, and +.060 against +.02 known-only.
  - c1-library adds +.035 to +.043 over the inverse arm, against a predicted +.01.
  - The placebo stays at 0.
- The lead's requirement settles it. On top of the strongest clean non-joint stack, the joint term adds nothing on np C2.
- Strata (`strata.py`), all rows, inverse arm:

  | stratum | n | over inverse | over stack |
  |---|---|---|---|
  | single truth | 46 | +.032 | -.003 |
  | multi truth | 67 | +.060 | -.014 |
  | prior top | 89 | +.043 | -.007 |
  | prior beaten | 24 | +.067 | -.019 [-.055, +.024] |

  - Known-only, prior beaten, over the inverse: +.122 [+.025, +.218].
  - Literature strata are degenerate here: 111 of 113 np C2 truths have more than 10 PubChem literature entries.
- Reading: the information the joint term carries is real (the placebo is null, and the gain is largest where the prior fails). But on np-ex, the catalogue prior already holds it, including in the prior-beaten stratum. np-ex neighbours are common NPs, and their likely answers are popular compounds.

**M3b, prediction (registered before the read):** two arms that could make joint complementary to the stack.
- `stack-messages`: neighbours speak with their own stack posterior (inverse z + .3 z(prior), forensics' np weight, not tuned here). That puts the truth at #1 for about 90% of neighbours, against 12-29% under the inverse.
- `oracle`: every neighbour sends its truth. This is the ceiling of any neighbour message over the stack.
- Predictions:
  - oracle over stack, all rows: +.02 [.00, +.05], carried by the prior-beaten stratum.
  - stack-messages over stack: +.01 [-.01, +.03].
  - If the oracle over the stack is about 0, joint scoring has no value on np-ex beyond the catalogue prior. Its only remaining case would be a related batch with obscure truths, which no local set holds.

**M3b result** (`data/tmp/joint_20261121/realistic2/read_oracle`, `read_stack`): the ceiling over the stack is 0. The prediction (oracle +.02 over the stack) failed.

| scope | arm (neighbour messages) | over inverse | over stack |
|---|---|---|---|
| all | inverse (re-read; matches the first read exactly) | +.049 [+.010, +.090] | -.010 [-.025, +.003] |
| all | stack-messages | +.146 [+.074, +.222] | -.005 [-.013, +.001] |
| all | stack-c1-library | +.161 [+.092, +.232] | -.005 [-.013, +.003] |
| all | oracle (every neighbour's truth) | +.183 [+.106, +.262] | **+.003 [-.013, +.023]** |
| known | inverse | +.060 [+.010, +.111] | -.002 [-.013, +.009] |
| known | stack-messages | +.116 [+.056, +.178] | -.004 [-.018, +.006] |
| known | oracle | +.147 [+.077, +.217] | **+.004 [-.016, +.029]** |

- The stack reads .907 on all rows and .905 known-only. Oracle over the stack, by stratum (all rows): prior top (n = 89, stack .987) -.002; prior beaten (n = 24, stack .607) +.022 [-.051, +.121], underpowered; single truth +.015, multi truth -.005.
- On bench v3 np C2, no neighbour message adds to the clean inverse + catalogue prior, not even the true answers. Over the bare inverse, the realistic term gains +.05 to +.06 and the placebo gains 0. So the relatedness information is real, but on np-ex it duplicates the prior: related NPs are popular NPs, and the prior already ranks them first.
- The remaining case is a related batch whose truths are obscure. There the prior fails, and the over-inverse number (+.049 realistic, gated by the detector) is the estimate. No local set is both related and obscure:
  - np-ex is related and popular;
  - e180 is obscure and unrelated: detector .030, and edit-link precision 0;
  - the visible test reads like e180 (detector .045).
- Label-free detector (delta share of >= .6 links, 30 batches of 400 each): np-ex .186, pub .108 ± .040, e180 .030 ± .013; mixtures np 200 + e180 200 .126, np 100 + e180 300 .065, np 50 + e180 350 .033. It can gate. The cross-pool weight calibration the lead asked for is not built: on top of the stack the term has no gain to calibrate, on np-ex included.
- **Status: joint scoring closed as a board lever.** Neither the generation-seed variant (no headroom where relatedness exists) nor the joint rerank (0 over the prior stack, oracle included) has a measurable gain on any local panel. The relatedness detector stays useful as a runtime diagnostic of the private batch.

