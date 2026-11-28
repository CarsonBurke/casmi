---
idea: generator-on-own-rollouts
title: Train the structure writer on its own rollouts under the metric
status: open
since: 2026-11-27
pitch: optimise the writer for distinct metric-key hits among its own K samples, not teacher-forced likelihood of one answer
topics: writer, generation, training-recipe
---

# Train the structure writer on its own rollouts under the metric

## Claim

The analog writers are trained by teacher-forced likelihood of one SMILES, then served by sampling K and keeping the
distinct ones. The served quantity, whether the truth's metric key is among K distinct valid samples, is not the
trained one: samples are spent on invalid SMILES, wrong formulas and tautomer or stereo copies of one wrong
molecule. Reinforcement on the model's own rollouts with a reward of distinct key hits (and spectral consistency of
the edit) trains exactly what the slots spend.

## Attempts

### 2026-11-27: SpecRefine-GRPO v1 (codex worker ceb10c4a)

W1 disjoint blind raw R@16 .5444 -> .4624, R@48 .6446 -> .6082 (both CIs below zero), although distinct keys@48
rose 25.62 -> 32.37. Diversity went up and hits went down. Why the reward bought distinct misses rather than
hits was not isolated.

Failure locus: unexplained

### 2026-11-27: SpecRefine-GRPO v2

W1 disjoint R@16 .5444 -> .5581 (+.0137 [-.0205, +.0478]), R@48 .6446 -> .6378; NP500 R@16 .102 -> .126. Mixed,
merged (90bfeb53).

Failure locus: unexplained

### 2026-11-27: direction for later attempts (user)

Use MaxRL gradient weighting (arXiv 2602.02710: a harmonic 1/k mixture of pass@k gradients) with RIPO clipping
(arXiv 2607.10169: Fisher-isometric rather than PPO's Euclidean clip). The user also noted RL is not required: AF3's
route, supervised training on the model's own samples, is `rollout-confidence-head`.

Failure locus: pending

### 2026-11-27: SpecRefine-GRPO v3 asymmetric wrong-key penalty & v2 serving audit (830afe1c)

V3 penalized duplicate wrong keys while keeping exact-hit reward unscaled (`KL .02462`), cutting wrong-key
repeats@48 (`10.74 -> 10.14` W1, `4.49 -> 4.27` NP500) and lifting blind NP500 R@16/48/100 `.102/.154/.202 ->
.120/.162/.206`, but stopped on the W1 disjoint R@16 gate (`239 -> 238/439`, `.5444 -> .5421`, R@48 flat `.6446`).
V2 serving replay also showed production 6/6/4 W1 disjoint `322 -> 318/439` and DB scoring MRR `.4584 -> .4488`,
retaining SFT ([v3 record](../experiments/2026-11-27_specrefine-rl_grpo-v3.md),
[v2 serving record](../experiments/2026-11-27_specrefine-rl_v2-serving.md)).

Failure locus: objective (Euclidean PPO/GRPO clipping and uniform prompt weighting still traded W1 precision/DB
calibration for slight NP diversity; MaxRL + RIPO or AF3 supervised rollout confidence remain untested)
